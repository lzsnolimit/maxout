#!/bin/bash
# Card checks of node X1 (native path of the expert GEMMs; docs/NATIVE_PATH.md, docs/idea-log-X1.md).
# Usage: tools/card_native.sh BUILD_DIR OUT_DIR
#   BUILD_DIR  build directory (the main CMakeLists.txt must include cmake/x1.cmake)
#   OUT_DIR    logs and result lines (JSON, one object for each line)
# Steps (variable STEPS, default "build ctest probe bench"); each command has a hard time limit and a log file:
#   build  cmake configure and build of mx_bench_native and the two host tests
#   ctest  host tests native_path and native_emu
#   probe  mx_bench_native --probe --check under the shared card lock: the operand map of the FP4 instruction
#          against the host model, the quantisation kernels against the host functions (bit compare), the GEMM
#          kernel against a host sum
#   bench  mx_bench_native under the EXCLUSIVE card lock: CASES (default "dec16,spec16,chunk2048"), the BF16
#          kernels before and after the native variants VARIANTS (default all), ROUNDS rounds (default 20), cold
#          read before each round. Run REPS times (default 2): a timing is clean when the repeats agree.
#   parity (not in the default steps) the quantisation rule of this engine against the functions nvfp4_quantize
#          and mxfp8_quantize of the installed vLLM (the system Python must import vllm; no server is started):
#          mx_bench_native --dump-quant, then a Python compare of the bytes. Shared card lock.
# Card lock: /content/mx/card.lock (variable LOCK). Device memory: below 3 GiB.
# The native path changes the output against the BF16 path; this script measures, it does not enable anything.
# Exit code 0: the steps that ran passed.
set -u
B=${1:?build dir}; O=${2:?out dir}
T=$(cd "$(dirname "$0")" && pwd); SRC=$(dirname "$T")
STEPS=${STEPS:-"build ctest probe bench"}; CASES=${CASES:-dec16,spec16,chunk2048}; VARIANTS=${VARIANTS:-all}
ROUNDS=${ROUNDS:-20}; REPS=${REPS:-2}; LOCK=${LOCK:-/content/mx/card.lock}; EXTRA=${EXTRA:-}
T_BUILD=${T_BUILD:-1500}; T_RUN=${T_RUN:-300}
mkdir -p "$O"; SUMMARY="$O/summary.txt"; touch "$SUMMARY"
fail=0
say() { echo "$*" | tee -a "$SUMMARY"; }
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
apps() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';'; }

if has build; then
  t0=$(date +%s)
  { timeout -k 10 "$T_BUILD" cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release &&
    timeout -k 10 "$T_BUILD" cmake --build "$B" --target mx_bench_native test_native_path test_native_emu; } > "$O/build.log" 2>&1
  rc=$?; say "build rc=$rc seconds=$(( $(date +%s) - t0 ))"; [ $rc -ne 0 ] && { tail -30 "$O/build.log"; exit 1; }
fi
if has ctest; then
  timeout -k 10 600 ctest --test-dir "$B" -R 'native_(path|emu)' --output-on-failure > "$O/ctest.log" 2>&1
  rc=$?; say "ctest rc=$rc $(grep -E 'tests passed|tests failed' "$O/ctest.log" | head -1)"; [ $rc -ne 0 ] && fail=1
fi
if has probe; then
  flock -s -w 3600 "$LOCK" timeout -k 10 "$T_RUN" "$B/mx_bench_native" --probe --check > "$O/probe.jsonl" 2> "$O/probe.err"
  rc=$?; say "probe rc=$rc (0: map and kernels agree with the host model)"; [ $rc -ne 0 ] && fail=1
fi
if has bench; then
  for i in $(seq 1 "$REPS"); do
    before=$(apps)
    flock -x -w 3600 "$LOCK" timeout -k 10 "$T_RUN" "$B/mx_bench_native" --cold --rounds "$ROUNDS" --cases "$CASES" --variants "$VARIANTS" $EXTRA \
      > "$O/bench_$i.jsonl" 2> "$O/bench_$i.err"
    rc=$?; say "bench rep=$i rc=$rc card_before=[$before] card_after=[$(apps)]"; [ $rc -ne 0 ] && fail=1
  done
fi
if has parity; then
  mkdir -p "$O/quant"
  flock -s -w 3600 "$LOCK" timeout -k 10 "$T_RUN" "$B/mx_bench_native" --dump-quant "$O/quant" > "$O/parity_dump.jsonl" 2> "$O/parity_dump.err"
  say "parity dump rc=$?"
  flock -s -w 3600 "$LOCK" timeout -k 10 900 python3 - "$O/quant" > "$O/parity.log" 2>&1 <<'PY'
import sys, json
import numpy as np
import torch
from vllm.models.inkling2.nvidia.ops.nvfp4 import nvfp4_quantize
from vllm.models.inkling2.nvidia.ops.mxfp8 import mxfp8_quantize
d = sys.argv[1]
out = {}
def e4m3(code):
    code = code.astype(np.uint32)
    s = (code >> 7) & 1; e = (code >> 3) & 15; m = code & 7
    v = np.where(e == 0, m / 512.0, (1.0 + m / 8.0) * np.exp2(e.astype(np.float64) - 7.0))
    return np.where(s == 1, -v, v)
for K in (2304, 1152):
    x16 = np.fromfile(f"{d}/x_{K}.bin", dtype=np.uint16).reshape(-1, K)
    rows = x16.shape[0]
    x = torch.from_numpy(x16.view(np.int16).copy()).cuda().view(torch.bfloat16).contiguous()
    values, scales, amax = nvfp4_quantize(x)
    torch.cuda.synchronize()
    v = values.cpu().numpy().reshape(rows, K // 2)
    sc = scales.view(torch.uint8).cpu().numpy().reshape(rows, K // 16)
    am = amax.cpu().numpy().view(np.uint32)
    q = np.fromfile(f"{d}/q_{K}.bin", dtype=np.uint8).reshape(rows, K // 2)
    qs = np.fromfile(f"{d}/qs_{K}.bin", dtype=np.uint8).reshape(rows, K // 16)
    a = np.fromfile(f"{d}/amax_{K}.bin", dtype=np.uint32)
    blocks_diff = int(((v.reshape(rows, K // 16, 8) != q.reshape(rows, K // 16, 8)).any(axis=2) | (sc != qs)).sum())
    out[f"nvfp4_K{K}"] = {"rows": rows, "blocks": rows * K // 16, "value_bytes_different": int((v != q).sum()),
                          "scale_codes_different": int((sc != qs).sum()), "blocks_different": blocks_diff,
                          "amax_different": int((am != a).sum()), "rows_with_a_difference": int(((v != q).any(axis=1) | (sc != qs).any(axis=1)).sum())}
    mv, me = mxfp8_quantize(x)
    torch.cuda.synchronize()
    mvb = mv.view(torch.uint8).cpu().numpy().reshape(rows, K)
    meb = me.cpu().numpy().reshape(rows, K // 32).astype(np.float64)
    scale = np.exp2(meb - 127.0)
    val = (e4m3(mvb).reshape(rows, K // 32, 32) * scale[:, :, None]).reshape(rows, K).astype(np.float32)
    bits = (val.view(np.uint32) >> 16).astype(np.uint16)
    y = np.fromfile(f"{d}/mx_{K}.bin", dtype=np.uint16).reshape(rows, K)
    # +0 and -0 are different bits: count them apart from value differences
    yf = (y.astype(np.uint32) << 16).view(np.float32)
    out[f"mxfp8_K{K}"] = {"values": rows * K, "bits_different": int((bits != y).sum()), "values_different": int((val != yf).sum())}
print(json.dumps(out))
PY
  rc=$?; say "parity rc=$rc $(tail -1 "$O/parity.log" | cut -c1-600)"; [ $rc -ne 0 ] && fail=1
fi
say "card_native.sh: fail=$fail"
exit $fail
