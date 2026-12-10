#!/bin/bash
# Card checks of stage 2 (the first fast kernels of the product path, docs/PRODUCT_PATH.md).
# Usage: tools/card_stage2.sh BUILD_DIR MODEL_DIR IDS.json [OUT_DIR]
#        tools/card_stage2.sh --selftest [OUT_DIR]
#   BUILD_DIR  build directory (made by step 1)
#   MODEL_DIR  directory with model-00001-of-00001.safetensors
#   IDS.json   token id file with 2,304 tokens or more (tools/make_token_ids.py)
#   OUT_DIR    logs and dumps (default BUILD_DIR/card_stage2)
# Steps (each one has a hard time limit and a log file in OUT_DIR; a step that fails does not stop the later
# steps that do not need it):
#   1 build          cmake configure and build, all targets
#   2 ctest          host tests (with the KV pool, the fast plan and the kernel emulation)
#   3 bench_quick    mx_bench_kernels --quick: fast kernels against reference kernels, small shapes, bit equality
#   4 bench_full     mx_bench_kernels: production shapes, bit equality, time, percent of floor (JSON lines);
#                    NVFP4 with both weight definitions (exact, hf)
#   4b bench_decode  mx_bench_kernels --decode --nv-codes real --cold: the expert GEMMs with the routing of decode
#                    rounds (8 and 16 streams, plain and speculative), cold L2, scale codes of the checkpoint
#   5 selftest       mx_ref --gemm-selftest with MX_REF=1 and with the fast kernels
#   6 e2e            prefill dumps with MX_REF=1 and with the fast kernels, chunks of 256 and 2,048 rows, with the
#                    default expert weight definition (hf); then chunk 256 with --expert-weights exact.
#                    PASS needs both: (a) all arrays of the two dump files are byte-equal (the compare of
#                    tools/card_stage3.sh; tools/compare_logits.py runs too, but only for its report: it compares
#                    numbers on the common top-64 indexes and does not see a swap at rank 64 or a NaN row);
#                    (b) the counter line of the fast run shows that each fast GEMM kernel did calls, with 0
#                    reference launches (fallback_*) and 0 calls given to version 1 (v2_to_v1). On a difference,
#                    the dumps are made again with one fast kernel on at a time, to find the kernel.
#   7 profile        mx_ref --profile with MX_REF=1 and with the fast kernels (chunk 256), with the launch counters
#                    (the counter check of step 6)
# Device memory: below 30 GiB (limit of mx_ref). Exit code 0: steps 1 to 7 passed.
# Time limits in seconds can be changed with the variables T_BUILD, T_CTEST, T_QUICK, T_FULL, T_REF, T_FAST.
# --selftest: no card and no build. Runs the two check programs of step 6 on small good and bad inputs (needs
# python3 with numpy). Exit code 0: each check gave the expected verdict.
set -u
SELFTEST=0
if [ "${1:-}" = "--selftest" ]; then
  SELFTEST=1; O=${2:-$(mktemp -d)}; B=""; M=""; IDS=""
else
  B=${1:?build dir}; M=${2:?model dir}; IDS=${3:?token id file}; O=${4:-$B/card_stage2}
fi
T=$(cd "$(dirname "$0")" && pwd)
SRC=$(dirname "$T")
T_BUILD=${T_BUILD:-1800}; T_CTEST=${T_CTEST:-600}; T_QUICK=${T_QUICK:-300}; T_FULL=${T_FULL:-1800}; T_REF=${T_REF:-1800}; T_FAST=${T_FAST:-900}
mkdir -p "$O"
SUMMARY="$O/summary.txt"
: > "$SUMMARY"
fail=0

# The two check programs of step 6 (files in OUT_DIR, so that the self test runs the same code).
# check_npz.py A B TAG: exit 0 when all arrays of the two dump files (but "meta") have equal types, shapes and
# bytes.
cat > "$O/check_npz.py" <<'CHECK_NPZ'
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
keys = sorted(k for k in set(a.files) | set(b.files) if k != "meta")
same = {k: bool(k in a.files and k in b.files and a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes())
        for k in keys}
ok = bool(keys) and all(same.values())
print(sys.argv[3] + ": all arrays byte-equal:", ok, same)
sys.exit(0 if ok else 1)
CHECK_NPZ
# check_counters.py LOG TAG KERNEL...: reads the last counter line (MX_FAST_STATS=1) of LOG. Exit 0 when each
# named kernel (DENSE, EXPERT_NVFP4, EXPERT_MXFP8) did calls and fast launches, and no named kernel has a
# reference launch (fallback_*) or a call given to version 1 (v2_to_v1). A log with no counter line fails.
cat > "$O/check_counters.py" <<'CHECK_COUNTERS'
import json, sys
log, tag, kernels = sys.argv[1], sys.argv[2], sys.argv[3:]
line = None
for l in open(log, errors="replace"):
    i = l.find('{"mx_fast_stats"')
    if i >= 0:
        line = l[i:]
if line is None:
    print(tag + ": counters: FAIL (no counter line in " + log + ")")
    sys.exit(1)
try:
    d = json.loads(line)
except ValueError:
    print(tag + ": counters: FAIL (the counter line is not JSON)")
    sys.exit(1)
bad = []
for k in kernels:
    c = d.get(k)
    if not isinstance(c, dict):
        bad.append(k + ": no counters")
        continue
    launches = sum(v for n, v in c.items() if n.startswith("launches_"))
    fallbacks = {n: v for n, v in c.items() if n.startswith("fallback_") and v}
    if c.get("calls", 0) <= 0 or launches <= 0:
        bad.append("%s: 0 fast launches (calls %s)" % (k, c.get("calls")))
    if fallbacks:
        bad.append("%s: reference launches %s" % (k, fallbacks))
    if c.get("v2_to_v1", 0):
        bad.append("%s: v2_to_v1 %s" % (k, c.get("v2_to_v1")))
print(tag + ": counters: " + ("PASS" if not bad else "FAIL (" + "; ".join(bad) + ")"))
sys.exit(1 if bad else 0)
CHECK_COUNTERS
# counters LOG TAG KERNEL...: 0 when the counter line of the run is good (check_counters.py).
counters() {
  python3 "$O/check_counters.py" "$@" | tee -a "$SUMMARY"
  return "${PIPESTATUS[0]}"
}
ALL_KERNELS="DENSE EXPERT_NVFP4 EXPERT_MXFP8"

if [ $SELFTEST = 1 ]; then
  st=0
  # expect WANT_RC COMMAND...: the check must end with this exit code.
  expect() {
    local want=$1; shift
    "$@" > "$O/selftest.out" 2>&1
    local rc=$?
    cat "$O/selftest.out" >> "$SUMMARY"
    if [ $rc = "$want" ]; then echo "selftest ok   (rc=$rc): $(tail -1 "$O/selftest.out" | cut -c1-150)"
    else echo "selftest FAIL (rc=$rc, want $want): $*"; st=1; fi
  }
  python3 - "$O" <<'SELFTEST_DATA' || { echo "card_stage2 selftest: FAIL (python3 with numpy is necessary)"; exit 1; }
import sys
import numpy as np
o = sys.argv[1]
v = np.arange(12, dtype=np.float32).reshape(3, 4)
i = np.arange(12, dtype=np.int32).reshape(3, 4)
np.savez(o + "/st_a.npz", top_values=v, top_index=i, meta=np.array("run a"))
np.savez(o + "/st_same.npz", top_values=v.copy(), top_index=i.copy(), meta=np.array("run b"))
w = v.copy()
w.view(np.uint32)[2, 3] ^= 1                      # one value, one bit
np.savez(o + "/st_bit.npz", top_values=w, top_index=i, meta=np.array("x"))
j = i.copy()
j[0, 3] = 99                                      # another index at the last rank
np.savez(o + "/st_index.npz", top_values=v, top_index=j, meta=np.array("x"))
n = v.copy()
n[1, :] = np.nan
n2 = n.copy()
n2.view(np.uint32)[1, 0] ^= 1                     # NaN rows with different bits
np.savez(o + "/st_nan1.npz", top_values=n, top_index=i)
np.savez(o + "/st_nan2.npz", top_values=n2, top_index=i)
np.savez(o + "/st_short.npz", top_values=v)       # an array is absent
k = ('"%s": {"on": 1, "calls": %d, "launches_wide": 0, "launches_square": %d, "launches_wide2": %d, "launches_mid2": 0, '
     '"launches_big2": 0, "v2_to_v1": %d, "fallback_switch": 0, "fallback_shape": %d, "fallback_align": 0, "fallback_wdef": %d}')
good = (5, 0, 5, 0, 0, 0)
def line(d=good, nv=good, m=good):
    return ('text before {"mx_fast_stats": 1, "MX_REF": 0, "MX_FAST_IMPL": 2, "nv16_calls": 3, ' +
            ", ".join([k % (("DENSE",) + d), k % (("EXPERT_NVFP4",) + nv), k % (("EXPERT_MXFP8",) + m)]) + "}\n")
open(o + "/st_good.log", "w").write("x\n" + line((0, 0, 0, 0, 0, 0)) + line())   # the LAST counter line counts
open(o + "/st_nolaunch.log", "w").write(line(nv=(0, 0, 0, 0, 0, 0)))             # a kernel with 0 launches
open(o + "/st_fallback.log", "w").write(line(nv=(5, 0, 5, 0, 0, 2)))             # fallback_wdef 2
open(o + "/st_shape.log", "w").write(line(d=(5, 0, 5, 0, 1, 0)))                 # fallback_shape 1
open(o + "/st_v1.log", "w").write(line(m=(5, 5, 0, 5, 0, 0)))                    # v2_to_v1 5: version 1 ran
open(o + "/st_none.log", "w").write("no counter line\n")
SELFTEST_DATA
  expect 0 python3 "$O/check_npz.py" "$O/st_a.npz" "$O/st_same.npz" same
  expect 1 python3 "$O/check_npz.py" "$O/st_a.npz" "$O/st_bit.npz" one_bit
  expect 1 python3 "$O/check_npz.py" "$O/st_a.npz" "$O/st_index.npz" index_at_last_rank
  expect 1 python3 "$O/check_npz.py" "$O/st_nan1.npz" "$O/st_nan2.npz" nan_bits
  expect 0 python3 "$O/check_npz.py" "$O/st_nan1.npz" "$O/st_nan1.npz" nan_same
  expect 1 python3 "$O/check_npz.py" "$O/st_a.npz" "$O/st_short.npz" absent_array
  expect 0 python3 "$O/check_counters.py" "$O/st_good.log" good $ALL_KERNELS
  expect 1 python3 "$O/check_counters.py" "$O/st_nolaunch.log" no_launch $ALL_KERNELS
  expect 0 python3 "$O/check_counters.py" "$O/st_nolaunch.log" no_launch_not_named DENSE EXPERT_MXFP8
  expect 1 python3 "$O/check_counters.py" "$O/st_fallback.log" fallback $ALL_KERNELS
  expect 1 python3 "$O/check_counters.py" "$O/st_shape.log" fallback_shape $ALL_KERNELS
  expect 1 python3 "$O/check_counters.py" "$O/st_v1.log" v2_to_v1 $ALL_KERNELS
  expect 1 python3 "$O/check_counters.py" "$O/st_none.log" no_line $ALL_KERNELS
  echo "card_stage2 selftest: $([ $st = 0 ] && echo PASS || echo FAIL) (13 checks; files in $O)"
  exit $st
fi

# step NAME LIMIT_SECONDS LOG COMMAND...: runs the command with a hard time limit; all output goes to the log.
step() {
  local name=$1 limit=$2 log=$3; shift 3
  local t0=$SECONDS
  timeout --signal=TERM --kill-after=30 "$limit" "$@" > "$log" 2>&1
  local rc=$?
  local state=PASS
  [ $rc -ne 0 ] && state="FAIL(rc=$rc)"
  [ $rc -eq 124 ] && state="TIMEOUT(${limit}s)"
  [ $rc -eq 137 ] && state="KILLED(${limit}s)"
  echo "$name: $state time=$((SECONDS - t0))s log=$log" | tee -a "$SUMMARY"
  return $rc
}

echo "== 1 build"
GEN=""; command -v ninja > /dev/null 2>&1 && GEN="-G Ninja"
step build_configure "$T_BUILD" "$O/1_configure.log" cmake -S "$SRC" -B "$B" $GEN -DCMAKE_BUILD_TYPE=Release || fail=1
step build "$T_BUILD" "$O/1_build.log" cmake --build "$B" -j 16 || fail=1
grep -n -i "warning" "$O/1_build.log" | head -20 > "$O/1_build_warnings.txt"
echo "build warnings: $(wc -l < "$O/1_build_warnings.txt") (first 20 in $O/1_build_warnings.txt)" | tee -a "$SUMMARY"
if [ ! -x "$B/mx_bench_kernels" ] || [ ! -x "$B/mx_ref" ]; then
  echo "card_stage2: FAIL (no binaries; see $O/1_build.log)" | tee -a "$SUMMARY"
  exit 1
fi

echo "== 2 ctest"
step ctest "$T_CTEST" "$O/2_ctest.log" ctest --test-dir "$B" --output-on-failure || fail=1

echo "== 3 kernel benchmark, quick (bit equality on small shapes)"
step bench_quick "$T_QUICK" "$O/3_bench_quick.jsonl" "$B/mx_bench_kernels" --quick || fail=1
grep '"summary"' "$O/3_bench_quick.jsonl" | tee -a "$SUMMARY"

echo "== 4 kernel benchmark, production shapes"
step bench_full "$T_FULL" "$O/4_bench_full.jsonl" "$B/mx_bench_kernels" --reps 5 || fail=1
grep '"summary"' "$O/4_bench_full.jsonl" | tee -a "$SUMMARY"
python3 - "$O/4_bench_full.jsonl" <<'PY' | tee -a "$SUMMARY"
import json, sys
print("kernel case tokens rows shape bit_equal fast_ms ref_ms speedup floor_ms limit pct_of_floor")
for line in open(sys.argv[1]):
    line = line.strip()
    if not line.startswith("{"):
        continue
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if "case" not in r:
        continue
    print(r["kernel"], r["case"], r["tokens"], r["rows"], r.get("shape", "?"), r["bit_equal"], "%.3f" % r["fast_ms"], "%.3f" % r["ref_ms"],
          "%.1f" % r["speedup"], "%.3f" % r["floor_ms"], r["limit"], "%.0f" % r["pct_of_floor"])
PY

echo "== 4b kernel benchmark, decode-round routing (cold L2, scale codes of the checkpoint)"
step bench_decode "$T_FULL" "$O/4b_bench_decode.jsonl" "$B/mx_bench_kernels" --decode --nv-codes real --cold --rounds 20 || fail=1
grep '"summary"' "$O/4b_bench_decode.jsonl" | tee -a "$SUMMARY"

echo "== 5 GEMM self test, reference and fast"
step selftest_ref "$T_FAST" "$O/5_selftest_ref.log" env MX_REF=1 "$B/mx_ref" --model "$M" --chunk 16 --max-ctx 1024 --gemm-selftest || fail=1
step selftest_fast "$T_FAST" "$O/5_selftest_fast.log" env MX_FAST_STATS=1 "$B/mx_ref" --model "$M" --chunk 16 --max-ctx 1024 --gemm-selftest || fail=1
grep -h "gemm_selftest" "$O/5_selftest_ref.log" "$O/5_selftest_fast.log" | tee -a "$SUMMARY"

# dump TAG CHUNK LIMIT MAXCTX [VAR=VALUE...]: one logit dump with the given environment. DUMP_EXTRA: more
# arguments of mx_ref.
DUMP_EXTRA=""
dump() {
  local tag=$1 chunk=$2 lim=$3 ctx=$4; shift 4
  local limit=$T_FAST; [ "${1:-}" = "MX_REF=1" ] && limit=$T_REF
  step "dump_$tag" "$limit" "$O/6_dump_$tag.log" env MX_FAST_STATS=1 "$@" "$B/mx_ref" --model "$M" --chunk "$chunk" --max-ctx "$ctx" \
    --dump-logits "$IDS" --limit "$lim" --out "$O/dump_$tag.npz" $DUMP_EXTRA
}
# same A B TAG: 0 when all arrays of the two dump files are byte-equal (check_npz.py). The report of
# tools/compare_logits.py (values on the common top-64 indexes) is printed too; it does not decide.
same() {
  local a=$1 b=$2 tag=$3
  if step "compare_$tag" 600 "$O/6_compare_$tag.log" python3 "$T/compare_logits.py" "$O/dump_$a.npz" "$O/dump_$b.npz" --rows 3 --json "$O/6_compare_$tag.json"; then
    python3 - "$O/6_compare_$tag.json" "$tag" <<'PY' | tee -a "$SUMMARY"
import json, sys
t = json.load(open(sys.argv[1]))["totals"]
print(f"{sys.argv[2]}: report of compare_logits.py: max |logit difference| {t['max_abs_logit_diff']:.3e}; top-1 different {t['top1_different']}")
PY
  fi
  python3 "$O/check_npz.py" "$O/dump_$a.npz" "$O/dump_$b.npz" "$tag" 2>&1 | tail -1 | tee -a "$SUMMARY"
  return "${PIPESTATUS[0]}"
}

echo "== 6 end-to-end prefill: fast kernels against the reference path"
for cfg in "256 768 2048" "2048 2304 4096"; do
  set -- $cfg; chunk=$1; lim=$2; ctx=$3
  dump "ref_c$chunk" "$chunk" "$lim" "$ctx" MX_REF=1 || fail=1
  dump "fast_c$chunk" "$chunk" "$lim" "$ctx" || fail=1
  if ! same "ref_c$chunk" "fast_c$chunk" "c${chunk}_ref_fast"; then
    fail=1
    # Find the kernel: one fast kernel on at a time.
    dump "dense_c$chunk" "$chunk" "$lim" "$ctx" MX_FAST_EXPERT_NVFP4=0 MX_FAST_EXPERT_MXFP8=0
    same "ref_c$chunk" "dense_c$chunk" "c${chunk}_ref_dense_only"
    dump "nvfp4_c$chunk" "$chunk" "$lim" "$ctx" MX_FAST_DENSE=0 MX_FAST_EXPERT_MXFP8=0
    same "ref_c$chunk" "nvfp4_c$chunk" "c${chunk}_ref_nvfp4_only"
    dump "mxfp8_c$chunk" "$chunk" "$lim" "$ctx" MX_FAST_DENSE=0 MX_FAST_EXPERT_NVFP4=0
    same "ref_c$chunk" "mxfp8_c$chunk" "c${chunk}_ref_mxfp8_only"
  fi
  grep -h "mx_fast_stats" "$O/6_dump_fast_c$chunk.log" | tail -1 | tee -a "$SUMMARY"
  # The fast run must use each fast GEMM kernel: no reference launch and no version 1 launch.
  counters "$O/6_dump_fast_c$chunk.log" "c${chunk}_fast" $ALL_KERNELS || fail=1
  grep -h "dump_logits:" "$O/6_dump_ref_c$chunk.log" "$O/6_dump_fast_c$chunk.log" | tee -a "$SUMMARY"
done

echo "== 6b end-to-end prefill with --expert-weights exact (chunk 256)"
DUMP_EXTRA="--expert-weights exact"
dump "refx_c256" 256 768 2048 MX_REF=1 || fail=1
dump "fastx_c256" 256 768 2048 || fail=1
same "refx_c256" "fastx_c256" "c256_exact_ref_fast" || fail=1
grep -h "mx_fast_stats" "$O/6_dump_fastx_c256.log" | tail -1 | tee -a "$SUMMARY"
counters "$O/6_dump_fastx_c256.log" "c256_exact_fast" $ALL_KERNELS || fail=1
DUMP_EXTRA=""

echo "== 7 profile (chunk 256): reference and fast"
step profile_ref "$T_FAST" "$O/7_profile_ref.log" env MX_REF=1 "$B/mx_ref" --model "$M" --chunk 256 --max-ctx 2048 --profile "$IDS" \
  --profile-json "$O/7_profile_ref.json"
step profile_fast "$T_FAST" "$O/7_profile_fast.log" env MX_FAST_STATS=1 "$B/mx_ref" --model "$M" --chunk 256 --max-ctx 2048 --profile "$IDS" \
  --profile-json "$O/7_profile_fast.json"
grep -h -E "^(experts_gate_up|experts_down|attn_proj|controllers|router|profiled_wall|unprofiled_wall|prefill_tokens_per_s)" \
  "$O/7_profile_ref.log" | sed 's/^/ref  /' | tee -a "$SUMMARY"
grep -h -E "^(experts_gate_up|experts_down|attn_proj|controllers|router|profiled_wall|unprofiled_wall|prefill_tokens_per_s)" \
  "$O/7_profile_fast.log" | sed 's/^/fast /' | tee -a "$SUMMARY"
counters "$O/7_profile_fast.log" "profile_fast" $ALL_KERNELS || fail=1

echo "card_stage2: $([ $fail = 0 ] && echo PASS || echo FAIL) (summary: $SUMMARY)" | tee -a "$SUMMARY"
exit $fail
