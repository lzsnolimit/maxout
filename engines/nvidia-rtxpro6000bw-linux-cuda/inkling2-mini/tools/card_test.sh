#!/bin/bash
# Card tests of the reference path: the checks that need the device and the official checkpoint.
# Usage: tools/card_test.sh BUILD_DIR MODEL_DIR IDS.json [OUT_DIR]
#   BUILD_DIR  build directory with mx_ref
#   MODEL_DIR  directory with model-00001-of-00001.safetensors
#   IDS.json   token id file with 600 tokens or more (tools/make_token_ids.py)
# Tests:
#   1. loader: checksum of each tensor on the device against the file (bit-equal copy)
#   2. tensor-core GEMM against the scalar check GEMM; no change of bits with the row or column position (H1)
#   3. chunk split: the logit dumps with prefill chunks of 256, 64 and 1 rows (1 row = decode rounds) agree;
#      "bit-equal" is reported, a difference is reported with its size (it is not a failure of the reference
#      definition, it shows that the output depends on the split)
#   4. greedy generation after a chunked prefill gives the same ids as the teacher-forced top-1 on these ids
# Device memory: below 30 GiB (the engine refuses a larger plan). Exit code 0: all hard checks passed.
set -u
B=${1:?build dir}; M=${2:?model dir}; IDS=${3:?token id file}; O=${4:-$B/card_test}
T=$(dirname "$0")
mkdir -p "$O"
fail=0
echo "== 1 loader checksum"
"$B/mx_ref" --model "$M" --chunk 16 --max-ctx 1024 --checksum --checksum-out "$O/checksum.txt" | tee "$O/1_checksum.log" | tail -12
grep -q "result=PASS" "$O/1_checksum.log" || fail=1
echo "== 2 GEMM self test"
"$B/mx_ref" --model "$M" --chunk 16 --max-ctx 1024 --gemm-selftest | tee "$O/2_selftest.log" | tail -2
grep -q "result=PASS" "$O/2_selftest.log" || fail=1
echo "== 3 chunk split"
for c in 256 64 1; do
  lim=600; [ "$c" = 1 ] && lim=160
  "$B/mx_ref" --model "$M" --chunk $c --max-ctx 2048 --dump-logits "$IDS" --limit $lim --out "$O/dump_c$c.npz" | tail -1 | tee "$O/3_dump_c$c.log"
done
python3 "$T/compare_logits.py" "$O/dump_c256.npz" "$O/dump_c64.npz" --rows 3 --json "$O/3_c256_c64.json" | tee "$O/3_c256_c64.log" | tail -14
python3 "$T/compare_logits.py" "$O/dump_c256.npz" "$O/dump_c1.npz" --prefix --rows 3 --json "$O/3_c256_c1.json" | tee "$O/3_c256_c1.log" | tail -14
python3 - "$O" <<'PY' || fail=1
import json, sys
o = sys.argv[1]
bad = 0
for name in ("3_c256_c64.json", "3_c256_c1.json"):
    t = json.load(open(f"{o}/{name}"))["totals"]
    bit = t["max_abs_logit_diff"] == 0.0 and t["top1_different"] == 0
    print(f"{name}: bit-equal top-k logits: {bit}; max |logit difference| {t['max_abs_logit_diff']:.3e}; top-1 different {t['top1_different']}")
    if t["max_abs_logit_diff"] > 0.05:
        bad = 1
sys.exit(bad)
PY
echo "== 4 greedy generation against teacher-forced top-1"
python3 - "$IDS" "$O" <<'PY'
import json, sys
ids = json.load(open(sys.argv[1]))[:200]
json.dump(ids, open(sys.argv[2] + "/ids200.json", "w"))
PY
"$B/mx_ref" --model "$M" --chunk 64 --max-ctx 2048 --generate "$O/ids200.json" --n 24 --out-ids "$O/gen.txt" | tee "$O/4_generate.log" | tail -2
python3 - "$O" <<'PY' || fail=1
import json, subprocess, sys
o = sys.argv[1]
ids = json.load(open(o + "/ids200.json"))
gen = [int(x) for x in open(o + "/gen.txt").read().split()]
json.dump(ids + gen, open(o + "/ids_gen.json", "w"))
PY
"$B/mx_ref" --model "$M" --chunk 256 --max-ctx 2048 --dump-logits "$O/ids_gen.json" --out "$O/dump_gen.npz" | tail -1
python3 - "$O" <<'PY' || fail=1
import sys
import numpy as np
o = sys.argv[1]
z = np.load(o + "/dump_gen.npz")
gen = [int(x) for x in open(o + "/gen.txt").read().split()]
top1 = z["topk_idx"][199:199 + len(gen), 0].tolist()
same = top1 == gen
print("generation equals teacher-forced top-1:", same)
sys.exit(0 if same else 1)
PY
echo "card_test: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
