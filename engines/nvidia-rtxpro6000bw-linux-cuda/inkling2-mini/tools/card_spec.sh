#!/bin/bash
# Card tests of the draft model and of lossless speculation on the reference path (docs/DRAFT_MODEL.md, section 8).
# They need the device and the official checkpoint (model-00001-of-00001.safetensors and mtp.safetensors).
# Usage: tools/card_spec.sh BUILD_DIR MODEL_DIR OUT_DIR IDS1.json IDS2.json IDS3.json IDS4.json IDS5.json
#   BUILD_DIR  build directory (it is configured here if it has no CMakeCache.txt); the main CMakeLists.txt must
#              have the line include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spec.cmake)
#   MODEL_DIR  directory with the two safetensors files
#   OUT_DIR    logs and results (one file per step)
#   IDS*.json  token id files of 5 different prompts (tools/make_token_ids.py), each with SPEC_LIMIT tokens or more
# Steps (each has a hard timeout; the output of each step is in OUT_DIR):
#   0. build of mx_spec and the host tests of the speculation logic; run of these host tests
#   1. loader of the draft model: checksum of each tensor on the device against the file
#   2. for each prompt: generation with speculation (greedy) against plain greedy generation, token by token;
#      also: the logits of each kept row in the verify call against the call of one row (bit-equal)
#   3. acceptance length statistics over all prompts
# Environment: SPEC_N (new tokens per prompt, default 48), SPEC_LIMIT (prompt tokens, default 200),
#   SPEC_MAX_CTX (default 2048), T_BUILD (default 2400 s), T_STEP (default 1500 s per run), SPEC_MIN_PROMPTS (default 5).
# Exit code 0: all hard checks passed.
set -u
B=${1:?build dir}; M=${2:?model dir}; O=${3:?output dir}
shift 3
T=$(cd "$(dirname "$0")" && pwd)
E=$(dirname "$T")
N=${SPEC_N:-48}; LIMIT=${SPEC_LIMIT:-200}; CTX=${SPEC_MAX_CTX:-2048}
T_BUILD=${T_BUILD:-2400}; T_STEP=${T_STEP:-1500}; MINP=${SPEC_MIN_PROMPTS:-5}
mkdir -p "$O" || exit 2
fail=0

# step NAME SECONDS COMMAND...: runs the command with a hard timeout; the output goes to OUT_DIR/NAME.log.
step() {
    local name=$1 secs=$2
    shift 2
    local t0=$SECONDS
    timeout -k 10 "$secs" "$@" > "$O/$name.log" 2>&1
    local rc=$?
    local what=ok
    [ $rc -ne 0 ] && what="FAILED rc=$rc"
    [ $rc -eq 124 ] && what="TIMEOUT after ${secs}s"
    echo "step $name: $what ($((SECONDS - t0)) s, log $O/$name.log)"
    return $rc
}

echo "== 0 build"
if [ ! -f "$B/CMakeCache.txt" ]; then
    step 0_configure 600 cmake -S "$E" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release || fail=1
fi
if ! grep -q "cmake/spec.cmake" "$E/CMakeLists.txt"; then
    echo "the main CMakeLists.txt does not include cmake/spec.cmake"
    fail=1
fi
step 0_build "$T_BUILD" cmake --build "$B" --target mx_spec test_spec_accept test_spec_rollback test_spec_round test_spec_draft_math || fail=1
step 0_host_tests 600 ctest --test-dir "$B" -R "^spec_" --output-on-failure || fail=1
tail -3 "$O/0_host_tests.log"
if [ ! -x "$B/mx_spec" ]; then
    echo "card_spec: FAIL (no mx_spec binary)"
    exit 1
fi

echo "== 1 loader checksum of the draft model"
step 1_draft_checksum "$T_STEP" "$B/mx_spec" --model "$M" --draft-checksum || fail=1
tail -1 "$O/1_draft_checksum.log"
grep -q "mismatches=0 " "$O/1_draft_checksum.log" || fail=1

echo "== 2 speculation against plain greedy generation"
if [ $# -lt "$MINP" ]; then
    echo "need $MINP token id files, got $#"
    fail=1
fi
i=0
for ids in "$@"; do
    i=$((i + 1))
    step "2_spec_test_$i" "$T_STEP" "$B/mx_spec" --model "$M" --max-ctx "$CTX" --chunk 256 --spec-test "$ids" --limit "$LIMIT" --n "$N" \
        --out-json "$O/spec_$i.json" || fail=1
    grep -E "^(spec_test|spec):" "$O/2_spec_test_$i.log"
    grep -q "^spec_test: PASS" "$O/2_spec_test_$i.log" || fail=1
done

echo "== 3 acceptance length statistics"
step 3_accept_stats 120 python3 - "$O" "$i" <<'PY' || fail=1
import json, sys
o, n = sys.argv[1], int(sys.argv[2])
hist = [0] * 8
tot = {"rounds": 0, "drafted": 0, "accepted": 0, "emitted": 0, "verify_row_checks": 0, "verify_row_diffs": 0}
per = []
for i in range(1, n + 1):
    r = json.load(open(f"{o}/spec_{i}.json"))
    for k in tot:
        tot[k] += r[k]
    for k, v in enumerate(r["accept_hist"]):
        hist[k] += v
    per.append({"prompt": i, "first_diff": r["first_diff"], "rounds": r["rounds"], "tokens_per_round": r["tokens_per_round"]})
out = dict(tot)
out["accept_hist"] = hist
out["tokens_per_round"] = tot["emitted"] / tot["rounds"] if tot["rounds"] else 0.0
out["accept_rate"] = tot["accepted"] / tot["drafted"] if tot["drafted"] else 0.0
out["per_prompt"] = per
json.dump(out, open(f"{o}/accept_summary.json", "w"), indent=1)
print("prompts:", n)
print("stream rounds by kept drafts (0..7):", hist)
print("tokens per round: %.3f   accept rate: %.3f   rounds: %d" % (out["tokens_per_round"], out["accept_rate"], tot["rounds"]))
print("kept rows checked against the call of one row: %d, different: %d" % (tot["verify_row_checks"], tot["verify_row_diffs"]))
sys.exit(0 if all(p["first_diff"] < 0 for p in per) and tot["verify_row_diffs"] == 0 and tot["rounds"] > 0 else 1)
PY
cat "$O/3_accept_stats.log"

echo "card_spec: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
