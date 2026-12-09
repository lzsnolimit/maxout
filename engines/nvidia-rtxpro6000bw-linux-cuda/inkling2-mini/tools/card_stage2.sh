#!/bin/bash
# Card checks of stage 2 (the first fast kernels of the product path, docs/PRODUCT_PATH.md).
# Usage: tools/card_stage2.sh BUILD_DIR MODEL_DIR IDS.json [OUT_DIR]
#   BUILD_DIR  build directory (made by step 1)
#   MODEL_DIR  directory with model-00001-of-00001.safetensors
#   IDS.json   token id file with 2,304 tokens or more (tools/make_token_ids.py)
#   OUT_DIR    logs and dumps (default BUILD_DIR/card_stage2)
# Steps (each one has a hard time limit and a log file in OUT_DIR; a step that fails does not stop the later
# steps that do not need it):
#   1 build          cmake configure and build, all targets
#   2 ctest          host tests (with the KV pool, the fast plan and the kernel emulation)
#   3 bench_quick    mx_bench_kernels --quick: fast kernels against reference kernels, small shapes, bit equality
#   4 bench_full     mx_bench_kernels: production shapes, bit equality, time, percent of floor (JSON lines)
#   5 selftest       mx_ref --gemm-selftest with MX_REF=1 and with the fast kernels
#   6 e2e            prefill dumps with MX_REF=1 and with the fast kernels, chunks of 256 and 2,048 rows;
#                    tools/compare_logits.py must report bit-equal top-64 logits. On a difference, the dumps are
#                    made again with one fast kernel on at a time, to find the kernel.
#   7 profile        mx_ref --profile with MX_REF=1 and with the fast kernels (chunk 256), with the launch counters
# Device memory: below 30 GiB (limit of mx_ref). Exit code 0: steps 1 to 6 passed.
# Time limits in seconds can be changed with the variables T_BUILD, T_CTEST, T_QUICK, T_FULL, T_REF, T_FAST.
set -u
B=${1:?build dir}; M=${2:?model dir}; IDS=${3:?token id file}; O=${4:-$B/card_stage2}
T=$(cd "$(dirname "$0")" && pwd)
SRC=$(dirname "$T")
T_BUILD=${T_BUILD:-1800}; T_CTEST=${T_CTEST:-600}; T_QUICK=${T_QUICK:-300}; T_FULL=${T_FULL:-1800}; T_REF=${T_REF:-1800}; T_FAST=${T_FAST:-900}
mkdir -p "$O"
SUMMARY="$O/summary.txt"
: > "$SUMMARY"
fail=0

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
print("kernel case tokens rows bit_equal fast_ms ref_ms speedup floor_ms limit pct_of_floor")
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
    print(r["kernel"], r["case"], r["tokens"], r["rows"], r["bit_equal"], "%.3f" % r["fast_ms"], "%.3f" % r["ref_ms"],
          "%.1f" % r["speedup"], "%.3f" % r["floor_ms"], r["limit"], "%.0f" % r["pct_of_floor"])
PY

echo "== 5 GEMM self test, reference and fast"
step selftest_ref "$T_FAST" "$O/5_selftest_ref.log" env MX_REF=1 "$B/mx_ref" --model "$M" --chunk 16 --max-ctx 1024 --gemm-selftest || fail=1
step selftest_fast "$T_FAST" "$O/5_selftest_fast.log" env MX_FAST_STATS=1 "$B/mx_ref" --model "$M" --chunk 16 --max-ctx 1024 --gemm-selftest || fail=1
grep -h "gemm_selftest" "$O/5_selftest_ref.log" "$O/5_selftest_fast.log" | tee -a "$SUMMARY"

# dump TAG CHUNK LIMIT MAXCTX [VAR=VALUE...]: one logit dump with the given environment.
dump() {
  local tag=$1 chunk=$2 lim=$3 ctx=$4; shift 4
  local limit=$T_FAST; [ "${1:-}" = "MX_REF=1" ] && limit=$T_REF
  step "dump_$tag" "$limit" "$O/6_dump_$tag.log" env MX_FAST_STATS=1 "$@" "$B/mx_ref" --model "$M" --chunk "$chunk" --max-ctx "$ctx" \
    --dump-logits "$IDS" --limit "$lim" --out "$O/dump_$tag.npz"
}
# same A B TAG: 0 when the two dumps have bit-equal top-64 logits.
same() {
  local a=$1 b=$2 tag=$3
  step "compare_$tag" 600 "$O/6_compare_$tag.log" python3 "$T/compare_logits.py" "$O/dump_$a.npz" "$O/dump_$b.npz" --rows 3 --json "$O/6_compare_$tag.json" || return 1
  python3 - "$O/6_compare_$tag.json" "$tag" <<'PY' | tee -a "$SUMMARY"
import json, sys
t = json.load(open(sys.argv[1]))["totals"]
bit = t["max_abs_logit_diff"] == 0.0 and t["top1_different"] == 0
print(f"{sys.argv[2]}: bit-equal top-64 logits: {bit}; max |logit difference| {t['max_abs_logit_diff']:.3e}; top-1 different {t['top1_different']}")
sys.exit(0 if bit else 1)
PY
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
  grep -h "dump_logits:" "$O/6_dump_ref_c$chunk.log" "$O/6_dump_fast_c$chunk.log" | tee -a "$SUMMARY"
done

echo "== 7 profile (chunk 256): reference and fast"
step profile_ref "$T_FAST" "$O/7_profile_ref.log" env MX_REF=1 "$B/mx_ref" --model "$M" --chunk 256 --max-ctx 2048 --profile "$IDS" \
  --profile-json "$O/7_profile_ref.json"
step profile_fast "$T_FAST" "$O/7_profile_fast.log" env MX_FAST_STATS=1 "$B/mx_ref" --model "$M" --chunk 256 --max-ctx 2048 --profile "$IDS" \
  --profile-json "$O/7_profile_fast.json"
grep -h -E "^(experts_gate_up|experts_down|attn_proj|controllers|router|profiled_wall|unprofiled_wall|prefill_tokens_per_s)" \
  "$O/7_profile_ref.log" | sed 's/^/ref  /' | tee -a "$SUMMARY"
grep -h -E "^(experts_gate_up|experts_down|attn_proj|controllers|router|profiled_wall|unprofiled_wall|prefill_tokens_per_s)" \
  "$O/7_profile_fast.log" | sed 's/^/fast /' | tee -a "$SUMMARY"

echo "card_stage2: $([ $fail = 0 ] && echo PASS || echo FAIL) (summary: $SUMMARY)" | tee -a "$SUMMARY"
exit $fail
