#!/bin/bash
# Card checks of stage 3 (node P2: the fast node kernels outside the GEMM kernels, docs/idea-log-P2.md).
# Usage: tools/card_stage3.sh BUILD_DIR MODEL_DIR IDS.json [OUT_DIR]
#   BUILD_DIR  build directory (made by step 1; the main CMakeLists.txt must include cmake/p2.cmake)
#   MODEL_DIR  directory with model-00001-of-00001.safetensors
#   IDS.json   token id file with 8,257 tokens or more (tools/make_token_ids.py)
#   OUT_DIR    logs and dumps (default BUILD_DIR/card_stage3)
# Steps (each one has a hard time limit and a log file in OUT_DIR):
#   1 build     cmake configure and build
#   2 ctest     host tests (with fast_nodes_emu)
#   3 compare   MX_FAST_CHECK=1 at chunks of 256, 2,048 and 8,192 rows: each fast node kernel against its
#               reference kernel on the same input, on the device; the count of different values must be 0
#   4 e2e       prefill dumps with MX_REF=1 and with all fast kernels, chunks of 256 and 2,048 rows (the first
#               has 3 chunks, so the caches and the rings are read); all arrays must be byte-equal
#   5 timeline  mx_ref --profile, P2 switches off against on, REPS times in turn, at 256, 2,048 and 8,192 rows.
#               A run counts as clean only when no other compute process is on the card before and after it;
#               the summary gives the minimum of the clean runs and of all runs.
# Device memory: below 30 GiB (MX_LOGIT_ROWS=1 in steps 3 and 5: a prefill needs the logits of one row).
# Variables: SIZES (default "256 2048 8192"), REPS (default 3), T_BUILD, T_RUN (seconds).
# Exit code 0: steps 1 to 4 passed.
set -u
B=${1:?build dir}; M=${2:?model dir}; IDS=${3:?token id file}; O=${4:-$B/card_stage3}
T=$(cd "$(dirname "$0")" && pwd)
SRC=$(dirname "$T")
SIZES=${SIZES:-"256 2048 8192"}; REPS=${REPS:-3}; T_BUILD=${T_BUILD:-1800}; T_RUN=${T_RUN:-1200}
NAMES="ATTN CONV ACT QR KV MIX CTRL"
OFF=""; for n in $NAMES; do OFF="$OFF MX_FAST_$n=0"; done
mkdir -p "$O"
SUMMARY="$O/summary.txt"; : > "$SUMMARY"; : > "$O/states.txt"
fail=0
say() { echo "$*" | tee -a "$SUMMARY"; }
apps() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';'; }
# step NAME LIMIT LOG [VAR=VALUE...] -- COMMAND...: one command with a hard time limit and the clean check.
step() {
  local name=$1 limit=$2 log=$3; shift 3
  local envs=()
  while [ "${1:-}" != "--" ]; do envs+=("$1"); shift; done
  shift
  local before; before=$(apps)
  local t0=$SECONDS
  timeout --signal=TERM --kill-after=30 "$limit" env "${envs[@]}" "$@" > "$log" 2>&1
  local rc=$?
  local after; after=$(apps)
  local state=clean; [ -n "$before$after" ] && state=disturbed
  echo "$name $state rc=$rc seconds=$((SECONDS - t0)) before=[$before] after=[$after]" >> "$O/states.txt"
  return $rc
}

echo "== 1 build"
GEN=""; command -v ninja > /dev/null 2>&1 && GEN="-G Ninja"
step configure "$T_BUILD" "$O/1_configure.log" -- cmake -S "$SRC" -B "$B" $GEN -DCMAKE_BUILD_TYPE=Release || fail=1
step build "$T_BUILD" "$O/1_build.log" -- cmake --build "$B" -j 16 || fail=1
say "build: warnings $(grep -i -c warning "$O/1_build.log")"
if [ ! -x "$B/mx_ref" ]; then say "card_stage3: FAIL (no binary; see $O/1_build.log)"; exit 1; fi

echo "== 2 ctest"
step ctest 900 "$O/2_ctest.log" -- ctest --test-dir "$B" --output-on-failure || fail=1
say "ctest: $(grep -h 'tests passed\|tests failed' "$O/2_ctest.log" | tail -1)"

echo "== 3 compare mode"
for c in $SIZES; do
  step "check_c$c" "$T_RUN" "$O/3_check_c$c.log" MX_FAST_STATS=1 MX_FAST_CHECK=1 MX_LOGIT_ROWS=1 -- \
    "$B/mx_ref" --model "$M" --chunk "$c" --max-ctx $((c + 64)) --rounds 1 --profile "$IDS" || fail=1
  grep -h mx_fast_node_stats "$O/3_check_c$c.log" | tail -1 | python3 -c '
import json, sys
tag = sys.argv[1]
try:
    d = json.loads(sys.stdin.read())
except ValueError:
    print(tag, "no counter line"); sys.exit(1)
runs = sum(v["check_runs"] for v in d.values() if isinstance(v, dict))
diffs = sum(v["check_diffs"] for v in d.values() if isinstance(v, dict))
print(tag, "compare runs", runs, "different values", diffs, {k: (v["calls"], v["check_runs"], v["check_diffs"]) for k, v in d.items() if isinstance(v, dict) and v["calls"]})
sys.exit(0 if runs > 0 and diffs == 0 else 1)' "check_c$c:" | tee -a "$SUMMARY"
  [ "${PIPESTATUS[2]}" = 0 ] || fail=1
done

echo "== 4 end-to-end dumps against MX_REF=1"
for cfg in "256 768 2048" "2048 2304 4096"; do
  set -- $cfg; c=$1; lim=$2; ctx=$3
  step "dump_ref_c$c" "$T_RUN" "$O/4_dump_ref_c$c.log" MX_REF=1 -- "$B/mx_ref" --model "$M" --chunk "$c" --max-ctx "$ctx" \
    --dump-logits "$IDS" --limit "$lim" --dump-hidden --out "$O/dump_ref_c$c.npz" || fail=1
  step "dump_fast_c$c" "$T_RUN" "$O/4_dump_fast_c$c.log" MX_FAST_STATS=1 -- "$B/mx_ref" --model "$M" --chunk "$c" --max-ctx "$ctx" \
    --dump-logits "$IDS" --limit "$lim" --dump-hidden --out "$O/dump_fast_c$c.npz" || fail=1
  python3 - "$O/dump_ref_c$c.npz" "$O/dump_fast_c$c.npz" "e2e_c$c" <<'PY' | tee -a "$SUMMARY"
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
same = {k: bool(a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes()) for k in a.files if k != "meta"}
print(sys.argv[3] + ": all arrays byte-equal:", all(same.values()), same)
sys.exit(0 if all(same.values()) else 1)
PY
  [ "${PIPESTATUS[0]}" = 0 ] || fail=1
done

echo "== 5 timeline: P2 switches off (base) against on (fast)"
for c in $SIZES; do
  for i in $(seq 1 "$REPS"); do
    step "base_c${c}_$i" "$T_RUN" "$O/5_base_c${c}_$i.log" MX_LOGIT_ROWS=1 $OFF -- \
      "$B/mx_ref" --model "$M" --chunk "$c" --max-ctx $((c + 64)) --rounds 1 --profile "$IDS" --profile-json "$O/5_base_c${c}_$i.json"
    step "fast_c${c}_$i" "$T_RUN" "$O/5_fast_c${c}_$i.log" MX_LOGIT_ROWS=1 MX_FAST_STATS=1 -- \
      "$B/mx_ref" --model "$M" --chunk "$c" --max-ctx $((c + 64)) --rounds 1 --profile "$IDS" --profile-json "$O/5_fast_c${c}_$i.json"
  done
done
python3 - "$O" $SIZES <<'PY' | tee -a "$SUMMARY"
import glob, json, os, sys
out = sys.argv[1]
states = {}
for line in open(os.path.join(out, "states.txt")):
    p = line.split()
    states[p[0]] = p[1]
print("chunk config runs clean | prefill ms: min of clean runs, min of all runs | node ms of the fastest run")
for c in sys.argv[2:]:
    for cfg in ("base", "fast"):
        rows = []
        for f in sorted(glob.glob(os.path.join(out, "5_%s_c%s_*.json" % (cfg, c)))):
            tag = os.path.basename(f)[2:-5]
            try:
                ph = json.load(open(f))[0]
            except (ValueError, IndexError):
                continue
            rows.append((ph["unprofiled_wall_ms"], states.get(tag, "?"), ph))
        if not rows:
            print(c, cfg, "no result"); continue
        clean = [r[0] for r in rows if r[1] == "clean"]
        best = min(rows, key=lambda r: r[0])[2]
        nodes = {k: round(v["ms"], 1) for k, v in best["nodes"].items() if v["ms"] >= 0.05}
        launches = int(sum(v["launches"] for v in best["nodes"].values()))
        print(c, cfg, len(rows), len(clean), "|", "%.1f" % min(clean) if clean else "none", "%.1f" % min(r[0] for r in rows), "| launches", launches, nodes)
PY

say "card_stage3: $([ $fail = 0 ] && echo PASS || echo FAIL) (summary: $SUMMARY)"
exit $fail
