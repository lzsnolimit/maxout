#!/bin/bash
# q05: measurement B with the draft model: real distinct-expert counts per MoE application in the speculative
# rounds at 1, 4, 8, 16 streams (rows per round = streams x 8), workloads chat, code, agent16k, agent64k.
# Purpose: the corrected decode floors of the node table for the speculative path (plain B is done).
# Definitions unchanged: tools/meas/b_experts_run.sh (hook tools/meas/hook, --enforce-eager, memory cap 0.60, warm
# pass on), analysis tools/meas/b_analyze.py --rows-per-stream 8. The hook is loaded with PYTHONPATH only (no change
# to the installed vLLM package). The server gets a new empty Triton cache (a filled one can fail the start).
# Needs: vllm, dl, data. Expected card time [E]: server start 2..4 min, 16 cells 20..40 min.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
M=$R/meas/B/dspark
need_file "$R/meas/b_experts_run.sh" "the measurement scripts"
need_file "$SNAP/config.json" "the model"
gpu_snap start
TC=$R/meas/tc_q05_$(date +%s); mkdir -p "$TC"
SRV_ENV="TRITON_CACHE_DIR=$TC" step "${Q05_RUN_TIMEOUT:-6000}" bash "$R/meas/b_experts_run.sh" dspark "${Q05_CAP:-0.60}"
rc=$?
fake "$M/cells.txt" "CELL dry"
step 900 python3 "$R/meas/b_analyze.py" "$M" --rows-per-stream 8 --out "$OUT/b_dspark.json"
a1=$?
step 900 python3 "$R/meas/b_analyze.py" "$M" --rows-per-stream 8 --any-rows --out "$OUT/b_dspark_any_rows.json"
fake "$OUT/b_dspark.json" '{"dry": true}'
cp "$M/cells.txt" "$OUT/" 2>/dev/null
tar czf "$OUT/b_dspark_hook_bench.tgz" -C "$M" hook bench 2>/dev/null
cp /content/mx/logs/s4_b_dspark*.log "$OUT/" 2>/dev/null
gpu_snap end
[ $rc = 0 ] || exit $rc
exit $a1
