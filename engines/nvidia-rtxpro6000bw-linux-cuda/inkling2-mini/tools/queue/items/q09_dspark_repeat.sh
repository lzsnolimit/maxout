#!/bin/bash
# q09: baseline repeat of vLLM with the bundled draft model, 3 repeats (for the later A/B of the speculative path).
# Definitions unchanged: tools/meas/a_noise_chain.sh phase 2 (commands of baselines/RESULTS.md, chat and agent16k at
# 1, 4, 8, 16 streams, 256 tokens, cold and warm pass), repeats 0..2, analysis tools/meas/a_analyze.py.
# Needs: vllm, dl, data. Expected card time [E]: start 1..3 min, 3 repeats about 6 min each (A: 5 repeats in 6 min
# 15 s [M, res-s4]) -> 10..25 min.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
A=$R/meas/A9
need_file "$R/meas/a_noise_chain.sh" "the measurement scripts"
gpu_snap start
TC=$R/meas/tc_q09_$(date +%s); mkdir -p "$TC"
A_DIR=$A PHASES=2 REPS="0 1 2" RETRY_ENV="TRITON_CACHE_DIR=$TC" step "${Q09_TIMEOUT:-4800}" bash "$R/meas/a_noise_chain.sh"
rc=$?
step 600 python3 "$R/meas/a_analyze.py" "$A" --out "$OUT/a9_summary.json"
fake "$OUT/a9_summary.json" '{"dry": true}'
tar czf "$OUT/a9_bench.tgz" -C "$A" . 2>/dev/null
gpu_snap end
exit $rc
