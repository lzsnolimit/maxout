#!/bin/bash
# Filler: one more noise repeat of plain vLLM (measurement A phase 1, one repeat, new server process, new empty
# Triton cache): more samples of the run-to-run and restart-to-restart noise. Low priority: the runner stops it
# when a queue item can start. Needs: vllm, dl, data.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
A=$R/meas/F_plain/$(date -u +%Y%m%dT%H%M%S)
TC=$R/meas/tc_fill_$(date +%s); mkdir -p "$TC" "$A"
A_DIR=$A PHASES=1 REPS=0 SRV_ENV="TRITON_CACHE_DIR=$TC" step 3300 bash "$R/meas/a_noise_chain.sh"
rc=$?
step 300 python3 "$R/meas/a_analyze.py" "$(dirname "$A")" --out "$OUT/f_plain_summary.json"
fake "$OUT/f_plain_summary.json" '{"dry": true}'
tar czf "$OUT/bench.tgz" -C "$A" . 2>/dev/null
exit $rc
