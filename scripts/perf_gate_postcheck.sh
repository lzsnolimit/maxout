#!/bin/bash
# Deploy postcheck step: run the performance gate against a server and print the marker that the deploy
# launcher reads. usage: perf_gate_postcheck.sh <url> <out dir> [baseline file]
#   gate PASS      -> "PERF GATE: PASS", exit 0
#   gate FAIL      -> "POSTCHECK: ROLLBACK NEEDED (perf gate FAIL ...)", exit 1
#   gate not run   -> "POSTCHECK REVIEW: FAIL perf gate did not run ...", exit 2 (a person decides; no rollback marker)
# Run it before the server gets traffic: the counters are server totals, and the run takes about 10 minutes of GPU.
# PERF_GATE_SCENARIOS=<comma list> selects the scenarios (default: short4,short1,long72; long74_full and long74_hit need
# the pool of --dspark-kv-window 8192).
set -u
U=${1:?url}; O=${2:?out dir}; B=${3:-$(dirname "$0")/perf_gate_baseline.json}
mkdir -p "$O"
python3 "$(dirname "$0")/perf_gate.py" --url "$U" --baseline "$B" --out "$O/perf_gate.json" \
  ${PERF_GATE_SCENARIOS:+--scenarios "$PERF_GATE_SCENARIOS"} > "$O/perf_gate.log" 2>&1
rc=$?
cat "$O/perf_gate.log"
if [ $rc -eq 0 ]; then exit 0; fi
if [ $rc -eq 1 ] && grep -q "^PERF GATE: FAIL" "$O/perf_gate.log"; then
  echo "POSTCHECK: ROLLBACK NEEDED (perf gate FAIL: $(grep -c '^FAIL' "$O/perf_gate.log") checks, see $O/perf_gate.log)"
  exit 1
fi
echo "POSTCHECK REVIEW: FAIL perf gate did not run (rc=$rc, see $O/perf_gate.log)"
exit 2
