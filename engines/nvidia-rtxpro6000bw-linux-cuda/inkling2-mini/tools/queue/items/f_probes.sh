#!/bin/bash
# Filler: one more full run of the hardware probes (repeat sample of the peaks). Low priority: the runner stops it
# when a queue item can start. Needs: unpack.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
P=$E/probes
cd "$P" || exit 2
[ "$DRY" = 1 ] || [ -d "$P/bin" ] || step 900 ./build.sh > "$OUT/build.log" 2>&1
step 2400 ./run_all.sh --no-storage
rc=$?
last=$(ls -dt "$P"/results/*/ 2>/dev/null | head -1)
[ -n "$last" ] && cp -R "$last" "$OUT/probes_results"
fake "$OUT/probes_results/summary.md" "dry"
exit $rc
