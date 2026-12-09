#!/bin/bash
# q01: hardware probe quick repeat (second run of the peaks: memory bandwidth, tensor-core peaks, clocks, dispatch,
# host link, overlap). Purpose: a second sample of the hardware ceilings of the node table. No model needed, so it
# runs while the downloads and installs of the bootstrap run. Storage probe off (the downloads use the disk).
# Torch probes only when torch can be imported (the vLLM install may still run).
# Needs: unpack. Expected card time [E]: build 2..4 min, probes 10..20 min.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
P=$E/probes
need_file "$P/run_all.sh" "the probes"
gpu_snap start
cd "$P" || exit 2
step 900 ./build.sh > "$OUT/build.log" 2>&1 || { tail -30 "$OUT/build.log"; exit 3; }
args="--no-storage"
if [ "$DRY" != 1 ]; then timeout 120 python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || args="$args --no-torch"; fi
step "${Q01_TIMEOUT:-2100}" ./run_all.sh $args
rc=$?
last=$(ls -dt "$P"/results/*/ 2>/dev/null | head -1)
[ -n "$last" ] && cp -R "$last" "$OUT/probes_results"
fake "$OUT/probes_results/summary.md" "dry"
gpu_snap end
exit $rc
