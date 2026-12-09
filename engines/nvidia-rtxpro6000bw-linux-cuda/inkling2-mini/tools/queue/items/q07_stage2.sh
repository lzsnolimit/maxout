#!/bin/bash
# q07: stage-2 kernel checks and micro-benchmarks (tools/card_stage2.sh of the stage-2 worker, when it is in the
# pack): bit-equality of each fast kernel against its reference kernel, time and percent of floor per kernel, and an
# end-to-end prefill with the fast kernels against the reference dump. Skipped (75) when the script is not there.
# Token ids: eng/ids/long4096.json (the script needs 2,304 tokens or more; bootstrap job data makes it).
# Needs: eng, dl, data. Expected card time [E]: 10..30 min (depends on the script).
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/card_opt.sh" card_stage2.sh long4096.json
