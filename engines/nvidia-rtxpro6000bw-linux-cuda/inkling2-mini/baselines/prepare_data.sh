#!/usr/bin/env bash
# Copy the prompt sources into baselines/data/ (not tracked). The sources are the test data of the
# RTX 4060 Ti engine of this repository. Run it one time before bench_http.py, in a checkout of the repository.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=${SRC:-$HERE/../../../nvidia-rtx4060ti-win-cuda/inkling2-mini/tests/data}
mkdir -p "$HERE/data"
cp -f "$SRC/realistic_mixed_corpus.txt" "$SRC/long_context_source.txt" "$SRC/pi_session/pisub.json" "$HERE/data/"
ls -l "$HERE/data"
