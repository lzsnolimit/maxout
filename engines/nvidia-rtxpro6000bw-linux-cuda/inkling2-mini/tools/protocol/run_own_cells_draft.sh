#!/bin/bash
# Protocol cells of this engine WITH the draft model (mx_server --real-engine --draft): the settings for
# tools/protocol/run_own_cells.sh, which does the work (one exclusive hold of the card lock: start, cells, stop).
# Usage: tools/protocol/run_own_cells_draft.sh BUILD_DIR MODEL_DIR OUT_DIR
# Settings (environment; all settings of run_own_cells.sh pass through):
#   DRAFT_FLAGS   mx_server flags of the draft model (default "--draft"); they go in front of SERVER_FLAGS
#   MEM           device memory limit of the engine plan, GiB. Default: CARD_GIB (default 93) minus the memory of
#                 the draft model, which is not in the plan (0.85 GiB + per slot 8.4 MB + 4,096 B x STREAM_CTX +
#                 attention scratch 8 x STREAMS x 24 x (STREAM_CTX + 8) x 4 B + device sampler buffers
#                 15 x STREAMS x 200,058 x 4 B), minus 0.3 GiB.
#   LABEL (default own-draft)   RUN_TAG (default a3)
#   DRY_RUN       1: print the settings and stop (no lock, no server)
set -u
T=$(cd "$(dirname "$0")" && pwd)
STREAMS=${STREAMS:-16}; STREAM_CTX=${STREAM_CTX:-92160}; CARD_GIB=${CARD_GIB:-93}
if [ -z "${MEM:-}" ]; then
  MEM=$(awk -v n="$STREAMS" -v c="$STREAM_CTX" -v g="$CARD_GIB" 'BEGIN {
    x = 0.85 + (n * (8.4e6 + 4096 * c) + 8 * n * 24 * (c + 8) * 4 + 15 * n * 200058 * 4) / 1073741824; printf "%.1f", g - x - 0.3 }')
fi
export STREAMS STREAM_CTX MEM
export SERVER_FLAGS="${DRAFT_FLAGS---draft} ${SERVER_FLAGS:-}"
export LABEL=${LABEL:-own-draft} RUN_TAG=${RUN_TAG:-a3}
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "streams=$STREAMS stream_ctx=$STREAM_CTX mem=$MEM label=$LABEL run_tag=$RUN_TAG server_flags=[$SERVER_FLAGS]"
  exit 0
fi
exec bash "$T/run_own_cells.sh" "$@"
