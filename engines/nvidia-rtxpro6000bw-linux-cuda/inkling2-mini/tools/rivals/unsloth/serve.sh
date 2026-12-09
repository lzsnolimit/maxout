#!/usr/bin/env bash
# Start the Unsloth llama.cpp prebuilt (llama-server) detached with 16 slots; wait until /health and /v1/models answer.
#   serve.sh [VARIANT]   VARIANT: best | plain | lossless   (default best; see conf.sh)
# Numbers of this engine are marked "gguf" with the precision of the variant (PROTOCOL.md section 1).
# Settings: llama_common.sh (LLAMA_NP, LLAMA_CTX, LLAMA_KV_TYPE, LLAMA_EXTRA_FLAGS), UNSLOTH_DRAFT_N, UNSLOTH_PORT.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"; . "$D/../llama_common.sh"
VARIANT=${1:-best}
case "$VARIANT" in
  best) llama_cmd "$UNSLOTH_BIN" "$US_Q4XL" "$US_DRAFT" "$UNSLOTH_DRAFT_N" "$RV_PORT" ;;
  plain) llama_cmd "$UNSLOTH_BIN" "$US_Q4XL" - 0 "$RV_PORT" ;;
  lossless) llama_cmd "$UNSLOTH_BIN" "$US_Q8XL" - 0 "$RV_PORT" ;;
  *) die "unknown variant '$VARIANT' (best | plain | lossless)" ;;
esac
# The prebuilt keeps its shared libraries next to the binary ("Keep llama-server and its bundled libraries together").
export LD_LIBRARY_PATH="$(dirname "$(readlink -f "$UNSLOTH_BIN")")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
serve_main "$RV_NAME" "$RV_PORT" "$RV_HEALTH" "llama-server" "$VARIANT" "${LCMD[@]}"
