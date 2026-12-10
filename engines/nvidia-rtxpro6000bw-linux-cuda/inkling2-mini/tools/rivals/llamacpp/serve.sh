#!/usr/bin/env bash
# Start llama.cpp llama-server detached with 16 slots and wait until /health and /v1/models answer.
#   serve.sh [VARIANT]   VARIANT: best | plain | lossless   (default best; see conf.sh)
# Numbers of this engine are marked "gguf" with the precision of the variant (PROTOCOL.md section 1).
# Settings: llama_common.sh (LLAMA_NP, LLAMA_CTX, LLAMA_KV_TYPE, LLAMA_EXTRA_FLAGS), LLAMACPP_DRAFT_N, LLAMACPP_PORT.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"; . "$D/../llama_common.sh"
VARIANT=${1:-best}
case "$VARIANT" in
  best) llama_cmd "$LLAMACPP_BIN" "$GG_NVFP4" "$GG_DRAFT" "$LLAMACPP_DRAFT_N" "$RV_PORT" ;;
  plain) llama_cmd "$LLAMACPP_BIN" "$GG_NVFP4" - 0 "$RV_PORT" ;;
  lossless) llama_cmd "$LLAMACPP_BIN" "$GG_Q8XL" - 0 "$RV_PORT" ;;
  *) die "unknown variant '$VARIANT' (best | plain | lossless)" ;;
esac
serve_main "$RV_NAME" "$RV_PORT" "$RV_HEALTH" "$LLAMACPP_BIN" "$VARIANT" "${LCMD[@]}"
