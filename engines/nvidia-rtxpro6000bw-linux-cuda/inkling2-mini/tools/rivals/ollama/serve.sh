#!/usr/bin/env bash
# Start "ollama serve" detached with 16 parallel requests and load the model; wait until /api/version and
# /v1/models answer, then load the model with one short request (Ollama loads on the first request).
#   serve.sh [VARIANT]   VARIANT: best (the only one: Ollama has no speculative mode or lossless tag on Linux [H])
# Ollama ignores "ignore_eos": its numbers carry the mark "no ignore_eos" and the produced token count.
# Settings (Ollama environment, docs/faq): OLLAMA_NUM_PARALLEL (16), OLLAMA_CONTEXT_LENGTH (per request,
#   default 90112), OLLAMA_FLASH_ATTENTION (1), OLLAMA_KV_CACHE_TYPE (f16; q8_0 changes the output),
#   OLLAMA_KEEP_ALIVE (-1), OLLAMA_MAX_LOADED_MODELS (1).
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
VARIANT=${1:-best}
[ "$VARIANT" = best ] || die "unknown variant '$VARIANT' (best)"
[ -x "$OLLAMA_BIN" ] || die "no Ollama at $OLLAMA_BIN; run setup.sh first"
cmd=(env OLLAMA_HOST="$OLLAMA_HOST" OLLAMA_MODELS="$OLLAMA_MODELS" OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-16}"
     OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-90112}" OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
     OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-f16}" OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:--1}"
     OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}" OLLAMA_NOPRUNE=1 "$OLLAMA_BIN" serve)
serve_main "$RV_NAME" "$RV_PORT" "$RV_HEALTH" "$OLLAMA_BIN" "$VARIANT" "${cmd[@]}" || exit 1
# Load the model now, so that the first measured request does not hold the load time.
body='{"model":"'"$OLLAMA_TAG"'","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"stream":false}'
tstep 900 curl -sf -m 890 -o /dev/null -H 'Content-Type: application/json' -d "$body" \
  "http://127.0.0.1:$RV_PORT/v1/chat/completions" || { "$D/stop.sh"; die "model $OLLAMA_TAG did not load"; }
log "model $OLLAMA_TAG loaded"
