#!/usr/bin/env bash
# Start vLLM detached and wait until it is healthy.
#   serve_vllm.sh [VARIANT]     VARIANT: plain | dspark | plain-fp8kv | dspark-fp8kv   (default plain)
# The flags come from the recipe (collected 2026-12-09, NOT verified on this card). Change them here:
#   VLLM_BASE_FLAGS   flags of every variant (default: --tensor-parallel-size 1 --reasoning-parser inkling)
#   VLLM_SPEC_CONFIG  JSON of --speculative-config for the dspark variants
#   VLLM_KV_FP8_FLAGS flags of the -fp8kv variants (OFF by default: an FP8 KV cache changes the output)
#   VLLM_EXTRA_FLAGS  more flags at the end (for example --max-model-len 131072 --gpu-memory-utilization 0.92)
#   VLLM_PORT, SERVER_NAME, HEALTH_TIMEOUT, HF_HUB_OFFLINE (default 1: use only the shared cache)
# The effective command line is at the top of $RUN_DIR/servers/$SERVER_NAME.log. Stop: stop_server.sh vllm
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source "$BASELINES_DIR/serve_lib.sh"

VARIANT=${1:-${VLLM_VARIANT:-plain}}
NAME=${SERVER_NAME:-vllm}
VLLM_BASE_FLAGS=${VLLM_BASE_FLAGS:-"--tensor-parallel-size 1 --reasoning-parser inkling"}
VLLM_SPEC_CONFIG=${VLLM_SPEC_CONFIG:-'{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'}
VLLM_KV_FP8_FLAGS=${VLLM_KV_FP8_FLAGS:-"--kv-cache-dtype fp8"}
VLLM_EXTRA_FLAGS=${VLLM_EXTRA_FLAGS:-}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

[ -x "$VLLM_VENV/bin/vllm" ] || die "no vLLM in $VLLM_VENV; run setup_vllm.sh first"

read -r -a base <<< "$VLLM_BASE_FLAGS"
cmd=("$VLLM_VENV/bin/vllm" serve "$MODEL_ID" ${base[@]+"${base[@]}"} --host 127.0.0.1 --port "$VLLM_PORT")
[ "$MODEL_REVISION" = main ] || cmd+=(--revision "$MODEL_REVISION")
case "$VARIANT" in
  plain|plain-fp8kv) ;;
  dspark|dspark-fp8kv) cmd+=(--speculative-config "$VLLM_SPEC_CONFIG") ;;
  *) die "unknown variant '$VARIANT' (plain | dspark | plain-fp8kv | dspark-fp8kv)" ;;
esac
if [[ "$VARIANT" == *-fp8kv ]]; then
  read -r -a kvf <<< "$VLLM_KV_FP8_FLAGS"
  cmd+=(${kvf[@]+"${kvf[@]}"})
fi
read -r -a extra <<< "$VLLM_EXTRA_FLAGS"
cmd+=(${extra[@]+"${extra[@]}"})

start_server "$NAME" "$VLLM_PORT" "$VLLM_VENV" "${cmd[@]}"
echo "# variant: $VARIANT" >> "$SERVER_DIR/$NAME.cmd"
wait_healthy "$NAME" "$VLLM_PORT"
log "vLLM $VARIANT serves on http://127.0.0.1:$VLLM_PORT"
