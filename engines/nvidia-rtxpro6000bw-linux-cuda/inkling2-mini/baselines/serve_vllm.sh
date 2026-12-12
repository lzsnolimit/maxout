#!/usr/bin/env bash
# Start vLLM detached and wait until it is healthy.
#   serve_vllm.sh [VARIANT]     VARIANT: plain | dspark | plain-fp8kv | dspark-fp8kv   (default plain)
# The defaults give the commands of RESULTS.md (measured on this card on 2026-12-09; defaults set 2026-12-09
# after the review: before, the defaults lacked the memory, length and text-only flags and the start failed).
# Change them here:
#   MODEL_REVISION    default fcd43a42 (the commit of RESULTS.md). The script gives vLLM the snapshot directory of
#                     this revision in the local cache (resolve_snapshot in common.sh) and --served-model-name
#                     $MODEL_ID, so vLLM does no hub lookup (a short hash such as fcd43a42 is not found by the
#                     offline lookup of huggingface_hub without a refs/fcd43a42 file). With HF_HUB_OFFLINE=0 and no
#                     snapshot in the cache: $MODEL_ID and --revision (none for "main"), as before.
#   VLLM_BASE_FLAGS   flags of every variant (default: --tensor-parallel-size 1 --reasoning-parser inkling
#                     --max-model-len 131072 --max-num-seqs 16 --gpu-memory-utilization 0.93
#                     --limit-mm-per-prompt {"image":0,"video":0}; text only: the vision path fails on this driver)
#   VLLM_SPEC_CONFIG  JSON of --speculative-config for the dspark variants
#   VLLM_KV_FP8_FLAGS flags of the -fp8kv variants (OFF by default: an FP8 KV cache changes the output)
#   VLLM_EXTRA_FLAGS  more flags at the end; a later flag wins (cell K, docs/PROTOCOL.md: for example
#                     --gpu-memory-utilization 0.97 --max-model-len 262144)
#   VLLM_PORT, SERVER_NAME, HEALTH_TIMEOUT, HF_HUB_OFFLINE (default 1: use only the shared cache)
# The effective command line is at the top of $RUN_DIR/servers/$SERVER_NAME.log. Stop: stop_server.sh vllm
set -euo pipefail
MODEL_REVISION=${MODEL_REVISION:-fcd43a42}
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source "$BASELINES_DIR/serve_lib.sh"

VARIANT=${1:-${VLLM_VARIANT:-plain}}
NAME=${SERVER_NAME:-vllm}
VLLM_BASE_FLAGS=${VLLM_BASE_FLAGS:-'--tensor-parallel-size 1 --reasoning-parser inkling --max-model-len 131072 --max-num-seqs 16 --gpu-memory-utilization 0.93 --limit-mm-per-prompt {"image":0,"video":0}'}
VLLM_SPEC_CONFIG=${VLLM_SPEC_CONFIG:-'{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'}
VLLM_KV_FP8_FLAGS=${VLLM_KV_FP8_FLAGS:-"--kv-cache-dtype fp8"}
VLLM_EXTRA_FLAGS=${VLLM_EXTRA_FLAGS:-}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

[ -x "$VLLM_VENV/bin/vllm" ] || die "no vLLM in $VLLM_VENV; run setup_vllm.sh first"

read -r -a base <<< "$VLLM_BASE_FLAGS"
rev=()
if model_dir=$(resolve_snapshot "$MODEL_ID" "$MODEL_REVISION"); then
  model=("$model_dir" --served-model-name "$MODEL_ID")
elif [ "$HF_HUB_OFFLINE" = 1 ]; then
  die "$MODEL_ID revision $MODEL_REVISION is not in the cache; run MODEL_REVISION=$MODEL_REVISION download_model.sh"
else
  model=("$MODEL_ID")
  [ "$MODEL_REVISION" = main ] || rev=(--revision "$MODEL_REVISION")
fi
cmd=("$VLLM_VENV/bin/vllm" serve "${model[@]}" ${base[@]+"${base[@]}"} --host 127.0.0.1 --port "$VLLM_PORT")
cmd+=(${rev[@]+"${rev[@]}"})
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
