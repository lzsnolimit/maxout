#!/usr/bin/env bash
# Start the OpenAI-compatible adapter over transformers (model.generate, static batches of up to 16) detached;
# wait until /health and /v1/models answer (the model load takes a few minutes).
#   serve.sh [VARIANT]   VARIANT: plain (the only one: greedy, no speculation, the checkpoint as transformers
#                        loads it in BF16 compute; the expert path is the one of the installed transformers)
# Settings: TF_PORT, TF_MAX_BATCH (16), TF_WINDOW_MS (200), TF_ATTN (attn_implementation, default empty = the
#   transformers default), TF_MEM_FRACTION (torch memory fraction of the card, default none), TF_EXTRA_FLAGS.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
VARIANT=${1:-plain}
[ "$VARIANT" = plain ] || die "unknown variant '$VARIANT' (plain)"
[ -f "$SNAP/config.json" ] || die "no checkpoint at $SNAP (HF_HOME=$HF_HOME)"
command -v "$TF_PYTHON" >/dev/null 2>&1 || [ -x "$TF_PYTHON" ] || die "no Python at $TF_PYTHON; run setup.sh first"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
read -r -a extra <<< "${TF_EXTRA_FLAGS:-}"
cmd=("$TF_PYTHON" -u "$RIVALS_DIR/openai_adapter.py" --model-path "$SNAP" --model-id "$MODEL_ID"
     --host 127.0.0.1 --port "$RV_PORT" --max-batch "${TF_MAX_BATCH:-16}" --batch-window-ms "${TF_WINDOW_MS:-200}")
[ -n "${TF_ATTN:-}" ] && cmd+=(--attn-implementation "$TF_ATTN")
[ -n "${TF_MEM_FRACTION:-}" ] && cmd+=(--memory-fraction "$TF_MEM_FRACTION")
cmd+=(${extra[@]+"${extra[@]}"})
serve_main "$RV_NAME" "$RV_PORT" "$RV_HEALTH" "openai_adapter.py" "$VARIANT" "${cmd[@]}"
