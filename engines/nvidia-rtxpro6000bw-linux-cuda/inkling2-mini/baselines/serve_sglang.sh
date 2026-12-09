#!/usr/bin/env bash
# Start SGLang detached and wait until it is healthy.
#   serve_sglang.sh [VARIANT]     VARIANT: balanced | dspark   (default balanced)
# The flags are those of the SGLang cookbook recipe for RTX PRO 6000 (NVFP4 + MXFP8, TP1/EP1), read from
# docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx of sgl-project/sglang#51926 on 2026-12-09.
# The defaults give the commands of RESULTS.md (defaults set 2026-12-09 after the review: before, they added
# --enable-multimodal and --inkling2-loop-share-cache, and both engines refuse the loop option for the official
# checkpoint). Change them here:
#   MODEL_REVISION     default fcd43a42 (the commit of RESULTS.md); "main" leaves --revision out
#   SGL_BASE_FLAGS     flags of every variant (the recipe without --enable-multimodal: text only)
#   SGL_LOOP_SHARE_CACHE=1 adds --inkling2-loop-share-cache (default 0). It is a Playground option, not part
#                      of the verified recipe; it shares one K/V cache across loop passes and changes the
#                      output; the official checkpoint (is_varloop false) refuses it.
#   SGL_DSPARK_FLAGS   extra flags of the dspark variant; SGL_DSPARK_MAX_RUNNING (recipe and RESULTS.md: 4;
#                      streams above it queue in the server and their TTFT holds the queue time; claim runs at
#                      8 and 16 streams also run with 16, see docs/PROTOCOL.md)
#   SGL_DSPARK_ENV     environment of the dspark variant (recipe values)
#   SGL_EXTRA_FLAGS    more flags at the end (cell K, docs/PROTOCOL.md: for example --context-length 262144
#                      --mem-fraction-static 0.93 --max-running-requests 16)
#   SGLANG_PORT, SERVER_NAME, HEALTH_TIMEOUT, HF_HUB_OFFLINE (default 1: use only the shared cache)
# The effective command line is at the top of $RUN_DIR/servers/$SERVER_NAME.log. Stop: stop_server.sh sglang
set -euo pipefail
MODEL_REVISION=${MODEL_REVISION:-fcd43a42}
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source "$BASELINES_DIR/serve_lib.sh"

VARIANT=${1:-${SGL_VARIANT:-balanced}}
NAME=${SERVER_NAME:-sglang}
SGL_BASE_FLAGS=${SGL_BASE_FLAGS:-"--tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --grammar-backend xgrammar --reasoning-parser inkling --tool-call-parser inkling2"}
SGL_LOOP_SHARE_CACHE=${SGL_LOOP_SHARE_CACHE:-0}
SGL_DSPARK_MAX_RUNNING=${SGL_DSPARK_MAX_RUNNING:-4}
SGL_DSPARK_FLAGS=${SGL_DSPARK_FLAGS:-"--speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --max-running-requests $SGL_DSPARK_MAX_RUNNING"}
SGL_DSPARK_ENV=${SGL_DSPARK_ENV:-"SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1"}
SGL_EXTRA_FLAGS=${SGL_EXTRA_FLAGS:-}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

[ -x "$SGLANG_VENV/bin/python" ] || die "no SGLang venv in $SGLANG_VENV; run setup_sglang.sh first"
# The recipe uses "sglang serve"; older trees have only "python -m sglang.launch_server".
if [ -x "$SGLANG_VENV/bin/sglang" ]; then
  launch=("$SGLANG_VENV/bin/sglang" serve)
else
  launch=("$SGLANG_VENV/bin/python" -m sglang.launch_server)
fi

envs=()
read -r -a base <<< "$SGL_BASE_FLAGS"
flags=(--model-path "$MODEL_ID" ${base[@]+"${base[@]}"} --host 127.0.0.1 --port "$SGLANG_PORT")
[ "$MODEL_REVISION" = main ] || flags+=(--revision "$MODEL_REVISION")
[ "$SGL_LOOP_SHARE_CACHE" = 1 ] && flags+=(--inkling2-loop-share-cache)
case "$VARIANT" in
  balanced) ;;
  dspark)
    read -r -a dsf <<< "$SGL_DSPARK_FLAGS"
    flags+=(${dsf[@]+"${dsf[@]}"})
    read -r -a envs <<< "$SGL_DSPARK_ENV"
    ;;
  *) die "unknown variant '$VARIANT' (balanced | dspark)" ;;
esac
read -r -a extra <<< "$SGL_EXTRA_FLAGS"
flags+=(${extra[@]+"${extra[@]}"})

# "env VAR=value ..." keeps the variant environment visible in the printed command line.
start_server "$NAME" "$SGLANG_PORT" "$SGLANG_VENV" env ${envs[@]+"${envs[@]}"} "${launch[@]}" "${flags[@]}"
echo "# variant: $VARIANT" >> "$SERVER_DIR/$NAME.cmd"
wait_healthy "$NAME" "$SGLANG_PORT"
log "SGLang $VARIANT serves on http://127.0.0.1:$SGLANG_PORT"
