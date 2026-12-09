#!/usr/bin/env bash
# Start TokenSpeed detached and wait until /readiness and /v1/models answer.
#   serve.sh [VARIANT]   VARIANT: best | lossless   (default best)
# There is no published TokenSpeed command for Inkling 2 Mini on an NVIDIA card (recipe "Inkling 2": Mini is
# validated on four MI350X GPUs; NVIDIA commands exist for Inkling 2 Small on four B300/GB300 GPUs). The flags
# below are that published NVIDIA command, moved to one card (--tp 1 --ep-size 1) with the Mini settings of the
# AMD command that are not AMD-only (--max-model-len 262120, --cudagraph-capture-sizes up to 64). [H]
#   best     DSpark (bundled mtp.safetensors, 3 proposals per round), KV cache mxfp8 (changes the output),
#            Triton sampler, TRITON_USE_SLP_VECTORIZER=1
#   lossless no speculation, the default KV cache dtype (BF16 for this checkpoint [H]; TS_LOSSLESS_FLAGS can name it)
# Settings: TS_PORT, TS_BASE_FLAGS, TS_BEST_FLAGS, TS_LOSSLESS_FLAGS, TS_EXTRA_FLAGS (for example
#   --gpu-memory-utilization 0.9 --max-num-seqs 16), HEALTH_TIMEOUT (first start autotunes about 10 min [recipe]).
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
VARIANT=${1:-best}
TS_BASE_FLAGS=${TS_BASE_FLAGS:-"--tp 1 --ep-size 1 --max-model-len 262120 --max-num-seqs 16 --cudagraph-capture-sizes 1 2 4 8 16 32 64 --sampling-backend triton"}
TS_BEST_FLAGS=${TS_BEST_FLAGS:-"--kv-cache-dtype mxfp8 --speculative-algorithm DSPARK"}
TS_LOSSLESS_FLAGS=${TS_LOSSLESS_FLAGS:-}
TS_EXTRA_FLAGS=${TS_EXTRA_FLAGS:-}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
[ -f "$SNAP/config.json" ] || die "no checkpoint at $SNAP (HF_HOME=$HF_HOME)"
[ -x "$TS_VENV/bin/ts" ] || [ -x "$TS_VENV/bin/tokenspeed" ] || die "no TokenSpeed in $TS_VENV; run setup.sh first"
if [ -x "$TS_VENV/bin/ts" ]; then exe="$TS_VENV/bin/ts"; else exe="$TS_VENV/bin/tokenspeed"; fi
read -r -a base <<< "$TS_BASE_FLAGS"
case "$VARIANT" in
  best) read -r -a vf <<< "$TS_BEST_FLAGS"; envs=(TRITON_USE_SLP_VECTORIZER=1) ;;
  lossless) read -r -a vf <<< "$TS_LOSSLESS_FLAGS"; envs=() ;;
  *) die "unknown variant '$VARIANT' (best | lossless)" ;;
esac
read -r -a extra <<< "$TS_EXTRA_FLAGS"
cmd=(env ${envs[@]+"${envs[@]}"} "$exe" serve "$SNAP" --served-model-name "$MODEL_ID" ${base[@]+"${base[@]}"}
     ${vf[@]+"${vf[@]}"} --host 127.0.0.1 --port "$RV_PORT" ${extra[@]+"${extra[@]}"})
serve_main "$RV_NAME" "$RV_PORT" "$RV_HEALTH" "$TS_VENV" "$VARIANT" "${cmd[@]}"
