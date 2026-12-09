#!/usr/bin/env bash
# Install vLLM (nightly, >= 0.35.0) into its own uv venv, record the versions, download the model.
# Settings (environment): VLLM_VENV, VLLM_INSTALL_ARGS, VLLM_MIN_VERSION, ALLOW_OLD_VLLM=1, SKIP_DOWNLOAD=1.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

VLLM_INSTALL_ARGS=${VLLM_INSTALL_ARGS:-"-U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly"}
VLLM_MIN_VERSION=${VLLM_MIN_VERSION:-0.35.0}

mkdir -p "$RUN_DIR"
ensure_uv
if [ ! -x "$VLLM_VENV/bin/python" ]; then
  uv venv --python "$PYTHON_VERSION" --seed "$VLLM_VENV"
fi
read -r -a install_args <<< "$VLLM_INSTALL_ARGS"
log "uv pip install --python $VLLM_VENV/bin/python ${install_args[*]}"
t0=$SECONDS
uv pip install --python "$VLLM_VENV/bin/python" ${install_args[@]+"${install_args[@]}"} 2>&1 | tee "$RUN_DIR/install_vllm.log"
log "install took $((SECONDS - t0)) s"

rc=0
"$VLLM_VENV/bin/python" "$BASELINES_DIR/record_versions.py" vllm --min "$VLLM_MIN_VERSION" \
  torch transformers flashinfer-python flashinfer-cubin triton xgrammar huggingface-hub \
  > "$RUN_DIR/versions_vllm.json" || rc=$?
uv pip freeze --python "$VLLM_VENV/bin/python" > "$RUN_DIR/freeze_vllm.txt"
cat "$RUN_DIR/versions_vllm.json"
if [ "$rc" -ne 0 ]; then
  if [ "${ALLOW_OLD_VLLM:-0}" = 1 ]; then
    log "WARNING: version check failed (rc $rc); ALLOW_OLD_VLLM=1, so the script continues"
  else
    die "version check failed (rc $rc), see $RUN_DIR/versions_vllm.json; set ALLOW_OLD_VLLM=1 to continue"
  fi
fi

if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  "$BASELINES_DIR/download_model.sh"
fi
log "vLLM ready: $VLLM_VENV (versions in $RUN_DIR/versions_vllm.json)"
