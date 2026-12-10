#!/usr/bin/env bash
# Install SGLang with Inkling-2-Mini support into its own uv venv, record the versions, download the model.
# Default source: the pull request of the official recipe (sgl-project/sglang#51926; on 2026-12-09 that pull
# request shows as merged, so a later main also has it: set SGLANG_SPEC to change the source).
# Settings (environment): SGLANG_VENV, SGLANG_SPEC, SGLANG_REPO, SGLANG_REF, SKIP_DOWNLOAD=1.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

SGLANG_REPO=${SGLANG_REPO:-https://github.com/sgl-project/sglang.git}
SGLANG_REF=${SGLANG_REF:-refs/pull/51926/head}
SGLANG_SPEC=${SGLANG_SPEC:-"git+$SGLANG_REPO@$SGLANG_REF#subdirectory=python"}

mkdir -p "$RUN_DIR"
ensure_uv
if [ ! -x "$SGLANG_VENV/bin/python" ]; then
  uv venv --python "$PYTHON_VERSION" --seed "$SGLANG_VENV"
fi
# The commit that the ref points to now (the install records the commit it used in direct_url.json).
ref_sha=$(git ls-remote "$SGLANG_REPO" "$SGLANG_REF" 2>/dev/null | cut -f1 || true)
log "SGLang source: $SGLANG_SPEC (ref now at ${ref_sha:-unknown})"
# pip of the venv (the recipe command); pip can fetch a refs/pull/... ref.
t0=$SECONDS
"$SGLANG_VENV/bin/python" -m pip install --upgrade pip 2>&1 | tail -n 1
"$SGLANG_VENV/bin/python" -m pip install "$SGLANG_SPEC" 2>&1 | tee "$RUN_DIR/install_sglang.log"
log "install took $((SECONDS - t0)) s"

rc=0
"$SGLANG_VENV/bin/python" "$BASELINES_DIR/record_versions.py" sglang \
  torch transformers sglang-kernel sgl-kernel flashinfer-python flashinfer-cubin triton xgrammar huggingface-hub \
  > "$RUN_DIR/versions_sglang.json" || rc=$?
echo "{\"ref\": \"$SGLANG_REF\", \"ref_sha_at_install\": \"${ref_sha:-unknown}\"}" > "$RUN_DIR/source_sglang.json"
"$SGLANG_VENV/bin/python" -m pip freeze > "$RUN_DIR/freeze_sglang.txt"
cat "$RUN_DIR/versions_sglang.json"
[ "$rc" -eq 0 ] || die "sglang is not importable as a distribution (rc $rc), see $RUN_DIR/install_sglang.log"

if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  "$BASELINES_DIR/download_model.sh"
fi
log "SGLang ready: $SGLANG_VENV (versions in $RUN_DIR/versions_sglang.json)"
