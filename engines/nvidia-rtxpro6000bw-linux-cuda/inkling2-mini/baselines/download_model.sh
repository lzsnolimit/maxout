#!/usr/bin/env bash
# Download the model one time into the shared HF cache ($HF_HOME). A second run only checks the cache.
# Uses the Xet high-performance mode (HF_XET_HIGH_PERFORMANCE=1) and hf_transfer where the hub still uses it.
# A token for a gated repository comes from the environment (HF_TOKEN); it is never printed.
# The snapshot path comes from the return value of huggingface_hub.snapshot_download, written to a file. The
# text output of the `hf` CLI is not parsed: it is not stable (huggingface_hub 1.33 to 2.7 print a "Downloaded"
# line and a "  path: DIR" line, or "path=DIR" when the CLI detects an AI agent). resolve_snapshot (common.sh)
# must then find the same directory offline, as serve_vllm.sh does.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

mkdir -p "$RUN_DIR" "$HF_HOME"
ensure_uv
if [ ! -x "$HFDL_VENV/bin/python" ] || ! "$HFDL_VENV/bin/python" -c 'import huggingface_hub' 2>/dev/null; then
  uv venv --python "$PYTHON_VERSION" "$HFDL_VENV"
  uv pip install --python "$HFDL_VENV/bin/python" -U "huggingface_hub[hf_xet]" hf_transfer
fi
export HF_XET_HIGH_PERFORMANCE=${HF_XET_HIGH_PERFORMANCE:-1}
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-1}

log "download $MODEL_ID revision $MODEL_REVISION into $HF_HOME"
t0=$SECONDS
out="$RUN_DIR/snapshot_path.txt"
rm -f "$out"
"$HFDL_VENV/bin/python" -c '
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], revision=sys.argv[2])
with open(sys.argv[3], "w") as f:
    f.write(path)
' "$MODEL_ID" "$MODEL_REVISION" "$out" || die "snapshot_download of $MODEL_ID revision $MODEL_REVISION failed"
snap=$(cat "$out")
[ -d "$snap" ] || die "download did not return a snapshot directory (got: $snap)"
found=$(resolve_snapshot "$MODEL_ID" "$MODEL_REVISION") || die "the offline lookup does not find the download"
[ "$found" -ef "$snap" ] || die "the offline lookup finds $found, the download wrote $snap"
{
  echo "model_id=$MODEL_ID"
  echo "requested_revision=$MODEL_REVISION"
  echo "snapshot_commit=$(basename "$snap")"
  echo "snapshot_dir=$snap"
  echo "size=$(du -shL "$snap" | cut -f1)"
  echo "huggingface_hub=$("$HFDL_VENV/bin/python" -c 'import huggingface_hub as h; print(h.__version__)')"
  echo "download_s=$((SECONDS - t0))"
  echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$RUN_DIR/model.txt"
