#!/usr/bin/env bash
# Hugging Face transformers: own venv with torch for CUDA 13.0 and the newest transformers, then a check that the
# model class builds on the meta device (no weights), versions recorded. The model card names transformers
# ("library_name: transformers"; the Hugging Face blog shows AutoModelForMultimodalLM + model.generate()).
# Settings: TF_VENV, TF_TORCH_BACKEND (default cu130: the driver supports CUDA 13.0 only), TF_PACKAGES
#   (default "torch transformers accelerate"), TF_USE_SYSTEM=1 (skip the venv: see conf.sh).
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
TF_TORCH_BACKEND=${TF_TORCH_BACKEND:-cu130}
TF_PACKAGES=${TF_PACKAGES:-"torch transformers accelerate"}
W="$RV_ROOT/$RV_NAME"; V="$W/versions.txt"
mkdir -p "$W"
if [ "${TF_USE_SYSTEM:-0}" != 1 ]; then
  ensure_uv
  [ -x "$TF_VENV/bin/python" ] || tstep 300 uv venv --python 3.12 --seed "$TF_VENV" || die "venv"
  read -r -a pk <<< "$TF_PACKAGES"
  tstep 1800 uv pip install --python "$TF_VENV/bin/python" -U "${pk[@]}" --torch-backend="$TF_TORCH_BACKEND" \
    > "$W/install.log" 2>&1 || { tail -n 30 "$W/install.log"; die "install failed (see $W/install.log)"; }
fi
[ -f "$SNAP/config.json" ] || die "no checkpoint at $SNAP (HF_HOME=$HF_HOME)"
card_probe timeout -k 10 600 "$TF_PYTHON" - "$SNAP" > "$W/check.txt" 2>&1 <<'PY' || { cat "$W/check.txt"; die "transformers cannot build the model class"; }
import sys, torch, transformers
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained(sys.argv[1])
print("torch", torch.__version__, "cuda", torch.version.cuda, "capability", torch.cuda.get_device_capability(0))
print("transformers", transformers.__version__, "architectures", cfg.architectures)
cls = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForCausalLM
with torch.device("meta"):
    m = cls.from_config(cfg)
print("class", type(m).__name__)
PY
record_versions "$V" "engine=transformers (adapter)" "python=$TF_PYTHON" "torch_backend=$TF_TORCH_BACKEND" \
  "$(cat "$W/check.txt" | tr '\n' ' ')" \
  "nvidia_smi=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
log "transformers ready ($TF_PYTHON; versions in $V)"
