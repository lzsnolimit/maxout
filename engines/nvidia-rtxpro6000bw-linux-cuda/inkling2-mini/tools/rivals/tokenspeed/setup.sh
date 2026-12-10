#!/usr/bin/env bash
# TokenSpeed: install the CUDA nightly wheels into its own venv, record the versions.
# Source of the commands: lightseek.org/tokenspeed/guides/getting-started ("Install CUDA nightly wheels":
# uv pip install --upgrade tokenspeed --index https://lightseek.org/whl/nightly; Python 3.11-3.13; "CUDA 13
# GPU host"). No container. NOT verified on this card: the Inkling 2 recipe has no NVIDIA command for Mini
# (validated hardware: four MI350X GPUs) and no page names sm_120 (see ../README.md).
# Settings: TS_VENV, TS_PIN (default empty = newest nightly; example: the date pin of the guide
#   "tokenspeed==0.1.1.post20261205 tokenspeed-kernel==0.1.5.post20261205 tokenspeed-engine==0.1.1.post20261205"),
#   TS_INDEX, TS_PYTHON (default 3.12).
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
TS_INDEX=${TS_INDEX:-https://lightseek.org/whl/nightly}
TS_PIN=${TS_PIN:-}
TS_PYTHON=${TS_PYTHON:-3.12}
V="$RV_ROOT/$RV_NAME/versions.txt"
mkdir -p "$RV_ROOT/$RV_NAME"
ensure_uv
[ -x "$TS_VENV/bin/python" ] || tstep 300 uv venv --python "$TS_PYTHON" --seed "$TS_VENV" || die "venv"
if [ -n "$TS_PIN" ]; then read -r -a pkgs <<< "$TS_PIN"; else pkgs=(tokenspeed); fi
tstep 1800 uv pip install --python "$TS_VENV/bin/python" --upgrade "${pkgs[@]}" --index "$TS_INDEX" \
  --index-strategy unsafe-best-match > "$RV_ROOT/$RV_NAME/install.log" 2>&1 \
  || { tail -n 30 "$RV_ROOT/$RV_NAME/install.log"; die "install failed (see $RV_ROOT/$RV_NAME/install.log)"; }
tstep 120 "$TS_VENV/bin/python" -m pip check || log "WARNING: pip check reports a problem"
card_probe timeout -k 10 300 "$TS_VENV/bin/tokenspeed" env > "$RV_ROOT/$RV_NAME/tokenspeed_env.txt" 2>&1 || log "WARNING: tokenspeed env failed"
record_versions "$V" "engine=tokenspeed" "index=$TS_INDEX" "pin=${TS_PIN:-newest}" \
  "$(timeout -k 10 60 uv pip freeze --python "$TS_VENV/bin/python" 2>/dev/null | grep -iE '^(tokenspeed|torch|flashinfer|triton|transformers)' | tr '\n' ' ')" \
  "nvidia_smi=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
card_probe timeout -k 10 120 "$TS_VENV/bin/python" -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(0))" >> "$V" 2>&1 \
  || log "WARNING: torch cannot see the card"
log "TokenSpeed ready in $TS_VENV (versions in $V)"
