# Hugging Face transformers settings (served through ../openai_adapter.py: numbers are marked "adapter").
RV_NAME=transformers
RV_PORT=${TF_PORT:-8103}
RV_HEALTH=/health
RV_VARIANTS="plain"
RV_MARK="adapter"
TF_VENV=${TF_VENV:-$RV_ROOT/transformers/venv}
# TF_PYTHON: the interpreter of the adapter. Default: the venv of setup.sh. TF_USE_SYSTEM=1: the system Python of
# the VM (torch of the vLLM install) with the transformers location of the queue bootstrap ($MX_ROOT/boot/tf.env).
if [ "${TF_USE_SYSTEM:-0}" = 1 ]; then
  TF_PYTHON=${TF_PYTHON:-python3}
  _tfenv=${MX_ROOT:-/content/mx}/boot/tf.env
  [ -s "$_tfenv" ] && export PYTHONPATH="$(cat "$_tfenv")${PYTHONPATH:+:$PYTHONPATH}"
else
  TF_PYTHON=${TF_PYTHON:-$TF_VENV/bin/python}
fi
