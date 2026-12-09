# Shared settings of the baseline scripts. Source it; do not run it.
# Every value can be set in the environment before a script runs.

BASELINES_DIR=${BASELINES_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
BASE_DIR=${BASE_DIR:-/content}                        # Colab local disk
RUN_DIR=${RUN_DIR:-$BASE_DIR/baseline-runs}           # versions, server logs, PID files, results
PYTHON_VERSION=${PYTHON_VERSION:-3.12}

# One shared Hugging Face cache for all frameworks: the model is downloaded one time.
export HF_HOME=${HF_HOME:-$BASE_DIR/hf_home}
MODEL_ID=${MODEL_ID:-thinkingmachines/Inkling-2-Mini}
MODEL_REVISION=${MODEL_REVISION:-main}                # a branch, tag or full commit hash

VLLM_VENV=${VLLM_VENV:-$BASE_DIR/venv-vllm}
SGLANG_VENV=${SGLANG_VENV:-$BASE_DIR/venv-sglang}
HFDL_VENV=${HFDL_VENV:-$BASE_DIR/venv-hf}

VLLM_PORT=${VLLM_PORT:-8000}
SGLANG_PORT=${SGLANG_PORT:-30000}

log() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    log "uv not found: python3 -m pip install uv"
    python3 -m pip install -q uv || die "cannot install uv"
  fi
}

# Flag strings become arrays with: read -r -a NAME <<< "$STRING" (words split on spaces, no globbing).
# An array that can be empty is expanded as ${NAME[@]+"${NAME[@]}"} (safe with set -u in every bash).
