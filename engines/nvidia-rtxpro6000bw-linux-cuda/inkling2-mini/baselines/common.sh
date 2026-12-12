# Shared settings of the baseline scripts. Source it; do not run it.
# Every value can be set in the environment before a script runs.

BASELINES_DIR=${BASELINES_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
BASE_DIR=${BASE_DIR:-/content}                        # Colab local disk
RUN_DIR=${RUN_DIR:-$BASE_DIR/baseline-runs}           # versions, server logs, PID files, results
PYTHON_VERSION=${PYTHON_VERSION:-3.12}

# One shared Hugging Face cache for all frameworks: the model is downloaded one time.
export HF_HOME=${HF_HOME:-$BASE_DIR/hf_home}
MODEL_ID=${MODEL_ID:-thinkingmachines/Inkling-2-Mini}
# A branch, tag, full commit hash or commit hash prefix. Default: the commit of RESULTS.md (the branch main moves:
# on 2026-12-11 it moved to 5703cc20, a README change).
MODEL_REVISION=${MODEL_REVISION:-fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}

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

# resolve_snapshot MODEL_ID REVISION: print the snapshot directory of MODEL_ID at REVISION in the local HF cache
# (${HF_HUB_CACHE:-$HF_HOME/hub}). No network and no Python. REVISION: a full commit hash; a branch or tag that
# has a refs/ file; or a commit hash prefix (7 to 39 hex characters) of exactly one snapshot. A MODEL_ID that is
# a directory is printed as it is. Return 1 with a message on stderr when no complete snapshot is found.
resolve_snapshot() {
  local id=$1 rev=$2
  if [ -d "$id" ]; then printf '%s\n' "$id"; return 0; fi
  local repo="${HF_HUB_CACHE:-$HF_HOME/hub}/models--${id//\//--}" commit="" d n=0
  if [[ "$rev" =~ ^[0-9a-f]{40}$ ]]; then
    commit=$rev
  elif [ -f "$repo/refs/$rev" ]; then
    commit=$(cat "$repo/refs/$rev")
  elif [[ "$rev" =~ ^[0-9a-f]{7,39}$ ]]; then
    for d in "$repo/snapshots/$rev"*; do
      if [ -d "$d" ]; then commit=${d##*/}; n=$((n + 1)); fi
    done
    if [ "$n" -gt 1 ]; then log "ERROR: revision $rev matches $n snapshots in $repo/snapshots" >&2; return 1; fi
  fi
  if [ -z "$commit" ] || [ ! -f "$repo/snapshots/$commit/config.json" ]; then
    log "ERROR: no complete snapshot of $id at revision $rev in $repo" >&2
    return 1
  fi
  printf '%s\n' "$repo/snapshots/$commit"
}
