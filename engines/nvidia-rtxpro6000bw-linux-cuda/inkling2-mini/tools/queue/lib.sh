# Common shell functions of bootstrap.sh and of the queue items. Source it, do not run it.
# Environment:
#   MX_ROOT  work area of the VM (default /content/mx). The tests use a temporary directory.
#   MX_DRY   1 = dry run: no GPU, no network; each step prints what it would do, fake outputs are made.
#   MX_OUT   output directory of the current item (the runner sets it; it goes into the result archive).
#   MX_PIDS_FILE  file for the pids of detached servers (the runner kills their process groups at the end).
R=${MX_ROOT:-/content/mx}
DRY=${MX_DRY:-0}
Q=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$R/eng                                  # engine tree (unpacked from the pack archive)
export HF_HOME=${HF_HOME:-/content/hf}
MODEL_ID=thinkingmachines/Inkling-2-Mini
MODEL_REV=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
SNAP=$HF_HOME/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/$MODEL_REV
OUT=${MX_OUT:-$R/queue/items/manual/out}
mkdir -p "$OUT"

ts() { date -u +%FT%TZ; }
log() { echo "[$(ts)] $*"; }

# step TIMEOUT_S CMD ARGS...: one command with a hard timeout (TERM, then KILL 20 s later).
# Dry run: print the command only. Returns the exit code of the command (124 = timeout).
step() {
    local t=$1; shift
    if [ "$DRY" = 1 ]; then log "DRY step (timeout ${t}s): $*"; return 0; fi
    log "step (timeout ${t}s): $*"
    timeout -k 20 "$t" "$@"
    local rc=$?
    [ $rc = 124 ] && log "step TIMEOUT after ${t}s: $1"
    log "step rc=$rc: $1"
    return $rc
}

# shstep TIMEOUT_S 'shell text': like step, for a shell command line.
shstep() { local t=$1; shift; step "$t" bash -c "$*"; }

# fake FILE [TEXT]: in a dry run, make a fake output file (an existing file is kept). No effect in a real run.
fake() {
    [ "$DRY" = 1 ] || return 0
    [ -e "$1" ] && return 0
    mkdir -p "$(dirname "$1")"
    printf '%s\n' "${2:-dry-run fake output}" > "$1"
}

# gpu_snap LABEL: one line of GPU state (memory, load, temperature, power). Hard timeout 20 s.
gpu_snap() {
    local to="timeout 20"
    [ "$DRY" = 1 ] && to=""    # (macOS has no timeout command; the dry run uses a fake nvidia-smi)
    echo "== GPU $1 $(ts): $($to nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader 2>&1 | head -1)"
}

# need_file FILE WHAT: stop the item with exit code 75 (SKIPPED) when a needed file is missing.
need_file() {
    [ "$DRY" = 1 ] && return 0
    [ -e "$1" ] && return 0
    log "SKIP: $2 is missing ($1)"
    exit 75
}

# tf_pp: PYTHONPATH with the transformers location that bootstrap job tf chose (file $R/boot/tf.env).
tf_pp() {
    local pp=""
    [ -f "$R/boot/tf.env" ] && pp=$(cat "$R/boot/tf.env")
    echo "$pp${PYTHONPATH:+:$PYTHONPATH}"
}

# weights_file: the safetensors file that holds the unembedding (from the index of the checkpoint).
weights_file() {
    if [ -f "$SNAP/model.safetensors.index.json" ]; then
        python3 -c "import json,sys; print(sys.argv[1] + '/' + json.load(open(sys.argv[1] + '/model.safetensors.index.json'))['weight_map']['model.llm.unembed.weight'])" "$SNAP"
    else
        echo "$SNAP/model-00001-of-00001.safetensors"
    fi
}
