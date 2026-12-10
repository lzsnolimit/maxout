# Shared functions of the rival engine scripts (tools/rivals/ENGINE/{setup,serve,stop}.sh and run_rival.sh).
# Source it; do not run it. Pattern: baselines/serve_lib.sh (not changed; this file is a copy with a health
# path per engine and a hard timeout on every step).
# Environment (each value can be set before a script runs):
#   RV_ROOT    work area of the rival engines on the VM (default /content/rv): RV_ROOT/ENGINE/ holds the venv or
#              build, downloads, versions.txt, and the server files ENGINE.{pid,log,cmd,match}
#   HF_HOME    shared Hugging Face cache (default /content/hf; the official checkpoint is there)
#   HEALTH_TIMEOUT  seconds to wait for a healthy server (default 2400)
#   STOP_TIMEOUT    seconds between SIGTERM and SIGKILL (default 90)

RIVALS_DIR=${RIVALS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
ENGINE_DIR=${ENGINE_DIR:-$(cd "$RIVALS_DIR/../.." && pwd)}
BASELINES_DIR=${BASELINES_DIR:-$ENGINE_DIR/baselines}
RV_ROOT=${RV_ROOT:-/content/rv}
export HF_HOME=${HF_HOME:-/content/hf}
MODEL_ID=${MODEL_ID:-thinkingmachines/Inkling-2-Mini}
MODEL_REV=${MODEL_REV:-fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}
SNAP=${SNAP:-$HF_HOME/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/$MODEL_REV}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-2400}
STOP_TIMEOUT=${STOP_TIMEOUT:-90}
# The CUDA 13.0 toolkit of the VM first (SGLang lesson of baselines/RESULTS.md: JIT builds need it).
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
case ":$PATH:" in *":$CUDA_HOME/bin:"*) ;; *) export PATH="$CUDA_HOME/bin:$PATH" ;; esac

log() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

# tstep SECONDS CMD ARGS...: one command with a hard timeout (SIGTERM, SIGKILL 10 s later). Returns its exit code.
tstep() {
  local t=$1; shift
  log "step (timeout ${t}s): $*"
  timeout -k 10 "$t" "$@"
  local rc=$?
  [ "$rc" = 124 ] && log "step TIMEOUT after ${t}s: $1"
  [ "$rc" = 0 ] || log "step rc=$rc: $1"
  return "$rc"
}

# card_probe CMD ARGS...: a short GPU command of a setup (device list, torch probe). When CARD_LOCK is set (a
# card shared with timed jobs that take the same lock), it runs under a shared flock on that file (wait at most
# 3600 s), so that it never overlaps an exclusive timing. CMD must be a program, not a shell function.
card_probe() {
  if [ -n "${CARD_LOCK:-}" ]; then flock -s -w 3600 "$CARD_LOCK" "$@"; else "$@"; fi
}

# ensure_uv: uv on PATH (the VM has it; else one pip install with a hard timeout).
ensure_uv() {
  command -v uv >/dev/null 2>&1 && return 0
  tstep 300 python3 -m pip install -q uv || die "cannot install uv"
}

# record_versions FILE KEY=VALUE...: append lines to the versions file of an engine, with the time.
record_versions() {
  local f=$1; shift
  mkdir -p "$(dirname "$f")"
  { echo "# recorded_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; printf '%s\n' "$@"; } >> "$f"
}

# hf_get REPO DEST FILE...: download files of a public Hugging Face repository into DEST (hard timeout).
# Uses the hf CLI of the engine venv when HF_CLI is set, else "hf" or "huggingface-cli" on PATH.
hf_get() {
  local repo=$1 dest=$2; shift 2
  local cli=${HF_CLI:-}
  if [ -z "$cli" ]; then
    if command -v hf >/dev/null 2>&1; then cli=hf; else cli=huggingface-cli; fi
  fi
  mkdir -p "$dest"
  tstep "${DL_TIMEOUT:-3600}" "$cli" download "$repo" "$@" --local-dir "$dest"
}

pid_alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }

# pid_start PID: start time of the process (field 22 of /proc/PID/stat, clock ticks since boot); empty without /proc.
# A PID with the same start time is the same process, also when it changed its title (TokenSpeed: "ts-serve").
pid_start() { [ -r "/proc/$1/stat" ] && sed 's/.*) //' "/proc/$1/stat" | awk '{print $20}'; }

# start_detached NAME DIR PORT MATCH CMD...: start CMD in a new session (setsid), log to DIR/NAME.log,
# PID in DIR/NAME.pid. MATCH: a string that the command line of the process must contain (stop checks it).
start_detached() {
  local name=$1 dir=$2 port=$3 match=$4; shift 4
  mkdir -p "$dir"
  local pidf="$dir/$name.pid" logf="$dir/$name.log"
  if [ -f "$pidf" ] && pid_alive "$(cat "$pidf")"; then
    die "$name is already running (pid $(cat "$pidf")); run its stop.sh first"
  fi
  if curl -s -m 3 -o /dev/null "http://127.0.0.1:$port/"; then
    die "port $port already answers; another server is running there"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    log "GPU before start: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
  fi
  [ -f "$logf" ] && mv -f "$logf" "$logf.prev"
  {
    echo "# start_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# name: $name  port: $port  HF_HOME: $HF_HOME"
    printf '# effective command:'
    printf ' %q' "$@"
    echo
  } > "$logf"
  printf '%q ' "$@" > "$dir/$name.cmd"
  echo >> "$dir/$name.cmd"
  echo "$match" > "$dir/$name.match"
  rm -f "$pidf"
  log "start $name: $(head -n 1 "$dir/$name.cmd")"
  # The inner bash writes its own PID, then becomes the server (exec): the PID leads the new process group.
  setsid nohup bash -c 'echo $$ > "$0"; exec "$@"' "$pidf" "$@" >> "$logf" 2>&1 < /dev/null &
  local i
  for i in $(seq 1 50); do
    [ -s "$pidf" ] && break
    sleep 0.1
  done
  [ -s "$pidf" ] || die "$name did not write its PID file"
  pid_start "$(cat "$pidf")" > "$dir/$name.start" || true
  # The queue runner kills the process groups listed in MX_PIDS_FILE when an item ends (tools/queue/lib.sh).
  [ -n "${MX_PIDS_FILE:-}" ] && cat "$pidf" >> "$MX_PIDS_FILE"
  log "$name pid $(cat "$pidf"), log $logf"
}

# wait_healthy NAME DIR PORT HEALTH_PATH [TIMEOUT]: 0 when HEALTH_PATH and /v1/models answer 200;
# else stop the server and return 1. The loop has a hard limit (TIMEOUT seconds).
wait_healthy() {
  local name=$1 dir=$2 port=$3 hpath=$4 timeout=${5:-$HEALTH_TIMEOUT}
  local pidf="$dir/$name.pid" logf="$dir/$name.log"
  local t0=$SECONDS pid
  pid=$(cat "$pidf")
  while true; do
    if ! pid_alive "$pid"; then
      log "ERROR: $name (pid $pid) exited during start; last log lines:" >&2
      tail -n 40 "$logf" >&2
      rm -f "$pidf"
      return 1
    fi
    if curl -sf -m 5 -o /dev/null "http://127.0.0.1:$port$hpath" &&
       curl -sf -m 5 -o /dev/null "http://127.0.0.1:$port/v1/models"; then
      log "$name healthy after $((SECONDS - t0)) s"
      echo "# healthy_after_s: $((SECONDS - t0))" >> "$dir/$name.cmd"
      return 0
    fi
    if [ $((SECONDS - t0)) -ge "$timeout" ]; then
      log "ERROR: $name not healthy after $timeout s; last log lines:" >&2
      tail -n 40 "$logf" >&2
      stop_by_pidfile "$name" "$dir"
      return 1
    fi
    sleep 5
  done
}

# stop_by_pidfile NAME DIR: kill the process group of the PID in DIR/NAME.pid, and nothing else.
stop_by_pidfile() {
  local name=$1 dir=$2
  local pidf="$dir/$name.pid" matchf="$dir/$name.match"
  if [ ! -f "$pidf" ]; then
    log "$name: no PID file ($pidf); nothing to stop"
    return 0
  fi
  local pid
  pid=$(cat "$pidf")
  if ! pid_alive "$pid"; then
    log "$name: pid $pid is not running; remove the PID file"
    rm -f "$pidf"
    return 0
  fi
  local match="" startf="$dir/$name.start"
  [ -f "$matchf" ] && match=$(cat "$matchf")
  if [ -s "$startf" ] && [ "$(pid_start "$pid")" = "$(cat "$startf")" ]; then
    match=""   # the same process as at the start (start time); its title can differ from the command line
  fi
  if [ -n "$match" ] && [ -r "/proc/$pid/cmdline" ] && ! tr '\0' ' ' < "/proc/$pid/cmdline" | grep -qF -- "$match"; then
    log "ERROR: pid $pid does not run '$match' (the PID was reused?); not killed" >&2
    return 1
  fi
  log "stop $name: SIGTERM to process group $pid"
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  local t0=$SECONDS
  while kill -0 -- "-$pid" 2>/dev/null || pid_alive "$pid"; do
    if [ $((SECONDS - t0)) -ge "$STOP_TIMEOUT" ]; then
      log "$name: still running after $STOP_TIMEOUT s; SIGKILL to process group $pid"
      kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
      sleep 2
      break
    fi
    sleep 1
  done
  rm -f "$pidf"
  echo "# stop_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$dir/$name.log"
  if command -v nvidia-smi >/dev/null 2>&1; then
    log "GPU after stop: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
  fi
}

# serve_main NAME PORT HEALTH_PATH MATCH VARIANT CMD...: the common end of every serve.sh.
serve_main() {
  local name=$1 port=$2 hpath=$3 match=$4 variant=$5; shift 5
  local dir="$RV_ROOT/$name"
  start_detached "$name" "$dir" "$port" "$match" "$@"
  echo "# variant: $variant" >> "$dir/$name.cmd"
  echo "# variant: $variant" >> "$dir/$name.log"
  wait_healthy "$name" "$dir" "$port" "$hpath" || return 1
  log "$name $variant serves on http://127.0.0.1:$port"
}
