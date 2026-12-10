# Server start, health wait and stop. Source it after common.sh; do not run it.
# Files of a server NAME: $RUN_DIR/servers/NAME.{pid,log,cmd,match}.

SERVER_DIR=${SERVER_DIR:-$RUN_DIR/servers}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-2400}   # seconds; the first start loads ~ the whole model and captures graphs
STOP_TIMEOUT=${STOP_TIMEOUT:-90}

pid_alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }

# start_server NAME PORT MATCH CMD...   (MATCH: a string that the command line of the process must contain)
start_server() {
  local name=$1 port=$2 match=$3; shift 3
  mkdir -p "$SERVER_DIR"
  local pidf="$SERVER_DIR/$name.pid" logf="$SERVER_DIR/$name.log"
  if [ -f "$pidf" ] && pid_alive "$(cat "$pidf")"; then
    die "$name is already running (pid $(cat "$pidf")); run stop_server.sh $name first"
  fi
  if curl -s -m 3 -o /dev/null "http://127.0.0.1:$port/health"; then
    die "port $port already answers; another server is running there"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    log "GPU before start: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
  fi
  [ -f "$logf" ] && mv -f "$logf" "$logf.prev"
  {
    echo "# start_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# name: $name  port: $port  HF_HOME: $HF_HOME  HF_HUB_OFFLINE: ${HF_HUB_OFFLINE:-}"
    printf '# effective command:'
    printf ' %q' "$@"
    echo
  } > "$logf"
  printf '%q ' "$@" > "$SERVER_DIR/$name.cmd"
  echo "$match" > "$SERVER_DIR/$name.match"
  rm -f "$pidf"
  log "start $name: $(cat "$SERVER_DIR/$name.cmd")"
  # New session (setsid) and no hang-up (nohup): the server outlives this shell. The inner bash writes its
  # own PID, then becomes the server (exec), so the PID file holds the server PID, which leads its group.
  setsid nohup bash -c 'echo $$ > "$0"; exec "$@"' "$pidf" "$@" >> "$logf" 2>&1 < /dev/null &
  local i
  for i in $(seq 1 50); do
    [ -s "$pidf" ] && break
    sleep 0.1
  done
  [ -s "$pidf" ] || die "$name did not write its PID file"
  log "$name pid $(cat "$pidf"), log $logf"
}

# wait_healthy NAME PORT [TIMEOUT]: 0 when /health and /v1/models answer; else stop the server, return 1.
wait_healthy() {
  local name=$1 port=$2 timeout=${3:-$HEALTH_TIMEOUT}
  local pidf="$SERVER_DIR/$name.pid" logf="$SERVER_DIR/$name.log"
  local t0=$SECONDS pid
  pid=$(cat "$pidf")
  while true; do
    if ! pid_alive "$pid"; then
      log "ERROR: $name (pid $pid) exited during start; last log lines:" >&2
      tail -n 40 "$logf" >&2
      rm -f "$pidf"
      return 1
    fi
    if curl -sf -m 5 -o /dev/null "http://127.0.0.1:$port/health" &&
       curl -sf -m 5 -o /dev/null "http://127.0.0.1:$port/v1/models"; then
      log "$name healthy after $((SECONDS - t0)) s"
      echo "# healthy_after_s: $((SECONDS - t0))" >> "$SERVER_DIR/$name.cmd"
      return 0
    fi
    if [ $((SECONDS - t0)) -ge "$timeout" ]; then
      log "ERROR: $name not healthy after $timeout s; last log lines:" >&2
      tail -n 40 "$logf" >&2
      stop_server "$name"
      return 1
    fi
    sleep 5
  done
}

# stop_server NAME: kill the process group of the PID in the PID file, and nothing else.
stop_server() {
  local name=$1
  local pidf="$SERVER_DIR/$name.pid" matchf="$SERVER_DIR/$name.match"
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
  local match=""
  [ -f "$matchf" ] && match=$(cat "$matchf")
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
  echo "# stop_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$SERVER_DIR/$name.log"
  if command -v nvidia-smi >/dev/null 2>&1; then
    log "GPU after stop: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
  fi
}
