#!/usr/bin/env bash
# One rival engine through the protocol cells (docs/PROTOCOL.md): start it, run baselines/bench_http.py on every
# cell, run the fill test of cell K, stop it, make a result archive. Runs unattended; every step has a hard limit.
#   run_rival.sh ENGINE VARIANT      ENGINE: tokenspeed | llamacpp | unsloth | transformers | ollama
#                                    VARIANT: see ENGINE/conf.sh (RV_VARIANTS)
# The engine must be installed first (ENGINE/setup.sh). Cells: workloads chat agent16k agent64k x 1 4 8 16
# streams, max_tokens 256, ignore_eos, cold pass then warm pass (bench_http.py --warm). Resumable: a cell whose
# JSON is complete is skipped (bench_http.py --skip-done).
# Output: $RESULTS_ROOT/ENGINE-VARIANT/ (bench JSON files, summary.txt, bench.log, cells.log, server.cmd,
#   server.log, versions.txt, kv_fill.json, fail_*.txt with the state at a failure) and
#   $RESULTS_ROOT/ENGINE-VARIANT.tgz.
# Settings: RESULTS_ROOT (default /content/mx/results), WORKLOADS, CONCURRENCY, MAX_TOKENS (256), CELL_TIMEOUT
#   (default 1800 s per cell), START_TIMEOUT (default HEALTH_TIMEOUT + 300 s), KV_FILL (1 = run cell K),
#   KV_TIMEOUT (default 5400 s), KV_ARGS (more kv_fill_test.py flags), BENCH_EXTRA (more bench_http.py flags),
#   PYTHON (default python3; the clients need only the standard library).
#   CARD_LOCK (default empty; a lock file that each bench cell holds, see below).
#   SKIP_CELLS (default empty; cells not to run, as WORKLOAD:STREAMS words, for example "agent64k:16"),
#   SKIP_REASON (the reason written to cells.log for each of them, default "memory limit of the shared card").
set -uo pipefail
RIVALS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$RIVALS_DIR/lib.sh"
[ $# -eq 2 ] || die "usage: run_rival.sh ENGINE VARIANT"
ENGINE=$1 VARIANT=$2
[ -f "$RIVALS_DIR/$ENGINE/conf.sh" ] || die "unknown engine '$ENGINE' (no $RIVALS_DIR/$ENGINE/conf.sh)"
. "$RIVALS_DIR/$ENGINE/conf.sh"
case " $RV_VARIANTS " in *" $VARIANT "*) ;; *) die "unknown variant '$VARIANT' of $ENGINE ($RV_VARIANTS)" ;; esac

RESULTS_ROOT=${RESULTS_ROOT:-/content/mx/results}
WORKLOADS=${WORKLOADS:-"chat agent16k agent64k"}
CONCURRENCY=${CONCURRENCY:-"1 4 8 16"}
MAX_TOKENS=${MAX_TOKENS:-256}
CELL_TIMEOUT=${CELL_TIMEOUT:-1800}
START_TIMEOUT=${START_TIMEOUT:-$((HEALTH_TIMEOUT + 300))}
KV_FILL=${KV_FILL:-1}
KV_TIMEOUT=${KV_TIMEOUT:-5400}
KV_ARGS=${KV_ARGS:-}
BENCH_EXTRA=${BENCH_EXTRA:-}
PYTHON=${PYTHON:-python3}
SKIP_CELLS=${SKIP_CELLS:-}
SKIP_REASON=${SKIP_REASON:-memory limit of the shared card}
LABEL="$ENGINE-$VARIANT"
OUT="$RESULTS_ROOT/$LABEL"
SDIR="$RV_ROOT/$RV_NAME"
URL="http://127.0.0.1:$RV_PORT"
mkdir -p "$OUT"
CELLS_LOG="$OUT/cells.log"
STARTED=0
CHILD=""

# run_child CMD...: run a long step in the background and wait for it, so that a TERM (the hard limit of a queue
# runner) runs the traps at once: finish() then stops the child, stops the server and writes the archive.
run_child() {
  "$@" &
  CHILD=$!
  wait "$CHILD"
  local rc=$?
  CHILD=""
  return "$rc"
}

capture_state() {  # capture_state TAG: last 100 server log lines and nvidia-smi into OUT/fail_TAG.txt
  {
    echo "# state at failure '$1', $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "## last 100 lines of $SDIR/$RV_NAME.log"
    tail -n 100 "$SDIR/$RV_NAME.log" 2>/dev/null
    echo "## nvidia-smi"
    timeout -k 5 30 nvidia-smi 2>&1
    echo "## server process"
    [ -f "$SDIR/$RV_NAME.pid" ] && ps -o pid,etime,rss,cmd -p "$(cat "$SDIR/$RV_NAME.pid")" 2>&1
  } > "$OUT/fail_$1.txt"
  log "state captured in $OUT/fail_$1.txt"
}

start_engine() {
  timeout -k 10 "$START_TIMEOUT" "$RIVALS_DIR/$ENGINE/serve.sh" "$VARIANT" >> "$OUT/start.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "$(date -u +%FT%TZ) $LABEL SERVER_START_FAILED rc=$rc" >> "$CELLS_LOG"
    capture_state "start_$(date -u +%H%M%S)"
    timeout -k 10 "$((STOP_TIMEOUT + 30))" "$RIVALS_DIR/$ENGINE/stop.sh" >> "$OUT/start.log" 2>&1
    return 1
  fi
  STARTED=1
  cp -f "$SDIR/$RV_NAME.cmd" "$OUT/server.cmd" 2>/dev/null
}

# The traps can run inside a redirected step (bench.log): fd 3 and 4 keep the stdout and stderr of the script.
exec 3>&1 4>&2
finish() { finish_steps >&3 2>&4; }
finish_steps() {
  if [ -n "$CHILD" ]; then
    log "$LABEL: stop the running step (pid $CHILD)"
    kill -TERM "$CHILD" 2>/dev/null
    wait "$CHILD" 2>/dev/null
    CHILD=""
  fi
  if [ "$STARTED" = 1 ]; then
    cp -f "$SDIR/$RV_NAME.log" "$OUT/server.log" 2>/dev/null
    timeout -k 10 "$((STOP_TIMEOUT + 30))" "$RIVALS_DIR/$ENGINE/stop.sh" >> "$OUT/start.log" 2>&1
    STARTED=0
  fi
  cp -f "$SDIR/versions.txt" "$OUT/versions.txt" 2>/dev/null
  tar -czf "$RESULTS_ROOT/$LABEL.tgz" -C "$RESULTS_ROOT" "$LABEL" 2>/dev/null &&
    log "archive $RESULTS_ROOT/$LABEL.tgz"
  # Under the queue runner: a copy into the output directory of the item (its result archive).
  [ -n "${MX_OUT:-}" ] && [ -d "$MX_OUT" ] && cp -f "$RESULTS_ROOT/$LABEL.tgz" "$MX_OUT/" 2>/dev/null
}
trap finish EXIT
trap 'exit 130' INT TERM

{
  echo "# run_rival $LABEL start $(date -u +%Y-%m-%dT%H:%M:%SZ) mark='$RV_MARK'"
  echo "# WORKLOADS=$WORKLOADS CONCURRENCY=$CONCURRENCY MAX_TOKENS=$MAX_TOKENS CELL_TIMEOUT=$CELL_TIMEOUT"
} >> "$CELLS_LOG"
start_engine || exit 1

# CARD_LOCK: when set, each bench cell holds this lock file (flock), so that a timed run of another job on the
# same card (which takes the same lock) and a cell never overlap. The wait for the lock is inside CELL_TIMEOUT.
lockx=(env)
[ -n "${CARD_LOCK:-}" ] && lockx=(flock "$CARD_LOCK")
rc_all=0
for w in $WORKLOADS; do
  for c in $CONCURRENCY; do
    case " $SKIP_CELLS " in
      *" $w:$c "*)
        echo "$(date -u +%FT%TZ) $LABEL $w c$c m$MAX_TOKENS NOT_RUN ($SKIP_REASON)" >> "$CELLS_LOG"
        log "$LABEL $w c$c: not run ($SKIP_REASON)"
        continue ;;
    esac
    if ! curl -sf -m 10 -o /dev/null "$URL$RV_HEALTH"; then
      log "$LABEL: server not healthy before $w c$c; restart"
      echo "$(date -u +%FT%TZ) $LABEL RESTART before $w c$c" >> "$CELLS_LOG"
      capture_state "unhealthy_${w}_c$c"
      cp -f "$SDIR/$RV_NAME.log" "$OUT/server.log.before_restart_${w}_c$c" 2>/dev/null
      timeout -k 10 "$((STOP_TIMEOUT + 30))" "$RIVALS_DIR/$ENGINE/stop.sh" >> "$OUT/start.log" 2>&1
      STARTED=0
      start_engine || { rc_all=1; break 2; }
    fi
    read -r -a bx <<< "$BENCH_EXTRA"
    t0=$SECONDS
    run_child timeout -k 30 "$CELL_TIMEOUT" "${lockx[@]}" "$PYTHON" "$BASELINES_DIR/bench_http.py" \
      --targets "$LABEL=$URL" --workloads "$w" --concurrency "$c" --max-tokens "$MAX_TOKENS" \
      --ignore-eos --warm --out-dir "$OUT" --skip-done \
      --note "rival $LABEL; mark: ${RV_MARK:-native}; server command in server.cmd" ${bx[@]+"${bx[@]}"} \
      >> "$OUT/bench.log" 2>&1
    rc=$?
    status=ok
    [ $rc -eq 0 ] || { status="rc=$rc"; rc_all=1; }
    [ $rc -eq 124 ] && status="TIMEOUT(${CELL_TIMEOUT}s)"
    [ $rc -eq 0 ] || capture_state "${w}_c$c"
    echo "$(date -u +%FT%TZ) $LABEL $w c$c m$MAX_TOKENS $status $((SECONDS - t0))s" >> "$CELLS_LOG"
    log "$LABEL $w c$c: $status ($((SECONDS - t0)) s)"
  done
done

if [ "$KV_FILL" = 1 ] && [ "$STARTED" = 1 ]; then
  read -r -a kx <<< "$KV_ARGS"
  t0=$SECONDS
  run_child timeout -k 30 "$KV_TIMEOUT" "$PYTHON" "$RIVALS_DIR/kv_fill_test.py" --url "$URL" --out "$OUT/kv_fill.json" \
    --budget-s "$((KV_TIMEOUT - 600 > 60 ? KV_TIMEOUT - 600 : 60))" ${kx[@]+"${kx[@]}"} >> "$OUT/kv_fill.log" 2>&1
  rc=$?
  [ $rc -eq 0 ] || { capture_state kv_fill; rc_all=1; }
  echo "$(date -u +%FT%TZ) $LABEL K kv_fill rc=$rc $((SECONDS - t0))s" >> "$CELLS_LOG"
  log "$LABEL cell K: rc=$rc ($((SECONDS - t0)) s)"
fi
log "$LABEL done (rc $rc_all); results in $OUT"
exit "$rc_all"
