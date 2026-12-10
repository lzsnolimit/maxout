#!/usr/bin/env bash
# Full baseline matrix: engine x variant x workload x max_tokens x concurrency.
# Each cell is one bench_http.py run with a hard timeout. Resumable: a cell whose JSON is complete is skipped,
# and a variant whose cells are all complete does not start its server. Run it again after a stop.
# Settings (environment; lists are space-separated):
#   RESULTS_DIR   (default $RUN_DIR/results)       one directory for all results
#   VARIANTS      (default "vllm:plain vllm:dspark sglang:balanced sglang:dspark")
#   WORKLOADS     (default "chat code agent16k agent64k")
#   CONCURRENCY   (default "1 4 8 16")
#   MAX_TOKENS    (default "256": RESULTS.md and docs/PROTOCOL.md; was "128 512" before 2026-12-09)
#   CELL_TIMEOUT  (default 1800 s per cell)
#   BENCH_ARGS    (default "--warm --ignore-eos": RESULTS.md and docs/PROTOCOL.md; was "--warm" before 2026-12-09)
#   PYTHON        (default python3: the client needs only the standard library)
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source "$BASELINES_DIR/serve_lib.sh"

RESULTS_DIR=${RESULTS_DIR:-$RUN_DIR/results}
VARIANTS=${VARIANTS:-"vllm:plain vllm:dspark sglang:balanced sglang:dspark"}
WORKLOADS=${WORKLOADS:-"chat code agent16k agent64k"}
CONCURRENCY=${CONCURRENCY:-"1 4 8 16"}
MAX_TOKENS=${MAX_TOKENS:-"256"}
CELL_TIMEOUT=${CELL_TIMEOUT:-1800}
BENCH_ARGS=${BENCH_ARGS:-"--warm --ignore-eos"}
PYTHON=${PYTHON:-python3}
mkdir -p "$RESULTS_DIR"
CELLS_LOG="$RESULTS_DIR/cells.log"
CURRENT=""

cleanup() {
  if [ -n "$CURRENT" ]; then
    log "interrupted: stop $CURRENT"
    stop_server "$CURRENT"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

cell_json() { echo "$1/${2}_rep0_${3}_c${4}_m${5}.json"; }   # dir label workload conc max_tokens
cell_done() { [ -f "$1" ] && grep -q '"complete": true' "$1"; }

port_of() { if [ "$1" = vllm ]; then echo "$VLLM_PORT"; else echo "$SGLANG_PORT"; fi; }

server_ok() { curl -sf -m 10 -o /dev/null "http://127.0.0.1:$1/health"; }

start_variant() {  # engine variant
  SERVER_NAME=$1 "$BASELINES_DIR/serve_$1.sh" "$2"
}

{
  echo "# run_baselines start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# VARIANTS=$VARIANTS WORKLOADS=$WORKLOADS CONCURRENCY=$CONCURRENCY MAX_TOKENS=$MAX_TOKENS"
  echo "# CELL_TIMEOUT=$CELL_TIMEOUT BENCH_ARGS=$BENCH_ARGS"
} >> "$CELLS_LOG"
for f in versions_vllm.json versions_sglang.json source_sglang.json model.txt; do
  [ -f "$RUN_DIR/$f" ] && cp -f "$RUN_DIR/$f" "$RESULTS_DIR/"
done

for ev in $VARIANTS; do
  engine=${ev%%:*}
  variant=${ev#*:}
  label="$engine-$variant"
  out="$RESULTS_DIR/$label"
  port=$(port_of "$engine")
  mkdir -p "$out"
  pending=0
  for w in $WORKLOADS; do for mt in $MAX_TOKENS; do for c in $CONCURRENCY; do
    cell_done "$(cell_json "$out" "$label" "$w" "$c" "$mt")" || pending=$((pending + 1))
  done; done; done
  if [ "$pending" -eq 0 ]; then
    log "$label: all cells complete; skip"
    continue
  fi
  log "$label: $pending cells to run"
  if ! start_variant "$engine" "$variant"; then
    echo "$(date -u +%FT%TZ) $label SERVER_START_FAILED" >> "$CELLS_LOG"
    cp -f "$SERVER_DIR/$engine.log" "$out/server_start_failed.log" 2>/dev/null
    continue
  fi
  CURRENT=$engine
  cp -f "$SERVER_DIR/$engine.cmd" "$out/server.cmd"
  for w in $WORKLOADS; do for mt in $MAX_TOKENS; do for c in $CONCURRENCY; do
    js=$(cell_json "$out" "$label" "$w" "$c" "$mt")
    cell_done "$js" && continue
    if ! server_ok "$port"; then
      log "$label: server not healthy before $w c$c m$mt; restart"
      echo "$(date -u +%FT%TZ) $label RESTART before $w c$c m$mt" >> "$CELLS_LOG"
      stop_server "$engine"
      CURRENT=""
      start_variant "$engine" "$variant" || { echo "$(date -u +%FT%TZ) $label SERVER_RESTART_FAILED" >> "$CELLS_LOG"; break 3; }
      CURRENT=$engine
    fi
    read -r -a bargs <<< "$BENCH_ARGS"
    t0=$SECONDS
    timeout -k 30 "$CELL_TIMEOUT" "$PYTHON" "$BASELINES_DIR/bench_http.py" \
      --targets "$label=http://127.0.0.1:$port" --workloads "$w" --concurrency "$c" --max-tokens "$mt" \
      --out-dir "$out" --skip-done --note "variant $label; server command in server.cmd" ${bargs[@]+"${bargs[@]}"} \
      >> "$out/bench.log" 2>&1
    rc=$?
    status=ok
    [ $rc -eq 0 ] || status="rc=$rc"
    [ $rc -eq 124 ] && status="TIMEOUT(${CELL_TIMEOUT}s)"
    echo "$(date -u +%FT%TZ) $label $w c$c m$mt $status $((SECONDS - t0))s" >> "$CELLS_LOG"
    log "$label $w c$c m$mt: $status ($((SECONDS - t0)) s)"
  done; done; done
  cp -f "$SERVER_DIR/$engine.log" "$out/server.log" 2>/dev/null
  stop_server "$engine"
  CURRENT=""
done

log "done; results in $RESULTS_DIR (cells.log, <label>/summary.txt, <label>/*.json)"
for s in "$RESULTS_DIR"/*/summary.txt; do
  [ -f "$s" ] && { echo "== $s"; cat "$s"; }
done
