#!/bin/bash
# Protocol cells of this engine behind its HTTP server (docs/PROTOCOL.md), in ONE exclusive hold of the card lock:
# start mx_server --real-engine, smoke test, the cells with baselines/bench_http.py, optional cell K, stop.
# Usage: tools/protocol/run_own_cells.sh BUILD_DIR MODEL_DIR OUT_DIR
# Settings (environment):
#   CELLS       list of WORKLOAD:STREAMS, in run order (default "chat:16 agent64k:16"; empty: no cell)
#   STREAMS     slots of the server (default 16)      STREAM_CTX  most positions of one stream (default 92160:
#               the longest agent64k prompt of 16 streams has 91,434 tokens)
#   MEM         device memory limit of the engine, GiB (default 93)
#   CHUNK       prefill chunk rows (default 2048)     P           prefill chunks between two decode rounds (default 8)
#   WEIGHTS     expert weight definition hf | exact | bf16 (default hf)
#   SERVER_FLAGS  more mx_server flags                SERVER_ENV  "VAR=VALUE ..." for the server process
#   MAX_TOKENS  (default 256)   LABEL (default own-plain)   RUN_TAG (default a1)   REP (repeat index, default 0)
#   SMOKE       1: one request alone and again with 3 other streams must give the same text (default 1)
#   KV_HOLD     arguments of tools/protocol/kv_hold_test.py; empty: cell K does not run (default empty)
#   HOLD_S      longest hold of the lock, seconds (default 1500); a cell that does not fit in the rest is cut
#   OTHER_MIB   refuse to start when other processes hold more than this on the card (default 2000)
#   LOCK        (default /content/mx/card.lock)       PORT (default 0: the system chooses)
# Files in OUT_DIR: server.log, server.pid, port, smoke_*.json, bench JSON files and summary.txt of bench_http,
# status_*.json (GET /api/status after each cell), run.log. Exit code 0: all steps that ran passed.
set -u
B=${1:?build dir}; M=${2:?model dir}; O=${3:?out dir}
T=$(cd "$(dirname "$0")" && pwd); SRC=$(dirname "$(dirname "$T")")
CELLS=${CELLS-"chat:16 agent64k:16"}; STREAMS=${STREAMS:-16}; STREAM_CTX=${STREAM_CTX:-92160}; MEM=${MEM:-93}
CHUNK=${CHUNK:-2048}; P=${P:-8}; WEIGHTS=${WEIGHTS:-hf}; SERVER_FLAGS=${SERVER_FLAGS:-}; SERVER_ENV=${SERVER_ENV:-}
# The server has the draft model on by default; this script measures plain rounds unless SERVER_FLAGS turns it on
# again (a later flag wins; run_own_cells_draft.sh does that).
PLAIN_FLAGS=${PLAIN_FLAGS---no-draft}
MAX_TOKENS=${MAX_TOKENS:-256}; LABEL=${LABEL:-own-plain}; RUN_TAG=${RUN_TAG:-a1}; REP=${REP:-0}; SMOKE=${SMOKE:-1}
KV_HOLD=${KV_HOLD:-}; HOLD_S=${HOLD_S:-1500}; OTHER_MIB=${OTHER_MIB:-2000}; LOCK=${LOCK:-/content/mx/card.lock}; PORT=${PORT:-0}
DATA_DIR=${DATA_DIR:-$SRC/baselines/data}
mkdir -p "$O"
if [ "${MX_OWN_CELLS_LOCKED:-0}" != 1 ]; then
  # Take the exclusive lock, then run this script again inside it with a hard time limit.
  MX_OWN_CELLS_LOCKED=1 exec flock -x -w "${LOCK_WAIT_S:-3600}" "$LOCK" timeout -k 20 "$((HOLD_S + 60))" bash "$0" "$@"
fi
T0=$(date +%s); fail=0
say() { echo "$(date -u +%T) $*" | tee -a "$O/run.log"; }
left() { echo $((HOLD_S - ($(date +%s) - T0))); }
apps() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';'; }
stop_server() {
  [ -s "$O/server.pid" ] || return 0
  local p; p=$(cat "$O/server.pid")
  kill -TERM "$p" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  kill -KILL "$p" 2>/dev/null
  rm -f "$O/server.pid"
  say "server stopped; card apps after: [$(apps)]"
}
trap stop_server EXIT
say "hold start: cells [$CELLS] streams $STREAMS stream_ctx $STREAM_CTX mem $MEM chunk $CHUNK P $P weights $WEIGHTS flags [$SERVER_FLAGS] env [$SERVER_ENV]"
other=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s += $1} END {print s + 0}')
say "card apps before: [$(apps)] other_mib=$other"
if [ "$other" -gt "$OTHER_MIB" ]; then say "REFUSED: other processes hold $other MiB on the card"; exit 3; fi

rm -f "$O/port"
# shellcheck disable=SC2086
env $SERVER_ENV "$B/mx_server" --tokenizer "$M/tokenizer.json" --real-engine --model "$M" --expert-weights "$WEIGHTS" \
  --streams "$STREAMS" --chunk "$CHUNK" --chunks-per-step "$P" --stream-ctx "$STREAM_CTX" --mem-limit-gib "$MEM" \
  --port "$PORT" --port-file "$O/port" $PLAIN_FLAGS $SERVER_FLAGS > "$O/server.log" 2>&1 &
SP=$!; echo "$SP" > "$O/server.pid"
for _ in $(seq 1 "${START_S:-420}"); do [ -s "$O/port" ] && break; kill -0 "$SP" 2>/dev/null || break; sleep 1; done
if [ ! -s "$O/port" ]; then say "FAIL: the server did not start: $(tail -3 "$O/server.log" | tr '\n' ' ')"; exit 1; fi
URL="http://127.0.0.1:$(cat "$O/port")"
say "server up after $(( $(date +%s) - T0 )) s: $(grep -h 'listening\|^memory' "$O/server.log" | tr '\n' ' ')"
say "card: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader) apps [$(apps)]"

if [ "$SMOKE" = 1 ]; then
  req() { curl -s -m 300 "$URL/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":48,\"temperature\":0}"; }
  req "Write one sentence about rivers." > "$O/smoke_alone.json"
  req "Write one sentence about rivers." > "$O/smoke_together_0.json" & R0=$!
  req "Count from one to twelve in words." > "$O/smoke_together_1.json" & R1=$!
  req "What is the capital of France? Answer in one word." > "$O/smoke_together_2.json" & R2=$!
  req "Name three colours." > "$O/smoke_together_3.json" & R3=$!
  wait $R0 $R1 $R2 $R3
  python3 - "$O" <<'PY' | tee -a "$O/run.log"
import json, sys
o = sys.argv[1]
def text(f):
    try:
        d = json.load(open(o + "/" + f))
        m = d["choices"][0]["message"]
        return (m.get("content") or "") + "|" + (m.get("reasoning_content") or ""), d.get("usage", {})
    except Exception as e:
        return "ERROR %r" % (e,), {}
a, ua = text("smoke_alone.json"); b, ub = text("smoke_together_0.json")
others = [text("smoke_together_%d.json" % i)[0] for i in (1, 2, 3)]
ok = a == b and not a.startswith("ERROR") and all(not x.startswith("ERROR") for x in others)
print("smoke: same answer alone and with 3 other streams:", ok, "| usage", ua, "| text", repr(a[:100]))
sys.exit(0 if ok else 1)
PY
  if [ "${PIPESTATUS[0]}" != 0 ]; then say "FAIL: smoke test"; exit 1; fi
fi

NOTE="own engine, plain decode, expert weights $WEIGHTS, BF16 KV, chunk $CHUNK, P $P, streams $STREAMS, stream_ctx $STREAM_CTX, mem $MEM; $SERVER_ENV $SERVER_FLAGS"
for cell in $CELLS; do
  w=${cell%%:*}; c=${cell##*:}; l=$(left)
  if [ "$l" -lt 60 ]; then say "SKIP $cell: $l s left in the hold"; fail=1; continue; fi
  say "cell $cell start ($l s left)"
  timeout -k 10 "$l" python3 "$SRC/baselines/bench_http.py" --targets "$LABEL=$URL" --workloads "$w" --concurrency "$c" \
    --max-tokens "$MAX_TOKENS" --ignore-eos --warm --neutral-header --server-pids "$SP" --run-tag "$RUN_TAG" --rep-offset "$REP" \
    --data-dir "$DATA_DIR" --timeout 3600 --note "$NOTE" --out-dir "$O" >> "$O/bench_$w.c$c.log" 2>&1
  rc=$?
  curl -s -m 10 "$URL/api/status" > "$O/status_${w}_c${c}_rep$REP.json"
  say "cell $cell rc=$rc: $(grep -h "^$LABEL" "$O/bench_$w.c$c.log" | tail -2 | tr -s ' ' | tr '\n' '|')"
  [ $rc = 0 ] || fail=1
done

if [ -n "$KV_HOLD" ]; then
  l=$(left)
  say "cell K start ($l s left): $KV_HOLD"
  # shellcheck disable=SC2086
  timeout -k 10 "$l" python3 "$T/kv_hold_test.py" --url "$URL" $KV_HOLD --out "$O/kv_hold_$LABEL.json" > "$O/kv_hold.log" 2>&1
  rc=$?
  curl -s -m 10 "$URL/api/status" > "$O/status_kv_hold.json"
  say "cell K rc=$rc: $(tail -3 "$O/kv_hold.log" | tr '\n' '|')"
  [ $rc = 0 ] || fail=1
fi
say "hold end after $(( $(date +%s) - T0 )) s: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
