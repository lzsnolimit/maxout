#!/bin/bash
# Card checks of node N1 (multi-stream engine core: stream slots, KV pool, plain decode rounds; docs/DECODE_PATH.md).
# Usage: tools/card_decode.sh BUILD_DIR MODEL_DIR IDS.json OUT_DIR
#   BUILD_DIR  build directory (the main CMakeLists.txt must include cmake/n1.cmake)
#   MODEL_DIR  directory with model-00001-of-00001.safetensors
#   IDS.json   token id file with 16,384 tokens or more
#   OUT_DIR    logs, traces and tables
# Steps (variable STEPS, default "build ctest gate bench"); each command has a hard time limit and a log file:
#   build  cmake configure and build of mx_decode, mx_ref, mx_server and the two host tests
#   ctest  host tests stream_layout and decode_round_emu
#   gate   correctness gate, for each expert weight definition of WEIGHTS (default "hf exact"):
#            ref    MX_REF=1 mx_decode --ref-single: each of the 20 sequences alone on the single-stream
#                   reference path (greedy tokens and a hash of each logit row); the tokens of sequence 0 are
#                   also compared with MX_REF=1 mx_ref --generate
#            batch  mx_decode --batch at N of GATE_N (default "1 4 8 16") slots, with MX_REF=1 (reference kernels)
#                   and without (fast kernels): the sequences start at different rounds, leave after different
#                   token counts, and their slots are used again. Each trace file must be byte-equal to the
#                   trace of the single-stream reference path.
#   gate2  launch graphs (mx_decode_pt: the engine with the per-thread default stream): for N of GATE_N, N
#          sequences of 650 + 3 i tokens that start together and make 24 tokens each, so the row count is
#          fixed and rounds 3.. run from recorded graphs. Each second round copies the logits (hash compare);
#          the other rounds compare the greedy token. Reference: the same sequences on the single-stream
#          reference path (mx_decode, MX_REF=1). Also the 20 sequences of step gate at N = 8 with mx_decode_pt.
#   bench  round time: mx_decode --bench with --expert-weights exact, REPS times (default 3), under the
#          exclusive card lock: 16 streams at a context of 650 tokens (rows 1, 4, 8, 16); LONG_REPS times
#          (default 2): 16 streams at CTX_LONG (default 16000: the largest context of 16 streams below 30 GiB
#          of device memory) and 8 streams at CTX_19K (default 19000); one time LONG_N streams (default 3) at
#          CTX_XL (default 83000).
#   sweep  (not in the default steps) mx_decode --bench --sweep-n SWEEP_N (default "16,4") at a context of 650
#          tokens: round time with each variant of the version 2 GEMM kernels per class (tuning data).
#   server (not in the default steps) mx_server --real-engine with 4 slots: one chat request alone, then the same
#          request together with 3 other requests; the answer text of the request must be the same.
# Card lock: /content/mx/card.lock (variable LOCK): shared for the gate, exclusive for the timing commands.
# Device memory: below 30 GiB (variable MEM, default 30).
# Exit code 0: the steps that ran passed.
set -u
B=${1:?build dir}; M=${2:?model dir}; IDS=${3:?token id file}; O=${4:?out dir}
T=$(cd "$(dirname "$0")" && pwd); SRC=$(dirname "$T")
STEPS=${STEPS:-"build ctest gate bench"}; WEIGHTS=${WEIGHTS:-"hf exact"}; GATE_N=${GATE_N:-"1 4 8 16"}; REPS=${REPS:-3}
GATE_MODES=${GATE_MODES:-"ref fast"}; SKIP_REF=${SKIP_REF:-0}   # SKIP_REF=1: use the reference traces that are in OUT_DIR
LOCK=${LOCK:-/content/mx/card.lock}; MEM=${MEM:-30}; CHUNK=${CHUNK:-256}
CTX_LONG=${CTX_LONG:-16000}; CTX_19K=${CTX_19K:-19000}; CTX_XL=${CTX_XL:-83000}; LONG_N=${LONG_N:-3}; BENCH_CHUNK=${BENCH_CHUNK:-256}
LONG_REPS=${LONG_REPS:-2}
T_BUILD=${T_BUILD:-1800}; T_RUN=${T_RUN:-1500}; BENCH_BIN=${BENCH_BIN:-mx_decode_pt}; BENCH_TAG=${BENCH_TAG:-}
mkdir -p "$O"; SUMMARY="$O/summary.txt"; touch "$SUMMARY"
fail=0
say() { echo "$*" | tee -a "$SUMMARY"; }
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
apps() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';'; }
# gpu MODE LIMIT LOG [VAR=VALUE...] -- COMMAND...: one device command under the card lock (MODE s or x).
gpu() {
  local mode=$1 limit=$2 log=$3; shift 3
  local envs=()
  while [ "${1:-}" != "--" ]; do envs+=("$1"); shift; done
  shift
  flock -$mode -w 3600 "$LOCK" bash -c 'b=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr "\n" ";"); echo "card_before=[$b]"; exec "$@"' _ \
    timeout --signal=TERM --kill-after=10 "$limit" env "${envs[@]}" "$@" > "$log" 2>&1
}

# The 20 sequences of the gate: OFF:LEN:NEW:START. 16 prompts of 630..675 tokens; one that passes position 1,024
# in the decode rounds (ring wrap, second pool page), one that passes 2,048, one with a last chunk of 5 rows,
# one of 1,500 tokens. Different token counts and start rounds.
SEQS=""
for i in $(seq 0 15); do SEQS="$SEQS --seq $((i * 701)):$((630 + i * 3)):$((8 + (i * 5) % 17)):$(((i * 3) % 7))"; done
SEQS="$SEQS --seq 12000:1015:20:2 --seq 3000:2040:14:0 --seq 9000:517:24:5 --seq 5000:1500:10:9"

if has build; then
  echo "== build"
  GEN=""; command -v ninja > /dev/null 2>&1 && GEN="-G Ninja"
  timeout -k 10 "$T_BUILD" cmake -S "$SRC" -B "$B" $GEN -DCMAKE_BUILD_TYPE=Release > "$O/1_configure.log" 2>&1 || fail=1
  timeout -k 10 "$T_BUILD" cmake --build "$B" -j 16 --target mx_decode mx_decode_pt mx_ref mx_server test_stream_layout test_decode_round_emu > "$O/1_build.log" 2>&1 || fail=1
  say "build: rc_fail=$fail warnings_in_n1_files=$(grep -i warning "$O/1_build.log" | grep -c 'decode_\|batch_engine\|stream_\|real_engine\|mx_decode')"
  [ -x "$B/mx_decode" ] || { say "card_decode: FAIL (no binary; see $O/1_build.log)"; exit 1; }
fi

if has ctest; then
  echo "== ctest"
  timeout -k 10 600 ctest --test-dir "$B" -R 'stream_layout|decode_round_emu' --output-on-failure > "$O/2_ctest.log" 2>&1 || fail=1
  say "ctest: $(grep -h 'tests passed\|tests failed' "$O/2_ctest.log" | tail -1)"
fi

if has gate; then
  echo "== gate"
  for w in $WEIGHTS; do
    R="$O/ref_$w"; mkdir -p "$R"
    [ "$SKIP_REF" = 1 ] && [ "$(ls "$R" | wc -l)" = 20 ] || {
    gpu s "$T_RUN" "$O/3_ref_$w.log" MX_REF=1 -- "$B/mx_decode" --model "$M" --ids "$IDS" --expert-weights "$w" --chunk "$CHUNK" --mem-limit-gib "$MEM" \
      $SEQS --ref-single --trace-dir "$R" || fail=1
    say "gate $w ref: $(grep -h '^ref_single' "$O/3_ref_$w.log" | tail -1) files=$(ls "$R" | wc -l)"
    # Sequence 0 (offset 0, 630 tokens, 8 new tokens) with mx_ref.
    gpu s "$T_RUN" "$O/3_mxref_$w.log" MX_REF=1 -- "$B/mx_ref" --model "$M" --expert-weights "$w" --chunk "$CHUNK" --max-ctx 1024 --mem-limit-gib "$MEM" \
      --generate "$IDS" --limit 630 --n 8 --out-ids "$O/mxref_$w.ids" || fail=1
    a=$(tr -s ' \n' ' ' < "$O/mxref_$w.ids" | sed 's/ $//'); b=$(awk '{printf "%s%s", (NR > 1 ? " " : ""), $2}' "$R/seq_0.trace")
    if [ -n "$a" ] && [ "$a" = "$b" ]; then say "gate $w mx_ref tokens of sequence 0: SAME ($a)"; else say "gate $w mx_ref tokens of sequence 0: DIFF (mx_ref [$a] mx_decode [$b])"; fail=1; fi
    }
    for n in $GATE_N; do
      for mode in $GATE_MODES; do
        D="$O/batch_${w}_n${n}_$mode"; mkdir -p "$D"; rm -f "$D"/*.trace
        E="MX_FAST_STATS=1"; [ $mode = ref ] && E="MX_REF=1"
        gpu s "$T_RUN" "$O/3_batch_${w}_n${n}_$mode.log" $E -- "$B/mx_decode" --model "$M" --ids "$IDS" --expert-weights "$w" --chunk "$CHUNK" \
          --mem-limit-gib "$MEM" $SEQS --batch --streams "$n" --trace-dir "$D"
        rc=$?
        same=0; diff=0
        for f in "$R"/seq_*.trace; do
          if cmp -s "$f" "$D/$(basename "$f")"; then same=$((same + 1)); else diff=$((diff + 1)); fi
        done
        res=PASS; { [ $rc != 0 ] || [ $diff != 0 ] || [ $same = 0 ]; } && { res=FAIL; fail=1; }
        say "gate $w N=$n $mode: $res rc=$rc traces_same=$same traces_diff=$diff | $(grep -h '^batch:' "$O/3_batch_${w}_n${n}_$mode.log" | tail -1) | $(grep -h '^memory:' "$O/3_batch_${w}_n${n}_$mode.log" | tail -1 | grep -o 'backend=.*')"
      done
    done
  done
fi

# cmp_tokens REF_DIR DIR: each trace of DIR against the trace of REF_DIR. A line "step token" (no logit copy in
# that round) is compared with the first two fields of the reference line. Prints "same diff".
cmp_traces() {
  python3 - "$1" "$2" <<'PY'
import glob, os, sys
ref, d = sys.argv[1], sys.argv[2]
same = diff = 0
for f in sorted(glob.glob(os.path.join(ref, "seq_*.trace"))):
    a = [l.split() for l in open(f)]
    g = os.path.join(d, os.path.basename(f))
    b = [l.split() for l in open(g)] if os.path.exists(g) else []
    ok = len(a) == len(b) and len(a) > 0 and all(x[:len(y)] == y and len(y) in (2, 4) for x, y in zip(a, b))
    same += ok; diff += not ok
print(same, diff)
PY
}

if has gate2; then
  echo "== gate2 (launch graphs)"
  for w in $WEIGHTS; do
    for n in $GATE_N; do
      S2=""; for i in $(seq 0 $((n - 1))); do S2="$S2 --seq $((i * 977)):$((650 + i * 3)):24:0"; done
      R="$O/ref2_${w}_n$n"; mkdir -p "$R"
      gpu s "$T_RUN" "$O/6_ref2_${w}_n$n.log" MX_REF=1 -- "$B/mx_decode" --model "$M" --ids "$IDS" --expert-weights "$w" --chunk "$CHUNK" --mem-limit-gib "$MEM" \
        $S2 --ref-single --trace-dir "$R" || fail=1
      D="$O/graph_${w}_n$n"; mkdir -p "$D"; rm -f "$D"/*.trace
      gpu s "$T_RUN" "$O/6_graph_${w}_n$n.log" MX_FAST_STATS=1 -- "$B/mx_decode_pt" --model "$M" --ids "$IDS" --expert-weights "$w" --chunk "$CHUNK" \
        --mem-limit-gib "$MEM" $S2 --batch --streams "$n" --logits-every 2 --trace-dir "$D"
      rc=$?
      set -- $(cmp_traces "$R" "$D")
      res=PASS; { [ $rc != 0 ] || [ "${2:-1}" != 0 ] || [ "${1:-0}" = 0 ]; } && { res=FAIL; fail=1; }
      say "gate2 $w N=$n graphs: $res rc=$rc traces_same=${1:-?} traces_diff=${2:-?} | $(grep -h '^batch:' "$O/6_graph_${w}_n$n.log" | tail -1)"
    done
    if [ -d "$O/ref_$w" ]; then
      D="$O/pt_${w}_n8"; mkdir -p "$D"; rm -f "$D"/*.trace
      gpu s "$T_RUN" "$O/6_pt_${w}_n8.log" MX_FAST_STATS=1 -- "$B/mx_decode_pt" --model "$M" --ids "$IDS" --expert-weights "$w" --chunk "$CHUNK" \
        --mem-limit-gib "$MEM" $SEQS --batch --streams 8 --logits-every 3 --trace-dir "$D"
      rc=$?
      set -- $(cmp_traces "$O/ref_$w" "$D")
      res=PASS; { [ $rc != 0 ] || [ "${2:-1}" != 0 ] || [ "${1:-0}" = 0 ]; } && { res=FAIL; fail=1; }
      say "gate2 $w N=8 per-thread stream, 20 sequences: $res rc=$rc traces_same=${1:-?} traces_diff=${2:-?} | $(grep -h '^batch:' "$O/6_pt_${w}_n8.log" | tail -1)"
    fi
  done
fi

if has bench; then
  echo "== bench"
  for i in $(seq 1 "$REPS"); do
    gpu x "$T_RUN" "$O/4_bench${BENCH_TAG}_short_$i.log" MX_FAST_STATS=1 -- "$B/$BENCH_BIN" --model "$M" --ids "$IDS" --expert-weights exact --chunk "$BENCH_CHUNK" \
      --mem-limit-gib "$MEM" --bench --streams 16 --ctx 650 --bench-n 1,4,8,16 --json "$O/4_bench${BENCH_TAG}_short_$i.json" || fail=1
    grep -h '^bench_round\|^card_before' "$O/4_bench${BENCH_TAG}_short_$i.log" | sed "s/^/short rep $i: /" | tee -a "$SUMMARY"
  done
  for i in $(seq 1 "$LONG_REPS"); do
    gpu x "$T_RUN" "$O/4_bench${BENCH_TAG}_19k_$i.log" MX_FAST_STATS=1 -- "$B/$BENCH_BIN" --model "$M" --ids "$IDS" --expert-weights exact --chunk "$BENCH_CHUNK" \
      --mem-limit-gib "$MEM" --bench --streams 8 --ctx "$CTX_19K" --bench-n 1,4,8 --json "$O/4_bench${BENCH_TAG}_19k_$i.json" || fail=1
    grep -h '^bench_round\|^bench_prefill\|^card_before' "$O/4_bench${BENCH_TAG}_19k_$i.log" | sed "s/^/19k rep $i: /" | tee -a "$SUMMARY"
  done
  for i in $(seq 1 "$LONG_REPS"); do
    gpu x "$T_RUN" "$O/4_bench${BENCH_TAG}_long_$i.log" MX_FAST_STATS=1 -- "$B/$BENCH_BIN" --model "$M" --ids "$IDS" --expert-weights exact --chunk "$BENCH_CHUNK" \
      --mem-limit-gib "$MEM" --bench --streams 16 --ctx "$CTX_LONG" --bench-n 1,4,8,16 --json "$O/4_bench${BENCH_TAG}_long_$i.json" || fail=1
    grep -h '^bench_round\|^bench_prefill\|^card_before' "$O/4_bench${BENCH_TAG}_long_$i.log" | sed "s/^/long rep $i: /" | tee -a "$SUMMARY"
  done
  if [ "$LONG_N" -gt 0 ]; then
    gpu x "$T_RUN" "$O/4_bench${BENCH_TAG}_xl_1.log" MX_FAST_STATS=1 -- "$B/$BENCH_BIN" --model "$M" --ids "$IDS" --expert-weights exact --chunk "$BENCH_CHUNK" \
      --mem-limit-gib "$MEM" --bench --streams "$LONG_N" --ctx "$CTX_XL" --bench-n 1,"$LONG_N" --rounds 32 --json "$O/4_bench${BENCH_TAG}_xl_1.json" || fail=1
    grep -h '^bench_round\|^bench_prefill\|^card_before' "$O/4_bench${BENCH_TAG}_xl_1.log" | sed "s/^/xl: /" | tee -a "$SUMMARY"
  fi
fi

if has sweep; then
  echo "== sweep"
  gpu x "$T_RUN" "$O/7_sweep.log" -- "$B/$BENCH_BIN" --model "$M" --ids "$IDS" --expert-weights exact --chunk 256 \
    --mem-limit-gib "$MEM" --bench --streams 16 --ctx 650 --bench-n 16 --rounds 16 --prof-rounds 0 --sweep-n "${SWEEP_N:-16,4}" || fail=1
  say "sweep: $(grep -c '^sweep' "$O/7_sweep.log") lines in $O/7_sweep.log"
fi

if has server; then
  echo "== server"
  rm -f "$O/port"
  flock -s -w 3600 "$LOCK" bash -c '
    B=$1; M=$2; O=$3; MEM=$4
    "$B/mx_server" --tokenizer "$M/tokenizer.json" --real-engine --model "$M" --expert-weights exact --streams 4 --chunk 256 --stream-ctx 4096 \
      --mem-limit-gib "$MEM" --port 0 --port-file "$O/port" > "$O/5_server.log" 2>&1 &
    SP=$!
    for i in $(seq 1 240); do [ -s "$O/port" ] && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
    if [ ! -s "$O/port" ]; then echo "server: no port"; kill $SP 2>/dev/null; exit 1; fi
    P=$(cat "$O/port")
    req() { curl -s -m 300 "http://127.0.0.1:$P/v1/chat/completions" -H "Content-Type: application/json" \
      -d "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":32,\"temperature\":0}"; }
    req "Write one sentence about rivers." > "$O/5_alone.json"
    req "Write one sentence about rivers." > "$O/5_together_0.json" & R0=$!
    req "Count from one to twelve in words." > "$O/5_together_1.json" & R1=$!
    req "What is the capital of France? Answer in one word." > "$O/5_together_2.json" & R2=$!
    req "Name three colours." > "$O/5_together_3.json" & R3=$!
    wait $R0 $R1 $R2 $R3
    kill -TERM $SP; wait $SP 2>/dev/null
    exit 0' _ "$B" "$M" "$O" "$MEM" || fail=1
  python3 - "$O" <<'PY' | tee -a "$SUMMARY"
import json, sys
o = sys.argv[1]
def text(f):
    try:
        d = json.load(open(o + "/" + f))
        m = d["choices"][0]["message"]
        return (m.get("content") or "") + "|" + (m.get("reasoning_content") or ""), d.get("usage", {})
    except Exception as e:
        return "ERROR %r" % (e,), {}
a, ua = text("5_alone.json"); b, ub = text("5_together_0.json")
others = [text("5_together_%d.json" % i)[0] for i in (1, 2, 3)]
ok = a == b and not a.startswith("ERROR") and all(not x.startswith("ERROR") for x in others)
print("server: same answer alone and with 3 other streams:", ok, "| usage", ua, "| text", repr(a[:120]), "| others", [repr(x[:40]) for x in others])
sys.exit(0 if ok else 1)
PY
  [ "${PIPESTATUS[0]}" = 0 ] || fail=1
fi

say "card_decode [$STEPS]: $([ $fail = 0 ] && echo PASS || echo FAIL) (summary: $SUMMARY)"
exit $fail
