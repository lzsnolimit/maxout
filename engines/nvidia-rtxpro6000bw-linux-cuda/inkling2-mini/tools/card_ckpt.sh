#!/bin/bash
# Card check of node C1: checkpoint and rewind of a stream slot (src/engine/batch_ckpt.cuh; mx_decode --ckpt).
# Usage: tools/card_ckpt.sh BUILD_DIR MODEL_DIR IDS.json OUT_DIR
#   BUILD_DIR  build directory (cmake/n1.cmake with the C1 hook)
#   MODEL_DIR  directory with model-00001-of-00001.safetensors (and mtp.safetensors for step spec)
#   IDS.json   token id file (read as a ring)
#   OUT_DIR    logs, traces and summary.txt
# Steps (variable STEPS, default "build ctest ref gate graph spec time"); each command has a hard time limit:
#   build  cmake configure and build of mx_decode, mx_decode_pt and test_stream_ckpt
#   ctest  host test stream_ckpt
#   ref    reference traces: mx_decode --batch (no checkpoint code runs) with 4 slots: for each case the prompt
#          and the longer prompt, each from position 0 in chunks of CHUNK rows, and the 3 other sequences
#   gate   mx_decode --ckpt at 1 slot and at 4 slots (3 other streams in each round), logits of each round.
#          For each case (see mx_decode.cpp, mode --ckpt): A = a new slot with a checkpoint after the prefill,
#          B = after rewind with the equal prompt, C = after rewind and the prefill of EXT more tokens,
#          D = a new slot with the longer prompt and the chunk limits of C. Pass: B = A, D = C (the tool and cmp),
#          A = reference trace of the prompt, each other stream = its reference trace (cmp, byte-equal).
#          Reported, not a pass condition: C against the reference trace of the longer prompt (other chunk
#          limits: the prefill of the reference starts at position 0, that of C at the checkpoint).
#   graph  the same at 4 slots with mx_decode_pt and --logits-every 2 (rounds from recorded launch graphs):
#          the checks of the tool, and step and token of A and of the other streams against the reference
#   spec   the same at 4 slots with --spec: the batched draft model is attached; its draft tokens after a rewind
#          are compared with those of the first run (state of the draft model in the checkpoint)
#   time   under the exclusive card lock: 4 slots, one case of 1,015 tokens (the rewind unmaps one page) and
#          REPS times checkpoint, one round, rewind: milliseconds of the two calls
# Cases (variable CASES, "OFF:LEN:NEW ..."): default one prompt of 17,400 tokens (above 16,384; the checkpoint
# is at a position that is no multiple of the page or of the chunk; the rounds pass the page limit 17,408),
# one of 650 tokens (ring not full) and one of 1,015 tokens (the rounds pass position 1,024).
# Card lock: /content/mx/card.lock (variable LOCK): shared for the checks, exclusive for step time.
# Exit code 0: the steps that ran passed.
set -u
B=${1:?build dir}; M=${2:?model dir}; IDS=${3:?token id file}; O=${4:?out dir}
T=$(cd "$(dirname "$0")" && pwd); SRC=$(dirname "$T")
STEPS=${STEPS:-"build ctest ref gate graph spec time"}
CASES=${CASES:-"0:17400:24 3000:650:24 9000:1015:24"}; EXT=${EXT:-700}; CHUNK=${CHUNK:-256}; REPS=${REPS:-20}
LOCK=${LOCK:-/content/mx/card.lock}; MEM=${MEM:-24}; CTX=${CTX:-18432}; POOL=${POOL:-73728}; WEIGHTS=${WEIGHTS:-hf}
T_BUILD=${T_BUILD:-1500}; T_RUN=${T_RUN:-280}
mkdir -p "$O"; SUMMARY="$O/summary.txt"; touch "$SUMMARY"
fail=0
say() { echo "$*" | tee -a "$SUMMARY"; }
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
# gpu MODE LIMIT LOG [VAR=VALUE...] -- COMMAND...: one device command under the card lock (MODE s or x).
gpu() {
  local mode=$1 limit=$2 log=$3; shift 3
  local envs=()
  while [ "${1:-}" != "--" ]; do envs+=("$1"); shift; done
  shift
  flock -$mode -w 3600 "$LOCK" bash -c 'b=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr "\n" ";"); echo "card_before=[$b]"; exec "$@"' _ \
    timeout --signal=TERM --kill-after=10 "$limit" env "${envs[@]}" "$@" > "$log" 2>&1
}
NC=0; ROUNDS=0; CSEQ=""; RSEQ=""
for c in $CASES; do
  off=${c%%:*}; rest=${c#*:}; len=${rest%%:*}; new=${rest#*:}
  CSEQ="$CSEQ --seq $off:$len:$new:0"
  RSEQ="$RSEQ --seq $off:$len:$new:0 --seq $off:$((len + EXT)):$new:0"
  NC=$((NC + 1)); ROUNDS=$((ROUNDS + 4 * (new - 1)))
done
OSEQ=""; for i in 0 1 2; do OSEQ="$OSEQ --seq $((100 + i * 701)):$((630 + i * 3)):$((1 + ROUNDS)):0"; done
COMMON="--model $M --ids $IDS --chunk $CHUNK --mem-limit-gib $MEM --stream-ctx $CTX --expert-weights $WEIGHTS"
R=$O/ref

if has build; then
  GEN=""; command -v ninja > /dev/null 2>&1 && GEN="-G Ninja"
  timeout -k 10 "$T_BUILD" cmake -S "$SRC" -B "$B" $GEN -DCMAKE_BUILD_TYPE=Release > "$O/1_configure.log" 2>&1 || fail=1
  timeout -k 10 "$T_BUILD" cmake --build "$B" -j 16 --target mx_decode mx_decode_pt test_stream_ckpt > "$O/1_build.log" 2>&1 || fail=1
  say "build: rc_fail=$fail warnings_in_c1_files=$(grep -i warning "$O/1_build.log" | grep -c 'batch_ckpt\|test_stream_ckpt') $(date -u +%H:%M:%S)"
  [ -x "$B/mx_decode" ] || { say "card_ckpt: FAIL (no binary; see $O/1_build.log)"; exit 1; }
fi
if has ctest; then
  "$B/test_stream_ckpt" > "$O/2_ctest.log" 2>&1 || fail=1
  say "ctest: $(tail -1 "$O/2_ctest.log")"
fi
if has ref; then
  mkdir -p "$R"; rm -f "$R"/*.trace
  gpu s "$T_RUN" "$O/3_ref.log" -- "$B/mx_decode" $COMMON --pool-tokens "$POOL" $RSEQ $OSEQ --batch --streams 4 --trace-dir "$R" || fail=1
  say "ref: traces=$(ls "$R" | grep -c trace) $(grep -h '^batch:' "$O/3_ref.log" | tail -1)"
  say "ref: $(grep -h '^memory:' "$O/3_ref.log" | head -1)"
fi
# check DIR N MODE: the pass conditions of one --ckpt run with N slots. MODE full: byte-equal files; tok: step and token.
check() {
  local d=$1 n=$2 mode=$3 bad=0 c f g info=""
  eq() { if [ "$mode" = full ]; then cmp -s "$1" "$2"; else [ -f "$1" ] && [ -f "$2" ] && cmp -s <(cut -d' ' -f1,2 "$1") <(cut -d' ' -f1,2 "$2"); fi; }
  for c in $(seq 0 $((NC - 1))); do
    cmp -s "$d/case${c}_A.trace" "$d/case${c}_B.trace" || { bad=$((bad + 1)); say "  DIFF case $c: B (rewind, equal prompt) != A"; }
    cmp -s "$d/case${c}_C.trace" "$d/case${c}_D.trace" || { bad=$((bad + 1)); say "  DIFF case $c: C (rewind, longer prompt) != D (new slot)"; }
    eq "$d/case${c}_A.trace" "$R/seq_$((2 * c)).trace" || { bad=$((bad + 1)); say "  DIFF case $c: A != reference trace of the prompt"; }
    if eq "$d/case${c}_C.trace" "$R/seq_$((2 * c + 1)).trace"; then info="$info case$c=same"; else info="$info case$c=DIFF"; fi
  done
  if [ "$n" -gt 1 ]; then
    for c in 0 1 2; do
      eq "$d/other$c.trace" "$R/seq_$((2 * NC + c)).trace" || { bad=$((bad + 1)); say "  DIFF other stream $c != its reference trace"; }
    done
  fi
  say "  pass_conditions_failed=$bad lines_case0_A=$(wc -l < "$d/case0_A.trace" 2>/dev/null) | C against the reference of the longer prompt (other chunk limits, report only):$info"
  [ $bad -eq 0 ]
}
# run NAME BIN N MODE LOCKMODE [extra options]
run() {
  local name=$1 bin=$2 n=$3 mode=$4 lk=$5; shift 5
  local d=$O/$name; mkdir -p "$d"; rm -f "$d"/*.trace
  local os=""; [ "$n" -gt 1 ] && os=$OSEQ
  gpu $lk "$T_RUN" "$O/$name.log" -- "$B/$bin" $COMMON --pool-tokens $((n * CTX)) $CSEQ $os --ckpt --ckpt-cases $NC --ckpt-ext "$EXT" --streams "$n" --trace-dir "$d" "$@"
  local rc=$?
  say "$name: rc=$rc $(grep -h '^card_before' "$O/$name.log") $(grep -h '^ckpt:' "$O/$name.log" | tail -1)"
  grep -h '^ckpt_case:\|^ckpt_time:\|error' "$O/$name.log" | sed 's/^/  /' | tee -a "$SUMMARY"
  say "  $(grep -h '^memory:' "$O/$name.log" | head -1)"
  [ $rc -eq 0 ] || fail=1
  check "$d" "$n" "$mode" || fail=1
}
if has gate; then
  run gate_n1 mx_decode 1 full s
  run gate_n4 mx_decode 4 full s
fi
if has graph; then run graph_n4 mx_decode_pt 4 tok s --logits-every 2; fi
if has spec; then run spec_n4 mx_decode 4 full s --spec; fi
if has time; then
  d=$O/time_n4; mkdir -p "$d"
  gpu x "$T_RUN" "$O/time_n4.log" -- "$B/mx_decode_pt" $COMMON --pool-tokens $((4 * CTX)) --seq 9000:1015:24:0 $(for i in 0 1 2; do echo "--seq $((100 + i * 701)):$((630 + i * 3)):$((93 + REPS)):0"; done) \
    --ckpt --ckpt-cases 1 --ckpt-ext "$EXT" --ckpt-reps "$REPS" --streams 4 --logits-every 0 --trace-dir "$d" || fail=1
  say "time_n4 (exclusive lock): $(grep -h '^card_before' "$O/time_n4.log") $(grep -h '^ckpt:' "$O/time_n4.log" | tail -1)"
  grep -h '^ckpt_case:\|^ckpt_time:\|error' "$O/time_n4.log" | sed 's/^/  /' | tee -a "$SUMMARY"
fi
if [ $fail -eq 0 ]; then say "card_ckpt [$STEPS]: PASS $(date -u +%H:%M:%S)"; else say "card_ckpt [$STEPS]: FAIL $(date -u +%H:%M:%S)"; fi
exit $fail
