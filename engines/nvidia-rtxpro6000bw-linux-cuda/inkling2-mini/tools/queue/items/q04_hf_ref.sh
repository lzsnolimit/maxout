#!/bin/bash
# q04: Hugging Face transformers reference logits for the 24 fixed sequences, and the engine against them.
# Purpose: the return condition of the task: the reference path (mx_ref) compared with an independent
# implementation of the model. Steps:
#   1. tools/meas/c_hf_ref.py: transformers, teacher-forced, chunk 2048; hidden states of every position and the
#      greedy continuation (256 tokens) of the first Q04_GREEDY sequences (default 8; measurement C uses them)
#      -> $MX_ROOT/meas/C/hf/ (the input of measurement C, q06)
#   2. hf_to_ref.py -> $MX_ROOT/ref/hf/<name>.npz in format mx-logit-dump-1 (docs/REF_FORMAT.md)
#   3. mx_ref --dump-logits on each sequence (chunk 256), compare_logits.py against the transformers dump,
#      cmp_summary.py -> $MX_OUT/q04_engine_vs_hf.{json,md}
# Needs: tf, dl, data (and eng for step 3; without the build, step 3 is skipped and the item fails with 76).
# Expected card time [E]: model load 2..4 min, forward of 76K positions plus 8 x 256 greedy tokens 5..15 min,
# engine dumps 24 x 10..40 s. Timeout in queue.txt.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
HFD=$R/meas/C/hf; REF=$R/ref/hf; BIG=$R/work/q04; mkdir -p "$HFD" "$REF" "$BIG"
need_file "$R/ref/seqs.json" "the fixed sequences"
need_file "$SNAP/config.json" "the model"
gpu_snap start
# 1. transformers run (skipped when a complete earlier run is there)
if [ "$DRY" != 1 ] && grep -q '"seqs"' "$HFD/hf_run.json" 2>/dev/null && [ "$(ls "$HFD"/*.hidden.npz 2>/dev/null | wc -l)" -ge 24 ]; then
    log "transformers run complete before, kept"
else
    PYTHONPATH="$(tf_pp)" step "${Q04_HF_TIMEOUT:-3600}" python3 "$E/tools/meas/c_hf_ref.py" "$R/ref/seqs.json" "$HFD" "${Q04_GREEDY:-8}" 256 0.90
    rc=$?
    [ $rc = 0 ] || { cp "$HFD/hf_run.json" "$OUT/" 2>/dev/null; exit $rc; }
fi
fake "$HFD/hf_run.json" '{"transformers": "dry"}'
cp "$HFD/hf_run.json" "$OUT/hf_run.json"
gpu_snap after_hf
# 2. reference dumps in format mx-logit-dump-1
W=$(weights_file 2>/dev/null)
step 1800 python3 "$Q/hf_to_ref.py" "$R/ref/seqs.json" "$HFD" "$W" "$SNAP/config.json" "$REF" || exit $?
fake "$REF/hf_to_ref.json" '{"dry": true}'
cp "$REF/hf_to_ref.json" "$OUT/"
# 3. engine against the transformers dumps
if [ "$DRY" != 1 ] && [ ! -x "$E/build/mx_ref" ]; then log "no engine build: step 3 skipped"; exit 76; fi
names=$(cat "$E/ids_ref/names.txt" 2>/dev/null)
[ "$DRY" = 1 ] && [ -z "$names" ] && names=corpus_0_512
jsons=""
for n in $names; do
    step 900 "$E/build/mx_ref" --model "$SNAP" --chunk 256 --max-ctx 16384 --dump-logits "$E/ids_ref/$n.json" --out "$BIG/mx_$n.npz" | tail -1
    step 300 python3 "$E/tools/compare_logits.py" "$REF/$n.npz" "$BIG/mx_$n.npz" --json "$OUT/cmp_$n.json" | tail -9
    fake "$OUT/cmp_$n.json" '{"totals": {"positions": 3, "top1_agreement": 1.0, "top1_different": 0, "kl_mean": 0.0, "kl_max": 0.0, "max_abs_logprob_diff": 0.0}}'
    jsons="$jsons $OUT/cmp_$n.json"
done
python3 "$Q/cmp_summary.py" "$OUT/q04_engine_vs_hf" $jsons
rc=$?
# the reference dumps are large (about 60 MB [E]); one compressed copy goes into the result archive when small
tar czf "$OUT/ref_hf_dumps.tgz" -C "$R/ref" hf 2>/dev/null
gpu_snap end
exit $rc
