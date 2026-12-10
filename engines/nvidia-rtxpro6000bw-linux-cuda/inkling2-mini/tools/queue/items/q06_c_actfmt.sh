#!/bin/bash
# q06: measurement C, activation format: logit distance of vLLM native expert path (FP4/FP8 activations) against
# the vLLM BF16-activation path against transformers, with noise baselines (same path: repeat, batch of 8, split
# prefill), on the 24 fixed sequences. Purpose: evidence for decision 4 (no recommendation; the owner decides).
# Definitions unchanged: tools/meas/c_seq.sh -> c_run_path.sh (one server at a time, memory cap 0.60, hidden-state
# hook by PYTHONPATH, BF16 path forced by the hook), tools/meas/c_compare.py. Transformers path: the output of q04
# in $MX_ROOT/meas/C/hf (used when it is complete).
# Needs: vllm, dl, data. Expected card time [E]: 2 server starts 4..8 min, client passes 10..25 min, compare 5 min.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
C=$R/meas/C
need_file "$R/meas/c_seq.sh" "the measurement scripts"
need_file "$R/ref/seqs.json" "the fixed sequences"
need_file "$SNAP/config.json" "the model"
gpu_snap start
cd "$R/meas" || exit 2
MX_UNATTENDED=1 step "${Q06_SEQ_TIMEOUT:-6000}" bash c_seq.sh "${Q06_CAP:-0.60}"
rc=$?
fake "$C/native/client.json" '{"dry": true}'; fake "$C/bf16act/client.json" '{"dry": true}'
args=""
pairs="native:single,bf16act:single native:single,native:repeat native:single,native:batch native:single,native:split bf16act:single,bf16act:repeat bf16act:single,bf16act:batch bf16act:single,bf16act:split"
for p in native bf16act; do [ -f "$C/$p/client.json" ] && args="$args --vllm $p=$C/$p"; done
if [ "$DRY" = 1 ] || [ "$(ls "$C"/hf/*.hidden.npz 2>/dev/null | wc -l)" -ge 24 ]; then
    args="$args --hf hf=$C/hf"; pairs="$pairs hf:single,bf16act:single hf:single,native:single"
else log "no complete transformers run in $C/hf: pairs with hf left out"; fi
for p in $pairs; do
    a=${p%%:*}; b=${p#*,}; b=${b%%:*}
    case "$args" in *"--vllm $a="*|*"--hf $a="*) ;; *) continue;; esac
    case "$args" in *"--vllm $b="*|*"--hf $b="*) args="$args --pair $p";; esac
done
W=$(weights_file 2>/dev/null)
step 2400 python3 "$R/meas/c_compare.py" --seqs "$R/ref/seqs.json" --weights "$W" --config "$SNAP/config.json" $args --ref-out "$R/ref/c" --out "$OUT/c_result.json"
crc=$?
fake "$OUT/c_result.json" '{"dry": true}'
for p in native bf16act; do
    mkdir -p "$OUT/$p"; cp "$C/$p/client.json" "$C/$p/hook_counters.json" "$OUT/$p/" 2>/dev/null
    cp /content/mx/logs/s4_c_$p*.log "$OUT/$p/" 2>/dev/null
done
gpu_snap end
[ $rc = 0 ] || exit $rc
exit $crc
