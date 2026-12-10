#!/bin/bash
# q03: the 5-minute hidden-state test of the reference-path worker (res-s5 next_request): layer by layer, vLLM
# BF16 path (eager, steps of 128 and 256 tokens) against this engine with exact expert weights and against its
# check mode with expert weights rounded to BF16 with the outer scale (BF16-rounded expert weights); then the 24
# check-mode dumps. Purpose: find the sublayer of application 0 that differs from vLLM and test the weight-rounding
# hypothesis. The patched engine source (check mode and sublayer dump; s5/eng_src_q03.tgz, made by pack.sh) builds
# in its own directory: the main build is not changed.
# Needs: unpack, dl, data, vllm. Expected card time [E]: build 3..5 min, test 5 min, 24 dumps 5..10 min.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
S5=$R/s5
need_file "$S5/eng_src_q03.tgz" "the patched engine source (pack.sh could not apply the patch)"
need_file "$S5/out2/mx_mixed640_c256.npz" "the earlier engine dump of mixed640"
W=$R/q03w; mkdir -p "$W/hid" "$W/ids" "$W/out2"
cp "$S5"/hid/*.py "$W/hid/" 2>/dev/null; cp "$E/ids/mixed640.json" "$W/ids/" 2>/dev/null
cp "$S5/out2/mx_mixed640_c256.npz" "$W/out2/" 2>/dev/null; cp "$S5/eng_src_q03.tgz" "$W/eng_src.tgz" 2>/dev/null
ln -sfn "$E/ids_ref" "$W/ids_ref"; ln -sfn "$E/tools" "$W/tools"
GEN=""; command -v ninja >/dev/null 2>&1 && GEN="-G Ninja"
export W SNAP GEN
gpu_snap start
step "${Q03_TIMEOUT:-3300}" bash "$Q/items/q03_chain13_body.sh"
rc=$?
fake "$W/pack8.tgz" "dry"
cp "$W/pack8.tgz" "$OUT/" 2>/dev/null; cp "$W"/hid/table_*.md "$OUT/" 2>/dev/null
cp "$W"/dbg/build.log "$W"/dbg/cfg.log "$OUT/" 2>/dev/null
gpu_snap end
exit $rc
