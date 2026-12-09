#!/bin/bash
# Copy of the hidden-state test chain13.sh of the reference-path worker (res-s5 next_request), with these changes
# only: the work directory is $W (q03_hidden.sh prepares it), the model snapshot is $SNAP, and the build steps have
# hard timeouts. Run it through q03_hidden.sh.
# Layer-by-layer: vLLM BF16 path (eager, steps of 128 and 256 tokens), this engine (exact expert weights) and its check
# mode (expert weights rounded to BF16 with the outer scale).
cd "${W:?}" || exit 2; mkdir -p hid out3r
mkdir -p dbg && (cd dbg && tar xzf ../eng_src.tgz && timeout 900 cmake -S . -B build $GEN -DCMAKE_BUILD_TYPE=Release > cfg.log 2>&1 && timeout 2400 cmake --build build -j 48 > build.log 2>&1; tail -1 build.log; grep -c warning build.log)
BUILD=dbg/build
export HF_HOME=${HF_HOME:-/content/hf} HF_HUB_OFFLINE=1
S=${SNAP:?}
for seq in ids/mixed640; do
  n=$(basename $seq)
  for c in 128 256; do
    date -u +%FT%TZ; timeout 20 nvidia-smi --query-gpu=memory.used --format=csv,noheader
    timeout 600 python3 hid/ref_vllm_hidden.py --ids $seq.json --chunk-tokens $c --out hid/vllm_c${c}_$n.npz > hid/log_c${c}_$n.txt 2>&1
    grep -n "forward calls\|sub shapes\|ref_vllm_hidden\|Error" hid/log_c${c}_$n.txt | cut -c1-600 | tail -6
  done
  timeout 300 $BUILD/mx_ref --model $S --chunk 64 --max-ctx 2048 --dump-logits $seq.json --out hid/mx_$n.npz --dump-hidden 2>&1 | tail -1
  timeout 300 $BUILD/mx_ref --model $S --chunk 64 --max-ctx 2048 --round-expert-weights --dump-logits $seq.json --out hid/mxr_$n.npz --dump-hidden 2>&1 | tail -1
  timeout 600 python3 hid/hidden_cmp.py "vLLM 128 vs vLLM 256=hid/vllm_c128_$n.npz,hid/vllm_c256_$n.npz" "vLLM 128 vs this engine=hid/vllm_c128_$n.npz,hid/mx_$n.npz" "vLLM 128 vs this engine with rounded expert weights=hid/vllm_c128_$n.npz,hid/mxr_$n.npz" > hid/table_$n.md 2>&1
  head -14 hid/table_$n.md; tail -37 hid/table_$n.md
done
timeout 300 python3 tools/compare_logits.py out2/mx_mixed640_c256.npz hid/mx_mixed640.npz | sed -n 3,9p
# Humming package: how the weight scales are used (evidence for the deviation list).
H=$(timeout 120 python3 -c "import humming, os; print(os.path.dirname(humming.__file__))" 2>/dev/null); echo "HUMMING_DIR $H"
if [ -n "$H" ]; then tar czf hid/humming_src.tgz -C "$(dirname $H)" humming --exclude='*.so' --exclude='__pycache__' 2>/dev/null; ls -la hid/humming_src.tgz; fi
V=$(timeout 120 python3 -c "import transformers, os; print(os.path.dirname(transformers.__file__))" 2>/dev/null); cp $V/core_model_loading.py hid/ 2>/dev/null
# Logit dumps of the check mode for the 24 fixed sequences.
for n in $(cat ids_ref/names.txt); do
  timeout 900 $BUILD/mx_ref --model $S --chunk 256 --max-ctx 16384 --round-expert-weights --dump-logits ids_ref/$n.json --out out3r/mx_$n.npz 2>&1 | tail -1 | cut -c1-90
done
date -u +%FT%TZ; timeout 20 nvidia-smi --query-gpu=memory.used --format=csv,noheader
tar czf pack8.tgz hid out3r
ls -la pack8.tgz
echo CHAIN13_DONE
