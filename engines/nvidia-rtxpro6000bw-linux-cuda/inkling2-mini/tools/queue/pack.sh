#!/bin/bash
# Make ONE archive with everything the VM needs, on the Mac, and print the vm.sh commands that upload it, unpack it
# and start the bootstrap and the queue runner (detached).
# Content (paths inside the archive = paths under /content/mx):
#   eng/                  this engine tree (sources, kernels, tools with meas/ and queue/, tests, docs, baselines with
#                         data/, probes) without build directories, caches and results
#   eng/ids/mixed640.json token ids of the card test (taken from the earlier engine dump of the reference worker)
#   ref/seqs.json         the 24 fixed sequences (token ids) of measurement C and of the reference comparison
#   s5/eng_src_q03.tgz    engine source of the reference worker with the check-mode and sublayer-dump patch (q03)
#   s5/hid/*.py, s5/out2/mx_mixed640_c256.npz   the other inputs of the hidden-state test (q03)
#   MANIFEST.sha256       checksums (bootstrap job unpack checks them)
# Usage: bash pack.sh [OUT.tgz]     (default $PACK_WORK/mx_pack.tgz; PACK_WORK default ~/.ai-tmp/maxout-g4/s10/pack)
# Inputs from the reference worker: S5 (default ~/.ai-tmp/maxout-g4/s5). A missing input is reported; the archive is
# still made (the item that needs it is then SKIPPED on the VM).
set -u
Q=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENG=$(cd "$Q/../.." && pwd)
S5=${S5:-$HOME/.ai-tmp/maxout-g4/s5}
WORK=${PACK_WORK:-$HOME/.ai-tmp/maxout-g4/s10/pack}
OUTF=${1:-$WORK/mx_pack.tgz}
VM=${VM_HELPER:-$HOME/.ai-tmp/maxout-g4/vm/vm.sh}
ST=$WORK/stage
rm -rf "$ST"; mkdir -p "$ST/eng" "$ST/ref" "$ST/s5/hid" "$ST/s5/out2" "$(dirname "$OUTF")"
warn() { echo "pack: WARNING: $*" >&2; }

# 1. engine tree
COPYFILE_DISABLE=1 tar -C "$ENG" -cf - --exclude './build*' --exclude '*/build' --exclude '*/build-*' \
    --exclude '__pycache__' --exclude '.pytest_cache' --exclude './probes/bin' --exclude './probes/results' \
    --exclude '*.o' --exclude '.DS_Store' . | tar -C "$ST/eng" -xf - || { echo "pack: copy of the engine tree failed"; exit 1; }
for f in realistic_mixed_corpus.txt long_context_source.txt pisub.json; do
    [ -s "$ST/eng/baselines/data/$f" ] || warn "baselines/data/$f is missing (run baselines/prepare_data.sh)"
done

# 2. token ids and fixed sequences
mkdir -p "$ST/eng/ids"
if [ -f "$S5/evidence/out/mx_mixed640_c256.npz" ]; then
    python3 - "$S5/evidence/out/mx_mixed640_c256.npz" "$ST/eng/ids/mixed640.json" <<'PY' || warn "mixed640 ids not made"
import json, sys
import numpy as np
z = np.load(sys.argv[1])
ids = [int(x) for x in z["tokens"]]
json.dump(ids, open(sys.argv[2], "w"))
print("pack: mixed640.json", len(ids), "tokens")
PY
    cp "$S5/evidence/out/mx_mixed640_c256.npz" "$ST/s5/out2/"
else
    warn "no $S5/evidence/out/mx_mixed640_c256.npz: q02 and q03 have no token ids"
fi
if [ -f "$S5/evidence/seqs.json" ]; then cp "$S5/evidence/seqs.json" "$ST/ref/seqs.json"
else warn "no seqs.json: bootstrap job data makes it with the tokenizer (needs the model download)"; fi

# 3. hidden-state test (q03): the source of the reference worker plus its patch
cp "$S5"/hid/ref_vllm_hidden.py "$S5"/hid/hidden_cmp.py "$ST/s5/hid/" 2>/dev/null || warn "s5/hid scripts missing"
P=$WORK/q03src; rm -rf "$P"; mkdir -p "$P/docs"
if tar -C "$P" -xzf "$S5/eng_src.tgz" 2>/dev/null && cp "$S5/verified/REF_FORMAT.md" "$P/docs/" \
   && (cd "$P" && patch -p1 -s < "$S5/unbuilt/check_mode_and_sub_dump.patch"); then
    COPYFILE_DISABLE=1 tar -C "$P" -czf "$ST/s5/eng_src_q03.tgz" .
    echo "pack: q03 source patched"
else
    warn "the q03 patch did not apply: q03 will be SKIPPED"
fi

# 4. checksums and the archive
(cd "$ST" && find . -type f ! -name MANIFEST.sha256 | sort | sed 's#^\./##' | while read -r f; do
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$f"; else shasum -a 256 "$f"; fi
done > MANIFEST.sha256)
LC_ALL=C grep -l -r -P '[^\x00-\x7F]' "$ST/eng/tools/queue" >/dev/null 2>&1 && warn "non-ASCII text in tools/queue"
COPYFILE_DISABLE=1 tar -C "$ST" -czf "$OUTF" . || exit 1
SZ=$(wc -c < "$OUTF" | tr -d ' ')
echo "pack: $OUTF ($SZ bytes, $(wc -l < "$ST/MANIFEST.sha256" | tr -d ' ') files)"
cat <<EOF

Commands for the card (one vm.sh call at a time; each has its own timeout):
  1. upload:          $VM up $OUTF /content/mx_pack.tgz
  2. unpack + start:  VM_TIMEOUT=300 $VM sh 'mkdir -p /content/mx && tar xzf /content/mx_pack.tgz -C /content/mx && bash /content/mx/eng/tools/queue/start.sh'
  3. state:           VM_TIMEOUT=120 $VM sh 'cat /content/mx/queue/STATUS.json; tail -20 /content/mx/queue/events.log'
  results:            bash $Q/pull.sh      (safe to run again; copies new result archives)
EOF
