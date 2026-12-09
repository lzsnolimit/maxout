#!/bin/bash
# Bootstrap of the VM work area (runs ON the VM, detached; start.sh starts it). Idempotent: a job whose state is
# DONE is not run again; run the script again to retry the jobs that failed.
# Jobs run in parallel, each with a hard timeout and its own log $MX_ROOT/boot/logs/JOB.log. State file per job:
# $MX_ROOT/boot/state/JOB = RUNNING | DONE 0 | FAILED rc (124 = timeout). The queue runner reads these files.
#   unpack  check the checksums of the unpacked pack archive; link baselines, probes and meas into the work area
#   dl      model download (thinkingmachines/Inkling-2-Mini at the fixed revision) into HF_HOME=/content/hf
#   vllm    vLLM nightly install into the system Python (kept when vLLM is installed already, unless
#           MX_VLLM_REINSTALL=1; MX_VLLM_SPEC pins a version, for example vllm==X), versions and the package
#           list into boot/
#   tf      (after vllm and dl) transformers check: version, model class, config, model built on the meta device;
#           if the class is missing: a newer transformers into /content/tf_new (no dependencies), boot/tf.env
#   eng     (after unpack) engine build (CMake, Release)
#   ctest   (after eng) the tests of the engine build (not a need of the queue items)
#   data    (after unpack) test data: baselines/data, ref/seqs.json, eng/ids_ref/*.json, eng/ids/mixed640.json,
#           eng/ids/long4096.json
# Usage: bash bootstrap.sh [JOB...]   (default: all jobs). MX_DRY=1: dry run (prints, fake outputs).
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
B=$R/boot
ALL="unpack dl vllm tf eng ctest data"
mkdir -p "$B/state" "$B/logs"
export PATH=/usr/local/cuda/bin:$PATH

setst() { echo "$2" > "$B/state/$1.tmp" && mv "$B/state/$1.tmp" "$B/state/$1"; }
getst() { cat "$B/state/$1" 2>/dev/null | cut -d' ' -f1; }
# wait_job JOB MAX_S: wait until JOB has ended; 0 when it is DONE
wait_job() {
    local i
    for ((i = 0; i < $2; i += 5)); do
        case $(getst "$1") in DONE) return 0;; FAILED) return 1;; esac
        sleep 5
    done
    return 1
}

job_unpack() {
    if [ "$DRY" = 1 ]; then log "DRY: sha256sum -c MANIFEST.sha256; link baselines probes meas"; fi
    cd "$R" || return 2
    if [ "$DRY" != 1 ]; then step 300 sha256sum -c --quiet MANIFEST.sha256 || return 3; fi
    local d
    for d in baselines probes; do   # a real directory of an earlier manual set-up is kept (with a warning)
        if [ -d "$R/$d" ] && [ ! -L "$R/$d" ]; then log "WARNING: $R/$d is a directory of an earlier set-up: kept"
        else ln -sfn "$E/$d" "$R/$d"; fi
    done
    mkdir -p "$R/meas"
    cp -R "$E/tools/meas/." "$R/meas/"      # the measurement scripts write their outputs next to them
    log "unpack ok: $(ls "$R" | tr '\n' ' ')"
}

job_dl() {
    if [ "$DRY" = 1 ]; then
        log "DRY: snapshot_download $MODEL_ID revision $MODEL_REV into $HF_HOME"
        fake "$SNAP/config.json" '{"text_config": {"final_logit_softcapping": 30.0, "unpadded_vocab_size": 200058}}'
        return 0
    fi
    export HF_XET_HIGH_PERFORMANCE=1
    step 2400 python3 -c "
import sys
from huggingface_hub import snapshot_download
p = snapshot_download('$MODEL_ID', revision='$MODEL_REV', max_workers=16)
print('snapshot', p)" || return $?
    ls -la "$SNAP"; du -sh "$HF_HOME"
    [ -f "$SNAP/config.json" ] && ls "$SNAP"/*.safetensors >/dev/null || { log "snapshot incomplete"; return 4; }
}

job_vllm() {
    # an installed vLLM is kept (same build for all runs of this VM); MX_VLLM_REINSTALL=1 installs the newest nightly
    if [ "$DRY" != 1 ] && [ "${MX_VLLM_REINSTALL:-0}" != 1 ] && timeout 120 python3 -c "import vllm" 2>/dev/null; then
        log "vLLM is installed: kept (MX_VLLM_REINSTALL=1 to install the newest nightly)"
    else
        step 2400 uv pip install --system -U "${MX_VLLM_SPEC:-vllm}" --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly || return $?
    fi
    if [ "$DRY" = 1 ]; then fake "$B/versions.txt" "vllm dry torch dry transformers dry"; return 0; fi
    step 300 python3 -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)" | tee "$B/versions.txt"
    [ "${PIPESTATUS[0]}" = 0 ] || return 5
    timeout 120 uv pip freeze --system > "$B/vllm.freeze" 2>&1
    return 0
}

tf_check() {   # tf_check [PYTHONPATH]
    PYTHONPATH="$1${PYTHONPATH:+:$PYTHONPATH}" step 900 python3 - "$SNAP" <<'PY'
import sys
import torch
import transformers
print("transformers", transformers.__version__, "from", transformers.__file__)
from transformers import AutoConfig, Inkling2LoopForConditionalGeneration
cfg = AutoConfig.from_pretrained(sys.argv[1])
with torch.device("meta"):
    m = Inkling2LoopForConditionalGeneration(cfg)
n = sum(p.numel() for p in m.parameters())
print("model class", type(m).__name__, "parameters on meta device", n)
experts = sorted({type(x).__name__ for x in m.modules() if type(x).__name__.endswith("Experts")})
print("expert classes", experts)
print("TF_CHECK_OK")
PY
}

job_tf() {
    wait_job vllm 3600 || log "vllm job not DONE: the check uses the transformers that is there"
    wait_job dl 3600 || { log "dl job not DONE: no config to check"; return 6; }
    if [ "$DRY" = 1 ]; then log "DRY: transformers check"; : > "$B/tf.env"; return 0; fi
    if tf_check ""; then : > "$B/tf.env"; return 0; fi
    log "the installed transformers cannot build the model; newer transformers into /content/tf_new (no dependencies)"
    step 900 uv pip install --target /content/tf_new --no-deps -U transformers || return 7
    tf_check /content/tf_new || return 8
    echo /content/tf_new > "$B/tf.env"
}

job_eng() {
    cd "$E" || return 2
    local gen=""
    command -v ninja >/dev/null 2>&1 && gen="-G Ninja"
    step 900 cmake -S . -B build $gen -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc || return $?
    step 2400 cmake --build build -j 48 || return $?
    fake "$E/build/mx_ref"
    [ "$DRY" = 1 ] || [ -x "$E/build/mx_ref" ] || { log "mx_ref was not built"; return 9; }
}

job_ctest() {
    wait_job eng 3600 || return 6
    step 1200 ctest --test-dir "$E/build" --output-on-failure -j 8
}

job_data() {
    cd "$R" || return 2
    local f
    for f in realistic_mixed_corpus.txt long_context_source.txt pisub.json; do
        [ "$DRY" = 1 ] || [ -s "$E/baselines/data/$f" ] || { log "missing baselines/data/$f"; return 3; }
    done
    mkdir -p "$R/ref" "$E/ids_ref" "$E/ids"
    if [ ! -s "$R/ref/seqs.json" ] && [ "$DRY" != 1 ]; then
        wait_job dl 3600 || return 6
        step 600 python3 "$E/tools/meas/c_make_seqs.py" "$E/baselines/data" "$SNAP/tokenizer.json" "$R/ref/seqs.json" || return $?
    fi
    if [ "$DRY" = 1 ]; then
        log "DRY: split ref/seqs.json into eng/ids_ref/*.json"
        fake "$R/ref/seqs.json" '{"seqs": []}'; fake "$E/ids_ref/names.txt" "corpus_0_512"
        fake "$E/ids_ref/corpus_0_512.json" "[1, 2, 3]"; fake "$E/ids/mixed640.json" "[1, 2, 3]"; fake "$E/ids/long4096.json" "[1, 2, 3]"
        return 0
    fi
    step 120 python3 - "$R/ref/seqs.json" "$E/ids_ref" <<'PY' || return $?
import json, sys
d = json.load(open(sys.argv[1]))
names = []
for s in d["seqs"]:
    json.dump(s["ids"], open("%s/%s.json" % (sys.argv[2], s["name"]), "w"))
    names.append(s["name"])
open(sys.argv[2] + "/names.txt", "w").write("\n".join(names) + "\n")
print(len(names), "sequences,", sum(len(s["ids"]) for s in d["seqs"]), "positions")
long = [s for s in d["seqs"] if len(s["ids"]) >= 4096]
if long:   # 4,096 tokens for tools/card_stage2.sh (it needs 2,304 or more)
    json.dump(long[0]["ids"][:4096], open(sys.argv[2] + "/../ids/long4096.json", "w"))
    print("ids/long4096.json from", long[0]["name"])
PY
    [ -s "$E/ids/mixed640.json" ] || { log "missing eng/ids/mixed640.json (pack.sh makes it)"; return 4; }
}

# One job: skip when DONE, else run with the state file and its own log. The timeout is inside each step.
run_job() {
    local j=$1
    if [ "$(getst "$j")" = DONE ]; then log "job $j: DONE before, skipped"; return 0; fi
    setst "$j" RUNNING
    log "job $j start"
    ( "job_$j" ) > "$B/logs/$j.log" 2>&1
    local rc=$?
    if [ $rc = 0 ]; then setst "$j" "DONE 0"; else setst "$j" "FAILED $rc"; fi
    log "job $j end rc=$rc"
}

JOBS=${*:-$ALL}
echo "$ALL" > "$B/jobs.txt"
rm -f "$B/BOOT_DONE"
log "bootstrap start: $JOBS (dry=$DRY)"
for j in $JOBS; do
    case " $ALL " in *" $j "*) ;; *) log "unknown job $j"; continue;; esac
    if [ "$j" = eng ] || [ "$j" = data ]; then
        ( wait_job unpack 1800 && run_job "$j" || { [ "$(getst "$j")" = DONE ] || setst "$j" "FAILED 6"; } ) &
    else
        run_job "$j" &
    fi
done
wait
touch "$B/BOOT_DONE"
log "bootstrap end: $(for j in $ALL; do printf '%s=%s ' "$j" "$(getst "$j")"; done)"
