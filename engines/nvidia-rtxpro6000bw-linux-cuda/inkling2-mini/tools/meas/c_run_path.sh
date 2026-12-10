#!/bin/bash
# Measurement C: run the fixed sequences through one expert path of vLLM and record the final hidden states.
# Usage: c_run_path.sh PATHNAME [MEMCAP] [PASSES] [ACTION]    PATHNAME = native | bf16act
#   ACTION = all (default: start, client, stop) | start | client | stop
#   native   default path of vLLM on this card (FP4/FP8 activations, native instructions)
#   bf16act  the path for cards without these instructions (BF16 activations), forced by the hook
# Environment: SRV_ENV (extra server environment), PORT (default 8000), HOOK_MODE (default: hidden; bf16act is
# added for that path), MAXLEN (--max-model-len, default 20480: vLLM needs KV memory for one request of this
# length inside the memory cap: 15.3 GiB for 20480 tokens in this build). Start a second server only after
# the first is healthy (vLLM measures the free device memory during its start). Output: /content/mx/meas/C/<PATHNAME>/.
# Unattended use (tools/queue): hard timeouts on the steps (CLIENT_TIMEOUT, default 5400 s, for the client); the pid
# of the server goes into $MX_PIDS_FILE when it is set; stop waits (at most 60 s) until the device memory is free.
P=${1:-native}; CAP=${2:-0.60}; PASSES=${3:-single,repeat,batch,split}; ACT=${4:-all}; PORT=${PORT:-8000}; MAXLEN=${MAXLEN:-20480}
L=/content/mx/logs; M=/content/mx/meas/C/$P; H=/content/mx/meas/hook; R=/content/mx/ref; export HF_HOME=/content/hf
mkdir -p $M/hook $R
SNAPDIR=$(ls -d /content/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*/ | head -1)
snap() { echo "== SNAP $1 $(date -u +%FT%TZ)"; timeout 20 nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader; echo "apps: $(timeout 20 nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"; }
stop() { [ -f $L/$1.pid ] && { Q=$(cat $L/$1.pid); kill -TERM -- -$Q 2>/dev/null; for i in $(seq 60); do kill -0 $Q 2>/dev/null || break; sleep 2; done; kill -KILL -- -$Q 2>/dev/null; }; for i in $(seq 30); do U=$(timeout 20 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "${U:-0}" -lt 2000 ] && break; sleep 2; done; echo "stopped $1, gpu mem $U MiB"; }
wait_health() { for i in $(seq 240); do curl -sf -m 5 -o /dev/null http://127.0.0.1:$1/health && return 0; kill -0 $(cat $L/$2.pid) 2>/dev/null || return 1; sleep 5; done; return 1; }
start() { n=$1; shift; echo "CMD $*" > $L/$n.log; setsid bash -lc "exec $*" >> $L/$n.log 2>&1 < /dev/null & echo $! > $L/$n.pid; [ -n "$MX_PIDS_FILE" ] && echo $! >> "$MX_PIDS_FILE"; echo "started $n $(date -u +%FT%TZ)"; }
[ -f $R/seqs.json ] || timeout 600 python3 $H/../c_make_seqs.py /content/mx/baselines/data $SNAPDIR/tokenizer.json $R/seqs.json
MODE=${HOOK_MODE:-hidden}; [ "$P" = bf16act ] && MODE=$MODE,bf16act
BASE="vllm serve thinkingmachines/Inkling-2-Mini --revision fcd43a42 --tensor-parallel-size 1 --reasoning-parser inkling --max-model-len $MAXLEN --max-num-seqs 16 --gpu-memory-utilization $CAP --port $PORT --limit-mm-per-prompt '{\"image\":0,\"video\":0}' --enforce-eager"
N=s4_c_$P
if [ "$ACT" = all ] || [ "$ACT" = start ]; then
echo "C_START $P cap $CAP $(date -u +%FT%TZ) srv_env '$SRV_ENV' mode $MODE"; snap start
start $N "env PYTHONPATH=$H S4_MEAS_DIR=$M/hook S4_MODE=$MODE $SRV_ENV $BASE"
if ! wait_health $PORT $N; then
  # A plain server of this vLLM build did not start with a filled Triton kernel cache (illegal memory access in
  # the warm-up). Second try with a new, empty cache directory.
  FRESH=/content/mx/meas/tc_${N}_$(date +%s); mkdir -p $FRESH
  echo "FAILED_START $N first try (log kept as $N.try1.log); retry with TRITON_CACHE_DIR=$FRESH"
  stop $N; cp $L/$N.log $L/$N.try1.log; rm -f $M/hook/*
  start $N "env PYTHONPATH=$H S4_MEAS_DIR=$M/hook S4_MODE=$MODE $SRV_ENV TRITON_CACHE_DIR=$FRESH $BASE"
  if ! wait_health $PORT $N; then echo "FAILED $N"; stop $N; exit 1; fi
fi
echo "healthy $(date -u +%FT%TZ)"; cat $M/hook/hook_*.log | tail -4
fi
if [ "$ACT" = all ] || [ "$ACT" = client ]; then
timeout -k 20 ${CLIENT_TIMEOUT:-5400} python3 $H/../c_client.py $R/seqs.json $M/client.json --passes $PASSES --tag $P --url http://127.0.0.1:$PORT
sleep 5
timeout 300 python3 - $M <<'PY'
import glob, json, sys
best = {}
for f in glob.glob(sys.argv[1] + "/hook/counters_*.json"):
    c = json.load(open(f))
    if c.get("model_forward", 0) >= best.get("model_forward", -1):
        best = c
json.dump(best, open(sys.argv[1] + "/hook_counters.json", "w"))
print("COUNTERS", json.dumps(best))
PY
fi
if [ "$ACT" = all ] || [ "$ACT" = stop ]; then
grep -a -c "Traceback" $L/$N.log
stop $N; snap end
fi
echo "C_DONE $P $ACT $(date -u +%FT%TZ)"
