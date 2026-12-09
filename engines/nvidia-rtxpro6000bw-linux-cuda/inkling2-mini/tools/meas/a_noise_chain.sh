#!/bin/bash
# Measurement A: run-to-run noise of the vLLM baselines (plain, and with the bundled draft model).
# Runs detached on the VM. Results: /content/mx/meas/A/<phase>/rep<N>/ (bench_http.py JSON files).
# Repeats are repeated runs of bench_http.py (one invocation per repeat, --rounds 1, cold pass + warm pass).
# Usage: [PHASES="1 2 3"] bash a_noise_chain.sh [CUT1 CUT2 CUT3]   (UTC HHMM cut-off times of the three phases)
# A server that does not become healthy is started one more time (the failure stays in the log).
# Environment: SRV_ENV and RETRY_ENV (see start), for example a private Triton kernel cache. REPS (default
# "0 1 2 3 4"): the repeat numbers of each phase. A_DIR (default /content/mx/meas/A): output directory.
# The cut-off times default to 9999 (no cut). Unattended use (tools/queue): bench_http.py runs with a hard timeout
# (BENCH_TIMEOUT, default 3600 s per repeat); the pid of each server goes into $MX_PIDS_FILE when it is set.
L=/content/mx/logs; M=${A_DIR:-/content/mx/meas/A}; mkdir -p $M $L; REPS=${REPS:-0 1 2 3 4}; export HF_HOME=/content/hf
CUT1=${1:-9999}; CUT2=${2:-9999}; CUT3=${3:-9999}; PHASES=" ${PHASES:-1 2 3} "
PKG=$(timeout 120 python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))" 2>/dev/null)
now() { date -u +%H%M; }
snap() { echo "== SNAP $1 $(date -u +%FT%TZ)"; timeout 20 nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.current.graphics --format=csv,noheader; echo "apps: $(timeout 20 nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"; echo "load: $(cat /proc/loadavg)"; }
stop() { [ -f $L/$1.pid ] && { P=$(cat $L/$1.pid); kill -TERM -- -$P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 2; done; kill -KILL -- -$P 2>/dev/null; }; for i in $(seq 30); do U=$(timeout 20 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "${U:-0}" -lt 2000 ] && break; sleep 2; done; echo "stopped $1, gpu mem $U MiB"; }
wait_health() { for i in $(seq 240); do curl -sf -m 5 -o /dev/null http://127.0.0.1:$1/health && return 0; kill -0 $(cat $L/$2.pid) 2>/dev/null || return 1; sleep 5; done; return 1; }
has() { case "$PHASES" in *" $1 "*) return 0;; esac; return 1; }
start1() { n=$1; shift; echo "CMD $*" > $L/$n.log; setsid bash -lc "exec $*" >> $L/$n.log 2>&1 < /dev/null & echo $! > $L/$n.pid; [ -n "$MX_PIDS_FILE" ] && echo $! >> "$MX_PIDS_FILE"; echo "started $n $(date -u +%FT%TZ)"; }
# start NAME CMD: start and wait for health; one retry with a new log name
# SRV_ENV: environment of the server (for example TRITON_CACHE_DIR=/dir). RETRY_ENV: environment of the retry.
start() { n=$1; shift; start1 $n "env $SRV_ENV $*"; wait_health 8000 $n && return 0; echo "FAILED_START $n (first try, env '$SRV_ENV'), log kept as $n.try1.log; retry with env '${RETRY_ENV:-$SRV_ENV}'"; stop $n; cp $L/$n.log $L/$n.try1.log; start1 $n "env ${RETRY_ENV:-$SRV_ENV} $*"; wait_health 8000 $n; }
# bench LABEL PHASE REP WORKLOADS CONC
bench() { snap "before $2 rep$3"; cd /content/mx/baselines; timeout -k 20 ${BENCH_TIMEOUT:-3600} python3 bench_http.py --targets $1=http://127.0.0.1:8000 --workloads $4 --concurrency $5 --max-tokens 256 --ignore-eos --warm --out-dir $M/$2/rep$3 --timeout 600 --run-tag "s4$2r$3-$(date -u +%H%M%S)"; snap "after $2 rep$3"; }
BASE="vllm serve thinkingmachines/Inkling-2-Mini --revision fcd43a42 --tensor-parallel-size 1 --reasoning-parser inkling --max-model-len 131072 --max-num-seqs 16 --gpu-memory-utilization 0.93 --port 8000 --limit-mm-per-prompt '{\"image\":0,\"video\":0}'"
SPEC="--speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\"}'"
echo "A_CHAIN_START $(date -u +%FT%TZ) cuts $CUT1 $CUT2 $CUT3 phases$PHASES srv_env '$SRV_ENV' retry_env '$RETRY_ENV'"
echo "vllm package $PKG"; sha256sum $PKG/models/inkling2/nvidia/*.py 2>/dev/null; ls $PKG/models/inkling2/nvidia/ | grep -c orig
python3 -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)" 2>/dev/null
snap start

# phase 1: plain, server process 1
if has 1; then
if start s4_vllm_plain1 "$BASE"; then
  echo "healthy plain1 $(date -u +%FT%TZ)"
  for r in $REPS; do [ "$(now)" -ge "$CUT1" ] && { echo "CUT phase1 before rep $r"; break; }; bench vllm-plain plain1 $r chat,code,agent16k 1,4,8,16; done
else echo "FAILED s4_vllm_plain1"; fi
stop s4_vllm_plain1
fi

# phase 2: with the bundled draft model
if has 2; then
if start s4_vllm_dspark "$BASE $SPEC"; then
  echo "healthy dspark $(date -u +%FT%TZ)"
  for r in $REPS; do [ "$(now)" -ge "$CUT2" ] && { echo "CUT phase2 before rep $r"; break; }; bench vllm-dspark dspark $r chat,agent16k 1,4,8,16; done
else echo "FAILED s4_vllm_dspark"; fi
stop s4_vllm_dspark
fi

# phase 3: plain, server process 2 (restart-to-restart repeat), 16 streams only
if has 3 && [ "$(now)" -lt "$CUT3" ]; then
  if start s4_vllm_plain2 "$BASE"; then
    echo "healthy plain2 $(date -u +%FT%TZ)"
    for r in $REPS; do [ "$(now)" -ge "$CUT3" ] && { echo "CUT phase3 before rep $r"; break; }; bench vllm-plain plain2 $r chat,agent16k 16; done
  else echo "FAILED s4_vllm_plain2"; fi
  stop s4_vllm_plain2
else echo "CUT phase3 not started"; fi
snap end
echo "A_CHAIN_DONE $(date -u +%FT%TZ)"
