#!/bin/bash
# Measurement B: real distinct-expert counts per decode round (and an optional phase profile).
# Runs detached on the VM. The server runs with the hooks of hook/s4_hook.py and with --enforce-eager.
# Usage: b_experts_run.sh VARIANT [MEMCAP]     VARIANT = plain | dspark ; MEMCAP = --gpu-memory-utilization
# Environment: SRV_ENV (extra server environment), WORKLOADS, CONCS, PROFILE=1 (phase profile at the end),
# STOP_AT=HHMM (UTC; no new cell starts after this time), WARM=0 (default 1: each cell also sends the same
# prompts a second time; after the prefix-cache hit all streams decode together, so the round has one row per
# stream), PORT (default 8000). The script waits while the file /content/mx/meas/HOLD_B_<VARIANT> is there
# (at most HOLD_MAX s, default 3600). Unattended use (tools/queue): every step has a hard timeout (CELL_TIMEOUT,
# default 2400 s per cell); the pid of the server goes into $MX_PIDS_FILE when it is set (the queue runner kills
# its process group at the end of the item).
V=${1:-plain}; CAP=${2:-0.60}
L=/content/mx/logs; M=/content/mx/meas/B/$V; H=/content/mx/meas/hook; export HF_HOME=/content/hf
WORKLOADS=${WORKLOADS:-chat code agent16k agent64k}; CONCS=${CONCS:-1 4 8 16}; PORT=${PORT:-8000}
WARMFLAG=--warm; [ "${WARM:-1}" = 0 ] && WARMFLAG=
for ((hw = 0; hw < ${HOLD_MAX:-3600}; hw += 5)); do [ -f /content/mx/meas/HOLD_B_$V ] || break; sleep 5; done
mkdir -p $M/hook $M/bench
snap() { echo "== SNAP $1 $(date -u +%FT%TZ)"; timeout 20 nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.current.graphics --format=csv,noheader; echo "apps: $(timeout 20 nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"; echo "load: $(cat /proc/loadavg)"; }
stop() { [ -f $L/$1.pid ] && { P=$(cat $L/$1.pid); kill -TERM -- -$P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 2; done; kill -KILL -- -$P 2>/dev/null; }; echo "stopped $1"; }
wait_health() { for i in $(seq 240); do curl -sf -m 5 -o /dev/null http://127.0.0.1:$1/health && return 0; kill -0 $(cat $L/$2.pid) 2>/dev/null || return 1; sleep 5; done; return 1; }
start() { n=$1; shift; echo "CMD $*" > $L/$n.log; setsid bash -lc "exec $*" >> $L/$n.log 2>&1 < /dev/null & echo $! > $L/$n.pid; [ -n "$MX_PIDS_FILE" ] && echo $! >> "$MX_PIDS_FILE"; echo "started $n $(date -u +%FT%TZ)"; }
BASE="vllm serve thinkingmachines/Inkling-2-Mini --revision fcd43a42 --tensor-parallel-size 1 --reasoning-parser inkling --max-model-len 131072 --max-num-seqs 16 --gpu-memory-utilization $CAP --port $PORT --limit-mm-per-prompt '{\"image\":0,\"video\":0}' --enforce-eager"
[ "$V" = dspark ] && BASE="$BASE --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\"}'"
N=s4_b_$V
echo "B_START $V cap $CAP $(date -u +%FT%TZ) srv_env '$SRV_ENV'"; snap start
start $N "env PYTHONPATH=$H S4_MEAS_DIR=$M/hook S4_MODE=experts,profile S4_RUN=experts $SRV_ENV $BASE"
if ! wait_health $PORT $N; then
  # A plain server of this vLLM build did not start with a filled Triton kernel cache (illegal memory access in
  # the warm-up). Second try with a new, empty cache directory.
  FRESH=/content/mx/meas/tc_${N}_$(date +%s); mkdir -p $FRESH
  echo "FAILED_START $N first try (log kept as $N.try1.log); retry with TRITON_CACHE_DIR=$FRESH"
  stop $N; cp $L/$N.log $L/$N.try1.log; rm -f $M/hook/*
  start $N "env PYTHONPATH=$H S4_MEAS_DIR=$M/hook S4_MODE=experts,profile S4_RUN=experts $SRV_ENV TRITON_CACHE_DIR=$FRESH $BASE"
  if ! wait_health $PORT $N; then echo "FAILED $N"; stop $N; exit 1; fi
fi
echo "healthy $(date -u +%FT%TZ)"; cat $M/hook/hook_*.log | tail -5
cell() { # cell TAG WORKLOAD CONC MAXTOK
  t0=$(date +%s.%N)
  ( cd /content/mx/baselines && timeout -k 20 ${CELL_TIMEOUT:-2400} python3 bench_http.py --targets $V=http://127.0.0.1:$PORT --workloads $2 --concurrency $3 --max-tokens $4 --ignore-eos --no-warmup $WARMFLAG --out-dir $M/bench/$1 --timeout 1800 --run-tag "s4b$1-$(date -u +%H%M%S)" | grep "cold\|warm" )
  sleep 3
  echo "CELL $1 $2 $3 $4 $t0 $(date +%s.%N)" | tee -a $M/cells.txt
}
late() { [ -n "$STOP_AT" ] && [ "$(date -u +%H%M)" -ge "$STOP_AT" ]; }
for w in $WORKLOADS; do for c in $CONCS; do late && { echo "STOP_AT $STOP_AT: skipped exp_${w}_c$c"; continue; }; cell exp_${w}_c$c $w $c 256; done; done
snap after_experts
if [ "${PROFILE:-0}" = 1 ] && ! late; then
  echo profile > $M/hook/run_modes.txt; sleep 5
  for w in chat agent16k; do for c in $CONCS; do cell prof_${w}_c$c $w $c 96; done; done
  echo experts > $M/hook/run_modes.txt; sleep 5
fi
sleep 4; cat $M/hook/counters_*.json; echo; cat $M/hook/hook_*.log | tail -8
grep -a -c "illegal\|Traceback" $L/$N.log
stop $N; snap end
echo "B_DONE $V $(date -u +%FT%TZ)"
