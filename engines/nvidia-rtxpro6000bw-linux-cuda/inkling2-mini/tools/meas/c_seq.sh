#!/bin/bash
# Measurement C: the vLLM expert paths one after the other (one server at a time, memory cap CAP).
# A server stops only when its client had no request error (so that a client problem can be repaired without
# a new server start). Two servers at the same time do not fit: a request of 16.6K tokens needs 15.3 GiB of KV
# memory in this vLLM build, plus 20.5 GiB for the model and its activations.
# Usage: c_seq.sh [CAP] [PASSES] [PATHS]
# MX_UNATTENDED=1 (tools/queue): after client errors the server is stopped too and the next path runs; the exit
# code is then 1 when a path had errors (the client JSON keeps the errors).
CAP=${1:-0.60}; PASSES=${2:-single,repeat,batch,split}; PATHS=${3:-native bf16act}
cd /content/mx/meas
BAD=
ok() { timeout 120 python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
bad = [n for p in d['passes'].values() for n, r in p['requests'].items() if r.get('error')]
sys.exit(1 if bad or len(d['passes']) < len(sys.argv[2].split(',')) else 0)" $1 $PASSES; }
for P in $PATHS; do
  T=$(date +%s); mkdir -p tc_c_${P}_$T C/$P/hook; rm -f C/$P/hook/* C/$P/client.json
  MODE=hidden; [ "$P" = native ] && MODE=hidden,experts
  HOOK_MODE=$MODE SRV_ENV="TRITON_CACHE_DIR=/content/mx/meas/tc_c_${P}_$T" bash c_run_path.sh $P $CAP x start || { echo "C_SEQ start of $P failed"; continue; }
  bash c_run_path.sh $P $CAP $PASSES client
  if ok C/$P/client.json; then bash c_run_path.sh $P $CAP x stop; echo "C_SEQ $P ok $(date -u +%FT%TZ)"
  elif [ "${MX_UNATTENDED:-0}" = 1 ]; then bash c_run_path.sh $P $CAP x stop; BAD="$BAD $P"; echo "C_SEQ $P: client errors, server stopped (unattended) $(date -u +%FT%TZ)"
  else echo "C_SEQ $P: client errors, server left running $(date -u +%FT%TZ)"; exit 1; fi
done
echo "C_SEQ_DONE $(date -u +%FT%TZ) errors in:${BAD:- none}"
[ -z "$BAD" ]
