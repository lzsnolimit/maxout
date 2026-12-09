#!/usr/bin/env bash
# run_all.sh - run every probe one time, each with a hard timeout, and write
#   results/<UTC timestamp>/<probe>.jsonl     stdout of the probe (JSON lines)
#   results/<UTC timestamp>/<probe>.stderr
#   results/<UTC timestamp>/run_status.jsonl  exit code, seconds, GPU load before and after
#   results/<UTC timestamp>/summary.md        one table of all results (summarize.py)
# The script refuses to start a probe when something else uses the GPU, unless --force is given.
#   ./run_all.sh [--force] [--quick] [--only <regex>] [--no-storage] [--no-torch]
# Environment: BIN (default bin), PROBE_BUSY_MEM_MIB (default 1024), PROBE_BUSY_UTIL (default 5),
#   PROBE_STORAGE_DIR (default: the results directory), and the PROBE_* variables of each probe.
set -u
cd "$(dirname "$0")" || exit 2
BIN=${BIN:-bin}
FORCE=0
QUICK=0
ONLY=""
NO_STORAGE=0
NO_TORCH=0
while [ $# -gt 0 ]; do
    case "$1" in
        --force) FORCE=1 ;;
        --quick) QUICK=1 ;;
        --only) shift; ONLY=${1:-} ;;
        --no-storage) NO_STORAGE=1 ;;
        --no-torch) NO_TORCH=1 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
BUSY_MEM=${PROBE_BUSY_MEM_MIB:-1024}
BUSY_UTIL=${PROBE_BUSY_UTIL:-5}
if [ "$QUICK" = 1 ]; then
    export PROBE_SUSTAIN_S=${PROBE_SUSTAIN_S:-30}
    export PROBE_DUTY_S=${PROBE_DUTY_S:-3}
    export PROBE_REPS=${PROBE_REPS:-5}
    export PROBE_STORAGE_GIB=${PROBE_STORAGE_GIB:-1}
fi

TS=$(date -u +%Y%m%dT%H%M%SZ)
RES="results/$TS"
mkdir -p "$RES"
STATUS="$RES/run_status.jsonl"
: > "$STATUS"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "run_all.sh: nvidia-smi not found" >&2
    exit 2
fi
[ -f "$BIN/build.jsonl" ] && cp "$BIN/build.jsonl" "$RES/build.jsonl"
nvidia-smi > "$RES/nvidia-smi.start.txt" 2>&1
nvidia-smi -q > "$RES/nvidia-smi-q.start.txt" 2>&1

# "util %, mem util %, used MiB, total MiB, temp C, power W | sm clock MHz, graphics clock MHz"
gpu_state() {
    local base clk
    base=$(nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw \
        --format=csv,noheader,nounits 2>/dev/null | head -n 1)
    clk=$(nvidia-smi --query-gpu=clocks.current.sm,clocks.current.graphics --format=csv,noheader,nounits 2>/dev/null | head -n 1)
    echo "${base:-na} | ${clk:-na}"
}

# 0 = the GPU is free. 1 = something else uses it (a listed process, memory in use, or load).
gpu_busy() {
    local apps used util
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
    BUSY_WHY="apps=${apps:-?} mem_used_mib=${used:-?} util=${util:-?}"
    [ "${apps:-0}" -gt 0 ] && return 1
    [ "${used:-0}" -gt "$BUSY_MEM" ] && return 1
    [ "${util:-0}" -gt "$BUSY_UTIL" ] && return 1
    return 0
}

# run_one <name> <timeout seconds> <command...>
run_one() {
    local name=$1 tmo=$2
    shift 2
    if [ -n "$ONLY" ] && ! [[ "$name" =~ $ONLY ]]; then
        return 0
    fi
    if [ ! -e "$1" ] && ! command -v "$1" >/dev/null 2>&1; then
        echo "SKIP  $name (not built: $1)"
        printf '{"probe":"run_all","result":"status","name":"%s","status":"skipped_not_built"}\n' "$name" >> "$STATUS"
        return 0
    fi
    # the utilisation number of the driver is an average: let the last probe leave it
    local tries=0
    BUSY_WHY=""
    until gpu_busy; do
        tries=$((tries + 1))
        if [ "$tries" -ge 5 ]; then break; fi
        sleep 2
    done
    if ! gpu_busy; then
        if [ "$FORCE" != 1 ]; then
            echo "SKIP  $name (GPU in use: $BUSY_WHY; use --force to run)"
            printf '{"probe":"run_all","result":"status","name":"%s","status":"skipped_gpu_busy","why":"%s"}\n' \
                "$name" "$BUSY_WHY" >> "$STATUS"
            return 0
        fi
        echo "WARN  $name runs on a GPU in use ($BUSY_WHY): the result is disturbed"
    fi
    local before after t0 t1 rc
    before=$(gpu_state)
    t0=$(date +%s)
    timeout -k 10 "$tmo" "$@" > "$RES/$name.jsonl" 2> "$RES/$name.stderr"
    rc=$?
    t1=$(date +%s)
    after=$(gpu_state)
    local st="ok"
    [ "$rc" = 124 ] && st="timeout"
    [ "$rc" != 0 ] && [ "$rc" != 124 ] && st="failed"
    echo "$(printf '%-7s' "$st") $name  rc=$rc  $((t1 - t0)) s  lines=$(wc -l < "$RES/$name.jsonl" | tr -d ' ')"
    printf '{"probe":"run_all","result":"status","name":"%s","status":"%s","rc":%d,"seconds":%d,"timeout_s":%d,"busy_check":"%s","gpu_before":"%s","gpu_after":"%s"}\n' \
        "$name" "$st" "$rc" "$((t1 - t0))" "$tmo" "$BUSY_WHY" "$before" "$after" >> "$STATUS"
}

if ! gpu_busy && [ "$FORCE" != 1 ]; then
    echo "run_all.sh: the GPU is in use ($BUSY_WHY). Nothing was run. Use --force to run anyway." >&2
    printf '{"probe":"run_all","result":"status","name":"all","status":"refused_gpu_busy","why":"%s"}\n' "$BUSY_WHY" >> "$STATUS"
    exit 3
fi

# order: memory first (clean device), peaks, then the long clock runs, then the libraries.
run_one p_memfree 600 "$BIN/p_memfree"
run_one p_tc_bf16 300 "$BIN/p_tc_bf16"
run_one p_tc_f16 300 "$BIN/p_tc_f16"
run_one p_tc_s8 300 "$BIN/p_tc_s8"
run_one p_tc_e4m3 300 "$BIN/p_tc_e4m3"
run_one p_tc_f8f6f4_e4m3 300 "$BIN/p_tc_f8f6f4_e4m3"
run_one p_tc_f8f6f4_e2m1 300 "$BIN/p_tc_f8f6f4_e2m1"
run_one p_tc_mxf8 300 "$BIN/p_tc_mxf8"
run_one p_tc_nvf4 300 "$BIN/p_tc_nvf4"
run_one p_tc_mxf4 300 "$BIN/p_tc_mxf4"
run_one p_arith 600 "$BIN/p_arith"
run_one p_mem_bw 900 "$BIN/p_mem_bw"
run_one p_overlap_bf16 900 "$BIN/p_overlap_bf16"
run_one p_overlap_nvf4 900 "$BIN/p_overlap_nvf4"
run_one p_dispatch 300 "$BIN/p_dispatch"
run_one p_hostlink 600 "$BIN/p_hostlink"
run_one p_clock_ramp 300 "$BIN/p_clock" ramp
run_one p_clock_duty 300 "$BIN/p_clock" duty
run_one p_clock_sustain 600 "$BIN/p_clock" sustain
run_one lib_cublaslt 300 "$BIN/lib_cublaslt"
if [ "$NO_TORCH" != 1 ]; then
    run_one lib_torch 1200 python3 lib_torch.py
fi
# the first tensor-core probe again, in the same batch (drift and clock check, rule 2)
run_one p_tc_bf16_again 300 "$BIN/p_tc_bf16"
if [ "$NO_STORAGE" != 1 ]; then
    run_one p_storage 1200 python3 p_storage.py "${PROBE_STORAGE_DIR:-$RES}"
fi

nvidia-smi > "$RES/nvidia-smi.end.txt" 2>&1
if python3 summarize.py "$RES" > "$RES/summary.md" 2> "$RES/summarize.stderr"; then
    cat "$RES/summary.md"
else
    echo "summarize.py failed: see $RES/summarize.stderr" >&2
fi
echo "results: $(pwd)/$RES"
