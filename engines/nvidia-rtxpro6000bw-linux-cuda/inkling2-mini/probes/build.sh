#!/usr/bin/env bash
# build.sh - compile every probe. Prints the toolkit and driver version.
# Each binary is tried on a list of -arch values, and each tensor-core variant on two instruction
# forms (MMA_FORM 1 and 2). A failure of one binary does not stop the others.
#   OUT=bin NVCC=/path/to/nvcc ./build.sh
# Output: bin/<binary>, bin/build.log (compiler messages and, from "-Xptxas -v", the register
# count of each kernel), bin/build.jsonl (one line per binary).
set -u
cd "$(dirname "$0")" || exit 2
OUT=${OUT:-bin}
mkdir -p "$OUT"
LOG="$OUT/build.log"
JSONL="$OUT/build.jsonl"
: > "$LOG"
: > "$JSONL"

NVCC=${NVCC:-}
if [ -z "$NVCC" ]; then
    for cand in nvcc /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
        if command -v "$cand" >/dev/null 2>&1; then
            NVCC=$cand
            break
        fi
    done
fi
if [ -z "$NVCC" ]; then
    echo "build.sh: nvcc not found. Set NVCC=/path/to/nvcc." >&2
    echo '{"probe":"build","result":"error","msg":"nvcc not found"}' >> "$JSONL"
    exit 2
fi

echo "== toolkit"
"$NVCC" --version 2>&1 | tee -a "$LOG"
TOOLKIT=$("$NVCC" --version 2>&1 | grep -i -o 'release [0-9.]*' | head -n 1)
echo "== driver and device"
DRV=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1)
echo "${DRV:-nvidia-smi not available}" | tee -a "$LOG"
if [ -r /proc/driver/nvidia/version ]; then
    head -n 1 /proc/driver/nvidia/version | tee -a "$LOG"
fi
echo "== -arch values that this nvcc lists (sm_100 and later)"
"$NVCC" --list-gpu-arch 2>/dev/null | grep -E 'sm_1[0-9][0-9]' | tr '\n' ' ' | tee -a "$LOG"
echo
printf '{"probe":"build","result":"toolkit","nvcc":"%s","toolkit":"%s","driver":"%s"}\n' \
    "$NVCC" "$TOOLKIT" "$DRV" >> "$JSONL"

# Arch lists. Base probes use only instructions of sm_80+; when this toolkit has no sm_120 target
# they still run on the card from an older target (the driver compiles the PTX at load time).
ARCH_BASE=${ARCH_BASE:-"sm_120a sm_120f sm_120 sm_90 sm_89"}
# The FP8/FP6/FP4 kinds and block scaling need sm_120a (or sm_120f) by the PTX manual.
ARCH_BW=${ARCH_BW:-"sm_120a sm_120f sm_120"}

N_OK=0
N_FAIL=0
LAST_FLAGS=""
LIBS=""  # libraries of the next compile call; they must follow the source file on the link line

# compile <binary> <source> <arch list> [flags...]
compile() {
    local out=$1 src=$2 archs=$3
    shift 3
    local a
    for a in $archs; do
        # shellcheck disable=SC2086
        # -gencode, not -arch: with CUDA 13.0 "-arch=sm_120a" assembles for target sm_120 and ptxas then
        # refuses the block-scaled FP8/FP4 mma kinds [M, 2026-12-09, toolkit 13.0.88].
        if "$NVCC" -O3 -std=c++17 -gencode "arch=compute_${a#sm_},code=$a" -Xptxas -v -DPROBE_BUILD_ARCH="$a" "$@" -o "$OUT/$out" "$src" $LIBS -ldl \
            >> "$LOG" 2>&1; then
            echo "OK    $out  (-arch=$a $*)"
            printf '{"probe":"build","result":"binary","binary":"%s","status":"ok","arch":"%s","flags":"%s"}\n' \
                "$out" "$a" "$*" >> "$JSONL"
            N_OK=$((N_OK + 1))
            LAST_FLAGS="$*"
            return 0
        fi
        echo "---- failed: $out -arch=$a $*" >> "$LOG"
        rm -f "$OUT/$out"
    done
    return 1
}

fail() {
    echo "FAIL  $1  (see $LOG)"
    printf '{"probe":"build","result":"binary","binary":"%s","status":"failed"}\n' "$1" >> "$JSONL"
    N_FAIL=$((N_FAIL + 1))
}

# base probes
for p in p_memfree p_mem_bw p_arith p_dispatch p_hostlink; do
    compile "$p" "$p.cu" "$ARCH_BASE" || fail "$p"
done

# tensor-core variants that do not need the Blackwell kinds
compile p_tc_bf16 p_tc_peak.cu "$ARCH_BASE" -DTC_VARIANT=1 || fail p_tc_bf16
compile p_tc_f16 p_tc_peak.cu "$ARCH_BASE" -DTC_VARIANT=2 || fail p_tc_f16
compile p_tc_s8 p_tc_peak.cu "$ARCH_BASE" -DTC_VARIANT=3 || fail p_tc_s8
compile p_tc_e4m3 p_tc_peak.cu "$ARCH_BASE" -DTC_VARIANT=4 || fail p_tc_e4m3

# Blackwell kinds: instruction form 1, then form 2
NVF4_FLAGS=""
bw_variant() {
    local name=$1 id=$2 form
    for form in 1 2; do
        if compile "$name" p_tc_peak.cu "$ARCH_BW" -DTC_VARIANT="$id" -DMMA_FORM="$form"; then
            return 0
        fi
    done
    fail "$name"
    return 1
}
bw_variant p_tc_f8f6f4_e4m3 5
bw_variant p_tc_f8f6f4_e2m1 6
bw_variant p_tc_mxf8 7
if bw_variant p_tc_nvf4 8; then NVF4_FLAGS=$LAST_FLAGS; fi
bw_variant p_tc_mxf4 9

# overlap and clock probes (BF16 always; NVFP4 overlap when the NVFP4 form compiled)
compile p_overlap_bf16 p_overlap.cu "$ARCH_BASE" -DTC_VARIANT=1 || fail p_overlap_bf16
if [ -n "$NVF4_FLAGS" ]; then
    # shellcheck disable=SC2086
    compile p_overlap_nvf4 p_overlap.cu "$ARCH_BW" $NVF4_FLAGS || fail p_overlap_nvf4
else
    echo "SKIP  p_overlap_nvf4  (p_tc_nvf4 did not compile)"
fi
compile p_clock p_clock.cu "$ARCH_BASE" -DTC_VARIANT=1 || fail p_clock

# library probe: cuBLASLt FP8, and FP4 when this cuBLAS has the types
if [ -f lib_cublaslt.cu ]; then
    LIBS="-lcublasLt -lcublas"
    compile lib_cublaslt lib_cublaslt.cu "$ARCH_BASE" -DCUBLASLT_FP4 ||
        compile lib_cublaslt lib_cublaslt.cu "$ARCH_BASE" ||
        fail lib_cublaslt
    LIBS=""
fi

echo "== build summary: $N_OK ok, $N_FAIL failed. Log: $LOG"
printf '{"probe":"build","result":"summary","ok":%d,"failed":%d}\n' "$N_OK" "$N_FAIL" >> "$JSONL"
# exit 0 when the base tensor-core probe and the memory probe exist
[ -x "$OUT/p_tc_bf16" ] && [ -x "$OUT/p_mem_bw" ]
