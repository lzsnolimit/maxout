#!/usr/bin/env bash
# llama.cpp mainline: build llama-server from the release tag with CUDA (the VM toolkit 13.0), download the
# GGUF files of the variants, record the versions. No container. Build steps: Unsloth Mainline_Support/README.md
# ("cmake -B build -DGGML_CUDA=ON; cmake --build build --config Release -j --target llama-server").
# Settings: LLAMACPP_TAG, LLAMACPP_CUDA_ARCH (default 120a: sm_120 with the FP4 MMA instructions [H]),
#   GG_VARIANTS (default "best plain lossless": which files to download), SKIP_BUILD=1, SKIP_DOWNLOAD=1.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"; . "$D/../llama_common.sh"
LLAMACPP_CUDA_ARCH=${LLAMACPP_CUDA_ARCH:-120a}
GG_VARIANTS=${GG_VARIANTS:-"best plain lossless"}
W="$RV_ROOT/$RV_NAME"; V="$W/versions.txt"
mkdir -p "$W"
for t in git cmake gcc nvcc; do command -v "$t" >/dev/null 2>&1 || die "$t is not on PATH"; done
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  if [ ! -d "$LLAMACPP_SRC/.git" ]; then
    tstep 600 git clone --depth 1 --branch "$LLAMACPP_TAG" https://github.com/ggml-org/llama.cpp "$LLAMACPP_SRC" || die "clone"
  fi
  tstep 600 cmake -S "$LLAMACPP_SRC" -B "$LLAMACPP_SRC/build" -DGGML_CUDA=ON -DLLAMA_CURL=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$LLAMACPP_CUDA_ARCH" > "$W/cmake.log" 2>&1 \
    || { tail -n 30 "$W/cmake.log"; die "cmake configure failed"; }
  tstep 2400 cmake --build "$LLAMACPP_SRC/build" --config Release -j "$(nproc)" --target llama-server \
    > "$W/build.log" 2>&1 || { tail -n 40 "$W/build.log"; die "build failed (see $W/build.log)"; }
fi
[ -x "$LLAMACPP_BIN" ] || die "no $LLAMACPP_BIN after the build"
# hf CLI for the downloads: own small venv.
ensure_uv
[ -x "$W/venv/bin/hf" ] || { tstep 300 uv venv --python 3.12 "$W/venv" && tstep 600 uv pip install --python "$W/venv/bin/python" -U huggingface_hub; } || die "hf venv"
export HF_CLI="$W/venv/bin/hf"
if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  for v in $GG_VARIANTS; do
    case "$v" in best|plain|lossless) ;; *) die "unknown variant '$v' in GG_VARIANTS" ;; esac
    if [ "$v" = best ] || [ "$v" = plain ]; then
      hf_get ggml-org/Inkling-2-Mini-GGUF "$GG_DIR/ggml" --include Inkling-2-Mini-NVFP4.gguf || die "download NVFP4"
    fi
    if [ "$v" = best ]; then
      hf_get unsloth/Inkling-2-Mini-GGUF "$GG_DIR/unsloth" --include "Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file" || die "download drafter"
      gguf_link "$GG_DIR/unsloth/Mainline_Support" dspark-Inkling-2-Mini-Q8_0.gguf_file
    fi
    if [ "$v" = lossless ]; then
      hf_get unsloth/Inkling-2-Mini-GGUF "$GG_DIR/unsloth" --include "Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file" || die "download Q8_K_XL"
      gguf_link "$GG_DIR/unsloth/Mainline_Support" Inkling-2-Mini-UD-Q8_K_XL.gguf_file
    fi
  done
fi
record_versions "$V" "engine=llama.cpp mainline" "tag=$LLAMACPP_TAG" \
  "commit=$(git -C "$LLAMACPP_SRC" rev-parse HEAD 2>/dev/null || echo unknown)" "cuda_arch=$LLAMACPP_CUDA_ARCH" \
  "nvcc=$(nvcc --version | tail -n 1)" "server_version=$(card_probe timeout -k 10 60 "$LLAMACPP_BIN" --version 2>&1 | tr '\n' ' ')" \
  "gguf_ggml_repo_sha=0bdc580634ceac4c4d921f452777bf44228de9af (2026-11-25, seen 2026-12-09)" \
  "gguf_unsloth_repo_sha=8078d149286eec7193795413b9e0643da6d11fa1 (2026-11-23, seen 2026-12-09)" \
  "files=$(ls -l "$GG_DIR"/*/ "$GG_DIR"/unsloth/Mainline_Support/ 2>/dev/null | grep -c gguf) gguf entries" \
  "nvidia_smi=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
card_probe timeout -k 10 120 "$LLAMACPP_BIN" --list-devices >> "$V" 2>&1 || log "WARNING: --list-devices failed"
log "llama.cpp ready: $LLAMACPP_BIN (versions in $V)"
