#!/usr/bin/env bash
# Unsloth: download the Unsloth llama.cpp prebuilt for Linux x64 CUDA (no build, no container), the GGUF files
# of the variants (root layout of unsloth/Inkling-2-Mini-GGUF), record the versions.
# Source: unsloth.ai/docs/models/inkling-2-mini ("curl -L -o llama.tar.gz https://github.com/unslothai/llama.cpp/
# releases/download/b12649-mix-c7059d6/app-b12649-mix-c7059d6-linux-x64-cuda12-portable.tar.gz; mkdir -p llama.cpp;
# tar -xzf llama.tar.gz -C llama.cpp").
# Settings: UNSLOTH_TAG, UNSLOTH_ASSET (if the CUDA 12 bundle fails on this card, try linux-x64-cuda13-older;
#   a CUDA 13 runtime newer than 13.0 does not run on driver 580.82 [H]), US_VARIANTS, SKIP_DOWNLOAD=1.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"; . "$D/../llama_common.sh"
US_VARIANTS=${US_VARIANTS:-"best plain lossless"}
W="$RV_ROOT/$RV_NAME"; V="$W/versions.txt"
mkdir -p "$W" "$UNSLOTH_DIR"
url="https://github.com/unslothai/llama.cpp/releases/download/$UNSLOTH_TAG/app-$UNSLOTH_TAG-$UNSLOTH_ASSET.tar.gz"
if [ ! -x "$UNSLOTH_BIN" ]; then
  tstep 900 curl -fL --retry 3 -o "$W/llama.tar.gz" "$url" || die "download $url"
  tstep 300 tar -xzf "$W/llama.tar.gz" -C "$UNSLOTH_DIR" || die "unpack"
  if [ ! -x "$UNSLOTH_BIN" ]; then   # the archive may hold one top directory
    found=$(find "$UNSLOTH_DIR" -name llama-server -type f -perm -u+x | head -n 1)
    [ -n "$found" ] || die "no llama-server in $url"
    ln -sfn "$found" "$UNSLOTH_BIN"
  fi
fi
ensure_uv
[ -x "$W/venv/bin/hf" ] || { tstep 300 uv venv --python 3.12 "$W/venv" && tstep 600 uv pip install --python "$W/venv/bin/python" -U huggingface_hub; } || die "hf venv"
export HF_CLI="$W/venv/bin/hf"
# The portable bundles do not carry the CUDA runtime (BUILD_INFO.txt of the bundle: "cuda runtime: not bundled;
# requires libcudart.so.12, libcublas.so.12, libcublasLt.so.12 (a CUDA 12.x toolkit, or NVIDIA's CUDA 12 runtime and
# cuBLAS pip wheels as PyTorch installs them)"). The VM has only the CUDA 13.0 toolkit: install the wheels of the
# bundle's toolkit line (12.8) into the venv. UNSLOTH_CUDA_WHEELS overrides the list (empty for a cuda13 asset).
case "$UNSLOTH_ASSET" in
  *cuda12*) UNSLOTH_CUDA_WHEELS=${UNSLOTH_CUDA_WHEELS-"nvidia-cuda-runtime-cu12==12.8.* nvidia-cublas-cu12==12.8.*"} ;;
  *) UNSLOTH_CUDA_WHEELS=${UNSLOTH_CUDA_WHEELS-} ;;
esac
if [ -n "$UNSLOTH_CUDA_WHEELS" ]; then
  read -r -a cw <<< "$UNSLOTH_CUDA_WHEELS"
  tstep 900 uv pip install --python "$W/venv/bin/python" "${cw[@]}" || die "CUDA runtime wheels"
  "$W/venv/bin/python" -c 'import glob, os, sys; print(":".join(sorted({os.path.dirname(p) for p in glob.glob(sys.argv[1] + "/lib/python3*/site-packages/nvidia/*/lib/*.so*")})))' "$W/venv" > "$W/cuda_libs.txt"
  log "CUDA runtime libraries: $(cat "$W/cuda_libs.txt")"
fi
unsloth_libpath
if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  for v in $US_VARIANTS; do
    case "$v" in
      best) hf_get unsloth/Inkling-2-Mini-GGUF "$US_DIR" --include Inkling-2-Mini-UD-Q4_K_XL.gguf --include dspark-Inkling-2-Mini-Q8_0.gguf || die "download best" ;;
      plain) hf_get unsloth/Inkling-2-Mini-GGUF "$US_DIR" --include Inkling-2-Mini-UD-Q4_K_XL.gguf || die "download plain" ;;
      lossless) hf_get unsloth/Inkling-2-Mini-GGUF "$US_DIR" --include Inkling-2-Mini-UD-Q8_K_XL.gguf || die "download lossless" ;;
      *) die "unknown variant '$v' in US_VARIANTS" ;;
    esac
  done
fi
record_versions "$V" "engine=unsloth llama.cpp prebuilt" "tag=$UNSLOTH_TAG" "asset=$UNSLOTH_ASSET" "url=$url" \
  "cuda_runtime_wheels=${UNSLOTH_CUDA_WHEELS:-none} ($(uv pip freeze --python "$W/venv/bin/python" 2>/dev/null | grep -E '^nvidia-' | tr '\n' ' '))" \
  "sha256=$(sha256sum "$W/llama.tar.gz" 2>/dev/null | cut -d' ' -f1)" \
  "server_version=$(card_probe timeout -k 10 60 "$UNSLOTH_BIN" --version 2>&1 | tr '\n' ' ')" \
  "gguf_unsloth_repo_sha=8078d149286eec7193795413b9e0643da6d11fa1 (2026-11-23, seen 2026-12-09)" \
  "nvidia_smi=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
card_probe timeout -k 10 120 "$UNSLOTH_BIN" --list-devices >> "$V" 2>&1 || log "WARNING: --list-devices failed (CUDA runtime of the bundle against driver 580.82?)"
log "Unsloth llama.cpp ready: $UNSLOTH_BIN (versions in $V)"
