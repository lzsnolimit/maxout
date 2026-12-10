#!/usr/bin/env bash
# Ollama: unpack the Linux amd64 release archive into RV_ROOT/ollama (no root install, no service, no container),
# pull the model tag, record the versions. Source: docs/linux.mdx of ollama/ollama ("curl -fsSL
# https://ollama.com/download/ollama-linux-amd64.tar.zst | sudo tar x -C /usr"; "ollama serve"); here the pinned
# GitHub release asset is unpacked into OLLAMA_DIR instead of /usr.
# Settings: OLLAMA_VERSION, OLLAMA_TAG (model tag; "latest" may select another format), SKIP_DOWNLOAD=1.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
W="$RV_ROOT/$RV_NAME"; V="$W/versions.txt"
mkdir -p "$OLLAMA_DIR" "$OLLAMA_MODELS"
url="https://github.com/ollama/ollama/releases/download/$OLLAMA_VERSION/ollama-linux-amd64.tar.zst"
if [ ! -x "$OLLAMA_BIN" ]; then
  tstep 900 curl -fL --retry 3 -o "$W/ollama.tar.zst" "$url" || die "download $url"
  if command -v zstd >/dev/null 2>&1; then
    tstep 300 tar --use-compress-program=zstd -xf "$W/ollama.tar.zst" -C "$OLLAMA_DIR" || die "unpack"
  else
    # No zstd program on the VM: decompress with the Python zstandard package of an own small venv.
    ensure_uv
    [ -x "$W/venv/bin/python" ] || { tstep 300 uv venv --python 3.12 "$W/venv" && tstep 300 uv pip install --python "$W/venv/bin/python" zstandard; } || die "zstandard venv"
    tstep 300 bash -c 'set -o pipefail; "$0" -c "import sys, zstandard; zstandard.ZstdDecompressor().copy_stream(open(sys.argv[1], \"rb\"), sys.stdout.buffer)" "$1" | tar -x -C "$2"' \
      "$W/venv/bin/python" "$W/ollama.tar.zst" "$OLLAMA_DIR" || die "unpack"
  fi
fi
[ -x "$OLLAMA_BIN" ] || die "no $OLLAMA_BIN after unpack"
if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  # The pull needs a running server: a temporary one, stopped by its PID file at the end. It does not need the
  # card (CUDA_VISIBLE_DEVICES=-1: no GPU discovery on a card that other jobs time).
  start_detached ollama-pull "$W" "$RV_PORT" "$OLLAMA_BIN" env CUDA_VISIBLE_DEVICES=-1 "$OLLAMA_BIN" serve
  trap 'stop_by_pidfile ollama-pull "$W"' EXIT
  wait_healthy ollama-pull "$W" "$RV_PORT" /api/version 120 || die "temporary server for the pull did not start"
  tstep 3600 "$OLLAMA_BIN" pull "$OLLAMA_TAG" || die "pull $OLLAMA_TAG"
  tstep 60 "$OLLAMA_BIN" show "$OLLAMA_TAG" > "$W/show.txt" 2>&1 || true
fi
record_versions "$V" "engine=ollama" "version=$OLLAMA_VERSION" "url=$url" "model_tag=$OLLAMA_TAG" \
  "binary=$(timeout -k 10 30 "$OLLAMA_BIN" --version 2>&1 | tr '\n' ' ')" \
  "nvidia_smi=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
[ -f "$W/show.txt" ] && sed 's/^/show: /' "$W/show.txt" >> "$V"
log "Ollama ready: $OLLAMA_BIN, model $OLLAMA_TAG (versions in $V)"
