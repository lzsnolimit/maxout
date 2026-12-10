# Ollama settings. Sourced by setup.sh, serve.sh, stop.sh and run_rival.sh.
# The model card lists Ollama under "On Apple Silicon"; the library page says "runs on a Mac with 32GB+ memory
# or a DGX Spark" (a Linux CUDA machine). Tags: latest (19-20 GB), 26b-a5b-iq4_NL (19 GB, GGUF-type),
# 26b-a5b-nvfp4 and 26b-a5b-dflash2-nvfp4 (marked MLX: Apple only). On this card only the non-MLX tags apply [H].
RV_NAME=ollama
RV_PORT=${OLLAMA_PORT:-8104}
RV_HEALTH=/api/version
RV_VARIANTS="best"
RV_MARK="gguf; no ignore_eos"
OLLAMA_VERSION=${OLLAMA_VERSION:-v0.40.21}   # newest non-rc release on 2026-12-09
OLLAMA_TAG=${OLLAMA_TAG:-inkling-2-mini:26b-a5b-iq4_NL}
OLLAMA_DIR=${OLLAMA_DIR:-$RV_ROOT/ollama}
OLLAMA_BIN=${OLLAMA_BIN:-$OLLAMA_DIR/bin/ollama}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$OLLAMA_DIR/models}
export OLLAMA_HOST=127.0.0.1:$RV_PORT
