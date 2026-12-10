# llama.cpp (mainline, ggml-org) settings. Sourced by setup.sh, serve.sh, stop.sh and run_rival.sh.
RV_NAME=llamacpp
RV_PORT=${LLAMACPP_PORT:-8101}
RV_HEALTH=/health
RV_VARIANTS="best plain lossless"
RV_MARK="gguf"
LLAMACPP_TAG=${LLAMACPP_TAG:-b13104}     # newest release tag on 2026-12-09; needs >= b12611 (Unsloth Mainline_Support/README.md)
LLAMACPP_SRC=${LLAMACPP_SRC:-$RV_ROOT/llamacpp/src}
LLAMACPP_BIN=${LLAMACPP_BIN:-$LLAMACPP_SRC/build/bin/llama-server}
GG_DIR=${GG_DIR:-$RV_ROOT/llamacpp/gguf}
# best:     ggml-org NVFP4 GGUF (original NVFP4 experts of layers 0-19, the rest Q8_0) + mainline DSpark drafter
# plain:    the same GGUF without drafter
# lossless: Unsloth UD-Q8_K_XL in the mainline layout (original NVFP4 experts, MXFP8 upcast to BF16, rest BF16:
#           "UD-Q8_K_XL upcasts MXFP8 to BF16 so KLD = 0" [Unsloth run guide]), no drafter
GG_NVFP4=$GG_DIR/ggml/Inkling-2-Mini-NVFP4.gguf
GG_Q8XL=$GG_DIR/unsloth/Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf
GG_DRAFT=$GG_DIR/unsloth/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf
LLAMACPP_DRAFT_N=${LLAMACPP_DRAFT_N:-3}  # Unsloth guide: "The new dspark should use a depth of 3"
