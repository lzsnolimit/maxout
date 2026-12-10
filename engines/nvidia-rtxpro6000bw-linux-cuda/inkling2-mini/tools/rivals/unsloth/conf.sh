# Unsloth settings: the Unsloth llama.cpp prebuilt (the inference path of the Unsloth run guide for this model)
# with the Unsloth GGUF files in the root (Unsloth) layout. Sourced by setup.sh, serve.sh, stop.sh, run_rival.sh.
RV_NAME=unsloth
RV_PORT=${UNSLOTH_PORT:-8102}
RV_HEALTH=/health
RV_VARIANTS="best plain lossless"
RV_MARK="gguf"
UNSLOTH_TAG=${UNSLOTH_TAG:-b13075-mix-55ce265}          # newest prebuilt on 2026-12-09 (run guide: b12649-mix-c7059d6)
UNSLOTH_ASSET=${UNSLOTH_ASSET:-linux-x64-cuda12-portable} # run guide: "With CUDA 13, swap cuda12-portable for cuda13-portable"
UNSLOTH_DIR=${UNSLOTH_DIR:-$RV_ROOT/unsloth/llama.cpp}
UNSLOTH_BIN=${UNSLOTH_BIN:-$UNSLOTH_DIR/llama-server}
US_DIR=${US_DIR:-$RV_ROOT/unsloth/gguf}
# best:     UD-Q4_K_XL (the run guide's file; its RTX PRO 6000 decode table uses it) + root DSpark drafter
#           Q8_0, depth 2 ("--spec-draft-n-max 2 is the fastest depth for Inkling 2 on this build")
# plain:    UD-Q4_K_XL without drafter
# lossless: UD-Q8_K_XL (original NVFP4 experts, MXFP8 upcast to BF16, rest BF16), no drafter
US_Q4XL=$US_DIR/Inkling-2-Mini-UD-Q4_K_XL.gguf
US_Q8XL=$US_DIR/Inkling-2-Mini-UD-Q8_K_XL.gguf
US_DRAFT=$US_DIR/dspark-Inkling-2-Mini-Q8_0.gguf
UNSLOTH_DRAFT_N=${UNSLOTH_DRAFT_N:-2}
# unsloth_libpath: LD_LIBRARY_PATH for the prebuilt: its own directory ("Keep llama-server and its bundled libraries
# together") and the CUDA runtime that setup.sh installs (directories in cuda_libs.txt; the portable bundles do not
# carry it).
unsloth_libpath() {
  local p
  p="$(dirname "$(readlink -f "$UNSLOTH_BIN")")"
  [ -s "$RV_ROOT/unsloth/cuda_libs.txt" ] && p="$p:$(cat "$RV_ROOT/unsloth/cuda_libs.txt")"
  export LD_LIBRARY_PATH="$p${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}
