# llama-server command line shared by llamacpp/serve.sh and unsloth/serve.sh. Source it after lib.sh.
# Flags (llama.cpp tools/server/README.md): -np/--parallel N slots, -kvu one KV buffer shared by all slots,
# -c total context of that buffer, -fa on, -ngl all layers on the card, --jinja chat template of the GGUF.
# Speculative: --spec-type draft-dspark with -md DRAFTER (llama.cpp server README --spec-type list; Unsloth
# dspark/README.md). Settings: LLAMA_NP (16), LLAMA_CTX (16 x 90112 = 1441792: agent64k is about 83K prompt
# tokens plus 256 per stream [C]), LLAMA_KV_TYPE (f16; q8_0 changes the output), LLAMA_EXTRA_FLAGS.
LLAMA_NP=${LLAMA_NP:-16}
LLAMA_CTX=${LLAMA_CTX:-1441792}
LLAMA_KV_TYPE=${LLAMA_KV_TYPE:-f16}
LLAMA_EXTRA_FLAGS=${LLAMA_EXTRA_FLAGS:-}

# llama_cmd SERVER_BIN MODEL_GGUF DRAFT_GGUF|- DRAFT_N PORT: prints nothing; fills the array LCMD.
llama_cmd() {
  local bin=$1 model=$2 draft=$3 dn=$4 port=$5
  [ -x "$bin" ] || die "no llama-server at $bin; run setup.sh first"
  [ -f "$model" ] || die "no model file $model; run setup.sh (with this variant) first"
  LCMD=("$bin" -m "$model" -ngl 999 -fa on -np "$LLAMA_NP" -c "$LLAMA_CTX" -kvu --jinja --no-mmproj
        --cache-type-k "$LLAMA_KV_TYPE" --cache-type-v "$LLAMA_KV_TYPE" --host 127.0.0.1 --port "$port")
  if [ "$draft" != - ]; then
    [ -f "$draft" ] || die "no drafter file $draft; run setup.sh (with this variant) first"
    LCMD+=(-md "$draft" --spec-type draft-dspark --spec-draft-n-max "$dn" -ngld 999)
  fi
  local extra
  read -r -a extra <<< "$LLAMA_EXTRA_FLAGS"
  LCMD+=(${extra[@]+"${extra[@]}"})
}

# gguf_link DIR NAME.gguf_file: the Mainline_Support files are published with the extension .gguf_file
# ("Rename each file to .gguf after downloading"); a symbolic link keeps the download intact.
gguf_link() {
  local f="$1/$2"
  [ -f "$f" ] || die "missing download $f"
  ln -sfn "$(basename "$f")" "${f%_file}"
}
