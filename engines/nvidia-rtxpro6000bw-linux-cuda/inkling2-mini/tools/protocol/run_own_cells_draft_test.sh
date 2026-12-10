#!/bin/bash
# Test of tools/protocol/run_own_cells_draft.sh: the settings of a dry run (no lock, no server, no card).
set -u
T=$(cd "$(dirname "$0")" && pwd); S=$T/run_own_cells_draft.sh; fail=0
expect() {   # expect NAME WANT GOT
  if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: want [$2] got [$3]"; fail=1; fi
}
clean() { env -u STREAMS -u STREAM_CTX -u MEM -u CARD_GIB -u SERVER_FLAGS -u DRAFT_FLAGS -u LABEL -u RUN_TAG "$@"; }
expect "defaults (16 x 92,160: 93 - 7.83 - 0.3)" \
  "streams=16 stream_ctx=92160 mem=84.9 label=own-draft run_tag=a3 server_flags=[--draft ]" "$(clean DRY_RUN=1 bash "$S" b m o)"
expect "short context" \
  "streams=16 stream_ctx=4096 mem=91.2 label=own-draft run_tag=a3 server_flags=[--draft --prefix-cache]" \
  "$(clean DRY_RUN=1 STREAM_CTX=4096 SERVER_FLAGS=--prefix-cache bash "$S" b m o)"
expect "8 slots, other card size" \
  "streams=8 stream_ctx=22528 mem=27.9 label=own-draft run_tag=a3 server_flags=[--draft ]" \
  "$(clean DRY_RUN=1 STREAMS=8 STREAM_CTX=22528 CARD_GIB=30 bash "$S" b m o)"
expect "given MEM, label, tag and flags stay" \
  "streams=16 stream_ctx=92160 mem=80 label=x run_tag=y server_flags=[--draft --first-burst 4 ]" \
  "$(clean DRY_RUN=1 MEM=80 LABEL=x RUN_TAG=y DRAFT_FLAGS='--draft --first-burst 4' bash "$S" b m o)"
expect "empty DRAFT_FLAGS gives the plain server" \
  "streams=16 stream_ctx=92160 mem=84.9 label=own-draft run_tag=a3 server_flags=[ ]" "$(clean DRY_RUN=1 DRAFT_FLAGS= bash "$S" b m o)"
# Without DRY_RUN the script hands over to run_own_cells.sh with the same arguments and the settings exported.
D=$(mktemp -d); cp "$S" "$D/"; printf '#!/bin/bash\necho "args=$* mem=$MEM flags=[$SERVER_FLAGS] label=$LABEL tag=$RUN_TAG ctx=$STREAM_CTX n=$STREAMS"\n' > "$D/run_own_cells.sh"
expect "hand-over" "args=b m o mem=91.2 flags=[--draft ] label=own-draft tag=a3 ctx=4096 n=16" "$(clean STREAM_CTX=4096 bash "$D/run_own_cells_draft.sh" b m o)"
rm -rf "$D"
[ $fail = 0 ] && echo "run_own_cells_draft_test: PASS" || echo "run_own_cells_draft_test: FAIL"
exit $fail
