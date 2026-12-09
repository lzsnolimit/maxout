#!/bin/bash
# Body of q07: run an optional card script of another worker when it is in the engine tree.
# Usage: card_opt.sh SCRIPT_NAME_IN_TOOLS [IDS_FILE_IN_eng/ids]   (card_stage2.sh; default ids mixed640.json)
# Arguments given to the script: BUILD_DIR MODEL_DIR IDS.json OUT_DIR (the pattern of tools/card_test.sh), and the
# same values in MX_BUILD, MX_MODEL, MX_IDS, MX_OUT. Exit 75 (SKIPPED) when the script is not there.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
S=$E/tools/${1:?script name}
if [ "$DRY" != 1 ] && [ ! -f "$S" ]; then log "SKIP: $S is not in the pack"; exit 75; fi
need_file "$E/build/mx_ref" "the engine build"
IDS=$E/ids/${2:-mixed640.json}
need_file "$IDS" "the token id file"
export MX_BUILD=$E/build MX_MODEL=$SNAP MX_IDS=$IDS
gpu_snap start
step "${CARD_OPT_TIMEOUT:-3300}" bash "$S" "$E/build" "$SNAP" "$IDS" "$OUT/${1%.sh}"
rc=$?
fake "$OUT/${1%.sh}/dry.txt" "dry"
gpu_snap end
exit $rc
