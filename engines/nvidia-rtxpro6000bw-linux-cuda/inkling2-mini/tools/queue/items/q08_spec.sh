#!/bin/bash
# q08: speculation card test (tools/card_spec.sh of the speculation worker, when it is in the pack): drafter loader
# checksum, speculative against plain greedy equality on 5 prompts, acceptance statistics. Skipped (75) when absent.
# Call: card_spec.sh BUILD_DIR MODEL_DIR OUT_DIR IDS1..IDS5 (its own argument order). Prompts: 5 of the fixed
# sequences (eng/ids_ref, 512 and 768 tokens; the script uses SPEC_LIMIT = 200 tokens of each by default).
# Its build needs the line include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/spec.cmake) in the main CMakeLists.txt.
# Needs: eng, dl, data. Expected card time [E]: 10..30 min (depends on the script).
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
S=$E/tools/card_spec.sh
if [ "$DRY" != 1 ] && [ ! -f "$S" ]; then log "SKIP: $S is not in the pack"; exit 75; fi
need_file "$E/build/mx_ref" "the engine build"
ids=""
for n in corpus_0_512 source_0_512 agent_0_512 corpus_1_768 source_1_768; do
    need_file "$E/ids_ref/$n.json" "token ids $n"
    ids="$ids $E/ids_ref/$n.json"
done
gpu_snap start
step "${CARD_OPT_TIMEOUT:-3300}" bash "$S" "$E/build" "$SNAP" "$OUT/card_spec" $ids
rc=$?
fake "$OUT/card_spec/dry.txt" "dry"
gpu_snap end
exit $rc
