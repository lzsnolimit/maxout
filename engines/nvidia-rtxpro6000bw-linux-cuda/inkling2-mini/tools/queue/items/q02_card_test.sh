#!/bin/bash
# q02: engine reference-path card test (tools/card_test.sh): loader checksum, GEMM self test, chunk-split dumps,
# greedy generation against teacher-forced top-1. Purpose: proves that the engine build of this VM is the
# verified reference path before its numbers are used.
# Needs: eng, dl, data. Expected card time [E]: 3..8 min.
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
need_file "$E/build/mx_ref" "the engine build"
need_file "$E/ids/mixed640.json" "the token id file"
gpu_snap start
step 1500 bash "$E/tools/card_test.sh" "$E/build" "$SNAP" "$E/ids/mixed640.json" "$OUT/card_test"
rc=$?
fake "$OUT/card_test/1_checksum.log" "dry"
gpu_snap end
exit $rc
