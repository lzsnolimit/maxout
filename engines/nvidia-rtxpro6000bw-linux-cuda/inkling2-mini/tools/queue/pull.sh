#!/bin/bash
# Copy new result archives of the queue runner from the VM to the Mac (runs on the Mac). Safe to run again: an
# archive that is already here (same name, not empty) is not copied again. Also copies STATUS.json and events.log.
# Each vm.sh call has a hard timeout; only one vm.sh call runs at a time (lock directory).
# Usage: bash pull.sh [LOCAL_DIR]    (default ~/.ai-tmp/maxout-g4/s10/pulled)
# Environment: VM_HELPER (default ~/.ai-tmp/maxout-g4/vm/vm.sh), PULL_TIMEOUT (s per call, default 600),
#   PULL_MAX (most archives per run, default 50).
D=${1:-$HOME/.ai-tmp/maxout-g4/s10/pulled}
VM=${VM_HELPER:-$HOME/.ai-tmp/maxout-g4/vm/vm.sh}
TO=${PULL_TIMEOUT:-600}
mkdir -p "$D"
LOCK=$D/.pull.lock
mkdir "$LOCK" 2>/dev/null || { echo "pull: another pull runs (lock $LOCK)"; exit 1; }
trap 'rmdir "$LOCK"' EXIT
# to CMD...: run with a hard time limit (perl alarm: macOS has no timeout command)
to() { perl -e 'alarm shift @ARGV; exec @ARGV or die "exec: $!"' "$TO" "$@"; }
LIST=$(VM_TIMEOUT=120 to "$VM" sh 'ls /content/mx/queue/out/ 2>/dev/null | grep "\.tgz$"')
rc=$?
[ $rc = 0 ] || { echo "pull: listing failed rc=$rc"; exit 2; }
n=0
for f in $(printf '%s\n' "$LIST" | grep -E '^[0-9]{3}_[A-Za-z0-9_.-]+\.tgz$'); do
    [ -s "$D/$f" ] && continue
    [ "$n" -ge "${PULL_MAX:-50}" ] && { echo "pull: PULL_MAX reached; run again"; break; }
    echo "pull: $f"
    to "$VM" down "/content/mx/queue/out/$f" "$D/$f.part" && [ -s "$D/$f.part" ] && mv "$D/$f.part" "$D/$f" \
        || { echo "pull: $f failed"; rm -f "$D/$f.part"; }
    n=$((n + 1))
done
for f in STATUS.json events.log; do
    to "$VM" down "/content/mx/queue/$f" "$D/$f.part" && [ -s "$D/$f.part" ] && mv "$D/$f.part" "$D/$f"
done
echo "pull: $n new archive(s); local: $(ls "$D"/*.tgz 2>/dev/null | wc -l | tr -d ' ') archive(s) in $D"
