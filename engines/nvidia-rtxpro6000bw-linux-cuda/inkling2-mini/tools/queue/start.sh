#!/bin/bash
# Start (or keep) the work of the card on the VM: bootstrap.sh and the queue runner, both detached (new session,
# no terminal, logs in files), so that a lost client or a restart of the control server does not stop them.
# Safe to run again: a part that still runs is not started a second time; bootstrap jobs that are DONE are skipped
# (after a new pack, the jobs unpack, eng, ctest and data run again). queue.txt and fillers.txt are copied to
# $MX_ROOT/queue/ only when they are not there (edit those copies on the VM).
# Usage: bash start.sh            (MX_ROOT default /content/mx; MX_DRY=1 for a dry run)
# Logs: $MX_ROOT/boot/bootstrap.log, $MX_ROOT/queue/runner.log. State: $MX_ROOT/queue/STATUS.json.
Q=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${MX_ROOT:-/content/mx}
mkdir -p "$R/queue" "$R/boot"
[ -f "$R/queue/queue.txt" ] || cp "$Q/queue.txt" "$R/queue/queue.txt"
[ -f "$R/queue/fillers.txt" ] || cp "$Q/fillers.txt" "$R/queue/fillers.txt"
rm -f "$R/queue/STOP"
# a new pack (other MANIFEST.sha256): the jobs that depend on the unpacked files run again
if [ -f "$R/MANIFEST.sha256" ] && ! cmp -s "$R/MANIFEST.sha256" "$R/boot/manifest.last"; then
    rm -f "$R/boot/state/unpack" "$R/boot/state/eng" "$R/boot/state/ctest" "$R/boot/state/data"
    cp "$R/MANIFEST.sha256" "$R/boot/manifest.last"
    echo "new pack: jobs unpack, eng, ctest and data will run again"
fi
# detach LOG PIDFILE CMD...: start CMD in a new session with stdin from /dev/null, unless PIDFILE names a live process
detach() {
    local log=$1 pidf=$2; shift 2
    if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then echo "already running: $pidf pid $(cat "$pidf")"; return 0; fi
    python3 - "$log" "$pidf" "$@" <<'PY'
import subprocess, sys
log, pidf, cmd = sys.argv[1], sys.argv[2], sys.argv[3:]
p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=open(log, "a"), stderr=subprocess.STDOUT,
                     start_new_session=True)
open(pidf, "w").write(str(p.pid))
print("started", cmd[-1], "pid", p.pid)
PY
}
detach "$R/boot/bootstrap.log" "$R/boot/bootstrap.pid" bash "$Q/bootstrap.sh"
detach "$R/queue/runner.log" "$R/queue/watch.pid" bash "$Q/runner.sh"
