#!/bin/bash
# Queue runner of the card (runs on the VM, detached: start.sh starts it with a new session and nohup).
# A watchdog loop around runner.py: if runner.py ends for any reason other than the STOP file or "already
# running" (exit code 3), it starts again after 5 s. All output goes to the log file that start.sh gives.
# Dry run: MX_DRY=1 (passed to every item). Tests: MX_EXIT_WHEN_DONE=1 (exit when all items have ended).
Q=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${MX_ROOT:-/content/mx}
while true; do
    python3 "$Q/runner.py"
    rc=$?
    echo "runner.py ended rc=$rc $(date -u +%FT%TZ)"
    [ $rc = 3 ] && exit 0
    [ -f "$R/queue/STOP" ] && exit 0
    [ "${MX_EXIT_WHEN_DONE:-0}" = 1 ] && exit $rc
    sleep 5
done
