#!/usr/bin/env bash
# Stop a server started by serve_vllm.sh or serve_sglang.sh. It uses only the PID file
# ($RUN_DIR/servers/NAME.pid): SIGTERM to that process group, SIGKILL after STOP_TIMEOUT seconds.
#   stop_server.sh NAME      (NAME: vllm | sglang | the SERVER_NAME that was used at start)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source "$BASELINES_DIR/serve_lib.sh"
[ $# -eq 1 ] || die "usage: stop_server.sh NAME"
stop_server "$1"
