#!/usr/bin/env bash
# Stop the transformers adapter server of serve.sh, by its PID file only.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
stop_by_pidfile "$RV_NAME" "$RV_ROOT/$RV_NAME"
