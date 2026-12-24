#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/watch_tpu_top.sh" --tmux "$@"
