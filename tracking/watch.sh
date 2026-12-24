#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p .tracking
exec 9>.tracking/observer.lock
flock -n 9 || { echo "Observer already running" >&2; exit 1; }
prior-work/studies/exp_qwen4/scripts/mirror.sh &
mirror=$!
OPENBLAS_NUM_THREADS=4 tracking/.venv/bin/python -u tracking/qwen4.py --watch &
observer=$!
# If either fails, a later invocation can resume both from the local receipts.
trap 'kill "$mirror" "$observer" 2>/dev/null || true' EXIT
wait -n -p finished "$observer" "$mirror"
if [[ "$finished" == "$mirror" ]]; then wait "$observer"; else wait "$mirror"; fi
trap - EXIT
