#!/usr/bin/env bash
# Laptop side: copy exp2/ to a cloud instance, so the instance needs no git credentials.
# Records the commit it came from in exp2/SOURCE_COMMIT, which the notebook's provenance reads.
#
#   bash exp2/ops/push_code.sh ubuntu@<instance-ip>
set -euo pipefail
HOST=$1
cd "$(dirname "$0")/../.."                                   # repo root
{ git rev-parse HEAD; git status --porcelain exp2 | grep -q . && echo "(uncommitted changes in exp2/)" || true; } \
  > exp2/SOURCE_COMMIT
ssh "$HOST" "mkdir -p ~/j-lens-bias-project"
rsync -az --exclude runs --exclude __pycache__ --exclude .pytest_cache exp2/ "$HOST:~/j-lens-bias-project/exp2/"
echo "copied exp2/ at $(head -1 exp2/SOURCE_COMMIT | cut -c1-10) to $HOST:~/j-lens-bias-project/exp2/"
