#!/usr/bin/env bash
# Laptop side: copy a run back from the instance.
# - exp2/runs/<RUN_TAG>/    everything, including the raw cache (git-ignored, kept locally)
# - exp2/results/<RUN_TAG>/ the results bundle and executed notebook, to commit to the repo
#   (for the headline run, move the executed notebook to exp2/ under the template's name)
# With --loop it repeats every 5 minutes, a second copy while the run is going.
#
#   bash exp2/ops/pull_results.sh ubuntu@<instance-ip> full [--loop]
set -euo pipefail
HOST=$1; TAG=$2; LOOP=${3:-}
cd "$(dirname "$0")/.."                                      # exp2/
REMOTE=$(ssh "$HOST" 'cat ~/.exp2_persist 2>/dev/null || echo "$HOME/exp2-persist"')
while :; do
  rsync -az "$HOST:$REMOTE/runs/$TAG/" "runs/$TAG/"
  if [ -d "runs/$TAG/bundle" ]; then
    mkdir -p "results/$TAG"
    rsync -a "runs/$TAG/bundle/" "results/$TAG/"
    [ -f "runs/$TAG/executed.ipynb" ] && cp "runs/$TAG/executed.ipynb" "results/$TAG/executed.ipynb"
    echo "$(date +%H:%M) bundle copied to exp2/results/$TAG/"
  else
    echo "$(date +%H:%M) synced exp2/runs/$TAG/ (no bundle yet: the run is still going)"
  fi
  [ "$LOOP" = "--loop" ] || break
  sleep 300
done
