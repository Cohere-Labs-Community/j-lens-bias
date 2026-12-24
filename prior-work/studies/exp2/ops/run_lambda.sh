#!/usr/bin/env bash
# Instance side: run the full-run notebook detached, so it survives SSH drops. Rerunning the
# same RUN_TAG resumes: finished prompts come from the cache.
#
#   bash exp2/ops/run_lambda.sh timing -p N_QUADS_PER_SPLIT 8 -p N_PERM 5 -p N_NULL_GEN 5
#   bash exp2/ops/run_lambda.sh full
#   tail -f "$(cat ~/.exp2_persist)/runs/full/papermill.log"
set -euo pipefail
TAG=$1; shift
PERSIST=$(cat ~/.exp2_persist 2>/dev/null || echo "$HOME/exp2-persist")
OUT="$PERSIST/runs/$TAG"
mkdir -p "$OUT"
cd "$(dirname "$0")/.."                                      # exp2/
systemctl --user reset-failed "exp2-$TAG" 2>/dev/null || true
systemd-run --user --unit "exp2-$TAG" --working-directory "$PWD" --setenv HF_HOME="$PERSIST/hf" \
  bash -c "../.venv/bin/papermill templates/exp2_prior_vs_bias.ipynb '$OUT/executed.ipynb' -k exp2 --cwd . \
           -p RUN_TAG '$TAG' -p OUT '$OUT' -p RUN_CONTEXT papermill $* > '$OUT/papermill.log' 2>&1"
echo "started exp2-$TAG; follow with: tail -f $OUT/papermill.log ; status: systemctl --user status exp2-$TAG"
