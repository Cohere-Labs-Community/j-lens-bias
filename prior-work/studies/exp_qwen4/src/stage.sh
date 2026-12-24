#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
case "$1" in
  assets) .venv/bin/python src/assets.py ;;
  pilot|run) ./run.sh src/experiment.py "$1" ;;
  directions) ./run.sh src/experiment.py extract
              OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 .venv/bin/python src/build.py ;;
  *) exit 2 ;;
esac
echo "$1 complete"
