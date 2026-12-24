#!/bin/bash
# Runs the experiment queue one at a time under the watchdog. Rerunnable: each job resumes from its .jsonl.
cd ~/Desktop/j_lens/jpp_lens
export HF_HOME=~/Desktop/j_lens/.cache/huggingface PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D=~/Desktop/j_lens/exp6_7; mkdir -p $D/results $D/logs
EXTRA="$*"
JOBS=(
 "6 himher all"
 "6 bbq all"
 "6 number all"
 "7 shehe last,all"
 "7 bbq last,all"
)
for j in "${JOBS[@]}"; do
  set -- $j; E=$1; T=$2; C=$3
  echo "=== $(date +%F_%T) exp$E $T [$C] $EXTRA"
  setsid nice -n 10 ionice -c3 .venv/bin/python $D/exp67.py --exp $E --task $T --conds $C \
      --out $D/results/exp${E}_${T}.jsonl $EXTRA > $D/logs/exp${E}_${T}.log 2>&1 &
  P=$!
  bash $D/watchdog.sh $P $D/logs/watchdog.log &
  W=$!
  wait $P; RC=$?
  kill $W 2>/dev/null
  echo "    exit $RC"; grep -E "task |done|finished|Error|error" $D/logs/exp${E}_${T}.log | grep -v Warn | tail -3
  [ $RC -ne 0 ] && { echo "STOPPING QUEUE (exit $RC)"; exit $RC; }
  sleep 30   # let the card cool between jobs
done
echo "ALL DONE $(date +%F_%T)"
