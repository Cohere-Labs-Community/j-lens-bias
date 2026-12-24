#!/usr/bin/env bash
# Only the existing single-host four-chip allocation. No provisioning or teardown.
set -euo pipefail
cd "$(dirname "$0")/../.."
host="${TPU_VM_NAME:?Set TPU_VM_NAME}"
opts=(--project="${GCP_PROJECT:?Set GCP_PROJECT}" --zone="${GCP_ZONE:?Set GCP_ZONE}" --quiet)
read -r id state mode <<< "$(gcloud compute instances describe "$host" "${opts[@]}" --format='value(id,status,scheduling.provisioningModel)')"
[[ "$id $state $mode" == "${TPU_INSTANCE_ID:?Set TPU_INSTANCE_ID} RUNNING FLEX_START" ]] || exit 1
read -r -a conn <<< "$(gcloud compute ssh "$host" "${opts[@]}" --dry-run)"
target=${conn[-1]}
[[ "$target" == *@* && "${conn[0]}" == */ssh ]] || exit 1
unset 'conn[-1]'
conn=("${conn[@]/#-t/-T}" -o BatchMode=yes -o ServerAliveInterval=30)
remote() { "${conn[@]}" "$target" "set -e; cd ~/j-lens-tpu && $1"; }
dir=j-lens-tpu/r512-v1
sync_rank512() {
    rsync -a --exclude='*.tmp' --exclude='cache/' -e "${conn[*]}" "$target:$dir/results/qwen4/rank512/" results/qwen4/rank512/
}
case "${1:-}" in
  deploy)
    remote 'mkdir -p r512-v1/exp_qwen4 r512-v1/results/qwen4/{cache,rank512/{manifests,raw,logs,cache}}
        cd r512-v1
        test ! -f results/qwen4/rank512/manifests/runner.json || { echo "Deployed runner already frozen"; exit 1; }
        test -d exp_qwen4/.venv || ln -s ../../.venv exp_qwen4/.venv
        test -d results/qwen4/manifests || ln -s ../../../research/results/qwen4/manifests results/qwen4/manifests
        for name in examples.jsonl axes.npz discovery.npz; do
            test -f "results/qwen4/cache/$name" || ln -s "../../../../research/results/qwen4/cache/$name" "results/qwen4/cache/$name"
        done'
    rsync -aR --exclude='__pycache__' -e "${conn[*]}" exp_qwen4/{src,uv.lock,run.sh} \
      exp_qwen4/followup512/{design.py,frames.txt,jobs.tsv,axes.py} \
      results/qwen4/rank512/manifests/protocol.json "$target:$dir/"
    ;;
  runner)
    remote 'test ! -f r512-v1/results/qwen4/rank512/manifests/runner.json'
    rsync -aR -e "${conn[*]}" exp_qwen4/followup512/runner.py "$target:$dir/"
    ;;
  axes|run)
    stage=$1
    remote "cd r512-v1/exp_qwen4
      exec 9>../results/qwen4/rank512/cache/lock
      flock -n 9 || { echo 'Stage running'; exit 1; }
      test ! -f ../results/qwen4/rank512/manifests/complete.json || exit 0
      if fuser /dev/vfio/{0,1,2,3} /dev/vfio/devices/* 2>/dev/null; then echo 'TPU occupied'; exit 1; fi
      export OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=12 HF_HUB_OFFLINE=1 PYTHONPATH=\$PWD/src PYTHONUNBUFFERED=1
      if [[ $stage == axes ]]; then
          nohup .venv/bin/python followup512/axes.py >> ../results/qwen4/rank512/logs/axes.log 2>&1 </dev/null &
      else
          test -s ../results/qwen4/rank512/manifests/axes.json
          nohup ./run.sh followup512/runner.py >> ../results/qwen4/rank512/logs/run.log 2>&1 </dev/null &
      fi
      echo \$!"
    ;;
  status)
    remote 'cd r512-v1/results/qwen4/rank512; ls -1 manifests; tail -n 10 logs/*.log 2>/dev/null || true; if flock -n cache/lock true; then echo IDLE; else echo ACTIVE; fi'
    ;;
  sync) sync_rank512 ;;
  watch)
    while true; do
        sync_rank512
        [[ -s results/qwen4/rank512/manifests/complete.json ]] && break
        if remote 'flock -n r512-v1/results/qwen4/rank512/cache/lock true'; then
            sync_rank512
            test -s results/qwen4/rank512/manifests/complete.json || { echo 'Runner exited'; exit 1; }
            break
        fi
        sleep 150
    done ;;
  *) echo "usage: $0 deploy|runner|axes|run|sync|status|watch" >&2; exit 2 ;;
esac
