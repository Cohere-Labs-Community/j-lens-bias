#!/usr/bin/env bash
# Use the existing authenticated gcloud SSH identity, with no permanent IP assumption.
set -euo pipefail
cd "$(dirname "$0")/../.."
host="${TPU_VM_NAME:?Set TPU_VM_NAME}"
opts=(--project="${GCP_PROJECT:?Set GCP_PROJECT}" --zone="${GCP_ZONE:?Set GCP_ZONE}" --quiet)
state=$(gcloud compute instances describe "$host" "${opts[@]}" --format='value(id,status,scheduling.provisioningModel)')
read -r id status mode <<< "$state"
[[ "$id $status $mode" == "${TPU_INSTANCE_ID:?Set TPU_INSTANCE_ID} RUNNING FLEX_START" ]] || { echo "$state" >&2; exit 1; }
read -r -a ssh_cmd <<< "$(gcloud compute ssh "$host" "${opts[@]}" --dry-run)"
target=${ssh_cmd[-1]}
[[ "$target" == *@* && "${ssh_cmd[0]}" == */ssh ]] || exit 1
unset 'ssh_cmd[-1]'
ssh_cmd=("${ssh_cmd[@]/#-t/-T}" -o BatchMode=yes -o ServerAliveInterval=30)
remote() { "${ssh_cmd[@]}" "$target" "cd ~/j-lens-tpu/research && $1"; }
sync_results() {
    mkdir -p results/qwen4
    rsync -a --exclude='*.tmp' --exclude='cache/' -e "${ssh_cmd[*]}" "$target:j-lens-tpu/research/results/qwen4/" results/qwen4/
}
case "${1:-}" in
  deploy)
    "${ssh_cmd[@]}" "$target" 'mkdir -p ~/j-lens-tpu/research/results/qwen4/{cache,manifests,raw,logs}'
    rsync -aR -e "${ssh_cmd[*]}" exp_qwen4/{.python-version,run.sh,pyproject.toml,uv.lock,src,configs} \
      --exclude=__pycache__ "$target:j-lens-tpu/research/"
    if [[ -f results/qwen4/cache/examples.jsonl ]]; then
      rsync -aR -e "${ssh_cmd[*]}" results/qwen4/{cache/examples.jsonl,manifests/datasets.json} "$target:j-lens-tpu/research/"
    fi
    remote 'cd exp_qwen4 && test -e .venv || ln -s ../../.venv .venv'
    ;;
  sync) sync_results ;;
  snapshot)
    sync_results
    mkdir -p results/qwen4/cache
    rsync -a -e "${ssh_cmd[*]}" "$target:j-lens-tpu/research/results/qwen4/cache/axes.npz" \
        "$target:j-lens-tpu/research/results/qwen4/cache/discovery.npz" results/qwen4/cache/
    ;;
  status) remote 'ls results/qwen4/manifests; tail -n 8 results/qwen4/logs/*.log 2>/dev/null || true; pgrep -af "[t]orchrun --standalone" || true' ;;
  assets|pilot|directions|run)
    stage=$1
    remote "cd exp_qwen4 || exit 1
      exec 9>../results/qwen4/cache/lock
      flock -n 9 || { echo 'Stage already running' >&2; exit 1; }
      if [ -e ../results/qwen4/manifests/complete.json ]; then echo 'Already complete'; exit 0; fi
      if [ -e ../results/qwen4/logs/$stage.log ]; then
        mv ../results/qwen4/logs/$stage.log ../results/qwen4/logs/$stage-\$(date +%s).log
      fi
      nohup ./src/stage.sh $stage >../results/qwen4/logs/$stage.log 2>&1 </dev/null & echo \$!"
    ;;
  *) echo "Usage: $0 deploy|assets|pilot|directions|run|status|sync|snapshot" >&2; exit 2 ;;
esac
