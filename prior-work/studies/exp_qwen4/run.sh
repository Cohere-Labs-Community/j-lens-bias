#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
launch_env=$(python -m torch.tpu.distributed | tr -d '"')
while IFS= read -r setting; do
    case "$setting" in WORLD_SIZE=*|TORCH_TPU_*=*) export "$setting" ;; esac
done <<< "$launch_env"
[ "${WORLD_SIZE:-0}" = 4 ] || { echo "Expected 4 TPU ranks, got $launch_env" >&2; exit 1; }
exec torchrun --standalone --nproc-per-node=4 "$@"
