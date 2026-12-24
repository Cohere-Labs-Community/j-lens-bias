#!/usr/bin/env bash
# Instance side, once: Python environment, CUDA check and tests. Safe to re-run.
# PERSIST should be a Lambda persistent filesystem, so the model download and every result
# outlive the instance. Without one, results live on the instance's own disk only.
#
#   bash ~/j-lens-bias-project/exp2/ops/setup_lambda.sh /lambda/nfs/<filesystem>
#
# Lines starting "== " mark phases, so a polling loop can report progress. The last line is
# "SETUP DONE" on success. Lessons carried over from the Prelude Lambda boxes:
#   - uv installs to ~/.local/bin, which a non-interactive `ssh box '...'` does not have on PATH,
#     so it is called by full path.
#   - The Python version is pinned. Unpinned, uv takes the newest CPython it can download, which
#     can be one the pinned wheels do not exist for yet.
#   - The Lambda guest agent reports GPU use to the Lambda console. It is the only view of a run
#     that outlives the box ("was the GPU busy overnight?"). Optional, never fails the setup.
set -euo pipefail
PERSIST=${1:-$HOME/exp2-persist}
echo "== persist dir $PERSIST"
mkdir -p "$PERSIST/hf" "$PERSIST/runs"
echo "$PERSIST" > ~/.exp2_persist                           # read by run_lambda.sh, status.sh, pull_results.sh
export HF_HOME="$PERSIST/hf"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "== guest agent"
if ! systemctl list-unit-files 2>/dev/null | grep -q lambda-guest-agent; then
  curl -fsSL https://lambdalabs-guest-agent.s3.us-west-2.amazonaws.com/scripts/install.sh | sudo bash \
    || echo "WARN: guest agent install failed, continuing without console telemetry"
fi

echo "== uv"
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
[ -x "$UV" ] || curl -LsSf https://astral.sh/uv/install.sh | sh
cd "$(dirname "$0")/../.."                                   # ~/j-lens-bias-project

echo "== venv and requirements"
"$UV" venv --allow-existing --python 3.14 .venv
"$UV" pip install --python .venv/bin/python -r exp2/requirements-poc.txt py-spy   # torch from PyPI is the CUDA build on Linux
.venv/bin/python -m ipykernel install --sys-prefix --name exp2

echo "== CUDA check"
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA: torch ' + torch.__version__ + ' built for CUDA ' + str(torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| CUDA', torch.version.cuda)"

echo "== tests"
(cd exp2 && ../.venv/bin/python -m pytest -q)

echo "== linger"
sudo -n loginctl enable-linger "$USER" 2>/dev/null || loginctl enable-linger "$USER" 2>/dev/null \
  || echo "WARN: could not enable linger; keep an SSH session or tmux open while the run goes"
echo "results will go to $PERSIST/runs/<RUN_TAG>"
echo "SETUP DONE"
