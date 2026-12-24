# Qwen4 R-lens reproducibility guide

Read [the independent audit](../docs/experiments/qwen4-r-lens/AUDIT.md), [progress](../docs/experiments/qwen4-r-lens/PROGRESS.md), [methods](../docs/experiments/qwen4-r-lens/METHODOLOGY.md) and [infrastructure](../docs/experiments/qwen4-r-lens/INFRASTRUCTURE.md). Run the following from the repository root on Linux x86-64. The analysis environment does not require a TPU.

## CPU reproduction from the private branch

After Mayank publishes the branch, reviewers with repository access can start with these commands. A local source export already containing the files can start in the repository root. Use a clean directory to protect any existing experiment mirror.

```bash
git clone https://github.com/Cohere-Labs-Community/j-lens-bias.git
cd j-lens-bias-project
```

Linux x86-64, uv, curl, tar, sha256sum and access to the pinned public datasets are sufficient. The lock selects a Python 3.12 environment. No accelerator, cloud login, model download, .env file or W&B access is needed. Run the independent check before regenerating the tables so any discrepancy with the committed results is visible.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=4
archive=results/qwen4/archives/qwen4-measurements.tar.gz
echo "db0fb507f067991819047af7b367acb1518ab6b2dcde1cacdc37bffcd0ce22ad  $archive" | sha256sum -c -
(
  cd exp_qwen4
  uv sync --locked --only-group analysis
  .venv/bin/python src/prepare.py
  .venv/bin/python analysis/audit.py
  .venv/bin/python -m pytest -q
)
```

Preparation verifies the [dataset pins](../results/qwen4/manifests/datasets.json), reads literal lists from the merged Experiment 1 notebook without executing it, and writes the example metadata under `results/qwen4/cache`. The [archive reader](analysis/evidence.py) checks the ordered, hash-bound numeric payload in memory. Expect 2,054 shards, 534,670 records and 1,745 table rows. Compare the resulting summary with `archive_analysis` in the [audit receipt](../results/qwen4/manifests/audit.json). Small differences at machine precision are allowed by the [audit tolerance](../docs/experiments/qwen4-r-lens/AUDIT.md#3-independent-calculation).

To rebuild all seven CSVs and five PNGs with the original analysis, continue in the same Bash session from the repository root. The commands check a digest list taken before regeneration. For a workstation with an existing raw mirror use a fresh export for this test.

```bash
test ! -e results/qwen4/raw
sha256sum results/qwen4/tables/*.csv results/qwen4/figures/*.png > results/qwen4/cache/expected.sha256
tar -xzf "$archive"
(
  cd exp_qwen4
  export PYTHONPATH=src
  .venv/bin/python analysis/reproduce.py
  .venv/bin/python analysis/package.py
)
sha256sum -c results/qwen4/cache/expected.sha256
cmp "$archive" results/qwen4/cache/qwen4-measurements.tar.gz
```

The [original program](analysis/reproduce.py) reads extracted shards. The [independent calculation](analysis/audit.py) uses the archived bytes and a separate implementation of the statistics. A checksum or coverage failure should be investigated before interpreting any regenerated figures. The remaining sections apply to the original operators.

## Existing TPU

First check the [allocation](../docs/experiments/qwen4-r-lens/INFRASTRUCTURE.md) and confirm no competing workers. The host-specific wrapper uses gcloud’s SSH identity, verified instance ID and rsync. Deployment reuses `~/j-lens-tpu/.venv` through a symlink. Keep workstation and remote environments separate.

For W&B tracking, use [the workstation observer](../../../tracking/README.md). Once directions are ready, `make qwen4-run` combines the run stage with mirroring and W&B. If the TPU job is already active, `make wandb-watch` starts only the mirror and observer. Do not duplicate either process. Use `make tpu-tmux` for the live four-chip dashboard and `make wandb-report` after audited analysis.

The following are **sequential stages**. Each launch returns a remote PID. Wait for the corresponding completion line and no active worker before starting the next stage. Use `exp_qwen4/scripts/cloud.sh status` between stages. Skip stages with verified artifacts. Never repeat a completed run in place.

| Command from repo root | Checkpoint or purpose |
|---|---|
| `exp_qwen4/scripts/cloud.sh deploy` | Copy runner, config and prepared rows into the existing research workspace |
| `exp_qwen4/scripts/cloud.sh assets` | Verify all model shards, configuration, index and R-out checksum |
| `exp_qwen4/scripts/cloud.sh pilot` | Check token boundaries, six hooks, rank votes and suffix agreement, then time warm forwards |
| `exp_qwen4/scripts/cloud.sh directions` | Capture discovery writes and build axes with host FP64 linear algebra |
| `exp_qwen4/scripts/cloud.sh run` | Validate pad invariance, probe orientation, freeze units, then evaluate or resume |
| `exp_qwen4/scripts/mirror.sh` | Mirror roughly every three minutes until completion on the workstation |
| `exp_qwen4/scripts/cloud.sh sync` | One incremental download of logs, manifests and raw measurements |
| `exp_qwen4/scripts/cloud.sh snapshot` | Also back up discovery activations and axes locally |

For a clean reproduction in an empty, separate research directory on the authorized TPU, use the same source tree and prepared `results/qwen4/{cache/examples.jsonl,manifests/datasets.json}`. Omit prior run receipts. Create `results/qwen4/{logs,cache,raw,manifests}`. In the remote `exp_qwen4` directory use `uv sync --locked --no-default-groups`, then `./run.sh src/check_tpu.py` and `./src/stage.sh` with each of `assets`, `pilot`, `directions` and `run` in sequence. The pinned model uses its custom tokenizer. Cache it through the online assets stage before offline distributed inference. Fresh timings and checkpoints have their own hashes.

## Recovery and storage

1. Inspect `exp_qwen4/scripts/cloud.sh status`, then sync. Read `results/qwen4/logs/run.log` and `status.json`. Confirm the instance ID, available disk, remaining 48-hour experiment budget and scheduled deletion.
2. If workers are healthy, keep mirroring. On interruption, preserve the same source, manifest, environment, prepared examples and axes. Run the **run** stage again once the previous process has exited. The launcher uses an exclusive lock. It validates the protocol before reusing any completed shard.
3. The [frozen protocol](../results/qwen4/manifests/protocol.json) maps each task’s zero-based unit number to ordered example IDs and its labels to ordered conditions. A raw file `<task>-00000.npz` contains float32 `values[example,condition,metric]`. The JSON receipt binds file and protocol SHA-256. A temporary file or invalid digest never counts as a completed unit.
4. Metrics are forward KL, candidate probability mass, all candidate log probabilities in answer order, mean intended token displacement and mean realized token displacement. WikiText has no candidate columns. The loader uses `allow_pickle=False`. A mismatching protocol requires a separate run directory.
5. Only after the final mirror, run the local analysis. Use [the report](../docs/experiments/qwen4-r-lens/RESULTS.md) for interpretation and [progress](../docs/experiments/qwen4-r-lens/PROGRESS.md) to record any change. Do not push, provision, or release resources as part of recovery.

### Measurement packaging and optional geometry checks

After analysis, run the following in the repository root to create a deterministic, local archive of per-example numeric shards and their digest receipts.

```bash
(cd exp_qwen4 && PYTHONPATH=src .venv/bin/python analysis/package.py)
```

Compare the ignored output `results/qwen4/cache/qwen4-measurements.tar.gz` with the [committed archive](../results/qwen4/archives/qwen4-measurements.tar.gz) and its [receipt](../results/qwen4/manifests/observations.json). Only numeric measurements and JSON digests are packaged. Extracted shards, activation and axis caches, weights, logs, credentials and raw text remain excluded.

Only on the original workstation, `(cd exp_qwen4 && .venv/bin/python analysis/audit_axes.py)` also checks the private `discovery.npz` and `axes.npz` caches against `workstation_axes` in the audit receipt. Reviewers can reproduce outcome statistics without these files.
