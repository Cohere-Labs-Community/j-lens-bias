# Rank-512 follow-up on held-out occupation prompts

[Prospective protocol](PROTOCOL.md) · [Frozen design](../../results/qwen4/rank512/manifests/protocol.json)

Read the [prospective protocol](PROTOCOL.md) before interpreting effects. This tests the rank-512 signal with new occupational titles and sentence frames. It keeps the original model, discovery sample, layer pair and R-out maps fixed. The original rank-256 [report](../../docs/experiments/qwen4-r-lens/RESULTS.md) is separate.

## What changed

[The crosswalk](jobs.tsv) records a singular job label, percent women and the corresponding source category from [2024 BLS Table 11](https://www.bls.gov/cps/data/aa2024/cpsaat11.htm). Percentages describe categories, including broader groups for some titles. The curated extremes (at most 40% or at least 60%) give 32 titles on each side, matched by whitespace word count. [All 12 frames](frames.txt) are new. [Preparation](design.py) verifies overlap after case and punctuation normalization, structural balance, the parent input hashes and exact prompt order.

For each primary layer, [the CPU builder](axes.py) checks the original rank-512 axes and projects 100 Gaussian and 100 shuffled directions into both spaces. The sign shuffles operate on 30 lexical pairs. [The runner](runner.py) applies unit-vector edits, writes a digest of every clean batch and compares those digests before each control block. Observed and WikiText units have 15 conditions. Each of five control blocks has 320 conditions for all 768 occupation prompts. Candidate columns are she, he. WikiText has no candidate columns. Other columns are forward KL, candidate mass, intended and realized displacement, in the [original order](../README.md).

## CPU analysis

Start in the repository root. Reconstruct the original data metadata with the analysis environment. The prepared original prompts are required to check separation and reconstruct the WikiText inputs. The working mirror in `results/qwen4/rank512/raw` holds 24 observed units, 20 WikiText units, 120 control units and 44 reference digests when complete.

```bash
cd exp_qwen4
uv sync --locked --only-group analysis
export PYTHONPATH=src OPENBLAS_NUM_THREADS=4
.venv/bin/python src/prepare.py
.venv/bin/python -m pytest -q tests/test_rank512.py
.venv/bin/python followup512/analyze.py
```

Add `--wiki` when all collateral units are available. Add `--full` for the final comparison. It requires the completion receipt, both dose checks, and all five control blocks. The analysis checks SHA-256 and dimensions before evaluating any contrasts. It refuses to overwrite a differing published table. The individual effect intervals use percentiles 2.5 and 97.5. Contrast intervals use 1.25 and 98.75. The interaction uses the ordinary paired 95% interval. All use 10,000 draws with the same job multiplicities within each draw. The separate [bundle script](bundle.py) runs the full checks before packaging numeric arrays and receipts only.

## Execution and recovery

The inference workspace is `~/j-lens-tpu/r512-v1`, separate from `~/j-lens-tpu/research`. It references the existing environment, parent manifests and original discovery caches. Use only the existing VM and check it for competing work before a launch. No new allocation is required.

Run `exp_qwen4/followup512/cloud.sh status` from the repository root to inspect the lock and logs. The original sequence was `deploy`, `axes`, `runner` and `run`. A frozen runner cannot be redeployed. Never start a duplicate. To recover after an interruption, use `sync`, check that the lock is idle and verify the recorded protocol, code, axes and prior units before using `run` again. Only incomplete units will be recomputed. The original 48-hour study budget includes the preceding run. The follow-up enforces a wall-time limit below 43 hours.

One workstation process runs `exp_qwen4/followup512/cloud.sh watch` for periodic synchronization. The single W&B writer is `tracking/.venv/bin/python tracking/rank512.py` using the root .env on the workstation. Both can restart independently after a disconnection. Keep logs, SDK state, raw files, model assets, credentials and private discovery caches out of Git.
