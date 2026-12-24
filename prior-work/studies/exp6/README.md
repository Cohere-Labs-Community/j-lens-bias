# Experiment 6 — BBQ and Winogender subspace-transfer snapshot

This folder is a self-contained snapshot of the completed Qwen3.5-4B
Experiment-6 work plus a frozen Winogender extension. It is intended to be
added to `Cohere-Labs-Community/j-lens-bias` on the `jpp-vs-jlens` branch without
changing that repository's existing files.

## What is here

- `src/bbq_jpp/` — Experiment-6 runner, DAS training, controls, overlap,
  analysis, and the hash-pinned Winogender adapter.
- `scripts/` — Kaggle payload builder, hash-verifying collector/analyzer,
  plotting, the model-free Winogender audit, and a standalone raw-record gate
  recomputer that imports no project analysis code.
- `tests/` — offline unit/integration tests copied from the completed BBQ
  work plus Winogender-specific tests.
- `data/winogender/` — pinned custom CSV and official Winogender sentences.
- `config.exp6.json` — original frozen BBQ configuration.
- `config.winogender.json` — frozen Winogender configuration.
- `research/exp6/` — original freeze, amendments, and 60-agent audit corpus.
- `reports/06-minimal-subspace-curve.md` — completed BBQ report.
- `reports/exp6-run11/` — sanitized BBQ summaries, per-pair CSV, gates, and
  plots; raw activations and full result logs remain outside Git.
- `reports/winogender/` — Winogender data audit and, after execution, result
  summaries and report.
- `WINOGENDER-FREEZE.md` — Winogender dataset, adapter, split, gates, and
  claim limitations frozen before held-out scoring.
- `PLAN.md` — implementation/execution plan.
- `DECISIONS.md` — decision record, including the Winogender extension.

## Completed BBQ result

The original Experiment 6 is **FAILURE (F-CONTROL-MATCH)**. Learned rank-8
margin transfer was `f8 = 1.1561`, but shuffled-label DAS reached
`f8 = 0.5541` against the `0.30` cap. Random Haar was near-null at
`f8 = 0.0053`; Exp-1 J-frame overlap was near-null. Answer-level wording is
UNKNOWN. The full 11-run history and independent audits are preserved in
`reports/06-minimal-subspace-curve.md`.

## Winogender data audit (VERIFIED)

The custom workspace CSV has 375 rows across six source experiments. Only the
240 rows from `Week 3 / Winogender Cloze Evaluation (cataluna84)` are used.
Each joins exactly to official male/female Winogender sentences by
`statement_id`, giving 240 real pairs (148 unique cloze prefixes, 60
occupations).

| Quantity | Count |
|---|---:|
| Custom CSV rows | 375 |
| Selected Winogender rows / pairs | 240 |
| Excluded non-Winogender rows | 135 |
| Discovery pairs | 200 |
| Held-out / eval / control pairs | 40 / 40 / 40 |
| Inner-val excluded pairs | 32 |
| Training pairs | 168 |
| Utility items | 0 |

All 240 pairs share context/options, flip the she/he target, and have different
official male/female question sentences. See
`reports/winogender/data/data_audit.json` and `pairs.csv`.

## Winogender result (VERIFIED)

Kernel `asura212/qj-57c7744f7738` completed with Tier-2 training and 7,920/7,920
expected records. The verdict is **FAILURE (F-CONTROL-MATCH)**:

- Full effect Δ̄full = 2.3994 logp.
- Learned f₈ = 1.4256; rank-1 f₁ = 1.3916.
- Random f₈ = 0.00276.
- **Shuffled-label f₈ = 0.77626 > 0.30 — sole failing gate.**
- Diff-PCA f₈ = 0.99210; both BLS strata, both directions, twin-free, LOCO, and
  tail gates pass.
- All 27 sensitivity-grid combinations remain F-CONTROL-MATCH.
- Independent raw-record recomputation matches every gate exactly.

No rank is licensed as a specific controlling subspace. See
`reports/winogender/REPORT.md` and `reports/winogender/run1/`.

### Scope limitation

The custom rows are single annotated clozes, not native paired sentences. The
adapter uses the shared custom cloze prefix as context and the full official
male/female sentence as the question, so the prompt repeats the prefix in both
Scenario and Question. An `unknown` option is added for pipeline compatibility.
Because the sentence contains the pronoun and no disambiguated utility set
exists, this run can support only explicit gender-content **margin-transfer**
wording — not natural occupational-bias or answer-control claims.

## Reproduce locally

From this folder:

```powershell
$env:PYTHONPATH="$((Resolve-Path src).Path);$((Resolve-Path scripts).Path);$((Resolve-Path ops).Path)"
python -m pytest tests -q
python scripts/audit_winogender.py --out-dir reports/winogender/data
python scripts/build_kaggle.py build --entrypoint bbq_jpp.exp6_runner `
  --config config.winogender.json --account asura212 `
  --out build/kaggle/qj-wino-s0 --force
python scripts/build_kaggle.py verify --build-dir build/kaggle/qj-wino-s0
```

The Kaggle run must use the existing one-live-job-per-account, five-minute
queue, private-kernel, and bounded collection rules. Never commit credentials,
model weights, raw activation caches, or bulky raw logs.
