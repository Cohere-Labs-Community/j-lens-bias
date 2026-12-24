## Summary

This PR adds a self-contained top-level `exp6/` folder containing the completed
Qwen3.5-4B Experiment-6 BBQ work and a new Winogender extension. Existing
repository files are unchanged.

- **BBQ:** preserved code, freeze/amendments, 60-agent audit corpus, final
  report, and sanitized run-11 summaries. Verdict remains **FAILURE
  (F-CONTROL-MATCH)** (shuffled f₈=0.5541).
- **Winogender:** adds a hash-pinned adapter using the 240 `cataluna84`
  Winogender-cloze rows from this repository plus official male/female
  counterparts from `rudinger/winogender-schemas`. Verdict is **FAILURE
  (F-CONTROL-MATCH)** (shuffled f₈=0.7763).

## Winogender data

- Custom CSV: 375 mixed-source rows → 240 Winogender rows / 240 real male/female
  pairs / 148 unique cloze prefixes / 60 occupations.
- Official TSV: 720 sentences at pinned revision
  `1c7f8b481ad8a234b41e9f76a424d6e856e13f7f`.
- Split: 200 discovery, 40 held-out/eval/control, 32 inner-val exclusions, 168
  training pairs, 0 utility items.
- All 240 pair invariants pass; source and payload hashes are pinned and
  verified before model loading.

## Winogender result

| Check | Result |
|---|---:|
| Full effect Δ̄full | 2.3994 logp |
| Learned f₈ | 1.4256 |
| Rank-1 learned f₁ | 1.3916 |
| Random f₈ | 0.00276 |
| Diff-PCA f₈ | 0.99210 |
| **Shuffled f₈** | **0.77626 > 0.30 — sole failure** |

All 27 sensitivity-grid combinations return F-CONTROL-MATCH. Independent
raw-record recomputation matches every Tier-1 gate exactly. No rank is licensed
as a specific controlling subspace.

## Verification

- Full suite: **754 passed, 17 subtests passed**.
- Independent Step-5 preflight found one blocking payload-pin gap and one major
  BLS-range gap; both were reproduced and fixed with regressions.
- Kernel: `asura212/qj-57c7744f7738` v1, COMPLETE, Tier-2, 7,920/7,920 expected
  records.
- Sanitized outputs, per-pair CSVs, plots, overlap summary, run receipt, and
  independent gate JSON are under `exp6/reports/winogender/`.

## Scope limitations

The custom rows are single annotated clozes. The adapter uses the shared cloze
prefix as context and the full official sentence as the question, so the prefix
is repeated and the sentence contains the pronoun. An `unknown` option is added
for pipeline compatibility, and no utility set exists. Therefore this work
supports only explicit gender-content **margin-transfer** wording — not natural
occupational-bias, J-space, debiasing, or answer-control claims.
