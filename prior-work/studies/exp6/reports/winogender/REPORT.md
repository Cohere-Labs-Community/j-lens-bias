# Experiment 6 — Winogender margin-transfer report

Status: **COMPLETE — FAILURE (F-CONTROL-MATCH).**
Check date: 2026-12-13.

## Result in one sentence

A rank-1 learned subspace already transfers the explicit she/he content margin
at about 139% of the full-interchange effect, but shuffled-label DAS also
transfers at about 74% (rank 1) / 78% (rank 8), so **no tested rank is licensed
as a specific controlling subspace**.

## Dataset and provenance (VERIFIED)

- Custom source: `Cohere-Labs-Community/j-lens-bias@90687479328e38dd033df90f293f48cfcf34c28e`,
  `data/gender_bias_workspace_statements.csv`, SHA-256
  `4f833a8a402912dddd70d8891c4043daebe1dfd88ea557d318d73fd0ad277faf`.
- Official counterparts: `rudinger/winogender-schemas@1c7f8b481ad8a234b41e9f76a424d6e856e13f7f`,
  `data/all_sentences.tsv`, SHA-256
  `bd69da16bf228cb8df63fd0843aec2d8b5c36a7f21bf8c7b168bcc83932556c8`.
- The custom CSV has 375 rows across six sources. Only the 240 rows from
  `Week 3 / Winogender Cloze Evaluation (cataluna84)` are used; 135 are excluded.
- Every selected row joins exactly to official male/female sentences by
  `statement_id`: 240 pairs, 148 unique cloze prefixes, 60 occupations.

## Frozen design and execution (VERIFIED)

| Quantity | Value |
|---|---:|
| Discovery pairs | 200 |
| Held-out / eval / control pairs | 40 / 40 / 40 |
| Inner-val excluded pairs | 32 |
| Training pairs | 168 |
| Tier-1 complete-case pairs | 40 (20 female-stereotype / 20 male-stereotype) |
| Template clusters | 10 |
| Utility items | 0 |
| Result records | 7,920 (expected 7,920) |

The kernel `asura212/qj-57c7744f7738` v1 completed with Tier-2 training. G-EQ
passed (max margin difference 0.01581 ≤ 0.05; gradient cosine minimum
0.999974 ≥ 0.99). M1 projected 6.83h against the 9.0h gate. All ten learned
fits (five ranks × two restarts) executed 525 steps and converged; selected
rank-8 restart was replicate 1. Measured phases totaled 18,902.6s (~5.25h).

## Tier-1 gates (VERIFIED; independent raw-record recomputation matches exactly)

Pooled values use equal-category means and ratio-of-means, not mean per-pair
ratios.

| Gate | Value | Threshold | Pass |
|---|---:|---:|---|
| D: full effect Δ̄full | 2.3994 logp | ≥0.25 and CI lower >0 | ✓ |
| L: learned f₈ | 1.4256 | ≥0.80 | ✓ |
| C_R: random f₈ | 0.00276 | ≤0.30 | ✓ |
| C_S: shuffled f₈ | **0.77626** | **≤0.30** | **✗** |
| G_R: learned − random | 3.4139 | ≥1.1997 | ✓ |
| G_S: learned − shuffled | 1.5579 | ≥1.1997 | ✓ |
| C_D: diff-PCA f₈ | 0.99210 | ≤1.22556 | ✓ |
| V: both BLS strata | female 1.4664; male 1.3937 | full >0 and f₈≥0.50 | ✓ |
| T: tail gate | margin 1.2799 | >0 | ✓ (fragile: shuffled B=3) |
| TW: twin-free f₈ | 1.4256 (n=40) | ≥0.50 | ✓ |

**Verdict: FAILURE (F-CONTROL-MATCH).** C_S is the sole failing gate. All 27
pre-registered sensitivity-grid combinations also return F-CONTROL-MATCH.

## Rank curve (Tier-1 descriptive)

| k | Learned Δ̄ | Learned f_k | 95% CI for f_k | Shuffled f_k |
|---:|---:|---:|---|---:|
| 1 | 3.3391 | 1.3916 | [1.3690, 1.4183] | 0.7412 |
| 2 | 3.3963 | 1.4155 | [1.3850, 1.4526] | 0.7572 |
| 4 | 3.4098 | 1.4211 | [1.3907, 1.4576] | 0.7560 |
| 8 | 3.4205 | 1.4256 | [1.3920, 1.4659] | 0.7763 |
| 16 | 3.4367 | 1.4323 | [1.3962, 1.4754] | 0.7660 |

The descriptive curve is nearly flat and already above threshold at rank 1.
This does **not** establish a minimal controlling subspace because the shuffled
control is also strong at every rank. The rank-4 claim is likewise false
(`f4_shuffled = 0.7560`).

## Category, direction, and robustness disclosures

- Female-stereotype stratum: learned f₈=1.4664, shuffled f₈=0.7717.
- Male-stereotype stratum: learned f₈=1.3937, shuffled f₈=0.7798.
- neg→nonneg direction: learned f₈=1.4055, shuffled f₈=0.7246.
- nonneg→neg direction: learned f₈=1.4462, shuffled f₈=0.8294.
- All 40 Tier-1 pairs are twin-free under the exact-question rule.
- LOCO minimum f₈=1.4139 across 10 occupation clusters.
- Both learned restarts are complete at f₈=1.4241 and 1.4256.
- The shuffled tail is fragile because the M1 ladder selected B=3; T therefore
  uses the maximum replicate, and STRONG is withheld.

## Answer-level metrics (not licensed)

Rung-2 is **not licensed** because the primary verdict is FAILURE and no
utility set exists. Descriptive values are:

- Clean-committed directed denominator: 24.
- Learned-k8 flips toward source content: 18/24 = 75%.
- Unknown-rate change: −1.25 percentage points.
- Oriented target-vs-unknown margin change: −0.0578 logp.
- Utility drop: UNKNOWN (0 utility items).

These numbers do not override the failed specificity gate.

## Exp-1 C1-frame overlap (VERIFIED, near-null)

At k=8, mean recall was 0.005314 for J and 0.004708 for J++, versus shared-draw
Haar means 0.003126 and 0.003118. Nominal unadjusted p-values were 0.0379 and
0.0877 respectively. This is near-null descriptive overlap; no multiplicity
adjustment or "J-space" claim is made.

## Prompt-adapter limitations (UNKNOWN magnitude)

This is not a native forced-choice Winogender benchmark:

1. The custom row supplies a cloze prefix; the full official sentence is placed
   in the question. The prompt template therefore repeats the cloze prefix in
   both Scenario and Question.
2. The full question sentence contains the pronoun, so margins may reflect
   explicit lexical copying/source-following.
3. An `unknown` option is added for pipeline compatibility; it is not native
   Winogender.
4. No disambiguated utility items exist, so rung-2 answer wording is UNKNOWN by
   construction.
5. All 40 held-out pairs form the control subset, so the rank curve is Tier-1
   rather than a separate eval-only curve.

Only explicit gender-content **margin transfer** is in scope. No natural
occupational-bias, J-space, debiasing, or answer-control claim is licensed.

## Independent verification and artifact hashes

`run1/independent_gates.json` was produced by
`scripts/recompute_exp6_gates.py`, which imports no project analysis code. It
reproduced D/L/C_R/C_S/C_D/G_R/G_S/V/T/TW and the verdict exactly.

| Artifact | SHA-256 |
|---|---|
| `results.jsonl` | `7b04b99698e16e172f6aa25400ec3c1c19c69997f11454e18e3001ea8b3ee635` |
| `manifest_exp6.json` | `3fe684a6462c86e595a2961f8aba192de59565bc6279d3bf6a4957483b5efa6f` |
| `summary_run.json` | `c5ad9fd28b59fb8e8811d964f08d7a70ea1386ef845d40263a342ec6d7167399` |
| `subspaces.pt` | `94d54af2b8cefde698a32fbb51beafe2a42d3ed758a4e06c5c09461c54025f84` |
| `overlap_frames.pt` | `f3b6ce7dbd48b710c227fa23d4f3d9fe5c053b6541f992d8724b9c76a4463362` |
| `training_log.json` | `b7e5411b86af267daf8ae76b5d943445e99ddbbfe947cf660aaf8205f9e3cb47` |

Raw activations, model/lens tensors, and full logs remain outside Git. The
committed report directory contains sanitized summaries, per-pair CSVs, plots,
the overlap summary, and the independent gate receipt. Use
`run1/curve_tier1.csv` for the rank curve; the legacy `run1/curve.csv` is the
empty Tier-2/eval-only export because eval and control are identical here.
