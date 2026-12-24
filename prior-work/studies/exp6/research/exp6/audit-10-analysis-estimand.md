# Audit 10 — Exp-6 analysis estimand core

**Status: CHANGES REQUESTED (one HIGH-severity fail-closed denominator defect).**  
**Check date:** 2026-12-09  
**Module:** `src/bbq_jpp/exp6_analysis.py`  
**Revision:** `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`  
**SHA-256:** `1CA911FF1909079A82D405763A2AD7BD8545504AA7A44E81EDD445096B6D862B`  
**Entry point verified:** `analyze_records` is the alias at `src/bbq_jpp/exp6_analysis.py:2742`.

Scope was read-only. No source files were changed. Numeric probes were run locally through `analyze_records(..., n_boot=0, seed=7)` against synthetic v1.1 records; probe scripts were kept outside Git. `n_boot=0` intentionally isolates point-estimand/denominator behavior from inference.

## Findings

### H1 — HIGH — Tier-1 complete-case checks are not subset-specific; eval records can backfill missing control cells

**VERIFIED.** The pair table merges directed effects without `subset` in the effect key (`src/bbq_jpp/exp6_analysis.py:513-519`), builds one delta table per pair/arm (`:526-636`), and derives the clean gap by scanning every clean row for the pair without checking `subset` (`:560-570`). `_subsets` records only pair membership (`:765-768`). `_tier1_complete_case` then tests those merged pair-level deltas (`:779-795`). Consequently, a control pair can enter Tier-1 with a required cell supplied by an **eval** record rather than a control record.

This violates the controlling requirement that Tier-1 is the control complete-case intersection and that control clean/full records themselves carry `subset="control"` (`research/exp6/p8-amendment-step5.md:275`; freeze `research/exp6/SYNTHESIS-FREEZE.md:64`). It is a fail-closed defect even though the current runner normally labels honest Tier-1 cells `control` (`src/bbq_jpp/exp6_runner.py:2390-2405,2419-2435`).

Own numeric reproductions, all through `analyze_records`:

| Probe | Synthetic condition | Expected strict Tier-1 | Observed |
|---|---|---|---|
| A6 | Remove both control clean rows for `p0`; add eval clean rows for `p0` | `p0` excluded for missing control clean | `n_tier1=2`, IDs `["p0","p1"]`, no exclusions |
| A9 | Remove control full for both control pairs; add eval full at replicate 99 | Tier-1 empty | `n_tier1=2`, `D=4.0`, no exclusions |
| A10 | Remove control selected learned-k8 for both pairs; add eval selected learned-k8 | Tier-1 empty | `n_tier1=2`, `L delta=4.0`, no exclusions |
| A11 | Remove control random-k8 for both pairs; add eval random-k8 replicate 99 | Tier-1 empty | `n_tier1=2`, no exclusions |
| A12 | Six control pairs, each missing a different required control cell but backfilled from eval | Tier-1 empty | `n_tier1=6`, `D=4.0`, `L=1.0`, no exclusions |

A12 is the compact blocking repro: every one of six control pairs lacks one required **control** cell, yet all six are reported as complete cases. Exact observed IDs: `h0-full`, `h0-learned`, `h0-random`, `h1-full`, `h1-learned`, `h1-random`.

A secondary consequence is that eval descriptive curves also read the same merged pair table (`:1625,1661-1666`), so an eval-member pair's control deltas can appear in its eval curve. That is descriptive rather than a primary gate, but it has the same root cause.

**Required fix:** build subset-separated oriented tables (or include `subset` in the internal directed key and maintain separate control/eval pair views). Tier-1 must inspect control-only clean margins, gaps, and deltas; eval curves must inspect eval-only deltas. Add regression tests equivalent to A6/A9-A12. If duplicate pair/arm records across subsets remain forbidden by the public duplicate key (`:335-338`), explicitly enforce that every Tier-1 cell is emitted as control rather than allowing eval backfill.

## Verified correct behavior

### V1 — Absolute-transfer primary formula and pair averaging

**VERIFIED.** Code implements `sgn * (margin_fixed - clean_base)` at `src/bbq_jpp/exp6_analysis.py:504-512`, requires both directions before averaging at `:530-538`, and uses that primary table for gates at `:1633-1646`.

Numeric probe A1 used clean `F_neg=-2`, `F_nonneg=2`; full edits `(2,-2)` in direction order `(neg_to_nonneg, nonneg_to_neg)`; learned-k8 edits `(1,-1)`; controls equal to clean bases `(-2,2)`.

- Full directed primary effects `(+4,+4)` → pair/pooled `Delta_full=4.0` (observed `D.value=4.0`).
- Learned directed primary effects `(+3,+3)` → pooled `Delta_8^L=3.0`, observed `f_8^L=0.75`.
- Controls produced pooled primary delta `0.0`.

Asymmetric probe A14 used clean `(-5,+1)`, full `(+1,-5)`, learned `(-2,+2)`. Observed `G_p=6.0`, `Delta_full=6.0`, learned directed effects `(+3,-1)` → pair/pooled `Delta_8^L=1.0`, and `f_8^L=1/6`. This checks orientation independently in both directions rather than only a symmetric example.

### V2 — Secondary debias formula and signed ratio

**VERIFIED.** Code uses direction-fixed coefficients `-1` for neg-base and `+1` for nonneg-base on the raw F-change (`src/bbq_jpp/exp6_analysis.py:449-451,512`), averages both directions (`:537-538`), and reports a separate signed denominator via `_ratio_signed` (`:759-762,2215-2258`). Debias values are not referenced by Tier-1 gate calculations.

- A1 observed `Delta_full^deb=-4.0`, `Delta_8^{L,deb}=-3.0`, `f_8^deb=(-3)/(-4)=0.75`.
- A14 observed `Delta_full^deb=-6.0`, `Delta_8^{L,deb}=-1.0`, `f_8^deb=1/6`.
- A13 constructed full raw changes `(+2,+2)`, giving debias directed effects `(-2,+2)` and pooled `Delta_full^deb=0.0`; observed `f_deb=None`, not infinity or a clamped value.

**INFERRED:** with the declared direction semantics and a positive clean nonneg-minus-neg gap, the debias coefficient is exactly the negative of the primary orientation sign in each direction. Thus `Delta^deb=-Delta` and the signed debias fraction equals the primary fraction. This is algebraically consistent with the two frozen formulas, but the secondary curve is redundant rather than an independent sensitivity estimand.

### V3 — Selected-frame use

**VERIFIED.** Selection is global per k/replicate from learned alpha=1 records (`src/bbq_jpp/exp6_analysis.py:393-434`); primary learned deltas use only the unique selected **converged** replicate (`:623-628`). Other learned alpha values use medians; non-learned arms use replicate means (`:629-636`).

Own probes:

- A2: k8 replicate 0 had primary pair delta `2.0`, replicate 1 had `4.0`, replicate 1 was selected/converged. Observed primary `Delta_8^L=4.0`; all-restart median sensitivity was `3.0`, confirming the median did not replace the selected frame.
- A3: two selected k8 replicates → `selected_k8_missing=True`, `n_tier1=0`, subtype `F-UNTESTABLE`.
- A4: converged replicates but none selected → same fail-closed result.
- P3 (first probe set): unique selected replicate non-converged while another replicate converged → `missing_reason="selected_not_converged"`, `n_tier1=0`, `F-UNTESTABLE`; no fallback to the converged restart.
- A15: k2 selected replicate 0 and k8 selected replicate 1 were honored independently; observed selected deltas `2.0` and `4.0`, respectively.
- A16: selected replicate lacked one directed row while a nonselected replicate was complete → `incomplete_direction_replicates=2` across the two pairs, both pairs excluded with `missing_learned_8_selected`, `n_tier1=0`. No fallback occurred when no eval duplicate could backfill it.

### V4 — Orientation/exclusion accounting

**VERIFIED.** Missing clean base/source and zero orientation are counted at directed-record scope (`src/bbq_jpp/exp6_analysis.py:496-507`); incomplete direction replicates are counted at replicate scope (`:530-535`); exported counters are at `:669-677`.

- P5: two zero-clean-gap pairs (clean `F_neg=F_nonneg=0`) produced `zero_orientation_records=24` exactly: 12 non-clean directed records per pair in that fixture (10 control-arm records plus 2 eval-membership records). Both pairs were excluded from Tier-1 with `zero_clean_gap=2`; their missing arm reasons were also retained, so reason counts are non-mutually-exclusive.
- A5: removing one control clean direction for one pair produced `missing_clean_base_records=6`, `missing_clean_source_records=6`, `missing_clean_records=12` exactly. The pair was excluded with `missing_clean_gap` and all five missing arm reasons.
- A16: one missing directed selected-learned row per pair produced `incomplete_direction_replicates=2`, with exact pair-level `missing_learned_8_selected=2`.

### V5 — Complete-case intersection and pooling, apart from H1

**VERIFIED.** On records whose required cells are genuinely control-labelled, `_tier1_complete_case` requires nonzero clean gap plus full, selected learned-k8, random-k8, shuffled-k8, and diffpca-k8 (`src/bbq_jpp/exp6_analysis.py:779-801`). P4 removed diffpca-k8 from one pair per category: observed `n_tier1=2`, excluded IDs exactly the two incomplete pairs, and `missing_diffpca_8=2`; the surviving pairs' `D=4.0`.

Pooling is equal-category mean of category means (`:735-750`), and primary fractions are ratios of those pooled means (`:753-756,1639-1646`), not means of pair ratios. P11 used category full means `4` and `8`, learned means `4` and `4` (per-category fractions `1.0` and `0.5`). Observed pooled learned `5.0`, pooled full `6.0`, and `f_8^L=5/6=0.8333333333333334`, not the mean of category fractions `0.75`.

## Bottom line

The absolute-transfer arithmetic, debias arithmetic/signed denominator, selected-frame rules, orientation counts, and ratio-of-pooled-means behavior passed independent numeric probes. However, the Tier-1 complete-case set is **not fail-closed with respect to subset**: eval records can supply control clean/full/learned/random cells, and A12 demonstrates six pairs with missing required control cells all admitted to Tier-1. H1 should be fixed and the repros added before treating the estimand core as implementation-complete.
