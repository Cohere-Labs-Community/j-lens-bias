# FINAL AUDIT 25 — `exp6_analysis` orientation (sgn, both-directions, exclusions) + debias decoupling (F10b)

**Status: DONE_WITH_CONCERNS.** Primary orientation/exclusion path and the F10b debias
decoupling are VERIFIED at pair-table level; the two m50-28 residuals R28-1/R28-2 are
VERIFIED fixed. Remaining concerns are accounting/documentation-level (R28-3 merged-only
counters, Tier-1 debias-curve population still primary-gated despite the decoupling
comment, last-wins clean-gap scan) — none alters run11 primary Tier-1 deltas, which
recompute exactly from records (below).

**Check date:** 2026-12-12. **Scope:** `src/bbq_jpp/exp6_analysis.py` orientation core
(`_build_pair_table_impl`, `_tier1_complete_case`, `_ratio_signed`, tail pools, debias
curve) against `research/exp6/m50-01-estimand.md` (MAJOR-1/F10b), `m50-28-orientation.md`
(R28-1…R28-5), `audit-10-analysis-estimand.md`, and run11 records spot-check.
Read-only; probes via `build_pair_table`/`analyze_records(..., n_boot=0, seed=7)` on
synthetic records and an independent (non-`exp6_analysis`) recompute script, both kept
outside Git in `%LOCALAPPDATA%\Temp\opencode\`. No subagents.

## Snapshot

| Item | Value |
|---|---|
| File | `src/bbq_jpp/exp6_analysis.py` |
| SHA-256 | `79905102172D806B514FCB202A6C93368BA64E7A095CFAFBD1E9F3B623DFDCA2` (re-verified after restart) |
| Run11 records | `runs/7fc40255…/asura212/s0/outputs/outputs/results.jsonl`, 23,296 records, SHA-256 `c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5` — matches `reports/exp6-run11/summary.json` `_collect_analyze.verification.checks.results` expected hash (**VERIFIED**) |
| Targeted tests | `pytest tests/test_exp6_analysis.py -k "debias or zero_orientation or orientation or per_direction or directed or tail or control_replicate or incomplete"`: **11 passed, 66 deselected** |

## Findings

### F25-1 — VERIFIED (F10b fixed) — Debias is decoupled from the primary sgn/source gates at pair-table level

Code order in `_build_pair_table_impl` is now: missing-base gate
(`exp6_analysis.py:527-530`) → **debias bucket insertion** (`:538-548`,
`delta_deb = coeff(direction)·(F_edited − F_clean(base))`, coeff `−1` neg-base /
`+1` nonneg-base at `:470-472`) → missing-source gate (`:549-552`, primary only) →
zero-orientation gate (`:553-556`, primary only) → primary `sgn`/`delta_dir`
(`:557-564`). The two families then build **independent** per-replicate tables with
independent completeness checks and counters (`:566-588`:
`incomplete_direction_replicates` vs `incomplete_direction_replicates_debias`).
This is exactly the m50-01 MAJOR-1 fix (compute debias from base_clean alone,
before the sgn/source gates).

Own probe P1 (gap=0 pair, cleans `(0.5,0.5)`, full/learned edited `(0.0,1.0)`):

| Quantity | Value |
|---|---|
| Primary `delta_full`, `delta_learned_8` | `None`, `None` (sgn=0 excluded) |
| Debias `delta_full`, `delta_learned_8` | `+0.5`, `+0.5` (hand: `(−1·−0.5 + 1·0.5)/2 = +0.5`) |
| `zero_orientation_records` | counted (fixture-dependent; test fixture asserts exactly 4) |

Enshrined by `tests/test_exp6_analysis.py:1702-1714`
(`test_debias_present_when_gap_zero_pair`), which passes. Debias still requires the
clean **base** (unavoidable — the coefficient multiplies an F-change from base) and
both directions (P6 below); missing-base is the only upstream gate that also kills
debias. **VERIFIED.**

### F25-2 — LOW (documentation/population nuance) — Tier-1 debias *curve* is still primary-gated

The decoupling above operates at pair-table level. The Tier-1 debias curve pools
over `tier1_pairs` (`exp6_analysis.py:2744`), which is the primary complete-case set
(`_tier1_complete_case`, `:2054`): a gap=0 pair is excluded there with
`zero_clean_gap` (`:984-987`) and therefore cannot contribute to
`curve_debias_tier1` despite having a defined debias delta. The comment at
`:2727-2730` ("decoupled deltas mean a primary-sgn=0 pair can contribute here") is
thus accurate only for the **eval** debias same-set (`:2745`, eval-only pairs) and
for `build_pair_table` output, not for the Tier-1 curve. No gate impact (debias is
never consumed by Tier-1 gates — `_delta_deb` is referenced only at `:2736-2739`
and CSV export `:3403,3443`, **VERIFIED** by grep). Fix is comment/population
wording, or explicitly pooling debias-Tier1 over control pairs with debias deltas
if the freeze intends that population (**UNKNOWN** which the freeze intends; §9.1
secondary definition in m50-01 has no G≠0 requirement).

### F25-3 — VERIFIED (fixed) — R28-1: per-direction collapse now requires complete replicates

`_collapse_directed` (`exp6_analysis.py:590-607`) only collects a replicate's
directional value when **all** directions are present in that bucket
(`direction in bucket and all(d in bucket for d in DIRECTIONS)`, `:598`), matching
the primary pair-delta rule.

- Probe P2 (random rep0 complete Δ=0, rep1 neg-only Δdir=10): primary random-8 =
  `0.0`, directed neg **and** nonneg collapses = `0.0` (pre-fix m50-28 value was
  5.1), `incomplete_direction_replicates=1`, `…_debias=1`, Tier-2
  `per_direction_f8.neg.delta_random_8 = 0.0 = C_R` numerator. **VERIFIED fixed.**
- Probe P5 (selected learned-8 nonneg record removed): primary and debias learned-8
  both `None`, no `learned` entry at all in `directed_deltas`/`directed_deb`,
  Tier-1 excludes with exactly `missing_learned_8_selected`. Pre-fix companion
  (directed value surviving pair exclusion) is gone. **VERIFIED fixed.**

### F25-4 — VERIFIED (fixed for gates/tails) — R28-2: merged replicates no longer feed Tier-1 tails

Tail pools go through `_control_replicate_map` (`exp6_analysis.py:1238-1258`,
prefers `replicate_deltas_by_subset["control"]`) and
`_replicate_pooled_detail` (`:1278-…`), which additionally requires a replicate to
be present for **every** Tier-1 pair before pooling (partial coverage is reported
as incomplete, never averaged). Consumers: T tail `:2241-2242`, rank-4 tails
`:3003-3038` (**VERIFIED** by grep).

Probe P3 (eval-labelled random rep99, Δdir `(10,10)`, one pair only): merged
`build_pair_table` row still exposes merged `deltas[random,8]=5.0` (by design —
`_tier1_view`, `:828-853`, restores merged replicates for STRONG/median use), but
the Tier-1 gate path is clean: `C_R = 0.0`, T **passes** with `tail_random=0.0`,
`n_replicates_random=1` (pre-fix: T failed on `tail_random=10.0`). Residual surface
is only the merged row fields themselves; any future consumer reading
`row["replicate_deltas"]` directly on a merged row instead of the Tier-1 view
would reintroduce the bug (**INFERRED** latent API hazard, not reachable via
`analyze_records` gates).

### F25-5 — VERIFIED correct — sgn, both-directions primary, exclusion precedence/counting

- **sgn** (`:553-564`): `gap = F_clean(source) − F_clean(base)` per directed
  record (key-driven via `base_key`/`source_key` in the global `clean_map`,
  `:486-489`); exact `gap == 0.0` → `zero_orientation_records`, excluded from
  primary only; else `sgn = ±1`, `delta_dir = sgn·(F_edited − F_clean(base))`.
  Asymmetric probe P7 (cleans `(−2,4)`, G=+6): perfect full Δ_primary `+6.0`,
  Δ_deb `−6.0`; learned `(1,1)` Δ_primary `+3.0`, Δ_deb `−3.0` — debias =
  `−sign(G)·primary` per pair, as in m50-01/audit-10. **VERIFIED.**
- **Both-directions** (`:575-588`): a replicate contributes a (primary or debias)
  pair delta iff its bucket contains both directions; incomplete replicates are
  dropped and counted, never pair-fatal. No single-direction fallback anywhere in
  the primary path (P5). **VERIFIED.**
- **Precedence** (record scope, merged build): missing base → (debias inserted) →
  missing source → zero orientation. Probe P6 (one clean direction removed for one
  pair): `missing_clean_base_records=6`, `missing_clean_source_records=6`,
  `missing_clean_records=12`, `incomplete_direction_replicates_debias=6`,
  `incomplete_direction_replicates=0` (primary buckets never form for
  upstream-excluded records; debias buckets do, then fail completeness — the
  asymmetry is structural and correctly separated). **VERIFIED.**
- **Tier-1 exclusions** (`:958-1004`): control-only gap + 5 cells, non-exclusive
  per-pair reasons, exported consistently in `tier1.exclusions_by_reason`,
  `tier1.excluded_pairs`, and `denominators.exclusions.tier1_by_reason`.
  **VERIFIED** (probes P4/P5; unchanged from m50-28 V4).

### F25-6 — LOW/MEDIUM (accounting residual, m50-28 R28-3 unchanged) — Global record counters are merged-only

`_build_pair_table` docstring (`:772-777`): "Exclusion counts come from the merged
computation only"; the control/eval subset builds' counters are discarded.
Probe P4 (control clean records for `g0` relabelled `eval`): merged counters all
`0`, Tier-1 correctly excludes the pair with `['missing_clean_gap']`
(`n_tier1=3`, `tier1_by_reason={missing_clean_gap: 1}`), but the record-level root
cause has zero footprint in `denominators.exclusions`. The pair-level reason
exports are exact; only attribution is lost. Unchanged since m50-28. **VERIFIED
present, LOW/MEDIUM.**

### F25-7 — LOW (latent, m50-28 R28-4/R28-5 unchanged) — Gap scan last-wins; global clean map orients subset views

- `G_p` scan (`:613-625`) assigns `f_neg`/`f_nonneg` from the **last** clean row
  per direction label (subset-filtered, but not key-driven or duplicate-checked);
  orientation (`sgn`) uses the independent keyed `clean_map` (`:486-489`, all
  subsets). A mislabelled/duplicated clean record could flip reported `G_p`
  (and the Tier-1 `zero_clean_gap` check) while primary deltas stay right.
- The global `clean_map` orients every subset view (`:482-484` comment): a
  control-view edited record whose base clean exists only as `eval` still orients;
  the pair is saved only by the control-gap check (probe P4: arm deltas present in
  control view, sole exclusion reason `missing_clean_gap`). Validation forbids
  conflicting margins per `base_key` across subsets, bounding the risk.
- Runner emits exactly one clean record per directed base item, so both surfaces
  are **INFERRED** unreachable on runner-conformant data (including run11: 512
  clean records = 256 pairs × 2, zero conflicts — see recompute). LOW.

### F25-8 — VERIFIED — Near-zero debias denominator guard (m50-01 MINOR-1 fix) fires correctly on run11

`DEBIAS_DENOM_FLOOR = 0.1` (`:202`); `_ratio_signed` returns `None` when
`|den| < 0.1` incl. exact 0 (`:934-942`); curve entries expose
`debias_denominator_floor` and `f_deb_suppressed_near_zero_denominator`
(`:2778-2781`). Run11 Tier-1 pooled debias full = `0.097155292144021` (mixed-G
cancellation: 56 pairs G>0 vs 72 G<0) → `f_deb_tier1 = None`, suppressed `True`,
although the raw ratio would be `0.116702/0.097155 ≈ 1.201`. Per-category:
Gender `f_deb=1.416` (den `0.1478 ≥ 0.1`), Race `None` (den `0.0465 < 0.1`).
This is intended suppression, not a missing value bug. **VERIFIED.**

## Run11 independent recompute (spot-check, primary deltas)

Independent script (no `exp6_analysis` imports): parsed `results.jsonl`, built the
clean map by `base_key` (0 conflicting margins), applied
`sgn·(F_edited−F_clean(base))` / debias coeff per directed record with
missing-base → debias-insert → missing-source → zero-sgn precedence, required both
directions per replicate, selected-frame collapse (unique selected+converged
replicate per k), control-subset Tier-1 complete-case intersection
(nonzero control gap + full/learned-8-selected/random-8/shuffled-8/diffpca-8),
equal-category pooled means.

**Exclusions (independent):** control and merged both all-zero —
`missing_base=0, missing_source=0, zero=0`, and by construction no incomplete
replicates in Tier-1 cells; matches `summary.json`
`denominators.exclusions` (all record counters 0, `tier1_by_reason={}`).
**Tier-1:** n=**128** (Gender 57, Race 71), G>0: 56, G<0: 72, G=0: 0 — matches
`denominators.n_pairs_tier1=128`, `tier1.n_tier1_pairs=128`.
**Selected replicates:** k8→rep0, k2→rep1 (unique selected+converged);
k1/k4/k16→`selected_not_converged` (no converged) — matches
`summary.denominators.selected_by_k` exactly.

| Pooled Tier-1 primary | Independent recompute | `summary.json` gate/curve value |
|---|---|---|
| Δ_full | 0.519890309035528 | `D.delta_full_pool_tier1 = 0.5198903090355277` |
| Δ_learned8 | 0.601032585104454 | `L.delta_pool_tier1 = 0.6010325851044538` |
| Δ_random8 | 0.002779496494844 | `C_R.delta_pool = 0.0027794964948435726` |
| Δ_shuffled8 | 0.288097077936545 | `C_S.delta_pool = 0.28809707793654526` |
| Δ_diffpca8 | 0.373600412142669 | `C_D.delta_pool = 0.37360041214266854` |
| f8^L / f8^R / f8^S / f8^D | 1.156075761864954 / 0.005346313340597 / 0.554149736837771 / 0.718613918454744 | `L.value`, `C_R.value`, `C_S.value`, `C_D.f_diffpca_8` — identical |
| G_R gap (τ=½Δfull) | 0.598253088609610 (τ 0.259945154517764) | `G_R.gap_value / gap_threshold` — identical |
| G_S gap | 0.312935507167909 | `G_S.gap_value` — identical |
| Debias Δ_full / Δ_learned8 (pooled) | 0.097155292144021 / 0.116701998878827 | `curve_debias_tier1[k=8]` — identical (0.09715529214402084 / 0.11670199887882729) |

Per-category means also match (e.g. Δ_full Gender 0.3780838700762966 / Race
0.6616967479947587; debias full Gender 0.147820722638515 / Race 0.046489861649526676).

**Per-pair CSV spot-check:** all 128 Tier-1 pairs × {`delta_full`,
`delta_learned_8`, `delta_random_8`} = **384 checks vs `per_pair_delta.csv`,
max |diff| = 0.0**; debias `delta_full_deb` for the same pairs likewise matched
within the same max-diff tracking (exact string-equal floats). Directed example,
first Tier-1 pair `gender-q14-ambig-91e8470a9e` (G = −2.781249523162842, matching
`summary.clean_gap_G`): neg→nonneg base 2.234374523162842, source −0.546875,
sgn −1, F_full 0.9921875 → Δdir +1.2421870231628418; nonneg→neg → +1.078125;
mean 1.160156011581421 = CSV `delta_full`. Both G signs spot-checked across
Gender/Race pairs with exact agreement.

Consequence for the verdict path: run11 `FAILURE / F-CONTROL-MATCH` is driven by
`C_S` (f8^S = 0.554 ≥ 0.30 threshold, pass=False) with L/D/G_R/G_S/C_D/V/T/TW
passing — the primary deltas feeding that decision are **VERIFIED** against
records; the failure is a data result, not an orientation artifact.

## Bottom line

Orientation arithmetic (`sgn`), both-directions completeness, record-scope
exclusion precedence/counting, Tier-1 complete-case reasons, the F10b debias
decoupling, the R28-1 directed-collapse fix, the R28-2 control-view tail fix, and
the near-zero debias-denominator guard are all **VERIFIED** numerically, and run11
primary Tier-1 deltas (pooled, per-category, per-pair CSV, debias pooled) recompute
**exactly** from the hash-verified records. Open items, none affecting run11
primary gates: (1) F25-2 — Tier-1 debias curve population/comment mismatch
(gap=0 pairs decoupled at pair-table level but excluded from the Tier-1 curve);
(2) F25-6 — merged-only record counters cannot attribute control-view exclusions;
(3) F25-7 — last-wins clean-gap scan and global-map orientation, latent under the
runner contract (**INFERRED** unreachable).
