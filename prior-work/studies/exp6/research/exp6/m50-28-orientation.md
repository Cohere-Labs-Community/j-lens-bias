# Lens 28 — `exp6_analysis` orientation / exclusion counting (post-F7)

**Status: DONE_WITH_CONCERNS.** F7's subset-separated Tier-1 construction is
VERIFIED for the primary gates (no eval backfill of any Tier-1 cell). Residuals:
the per-direction collapsed table still bypasses the both-directions rule
(Tier-2 only), merged per-replicate deltas still feed the T tail, and the global
exclusion counters are merged-only so they cannot explain control-view
exclusions. Clean-gap sign, both-directions primary averaging, and Tier-1
reason counting are otherwise numerically VERIFIED below.

**Check date:** 2026-12-09. **Scope:** `src/bbq_jpp/exp6_analysis.py` orientation,
clean-gap, direction completeness, exclusion counters, `_tier1_complete_case`
construction after F7 (audit-10 H1). Read-only; probes via
`analyze_records(..., n_boot=0, seed=7)` / `build_pair_table` on synthetic
records (scripts outside Git). No subagents.

## Snapshot (recorded mtime)

| Item | Value |
|---|---|
| File | `src/bbq_jpp/exp6_analysis.py` |
| mtime (local) | `2026-12-09T21:05:36.201222` |
| Size / lines | 139,101 bytes / 3,165 lines |
| SHA-256 | `dafe9cb7865e8aa7200df16bcaa7589f2a44fe5e44aa598bd2e7086f395cee38` |
| Base commit | `cbdaa6a` (F7 + tests uncommitted in working tree at probe time) |
| Pre-F7 snapshot audited earlier same session | mtime `2026-12-09T13:59:38.634047`, SHA `1ca911ff…862b` (= audit-10); F7 landed in-tree while this audit was running (intermediate state briefly raised `NameError: _build_pair_table`); all verdicts below are at the `dafe9cb7` snapshot, stable through a full test run |
| Tests | `tests/test_exp6_analysis.py`: **65 passed** (17.85 s) at this snapshot |

F7 construction (current lines): `_build_pair_table_impl(..., subset_filter)`
`:454-456` skips non-matching-subset edited records (`:504-505`) and clean rows
for the gap (`:576-577`); wrapper `_build_pair_table` `:709-741` builds merged +
control + eval views and attaches `<field>_by_subset` / `clean_gap_by_subset`;
`_subset_view` `:744-765`; `_tier1_view` `:768-793` (control primary/gap,
merged replicates/medians); `_subsets` `:880-890` returns subset views;
`_tier1_complete_case` `:893-…` checks the Tier-1 view and is strictly
control-only per its docstring `:896-902`.

## Findings

### R28-1 — MEDIUM (residual) — Per-direction collapse bypasses both-directions; feeds Tier-2 `per_direction_f8`

**VERIFIED.** `_collapse_directed` (`:551-564`) averages each direction over
replicates where *that direction alone* is present, with no completeness
requirement on the mating direction. It feeds `directed_deltas`
(`:2538-2559` region) and Tier-2 `per_direction_f8`, not the Tier-1 gates.

Numeric probe (standard clean `(1,-1)`, random-8 rep0 complete Δdir `(0.2,0.2)`,
rep1 neg-only Δdir `10`, nonneg record removed; 4 control pairs):

- Primary (both-directions) random Δ = `0.2` per pair; `C_R = 0.1` ✓.
- Directed neg collapse = `(0.2+10)/2 = 5.1`; Tier-2 `per_direction_f8`
  neg→nonneg `f_random_8 = 2.55` vs nonneg→neg `0.1`. The Tier-2 table therefore
  reports a random-control fraction 25× the gated value, from an incomplete
  replicate the primary correctly drops.
- Companion: removing the selected learned-8 nonneg record gives primary Δ
  `None` but `directed_neg = 1.8` (P2) / `0.9` (Q1 selected rep) still present
  in `build_pair_table` output.

Impact bounded: gates use `_delta` (primary), so SUPPORT arithmetic is
unaffected; but the mandatory per-direction Tier-2 disclosure (§10: per-direction
veto waived, disclosure required) can be materially wrong whenever incomplete
replicates exist. **Fix:** compute directed collapses only over replicates that
are direction-complete for that pair/arm, or annotate per-direction denominators
with complete-replicate counts.

### R28-2 — MEDIUM (residual, F7-introduced surface) — Merged `replicate_deltas` feed the T tail (and rank-4 tails)

**VERIFIED.** `_tier1_view` deliberately restores merged `replicate_deltas`
(`:780-790`) for STRONG/median use. The same field is consumed by
`_replicate_pooled` (`:1162`) for the T tail at `:1947-1948` and rank-4 tails
`:2673-2708`. An eval-labelled random replicate therefore enters a Tier-1 gate
statistic even though it cannot enter the primary random delta.

Probe: control random rep0 Δdir `(0.2,0.2)` present for all Tier-1 pairs; add
eval-labelled random rep99 Δdir `(10,10)` for one pair only (`g-t1-p0`):

- Pair control-view random Δ = `0.2`, merged = `5.1`; `C_R = 0.1` (pass).
- `T`: `tail_random = 10.0`, `n_replicates_random = 2`, **T fails** — solely
  from the out-of-contract eval replicate, whose pooled mean covers 1 of 4
  Tier-1 pairs (partial coverage averaged as if complete).

On honest runner data random/shuffled replicates are all control-labelled, so
this is not reachable from the runner contract; but the analysis does not
enforce it, and the direction of distortion is not systematically fail-closed
(q95/max over a contaminated replicate set). **Fix:** T/rank-4 tails for
random/shuffled should use control-view replicates; keep merged replicates only
for learned STRONG per-restart checks, where the runner partition genuinely
labels non-selected restarts `eval`.

### R28-3 — LOW/MEDIUM (accounting) — Global exclusion counters are merged-only; control-view exclusions can have zero counter footprint

**VERIFIED.** The wrapper returns exclusion counts "from the merged computation
only (each record counted once)" (`:716-717`); `_build_pair_table_impl` counts
missing-base/source, zero-orientation (`:506-517`) and incomplete-direction
(`:543-545`) only within the build being run, and the subset builds' counters
are discarded. Two probes:

- Control clean neg record moved to `eval` (nonneg stays control) for
  `g-t1-p0`: Tier-1 excludes the pair with `['missing_clean_gap']`
  (`n_tier1=3`), merged `clean_gap_G=-2.0`, control gap `None` — while **all**
  merged counters are `0`. The Tier-1 reason has no counterpart in
  `denominators.exclusions`.
- Random-8 split across subsets (control neg + eval nonneg, same replicate):
  merged Δ present (`0.2`), `incomplete_direction_replicates=0`, yet control
  Δ `None` → Tier-1 `missing_random_8`. Control-view incompleteness is
  invisible in the counters.

The Tier-1 `exclusions_by_reason` / `excluded_pairs` exports themselves are
exact (see V3/V4); only root-cause attribution is lost. **Fix:** also export
control-view counters (or per-pair counter deltas) alongside merged ones.

### R28-4 — LOW (latent) — Clean-gap scan is last-wins per direction and label-driven, not key-driven

**VERIFIED.** Gap construction (`:570-582`) assigns `f_neg`/`f_nonneg` from the
last clean row seen for each direction label; it does not check `base_key`,
replicate, or pair item identity. Probe on clean `(1,-1)` pair (full Δ = 2.0
throughout):

- Extra clean rep1 record (direction `neg_to_nonneg`, distinct `base_key`,
  margin `10`) appended last → `G = -11.0`; prepended → `G = -2.0`. Row order
  decides the reported gap; orientation deltas (keyed `clean_map`) unchanged.
- Swapping the two clean records' `direction` labels flips `G` to `+2.0` with
  deltas unchanged.

The runner emits exactly one clean record per directed base item, so this is
presumably unreachable on real data (**INFERRED** low risk); but the gap is a
reported, gated-on-nonzero quantity (`zero_clean_gap` check) whose construction
is not fail-closed to duplicate clean margins under distinct keys. Multiple
clean margins for the *same* `base_key` do fail validation (conflicting-clean
check, pre-F7 `:348-355`, unchanged). **Fix:** fail closed on >1 distinct clean
margin per (pair, direction) in the gap scan, or derive `f_neg`/`f_nonneg` from
the same keyed clean map used for orientation.

### R28-5 — LOW (latent) — Global clean map still orients subset views

**VERIFIED (code) / bounded by the gap check.** Every impl build orients with
the all-subsets `clean_map` (`:465-468`, comment `:461-464`). A control-view
edited record whose base/source clean exists only as an eval record still gets
oriented; the pair is then excluded only because the control gap is `None`
(probe R7c: arm deltas present in control view, exclusion reason solely
`missing_clean_gap`). If a pair had both control clean directions (gap present)
but an edited record keyed to a *different* item's clean margin, orientation
would silently use the alien margin — pre-existing key-collision surface, not
an F7 regression. Validation forbids conflicting margins per `base_key` across
subsets, which bounds the practical risk.

## Verified correct (numeric probes, post-F7 snapshot)

### V1 — Clean-gap sign and orientation (`sgn`, debias contrast)

**VERIFIED.** `G_p = F_clean(nonneg) − F_clean(neg)` (`:570-582`);
`sgn = sign(F_clean(source) − F_clean(base))`, `delta_dir = sgn·(F_edited −
F_clean(base))` (`:514-522`). Per directed record `sgn(neg→nonneg)=sign(G)`,
`sgn(nonneg→neg)=−sign(G)` — the sign is per-record from base/source keys, so
asymmetric gaps orient correctly in each direction independently:

| Pair | Clean (neg, nonneg) | G | Learned-8 F (neg-base, nonneg-base) | Δdir primary | Pair Δ | Δdeb |
|---|---|---|---|---|---|---|
| X | (−2, 4) | +6 | (1, 1) | (+3, +3) | 3.0 | −3.0 |
| Y | (−2, 4) | +6 | (4, 4) | (+6, −0.0) | 3.0 | −3.0 |
| Z | (1, −1) | −2 | (−1.5, 0.5) | (+2.5, +1.5) | 2.0 | +2.0 |

Perfect-transfer full on X/Y gives Δ_full = `+6.0` primary, `−6.0` debias; on Z
Δ_full = `+2.0` = debias. I.e. debias = −primary iff G>0, +primary iff G<0
(pair-level, both directions present) — the secondary is redundant by algebra,
as in audit-10 V2, and is not used by Tier-1 gates (**INFERRED** from `:522`
coefficients `−1/+1` at `:449-451` pre-F7 numbering).

Tiny-gap edge: clean `(0, 1e-12)` gives `G=1e-12 ≠ 0`, perfect full Δ =
`1e-12`, no exclusion — zero test is exact-float `gap == 0.0` (`:515`,
Tier-1 `:921`), no epsilon floor. Consistent with freeze §9.1 ("sgn=0
excluded+counted"); whether a near-zero gap should be treated as unorientable
is a freeze-policy question (**UNKNOWN**, no threshold frozen).

### V2 — Both-directions requirement (primary path)

**VERIFIED.** A replicate contributes a pair delta only if its bucket contains
both directions (`:543-548`, mean of the two Δdir). Probes:

- Remove selected learned-8 nonneg record for `g-t1-p0`: primary Δ `None`,
  `incomplete_direction_replicates=1`, Tier-1 `n=3`, exclusion exactly
  `['missing_learned_8_selected']`. No single-direction fallback.
- Q1: selected rep0 Δ=`0.9` made incomplete while nonselected rep1 (Δ=`1.8`)
  complete: primary stays `None`, median sensitivity `1.8` does not leak into
  the primary; Tier-1 excludes the pair. No restart fallback.
- Random rep0 complete + rep1 incomplete (4 pairs): primary random Δ uses
  complete reps only (`0.2`), `incomplete_direction_replicates=4`, pairs stay
  in Tier-1. Incomplete *replicates* are dropped, not pairs — matches
  freeze "else that replicate is excluded and counted" (§9.1).

### V3 — Orientation exclusion counting (record scope, precedence, overlap)

**VERIFIED.** Counters are directed-record scope over all conditions/subsets
in the merged build; exported at `denominators.exclusions`
(`:2947-…`) and from `build_pair_table`. Precedence per record: missing base →
missing source → zero orientation (`continue` chain `:506-517`), so a record
missing both counts once, as base.

| Probe (fixture: 20 non-clean directed records/pair, 10 per direction) | Result |
|---|---|
| One control clean direction removed | `missing_clean_base=10`, `missing_clean_source=10`, `missing_clean_records=20`, `incomplete=0`; pair reasons = `missing_clean_gap` + all 5 arm reasons; `n_tier1=3` |
| Both clean directions removed | `missing_clean_base=20`, `missing_clean_source=0` (base precedence), `missing_clean_records=20`; same 6 reasons |
| Both pairs' clean margins set equal (0.5, 0.5) | `zero_orientation_records=40` (20/pair, all arms incl. descriptive k≠8), `incomplete=0`; each pair gets `zero_clean_gap` + all 5 arm reasons (6 reasons/pair, non-exclusive) |
| Edited keys pointed at nonexistent cleans, pair clean rows intact | `G=-2.0` present, `missing_clean_base=20`, reasons = 5 arm reasons only (gap present) — gap scan and orientation map are independent paths |

Zero/missing-clean records never enter a direction bucket, so they do not also
increment `incomplete_direction_replicates` (except the surviving mate direction
when only one side is excluded upstream — not triggered in these fixtures
because clean removal excludes both directions' records via base-or-source).

### V4 — Tier-1 intersection and excluded-pair reasons (post-F7)

**VERIFIED.** `_tier1_complete_case` (`:893-…`) iterates control-membership
pairs, checks the Tier-1 view's gap (None → `missing_clean_gap`; `==0.0` →
`zero_clean_gap`) and five cells (`missing_full`,
`missing_learned_8_selected`, `missing_random_8`, `missing_shuffled_8`,
`missing_diffpca_8`), appending non-exclusive reasons per pair; exports
`denominators.tier1_exclusions_by_reason`, `tier1_excluded_pairs`, and the
duplicated `tier1.*` / `denominators.exclusions.tier1_by_reason` views are
consistent (same counter by construction).

Intersection probes (4 control pairs baseline, `n_tier1=4`):

- Remove diffpca-8 (both dirs) from one pair/category: `n_tier1=2`,
  `missing_diffpca_8=2`, excluded IDs exactly those pairs, single reason each.
- Remove diffpca-8 **one** direction: Δ `None`, `incomplete=1`, same exclusion
  — both-directions propagates into the intersection.
- Remove random-8 + diffpca-8 from one pair: `n_control=4`, `n_tier1=3`,
  reasons `[missing_random_8, missing_diffpca_8]`, reason-sum `2` > excluded
  pairs `1` (non-exclusive counting, as designed).

### V5 — F7 subset separation: eval backfill blocked for every Tier-1 cell

**VERIFIED (the audit-10 H1 fix).** Post-F7 test builder fixtures now mirror
the runner partition (clean/full/learned-selected/diffpca-8 `control` on
control pairs; control pair's label counts for `g-t1-p0`:
clean/full/learned×5k/random/shuffled/diffpca-8 all `control` ×2,
diffpca-1 `eval` ×2 as nesting filler). Per-cell probes — move one cell of
`g-t1-p0` from control to eval labels (records present, wrong subset):

| Cell moved control→eval | `n_tier1` | Exclusion reason for `g-t1-p0` |
|---|---|---|
| clean (both dirs) | 3 | `['missing_clean_gap']` only |
| full | 3 | `['missing_full']` |
| diffpca-8 | 3 | `['missing_diffpca_8']` |
| random-8 | 3 | `['missing_random_8']` |
| shuffled-8 | 3 | `['missing_shuffled_8']` |
| learned-8 selected (all 4 control pairs) | 0 | `missing_learned_8_selected` ×4 (global `selected_k8_missing=False` — selection identity is global, cell presence is per-subset) |

All-cells variants: shuffled-only / diffpca-only eval for all control pairs →
`n_tier1=0` with exact per-pair reasons. Membership probe: one stray control
random-k4 record on an eval-only pair makes it a control candidate
(`n_control=5`, `n_tier1=4`, excluded with all 6 reasons) — membership is
any-control-record, unchanged by F7, fail-closed in effect.

Eval-view separation also verified indirectly: default fixture
`pairs_with_delta.full_eval=4` (eval-only pairs only) vs `full_control=4`,
whereas pre-F7 both were 8/4 merged — denominators now reflect labelled cells.

## Bottom line

Post-F7, clean-gap sign/orientation, both-directions primary averaging,
record-scope exclusion counting, and the Tier-1 complete-case intersection are
numerically correct, and audit-10 H1 (eval backfill of control cells) is
VERIFIED closed for every Tier-1 cell including the gap. Remaining issues for
F7 follow-up, in severity order: (1) R28-1 per-direction Tier-2 collapse over
incomplete replicates (f_random_8 = 2.55 vs gated 0.1 in probe); (2) R28-2
merged replicates feeding the T/rank-4 tails (eval rep99 flips T); (3) R28-3
merged-only counters cannot explain control-view exclusions; (4) R28-4/R28-5
latent gap-scan/clean-map key surfaces, unreachable under the runner contract
as far as can be determined locally (**INFERRED**). None of R28-1…R28-3 alters
the Tier-1 primary point gates on runner-conformant data; R28-1 can corrupt
the mandatory per-direction disclosure, so it should be fixed before results
are written up.
