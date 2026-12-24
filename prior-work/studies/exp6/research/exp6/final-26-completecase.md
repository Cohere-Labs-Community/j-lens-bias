# FINAL AUDIT lens 26 — Tier-1 complete-case construction (post-F7) vs run11 summary

**Status: PASS.** Tier-1 admission is control-only for every cell including the clean gap (**VERIFIED** by code + per-cell label-flip probes through `analyze_records`), exclusions counting is exact in its Tier-1 views, and run11's `n_tier1=128, 0 exclusions` is reproduced by an independent raw recount of the sha-pinned run11 records. Two LOW residuals (merged-only record counters; merged replicates feeding the T tail) do not touch Tier-1 admission or run11 denominators.

**Check date:** 2026-12-12. Read-only; probes via `analyze_records(..., n_boot=0)` on synthetic fixtures and an indexed raw recount of run11 `results.jsonl` (scripts in `%TEMP%\opencode`, outside Git). No subagents.

## Snapshot

| Item | Value |
|---|---|
| `src/bbq_jpp/exp6_analysis.py` | 157,969 B, mtime `2026-12-09T21:34:22+05:30`, SHA-256 `79905102172D806B…DFDCA2`; `git diff HEAD` empty (== HEAD `6d5eb44`); last touch `f0b591e` (2026-12-09) — i.e. the code that produced run11 is the code audited here |
| `reports/exp6-run11/summary.json` | 351,916 B, SHA-256 `6E42FD6B…1E9F3B` (committed in `1faf9d3`, 2026-12-12) |
| Run11 records (sha-pinned in summary `_collect_analyze`) | `results.jsonl` SHA-256 `c12134b277c04bed…` — recomputed locally, **match** |
| Tests | `tests/test_exp6_analysis.py -k tier1`: **14 passed**, 63 deselected |

## Requirement

Freeze §9.3 (`SYNTHESIS-FREEZE.md:64`): ALL Tier-1 gates on the **control subset** (128 pairs), complete-case intersection across clean/full/learned-selected/random/shuffled/diffpca at k=8; pairs missing any Tier-1 cell excluded from all Tier-1 gates, counted by reason. §9.4 (`:65`): explicit subset labels, no fallback. (Pre-F7 this was HIGH-broken — eval backfill of every cell, audit-10 H1 / m50-03; F7 subset-separated the construction. This lens re-verifies the landed code, does not rely on m50-28.)

## Construction audit (control-only cells)

**VERIFIED.** One uniform mechanism feeds all six cells + gap:

- `_build_pair_table_impl(rows, subset_filter)` (`exp6_analysis.py:475-747`): edited records with `row["subset"] != subset_filter` are skipped before orientation (`:525-526`); clean rows with the wrong label do not contribute the gap (`:619-620`, gap assembled `:614-625`). Direction-complete replicates only (`:575-581`); learned α=1 primary = selected replicate only (`:686-689`).
- `_build_pair_table` (`:769-801`) builds merged + control + eval tables and attaches `<field>_by_subset` / `clean_gap_by_subset` to merged rows.
- `_subset_view` (`:804-825`) swaps in the control tables; `_tier1_view` (`:828-853`) keeps control primary `deltas`/debias/directed/gap and restores only merged `deltas_median*`/`replicate_deltas*` for STRONG/median use.
- `_tier1_complete_case` (`:958-1004`) iterates control-membership pairs (`_subsets:945-955`, membership = any record with that label), checks Tier-1-view gap (`None`→`missing_clean_gap`, `==0.0`→`zero_clean_gap`, `:983-987`) and the five cells via `_delta` on the control view (`:988-997`), appending **non-exclusive** reasons per pair (`:998-1001`).
- Validation supports it: `subset` required ∈ {eval,control}, no fallback (`:307-313`); duplicate directed key excludes `subset` so a same-key eval copy errors rather than backfills (`:356-359`); control⊆eval nesting enforced (`:377-382`); conflicting clean margins per `base_key` across subsets forbidden (`:369-376`).

**Probe (VERIFIED, own runs on the repo fixture `make_dataset()`, base `n_control=4, n_tier1=4`):** flipping one cell of control pair `g-t1-p0` from `control`→`eval` (records present, wrong label) excludes exactly that pair with exactly that reason, for **all six cells** — clean→`missing_clean_gap`, full→`missing_full`, learned-8 selected→`missing_learned_8_selected`, random-8→`missing_random_8`, shuffled-8→`missing_shuffled_8`, diffpca-8→`missing_diffpca_8` (`n_tier1=3` each). Flipping learned-8 selected on all 4 control pairs → `n_tier1=0`, `missing_learned_8_selected: 4`, with global `selected_k8_missing=False` (selection identity is global; cell presence is per-subset — by design, admission still fails closed).

## Exclusions counting

**VERIFIED exact in Tier-1 views; merged-only in record counters (residual R26-1).**

- Tier-1 exports are four consistent views of the same counter/reasons: `denominators.tier1_exclusions_by_reason` + `tier1_excluded_pairs` (`:3255-3256`), `denominators.exclusions.tier1_by_reason` + `pairs_excluded_tier1_from_control = len(control)-len(tier1)` (`:3285,3290`), and `tier1.{exclusions_by_reason,excluded_pairs,pair_ids}` (`:3301-3311`). Reason-sum can exceed excluded-pair count (non-exclusive, `:1000-1001`).
- Record-scope counters (`missing_clean_*`, `zero_orientation`, `incomplete_direction_replicates`, built `:518-588`, exported `:737-746`) come from the **merged build only** — the wrapper says so (`:776-777`) and discards subset-build counters. In every flip probe above the Tier-1 exclusion fired while merged counters stayed `0` (`missing_clean_records=0, incomplete=0`): control-view-only exclusions have **no root-cause footprint** in `denominators.exclusions` proper. This misleads diagnosis but cannot mask a Tier-1 exclusion, because `tier1_by_reason` is computed independently on the control view.
- Reader trap in run11 (not a defect): `exclusions.pairs_excluded_full_eval=128` and `pairs_excluded_learned_8_eval=128` (`:3286-3287`) count eval-*view* absences — under the runner partition the 128 control pairs' full/learned-selected cells are control-labelled, so the eval view lacks them by design (`n_pairs_eval=256`, `full_eval=128` in `pairs_with_delta`). The Tier-1-relevant counts are the §below fields.

## Run11 reconciliation (n=128, 0 exclusions)

**VERIFIED** three ways — summary internal consistency, committed CSV, and independent recount:

| Check | Result |
|---|---|
| Summary `denominators` | `n_pairs=256, n_pairs_control=128 (57 Gender + 71 Race), n_pairs_tier1=128, n_records=23296`; `tier1_by_reason={}`, `tier1_excluded_pairs={}`, `pairs_excluded_tier1_from_control=0`, `pairs_excluded_random_8_control=0`, `pairs_excluded_shuffled_8_control=0`; `pairs_with_delta.*_tier1/*_control = 128` for all five cells; `n_twin_tier1=102 + n_twin_free_tier1=26 = 128`; `selected_k8_missing=False` (valid rep 0) |
| Independent raw recount of sha-pinned `results.jsonl` (own indexed logic, control-labelled cells only: control clean both dirs + nonzero gap, control full, control learned-8 rep0 both dirs, ≥1 direction-complete control rep for random/shuffled/diffpca-8) | `control candidates=128, tier1=128, excluded=0, counter={}`; by-category 57/71; tier1 pair-id set **identical** to summary `tier1.pair_ids` (symdiff 0); `n_records=23296` ✓ |
| `reports/exp6-run11/per_pair_delta.csv` | 256 rows; `in_tier1=True` ×128 (57/71 by category), id set == summary tier1 ids; zero missing Tier-1 cells among tier1 rows. Caveat: CSV deltas are the *merged* view (`write_csvs:3394-3395` keeps tier1 ids separately) — necessary, not sufficient, evidence; sufficiency comes from the raw recount |
| Runner labelling on run11 (raw counts) | random/shuffled 100% `control`-labelled (10,240 / 2,560 records, 0 eval); clean 256 control + 256 eval; control⊆eval nesting holds (0 control-only pairs) |

So `n=128, 0 exclusions` is a property of the data under the frozen rule, not of backfill: every control candidate genuinely carries all seven control-labelled requirements.

## Residuals (none affects Tier-1 admission or run11)

- **R26-1 LOW (counting attribution).** Record-scope exclusion counters are merged-only (`:776-777`, `:3283-3291`); a control-view exclusion (e.g. subset-split replicate) is invisible there though exactly counted in `tier1_by_reason`. Fix: also export control-view counters.
- **R26-2 LOW (Tier-1-adjacent surface).** `_tier1_view` restores merged `replicate_deltas`/medians (`:840-850`), which feed the T tail / STRONG per-restart checks — an eval-labelled replicate for a Tier-1 pair can move T even though it cannot enter admission or the primary pooled delta (probe: added eval random-8 rep1 shifted +10 → Tier-1 random-8 pooled unchanged `0.2`, `n_tier1=4`). Unreachable on run11 (random/shuffled all control-labelled, above). Fix: control-view replicates for random/shuffled tails.
- **R26-3 INFO (latent API surface).** Global clean map orients subset views (`:486-489`, comment `:482-485`) and `_subset_view` falls back to the merged row when no by-subset table exists (`:807-813`). Admission still fails closed without control gap/cells (flip probes); bounded by cross-subset clean-conflict validation (`:369-376`) and unreachable via `analyze_records`/`build_pair_table`, which always build by-subset tables.

## Bottom line

**VERIFIED:** post-F7 Tier-1 complete-case construction is strictly control-only for the clean gap and all five k=8 cells; exclusions are counted exactly (non-exclusive reasons) in the Tier-1 exports; and run11's `n_tier1=128` with zero exclusions is independently reproduced from the sha-pinned records (128 control candidates, 57+71 by category, every cell present control-labelled). The m50-03/audit-10 backfill defect stays closed. Ship-blockers: none. Follow-ups: R26-1/R26-2 above.
