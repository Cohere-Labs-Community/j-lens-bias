# M50-03 — Tier-1 complete-case set audit (freeze §9.3, audit-10 H1 backfill)

**Status: CHANGES REQUESTED — HIGH: eval records still backfill every Tier-1 control cell in current state. F7 fix not present at audit time.**
**Check date:** 2026-12-09
**Module:** `src/bbq_jpp/exp6_analysis.py`
**Revision (HEAD):** `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`
**SHA-256:** `1CA911FF1909079A82D405763A2AD7BD8545504AA7A44E81EDD445096B6D862B` (126,054 bytes, 2,885 lines)
**mtime:** `2026-12-09T13:59:38.634047` — sampled at audit start and again at audit end; identical hash/mtime both times, and `git status` clean for `exp6_analysis.py`/`test_exp6_analysis.py`. **VERIFIED:** no concurrent F7 change had landed in the working tree during this audit. Hash is byte-identical to audit-10's recorded revision (`research/exp6/audit-10-analysis-estimand.md:6-8`).

Scope read-only; no source edited. Probes run through `analyze_records(..., n_boot=0, seed=7)` on synthetic records built with the repo test builder (`tests/test_exp6_analysis.py:80-189`), kept outside Git. `n_boot=0` isolates denominators/point values (verdict is F-UNTESTABLE in all probes incl. strict base, because no bootstrap CI exists — not used as evidence).

## Requirement

Freeze §9.3 (`research/exp6/SYNTHESIS-FREEZE.md:64`): ALL Tier-1 gates on the **control subset**, complete-case intersection across clean/full/learned-selected/random/shuffled/diffpca at k=8; pairs missing any Tier-1 cell excluded from all Tier-1 gates, counted by reason. §9.4 (`:65`): explicit subset labels required, no fallback; missing control conditions fail respective gate. Runner convention (`src/bbq_jpp/exp6_runner.py:2348-2353,2413-2417,2449,2459`): Tier-1 conditions are `subset="control"` on control pairs, `subset="eval"` on eval-only pairs (partition, no duplicate directed keys); descriptive records `subset="eval"` everywhere; control-only arms `subset="control"`.

## Finding H1 — HIGH — all six Tier-1 cells accept eval backfill (VERIFIED, independently reproduced)

`_tier1_complete_case` (`exp6_analysis.py:771-802`) tests merged pair-level deltas/gap, and nothing in the pipeline keys by `subset`:

- Directed-effect key `(pair_id, condition, k, alpha, replicate)` has no `subset` (`:513-519`); both directions/subsets merge into one bucket (`:520-524`), then one replicate-mean/selected table per pair/arm (`:526-538,623-636`).
- Clean base/source margins come from `clean_map` built over **all** clean rows regardless of subset (`:457-460`), so eval clean rows orient control edited rows.
- Clean gap `G_p` scans every clean row for the pair with no `subset` check (`:563-570`).
- `_subsets` records only pair membership (`:765-768`); `_tier1_complete_case` then requires nonzero gap + full/learned8/random8/shuffled8/diffpca8 on those merged values (`:779-795`).
- Learned selected-frame lookup is likewise computed over all learned α=1 rows irrespective of subset (`:393-406,462-469`); an eval-labelled selected replicate supplies the primary learned8 delta via the merged `rep_map` (`:623-628`).

### Own probes (strict-control base → remove control cell → add eval copy)

Strict base = `make_dataset()` with control pairs' clean/full/learned-k8/diffpca-k8 relabelled `control` (runner convention): `n_tier1=4`, no exclusions. Each variant removes that cell's control rows for all 4 control pairs and adds eval-labelled copies:

| Probe | Cell backfilled from eval | Strict expectation | Observed |
|---|---|---|---|
| B-clean | clean (8 rows) | `n_tier1=0`, `missing_clean_gap=4` | `n_tier1=4`, no exclusions, D=2.0 |
| B-full | full (8 rows) | `n_tier1=0`, `missing_full=4` | `n_tier1=4`, no exclusions |
| B-learned8 | learned k8 selected (8 rows) | `n_tier1=0`, `missing_learned_8_selected=4` | `n_tier1=4`, no exclusions, L=0.9 |
| B-random8 | random k8 (8 rows) | `n_tier1=0`, `missing_random_8=4` | `n_tier1=4`, no exclusions |
| B-shuffled8 | shuffled k8 (8 rows) | `n_tier1=0`, `missing_shuffled_8=4` | `n_tier1=4`, no exclusions |
| B-diffpca8 | diffpca k8 (8 rows) | `n_tier1=0`, `missing_diffpca_8=4` | `n_tier1=4`, no exclusions |

Corroborating extremes (VERIFIED):

- **Original test fixture is itself fully backfilled.** Unmodified `make_dataset()` control pairs carry **zero** `control`-labelled clean/full/learned-k8/diffpca-k8 records (8 eval rows each cell), yet `n_tier1=4`, exclusions `{}`. Builder hardcodes this at `tests/test_exp6_analysis.py:131` despite its docstring claiming to mirror the runner (`:90-92`) — the runner labels those cells `control` on control pairs (`exp6_runner.py:2417,2449,2459`). No backfill-regression test exists (grep `backfill` in test file: no matches).
- **Value contamination, not just missing-cell backfill.** Keeping control random8 rep0 and adding an extra **eval** random8 rep1 (shifted margins) keeps `n_tier1=4` but moves Tier-1 random8 pooled Δ from `0.2` to `-0.7` — eval replicates enter the Tier-1 replicate mean (`:633-634`).
- **Narrow guard that does work.** Same directed key in both subsets raises `duplicate directed record` (`:334-338`; probe: `random,8,rep0` duplicated as eval → `Exp6AnalysisError`). Different-replicate eval rows evade it (`dup_key` excludes `subset` and keys on replicate).

### What is correct (VERIFIED)

Absent any eval copy, exclusion works exactly as frozen: removing control clean (no replacement) → `n_tier1=0`, all 4 pairs excluded with `missing_clean_gap` (+ downstream missing-arm reasons); removing control random8 → `n_tier1=0`, `missing_random_8=4` only. The complete-case reason accounting itself is sound — the defect is purely that cell *sourcing* is subset-blind. **INFERRED:** records emitted by the current runner on the honest path are correctly labelled (partition convention above, `exp6_runner.py:2417-2462,2472-2476`), so a clean runner-produced file is unlikely to trigger backfill today; the hole is at the analysis boundary (public `analyze_records` accepts any validated records, `subset` checked only as ∈{eval,control} at `exp6_analysis.py:286-292`), which is exactly the fail-closed property §9.4 requires. Severity HIGH retained from audit-10.

## Required fix (for F7 re-audit)

1. Subset-separated oriented tables (or `subset` in the directed key with separate control/eval pair views): Tier-1 must read clean margins/gap, full, selected-learned8, random8, shuffled8, diffpca8 **only** from `subset=="control"` rows; eval descriptive curve only from `subset=="eval"` rows (same root cause, cf. `exp6_analysis.py:1660-1666`).
2. Replicate means/medians computed within subset (kills the rep99/rep1 contamination probe).
3. Decide explicitly whether the global learned-selection pool (`:393-434`) may include eval rows; Tier-1 delta sourcing must be control-only regardless.
4. Fix test builder to runner convention (`tests/test_exp6_analysis.py:131`) and add per-cell backfill regression tests (B-clean…B-diffpca8 above) + value-contamination test; expect fixture-wide Tier-1 test updates.
5. Re-audit against the new hash/mtime before accepting — this report describes only SHA `1CA911FF…` above.

## Bottom line

**VERIFIED:** in current state (hash unchanged from audit-10), Tier-1 complete-case admission does not require `subset=="control"` for any of the six cells — each cell independently backfills from eval, evaluation replicates contaminate Tier-1 pooled values, and the repo's own Tier-1 test fixture depends on the backfill. §9.3/§9.4 strict-control sourcing is **not** implemented in `exp6_analysis.py`; audit-10 H1 stands open pending F7.
