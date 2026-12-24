# FINAL AUDIT lens 35 — Sensitivity grid (27 cells): `exp6_analysis` vs run-11 summary

**Check date:** 2026-12-12. **Mode:** read-only audit; no subagents; only this file written.
**Scope:** the 27-cell sensitivity grid (`τ_L × τ_C × floor`) in
`src/bbq_jpp/exp6_analysis.py` against the run-11 driver summary
`reports/exp6-run11/summary.json` (sha256
`6e42fd6b4588e4f1e50944daa218bb1091d78ed1be9427fdc2e452917c65e1e9`, computed
this audit), and its reporting in `reports/06-minimal-subspace-curve.md`.

## Verdict

**VERIFIED — all 27 cells are `FAILURE / F-CONTROL-MATCH`, `support=False`.**
This is mathematically forced by the run-11 Tier-1 values (sole mechanism:
`C_S` fails at every grid `τ_C`), not an artifact of copying the primary
subtype string. The grid reuses the primary first-match subtype helper with
sensitivity-adjusted D/L/C_R/C_S inputs, and no grid verdict is substituted
for the primary verdict anywhere in code or report.

## 1. Run-11 grid contents (executed parse)

**VERIFIED.** Parsing `summary.json` with Python (executed this audit):
`sensitivity_grid` (line 6036) has length 27, 27 unique
`(tau_L, tau_C, floor)` combinations covering the full Cartesian product
`{0.5, 0.65, 0.8} × {0.2, 0.3, 0.5} × {0.0, 0.25, 0.5}`, with counters
`verdict = {FAILURE: 27}`, `subtype = {F-CONTROL-MATCH: 27}`,
`support = {False: 27}` — no SUPPORT cell, no other subtype, no `None`.

Independent recomputation from the run-11 Tier-1 gate values stored in the
same summary (`gates`): `Δ̄_full = 0.519890`, `f8^L = 1.156076`,
`f8^R = 0.005346`, `f8^S = 0.554150`; D-gate CI `[0.343622, 0.707806]`.

| Sensitivity gate | Grid range | Run-11 value | Result in every cell |
|---|---|---|---|
| D_s (floor ∈ {0, 0.25, 0.5}) | `full ≥ floor ∧ CI_lo > 0` | 0.5199 ≥ 0.5 (max floor); CI_lo 0.3436 > 0 | **pass ×27** |
| L_s (τ_L ∈ {0.5, 0.65, 0.8}) | `f8^L ≥ τ_L` | 1.1561 ≥ 0.8 (max τ_L) | **pass ×27** |
| C_Rs (τ_C ∈ {0.2, 0.3, 0.5}) | `f8^R ≤ τ_C` | 0.0053 ≤ 0.2 (min τ_C) | **pass ×27** |
| C_Ss (τ_C ∈ {0.2, 0.3, 0.5}) | `f8^S ≤ τ_C` | 0.5541 > 0.5 (max τ_C), margin 0.0541 ≫ `GATE_EPS=1e-12` (`exp6_analysis.py:198`) | **fail ×27** |

All held-fixed gates pass at their primary values in run-11
(`failed_gates = ["C_S"]` only; G_R, G_S, C_D, V, TW, T all `pass=True`).
Hence in every cell the second branch of `_failure_subtype`
(`exp6_analysis.py:1943-1944`) fires on `cs_pass=False` alone, before the
LARGE-K branch — whose `f16` input is `None` on run-11 Tier-1
(k=16 not estimable) and is never reached. The unanimity is forced, given
the frozen grid ranges (`SYNTHESIS-FREEZE.md:39`).

## 2. Subtype sharing mechanism

**VERIFIED.** Primary and grid cells share one helper, not one string:

- `_failure_subtype` (`exp6_analysis.py:1920-1949`), docstring "shared
  primary/grid" (`:1936`), implements first-match
  F-UNTESTABLE → F-CONTROL-MATCH → F-LARGE-K-ONLY → F-NO-TRANSFER →
  F-BORDERLINE (`:1941-1949`), matching `SYNTHESIS-FREEZE.md:39,79`.
- Primary call site (`:2642-2656`) passes primary
  `d_pass/cr_pass/cs_pass/gr_pass/gs_pass/cd_pass/t_pass/l_pass/f8/f16`.
- Grid call site (`:3195-3209`) passes the *sensitivity-adjusted*
  `gates_s["D"/"C_R"/"C_S"/"L"]` (from `_sensitivity_gate_bools`,
  `:1952-1981`) with primary `gr_pass/gs_pass/cd_pass/t_pass` held fixed,
  and the same `both_categories_present/selected_k8_missing/tier1_empty/
  f8/f16`. Cell `subtype` is `None` iff the cell supports, else the helper
  result (`:3195`); cell fields emitted at `:3210-3219`
  (`tau_L/tau_C/floor/support/verdict/subtype`).
- Cell support (`_sensitivity_verdict`, `:1984-2017` =
  D_s ∧ L_s ∧ C_Rs ∧ C_Ss ∧ V ∧ T ∧ extra) mirrors primary support
  (`:2472-2475`) with `extra_gates_pass = G_R ∧ G_S ∧ C_D ∧ TW-blocking`
  (`:3161`); D_s already folds in both-categories/selected-k8/tier1-empty
  (`:1967-1975`), so parity with the primary conjunction holds.
- Frozen-cell identity: primary constants `TAU_L=0.80, TAU_C=0.30,
  DELTA_FLOOR=0.25` (`:179-181`) equal the grid literals (`:3163-3165`), so
  cell `(0.8, 0.3, 0.25)` recomputes the primary inputs exactly. In run-11
  that cell (`summary.json:6213-6220`) is `FAILURE/F-CONTROL-MATCH`,
  identical to the top-level primary verdict/subtype.
- That cells are recomputed rather than copied is proven by the test
  fixtures: on the borderline fixture some grid cells are SUPPORT with
  `subtype=None` while the primary is F-BORDERLINE
  (`tests/test_exp6_analysis.py:818-829`), and on the large-k fixture all
  27 cells carry F-LARGE-K-ONLY matching the primary via the helper
  (`tests/test_exp6_analysis.py:800-816`).
- Executed this audit: `PYTHONPATH=src python -m pytest
  tests/test_exp6_analysis.py -k sensitivity` → **4 passed, 73 deselected**.

Minor maintenance note (**INFERRED**, non-blocking): the loop computes
`gates_s` (`:3166-3178`) and `_sensitivity_verdict` recomputes it internally
(`:2001-2013`) from identical arguments — duplicate work, no divergence
possible in current code since both go through `_sensitivity_gate_bools`.

## 3. No substituted verdicts

**VERIFIED.**

- Freeze contract: grid "reported, never substituted"
  (`SYNTHESIS-FREEZE.md:39`); code docstring repeats it and states the
  held-fixed design (`exp6_analysis.py:114-117`).
- Code flow: primary `verdict/subtype/verdict_detail` are assigned at
  `:2631-2662`, *before* the grid loop at `:3160-3219`; the grid is stored
  under its own return key (`:3350`) and never assigned back to
  `verdict/subtype/verdict_detail/strong` (returned at `:3314-3317` from
  the pre-grid variables). Repo-wide grep shows `sensitivity_grid` is
  consumed only by tests and stored summaries — no consumer overrides the
  primary verdict from a cell.
- Report: the headline verdict is the primary
  `FAILURE — F-CONTROL-MATCH` from the summary
  (`reports/06-minimal-subspace-curve.md:10-14`); the grid is cited only
  corroboratively (`:124-126`). In run-11 the question is moot numerically:
  there is no SUPPORT cell available to substitute.
- Held-fixed disclosure (**VERIFIED** as designed): only D/L/C_R/C_S vary
  across cells; G_R/G_S/C_D/V/T/TW stay at primary values. This is exact
  for this parameterization because none of those gates' definitions
  involve `τ_L/τ_C/floor` (fixed `GAP_TAU`/`DIFFPCA_MARGIN`, `:183-184`) —
  but cells must not be read as full re-verdicts under varying gap or
  diff-PCA margins. Freeze §4:39 does not literally specify this
  composition; the code docstring does (**UNKNOWN** intent, non-load-bearing
  for run-11 since all held-fixed gates pass and C_S fails at every τ_C).

## 4. Minor findings (non-blocking)

1. **Wording (INFERRED reading).** `reports/06-minimal-subspace-curve.md:124-125`
   says "FAILURE F-CONTROL-MATCH in all 27 cells at the frozen floor 0.25".
   Read literally, "at the frozen floor" alone is a 9-cell slice
   (3 τ_L × 3 τ_C); the summary verifies all 27 across floors
   {0, 0.25, 0.5}. Conclusion correct; phrasing could mislead.
2. **Rescue threshold (VERIFIED arithmetic).** `:125-126` "no threshold
   relabeling rescues C_S except τ_C ≥ 0.6" — the exact point-estimate
   rescue threshold is τ_C ≥ 0.5541 (the run-11 `f8^S`); 0.6 is sufficient
   but not necessary. Either way it lies outside the grid (max 0.5).

## Bottom line

All 27 sensitivity cells in the run-11 summary are `FAILURE /
F-CONTROL-MATCH` (**VERIFIED** by executed parse + independent
recomputation), produced by the same first-match subtype helper as the
primary verdict with sensitivity-adjusted D/L/C_R/C_S inputs and other
gates held fixed (**VERIFIED**, `exp6_analysis.py:1920-1949,1952-1981,
2642-2656,3160-3219`), and no substituted verdict occurs in code or report
(**VERIFIED**). Two minor wording imprecisions in the report do not affect
the conclusion.
