# FINAL AUDIT 28 — G_R / G_S / C_D logic + epsilon handling vs run11

Check date: 2026-12-12. HEAD: `6d5eb44`. Scope: `src/bbq_jpp/exp6_analysis.py`
G_R/G_S/C_D computation and `GATE_EPS` handling, cross-checked against
`reports/exp6-run11/{summary.json,gates.csv,per_pair_delta.csv}` and the frozen
definitions (`SYNTHESIS-FREEZE.md:66-67`). Read-only audit; only this report was
written. No subagents. Labels: VERIFIED = read/executed here; INFERRED = code
consequence; UNKNOWN = not determinable from local artifacts.

## Verdict

**PASS for run11.** G_R, G_S, and C_D logic matches the freeze, the run11
values recompute exactly from the committed per-pair deltas, and epsilon
handling is correct and **immaterial to run11**: all three margins exceed
`GATE_EPS` by ≥5×10¹⁰×, and all three gates pass identically with eps=0.
Two MINOR latent/test-gap items (F28-01, F28-02) do not affect run11.

## Logic (VERIFIED by read)

| Gate | Definition as coded | Evidence |
|---|---|---|
| G_R | Equal-category pooled mean of per-pair `(Δ^L_8 − Δ^R_8)` over Tier-1 pairs; pass iff `gap ≥ 0.50·Δ̄_full,T1 − GATE_EPS` | `_paired_diff_pool_t1` `:2080-2090`; `_gap_fields` `:2171-2182` (threshold `:2174`, `_ge_eps` `:2175`); emitted `:2347-2368`, duplicated into C_R `:2320-2324` |
| G_S | Same with shuffled | `:2085-2090,2185-2187,2369-2390`, C_S `:2339-2343` |
| C_D | `f^D_8 ≤ f^L_8 − 0.20 + GATE_EPS`, both fractions ratio-of-means on Tier-1 with the Tier-1 full denominator; None/non-finite fails closed | pools `:2073-2078`; `_ratio` (den≤0→None) `:928-931`; threshold `:2189-2191`; `_le_eps` + None guards `:2192-2194`; emitted `:2391-2406` |
| Plumbing | SUPPORT requires `gr_pass ∧ gs_pass ∧ cd_pass`; subtype F-CONTROL-MATCH branch includes G_R/G_S/C_D | `:2472-2475`; `:1943-1944` |
| Sensitivity | G_R/G_S/C_D (with TW-blocking) held fixed as `extra_gates_pass` across the 27-cell grid — correct, since the grid varies only τ_L/τ_C/floor and the G threshold (0.50·full) and C_D margin (0.20) are not grid axes | `:3161,3179-3187` |

Algebraic identity (VERIFIED): on the complete-case Tier-1 set the paired-gap
pool equals `Δ̄^L − Δ̄^C = (f^L − f^C)·Δ̄_full`, so G pass ⇔ `f^L − f^C ≥ 0.50`
whenever `Δ̄_full > 0`. Hence G_S can pass while C_S fails (run11, below) —
the gates are not redundant, and C_S failure alone correctly drives
F-CONTROL-MATCH.

## Epsilon handling (VERIFIED by read + execution)

- `GATE_EPS = 1e-12`, absolute, documented at `:192-198` and module docstring
  `:49-51`; helpers `_gate_pass_f_ge/_le` (`value ≥ tau − eps` /
  `≤ tau + eps`, None and non-finite → False) at `:1897-1917`; `_ge_eps`/
  `_le_eps` are aliases over the same helpers.
- G_R/G_S use `_ge_eps` (`:2175`); C_D uses `_le_eps` (`:2193`) — directions
  correct (inclusive freeze boundaries `≥`/`≤`, freeze `:66-67`).
- Executed probes at the run11 thresholds: exact boundary → pass;
  −5e-13 (G) / +5e-13 (C_D) → pass; −2e-12 / +2e-12 → fail; NaN/inf/None → fail.
- Remaining strict comparisons (`CI-lo > 0` D `:2144`, V `cat_full > 0`
  `:2203`, T `>` `:2253-2254`) are sign/exceedance tests, not inclusive tau
  floors, so the absence of eps there is correct, not a gap. Subtype
  NO-TRANSFER uses `f8 < 0.50 − GATE_EPS` (`:1947`), consistent.
- Code identity with run11: `git diff 1faf9d3 HEAD -- src/bbq_jpp/exp6_analysis.py`
  is empty, and the run11-era commit already contains `GATE_EPS` and both
  `_ge_eps`/`_le_eps` gate calls at the same lines — run11 was produced by
  this exact epsilon logic (VERIFIED).

## Run11 recomputation (VERIFIED, executed from `per_pair_delta.csv`)

Independent equal-category pooling over the 128 Tier-1 rows (57 Gender /
71 Race; all Tier-1 cells present, exclusions 0) reproduces `summary.json`
and `gates.csv` exactly:

| Quantity | Recomputed | Run11 | Threshold | Margin | Margin /GATE_EPS |
|---|---|---|---|---|---|
| Δ̄_full,T1 | 0.5198903090355277 | same | — | — | — |
| f^L_8 | 1.1560757618649535 | same | τ_L 0.80 | — | — |
| G_R value | 0.5982530886096102 | same, pass=True | 0.25994515451776384 | +0.3383079340918464 | 3.4×10¹¹ |
| G_S value | 0.3129355071679085 | same, pass=True | 0.25994515451776384 | +0.05299035265014468 | 5.3×10¹⁰ |
| C_D f^D_8 | 0.7186139184547443 | same, pass=True | f^L−0.20 = 0.9560757618649536 | +0.23746184341020926 | 2.4×10¹¹ |

Identity residuals `(f^L−f^C)·Δ̄_full − gap` are exactly 0.0 for both gaps.
With eps=0 all three passes are unchanged. Run11 verdict
FAILURE / F-CONTROL-MATCH with `failed_gates=['C_S']` is correct: C_S fails
(f=0.5541497368377714 > 0.30) while G_S passes because
f^L−f^S = 0.601925… ≥ 0.50 — no contradiction, and G_S does not rescue C_S.

## Findings

### F28-01 — MINOR (latent, verdict-safe): G pass field does not require Δ̄_full > 0

**INFERRED** from `:2171-2182`: `_gap_fields` checks only `paired_diff is None
or full_t1_pool is None`; with a negative full pool the threshold is negative
and a gap could read `pass=True` standalone. Mitigated at verdict level: D
requires `Δ̄_full ≥ 0.25` (`:2138-2145`) and SUPPORT conjoins D (`:2472-2475`),
and subtype precedence puts F-UNTESTABLE first (`:1941-1942`), so no verdict
or subtype can be wrong — only the standalone `gates.G_R.pass` field in a
D-failing fixture. Run11 Δ̄_full = 0.520 > 0, unaffected. Optional hygiene:
add `full_t1_pool > 0` to the guard.

### F28-02 — MINOR (test gap): no end-to-end exact-boundary regression for G_R/G_S/C_D

**VERIFIED** by inspection: epsilon boundary coverage is helper-level
(`tests/test_exp6_analysis.py:1529-1537`, ±5e-13 pass / ±2e-12 fail) plus
end-to-end for L (`:1539-1550`) and rung-2 (`:1553-1563`); G/CD wiring is
exercised only far from boundary (`:505-525` gap fail, `:595-601` C_D fail).
The shared-helper design makes a wiring-specific eps bug unlikely (and the
probes above confirm both call sites), but an exact-boundary fixture
(gap = 0.50·full; f^D = f^L − 0.20) would close the loop. Not blocking.

### F28-03 — OBSERVATION: absolute (unscaled) epsilon

**INFERRED.** `GATE_EPS` is absolute, applied alike to delta-scale gaps and
ratio-scale C_D. At run11 scales (Δ≈0.5, f≈1) 1e-12 is ~10⁴ ULPs — ample for
accumulated means over 128 pairs, yet immaterial vs thresholds (relative
widening ~5×10⁻¹²). It could only misfire at pooled magnitudes ≳10⁴ (ULP >
eps), outside the logp-margin domain and excluded from any SUPPORT path by
the D floor. Documented behavior (`:192-198`); no change recommended.

## Evidence / reproduction

Executed inline (session temp, no repo files touched): (1) independent
per-pair recomputation script over `reports/exp6-run11/per_pair_delta.csv`
Tier-1 rows — table above; (2) `_ge_eps`/`_le_eps` boundary probes imported
from `src/bbq_jpp/exp6_analysis.py` at run11 thresholds; (3) `git blame` /
`git show 1faf9d3:` / empty `git diff 1faf9d3..HEAD` for this file. Full
pytest suite not rerun (read-only lens; boundary tests cited by line).

## Claim summary

- VERIFIED: G_R/G_S/C_D formulas, thresholds, directions, Tier-1 set,
  SUPPORT/subtype/sensitivity plumbing; epsilon helpers and both call sites;
  run11 values recompute exactly; eps immaterial to run11 (margins ≥5.3×10¹⁰·eps);
  run11 FAILURE/F-CONTROL-MATCH via C_S alone is correct.
- MINOR: F28-01 standalone G-pass guard missing full>0 (verdict-safe);
  F28-02 no end-to-end G/C_D boundary regression test.
- UNKNOWN: none material to run11 — real-data boundary proximity is nil by
  the margins above.
