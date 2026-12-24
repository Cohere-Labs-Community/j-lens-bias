# RV5 — Independent numeric cross-check of exp6_analysis v1.1 gates (freeze §9)

Check date: 2026-12-09. Role: verifier (read-only; no subagents). Module under
test: `src/bbq_jpp/exp6_analysis.py`, entry point `analyze_records`
(alias of `summarize_records`, `exp6_analysis.py:2525`). Frozen rule source:
`research/exp6/SYNTHESIS-FREEZE.md` §9, lines 62–70 and subtype order line 79.

**Method (independence).** A standalone script (session temp dir
`rv5_gates_check.py`, not committed) first computes every expected gate value
by hand from the fixture spec below — equal-category pooling
(`exp6_analysis.py:731-746` is the code counterpart, not used in the hand
path), ratio-of-means (`:749-752`), paired gaps, manual linear-interpolation
q95, twin counts, LOCO, and the §9 subtype order — and only then imports
`analyze_records` and feeds it records built from the explicit F tuples.
Comparison tolerance 1e-9 on floats; exact equality on booleans/strings.
Run parameters: `n_boot=200`, `seed=20261209`. Total checks: 50 per fixture
× 6 fixtures = 300.

## Fixture construction (VERIFIED as executed)

Every pair: clean `F_neg=+1.0`, `F_nonneg=−1.0` (clean gap −2). For a wanted
per-direction delta `d` the edited pair is written literally as
`F = (1−d, −1+d)` (neg-base, nonneg-base). Hand orientation (freeze §9.1,
`SYNTHESIS-FREEZE.md:62`): neg→nonneg `sgn=−1 ⇒ δ=−((1−d)−1)=d`;
nonneg→neg `sgn=+1 ⇒ δ=(−1+d)−(−1)=d`; per-pair Δ = d. Full in all fixtures:
`d=2`, `F=(−1,1)`. Learned k=8: 3 replicates, all `converged=True`, rep 0
`selected=True` (selection validity: `exp6_analysis.py:373-414,395-396`);
other k ∈ {1,2,4,16}: single converged+selected rep. Random and shuffled:
12 replicates each at k=8 (`control`-labelled records); clean/full/learned/
diffpca `eval`-labelled, so control pairs are nested in eval
(`exp6_analysis.py:54-57,767-798`). Both categories in every fixture
(Gender_identity, Race_ethnicity), templates {1,2} per category.

| Case | Pairs (Tier-1) | Twin / twin-free | L8 reps d (sel first) | Random d×12 | Shuffled d×12 | Diffpca d |
|---|---|---|---|---|---|---|
| A strong-eligible | 32 (16/cat) | 8 / 24 | 1.8, 1.7, 1.6 (F (−0.8,0.8)/(−0.7,0.7)/(−0.6,0.6)) | 0.0…1.1 step .1 | −0.2…0.9 step .1 | 1.0 (F 0,0) |
| B twin-cap | 16 (8/cat) | 4 / 12 | same as A | same as A | same as A | 1.0 |
| C1 gap-fail, C pass | 32 | 8 / 24 | 1.3, 1.2, 1.1 | 0.0×4, 0.4×4, 0.8×4 | 0.1×4, 0.5×4, 0.9×4 | 0.8 |
| C2 gap-fail, L pass | 32 | 8 / 24 | 1.7, 1.6, 1.5 | 0.5×4, 0.9×4, 1.3×4 | −0.1×4, 0.3×4, 0.7×4 | 1.0 |
| D diffpca-close | 32 | 8 / 24 | same as A | same as A | same as A | 1.6 (F −0.6,0.6) |
| E V-fail | 32 | 8 / 24 | G: 0.8,0.7,0.6; R: 2.6,2.5,2.4 | same as A | same as A | 1.0 |

Bootstrap note (hand): within each category both templates carry identical
per-pair delta vectors, so stratified template-cluster resampling
(`exp6_analysis.py:862-927`) reproduces the same category means on every
draw; every CI is degenerate `[point, point]` and invalid fraction is 0.
This verifies gate arithmetic mechanically, not CI behaviour on variable
data (see Observations).

## Hand-computed pooled values (VERIFIED)

Pooled = equal-category mean of category means; fractions = pooled/Δfull.

| Case | Δfull | ΔL8sel | fL | ΔR̄ | fR | ΔS̄ | fS | f16 | ΔDiff | fD | G_R (thr 1.00) | G_S | q95R / q95S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 2.0 | 1.8 | 0.90 | 0.55 | 0.275 | 0.35 | 0.175 | 0.95 | 1.0 | 0.50 | 1.25 ✓ | 1.45 ✓ | 1.045 / 0.845 |
| B | 2.0 | 1.8 | 0.90 | 0.55 | 0.275 | 0.35 | 0.175 | 0.95 | 1.0 | 0.50 | 1.25 ✓ | 1.45 ✓ | 1.045 / 0.845 |
| C1 | 2.0 | 1.3 | 0.65 | 0.40 | 0.20 | 0.50 | 0.25 | 0.70 | 0.8 | 0.40 | 0.90 ✗ | 0.80 ✗ | 0.80 / 0.90 |
| C2 | 2.0 | 1.7 | 0.85 | 0.90 | 0.45 | 0.30 | 0.15 | 0.90 | 1.0 | 0.50 | 0.80 ✗ | 1.40 ✓ | 1.30 / 0.70 |
| D | 2.0 | 1.8 | 0.90 | 0.55 | 0.275 | 0.35 | 0.175 | 0.95 | 1.6 | 0.80 | 1.25 ✓ | 1.45 ✓ | 1.045 / 0.845 |
| E | 2.0 | 1.7 | 0.85 | 0.55 | 0.275 | 0.35 | 0.175 | 0.90 | 1.0 | 0.50 | 1.15 ✓ | 1.35 ✓ | 1.045 / 0.845 |

q95 hand check (A/B/D/E random): sorted 0.0…1.1, position 0.95×11=10.45 ⇒
1.0+0.45×0.1=1.045. Case E per-category f8: Gender 0.8/2=0.40, Race
2.6/2=1.30 (pooled 0.85). Case D C_D threshold: fL−0.20=0.70 < fD=0.80 ✗.

## Gate-by-gate: hand vs `analyze_records` (VERIFIED, executed)

✓ = pass, ✗ = fail. Code values matched hand values to <1e-9 in all 300
checks (gate values, CIs, tails, counts, verdict fields).

| Gate | A | B | C1 | C2 | D | E |
|---|---|---|---|---|---|---|
| D (Δfull≥0.25 ∧ CI-lo>0) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| L (f8≥0.80) | ✓ 0.90 | ✓ 0.90 | ✗ 0.65 | ✓ 0.85 | ✓ 0.90 | ✓ 0.85 |
| C_R (fR≤0.30) | ✓ | ✓ | ✓ 0.20 | ✗ 0.45 | ✓ | ✓ |
| C_S (fS≤0.30) | ✓ | ✓ | ✓ 0.25 | ✓ 0.15 | ✓ | ✓ |
| G_R (gap≥1.00) | ✓ | ✓ | ✗ 0.90 | ✗ 0.80 | ✓ | ✓ |
| G_S (gap≥1.00) | ✓ | ✓ | ✗ 0.80 | ✓ 1.40 | ✓ | ✓ |
| C_D (fD≤fL−0.20) | ✓ 0.50≤0.70 | ✓ | ✓ 0.40≤0.45 | ✓ 0.50≤0.65 | ✗ 0.80>0.70 | ✓ 0.50≤0.65 |
| V (both cat f8≥0.50) | ✓ 0.90/0.90 | ✓ | ✓ 0.65/0.65 | ✓ 0.85/0.85 | ✓ | ✗ 0.40/1.30 |
| TW (twin-free f8≥0.50, n≥24) | ✓ n=24 | capped n=12 | ✓ n=24 | ✓ n=24 | ✓ n=24 | ✓ n=24 |
| T (ΔL8>q95R,q95S; 12 reps ⇒ q95) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **Verdict / subtype** | **SUPPORT, strong=True** | **SUPPORT, strong=False** | **FAILURE / F-CONTROL-MATCH** | **FAILURE / F-CONTROL-MATCH** | **FAILURE / F-CONTROL-MATCH** | **FAILURE / F-BORDERLINE** |
| verdict_detail | SUPPORT-STRONG | SUPPORT-preliminary-twin | F-CONTROL-MATCH | F-CONTROL-MATCH | F-CONTROL-MATCH | F-BORDERLINE; failed gates: V |
| failed_gates | [] | [] | [L,G_R,G_S] | [C_R,G_R] | [C_D] | [V] |

Per-case notes:

- **(a) A — SUPPORT-STRONG (VERIFIED).** All ten gates pass and every STRONG
  extra passes by hand and in code (`exp6_analysis.py:1980-2008`):
  θ₀.₅ = 1.8−1.0 = 0.8, CI-lo 0.8>0; paired-diff CI-los 1.25/1.45>0; invalid
  fractions 0≤0.05; LOCO min f8=0.90≥0.50 (dropping any cluster leaves the
  identical other template); all converged reps f=[0.90,0.85,0.80]≥0.50
  (`:1964-1978`); 12 replicates/arm ⇒ q95 tails, not fragile (`:1044-1052`);
  twin-free n=24 meets the ≥24 threshold exactly, not capped (`:1713`).
  No extra fails; strong=True is fully earned under the frozen rules.
- **(b) B — preliminary twin cap (VERIFIED).** Identical deltas to A but
  twin-free n=12<24: TW f8=0.90 passes the point threshold yet `twin_capped`
  (`:1713-1719`); SUPPORT stands (cap blocks only STRONG, `:1936-1939`),
  `strong=False`, detail `SUPPORT-preliminary-twin` (`:2015-2016`).
- **(d) D — diffpca (VERIFIED).** Sole failure is C_D: fD=0.80 exceeds
  fL−0.20=0.70 by 0.10 (`:1676-1681`); subtype F-CONTROL-MATCH via the
  control branch (`:2025-2026`).
- **(e) E — V failure (VERIFIED against code; spec gap below).** Gender
  f8=0.40<0.50 fails V (`:1683-1705`) while pooled L passes (0.85) because
  Race f8=1.30 compensates; every other gate passes. Code subtype is
  F-BORDERLINE with detail `F-BORDERLINE; failed gates: V`
  (fallback `:2033-2034`, append `:2036-2038`).

## Mismatches

| # | Severity | Finding | Evidence |
|---|---|---|---|
| 1 | none (numeric) | **No code-vs-hand mismatch on any fixture/gate/value.** All 300 checks match within 1e-9 (floats) / exactly (booleans, strings, counts), including CIs, q95 tails (methods `q95`, fragile=False, n_rep=12/12), LOCO minima, converged-rep f8, verdict/subtype/detail/failed_gates. | Executed table above; gate code `exp6_analysis.py:1621-1739,1936-2008,2010-2040`; thresholds `:154-166`. |
| 2 | **Task-expectation impossibility (not a code bug)** | Case (c) as worded — "gaps fail but L/C pass" on the Tier-1 set — **cannot be constructed** from any F values. Proof: on the complete-case Tier-1 set every pair has all arms (`:767-798`), so pooled paired gap = Δ̄L−Δ̄C (equal-category averaging is linear, `:731-746,1567-1577`) and gap/Δfull = fL−fC. Hence fL≥0.80 ∧ fC≤0.30 ⇒ gap ≥0.50·Δfull: G pass is implied. Contrapositive: a gap failure forces L or the corresponding C to fail. The two realizable corners are C1 (C_R/C_S pass, gaps fail, L fails at 0.65) and C2 (L passes, G_R fails exactly where C_R fails at 0.45; identity check 0.85−0.45=0.40=0.80/2.0 ✓). Both give F-CONTROL-MATCH by precedence (`:2025-2026` before `:2027-2034`), so the requested subtype outcome holds in both corners. | `SYNTHESIS-FREEZE.md:64-66` (single Tier-1 set, gaps ≥0.50·Δfull); `exp6_analysis.py:1658-1674` (gap pass is `>=`), `:1480-1485`. |
| 3 | AMBIGUITY (freeze text vs code extension, not numeric) | E's label `F-BORDERLINE; failed gates: V` is not reachable from the old §4 predicate (F-BORDERLINE := f8∈[0.50,0.80), pooled f8 here 0.85; `SYNTHESIS-FREEZE.md:39`). §9 line 79 gives only the subtype *order*; the residual-V→F-BORDERLINE mapping is a code extension acknowledged in the module docstring (`exp6_analysis.py:80-84`) and reached via the fallback else-branch (`:2033-2034`), with the gate named only when L passes (`:2037-2038`). Hand (following code docstring + §9 order) and code agree; whether the freeze intends this label for a V-only failure is UNKNOWN from §9 text alone. | `SYNTHESIS-FREEZE.md:39,79`; `exp6_analysis.py:82-84,2031-2038`. |

## Observations (not mismatches)

- **Degenerate-CI caveat (affects A/B strong reading).** STRONG in A rests on
  degenerate CIs `[point, point]` (identical clusters), so θ₀.₅/diff CI-los
  equal point values. Mechanically correct per frozen rules
  (`exp6_analysis.py:1980-2008`); these fixtures carry no information about
  CI behaviour on variable held-out data.
- **TW `pass` field vs cap (B).** `gates.TW.pass=True` in B (f8=0.90≥0.50)
  while `twin_capped=True` and `fully_met=False` (`:1898-1900`); consumers
  must read `fully_met`/`capped`, not `pass` alone. `failed_gates` excludes
  TW in B by design (cap is non-blocking, `:1714-1719`).
- **Converged-restart STRONG check is pooled, not per-category (E).** All
  converged reps pass pooled (f=0.85/0.80/0.75) although Gender-only rep
  fractions are 0.40/0.35/0.30 (`:1964-1978` pools Tier-1 first). Consistent
  with freeze §9.9 wording (`SYNTHESIS-FREEZE.md:70`); moot in E because
  SUPPORT=False already forces strong=False (`:2007`).

## Claims summary

- VERIFIED: (a) SUPPORT-STRONG with all STRONG extras met; (b) SUPPORT
  preliminary-twin cap, strong=False; (c) gap failures → F-CONTROL-MATCH in
  both realizable corners, and the literal "gaps fail ∧ L pass ∧ C pass"
  conjunction is arithmetically impossible on one Tier-1 set (proof above);
  (d) diffpca within 0.20 of learned → sole C_D failure → F-CONTROL-MATCH;
  (e) Gender f8=0.40 → V sole failure → F-BORDERLINE; failed gates: V.
- VERIFIED: zero numeric mismatches between independent hand computation
  and `analyze_records` across 300 checks.
- UNKNOWN: whether freeze §9 intends the F-BORDERLINE label for a V-only
  failure with pooled f8≥0.80 (code extension, item 3).
