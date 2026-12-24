# RV3-F4 — Re-review of overlap fixes against R3-C5

Check date: 2026-12-09. Reviewer: independent F4 re-review (read-only source review; no subagents). Repository HEAD: `7caa069da26d17dde109444a8823dc4e66fb9faf`.

Evidence labels: **VERIFIED** = read from cited code or reproduced locally; **INFERRED** = consequence of verified code plus the frozen definition; **UNKNOWN** = requires held-out artifacts or pending F3 integration.

## Overall overlap sign-off: **FAIL**

The primary **Exp-1 C1-frame span metrics and shared-draw Haar null pass** this re-review. Overall frozen overlap sign-off nevertheless fails because the analysis script does not compute the frozen S3 cone quantity on the current runner artifact: the runner saves QR-orthonormalized `Qv`, and the script explicitly uses those columns as cone rays. Exact NNLS on a rotated/sign-changed frame is not NNLS on the official atom cone. This is the same class of publication blocker identified by R3-C5 M1, although the underlying `cone_capture_2atom` solver itself is now correct.

A narrow sign-off for primary span overlap + null would be **PASS**. The binary overall verdict includes the frozen secondary NNLS result and is therefore **FAIL** until the raw-atom cone interface is preserved or the result is explicitly downgraded and excluded from S3 reporting.

## Reviewed revisions

| File | SHA256 |
|---|---|
| `src/bbq_jpp/overlap.py` | `0149046882e752de0d4e21692803cb54694df98619b1b828141dc156f7b3d575` |
| `tests/test_overlap.py` | `8a6efa53280ac6e3ca538380665f697d5adfb5046881e396ab1a72ea57601d4d` |
| `scripts/overlap_analysis.py` | `ed0b7e834669d1721369b3a1725e1ad6569ed482740fb326221eb0809efb409e` |
| `src/bbq_jpp/exp6_runner.py` | `cf7feebb79b5199e977b5375996ae23105261ae7c69302bdc7792645376d0968` |
| `tests/test_overlap_analysis.py` | `ef029329b9c2076db0ffcc0d6d9da2d3d264089aa98c2d723040a57606035ba9` |
| `tests/test_exp6_runner.py` | `f79f9b1d7230477d0e77f288bbac2d2ed4ed6a27040e1dddc11443abbd0f9a0e` |

Additional context: `research/exp6/r3-c5-overlap.md`, `research/exp6/SYNTHESIS-FREEZE.md:11,55,75`, `research/exp6/w1-03-jspace-semantics.md:131,145-151`, `research/exp6/w1-10-overlap-math.md:284-317`, `research/exp6/p7-report-notes.md:34-35`, and `reports/06-minimal-subspace-curve.md:252-283`.

## Finding status

| R3-C5 finding | Status | Re-review conclusion |
|---|---|---|
| M1 — clipped-pinv “cone capture” | **PARTIAL** | Library active-set NNLS is correct; end-to-end S3 artifact semantics remain **OPEN** because the script projects onto saved `Qv`, not official raw atoms. |
| B1 — shared-frame Haar null absent | **CLOSED** for primary J/J++ analysis | One Haar `U` is used for every pair in a replicate; same-seed per-lens calls share `U`; combined and J−J++ draws are correct. Independent loop MC agrees to floating-point precision. |
| M2 — gain-aware sensitivity absent | **PARTIAL** | Runner now emits `J_gainaware`/`JPP_gainaware`; script aggregates present groups with separate denominators. Missing/partial gain coverage and report-null wiring remain F3/interface residuals. |
| m2 — participation ratio called rank | **CLOSED** for current reporting | Library and report explicitly distinguish participation ratio from numerical rank. Legacy `effective_rank` key remains an alias, not evidence of numerical rank. |
| m3 — “J-space” residue | **PARTIAL** | Production labels and report wording are correct; three cited source-note residues remain unchanged. No current report overclaim found. |

## 1. NNLS exactness — solver CLOSED, pipeline S3 OPEN

### Library verification (VERIFIED)

`cone_capture_2atom` (`src/bbq_jpp/overlap.py:923-1056`) enumerates the empty set, both singleton rays, and the both-active set. For a convex two-variable nonnegative least-squares problem, the optimum lies on one of those faces. Singleton candidates are re-solved rather than clipped from the unconstrained pair solution (`:1016-1026`). The both-active candidate uses the closed-form normal-equation solution when the Gram determinant is safely positive and least squares otherwise (`:1028-1039`), then admits only nonnegative solutions up to tolerance (`:1038-1050`). The empty candidate guarantees a feasible residual baseline, so the resulting capture is bounded in `[0,1]` (`:1013-1014,1052`).

Degenerate cases inspected and exercised:

- **Right-angle atoms:** independent Gram matrix; singleton/both-active logic gives the analytic mixed-sign capture `0.5` for `u=(1,−1)` against `I₂`.
- **Obtuse cone:** negative atom cosine is handled by the signed `g01`; an atom ray returns capture `1`.
- **Parallel/antiparallel atoms:** singular both-active branch falls back to least squares; singleton rays still enumerate the feasible cone faces exactly.
- **Zero atom(s):** zero-diagonal singleton rays are skipped; zero Gram falls back without a divide-by-zero.
- **Zero learned columns:** exactly zero columns are excluded and counted via `return_zero_count`; an all-zero `U` raises rather than returning a fabricated mean (`:998-1007`).

Independent numeric check: 1,530 random cases against SciPy 1.16.3 `scipy.optimize.nnls`, including right-angle, obtuse, near-parallel (`cos=0.999`), antiparallel, zero-first-atom, zero-second-atom, and all-zero-atom frames. Maximum absolute capture error was `7.771561172376096e-16`. The R3-C5 counterexample now returns `0.0`, versus the old clipped-pinv value above 3.

Regression coverage exists at `tests/test_overlap.py:661-675,717-756`: the original counterexample, zero columns, random near-parallel atoms, and bounds fuzzing. The combined targeted suite passed: **104 passed in 24.87s** (`tests/test_overlap.py tests/test_overlap_analysis.py tests/test_exp6_runner.py`).

### Pipeline verification (VERIFIED — blocking)

The current runner saves **orthonormalized frames**, not raw official atoms:

- `src/bbq_jpp/exp6_runner.py:1350-1356`: `official_unit_atoms(...) -> orthonormalize_atoms(...) -> fp32 Qv`; gain-aware frames are handled identically.
- `scripts/overlap_analysis.py:724-725`: cone capture receives `q_raw` (learned frame) and `frame["saved"]` (the runner's saved `Qv`).
- The script itself warns at `:42-46` that with the current runner “the cone rays are those `Qv` columns.”

That caveat is mathematically decisive: QR changes both orientation and the positive cone unless the raw atoms happen already to be orthonormal with compatible signs. Reproduced counterexample:

```text
v1 = (1,1,0)/sqrt(2), v2 = (1,0,0)
raw official-atom NNLS capture of v1 = 1.0
runner Qv = [[-0.70710678, -0.70710678],
             [-0.70710678,  0.70710678],
             [ 0,          0        ]]
script cone capture of v1 against saved Qv = 0.0
```

Thus the script's output is exact NNLS for a different cone. Its metadata string “exact 2-atom NNLS capture on saved frame columns as supplied” (`scripts/overlap_analysis.py:940`) is truthful but is **not** the frozen S3 estimand over official atoms. The report skeleton currently calls for “2-atom NNLS cone capture” without this artifact caveat (`reports/06-minimal-subspace-curve.md:280-283`), so the distinction must not be lost during report filling.

**Required before PASS:** save raw official/gain-aware atoms separately from span `Qv` and pass the raw atom matrix to S3; or relabel the current result as “NNLS capture on the QR-frame cone,” never as frozen S3, and do not publish it as the §9.14 cone result. Add an end-to-end nonorthogonal raw-atom regression through runner serialization + `overlap_analysis.py`; current runner tests assert keys/dtype, not this cone-preservation contract (`tests/test_exp6_runner.py:685-718`).

## 2. Shared-draw null correctness — CLOSED for primary analysis

### Code inspection (VERIFIED)

`shared_haar_null` (`src/bbq_jpp/overlap.py:401-572`) draws one Gaussian `[d,k]` matrix and reduced QR per replicate (`:541-546`). Every frame is multiplied by that same `U^(b)`. Exact duplicate frames are grouped with count weights (`:517-533`); this is an algebraic optimization, not independent resampling. For group `g`, the stacked block is scaled by `sqrt(count_g/(N*r_g))`, so the squared Frobenius norm equals the unweighted mean of per-pair recalls, including mixed `r_i` (`:527-546`).

The script calls the null separately for J and J++ with the same seed (`scripts/overlap_analysis.py:777-797`). Because each replicate's Haar draw depends only on `(d,k,B,seed)`, not on the frame list, both lens calls use the same `U` sequence. The combined null is the pair-count-weighted draw average (`:798-809`), and the difference null subtracts the paired draws (`:810-826`). This is the frozen shared-draw construction, not the invalid practice of reusing one random `r`-frame against different fixed `Qv` sets.

### Independent numeric check (VERIFIED)

I implemented a separate loop MC with no stacked weighted matrix: for each replicate, draw one `[d,k]` Gaussian, QR it once, explicitly compute every `||UᵀQv_i||²/r_i`, then average. With `d=12, k=3, B=257`, five frames (including a duplicate and mixed ranks), seed `8675309`:

- max absolute difference, independent loop vs library stacked implementation: `1.6653345369377348e-16`;
- max absolute difference, count-weighted separate-lens draws vs one concatenated call: `1.110223024625156e-16`;
- max absolute difference for paired J−J++ draw sequences: `2.220446049250313e-16`;
- null mean minus `k/d`: `-0.0008110807438285739` (MC error at this small run);
- 20 repeats of one frame: variance ratio to one frame `1.0`; ratio to the incorrect `Var(R)/20` value `20.0`.

This independently confirms both the shared-draw covariance behavior and the script's cross-lens pairing argument. Existing tests cover identical-frame variance inflation, chunk invariance, mixed ranks, same-seed lens equivalence, and difference structure (`tests/test_overlap.py:333-402`; `tests/test_overlap_analysis.py:177-209`).

### Residual interface caveats (non-blocking for current primary script)

- `_shared_null_draws` catches any library exception and silently falls back to the local implementation, recording `local_shared_haar_null_fallback` in metadata (`scripts/overlap_analysis.py:206-241,775-789,929-934`). The fallback is algebraically correct; the exception itself is not surfaced.
- `aggregate_overlap` accepts a precomputed null mapping without checking that its frame population matches the records (`src/bbq_jpp/overlap.py:763-826`). The reviewed script constructs matching populations itself, so this is an API footgun rather than a current numerical error.
- Gain-aware groups receive aggregates but no Haar null in `scripts/overlap_analysis.py:781-826`; see the next section.

## 3. Gain-aware handling — PARTIAL; F3/interface flag

**VERIFIED implemented:** `build_overlap_frames` detects `unit_atoms` and saves `J_gainaware`/`JPP_gainaware` alongside official no-gain frames (`src/bbq_jpp/exp6_runner.py:1334-1356`). The analysis script recognizes those keys (`scripts/overlap_analysis.py:389-397`), computes separate `by_k`/`by_lens` aggregates (`:717-771,830-835`), and reports per-group analyzed/missing/exclusion counts and `r_eff` counts (`:883-905`). A wholly absent gain-aware sensitivity triggers a warning (`:701-704`).

**F3/interface residuals:**

1. The runner checks only that both mates have tokens; it does not assert equal unordered mate token sets (`src/bbq_jpp/exp6_runner.py:1343-1350`). This remains the R3-C5 M3 audit requirement and should be closed with F3, not silently assumed.
2. Gain-aware availability is all-or-nothing at adapter level in metadata; there are no gain-specific unrepresentable/degenerate exclusion counts. The script can reconstruct counts for groups present in the file, but cannot explain a group that was never saved beyond the runner's availability list.
3. If only one gain-aware lens is present, `gainaware_present=True` suppresses the “sensitivity skipped” warning even though the other lens is absent (`scripts/overlap_analysis.py:701-704`). Exact missing counts are emitted only for `present_groups` (`:889-905`), so the absent gain lens is not represented in `by_group`.
4. The report skeleton's gain-aware rows include a shared-null column (`reports/06-minimal-subspace-curve.md:273-278`), but the script computes nulls only for `PRIMARY_GROUPS` (`:781-826`). Either compute gain-aware shared nulls or mark those cells not applicable; do not leave the interface ambiguous.

These items do not alter the verified primary no-gain span/null calculations, but gain-aware reporting is not fully signed off.

## 4. “J-space” wording — PARTIAL

**VERIFIED clean:** production module label (`src/bbq_jpp/overlap.py:6`), script label/docstring (`scripts/overlap_analysis.py:24-32,88`), freeze claim ladder (`research/exp6/SYNTHESIS-FREEZE.md:55`), and current report (`reports/06-minimal-subspace-curve.md:252-258`) all use **“Exp-1 C1-frame overlap”** and explicitly prohibit “J-space overlap.” No report claim that span containment implies cone membership was found.

**VERIFIED residue:** the originally cited source notes remain:

- `research/exp6/w1-04-exp1-inventory.md:226,236` — defines the “Exp-1 J-space split” as `span(V)`;
- `research/exp6/w1-06-runtime-reuse.md:196` — calls `span(V)` a “J-space frame”;
- `research/exp6/w1-10-overlap-math.md:312` — calls plain J atoms the literal “J-space” of the mission, despite the correct prohibition at `:315-317`.

No current report reuses those phrases, so this is a documentation hygiene residual rather than a demonstrated result overclaim. Scrub before those notes are reused.

## 5. Spectrum interpretation — CLOSED for current reporting

`j_spectrum_report` explicitly defines `effective_rank` as an alias for the singular-value participation ratio and states that it is not numerical rank, full-rank evidence, or cone dimensionality (`src/bbq_jpp/overlap.py:846-868,900-915`). The report notes and report skeleton both require the participation-ratio label and prohibit numerical-rank claims without a frozen tolerance (`research/exp6/p7-report-notes.md:35`; `reports/06-minimal-subspace-curve.md:267-268`).

Reproduced the R3-C5 diagnostic: ten singular values `1`, 247 values `1e-8`, and 2,303 zeros give participation ratio `10.000004940000586`, numerical rank `257` at relative tolerance `1e-12`, and `energy_rank_90=10`. Therefore no rank conclusion follows from participation ratio alone. The legacy JSON key `effective_rank` remains, but its documented meaning and current report wording are correct. Freeze line 11 still says “effective rank”; treat that as participation ratio, not a new rank measurement.

## Minimum actions for overall PASS

1. Preserve raw official and gain-aware atom matrices alongside span `Qv`; run S3 NNLS on raw atoms. Add a nonorthogonal end-to-end regression. Alternatively, explicitly downgrade and exclude the QR-frame cone statistic from frozen S3 reporting.
2. Close or explicitly assign the gain-aware interface residuals to F3: mate-token equality, per-gain exclusion accounting, partial-lens warning, and whether gain-aware nulls are required by the report table.
3. Keep primary results labelled “Exp-1 C1-frame overlap”; retain the participation-ratio qualification and scrub the three source-note “J-space” residues before reuse.

No held-out numerical overlap result was evaluated in this re-review; actual effect sizes, p-values, and run-specific denominators remain **UNKNOWN** until a collected run is analyzed.
