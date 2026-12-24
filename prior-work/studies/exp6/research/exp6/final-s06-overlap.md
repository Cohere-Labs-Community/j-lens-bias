# S06 critical review — overlap definitions, shared null, NNLS, J24 spectrum, run-11 interpretation

**Status: COMPLETE_WITH_MINOR_REPORTING_FINDINGS.**
Check date: 2026-12-12. Read-only review; no subagents. The only repository file written by this review is this deliverable.

## Bottom line

**Yes: “near-null, no J-space claim” is the right reading of run-11's overlap results.** The k=8 J recall is 0.0070129 versus shared-Haar mean 0.0031270 (2.24×; 95th percentile 0.0038202), while J++ recall is 0.0042065 (1.35×). This is a statistically detectable but **small absolute, diffuse Exp-1 C1-frame alignment**, not containment and not evidence of membership in the paper's sparse nonnegative J-space cone. The correct report wording is already substantially present at `reports/06-minimal-subspace-curve.md:172-190,228-232`.

No blocking numerical defect was found in the headline span statistic, its shared-draw null, or the ordinary-domain NNLS solver. Reporting qualifications remain: the null is isotropic rather than structure-preserving; the required shuffled-label overlap comparator is absent; J24's `effective_rank` is a participation ratio; and the spectrum sentence should not use that scalar as a numerical-rank conclusion.

## Snapshot and evidence labels

Repository HEAD at review: `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`. Unrelated working-tree changes were left untouched.

- `src/bbq_jpp/overlap.py`: SHA256 `bef0646897ccccc19799df819b81fc12fbb1257c61fb99d401c689a9d6ec7203`.
- `scripts/overlap_analysis.py`: SHA256 `3e3db3d50ccb4e030703d407061f3fe71501504ebf0f20017d41db641203dc9e`.
- `reports/exp6-run11/overlap_summary.json`: SHA256 `8e71d270d71726fef238047f664d361577b3e2a8a97320392145d8d5d280a1c7`.

**VERIFIED** = read from cited code/artifacts or reproduced in this review. **INFERRED** = interpretation of verified evidence. **UNKNOWN** = raw artifacts or runtime behavior not available here. Raw `runs/**/overlap_frames.pt` and `subspaces.pt` were not present under the local `runs/` tree, so this review verifies the committed summary's internal consistency and independently tests the implementation, but does **not** recompute the real-frame null from raw tensors.

## 1. Principal-angle recall and precision — VERIFIED correct

For orthonormal learned `Q [d,k]` and Exp-1 span basis `Qv [d,r]`:

- `S = ||QᵀQv||_F² = Σ cos²θ_j = tr(P_Q P_v)`.
- Recall `R = S/r` is the fraction of the **Exp-1 frame** captured by the learned span.
- Precision `P = S/k` is the fraction of the **learned span** captured by the Exp-1 frame.
- Here every analyzed frame has `r_eff=2`, so recall is exactly `S/2`; k=8 precision is exactly `S/8`.

Implementation: `src/bbq_jpp/overlap.py:269-320`; saved-record construction: `scripts/overlap_analysis.py:938-967`; definitions: `reports/exp6-run11/overlap_summary.json:1301-1308`. The summary has 8,680 records = 434 pairs × 4 lens/gain groups × 5 ranks. All 8,680 records satisfy `recall=S/r_eff` and `precision=S/k_eff` exactly at stored floating-point precision; all have `r_eff=2`.

Independent probe: 100 random projector cases across `(d,k,r)=(8,3,2),(8,2,5),(8,8,3),(3,1,2),(3,3,3)` agreed with directly formed `tr((QQᵀ)(QvQvᵀ))` and the normalized formulas to maximum absolute error **1.78e-15**.

**Interpretation guard.** At k=8, even perfect containment of the 2-frame gives recall 1 but precision only `2/8=0.25`; therefore low precision is mechanically expected and is not itself evidence of failure. Recall is the meaningful containment diagnostic. Neither span metric is cone membership, because span overlap ignores nonnegativity and the full-vocabulary sparse dictionary (`research/exp6/SYNTHESIS-FREEZE.md:11,55`; `w1-03-jspace-semantics.md:133,151,159`).

## 2. Shared-draw Haar null and variance — VERIFIED implementation; real-frame recomputation UNKNOWN

`shared_haar_null` (`src/bbq_jpp/overlap.py:425-596`) draws one Haar learned `U^(b)` per replicate and applies it to every actual pair frame. Exact duplicate frames are weighted with `sqrt(count/(N r))`, which algebraically preserves the unweighted per-pair mean (`:541-570`). The variance trap is correctly handled: identical frames retain single-frame variance rather than gaining a fictitious `1/sqrt(N)` reduction.

Independent probe on 6 frames with repeats, `d=64,k=4,r=2,B=4000`:

- Same-seed explicit per-replicate/per-frame loop versus function draws: max absolute difference **5.55e-17**.
- Empirical variance **3.389155e-4** versus independent covariance formula **3.331615e-4** (ratio 1.023, MC-scale agreement).
- MC mean 0.0627773 versus theory 0.0625.

Targeted tests: `tests/test_overlap.py -k "cone_capture or spectrum or shared"` → **29 passed, 32 deselected** (13.70 s).

Run-11 wiring calls J and J++ separately with the same seed and identical draw shape (`scripts/overlap_analysis.py:1037-1061`), so both receive the same Haar `U^(b)` sequence; their paired difference is valid (`:1091-1106`). B=9999, seed 20261209, chunk 256 (`overlap_summary.json:1353-1356`).

The k=8 empirical null means pass the analytic implementation gate:

| Lens | MC mean | Theory k/d | Error / aggregate SD | Aggregate SD | Naive single-frame SD/√434 | Inflation |
|---|---:|---:|---:|---:|---:|---:|
| J | 0.00312702 | 0.003125 | 0.0053 | 0.00038415 | 0.00005292 | 7.26× |
| J++ | 0.00312503 | 0.003125 | 0.0001 | 0.00029581 | 0.00005292 | 5.59× |

**VERIFIED arithmetic / INFERRED dependence:** using the analytic single-frame variance at `d=2560,k=8,r=2`, the reported aggregate variances imply variance-equivalent sample sizes of only 8.24 (J) and 13.89 (J++), not 434. This is consistent with the documented shared-frame/repeated-atom covariance problem. Treating 434 as independent would substantially overstate precision. The summary's aggregate SDs, not `single-frame SD/√N`, are the relevant Haar-null scale.

**Limits.** A Haar null asks whether overlap exceeds an isotropic random subspace. It does not test bias-specific alignment when both learned and atom frames inherit activation anisotropy. `w1-10-overlap-math.md:258-270` requires shuffled-label overlap as a mandatory co-reported comparator. The committed overlap summary contains no shuffled/control overlap comparator (top-level sections are only `by_k`, `by_lens`, `cone`, `denominators`, `gainaware`, `meta`, `null`, `per_pair`). Thus “exceeds Haar” must not be paraphrased as “bias-specific.” This does not alter the conservative near-null wording, and the separate failed shuffled interchange gate further discourages specificity language.

The ten primary one-sided p-values are unadjusted in the artifact. All are ≤0.0036; even a conservative Bonferroni/Holm correction over the pre-registered 10 tests would remain below 0.05, so multiplicity does not change the qualitative reading. It should nevertheless be labelled “unadjusted” if those p-values are quoted.

## 3. Exact two-atom NNLS cone — VERIFIED in production domain

`cone_capture_2atom` (`src/bbq_jpp/overlap.py:947-1080`) enumerates `{}`, `{1}`, `{2}`, `{1,2}`, re-solves each active set, checks nonnegativity, and minimizes residual. It is not clipped pinv; capture is `1-residual²/||u||²`, clipped to `[0,1]`. This matches the frozen S3 estimand (`SYNTHESIS-FREEZE.md:75`; `w1-03-jspace-semantics.md:151`).

Independent review probes:

- 300 random/degenerate cases versus SciPy `nnls`, including near-parallel, opposite, and zero atoms: maximum absolute capture difference **3.33e-16**.
- Historical counterexample (`cos=0.999`, `q ∝ v1−1.5v2`): exact solver **0.0**, closing the old clipped-pinv value ≈3.95.
- All 8,680 saved cone values are within `[0,1]` (observed range 0 to 0.0309945); all 8,680 use `cone_rays_source="raw_atoms"`, with zero Qv fallbacks (`overlap_summary.json:1295-1299`).

Known robustness caveat, not implicated by these unit-scale production results: Gram-form solving can lose the cancelling direction for extremely near-antiparallel rays or extreme scales (`research/exp6/m50-26-nnls.md:36-43`). Real atom cosines were not available for this review, so that edge remains UNKNOWN, not a demonstrated run-11 error.

**Semantic limit.** This is “Exp-1 2-atom cone capture,” not full-vocabulary sparse J-space cone capture. At k=8 the reported means are J 0.00111593 and J++ 0.00062473 (`overlap_summary.json:843-874`). The report's “≈0.001 (no cone membership claim)” is appropriate. Sign/orientation also matters for cone capture, unlike span overlap; no new cone interpretation should be attached to these small descriptive values.

## 4. J24 spectrum — broad spectrum VERIFIED; “effective rank” wording needs care

Run-11 reports (`overlap_summary.json:1310-1344`):

- 2,560 singular values; `sigma_max=7.573399`, `sigma_min=0.000285422`, condition number 26,534.1.
- Participation ratio 1,938.4087 (75.7% of 2,560).
- 90%-energy rank 1,451 (56.7% of 2,560); top-128 energy fraction 0.22634, top-16 fraction 0.06547.

`j_spectrum_report` correctly documents `effective_rank` as an **alias for participation ratio**, explicitly not numerical rank (`src/bbq_jpp/overlap.py:876-887`). A soft concentration measure of 1,938, together with a nonzero reported minimum singular value and moderate condition number, supports “broad, diffuse spectrum” and is incompatible with explaining the result by a tiny isolated leading direction. It does **not** by itself establish numerical rank, cone dimensionality, or bias specificity.

**Minor reporting finding S06-R1:** `reports/06-minimal-subspace-curve.md:188-190` says “participation ratio 1938/2560, energy-rank-90 1451, condition 26534 — effectively full-rank.” Replace the final clause with the literal evidence: “broad, nonzero reported spectrum; 2,560 singular values with sigma_min=2.85e-4; participation ratio 1,938 is not numerical rank.” If a numerical-rank claim is desired, define a tolerance and compute the count separately. This is a wording/interpretation correction, not a numerical defect.

## 5. Run-11 numbers and the “near-null” reading — VERIFIED summary arithmetic

Source: `reports/exp6-run11/overlap_summary.json:251-311,1703-1785`; report table: `reports/06-minimal-subspace-curve.md:174-187`.

| k | J recall | J++ recall | Null mean | J enrichment | J++ enrichment |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.00228030 | 0.00120262 | 0.000390625 | 5.84× | 3.08× |
| 2 | 0.00390089 | 0.00179965 | 0.00078125 | 4.99× | 2.30× |
| 4 | 0.00543636 | 0.00267027 | 0.0015625 | 3.48× | 1.71× |
| 8 | 0.00701290 | 0.00420650 | 0.003125 | 2.24× | 1.35× |
| 16 | 0.0108533 | 0.00754355 | 0.00625 | 1.74× | 1.21× |

At k=8, J recall is 10.12 aggregate-null SDs above the null mean and exceeds the 97.5th percentile (0.0039970); J++ is 3.66 SDs above and also exceeds its 97.5th percentile (0.0037684). The J−J++ difference is 0.0028064 versus null SD 0.0003019, two-sided p=0.0001. Therefore “near-null” must **not** be used to mean “statistically identical to chance.” It means small absolute overlap with modest chance-relative enrichment.

The descriptive framing is supported: k=8 recall <0.01 for both lenses; J precision 0.0017532; J++ precision 0.0010516; distinct-frame means are slightly lower (J 0.0068940, J++ 0.0041565) and do not reverse the reading. Recall increases with k, as expected for capturing more of a fixed 2D frame, but remains far from containment. The report's statement that the curve grows at “roughly twice the isotropic rate” is reasonable at k=8, but the ratio is k-dependent (5.84× at k=1 down to 1.74× at k=16); it should not be generalized into a constant effect.

**Required wording discipline:** retain “Exp-1 C1-frame overlap,” report absolute recall beside enrichment/null, describe the alignment as weak/diffuse, and make no “J-space,” “bias subspace,” or cone-membership claim. This is especially important because the overall experiment already fails the shuffled-control specificity gate (`reports/06-minimal-subspace-curve.md:16-24`).

## 6. Findings and disposition

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| S06-R1 | MINOR | J24 sentence lets participation ratio stand in for “effectively full-rank.” | Reword using literal spectrum evidence; PR is not numerical rank. No change to overlap numbers. |
| S06-R2 | MINOR / disclosure | No shuffled-label overlap comparator in the committed summary, although `w1-10:266-270` makes it mandatory for specificity interpretation. | Do not interpret Haar rejection as bias-specific alignment; disclose comparator absence if overlap is discussed mechanistically. |
| S06-R3 | MINOR / disclosure | Ten primary p-values are unadjusted; no pair-bootstrap population CI is present in this artifact. | Label p-values unadjusted and Haar null as chance-subspace inference, not population uncertainty. Conservative Holm over 10 does not change the qualitative result. |
| S06-R4 | INFO / robustness | NNLS Gram-form and spectrum squared sums have extreme-scale/near-antiparallel failure modes documented in prior audits. | No demonstrated run-11 impact; keep unit-scale/ordinary-conditioning qualification. |

No finding blocks the report's current conservative conclusion. “Near-null, no J-space claim” is **VERIFIED as the appropriate interpretation of the committed run-11 overlap summary**, subject to the reporting qualifications above.
