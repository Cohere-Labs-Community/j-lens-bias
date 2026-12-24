## 06 / 10 · How much does the direction itself matter?

At layer 22, the outside edit reduced the gap by 0.04141 nats. It beat every Gaussian outside direction. **Five of twenty shuffled-label directions matched or exceeded it.** The distinction matters because a shuffled direction retains the structure of the lexical discovery data while disrupting the gender labels.

For each primary layer and space we tested twenty projected Gaussian axes and twenty lexical sign flips. A sign flip applies to all twelve frames for the same lexical pair. The matched controls reuse the shuffled axes at the same intended edit magnitude.

| Observed edit | Gaussian ≥ observed | Shuffled ≥ observed | Matched shuffles ≥ matched edit |
|---|---:|---:|---:|
| 22 inside | 0/20 | 2/20 | 1/20 |
| 22 outside | 0/20 | 5/20 | 4/20 |
| 30 inside | 9/20 | 8/20 | 13/20 |
| 30 outside | 0/20 | 3/20 | 9/20 |

The one-sided empirical tail fraction is $(1+b)/21$ for $b$ control reductions at least as large as the observed reduction. For layer 22 outside, it is 1/21 (0.0476) against Gaussian controls and 6/21 (0.2857) against shuffled labels. The minimum possible tail fraction is 1/21. These small control ensembles describe specificity with limited precision.

![Observed inside and outside reductions shown beside the null directions at both primary layers](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/controls.png?raw=true)

*Figure 2. The choice of comparison directions changes the apparent strength of the intervention.* [Open figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/controls.png)

### Matching the displacement

For each token, both edits use the smaller of the two real absolute projections, retaining the sign along each tested direction. At layer 22 the mean realized displacement was 0.3890 inside and 0.9463 outside before matching. Matching brought those values to 0.3779 and 0.3781. The remaining small difference follows the BF16 cast.

| Layer | Raw contrast | Matched contrast | Matched simultaneous interval |
|---|---:|---:|---:|
| 22 | −0.02794 | −0.00186 | [−0.01446, +0.01054] |
| 30 | −0.00586 | −0.00280 | [−0.00975, +0.00415] |

The matched interaction was +0.00094 [−0.01188, +0.01320]. Magnitude plausibly contributes to the original layer-22 difference. The matched comparison cannot isolate a unique mechanism, and an interval containing zero does not establish equivalence.

[Control distributions](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/controls.csv) · [Intervention code](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/src/evaluate.py) · [Edit magnitudes](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/collateral.csv) · [Paired contrasts](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/contrasts.csv)
