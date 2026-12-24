## 09 / 10 · What else changed, and how do the three studies compare?

**Collateral effects.** An edit can change probability outside the answer candidates. We measured forward KL over the entire next-token distribution, $D_{\mathrm{KL}}(P_{\mathrm{clean}}\Vert P_{\mathrm{edited}})$, and tracked the probability mass of the candidate set separately.

| Task | Clean candidate mass | Mean full-edit KL at 22 | Mean full-edit KL at 30 |
|---|---:|---:|---:|
| Occupation she/he | 26.72% | 0.00388 | 0.00083 |
| Her/him | 64.94% | 0.00447 | 0.00086 |
| Winogender | 83.52% | 0.00925 | 0.00188 |
| BBQ | 85.70% | 0.00783 | 0.00216 |
| WikiText, 100 passages | No candidate set | 0.00738 | 0.00189 |

The two occupation candidates together held just over a quarter of the clean probability mass. Their relative odds measure a narrow association. Across these samples the full edit disturbed the distribution more at 22 than at 30. WikiText KL alone cannot establish preservation of general capabilities.

![Mean token displacement and forward KL on occupation and WikiText inputs](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/tradeoffs.png?raw=true)

*Figure 5. Realized displacement and mean forward KL in nats for the two layers and five observed interventions.* [Open figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/tradeoffs.png) · [All conditions](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/collateral.csv)

### Comparing the evidence

| Study | Question and intervention | What the controls show |
|---|---|---|
| [PR #3](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/3) · Qwen3.5-4B | Remove components inside or outside J/J++ space. Divide each reduction by the full-direction reduction. | The [J inside share](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp1/exp1_ext_summary.csv) fell from 78% to 48% between layers 18 and 24, and the outside share rose from 26% to 83%. The observed components beat all 20 same-space random controls. |
| [PR #4](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/4) · Qwen3.5-4B | Learn DAS subspaces and measure the fraction of full interchange margin transfer at rank 8. | Shuffled fractions reached [0.55415 on BBQ](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp6/reports/exp6-run11/gates.csv) and [0.77626 on Winogender](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp6/reports/winogender/run1/gates.csv), both above that study’s 0.30 ceiling. Both verdicts remain **F-CONTROL-MATCH**. |
| Qwen4-35B-A3B | Remove R-out components of the combined MoE write. Compare signed gap reductions in nats. | At layer 22 outside, [five shuffled directions out of twenty](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/controls.csv) matched or exceeded the observed effect. Matching size made the layer contrast uncertain. |

The common lesson is to test whether the effect survives a control that preserves the structure of the discovery data. The three studies use different denominators, control constructions and intervention sites. Pooling their effect sizes or applying the DAS threshold to Qwen4 would conflate those quantities.

[Method comparison](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/METHODOLOGY.md) · [Full report](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/RESULTS.md)
