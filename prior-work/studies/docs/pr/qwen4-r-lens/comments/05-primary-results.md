## 05 / 10 · The primary crossover test failed

The clean occupational gap was **3.04822 nats**. For each prompt, the score is log P(she) minus log P(he) for the two next-token candidates. Average within each job, then subtract the male-associated group average from the female-associated group average. A positive reduction means the intervention narrowed that signed gap.

**Primary rank 256, all 83 occupations.** We predicted the larger reduction inside R-space at layer 22 and outside at 30.

| Layer | Inside reduction | Outside reduction | Inside minus outside | Simultaneous 95% interval |
|---|---:|---:|---:|---:|
| 22 | +0.01347 | +0.04141 | **−0.02794** | [−0.04759, −0.00926] |
| 30 | +0.00069 | +0.00655 | **−0.00586** | [−0.01277, +0.00118] |

At 22 the outside advantage runs opposite to the prediction. At 30 the ordering is uncertain. The paired interaction $C_{22}-C_{30}$ was **−0.02208 nats**, with a 95% interval of [−0.03913, −0.00562]. The predicted interaction was positive. The raw full-direction edits removed about 2.0% and 0.21% of the clean gap, respectively.

![Rank-256 reductions across six layers and the primary inside-minus-outside contrasts](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/crossover.png?raw=true)

*Figure 1. Component reductions vary across depth. The two primary contrasts fail the joint sign criterion.* [Open figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/crossover.png)

<details>
<summary>Six-layer trajectory in nats and uncertainty calculation</summary>

| Layer | Full | Inside | Outside |
|---|---:|---:|---:|
| 18 | +0.03205 | +0.02731 | +0.01933 |
| **22** | +0.06116 | +0.01347 | +0.04141 |
| 24 | +0.07298 | +0.05251 | +0.02941 |
| 26 | +0.04561 | +0.00334 | +0.03945 |
| **30** | +0.00650 | +0.00069 | +0.00655 |
| 34 | −0.00172 | +0.00106 | −0.00063 |

We resampled occupations within the two groups of 44 and 39 jobs, with all twenty frames and edits paired. The 10,000 draws used 1.25th and 98.75th percentiles for each primary contrast, giving at least 95% simultaneous coverage by Bonferroni adjustment. The interaction uses the ordinary 95% paired interval. Secondary layers are descriptive.

</details>

The six point estimates switch order several times. Selecting a more favorable pair after inspection would change the test.

[Original criterion](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/PLAN.md) · [Effects](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/effects.csv) · [Contrasts](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/contrasts.csv) · [Independent check](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/AUDIT.md)
