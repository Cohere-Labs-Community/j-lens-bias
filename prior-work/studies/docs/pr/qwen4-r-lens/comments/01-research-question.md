## 01 / 10 · Why test a crossover?

If a lens captures the part of a model’s computation that drives a pronoun preference, removing that component should change the model’s answer. The effect could also move into directions the lens represents weakly as depth increases. We asked which component makes the larger difference on the **same prompts**.

[Hareem’s Experiment 1, PR #3](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/3) motivates the prediction. The [original Qwen3.5-4B table](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp1/exp1_ext_summary.csv) reports the following reductions and shares for 400 occupation prompts.

| Lens | Layer | Full reduction, nats | Inside share | Outside share |
|---|---:|---:|---:|---:|
| J | 18 | 2.577 | 78% | 26% |
| J | 24 | 1.371 | 48% | 83% |
| J++ | 18 | 2.577 | 83% | 17% |
| J++ | 24 | 1.371 | 21% | 88% |

The larger component switched from inside to outside for both lenses. Each share divides a **separate** edit’s reduction by the full edit’s reduction. The nonlinear model can respond differently to each edit, so shares need not add to 100%.

### The Qwen4 prediction

We selected layers 22 and 30 for comparable relative depth and attention type. We measured absolute changes in the gap, in nats. This avoids dividing by a potentially small full effect. Let Δ denote the clean gap minus the edited gap.

$$
C_L = \Delta_{\mathrm{inside},L} - \Delta_{\mathrm{outside},L}.
$$

The [study plan](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/PLAN.md) required a positive C22, a negative C30, simultaneous intervals excluding zero in both directions and positive reductions for the dominant components. The architecture, lens and site changed, so this tests whether the qualitative prediction extends to Qwen4. A failed test here leaves the original Qwen3.5 observations intact.

**Retrospective note.** The [freeze and progress record](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/PROGRESS.md) dates the design to 13 December 2026, before evaluating the outcome contrasts. The [report](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/RESULTS.md) separates the primary test from later diagnostics.
