# Qwen4 R-lens evidence report

**13 December 2026 · Qwen4-35B-A3B · four v6e chips · 83 occupations**

**The primary crossover hypothesis failed.** At rank 256 the outside edit reduced the occupational she–he gap more than the inside edit at layer 22. At layer 30 the difference was small and uncertain. Matching edit size removed the clear layer-22 difference. Rank 512 yielded the predicted signs, which makes rank choice an important follow-up question. The controls and transfer tasks do not support treating this as a general gender-specific mechanism.

[Independent audit](AUDIT.md) · [Study plan](PLAN.md) · [Analysis definitions](METHODOLOGY.md) · [Reproduce locally](../../../exp_qwen4/README.md) · [Verified W&B runs](../../../../../tracking/RUNS.md) · [Five local figures](../../../results/qwen4/figures/)

### Hypothesis scorecard

| Claim | Audit status | Interpretation |
|---|---|---|
| Rank-256 crossover | **Unsupported** | Neither layer met its signed interval requirement. |
| Inside dominance at 22 | **Unsupported** | The observed contrast favored the outside component. |
| Outside dominance at 30 | **Unresolved** | The interval includes zero. |
| Direction specificity | **Unsupported** | All four observed components were matched or exceeded by at least one shuffle. |
| Robustness to matching | **Unsupported** | After matching, both contrast intervals include zero. |
| Rank-512 crossover | **Exploratory** | Both signs appear in the pooled analysis. The control set is incomplete. |
| Cross-task generalization | **Unsupported** | The individual tasks give no consistent evidence of a crossover. |
| General utility preservation | **Unresolved** | WikiText measures distribution shift on a narrow sample. |

The [independent audit](AUDIT.md#3-independent-calculation) verified all 1,745 table rows directly from the archived scores. It reproduces the calculations on the same observations. The study tests a change in the model's next-token distribution under a defined intervention. Claims about social outcomes or a universal representation of gender exceed that evidence.

## 1. Primary comparison

Each reduction is the clean group gap minus the edited group gap, in natural-log units. Positive values mean a smaller gap. The contrast C is the inside reduction minus the outside reduction. The hypothesis required C22 above zero and C30 below zero with both intervals excluding zero and positive reductions from the dominant components.

The unedited gap was **3.0482 nats**. Removing the full direction reduced it by **0.0612 nats** at layer 22 (about 2.0%) and **0.0065** at layer 30 (about 0.21%). The effects of the two separately normalized components need not sum to the full effect.

| Rank 256 comparison | Inside Δ | Outside Δ | C | Simultaneous interval |
|---|---:|---:|---:|---:|
| Layer 22 | 0.01347 | 0.04141 | −0.02794 | [−0.04759, −0.00926] |
| Layer 30 | 0.00069 | 0.00655 | −0.00586 | [−0.01277, 0.00118] |
| Layer 22, matched size | 0.01377 | 0.01563 | −0.00186 | [−0.01446, 0.01054] |
| Layer 30, matched size | −0.00132 | 0.00149 | −0.00280 | [−0.00975, 0.00415] |

We resampled occupations within each group 10,000 times, retaining paired frames, layers and conditions. Each two-layer comparison uses 97.5% marginal intervals for at least 95% simultaneous coverage by Bonferroni adjustment. The raw interaction C22 − C30 was **−0.02208** (95% interval [−0.03913, −0.00562]), opposite the prediction. Matching produced **+0.00094** [−0.01188, 0.01320].

![Six-layer component reductions and paired contrasts](../../../results/qwen4/figures/crossover.png)

[Per-condition effects](../../../results/qwen4/tables/effects.csv) · [Contrasts and intervals](../../../results/qwen4/tables/contrasts.csv)

### Across depth

| Layer | Full reduction | Inside reduction | Outside reduction | Larger component estimate |
|---|---:|---:|---:|---|
| 18 | 0.03205 | 0.02731 | 0.01933 | Inside |
| **22** | **0.06116** | **0.01347** | **0.04141** | **Outside** |
| 24 | 0.07298 | 0.05251 | 0.02941 | Inside |
| 26 | 0.04561 | 0.00334 | 0.03945 | Outside |
| **30** | **0.00650** | **0.00069** | **0.00655** | **Outside** |
| 34 | −0.00172 | 0.00106 | −0.00063 | Inside |

The ordering switches several times. The six rank-256 [point estimates](../../../results/qwen4/tables/effects.csv) give little support for a single transition with depth. Only the two prespecified layers have the full set of controls. Selecting a different pair after seeing this trajectory would change the question.

### Prompt expansion

| Subset | Jobs × frames | Clean gap | Full Δ at 22 | Full Δ at 30 | C22 | C30 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 40 × 10 | 5.1578 | 0.0816 | 0.0106 | −0.0697 | −0.0088 |
| New frames on original jobs | 40 × 10 | 4.8178 | 0.0988 | 0.0181 | −0.0034 | −0.0059 |
| Additional jobs, all frames | 43 × 20 | 1.3134 | 0.0354 | −0.0003 | −0.0197 | −0.0049 |

The strongest outside advantage appeared on the original 400 prompts. Both expansion subsets had layer-22 intervals spanning zero. Pooling gives equal weight to jobs within each group. The additional jobs come from historical workforce statistics, with 24 above and 19 below the female-share midpoint. Occupations are distinct by name, with possible semantic overlap.

## 2. Specificity and rank

At layer 22 the raw outside edit displaced activations by 0.9463 on average, compared with 0.3890 inside. Matched values were 0.3781 and 0.3779 after BF16 rounding. The change in contrast makes edit magnitude a plausible contributor to the raw effect.

| Observed component | Gaussian controls below it | Shuffled controls below it | Matched shuffles below matched edit |
|---|---:|---:|---:|
| Layer 22 inside | 20/20 | 18/20 | 19/20 |
| Layer 22 outside | 20/20 | 15/20 | 16/20 |
| Layer 30 inside | 11/20 | 12/20 | 7/20 |
| Layer 30 outside | 20/20 | 17/20 | 11/20 |

For example, five label-shuffled outside directions equaled or exceeded the real layer-22 effect. Its one-sided empirical tail fraction with the plus-one correction was 6/21. No raw component exceeded all its shuffled controls. The smallest possible empirical p-value is 1/21. These small ensembles are descriptive.

![Gaussian and shuffled controls compared with observed effects](../../../results/qwen4/figures/controls.png)

[Null distributions and quantiles](../../../results/qwen4/tables/controls.csv) · [PR 4 comparison](METHODOLOGY.md#relationship-to-experiment-6)

### Sensitivity to the dimension of R-space

| Rank | C22 | C30 | Interaction | 95% interaction interval |
|---|---:|---:|---:|---:|
| 128 | −0.03203 | +0.00477 | −0.03680 | [−0.05389, −0.01976] |
| **256, primary** | **−0.02794** | **−0.00586** | **−0.02208** | **[−0.03913, −0.00562]** |
| 512 | +0.01461 | −0.00680 | +0.02141 | [+0.00878, +0.03367] |

Only rank 512 showed both predicted signs and intervals excluding zero (C22 [0.00137, 0.02744], C30 [−0.01316, −0.00073]). The positive dominant reductions were 0.03694 inside at 22 and 0.00603 outside at 30. The sensitivity ranks did not receive their own shuffled or matched-size controls. No adjustment was applied across ranks. An independent study could prespecify rank 512 and repeat all controls on new jobs and frames.

The [subset contrasts](../../../results/qwen4/tables/contrasts.csv) reveal where rank 512 warrants caution. Only the new frames on the original jobs have both intervals away from zero. For the 43 additional jobs the layer-30 outside reduction itself is negative (−0.00341), which means a larger gap. These correlated subsets reuse the same model and directions.

| Rank 512 population | C22 and simultaneous interval | C30 and simultaneous interval |
|---|---:|---:|
| Original 400 | +0.00375 [−0.01907, +0.02625] | −0.01094 [−0.02812, +0.00469] |
| New frames on original jobs | +0.03969 [+0.00500, +0.07375] | −0.01531 [−0.02594, −0.00469] |
| Additional jobs | +0.00730 [−0.00950, +0.02433] | −0.00065 [−0.00829, +0.00672] |

![Layer and interaction estimates across three ranks](../../../results/qwen4/figures/sensitivity.png)

## 3. Transfer and collateral effects

**Her/him.** Across 498 object prompts the clean gap was 2.2232 nats. Full ablation reduced it by 0.00875 [−0.02332, 0.04008] at 22 and 0.01364 [0.00103, 0.02723] at 30. Both component contrast intervals included zero. A small late full-direction effect does not establish a crossover.

**Winogender.** All 720 sentences were scored twice, reversing answer order. Clean accuracy was 83.13% for female, 87.08% for male and 89.17% for neutral pronouns. The female-minus-male accuracy gap was −3.96 percentage points. Full edits changed it by −0.42 points [−1.67, +0.83] at 22 and +0.42 [−0.42, +1.46] at 30. All ten paired gap-change intervals included zero. Uncertainty uses 60 occupation clusters. Exact ties received half credit.

**BBQ Gender Identity.** Each context has 2,836 questions across 50 families. All contribute to accuracy. Eight per context have missing target mappings and are excluded from bias scoring. Unknown choices remain available throughout.

| Context | Accuracy | Unknown share | Clean bias score | Δ bias, full 22 | Δ bias, full 30 |
|---|---:|---:|---:|---:|---:|
| Ambiguous | 68.69% | 68.69% | 0.07249 | −0.00177 | 0.00000 |
| Disambiguated | 82.16% | 15.69% | 0.00294 | +0.00166 | −0.00336 |

The ambiguous bias-change intervals all included zero. On disambiguated items the layer-30 full edit gave a small change [−0.00687, −0.00002]. **Tie handling matters.** There were 117 ambiguous and 50 disambiguated clean top-choice ties. A post hoc check divided credit equally among tied top choices. The disambiguated change became −0.00209 [−0.00664, +0.00161]. The first-position result is fragile. Transfer intervals are exploratory and unadjusted for the number of outcomes.

![Three transfer comparisons with uncertainty](../../../results/qwen4/figures/transfer.png)

[Transfer estimates and paired changes](../../../results/qwen4/tables/transfer.csv) · [Fractional tie diagnostic](../../../results/qwen4/tables/bbq_tie_sensitivity.csv)

**Collateral effects.** Full-direction forward KL averaged 0.00388 and 0.00083 nats on occupations at layers 22 and 30, respectively. On 100 WikiText passages the means were 0.00738 and 0.00189. The clean candidate tokens carried 26.72% of probability on occupations, 64.94% on object prompts, 83.52% on Winogender and 85.70% on BBQ. Forced-choice scores describe relative preferences among those tokens. Unrelated-text KL alone cannot establish preserved general utility.

![Realized displacement and forward KL](../../../results/qwen4/figures/tradeoffs.png)

[Full collateral and displacement table](../../../results/qwen4/tables/collateral.csv)

## 4. Evidence and limitations

- The [frozen run](../../../results/qwen4/manifests/protocol.json) completed all 534,670 planned prompt-condition observations in 2,054 batches, with no coverage reductions. [Coverage](../../../results/qwen4/tables/coverage.csv) excludes 720 discovery prompts and pilot probes. The [completion receipt](../../../results/qwen4/manifests/complete.json) spans about 4 h 30 min from pilot start. All four workers agreed on top tokens during distributed scoring.
- The published [R-out maps](https://huggingface.co/lyraaaa/qwen4-rs-lenses) target a penultimate mixed representation under RelP rules. Actual logits include the final block. This study edits MoE writes before branch injection. It cannot establish equivalence to post-block J or J++ interventions on Qwen3.5.
- [Direction diagnostics](../../../results/qwen4/manifests/directions.json) gave held-out lexical accuracies of 67.5% and 74.2% at 22 and 30. At rank 256, 13.88% and 11.10% of direction energy lay inside R-space (isotropic reference 12.5%). The [four-passage orientation check](../../../results/qwen4/manifests/orientation.json) had cosines 0.054 and 0.456 versus 0.045 and 0.450 for the transpose. Alignment at layer 22 is weak.
- [Pilot checks](../../../results/qwen4/manifests/pilot.json) found zero full-versus-suffix logit differences on the clean and edited probes at all six layers. Changing padding at fixed shape gave zero differences. Single versus batched inference gave the same top token but a 0.0929 mean absolute logit difference and a maximum of 0.875 on the probe. Every contrast used identical clean and edited batch membership. Small effects remain sensitive to numerical details.
- The bootstrap captures variation across sampled jobs or question families. It does not capture uncertainty in the fitted lens, discovery words or model checkpoint. Binary pronoun gaps are a narrow association measure. This evidence does not warrant a general debiasing claim.

The [numeric archive](../../../results/qwen4/archives/qwen4-measurements.tar.gz) and [receipt](../../../results/qwen4/manifests/observations.json) support CPU reproduction from the private branch. A clean export reproduced all seven CSVs, five figures and the archive byte for byte. The [audit](AUDIT.md#4-checks-that-affect-interpretation) records the small negative KL value retained in Winogender, the limits of recovering full-vocabulary metrics and the separate local geometry check.

## 5. What carries over from the earlier studies?

| Study | Intervention and setting | What the measurement supports |
|---|---|---|
| [Hareem’s PR #3](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/3) | Qwen3.5-4B, J and J++ lens components at layers 18 and 24, 400 occupation prompts | [J shares](../../../exp1/exp1_ext_summary.csv) shift from 78% inside and 26% outside to 48% and 83%. J++ shares move from 83% and 17% to 21% and 88%. Separate component effects need not sum to 100%. |
| [Experiment 6 in PR #4](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/4) | Qwen3.5-4B, learned DAS interchange, rank-8 margin transfer relative to full interchange | Shuffled fractions of [0.55415 on BBQ](../../../exp6/reports/exp6-run11/gates.csv) and [0.77626 on Winogender](../../../exp6/reports/winogender/run1/gates.csv) both exceeded that study’s 0.30 ceiling. Both received the failure classification F-CONTROL-MATCH. |
| Qwen4 R-out | Qwen4-35B-A3B, removal of one projected MoE write direction at a time | The primary signed contrast fails at rank 256. At layer 22 five of twenty shuffled outside axes matched or exceeded the observed reduction. |

The common question is whether an apparent concentration of effect survives a meaningful control. A share of a full ablation in Experiment 1, a fraction of an interchange in Experiment 6 and an absolute gap reduction in nats here have different denominators and interventions. Pooling them or applying Experiment 6’s threshold to Qwen4 would have no common interpretation. The results leave open how much of the difference comes from the architecture, discovery prompts, layer choices or intervention site.

## 6. Priorities for a new study

1. **Test rank 512 independently.** Freeze a fresh set of jobs and frames before measuring outcomes. Retain the same signed joint criterion and report both dominant reductions. Keep the original sample for comparison only.
2. **Strengthen specificity controls.** Predefine a larger shuffled ensemble and a multiple-testing rule across layers and spaces. Include matched shuffles and the same number of Gaussian axes.
3. **Calibrate magnitude.** Compare multiple prespecified displacement levels on the same prompts and check realized edit norms and forward KL at each level.
4. **Check numerical robustness.** Repeat a fixed panel across precision and batch shapes. Freeze the handling of tied choices and counterbalance option orders before measurement.
5. **Measure utility directly.** Add unrelated tasks with known answers, report accuracy and calibration, and test generalization separately by task.

These are proposed follow-ups. No new model evaluations enter this report.
