## 10 / 10 · Final research report

**Qwen4-35B-A3B R-lens · Mayank · 13 December 2026**

**The primary crossover hypothesis was unsupported.** At rank 256 the outside component reduced the occupation–pronoun gap more at layer 22, opposite to the prediction. At layer 30 the contrast was uncertain. Matching the edit magnitudes removed the clear difference at layer 22. These observations do not support a general claim that the effect moves outside R-space with depth.

[Expanded report](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/RESULTS.md) · [Independent audit](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/AUDIT.md) · [Figures and run index](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/tracking/RUNS.md)

### Question and design

[Experiment 1](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/3) found larger inside contributions at layer 18 and outside contributions at 24 in Qwen3.5-4B. We tested whether the same ordering extends to a different lens and architecture. Qwen4 uses four residual branches. We intervened on the combined 2,048-dimensional MoE output before injection. The [R-out basis](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/METHODOLOGY.md) splits a mean difference derived from 720 matched lexical prompts into two orthogonal components. Each edit removes the projection along one separately normalized component at every valid token.

The [frozen design](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/protocol.json) covered 1,660 occupation prompts, including the original 400. For each condition we measured the difference in mean she–he log odds between two occupation groups. Reductions are clean minus edited gaps. The contrast is the inside reduction minus the outside reduction. Success required positive C22 and negative C30 with simultaneous intervals excluding zero, plus positive reductions by both dominant components.

### Primary evidence

The unedited gap was **3.04822 nats**. We used 10,000 paired job-clustered draws, stratified by occupation group. The layer intervals below provide at least 95% simultaneous coverage for the primary pair.

| Layer | Full reduction | Inside | Outside | Contrast and interval |
|---|---:|---:|---:|---:|
| 22 | 0.06116 | 0.01347 | 0.04141 | −0.02794 [−0.04759, −0.00926] |
| 30 | 0.00650 | 0.00069 | 0.00655 | −0.00586 [−0.01277, +0.00118] |

The interaction C22 − C30 was −0.02208 [−0.03913, −0.00562]. Its direction was opposite to the prediction. After matching displacement, the interaction became +0.00094 [−0.01188, +0.01320]. Magnitude plausibly contributes to the raw result.

[Per-condition estimates](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/effects.csv) · [Paired contrasts](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/contrasts.csv) · [Crossover figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/crossover.png)

### Hypothesis scorecard

| Claim | Status | Evidence |
|---|---|---|
| Primary crossover at rank 256 | **Unsupported** | Both signed interval requirements failed. |
| Inside dominance at 22 | **Unsupported** | The observed ordering was reversed. |
| Outside dominance at 30 | **Unresolved** | The difference includes zero. |
| Direction specificity | **Unsupported** | Five of twenty shuffled outside directions matched or exceeded the layer-22 reduction. |
| Robustness to matching | **Unsupported** | Both matched component contrasts include zero. |
| Crossover at rank 512 | **Exploratory** | Pooled C22 was +0.01461 and C30 was −0.00680. Dedicated shuffled and matched controls were absent. |
| Generalization across tasks | **Unsupported** | No consistent pattern across the three transfer tasks. |
| Preservation of general utility | **Unresolved** | The collateral test is limited to distribution shift on 100 WikiText passages. |

**Why specificity remains open.** The layer-22 outside edit beat all Gaussian controls but had a shuffled tail fraction of 6/21. [Experiment 6](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/4) also found substantial shuffled-label effects in a learned interchange task. Its rank-8 fractions and thresholds belong to that study. They cannot be pooled with signed Qwen4 reductions. [Control evidence](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/controls.csv) · [Control figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/controls.png)

**Why rank 512 needs fresh data.** The rank-512 interaction was +0.02141 [0.00878, 0.03367]. Among the three prompt subsets, only the new frames on the original jobs gave both component intervals excluding zero in the expected directions. At rank 128 the interaction was negative. The rank search was exploratory and unadjusted across ranks. [Rank figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/sensitivity.png) · [Subgroup results](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/contrasts.csv)

### Transfer and collateral effects

- **Her/him, 498 prompts.** At 30 the full edit gave a small positive reduction of 0.01364 nats. Both component contrasts included zero.
- **Winogender, 720 sentences in both orders.** The clean female-minus-male accuracy gap was −3.96 percentage points. All ten paired edit intervals for its change included zero.
- **BBQ, 5,672 questions.** All ambiguous-context bias changes were uncertain. The disambiguated layer-30 full-edit change of −0.00336 had a narrow negative interval under first-position tie breaking. Sharing credit across tied answers in a post hoc check gave −0.00209 [−0.00664, +0.00161].
- **WikiText.** Mean full-edit forward KL was 0.00738 nats at 22 and 0.00189 at 30. Only 26.72% of clean probability mass on occupation prompts fell on the two pronoun candidates.

[Transfer estimates](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/transfer.csv) · [Tie sensitivity](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/bbq_tie_sensitivity.csv) · [Transfer figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/transfer.png) · [Collateral metrics](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/collateral.csv) · [Trade-off figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/tradeoffs.png)

### Reliability and reproducibility

**Verified.** The four-chip study finished 534,670 prompt-condition observations in 2,054 batches. A separate CPU implementation checked all 1,745 table rows. A clean export reproduced all seven tables, five figures and the archive byte for byte. The [numeric archive](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/archives/qwen4-measurements.tar.gz), [checksum](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/observations.json) and [CPU instructions](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/README.md) allow review without model or W&B access.

Cached and full passes agreed on the tested probes. Singleton and batched logits differed, so comparisons held batch membership fixed. Weak layer-22 lens alignment, a single model checkpoint and bootstrap uncertainty conditional on the fitted directions limit the inference. Binary pronoun associations measure a narrow behavior. Broad claims about model fairness or general utility remain outside this evidence.

### Priorities for follow-up research

1. Freeze rank 512 and the same signed joint criterion on independent jobs and frames.
2. Increase the shuffled and Gaussian control counts and specify multiplicity handling in advance.
3. Calibrate several displacement levels and compare realized magnitude and KL.
4. Fix tie handling before scoring and test numerical stability across batch shapes and precision.
5. Measure unrelated-task accuracy and calibration alongside distributional drift.

These are proposals for a separate study. The original rank-256 verdict stands.
