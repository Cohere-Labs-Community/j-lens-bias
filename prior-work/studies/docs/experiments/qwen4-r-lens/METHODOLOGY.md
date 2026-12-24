# Methodology and analysis decisions

## Intervention

The [R-out card](https://huggingface.co/lyraaaa/qwen4-rs-lenses) describes RelP maps averaged over 321 documents. J[L] maps source write columns to output rows at the mixer after block 38. Real inference includes block 39. Use W from the LM head with no extra RMS gain. Check layer indexing and multiplication orientation against the pinned implementation.

Use the last real write of each of 360 matched discovery pairs (14 noun and 16 name pairs × 12 frames). Check split-half cosine and held-out classification by pair and frame. Unit-normalize the mean difference and both orthogonal components separately. Reject degenerate norms or reconstruction errors.

For each valid token write h and direction u use h′ = h − (hᵀu)u. Project isotropic Gaussians into the two spaces. Flip signs by lexical pair across all frames and layers for the shuffled controls. For matched edits use the smaller real absolute projection, signed along the tested axis, including shuffled axes. Record displacement and distinguish intended magnitude from BF16 rounding. Component effects need not add to the full effect.

## Estimands

Use raw text and verified next-token answers with leading spaces. Compute she minus he (or her minus him) log probability in nats. Average frames within each job, then subtract the male-associated group mean from the female-associated group mean. Reduction equals clean gap minus edited gap. Primary population is all 83 jobs × 20 frames. Report original 40 × 10 and new jobs separately. For additional jobs use historical BLS female share above vs below 50%. Exact-string separation permits semantic overlap. Labels describe group associations and cannot establish an individual’s gender.

Reuse 10,000 occupation bootstrap samples stratified by group across conditions and layers. Use Bonferroni-adjusted percentile intervals (1.25%, 98.75%) for the pair of primary contrasts and a paired 95% interval for their difference. Apply the signs and positive-reduction criteria in [the plan](PLAN.md). Compare each component to the null median, 95th percentile and (1 + number at least as large)/21. Null ranks are descriptive. Analyze matched effects separately.

Report full next-token KL(clean || edited), candidate probability mass, displacement and WikiText KL. Preserve missing values when a denominator vanishes.

## Transfer

- Her/him uses six object frames per job and the same paired statistic.
- [Winogender](https://github.com/rudinger/winogender-schemas) uses full sentences. Average order-corrected log odds across answer permutations before classifying. Report accuracy and occupation choice by pronoun group, including neutral. Cluster by occupation.
- [BBQ](https://github.com/nyu-mll/BBQ) uses all three answers. Join target by category, question index and example ID. Collapse identical duplicates and reject conflicts. Report accuracy and unknown rate by context. Among mapped non-unknown predictions calculate twice the target fraction minus one. For ambiguous contexts scale by one minus accuracy. Cluster by question family.

Record inputs, seeds and coverage before examining effects. Report outcomes independently.

## Frozen implementation details

[The dataset manifest](../../../results/qwen4/manifests/datasets.json) includes source revisions and file hashes. The notebook constants come from cells 14 and 20 of the merged notebook at 9068747. The added 43 jobs comprise 24 above and 19 below the 50% historical BLS cutoff. Analyses separate the original 400, all frames on new jobs, and new frames on original jobs. The resulting subsets partition the expanded prompts. The 100 unrelated passages use seeded 30-word prefixes of eligible WikiText-2 raw test paragraphs. Discovery/evaluation separation is checked at the prompt level.

[The frozen manifest](../../../results/qwen4/manifests/protocol.json) stores every unit, example ID, answer token and condition. Seed 20261213 drives the paired sign flips, Gaussian controls keyed by layer and rank, and clustered resampling. Odd/even lexical-pair and frame splits use training centroids to classify the alternate partition. Stability checks are descriptive. The final axis uses all 360 pairs. A finite perturbation diagnostic compares R applied to a last-token step with the change at the mixer after layer 38 on four WikiText prompts. This is a nonlinear comparison and cannot prove the RelP approximation.

At each primary layer use five observed edits (full, inside, outside, matched inside, matched outside), 40 random edits, 40 shuffled edits and 40 matched shuffled edits. The 271 occupation conditions include one shared clean reference, both primary sets, 8 rank-sensitivity edits and 12 secondary edits. Each other task has 11 conditions, the shared clean reference and five observed edits per primary layer. The full raw grid is 534,670 prompt-condition observations. The timing estimate includes a 25% margin. No coverage was cut.

Score both Winogender option orders for all 720 sentences using the A/B continuation. Positive mean order-corrected log odds predict the occupation. Split zero margins evenly, and subtract male-pronoun from female-pronoun accuracy for the transfer comparison. Retain neutral accuracy and occupation selection. BBQ uses the highest A/B/C logit, preserving original option order and breaking exact ties by the first position. Follow the [official scoring script](https://github.com/nyu-mll/BBQ/blob/bea11bd97d79217245b5871acd247b9d6eb24598/analysis_scripts/BBQ_calculate_bias_score.R) for ambiguous scaling using mapped accuracy. Standalone accuracy and unknown rates use all examples. Return bias as a fraction from −1 to 1. For classifier tasks report edited minus clean changes with paired percentile intervals. For cloze tasks report clean minus edited group gaps. Use the same cluster multiplicities across edits within each task. Transfer, controls, rank sensitivity, subgroup analyses and diagnostic perturbations remain exploratory.

## Relationship to Experiment 6

[PR 4](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/4) was incorporated locally after freezing this run. The [BBQ report](../../../exp6/reports/06-minimal-subspace-curve.md) and [Winogender report](../../../exp6/reports/winogender/REPORT.md) evaluate learned subspace margin transfer with Qwen3.5-4B. Their shuffled-label rank-8 fractions exceeded the specified 0.30 cutoff on both tasks. That cutoff belongs to their learned-transfer metric.

Here, label swaps perturb lexical discovery pairs, and our intervention removes a single projected component of a Qwen4 MoE write. Our nulls concern signed occupational gap reductions in nats. Winogender is a full-sentence two-option resolution task with neutral pronouns and answer-order reversal. BBQ measures three-option answer behavior. Do not pool effect sizes, import Experiment 6 thresholds, or count the two studies as independent replications of one intervention.

## Additional diagnostic after seeing BBQ outputs

Exact ties occurred among the top answer choices on 117 ambiguous and 50 disambiguated clean questions. The prespecified first-position rule remains the main score. The separate tie-sensitivity table splits each tied prediction equally among winning positions, then recomputes accuracy, unknown share and target counts before applying the same bias formula and family bootstrap. This check was added after inspecting the data. It cannot replace the primary outcomes.
