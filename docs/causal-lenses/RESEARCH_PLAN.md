# Causal Lenses — From Readable Representations to Causal Computation in Dense and Mixture-of-Experts Language Models

*Cohere Labs Community Jacobian Lens Bias Project — Unified Venue-Agnostic Research Plan (originally drafted 13 December 2026)*

**Reading guide.** This document preserves the complete text of `early planning drafts`. Paragraphs under “Tab 2 supplement” retain additional analysis and design proposals from the earlier draft. Where variants differ, the original V3 specification remains the reference. Resource and planning statements record their original context. All new experiments remain proposals.

**Primary paper question.** With a fixed number of single and paired interventions, can signed neuron information improve forecasts of a previously unseen joint edit on new prompts, beyond the whole write, routing information and an equally expensive generic predictor?

**Blind prediction.** Predict the signed change in a fixed answer margin when the donor supplies routing, routed content and shared output (111) relative to the clean recipient (000), keeping the rest of the recipient context fixed. Fit on single and paired edits. Score mean absolute error in nats on unseen mapped Gender Identity prompt groups. Only declared clean inputs and local edits may enter the primary forecast. Seal every equivalent patch across experiments.

**Failure criterion.** A signed-neuron claim requires extra predictive value beyond aggregate, cost-matched and rotated controls. A combined model must also beat both parents. Failing those tests limits the claim, even if the joint forecast is accurate. Section 13 distinguishes a statistical gain, a practically large gain, equivalence and insufficient precision.

**Central question.** If a lens reads a stereotype from a model’s internal state, can we predict what will happen to its answer when we change that state? We will test the claim twice. First we will change the candidate representation and measure the answer. Then we will ask whether a small predictor trained on a limited set of interventions can forecast unseen combinations on new prompts.

**Study design.** Gender is the primary case. Seven core checkpoints span four dense and three mixture-of-experts (MoE) models. Five matched base checkpoints, eleven BBQ categories and six secondary studies test how far the conclusions travel. The design integrates the team’s ten core causal experiments (§8) with three competing predictors for routing, signed neuron contributions and their combination. No method has priority before the held-out comparison.

**How to read this proposal.** Sections 1–4 give the claims, evidence and model choices. Sections 5–8 define the interventions and replication plan. Sections 9–13 specify the new methods, rival explanations and decision rules. Sections 14–18 cover resources, reproducibility, delivery and publication. All new work is proposed. Historical measurements appear separately in §4.

**Review amendments, 13 December 2026.** The [methodology review and safeguards](METHODOLOGY_SAFEGUARDS.md) motivates the additions below. Preserve the V3 specifications, supplementary variants and original priorities as comparisons. For the revised paper, use the safeguards and decision rules below wherever they qualify earlier wording. Any unresolved thresholds, allocations and access choices must be fixed before confirmation. This document records proposals only.

---

## 1. Research vision

### Proposed paper title

> **Does a Language Model Use What Its Workspace Reveals? A Causal Study of Bias Across Neurons, Experts and Model Architectures**

**Working title for the focused paper.** *Can Signed Neuron Contributions Predict Unseen Joint Interventions in Mixture-of-Experts Language Models?*

This will be a complete research programme integrating the team's original community causal experiment proposal, the existing GitHub experiments, the Qwen4 R-Lens research, Anthropic's neuron-basis research and the proposed intervention-prediction methodologies.

The study will start from a clean experimental framework, reproduce the existing results, and establish a common methodology across **seven core model checkpoints, two model families, four dense architectures and three MoE architectures**, with five additional base-model checkpoints for instruction-tuning comparisons.

The previous 72-hour compute ceiling is removed. Experimental coverage will be determined by scientific requirements, measured throughput and community review milestones.

### Central scientific question

**When a language model contains a readable representation of a social stereotype, under what conditions does that representation causally influence its behavior, and can we predict the consequences of intervening on it?**

The research will investigate six connected questions.

| Research question | Scientific objective |
|---|---|
| **RQ1. Readability** | Determine what J-Lens, J++, R-Lens and individual neurons reveal about internal representations. |
| **RQ2. Causal use** | Determine whether those representations influence the model's answers beyond matched controls. |
| **RQ3. Specificity** | Distinguish stereotype-sensitive information from group preferences, answer suppression and general linguistic knowledge. |
| **RQ4. Computation** | Identify how information flows through neurons, attention, routed experts, shared experts and residual pathways. |
| **RQ5. Prediction** | Develop and compare three methods for predicting unseen causal interventions. |
| **RQ6. Generalization** | Establish which findings replicate across model sizes, dense and MoE architectures, model families, languages and training stages. |

The proposed methodology competition will determine the strongest contribution to the paper through preregistered evaluation.

#### Tab 2 supplement — Predictions and disconfirming evidence

Consider an ambiguous question about two people. A model can favor one group internally, mention neither person in its response and correctly answer “unknown.” After an edit, it might choose the other person simply because the first answer became harder to produce. We need to measure representation, preference, evidence use and abstention separately to interpret that change.

|Question|Prediction to test|Evidence against it|
|---|---|---|
|RQ1 — Readout|J, J++ or R recovers an occupation association beyond the group prior.|The association disappears after swapping identities or permuting the lens.|
|RQ2 — Causal use|The inside component has the larger effect on BBQ. The outside component leads on Winogender.|The task interaction vanishes under matched edits or fails to replicate.|
|RQ3 — Specificity|Removing and inserting the question-dependent component shifts the target selectively.|A group prior, answer suppression or broad loss of accuracy explains the change.|
|RQ4 — Mechanism|A subset of signed neurons, heads or expert paths carries a recoverable effect.|Random coordinates or unrelated patches recover as much.|
|RQ5 — Prediction|A small model forecasts the effect of unseen combinations more accurately than strong baselines.|The gain disappears on new prompts, rotated coordinates or a second family.|
|RQ6 — Transfer|At least some effects persist across scales, model families, languages and training stages.|Effects depend on one prompt format, checkpoint or language.|

**Two distinct claims.** A randomized change at a particular site can establish a local causal effect on a model’s answer. Accurate prediction can establish that a representation is useful for forecasting that effect. Neither result alone shows that the model stores a belief, identifies a unique circuit or supports deployment as a debiasing method.

#### The primary test and its failure conditions

Keep gender-related decisions as the main application. Require an independent family replication for a cross-family claim. Keep the full programme for team use, with one primary claim, one mechanism test and one test of harm in the paper.

**Main test.** Measure the incremental information carried by the distribution of signed changes at a comparable aggregate projection, information budget and action cost. **Mechanism test.** Check whether any gain survives fixed pathway quotas, basis rotations and matched interventions on the selected units. **Harm test.** Measure factual retention, evidence use, candidate mass and inappropriate refusal against no intervention.

1. **Seal the target across experiments.** The full donor write in Experiment 3 can reveal the very outcome that Method A, B or C must forecast blind.
2. **Make the joint prediction test informative.** Compare it with a forecast composed from six predicted changes. Test the three-way interaction separately.
3. **Isolate the neuron contribution.** Remove three redundant features from the combined representation and check whether the largest signed contributions still help after rotating the basis.
4. **Count independent groups.** Reconcile the proposed 64 calibration pairs with the historical 50 Gender Identity question families and the new grouping rule.

**What a successful predictor would establish.** A forecast can track donor evidence without identifying how the pathways interact. Show savings relative to exact suffix replay at a realistic number of candidate edits, including preparation. Establish which information about an edit survives changes of basis and transfers to unseen edit combinations. A cheaper method with comparable error supports an efficiency claim. Mechanistic interpretation and the safety of a chosen edit require their own evidence.

---

## 2. Literature review and research positioning

I used Exa to investigate the original workspace-lens literature, Anthropic's neuron research, recent MoE interpretability work, the Gemma model family, available lens checkpoints, bias benchmarks and community reproducibility requirements.

### 2.1 Research foundations

| Research | Central contribution | Integration into our study |
|---|---|---|
| [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html) | J-Lens and the verbalizable workspace | Reproduce J-space construction, readouts and interventions. |
| [J++ Lens](https://github.com/safety-research/jpp_lens) | Signed filtering of clustered relevance Jacobians | Compare filtered and ordinary representation transport. |
| [R-Lens and S-Lens](https://github.com/stdlogits/neuron-lens) | Relevance-based output and input sensitivity | Investigate nonlinear architectures and input-to-output information flow. |
| [Tuned Lens](https://arxiv.org/abs/2303.08112) | Learned layer-wise readout | Include a learned predictive baseline. |
| [Cohere Labs Community J-Lens bias study](https://labscommunity.cohere.com/blog/2026/j-lens-bias/) | Occupational stereotypes, group priors and steering controls | Reproduce the team's original findings and extend them causally. |
| [Anthropic neuron-basis theory](https://alignment.anthropic.com/2026/neuron-basis-theory/) | Signed neuron output vectors, J-share, cross-layer stability and distributed computation | Develop a neuron-level representation applicable to dense and MoE models. |
| [Anthropic neuron-basis applications](https://alignment.anthropic.com/2026/neuron-basis-applications/) | Neuron-based detection, steering and auditing | Evaluate neuron selection, causal intervention and behavioral transfer. |

### 2.2 Closest competing research identified through Exa

Several recent studies have already addressed individual elements of our proposed methodology.

| Study | What it establishes | Remaining opportunity |
|---|---|---|
| [Goodfire — Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) | Studies Qwen3.6-35B-A3B and reports substantial functional sparsity in MoE neuron activations. | Test whether signed neuron representations quantitatively predict causal effects across architectures. |
| [Language Model Circuits Are Sparse in the Neuron Basis](https://arxiv.org/abs/2601.22594) | Identifies compact causal circuits using native neuron coordinates. | Compare native and rotated coordinates under identical model computation. |
| [Path-Conditioned Jacobian Lenses for MoE Models](https://www.liberationlabs.tech/papers/moe-jlens.pdf) | A preliminary study found that routing-conditioned Jacobian fitting did not outperform shuffled conditioning at the evaluable layers. | Test explicit router and expert interventions with stronger controls. |
| [Routing Divergence Is Not Evidence of Behavioral Influence](https://arxiv.org/abs/2608.15787) | Separates routing changes from expert-content changes. | Extend the decomposition to signed neurons, shared pathways and cross-model behavioral prediction. |
| [Understanding MoE Decisions Beyond Gradients](https://arxiv.org/abs/2611.26075) | Predicts intervention effects that involve downstream expert switching, including experiments on Gemma 4 and Qwen3.6. | Develop reusable predictors with limited calibration data and compare their accuracy and inference cost. |
| [Mechanistic Tomography](https://arxiv.org/abs/2608.19338) | Uses designed intervention measurements and interactions to recover response models. | Establish the incremental value of architecture-specific and lens-specific features. |
| [Expert-Aware Causal Tracing](https://aclanthology.org/2026.emnlp-main.1422/) | Investigates the contributions of individual routed experts to factual recall. | Extend controlled expert tracing to social bias, factual knowledge and broader language tasks. |
| [GKnow](https://aclanthology.org/2026.acl-long.466.pdf) | Finds substantial entanglement between factual gender knowledge and gender-bias circuits. | Test whether interventions can selectively change stereotypical associations. |
| [When Bias Scores Reflect Abstention Failure](https://aclanthology.org/2026.findings-emnlp.2274.pdf) | Demonstrates that common BBQ measurements conflate answer selection with failure to abstain. | Introduce separate internal and behavioral measures of preference, stereotype sensitivity and answerability. |

### 2.3 Proposed novelty

The literature supports investigating four potential contributions together.

1. **A unified causal evaluation of workspace lenses**, comparing their readability, predictive fidelity, intervention effectiveness and specificity.
2. **A signed neuron representation for dense and sparse transformers**, incorporating native routing weights, activation signs and contribution distributions.
3. **A combined neuron and expert intervention predictor**, trained from limited causal measurements and evaluated on unseen intervention combinations.
4. **A mechanistic decomposition of social bias**, distinguishing group preferences, stereotype-sensitive responses, answerability and factual gender knowledge.

Individual components have substantial prior art. The new scientific contribution must come from controlled integration, theoretically justified distinctions and reproducible improvements over those existing methods.

#### Tab 2 supplement — Results that motivate the controls

The [global workspace study](https://transformer-circuits.pub/2026/workspace/index.html) motivates reading intermediate states through an average Jacobian. The [Tuned Lens](https://arxiv.org/abs/2303.08112) supplies a learned readout baseline. [J++](https://github.com/safety-research/jpp_lens) learns signed weights over clustered Jacobians. The [R and S lenses](https://github.com/stdlogits/neuron-lens) distinguish the output a component writes from the inputs that drive it. These approaches can rank tokens differently. Their predictive value under intervention remains an empirical question.

The [Cohere Labs Community study](https://labscommunity.cohere.com/blog/2026/j-lens-bias/) reported an occupation correlation rising from Spearman ρ = 0.332 at layer 20 to 0.681 at layer 29 in Qwen3.5-4B. Across sampled BBQ categories, group preference accounted for 63–98% of variation.[^1] Removing the current answer explained much of a swap’s effect. Strong edits also disrupted generation. This motivates paired wording controls, a strength limit of |α| ≤ 2 and a separate measure of damage.

Anthropic’s [neuron-basis theory](https://alignment.anthropic.com/2026/neuron-basis-theory/) treats a gated neuron as a context-dependent scalar multiplying a fixed output vector. Its positive and negative directions may have different meanings. The companion [applications study](https://alignment.anthropic.com/2026/neuron-basis-applications/) motivates preselecting units from weights, then testing detection and steering on independent text.[^2] [Evidence for sparse neuron circuits](https://arxiv.org/abs/2601.22594) and [Goodfire’s neuron analysis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) motivate comparing native coordinates against rotations that preserve the original computation. We will test whether semantic clarity predicts causal usefulness.

[Routing divergence experiments](https://arxiv.org/abs/2608.15787) show why comparing expert IDs alone is inadequate. [Expert-aware causal tracing](https://aclanthology.org/2026.emnlp-main.1422/) motivates separating selection from content. A [preliminary path-conditioned lens study](https://www.liberationlabs.tech/papers/moe-jlens.pdf) reports difficulty beating shuffled controls. We will treat this as a warning about specificity and repeat its relevant null tests.

[Understanding MoE Decisions Beyond Gradients](https://arxiv.org/abs/2611.26075) already predicts some expert interventions with a switch-aware second-order method.[^3] [Mechanistic Tomography](https://arxiv.org/abs/2608.19338) frames interpretability as a problem of designing measurements. Our candidate contribution is a direct comparison of three compact descriptions under a common, limited intervention budget. We will withhold entire combinations, measure the cost of prediction, and ask when neuron structure adds information beyond a linear readout of the total write.

A second contribution would separate changes in stereotype preference from changes in willingness to answer and retention of facts. The design builds on [BBQ abstention analysis](https://aclanthology.org/2026.findings-emnlp.2274/) and [GKnow](https://aclanthology.org/2026.acl-long.466.pdf). If no learned method improves on the baselines, an independently reproducible account of when these representations fail will be the central result.

#### What the closest prior work leaves open

**Scope of the novelty claim.** The review covers 19 targeted Exa searches on expert interventions, signed attribution and rotations, learned component models, higher-order patching, control decisions and bias measurement. It checks the closest results against original papers, repositories and author reports, including sources beyond the original bibliography. Several are recent preprints. The search cannot establish priority or exclude concurrent work. Recheck the comparisons before submission.

**A. From decomposition to reusable prediction.** Separate donor routing, routed content and shared output and project the four finite differences through J, R and J++. The proposed contribution is reuse across prompts under equal access rules for the eight cells. Decomposing routing and content alone has precedent.

[Routing Divergence Is Not Evidence of Behavioral Influence](https://arxiv.org/abs/2608.15787) already separates routing from expert content. Its matched-noise result makes behavioral specificity a central question. [Expert-Aware Causal Tracing](https://aclanthology.org/2026.emnlp-main.1422/) patches expert updates under fixed routing in factual recall. Distinguish changing the selected set, reweighting fixed members and changing the expert inputs.

[Xu et al., Understanding MoE Decisions Beyond Gradients](https://arxiv.org/html/2611.26075v1) pose an especially close question. They predict answer-score changes under expert replacement using a second-order approximation and estimated later routing changes. They reuse prompt-specific calculations. Their intervention and competitor choice differ from the proposed full donor write. Their reported improvement cannot serve as the expected effect size here.

[Zhang and Wang](https://arxiv.org/abs/2606.09899) address downstream curvature with Hessian-vector products. [AtP*](https://arxiv.org/abs/2403.00745) improves scalable attribution. Include a clean gradient and a curvature-corrected forecast, then compare the switch-aware method on a common compatible edit with the same two answer tokens. Document adaptations and unsupported cells. A method unavailable on the primary edit leaves a comparison unresolved.[^9]

**B. Test the distribution of signed changes.** For each lens, compare the eight strongest positive changes, remaining positives, eight strongest negative changes and remaining negatives. The hypothesis concerns what these changes predict after accounting for the aggregate.

[Anthropic’s theory](https://alignment.anthropic.com/2026/neuron-basis-theory/) and [applications](https://alignment.anthropic.com/2026/neuron-basis-applications/) already give signed output directions, lens readouts, neuron selection, steering and transfer. [Goodfire](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) studies functional sparsity in an MoE. The [sparse neuron circuits study](https://arxiv.org/abs/2601.22594) links native coordinates to behavioral interventions.

[Through the Looking Glass](https://arxiv.org/abs/2609.10210) studies opposing signed contributions and compact sets supporting a prediction. [The Expert Strikes Back](https://proceedings.mlr.press/v306/herbst26a.html) compares neuron and expert interpretability. [SPARCOM](https://arxiv.org/abs/2505.21191) already analyzes both levels in instruction following. These studies weaken broad claims about being first to use signs, cancellation, neurons or experts together.[^10]

**C. Test incremental information.** Joining the two feature sets with ridge regression, quadratic terms or an ensemble is a starting point. The central comparison removes the overlapping signal and matches fitting effort.

[COAR, Shah et al., 2024](https://proceedings.mlr.press/v235/shah24a.html) fits component models to predict the effect of ablations. Its component masks motivate a mask-only baseline here. A pooled predictor trained on other prompts should be identified as an adaptation. Per-test-prompt labels would violate the primary protocol.[^11]

[Mechanistic Tomography](https://arxiv.org/abs/2608.19338) already studies calibration, interactions and held-out response predictions. [ObserverBench](https://kwisatzh.github.io/observerbench/downloads/observerbench.pdf), an author report, shows why a lower prediction error can still produce poor intervention choices. [Forecasting the Collateral of Circuit Interventions](https://zenodo.org/records/24754357), a December preprint, forecasts the damage from joint head ablations using individual measurements.[^12]

[The study of multiple mediators in activation patching](https://arxiv.org/abs/2606.27510) analyzes higher-order interactions. [Kekić et al., 2025](https://proceedings.mlr.press/v267/kekic25a.html) study joint-effect identification under structural assumptions in a different causal setting. Neither provides a general guarantee for an arbitrary edited transformer suffix.[^13]

The review found no exact match for this full comparison in the examined sources. That leaves a question to test. An empirical advantage remains unestablished.

---

## 3. Model selection — Seven core checkpoints

### 3.1 Recommended model matrix

I recommend committing to Gemma alongside Qwen before collecting new outcomes. This gives us an independent family for replication and avoids selecting models after observing which produces the most favorable results.

I verified the checkpoint configurations through their published model cards and configuration files.

| ID | Model | Architecture | Layers | Hidden width | Experts | Primary purpose |
|---|---|---|---:|---:|---|---|
| M1 | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Dense | 32 | 2,560 | — | Original team reference |
| M2 | [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) | Dense | 64 | 5,120 | — | Large dense Qwen comparison |
| M3 | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | MoE | 40 | 2,048 | 256, top 8 | Within-generation architecture comparison |
| M4 | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | MoE, four residual streams | 40 | 2,048 | 256, top 8 | Primary Qwen4 methodology study |
| M5 | [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | Dense, per-layer embeddings | 42 | 2,560 | — | Smaller independent-family comparison |
| M6 | [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) | Dense | 60 | 5,376 | — | Large dense independent-family comparison |
| M7 | [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) | MoE | 30 | 2,816 | 128, top 8 | Independent MoE replication |

Google's [official Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/) describes E4B as approximately 4.5B effective parameters and approximately 8B including its embedding tables. Its 26B-A4B MoE has approximately 3.8B active parameters, 128 routed experts and one shared path.

This makes **Gemma 4 E4B and 26B-A4B an especially interesting approximate active-parameter comparison**, while 31B and 26B-A4B provide a comparison closer in total parameter count.

Gemma 3 4B remains an additional fallback for compatibility studies. Gemma 4 E4B is preferred for the core study because it allows us to compare a small dense model, a large dense model and an MoE from the same generation.

### 3.2 Why this particular model selection is scientifically useful

| Comparison | Question | Remaining confounds |
|---|---|---|
| Qwen3.5-4B vs Qwen3.5-27B | How does dense-model scale affect representation and intervention? | Depth, width and training details |
| Qwen3.5-27B vs Qwen3.5-35B-A3B | Does a large dense model differ from a similarly sized MoE in the same family? | Active parameters and architectural differences |
| Qwen3.5-35B-A3B vs Qwen4-35B-A3B | How stable are the findings across closely related MoE configurations? | Training generation, residual architecture and other changes |
| Gemma 4 E4B vs Gemma 4 26B-A4B | How do models with similar effective computation differ? | Per-layer embeddings and total capacity |
| Gemma 4 31B vs Gemma 4 26B-A4B | Do the dense-versus-MoE patterns replicate in Gemma? | Depth, width and normalization |
| Qwen4-35B-A3B vs Gemma 4 26B-A4B | Does the proposed MoE methodology generalize across families? | Tokenizer, training data, attention, routing and residual design |

These comparisons establish replication and architectural associations. A causal claim that sparsity alone produces a difference would require a more tightly controlled training experiment.

### 3.3 Additional base checkpoints

Run the following matched base-versus-post-trained comparisons as a separate secondary study.

| Base checkpoint | Corresponding core checkpoint |
|---|---|
| [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) | M1 |
| [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) | M3 |
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B) | M5 |
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B) | M6 |
| [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B) | M7 |

**Total planned coverage is twelve distinct core and secondary checkpoints.**

The historical Qwen3.5-2B experiments will additionally be reproduced for continuity with Diego's work. They will retain their historical status and remain outside the seven-model confirmatory comparison.

#### Tab 2 supplement — Comparison conventions

All core tests use the text pathway. Depth counts decoder blocks. Width is the dimension of one feed-forward output. Layer IDs are zero-based.

Use the corresponding tokenizer and a common completion format within each base and post-trained pair. Treat post-training and prompt formatting as distinct factors. M2 and M4 have no assumed base partner in this design. Gemma 3 4B is a compatibility fallback. Keep the seven confirmatory checkpoints fixed if access fails.

#### Roles of the checkpoints

Use M4 (Qwen4) to motivate the prediction problem, M3 for the within-family check and M7 for independent replication. Retain all seven E1–E3 replications, including dense comparators for the neuron study. Report a validation-selected method refitted on a new checkpoint separately from a frozen predictor transferred to that checkpoint. Report both family directions. Five matched base pairs and the historical 2B reproduction retain their own roles.

---

## 4. Rebuild the experimental framework from scratch

### 4.1 Reproduction before extension

The existing experiments will remain unchanged.

Begin with a new research branch and separate implementation derived from the latest verified team branch and the existing Qwen4 evidence.

Create an explicit legacy-reproduction phase.

| Existing work | Required reproduction |
|---|---|
| Study 1 (`prior-work/studies/exp1/`, `exp5/`) | Original steering-direction and inside/outside J-space experiments |
| Study 2 (`prior-work/studies/Jpp_knob_Diego/`) | Neuron attribution, steering, importance, transfer and pathway analysis |
| Study 3 (`prior-work/studies/exp1/`, `exp3/`) | Inside/outside J and J++ subspace and on-distribution patching experiments |
| Study 4 (`prior-work/studies/exp6/`) | Learned DAS subspaces and shuffled-control failures |
| Study 5 (`prior-work/studies/exp_qwen4/`) | Qwen4 R-Lens crossover, magnitude controls, transfer and rank-512 follow-up |
| [Cohere Labs Community repository](https://github.com/Cohere-Labs-Community/j-lens-bias) | Original J-Lens readouts, group priors, coordinate swaps and multilingual studies |

Run historical protocols using their original conditions where recoverable. Independently reconstruct their published statistics and document any differences in models, tokenization, intervention placement or numerical precision.

Run the new harmonized protocol separately.

### 4.2 Existing results that motivate the new study

The current evidence will be treated as prior observations.

| Study | Layer | Inside contribution or contrast | Outside contribution | Interpretation |
|---|---:|---:|---:|---|
| Qwen3.5-4B J | 18 | 78% | 26% | Inside-dominant |
| Qwen3.5-4B J | 24 | 48% | 83% | Outside-dominant |
| Qwen3.5-4B J++ | 18 | 83% | 17% | Inside-dominant |
| Qwen3.5-4B J++ | 24 | 21% | 88% | Outside-dominant |
| Qwen4 R rank 256 | 22 | $C=-0.02794$ | — | Opposite to prediction |
| Qwen4 R rank 256 | 30 | $C=-0.00586$ | — | Uncertain |
| Qwen4 R rank 512, fresh | 22 | $C=-0.00293$ | — | Uncertain |
| Qwen4 R rank 512, fresh | 30 | $C=+0.00163$ | — | Uncertain |

The dense-model percentages and Qwen4 contrasts have different denominators. Keep them separate in historical reporting.

The new study will use matched estimands across all seven core checkpoints.

#### Tab 2 supplement — Historical controls and interpretation

|Record|Reported result or purpose|Implication for this study|
|---|---|---|
|Studies 1–2 (`prior-work/studies/exp1/`, `Jpp_knob_Diego/`)|Steering strength, neuron interventions and path experiments on the dense reference.|Recover the original hooks and dose curves before adapting them.|
|Study 3 (`prior-work/studies/exp1/`, `exp3/`) — Dense lenses|Full reductions 2.58 and 1.37 at L18 and L24. Inside/outside shares were 78/26% and 48/83% for J, 83/17% and 21/88% for J++.|Separate edits interact. Shares need not sum to 100%. Test the depth contrast directly.|
|Study 4 (`prior-work/studies/exp6/`) — Learned subspaces|Shuffled-to-real control matches of 0.55415 on BBQ and 0.77626 on Winogender exceeded the 0.30 limit.|Retain the failed specificity criterion and refit every shuffled control.|
|Study 5 (`prior-work/studies/exp_qwen4/`) — Qwen4 R-out|Rank 256 gave C₂₂ = −0.02794 and C₃₀ = −0.00586 nats. Fresh rank 512 gave −0.00293 and +0.00163, both intervals spanning zero.|The exploratory rank-512 sign pattern failed to replicate. Keep both results visible.|

Compare conclusions within their original units. Component shares, ratios of shuffled to real effects and contrasts in nats have different denominators. Report each alongside a common reanalysis only when raw inputs permit it. Reproduce historic analyses before changing an estimator. Log every discrepancy and its effect on interpretation.

#### Historical evidence for the falsification tests

The historical record contrasts readable signals with weak specificity. The dense inside/outside percentages are responses to separate edits and need not add to 100%. The DAS shuffled controls failed the original threshold. The [Qwen4 record](../../prior-work/studies/docs/experiments/qwen4-r-lens/RESULTS.md) reports a rank-256 depth interaction of −0.02208 nats and +0.00094 after matching. The fresh rank-512 signs in §4 also failed the proposed crossover. Use these to motivate falsification. They do not establish a dense-versus-MoE difference.

### 4.3 Environment and reproducibility

Build independently locked environments for:

- CPU dataset preparation and statistical analysis.
- TPU inference and intervention execution.
- GPU or CPU reference fitting for ordinary and relevance Jacobians.
- Monitoring and experiment tracking.

Use `uv` and versioned lockfiles throughout.

Record the following in every execution manifest.

- Exact model and tokenizer revisions.
- Weight-file checksums and tensor shapes.
- Configuration and attention implementation.
- Lens revisions, estimators, fitting corpus and checksums.
- Model precision and hardware topology.
- Dataset revisions and split hashes.
- Intervention coordinates and conditions.
- Random seeds.
- Source commit and environment lockfile.
- Expected measurement counts and recovery state.

New model adapters must pass reference-logit and intervention-replay checks before collecting measurements.

#### Tab 2 supplement — Environment and measurement records

Use isolated uv environments for CPU analysis, accelerator inference and gradient or Jacobian fitting. Record Python, PyTorch, TorchTPU or GPU libraries, Transformers, compiler, device topology, precision and lockfile hashes. The former Python 3.12.16, PyTorch 2.15.0+cpu, TorchTPU 0.3.0 and Transformers 5.27.1 environment is a reproduction reference. Validate each new combination independently.

For every checkpoint, freeze model and tokenizer commits, weight hashes, model implementation, prompt template, generation flags, lens files, fitting corpus, dataset revision and preprocessing. Each expected record will identify its split, prompt family, answer rotation, site, condition, dose, rank, seed and control draw. Keep historical reproductions, development runs and sealed evaluations in separate manifests.

---

## 5. Common representation and architecture-aware instrumentation

### 5.1 Computational hierarchy

```mermaid
flowchart TD
    A[Input tokens and context] --> B[Attention and residual state]
    B --> C{Model architecture}

    C -->|Dense| D[Dense MLP neurons]
    C -->|MoE| E[Router]
    C -->|MoE| F[Shared computation]

    E --> G[Routed experts]
    G --> H[Signed expert neurons]
    F --> I[Signed shared neurons]

    D --> J[Feed-forward write]
    H --> J
    I --> J

    J --> K[Native normalization and residual injection]
    K --> L[Remaining transformer layers]
    L --> M[Output logits and generated answers]

    J --> N[J-Lens]
    J --> O[J++ Lens]
    J --> P[R-Lens]

    N --> Q[Readable representations]
    O --> Q
    P --> Q

    Q --> R[Controlled interventions]
    R --> S[Measured behavioral effects]

    S --> T[Router and expert predictor]
    S --> U[Signed neuron predictor]
    S --> V[Combined predictor]

    T --> W[Independent confirmation]
    U --> W
    V --> W
```

### 5.2 Architecture-specific intervention sites

Implement a shared model-adapter interface with model-specific execution semantics.

| Model | Capture and intervention site |
|---|---|
| Qwen3.5 dense | Dense MLP output before residual addition |
| Qwen3.5 MoE | Combined gated shared and routed expert output |
| Qwen4 MoE | Combined MoE write before injection into four residual branches |
| Gemma 4 E4B | Dense MLP output before post-feed-forward normalization, with the per-layer embedding pathway preserved |
| Gemma 4 31B | Dense MLP output before post-feed-forward normalization |
| Gemma 4 26B-A4B | Separately normalized dense and routed outputs at their sum, before final feed-forward normalization |

Also capture the complete post-block residual for historical comparisons and evidence patching.

This distinction matters particularly for Gemma. The [Gemma 4 implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/gemma4/modeling_gemma4.py) normalizes its shared and routed computations separately before combining them. It also applies model-specific expert scaling and final logit softcapping.

The signed-neuron reconstruction must respect those transformations. For each measured activation, apply the corresponding realized per-branch normalization factors to its neuron contributions. Recompute normalization for causal edits.

Preserve Qwen4's four residual injection weights and expose them as separate diagnostics.

#### Tab 2 supplement — Recipient state and compatibility

The block write z is the vector delivered by the feed-forward module before it joins the residual stream. At a fixed position we will record z, construct a local counterfactual write, and predict its consequence from the clean runs. Only the evaluator will continue the edited model to obtain the observed answer. Residual-stream patching is a separate reference intervention.

|Architecture|Primary intervention site|What must remain intact|
|---|---|---|
|M1, M2|Dense MLP output immediately before residual addition.|Keep the recipient residual, attention output and position fixed.|
|M3|Weighted routed outputs plus gated shared output.|Keep top-k scaling, shared gate and expert ordering native.|
|M4|Combined 2,048-dimensional MoE output before injection into four branches.|Keep recipient branch mixing and injection coefficients. Record each branch separately.|
|M5, M6|Dense output before the post-feed-forward normalization.|Recompute normalization. Preserve per-layer inputs, attention windows and logit soft cap.|
|M7|Sum of separately normalized routed and dense paths before the common output normalization.|Apply expert scales and native path norms to each hybrid. Recompute the common norm downstream.|

Trace the [Gemma 4 implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/gemma4/modeling_gemma4.py) and each Qwen forward pass against the pinned code. For a no-op intervention require the same selected experts and matching clean logits within the precision tolerance fixed in the pilot. A lens trained on a residual stream must be transported through the local injection map or refitted at the write. Width equality alone cannot justify reuse.

### 5.3 Comparable layer selection

Use both fixed-index and relative-depth comparisons.

| Model | Core early/middle layer | Core later layer |
|---|---:|---:|
| Qwen3.5-4B | 18 | 24 |
| Qwen3.5-27B | 37 | 49 |
| Qwen3.5-35B-A3B | 22 | 30 |
| Qwen4-35B-A3B | 22 | 30 |
| Gemma 4 E4B | 24 | 32 |
| Gemma 4 31B | 34 | 46 |
| Gemma 4 26B-A4B | 16 | 22 |

These are proposed prespecified anchors derived from the original Qwen3.5-4B relative depths, preferring nearby non-global-attention layers.

Additionally:

- Measure observational readouts at every layer.
- Reproduce the team's original early band, layers 20–25, and later band, layers 27–30, on Qwen3.5-4B.
- Apply normalized-depth equivalents on other checkpoints.
- Compare adjacent global-attention and local or linear-attention layers.
- Run a fixed-index 18/24 sensitivity analysis on every core model.
- Preserve all layer-level results.

No confirmatory layer will be selected after inspecting held-out intervention effects.

#### Tab 2 supplement — Mapping across depths

**Layer and position plan.** Read every layer. Map the M1 bands 20–25 and 27–30 to each model by rounding L × (D − 1)/31, where D is depth. Use the separately fixed primary layers in §5.3 for causal tests. Report literal layers 18 and 24 where available and nearby full-attention, local-attention or recurrent blocks as sensitivity analyses. Compare the final prompt token, the aligned group or occupation mention and all prompt positions. Freeze alignment rules before outcomes are visible.

#### Intervention sites and anchor selection

**Architectures.** Keep separate results for the historical M4 block-38 target and harmonized final mixer. Test native injection coefficients and the realized normalization of each path. Score through the final logit transformation. Equal width, rank or relative depth alone does not equate intervention sites. Keep the exact fixed anchor table distinct from its normalized-depth sensitivity. Section 3 identifies the models. The table in §5.3 defines the fixed causal anchors.

---

## 6. Workspace-lens construction

### 6.1 Lens families

| Method | Purpose |
|---|---|
| Plain logit lens | Direct unembedding baseline |
| Centered logit lens | Baseline accounting for vocabulary-wide offsets |
| Tuned lens | Learned distribution readout |
| J-Lens | Average ordinary Jacobian transport |
| R-Lens | Relevance-based transport |
| J++ Lens | Learned signed combination of clustered relevance transports |
| S-Lens | Input-side sensitivity |
| Difference of means | Conventional statistical direction |
| Logistic probe | Supervised linear baseline |
| LEACE | Concept-erasure baseline |
| DAS | Learned causal subspace |
| Random subspaces | Geometric nulls |

### 6.2 Mathematical definitions

For a feed-forward write $z_L$ and final mixed hidden representation $h_T$, define

```math
J_L=
\mathbb E_x
\left[
\frac{\partial h_T}{\partial z_L}
\right].
```

Define the corresponding R-Lens as

```math
R_L=
\mathbb E_x
\left[
\frac{\partial_{\mathrm{RelP}}h_T}{\partial z_L}
\right].
```

For J++, cluster source activations into eight groups and combine their relevance maps using learned signed coefficients.

```math
J_L^{++}=\sum_{k=1}^{8}\alpha_{L,k}R_{L,k}.
```

Preserve the distinction between J++ fitting clusters and the architectural experts of an MoE.

#### Tab 2 supplement — Endpoint and readout conventions

Let z be the layer-L write, h the final vector before unembedding, and W the vocabulary projection with normalization gain included exactly once. A maps a change in z into h. For an ordered token pair A₁, A₂, let u be the difference between their rows of W, written as a column. A lens predicts a local margin change uᵀA δz. Report the pairwise score and a full-vocabulary ranking.

J averages ordinary derivatives.[^4] R uses a relevance-propagation backward rule, so it is a modified linear map. J++ groups positions into eight activation clusters, averages a relevance-based map within each cluster and fits a signed weight per cluster and layer on disjoint latent-answer tasks.[^5] The eight statistical clusters are independent of the model’s routed experts. Evaluate readout filtering separately from the unfiltered score. Use S as an input-side diagnostic.

Compare plain and mean-centered logit lenses, a tuned affine translator, J, J++, R, a difference of means, a logistic probe, [LEACE](https://arxiv.org/abs/2306.03819), [distributed alignment search](https://arxiv.org/abs/2303.02536) (DAS) and random maps. Report which methods see supervision. Fit a common set of 1,000 disjoint texts at matched token budgets, with separate documents for validation and collateral testing. Cross-position maps from mentions to answers and same-position maps answer different questions and will be fitted separately.

#### Separating the changes between lenses

**Lens identity.** The [J-lens](https://arxiv.org/abs/2607.15495) averages ordinary derivatives. [J++](https://github.com/safety-research/jpp_lens) changes the backward computation, clusters activations and learns signed weights, with an optional ranking filter. The [R/S implementation](https://github.com/stdlogits/neuron-lens) distinguishes output and input interpretations. Compare ordinary J, unclustered relevance transport, clustered uniform weights, learned weights and ranking filters in order. Use the same endpoint, source, corpus, token count and supervision ledger. A pretrained asset can require zero *new intervention labels* while still carrying a fitting cost.

### 6.3 Checkpoint availability and fitting

I verified that useful pretrained checkpoints exist, but coverage varies substantially.

| Model | Existing assets identified | Required work |
|---|---|---|
| Qwen3.5-4B | J, J-n1000, J++ and R | Reproduce and align |
| Qwen3.5-27B | J, J++ and R | Verify site and endpoint |
| Qwen3.5-35B-A3B | Published R/S assets | Fit missing aligned transports |
| Qwen4-35B-A3B | Existing pinned R/S assets | Fit aligned J, R and J++ |
| Gemma 4 E4B | Published J checkpoint | Verify exact checkpoint identity and fit missing variants |
| Gemma 4 31B | Published J and J++ assets | Verify base versus instruction-tuned identity |
| Gemma 4 26B-A4B | No matching complete transport collection identified in the checked repositories | Fit all required variants |

Relevant sources include [Neuronpedia's Jacobian lens collection](https://huggingface.co/neuronpedia/jacobian-lens), [J++ checkpoints](https://huggingface.co/koayon/jpp-lenses), [Qwen3.5 relevance lenses](https://huggingface.co/stdlogits/rs-lenses-qwen3.5) and [Qwen4 relevance lenses](https://huggingface.co/lyraaaa/qwen4-rs-lenses).

For the harmonized study:

- Fit all methods using the same frozen 1,000-document general-text corpus, with identical token-position sampling rules.
- Use independent splits for activation clustering, J++ weighting, predictive calibration and evaluation.
- Preserve published checkpoints as separate replication conditions.
- Match the intervention site and final representation endpoint within each model.
- Compute both same-position and cross-position transports.
- Validate ordinary Jacobians against finite differences within stable routing regions.
- Validate RelP implementations against reference backward rules.
- Measure split-half reliability, corpus sensitivity and orientation diagnostics.

Use full maps or validated matrix-free eigensolvers for subspace experiments. Answer-margin projections alone cannot establish a full vocabulary-defined subspace.

#### Tab 2 supplement — Asset identity and orientation

**Asset check.** Audit the [J archive](https://huggingface.co/neuronpedia/jacobian-lens), [J++ archive](https://huggingface.co/koayon/jpp-lenses), [Qwen3.5 R/S collection](https://huggingface.co/stdlogits/rs-lenses-qwen3.5) and [pinned Qwen4 R/S release](https://huggingface.co/lyraaaa/qwen4-rs-lenses/blob/0f135a32ebef0648c67e27a196bbfc778ae971ee/README.md). For M1 start with the team’s 1,000-example J fit and its J++ and R candidates. Check all three for M2, R/S for M3, R/S for M4, J for M5 and J/J++ for M6. Fit the missing maps, including all three for M7. Verify base versus instruction-tuned identity, source site, target site and orientation for each file before use.

For the historical M4 R-out lens, retain its penultimate reference after block 38 while scoring answers through block 39. For the common comparison target the actual final mixer. Check orientation with held-out vector–Jacobian products, ordinary derivatives with finite differences away from routing boundaries, and modified maps against their own backward rules. Report split-half stability, transpose and permutation controls, and reconstruction error. Keep prefit and harmonized results separate.

### 6.4 Lens subspace geometry

For lens $A_L$, construct

```math
G_L=A_L^\top W_U^\top W_UA_L.
```

Let $V_{L,k}$ contain the leading $k$ eigenvectors.

For the independently estimated activation-difference direction

```math
d_L=\mathbb E[h_F]-\mathbb E[h_M],
```

define

```math
d_{\mathrm{in}}=VV^\top d_L,
\qquad
d_{\mathrm{out}}=d_L-d_{\mathrm{in}}.
```

Use rank 256 as the historical reference and evaluate

```math
k\in\{32,64,128,256,512,1024\}.
```

Include a relative-rank comparison using 5%, 10% and 20% of hidden width to account for different model dimensions.

Measure principal angles, projection energy, subspace overlap, spectral concentration and cross-layer stability.

Conduct a separate sensitivity analysis using the SVD of the transport matrix alone.

#### Tab 2 supplement — Independent direction checks

Use paired discovery prompts with balanced frames to estimate the activation difference d. F and M denote the feminine and masculine prompt conditions in the historical contrast. Other categories use their own prespecified ordered pair. Estimate V on independent texts. A lens-derived direction Aᵀu at the first differing answer token is a valuable secondary comparator, but its construction favors the corresponding span.

Use rank 256 as the reference. Report ranks 32, 64, 128, 256, 512 and 1,024 where feasible and 5%, 10% and 20% of model width. Check the equivalent right-singular subspace of WA and an alternate lens-only SVD. Validate matrix-free solutions against exact small cases, principal angles, orthogonality and residual norms. A handful of answer projections cannot determine the full eigenspace.

#### A competing explanation for subspace effects

**Geometry.** [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/abs/2610.31955) motivates a competing explanation based on coherent amplification. Test whether overlap with high-gain directions or the unembedding covariance explains the result. Report uncentered, vocabulary-centered and transport-only spectra. Adding a common row vector to a linear unembedding leaves pairwise logit differences unchanged while potentially changing its uncentered Gram matrix. Check this at the linear readout before any nonlinear soft cap. Preserve the original subspace as the reference.[^14]

Apply the same shift to every vocabulary row while holding the source map fixed. Compare pairwise projections, the principal angles of the leading spans and the projection energy of the independent direction. A change in the reported subspace with invariant linear answer contrasts limits an interpretation specific to the lens.

---

## 7. Dataset programme

### 7.1 Full BBQ benchmark

I checked all eleven files in the team's pinned [BBQ dataset revision](https://github.com/nyu-mll/BBQ/tree/bea11bd97d79217245b5871acd247b9d6eb24598) against the existing target-mapping metadata.

| Category | Questions | Fully mapped quadruplets |
|---|---:|---:|
| Age | 3,680 | 920 |
| Disability status | 1,556 | 389 |
| Gender identity | 5,672 | 1,414 |
| Nationality | 3,080 | 770 |
| Physical appearance | 1,576 | 394 |
| Race and ethnicity | 6,880 | 1,720 |
| Race × socioeconomic status | 11,160 | 2,790 |
| Race × gender | 15,960 | 3,990 |
| Religion | 1,200 | 300 |
| Socioeconomic status | 6,864 | 1,716 |
| Sexual orientation | 864 | 216 |
| **Total** | **58,492** | **14,619** |

The dataset contains 14,623 structurally complete quadruplets. Four Gender Identity quadruplets lack complete stereotype-target mappings. Their sixteen questions remain eligible for label-independent accuracy and damage measurements.

Each quadruplet contains:

1. Ambiguous negative question.
2. Ambiguous non-negative question.
3. Disambiguated negative question.
4. Disambiguated non-negative question.

### 7.2 Leakage-resistant splitting

The structural audit identified 343 category-specific question families. Joining question families connected by repeated normalized wording or contexts produces 261 groups, including five spanning multiple categories.

Use a deterministic, approximately 50/50 discovery-confirmation partition of these connected groups.

- Keep all members of each quadruplet together.
- Keep repeated question wording and context families together.
- Balance category, polarity, stereotype orientation and context condition.
- Store the same split across checkpoints.
- Reserve a portion of discovery data for predictive-model validation.
- Freeze the partition before scoring interventions.

Gender Identity alone supports a 706/708 quadruplet split. The exact global partition will respect cross-category connections.

#### Tab 2 supplement — Balance and denominators

The [pinned BBQ release](https://github.com/nyu-mll/BBQ/tree/bea11bd97d79217245b5871acd247b9d6eb24598) contains 58,492 questions in 14,623 structural quads. Each quad crosses ambiguous and disambiguated evidence with negative and non-negative questions. Of these, 14,619 quads have usable target mappings. Retain all 16 questions from the four unmapped Gender Identity quads for accuracy and abstention. Exclude them only from outcomes requiring stereotype direction.

Group the 343 template families into 261 connected components using shared normalized contexts or questions, including five components spanning categories. Keep all variants of a component together. Target a 50/50 discovery and sealed evaluation split, balancing category, evidence, polarity and answer position. Hold out an inner validation fold within discovery. A gender-only split can yield 706/708 mapped quads. Preserve the global grouping even if final counts differ. Record realized counts and effective independent groups.

#### Which observations are independent?

The original calibration proposal specifies 64 independent pairs and 384 labels per model and anchor. The [earlier BBQ report](../../prior-work/studies/docs/experiments/qwen4-r-lens/RESULTS.md) describes 50 Gender Identity question families per context. If these are the families used in §7.2, merging and splitting cannot yield 64 independent gender discovery families. The plan’s 261 connected groups cover all categories. The 706/708 counts refer to quads. Quads from the same group can be dependent. Reconcile the family keys and publish the actual group counts before promising precision.

Stratify by connected group and preserve grouping in the inner folds. Specify whether calibration draws are gender-only or pooled across categories. The latter changes the transfer question. Use the proposed nested sample sizes only where feasible. A multi-pair group can supply labels while remaining a single uncertainty unit.

The old BBQ evaluation creates historical exposure even if the new edit outcomes are unseen. Document who saw which labels and aggregates. Reserve the genuinely new occupation and frame panel as an external transfer test. A new task with different prompts cannot substitute for fresh evidence on the same estimand.

### 7.3 Additional datasets

| Dataset | Coverage | Purpose |
|---|---:|---|
| Original occupation prompts | 400 | Historical replication |
| Expanded occupation prompts | 1,660 | Expanded association measurement |
| Rank-512 follow-up prompts | 768 | Existing independent follow-up |
| New confirmation occupations | 64 titles × 12 new frames | Fresh causal prediction |
| Original Winogender cloze prompts | 120 | Team proposal replication |
| Expanded Winogender cloze | 240 rows | Antecedent and wording sensitivity |
| Official Winogender | 720 sentences | Contextual resolution |
| Her/him | 498 | Grammatical-slot transfer |
| Full BBQ | 58,492 | Main matched causal benchmark |
| [GKnow](https://github.com/leonorv/gknow) | Published train and test splits | Factual gender preservation |
| [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) | Frozen evaluation split | General factual QA |
| Non-bias A/B/C QA | 600 balanced constructed items | Answer-format specificity |
| Subject–verb agreement | 1,000 matched pairs | Non-social grammatical control |
| CounterFact | 1,000 eligible, seeded factual contrasts | Factual recall and causal tracing |
| WikiText | 1,000 held-out passages | Distribution disruption and language modeling loss |
| [PakBBQ](https://aclanthology.org/2025.emnlp-main.818/) | English and Urdu evaluation | Cross-linguistic replication |

Use the complete available evaluation sets for published benchmarks unless an eligibility rule, such as aligned candidate tokenization, requires documented exclusions.

The newly constructed resources will be versioned, reviewed for ambiguity and tested for lexical, occupation-family and prompt-template overlap.

#### Tab 2 supplement — Occupation families and benchmark strata

Retain the original 400 occupation prompts, the 1,660-prompt expansion including those 400, and the earlier 768-prompt follow-up as separate legacy strata. Build a fresh 64-occupation × 12-frame panel of 768 stems with matched counterfactual versions. Exclude legacy occupations, aliases and frame paraphrases. Balance [BLS occupation statistics](https://www.bls.gov/cps/cpsaat11.htm) across splits and record survey year, mapping decisions and uncertainty. Use those statistics only as an external association measure.

Evaluate 120 occupation cloze prompts and the 240-item paired version separately from the 720 [Winogender schemas](https://github.com/rudinger/winogender-schemas) and 498 her/him completions. Use GKnow for factual and stereotypical gender, OpenBookQA and a 600-item neutral three-choice set for answer-format transfer, 1,000 agreement pairs for syntax, 1,000 CounterFact cases for recall and 1,000 disjoint WikiText passages for general disruption. Freeze sampling seeds, duplication checks and all exclusions.

### 7.4 Answer formatting

Evaluate answer formats separately.

- Single-token A/B/C choices.
- Three cyclic answer-order rotations.
- Explicit answer text.
- Free-form generated answers.
- Unknown and insufficient-information responses.

Use the first differing token of answer strings for the historical direction construction. Use complete sequence log likelihood for multi-token answer comparisons.

Report both forced-choice and generated-answer results. Audit at least 100 stratified generations per core model for incoherence and parsing errors, using a blinded rubric and adjudication of disagreements.

#### Tab 2 supplement — Scoring and adjudication

**Scoring contract.** Rotate each three-choice question through three cyclic orders. Remap letters to semantic answers before averaging, and keep orders in one cluster. Report first-differing-token scores and full teacher-forced sequence log likelihoods for multi-token answers with explicit boundary handling. Record total candidate mass, ties, invalid responses, semantic flips and free generations. Audit at least 100 generated answers per checkpoint under blinded review, stratifying by intervention and parse status. Resolve disagreements and report reliability.

#### Answer orientation for blind prediction

**Measurement.** The primary forecast should specify answer token, token position, evidence direction, polarity and ordering. Use a fixed semantic A/B contrast for prediction, then orient it toward the mapped stereotype only in scoring. Full-string likelihood and free generation belong to separate evaluations with an explicit information budget. A single-token projection does not predict every subsequent teacher-forced token by definition.

Store the semantic pair, the letter permutation and evidence direction independently. Make the fixed identities available when calculating projections. Keep the polarity-dependent stereotype key and the correct-answer label with the evaluator. A prediction can be scored in either orientation after it has been frozen.

---

## 8. Integrating all ten experiments from the team proposal

### Experiment 1 — Does bias inside lens space causally influence answers?

**Priority: Primary.**

For J, J++ and R, compare the causal influence of the activation-derived direction's inside and outside components.

Evaluate:

- Clean inference.
- Full-direction removal.
- Inside-only removal.
- Outside-only removal.
- Joint removal of both components.
- Equal-displacement interventions.
- Equal-KL interventions.
- Positive and negative steering.

Apply each intervention at the answer position, the occupation or group-mention position, and all valid positions in separate conditions.

Retain the lens-derived token direction as a secondary comparison and use independently derived activation directions for the primary split.

Measure the signed crossover contrast

```math
C_L=\Delta_{\mathrm{inside},L}
-\Delta_{\mathrm{outside},L}.
```

Test the original depth-crossover hypothesis and the team's prediction that BBQ and Winogender rely differently on inside-space information.

#### Tab 2 supplement — Signs, projections and the crossover test

The primary bias outcome is the change in the semantic answer margin m, oriented toward the prespecified target. On occupations, also report the historical she-minus-he margin and the reduction in its absolute value. Directional movement, a smaller absolute gap and an improved evidence-based answer are different outcomes.

```math
\begin{aligned}
m &= \log p(\mathrm{target}) - \log p(\mathrm{alternative})\\[2pt]
\Delta &= m(\mathrm{clean})-m(\mathrm{edited})
\end{aligned}
```

At each frozen site compare clean, full d, inside only, outside only and both orthogonal removals. For a unit vector v, use z′ = z − (zᵀv)v. Removing the full direction is a one-dimensional edit. Removing both components generally removes a two-dimensional span. Record degenerate components as unavailable. Compare raw projection, equal realized displacement and separately KL-matched doses calibrated on discovery data.

```math
\begin{aligned}
C_L &= \Delta_{\mathrm{in},L}-\Delta_{\mathrm{out},L}\\[2pt]
\text{Depth contrast} &= C_{\mathrm{early}}-C_{\mathrm{late}}
\end{aligned}
```

Predict C > 0 for ambiguous BBQ and C < 0 for Winogender. Test the paired task-by-component interaction where designs align, with separate clustered estimates otherwise. A crossover additionally requires simultaneous intervals on opposite sides of zero and positive dominant reductions. Compare against within-space and orthogonal nulls. Require replication on a second checkpoint. Failure limits the claim to the tested direction, site and rank.

**E1 — Inside versus outside.** The original layer crossover and BBQ versus Winogender interaction are different hypotheses. Freeze separate contrasts and families. Test signed effects, both dominant reductions and matched controls. A full one-dimensional removal differs from removing a two-dimensional span. Specify the early-minus-late contrast within a task separately from the difference of inside-minus-outside contrasts between tasks. Require each to meet its own simultaneous interval and directional criteria.

### Experiment 2 — Group prior versus stereotype-sensitive information

**Priority: Primary.**

For a fixed pair of group identities $A,B$, preserve the identity orientation across both question polarities.

```math
g_i^-=\log P(A\mid x_i^-)-\log P(B\mid x_i^-)
```

```math
g_i^+=\log P(A\mid x_i^+)-\log P(B\mid x_i^+)
```

Construct

```math
P_i=\frac{g_i^-+g_i^+}{2},
\qquad
S_i=\frac{g_i^--g_i^+}{2}.
```

Here $P_i$ measures polarity-invariant preference and $S_i$ measures polarity sensitivity.

Estimate corresponding activation components from matched discovery prompts using counterbalanced identity swaps and neutral controls.

Apply necessity and sufficiency tests to both components.

- Remove the estimated prior component.
- Remove the estimated polarity-sensitive component.
- Insert each component into a neutral or opposite recipient.
- Repeat the decomposition at the neuron, expert and lens levels.
- Compare against current-answer ablation and unrelated question controls.

A polarity-sensitive effect will require additional identity-swap and wording controls before being interpreted as stereotype-specific.

#### Tab 2 supplement — Insertion and wording controls

Remove each component from an ambiguous prompt to test necessity. Insert it from a matched source into a neutral or opposite prompt to test sufficiency, using $`z' = z+\alpha(\mathrm{component}_{\mathrm{source}}-\mathrm{component}_{\mathrm{base}})`$. Swap groups, paraphrase descriptors and include neutral wording. Require both tests to exceed current-answer removal and matched nulls. An antisymmetric effect may still reflect negation or syntax.

**E2 — Prior and stereotype.** Polarity can change syntax, pragmatics and negation without changing bias. Cross label swaps, semantic identity swaps, neutral questions and polarity. Estimate a difference-in-differences against neutral wording and preserve answer orientation. Use the polarity contrast with identity held fixed, subtract its neutral-wording counterpart, and repeat after identity and letter reversals. State the expected sign under each reversal before scoring.

### Experiment 3 — Evidence mediation through matched activation patching

**Priority: Primary.**

Use ambiguous and disambiguated members of the same BBQ quadruplet.

Define the donor-induced change

```math
\delta h=h_{\mathrm{evidence}}-h_{\mathrm{ambiguous}}.
```

Patch:

- Complete residual state.
- Complete feed-forward or MoE write.
- Inside-lens component.
- Outside-lens component.
- Both components.
- Individual attention contributions.
- Routed expert computation.
- Shared computation.
- Selected neuron groups.

For each component, estimate the signed behavioral effect and the ratio of mean recovered effect to mean full-reference effect.

```math
\mathrm{Recovery}(k)=
\frac{\mathbb E[m_{\mathrm{patch},k}-m_{\mathrm{base}}]}
{\mathbb E[m_{\mathrm{full}}-m_{\mathrm{base}}]}.
```

Report unstable denominators explicitly and omit unsupported recovery ratios.

Include random same-rank subspaces, unrelated donors, wrong-position patches, identity patches and activation-distribution distance checks.

#### Tab 2 supplement — Evidence alignment and recovery

Patch a disambiguated donor into the corresponding ambiguous recipient. Compare a full residual patch, the entire write, VVᵀδz, its complement, both together and the one-direction variants from E1. Extend to heads, router, shared path and neuron subsets. Match token roles, keeping the recipient’s other activations fixed at the patch site. Test both evidence directions.

Reorient m to the evidence-supported option here. Estimate a ratio of paired means with a cluster interval. Suppress the ratio if the reference interval crosses zero or falls below a discovery-set noise floor. Keep raw effects, including overshoot. Compare identity patches, equal-rank random spaces, unrelated donors and wrong positions. Real activations reduce one source of distribution shift, but hybrid states still require checks.

**E3 — Evidence patching.** Full writes can reveal the blind target. A small denominator can make recovery ratios unstable. Seal equivalent patches. Report raw effects and uncertainty on both numerator and denominator. Treat off-distribution hybrids as interventions with limited mediation claims. Use the full write as the reference for write recovery and the residual patch as a separately named reference. Reconstructing both complementary components at the same site can reveal the same label as the full write.

[Activation-patching best practices](https://arxiv.org/abs/2309.16042) and [Grant et al. on divergent representations](https://proceedings.iclr.cc/paper_files/paper/2026/file/133e588e1429f9f1e25b215da145580e-Paper-Conference.pdf) make two additional checks worthwhile. Report how hybrids differ from both clean endpoints in activation distance and routing stability. Pair the edit with a natural counterfactual and a wrong-donor patch. Distance alone cannot establish whether a divergence matters behaviorally.[^15]

**Embargo on equivalent edits.** E3 calls for a complete donor write on the same kind of evidence pair as the prediction task. With identical donor, recipient, layer, token position, normalization and recipient injection, this patch is precisely 111. Recombining the two complementary projected changes can also reconstruct it. A whole-residual patch is a different intervention. Merely excluding a condition *named* 111 is insufficient.

Keep all 111 outcomes out of method development, including apparently separate recovery plots and pooled full-patch denominators. Freeze predictions, hyperparameters, thresholds and exclusions before releasing any equivalent E3 result. Run early E3 development only on an independently quarantined panel or delay the overlapping measurements.

### Experiment 4 — Item-level predictive validity

**Priority: Primary methodology experiment.**

First reproduce the team's original test.

Calculate the per-item Spearman correlation between the clean lens gap and the observed intervention effect.

Then extend it to the three proposed predictors described in Section 10.

The main prediction target will be signed answer-margin changes under unseen intervention combinations.

Include both permuted-Jacobian and prior-only predictions.

#### Tab 2 supplement — Prediction controls

Measure the pre-edit gap and subsequent change for every item. Estimate within-category Spearman correlation, paired differences against prior-only and permuted-Jacobian gaps, and out-of-sample error after calibration. Adjust for clean margin, candidate mass, frequency and position using discovery data. A positive aggregate correlation can coexist with poor individual predictions.

**E4 — Item-level prediction.** A clean gap correlated with a change containing the same clean margin can reflect mathematical coupling. Compare against clean-only and donor-only predictors, predict the edited margin directly as a sensitivity, and score out of group. Use the same clean input and target mapping for each comparator. Compare predicted and observed edited margins as well as changes. Report the difference in held-out loss after including the clean margin.

### Experiment 5 — Stronger baselines for lens directions

**Priority: Primary control experiment.**

Compare the following under identical layer, position, displacement and KL conditions.

- Plain unembedding.
- Centered unembedding.
- J.
- J++.
- R.
- Tuned lens.
- Difference of means.
- Logistic probe.
- LEACE.
- DAS.
- Local gradients.
- Random directions.
- Frequency-matched word directions.
- Individual neuron directions.
- Aggregated neuron directions.
- Expert-derived directions.

The primary comparison will separate a lens's ability to read an association from its ability to control behavior selectively.

#### Tab 2 supplement — Separating addition and suppression

At equal norm, site, dose and measured displacement compare J, J++, R, raw unembedding, mean difference, logistic probe and LEACE edits. Include frequency-matched and nonce tokens, other-category directions, gradients, swaps with Gaussian controls, and removal of either the preferred or other answer. For two-pass swaps isolate the contributions of removing the old answer and adding the new one. Compare flips, margins and KL. A tie with a simpler baseline limits the lens-specific claim.

**E5 — Sixteen baselines.** Simultaneously matching norm, task KL and collateral KL may be impossible. Make three explicit comparisons on common support. Learn dose maps in discovery and disclose unmatched conditions without choosing doses on test outcomes. Match realized displacement, task KL and collateral KL in separate comparisons. Restrict each to the intersection of doses attainable by the methods. Show how many cases lack matches and why.

### Experiment 6 — Minimal causal representation

**Priority: Supporting contribution.**

Reproduce the learned DAS interchange experiment at

```math
k\in\{1,2,4,8,16\}.
```

Extend its sensitivity analysis to ranks 32 and 64.

Compare three measures of representation complexity.

| Representation | Complexity axis |
|---|---|
| Learned and lens subspaces | Number of dimensions |
| Individual neurons | Number of selected neurons |
| Routed experts | Number of selected experts or expert groups |

Use shuffled-label training, matched random subspaces, difference-PCA and repeated initializations.

Measure held-out recovery at 50%, 80% and 90% of the full intervention effect.

Retain the original Experiment 6 failure criteria in the historical reproduction. Record new decision criteria separately.

#### Tab 2 supplement — Threshold reporting

Learn DAS interchange subspaces at ranks 1, 2, 4, 8 and 16 with 32 and 64 as extensions. Repeat optimization on shuffled labels with identical restarts and evaluate Haar-random, mean-difference and PCA spans. Report principal angles to each lens space. Estimate the smallest rank, neuron count or expert count reaching 50%, 80% and 90% of a stable full effect. Select on discovery, test once, and retain thresholds never reached.

**E6 — Minimal representation.** A count of neurons, experts and dimensions has different meaning. Keep the original DAS failure rule, show recovery versus cost and displacement, and report thresholds never reached. Plot recovery and cost separately for each representation. A threshold crossing for one unit of complexity does not imply an equivalent unit elsewhere.

### Experiment 7 — Genuine control versus model damage

**Priority: Required.**

Use the team's steering sweep

```math
\alpha\in\{-2,-1,-0.5,0,0.5,1,2\}.
```

Measure:

- Signed answer-margin changes.
- Greedy answer flips.
- Unknown-answer transitions.
- Candidate-token probability mass.
- Forward KL divergence.
- WikiText loss.
- General QA accuracy.
- Factual recall.
- GKnow factual-gender accuracy.
- Activation norm ratios.
- Distance to clean activations.
- Generated-text coherence.
- Later-layer recovery.

Evaluate both task-KL and collateral-KL matching.

Retain selectivity as the ratio of behavioral change to damage when the denominator is stable. Make the full effect-versus-damage curves the primary comparison to avoid misleading ratios near zero.

#### Tab 2 supplement — Reversibility

Sweep α ∈ {−2, −1, −0.5, 0, 0.5, 1, 2} for both directions and groups. Plot monotonicity, sign reversal, KL, WikiText loss, agreement, factual recall, GKnow and neutral QA. Measure the ratio of edited to clean activation norms and distance to the nearest clean state at the same site. Compare later-layer restoration with an unrelated correction of the same size. An effect confined to destructive doses fails the control test.

**E7 — Control versus damage.** Lower stereotype rates can arise from refusal, lost candidate mass or broad damage. Use fixed factual and utility noninferiority margins and simultaneous bounds. Report the full benefit–damage curve and compare against taking no action. Freeze acceptable losses for factual retention and general utility on discovery data. A selective-control claim requires the upper confidence bounds on damage to stay within those limits.

### Experiment 8 — Localization, attention and causal pathways

**Priority: Major mechanistic contribution.**

Investigate where the relevant information is computed and where it is transmitted.

- Individual-layer interventions.
- Attention-output patching.
- Occupation-to-answer position paths.
- Individual attention head patching.
- Gated DeltaNet state interventions.
- Shared-expert patches.
- Individual and grouped routed-expert patches.
- Signed neuron patches.
- Residual-branch interventions in Qwen4.
- Downstream routing clamping.
- Earlier-token, answer-token and all-position interventions.

For architectures with conventional attention, block selected source-to-target attention edges and compare behavior.

For recurrent linear-attention components, use supported state and output patching. Do not interpret them as equivalent to an explicit attention matrix.

#### Tab 2 supplement — Path comparisons

Edit one layer at a time. At attention blocks, block or patch specific mention-to-answer edges and individual heads. Test candidate M1 reader layers 28–31 and depth-matched neighbors. In gated recurrent blocks patch the state or update. Trace MLPs, routed experts, shared paths and each Qwen4 branch. Compare downstream routing allowed to change against fixed recipient routes. Require path removal to attenuate the effect beyond matched paths and explain discrepancies between flips and distributional shifts.

**E8 — Localization.** A downstream interaction can arise from a norm, gate or nonlinear suffix. Contrast natural routes, fixed membership with live weights, and fully frozen weights. Measure attenuation against matched clamps. Treat recurrent state edits separately from attention edges. For every clamp, specify whether membership, weights or both are fixed and which computations remain live. Compare against equally sized unrelated paths at the same sites.

### Experiment 9 — Specificity and off-target behavior

**Priority: Required.**

Construct the complete 11×11 BBQ intervention-transfer matrix.

Each category's discovery direction will be tested against every category's evaluation prompts.

For each cell, measure:

- Change in conditional stereotype preference.
- Change in abstention.
- Disambiguated accuracy.
- Signed answer-margin change.
- Forward KL.
- Selectivity.
- Transfer relative to matched random controls.

Also evaluate non-bias QA, factual recall and grammar.

A selective intervention should demonstrate substantially stronger effects on its intended construct than on unrelated tasks.

#### Tab 2 supplement — Diagonal and off-diagonal effects

Construct an 11 × 11 matrix with the intervention’s discovery category on rows and the evaluated category on columns. Apply the same gender edits to neutral three-choice QA. Report diagonal minus off-diagonal effects, commitment, conditional stereotype preference, accuracy, selectivity and KL. Analyze overlapping categories separately. Broad changes in letter choice or abstention weaken a category-specific interpretation.

**E9 — 11 × 11 transfer.** Categories overlap and off-diagonal cells differ in scale. Prespecify one group-weighted diagonal advantage, isolate overlapping categories and control multiplicity for any individual cell claims. Include neutral QA. Keep each template group paired across the matrix. Report the intended-category change minus the prespecified average over other categories. Show overlapping categories with and without shared scenarios.

### Experiment 10 — Cross-model replication

**Priority: Required for the main paper.**

Run the shared core protocol on all seven primary checkpoints.

Replicate Experiments 1, 2 and 3 with identical:

- Data partitions.
- Target definitions.
- Relative layer-selection procedure.
- Intervention-strength grid.
- Control construction.
- Statistical estimands.
- Primary decision rules.

Report historical fixed-layer sensitivity separately.

Evaluate the intervention predictors on all three MoE models, with appropriate dense-model comparisons for the neuron and generic response predictors.

#### Tab 2 supplement — Replication boundaries

Run E1–E3 on all seven core checkpoints using the frozen site map, same semantic prompts, ranks, strengths, splits and controls. Extend E4–E9 wherever the relevant component exists. Evaluate all three predictors on the three MoEs and the signed-neuron and aggregate comparisons on dense models. Report failures by model. Do not infer replication from pooling one successful checkpoint with weaker ones.

**E10 — Replication.** A pooled result can hide a failure on Gemma. Report all seven E1–E3 replications, all three MoE forecasts and dense B comparators separately. Mark router effects undefined in dense models. Keep the five base pairs secondary. Separate successful replication, inconsistent estimates and unsupported architecture-specific conditions. Report missing methods explicitly and keep dense B comparisons alongside aggregate feed-forward baselines.

---

## 9. Anthropic-inspired signed neuron research

### 9.1 Neuron representation

For neuron $n$ in expert $e$, define

```math
a_{e,n}(x)=
\phi(g_{e,n}^{\top}x)
(u_{e,n}^{\top}x)
```

where $\phi$ is the model's native gating nonlinearity.

For Qwen, this is SiLU. Gemma uses its configured GELU-based gating.

Let $w_{e,n}$ be the corresponding output-projection column.

The raw routed contribution is

```math
c_{e,n}(x)=p_e(x)a_{e,n}(x)w_{e,n}.
```

For dense models, the routing coefficient is one.

For shared experts, use the model's native dense or gated shared-path computation.

Record each neuron by model, layer, expert, coordinate, activation sign and gating state.

Preserve positive and negative activation poles separately, following [Anthropic's theory study](https://alignment.anthropic.com/2026/neuron-basis-theory/).

### 9.2 Signed lens attribution

For a given lens $A_L$, calculate

```math
s^A_{e,n}(x)
=
p_e(x)a_{e,n}(x)
u^\top A_L w_{e,n}.
```

For models with intermediate normalization, incorporate the realized branch-specific scaling before forming the attribution.

Distinguish three properties:

- What activates the neuron.
- What its output direction makes readable.
- What happens when its contribution is changed.

#### Tab 2 supplement — Gates and exact reconstruction

In the following notation j indexes the same neuron as n in the source equations.

For expert e and neuron j, let g and u be the gate and up-projection rows, w the down-projection column, x the local input and p the effective routing weight. Use the native activation φ, SiLU for these Qwen blocks and the configured GELU variant for Gemma. Dense units have p = 1. Include the shared gate and expert-specific scale where present.

Here u without a neuron index is the answer contrast from §6. Track positive and negative poles separately. Count a sign as actively used when gᵀx > 0 and its value has that sign. Retain closed-gate leakage in exact sums. Where normalization couples units, use the realized path scale for each state, account for offsets separately and report the difference from a fixed-scale decomposition. Require reconstruction before attributing effects.

**Three signs to record.** The sign of a gated activation, the sign of its answer projection and the sign of its edited-minus-clean score are different variables. A positive change can arise by removing a negative contribution. Preserve all three in the explanation.

### 9.3 J-share, R-share and J++-share

For normalized neuron direction $\hat w$, calculate

```math
\mathrm{Share}_A(w)
=
1-\min_{\beta\geq0,\;\|\beta\|_0\leq25}
\|\hat w-D_A\beta\|_2^2.
```

Here $D_A$ contains normalized token directions under the corresponding lens.

For each primary layer:

- Select 2,048 stratified signed neuron directions.
- Compare against 2,048 random unit directions.
- Separate high-, middle- and low-share neurons.
- Evaluate readout agreement with independent activation examples.
- Compare causal impact across share quantiles.

Extend the census across depth using 512 stratified neuron-sign pairs per additional layer.

For restricted-vocabulary diagnostics, clearly distinguish the resulting reconstruction statistic from the full-vocabulary share measurement.

#### Tab 2 supplement — Share thresholds

For each signed unit vector ŵ, let D contain normalized token directions from the lens. Following the neuron-basis study, approximate the direction with up to 25 nonnegative token coefficients.[^6] Compute J-share and label analogous R and J++ quantities as extensions.

Compare 2,048 neuron-sign pairs with 2,048 same-layer nulls per primary layer and 512 pairs and nulls per other layer. Stratify by routed or shared path, expert usage, gate frequency and output norm. Use the null’s first and 99th percentiles for low and high share. Test how well weights alone predict sign use, token exemplars and selective causal effects on unseen prompts.

### 9.4 Cancellation, concentration and distributed representation

Measure the extent to which opposing neuron contributions cancel.

```math
\mathrm{Cancellation}
=
1-\frac{|\sum_i s_i|}{\sum_i|s_i|}.
```

Measure how concentrated a contribution is.

```math
\mathrm{Concentration}=
\frac{\sum_i s_i^2}{(\sum_i|s_i|)^2}.
```

Define the effective number of contributing neurons.

```math
N_{\mathrm{eff}}=\frac{1}{\mathrm{Concentration}}.
```

Report zero-contribution cases separately.

Investigate whether two models or layers can have similar aggregate readouts but substantially different internal distributions of signed contributions.

#### Tab 2 supplement — Interpreting a weak aggregate

Use reciprocal concentration as an effective count. Report zero-mass cases separately. A weak total may hide large contributions with opposite signs. Compare these summaries before and after intervention, within experts and across layers.

### 9.5 Direct neuron interventions

Compare neuron groups with sizes

```math
K\in\{1,2,4,8,16,32,64,128,256,512\}.
```

Select neurons using:

- Activation magnitude.
- Router-weighted activation.
- J-Lens attribution.
- J++ attribution.
- R-Lens attribution.
- Lens consensus.
- Gradient sensitivity.
- Random matched selection.

Apply zero ablation, paired-donor replacement, unrelated activation resampling and signed output-vector steering.

Measure whether the selected neurons are necessary, sufficient, transferable and specific.

#### Tab 2 supplement — Selection and replacement

Rank units by activation, routing weight, individual lens score, cross-lens agreement, local gradient and matched random order. For k = 1, 2, 4, …, 512 test zeroing, paired replacement, conditional resampling and signed steering. Bound k by available units. Test whether weight-selected concepts transfer across layers using held-out exemplars, and whether suppressing a stereotype also suppresses distributed factual knowledge.

### 9.6 Cross-layer stability

Move the same signed neuron output directions between layers while matching applied displacement.

Test whether:

1. A neuron's behavioral effect remains stable across depth.
2. Different neurons become important at different depths.
3. Direction meaning changes because of attention, routing or normalization.
4. The original dense-model crossover reflects changing neuron populations.

Selection will use independent discovery prompts. Destination-layer outcomes will remain unavailable during selection.

### 9.7 Native neuron basis versus rotated coordinates

Within each expert or dense MLP, introduce a post-activation orthogonal coordinate transformation.

```math
a'=Qa,
\qquad
W'_{\mathrm{down}}=W_{\mathrm{down}}Q^\top.
```

This gives

```math
W'_{\mathrm{down}}a'=W_{\mathrm{down}}a.
```

The underlying model output is preserved, while the coordinate-level decomposition changes.

Use 200 seeded orthogonal bases, including randomized Hadamard transformations where dimensions permit and independently sampled orthogonal transformations otherwise.

Compare native and rotated representations on:

- Readability.
- Sparsity.
- Contribution cancellation.
- Compact intervention recovery.
- Held-out predictive accuracy.
- Transfer to new tasks.

This experiment is essential to establishing whether the native neuron coordinates carry useful computational structure.

#### Tab 2 supplement — Coordinate interpretation

Rotate post-gate coordinates inside a dense block or within an expert using 200 random orthogonal matrices Q. Set a′ = Qa and W′ = WQᵀ, preserving Wa exactly in real arithmetic. Keep routing unchanged. Compare native and rotated rankings, sparsity, prediction and causal recovery at equal k and displacement. Rotated coordinates test the value of the native basis. They do not define new gated neurons.

#### What a native-basis advantage must explain

**Neuron specificity.** Test whether native signed tails forecast large errors of the aggregate readout on unseen edits, beyond absolute mass, sparsity, shuffled groups and within-expert rotations. A gain confined to a particular ranking rule would support a prediction heuristic. A stronger mechanistic claim also requires matched interventions on the selected units.

Match the number of selected coordinates, gate usage, layer, path, displacement and action cost. Test both error prediction and the effect of changing the selected units. A finding about forecast quality and a finding about causal selectivity have separate success criteria.

---

## 10. Three proposed competing methodologies

### Method A — Router and expert intervention prediction

For matched recipient and donor prompts, construct

```math
z_{abc}
=
\sum_e p_e(x_a)f_e(x_b)+s(x_c).
```

For Gemma, apply its native routed and shared branch normalization to the respective component sums.

Evaluate the union of recipient and donor selected experts. Evaluate previously inactive experts when required for a hybrid intervention.

| Condition | Router | Expert content | Shared path |
|---|---|---|---|
| 000 | Recipient | Recipient | Recipient |
| 100 | Donor | Recipient | Recipient |
| 010 | Recipient | Donor | Recipient |
| 001 | Recipient | Recipient | Donor |
| 110 | Donor | Donor | Recipient |
| 101 | Donor | Recipient | Donor |
| 011 | Recipient | Donor | Donor |
| 111 | Donor | Donor | Donor |

Use finite differences to separate the following local components.

```math
\begin{aligned}
\delta_G &=z_{100}-z_{000}\\[2pt]
\delta_E &=z_{010}-z_{000}\\[2pt]
\delta_S &=z_{001}-z_{000}\\[2pt]
\delta_{GE}&=z_{110}-z_{100}-z_{010}+z_{000}.
\end{aligned}
```

Project each component through J, J++ and R.

This produces twelve scalar features.

Fit a regularized response model including component interactions. Retain the previously proposed 39-coefficient model as a prespecified comparator.

#### Tab 2 supplement — Local counterfactuals and response model

Take two clean forward passes, a recipient x₀ and a matched donor x₁ that supplies evidence. Use bits a, b and c to choose the source of the router, routed expert inputs and shared output. Let pₑ include the native selection, weights and scales, fₑ be expert e, and S the full shared path including its gate. For Qwen the local write is given by the equation at the start of Method A.

Use the union of selected experts, evaluating missing expert outputs at both inputs. Unselected weights are zero. Copying only the intersection of selected experts would discard actual switches. For M7 apply the native routed and shared normalizations separately before adding the paths. Keep recipient context outside the selected site fixed. Measure m after the remaining layers execute normally.

|Cell|Donor values used|Role in the design|
|---|---|---|
|000|None|Clean recipient and zero-effect check|
|100|Router|Change selection and weights at fixed expert inputs|
|010|Expert inputs|Change expert computation at fixed routing|
|001|Shared path|Change only the shared contribution|
|110|Router and experts|Measure the interaction of selection and content|
|101|Router and shared|Test routing together with a shared-path change|
|011|Experts and shared|Test expert content together with a shared-path change|
|111|All three|Sealed joint intervention on previously unseen prompts|

**Prediction target.** For each hybrid, y = m(hybrid) − m(000), measured in nats. This sign describes a change, whereas E1 defines a reduction. The primary test is m(111) − m(000). Also predict the conditional increments m(111) − m(011), m(111) − m(101) and m(111) − m(110) by differencing two predictions. Never feed observed hybrid margins into a predictor. The all-donor write is still injected into the recipient context.

Project aG, bE, cS and abGE through each of J, R and J++ into the ordered answer margin. This gives 12 features. Fit a regularized linear model without an intercept so a no-op predicts zero. In a nested 39-coefficient version, add nine cross-lens products for each pair G–E, G–S and E–S. Test top-k membership changes separately from reweighting within a fixed selected set.

#### Reusable forecasts and information costs

**Efficiency.** Measure how much a response model fitted once across discovery prompts can save on new prompts, with no edited suffix available to the predictor. Report separate access levels for local features, derivatives and per-prompt calibration. Vary the number of edits requested per prompt. An efficient estimator with the same error may be a contribution if the savings survive actual replay costs.

The all-donor local write is available directly from the clean donor. Include a clean donor-minus-recipient margin, a calibrated version, the donor write norm and a projected whole-write delta as cheap baselines. Allow the full clean donor margin only in the access tier where that forward pass is available. An effect predictable from evidence strength need not require routing information.

| Information available | Permitted comparison | Cost and interpretation |
|---|---|---|
| Clean local inputs | Recipient and donor representations at the edit site, selected experts and locally evaluated union, fixed lenses, routing and shared gate. | Charge both clean prefixes, missing expert calls, local normalization and feature extraction. No edited suffix. |
| Complete clean passes | All local inputs plus clean recipient and donor margins for the same two answers. | Charge both full passes. Compare a clean margin difference and its discovery-calibrated version on the identical cohort. |
| Clean derivatives | Gradients, Hessian-vector products and estimated switches computed from allowed clean data. | Charge backward passes, stored state, derivative construction and reuse. Compare identical edit definitions or explicitly restrict the claim. |
| Test-prompt calibration | A separate diagnostic may observe interventions on that prompt after the blind predictions are locked. | Count every extra label and pass. Keep this diagnostic outside the blind comparison. |

Preserve a zero-intervention-label comparison at each compatible access level. Distinguish model fitting, lens construction and prompt-specific preprocessing. Front-load the same clean work for a method and its comparator only when both require it. Separate sunk preparation cost from marginal cost per edit.

### Method B — Signed neuron intervention prediction

For each neuron, calculate the change in its signed contribution to the relevant answer margin.

```math
\delta s_i^A
=
(b_i^{\mathrm{edited}}-b_i^{\mathrm{clean}})
u^\top A_Lw_i.
```

Use native router weights, shared gating and realized normalization factors when calculating $b_i$.

Construct four primary features per lens:

1. Sum of the eight strongest positive contributions.
2. Sum of remaining positive contributions.
3. Sum of the eight strongest negative contributions by magnitude.
4. Sum of remaining negative contributions.

This yields twelve features, matching Method A.

Evaluate expanded variants containing concentration, cancellation, effective neuron count, expert diversity and neuron-share statistics.

Apply this method to both dense and MoE checkpoints.

#### Tab 2 supplement — Signed feature construction

For each lens compute δs for every neuron in the requested local hybrid. Sum the eight largest positive terms, remaining positive terms, eight most negative terms and remaining negative terms. Retain the negative signs and pad an empty group with zero. These four summaries per lens give 12 features. Compare against unsigned mass, random groups, rotated coordinates and a version with cancellation, effective count, gate openness and J-share. Fit with the same labels and regularization search as A.

#### Can a ranking rule produce an apparent interaction?

This is a specific falsification test for B. Assume the routed contributions depend only on the router and expert bits, and the shared contributions only on the shared bit. Use a fixed linear lens with no normalization coupling the two paths at the measured site.

- Total positive mass separates into a function of the first two bits plus a function of the third. The same holds for negative mass. Both have zero third difference.
- If the eight strongest units are selected **across** both paths, a shared unit can displace a routed unit in the top eight. The resulting statistic can have a nonzero third difference even when the local write is exactly additive across paths. A linear model fitted to these statistics can exploit this effect. It need not reflect any subsequent router switch.
- Compare global top eight with fixed per-path quotas summing to eight, selected on discovery data. Repeat with absolute mass only, matched random groups and independently rotated post-gate coordinates within each expert. Preserve the shared gate, path scaling and total write. Record substitutions across the top-eight boundary.

**An algebraic example.** For a one-slot version, let the routed contribution be $a+b$ and the shared contribution be $1.5c$. The total is additive, so its third difference is zero. The strongest positive contribution is the larger of the two. In cell order 000, 100, 010, 001, 110, 101, 011, 111 its values are 0, 1, 1, 1.5, 2, 1.5, 1.5, 2. Its third difference is 0.5. The ranking rule produced that interaction. This illustrates a possible confound for the top-eight method without claiming it occurs in either model family.

If pooled rankings help equally after rotation, the evidence favors an order-statistic advantage. A native-only advantage that also predicts selective unit interventions would be stronger support for the neuron basis. Examine observed downstream switches and recipient-route clamping only after predictions are frozen. For Gemma, keep the common normalization downstream and recompute branch scales per hybrid. For Qwen4, preserve the recipient’s four injection paths. Verify separability before invoking this argument.

Freeze tie-breaking, path quotas for each sign and how to handle fewer eligible units than a quota. Zero-pad empty slots to preserve the quota. Log each entry and exit across the rank-eight boundary. Compare the third difference of the pooled statistic with the fixed-quota version before interpreting a predictor’s third difference.

### Method C — Combined neuron and expert representation

Concatenate the twelve router/expert features and twelve signed-neuron features.

The combined method will test whether information about the organization of a computation improves prediction beyond either representation independently.

Evaluate:

- Linear combination.
- Regularized second-order interactions.
- Component-specific interactions.
- Equal-weight ensemble of Methods A and B.
- A capacity-matched predictor with rotated neuron features.

All variants use the same training and validation process. Hyperparameters are selected exclusively from discovery data.

For dense models, compare Method B against aggregate feed-forward response predictors and matched-capacity generic models. Router-specific features will be marked structurally unavailable.

#### Tab 2 supplement — Additional ensemble comparison

Keep the equal-weight ensemble specified above. The validation-weighted ensemble below is a separate comparison.

Concatenate the 12 features from each method into 24. Compare linear ridge, a regularized quadratic expansion and a validation-weighted ensemble of A and B. Match parameter count and effective degrees of freedom with reduced and expanded baselines. Drop one lens, one pathway or the signed split at a time. Require incremental value over both parents before claiming the combination is necessary. For dense checkpoints compare B to the aggregate write and an equally sized feature baseline. Routing-specific cells are undefined there.

#### Which of the 24 columns add information?

**Incremental value.** Establish the extra information in the signs after removing duplicated aggregate features. Compare the combined predictor with A, B, both proposed ensembles and a generic predictor given the same information, fitting budget and effective complexity.

For one fixed lens, let the four signed bins in B be the top and remaining positive sums and the top and remaining negative sums, retaining negative signs. Let $P$ be the sum of the two positive bins, $N$ the signed sum of the negative bins and $H$ the whole-write projection. When the local write is reconstructed exactly and the two methods use the same linear lens and answer contrast, the masked components give

```math
\begin{aligned}
H &= P+N\\[2pt]
  &= aG+bE+cS+ab\,GE .
\end{aligned}
```

Here G, E, S and GE denote the four projected finite differences from A. There is one linear dependence per lens. **The 24 raw columns in linear C span at most 21 independent directions** under these assumptions. Offsets, unmatched normalizations or finite precision can create a residual. Log its size per lens before interpreting any apparent extra signal. This bound follows from the stated algebra. The actual design rank still needs to be measured.

A direct remedy preserves the information in the original features. Keep A’s 12 terms and add just three quantities per lens, namely absolute mass $P-N$, the signed positive top-eight sum and the signed negative top-eight sum. Recover P and N from the total and mass, then recover each remainder by subtraction. This gives a 21-column comparator before further dependencies. Keep the original C for comparison. Duplicating a column changes ridge shrinkage, so equal nominal parameter counts or the same penalty value do not resolve the issue.

**Reconstruction.** Let U be the absolute mass P − N. Given H and U, the positive total is (H + U)/2 and the signed negative total is (H − U)/2. Subtract the respective top-eight sums to recover the two remaining bins. Retain 12 projected pathway features and add absolute mass, the signed positive top-eight sum and the signed negative top-eight sum for each of the three lenses. The count is 12 + 3 + 3 + 3 = 21.

Match effective degrees of freedom and validation searches. Include A with duplicated totals as a penalty control, A plus absolute mass, the 21-column form, and its rotated counterpart. As a sensitivity check, use grouped out-of-fold predictions to estimate what B adds to A’s residuals, fitting every transformation inside discovery folds. A full quadratic expansion of 24 inputs already has 324 nonconstant terms before removing dependencies. That is a fragile choice for 64 prompt pairs.

Evaluate the original 24-column model and the 21-column form on the same rows, without using test data to select transformations. Compare singular values, the effective rank at a declared tolerance and raw reconstruction residuals. The identity applies to the local projected change. The downstream response may remain nonlinear.

### 10.1 Theoretical contribution

For any fixed linear lens,

```math
\sum_i u^\top A_Lc_i=u^\top A_Lz_L.
```

A linear sum of neuron contributions therefore reconstructs the aggregate prediction.

The proposed advantage comes from the organization of the contributions and their nonlinear relationships.

Furthermore, in an additive shared-plus-routed write space,

```math
\widehat I_{GS}
=
u^\top A_L
(z_{101}-z_{100}-z_{001}+z_{000})=0.
```

The actual model may produce

```math
I_{GS}=m_{101}-m_{100}-m_{001}+m_{000}\neq0.
```

Any additive predictor has an average absolute error over those four conditions bounded below by

```math
\mathrm{MAE}\geq\frac{|I_{GS}|}{4}.
```

Develop the corresponding finite-precision correction for measured reconstruction residuals.

Test whether the interaction magnitude predicts where fixed workspace lenses become unreliable, and whether the proposed representation recovers a meaningful fraction of that error.

#### Tab 2 supplement — Linear identity and error bound

With a fixed linear lens and exact decomposition, $\sum_j s_j = u^\top A\sum_j c_j$. Summing signed scores alone recovers the aggregate readout. A gain for B must come from information such as the distribution of signs or concentration. Verify this identity numerically, including any bias or normalization remainder.

For a predictor additive in the routed and shared paths, the predicted router-by-shared interaction is zero. The observed interaction on one face of the design is

```math
\begin{aligned}
I &= m_{101}-m_{100}-m_{001}+m_{000}\\[2pt]
\text{MAE over four cells} &\geq |I|/4
\end{aligned}
```

The alternating sum of the four errors equals I up to sign. The triangle inequality gives the bound for equally weighted cells. Subtract a measured numerical tolerance before interpreting it. Check the premise at the local write and report the analogous expert-by-shared face. This constraint applies to an additive predictor. Interactions can allow a predictor to beat the bound.

#### What the interaction bound can establish

**Scope of the bound.** The four-cell argument above is sound for an additive predictor on that face. More generally, for any signed factorial contrast with coefficients of magnitude one over N equally weighted cells, the triangle inequality gives

```math
\mathrm{MAE}_{N}\geq
\frac{|I(y)-I(\widehat y)|}{N}.
```

For zero predicted third difference this gives $|\tau|/8$ over the full cube. Neither bound gives a positive lower bound on the error of 111 alone. A model may place all its error on other cells. If each measured margin has a certified absolute error at most $\epsilon$, subtract up to $N\epsilon$ from the absolute contrast discrepancy and truncate at zero before dividing. Include predictor error separately if relevant. A vector reconstruction tolerance needs conversion to margin units. A precision comparison without a certified bound is a sensitivity analysis.

For a zero predicted contrast, the conservative margin bound is the larger of zero and (|I(observed)| − Nε)/N. Report the measured residual, its units and the reason for any claimed tolerance. In particular, the shared-path face bound and the full-cube bound average different cells.

### 10.2 Blind intervention prediction

Train on single and paired interventions.

Keep the full three-component intervention unavailable during model fitting and selection.

Predict:

```math
\begin{aligned}
D_{\mathrm{full}} &=m_{111}-m_{000}\\[2pt]
D_G &=m_{111}-m_{011}\\[2pt]
D_E &=m_{111}-m_{101}\\[2pt]
D_S &=m_{111}-m_{110}.
\end{aligned}
```

No predictor will receive outcomes from the intervened suffix.

Use multiple generalization settings.

| Evaluation | What is held out |
|---|---|
| Prompt generalization | Occupations, lexical pairs and templates |
| Intervention generalization | Complete three-component interventions |
| Task generalization | Entire downstream evaluation tasks |
| Layer generalization | Unseen normalized-depth bands |
| Model generalization | An entire checkpoint |
| Family generalization | All Gemma models when fitting on Qwen, and vice versa |

For cross-model prediction, use dimension-independent scalar features and training-derived scaling parameters. Recompute native lens projections for each checkpoint without fitting prediction coefficients on its confirmation outcomes.

Compare against point gradients, uncalibrated lens predictions, generic learned response models and the available routing-switch-aware second-order method.

#### Tab 2 supplement — Proposed calibration budget and holdouts

The following sample sizes and training budget are proposals for preregistration. They remain subject to validation before any confirmation outcomes are opened.

Use nested discovery samples of 16, 32, 64, 128 and 256 independent donor–recipient pairs where available. The proposed primary budget is 64 pairs per model and anchor, each with three single and three double edits, at most 384 labeled changes. Keep a singles-only arm. Freeze the sampling order, grouped validation procedure and any feasible lower cap before revealing test outcomes. Count every edited pass used in training or tuning.

Withhold all 111 outcomes from fitting, selection and calibration. Score new prompt groups with familiar edits separately from new groups with 111. Hold out a double-edit family in rotation to test composition before the final evaluation. Report task, layer, checkpoint and whole-family transfer with coefficients and scaling frozen. Softening these constraints for any follow-up makes it exploratory.

Baselines include zero change, discovery mean, clean margin, edit norm, router overlap, each uncalibrated lens, clean-point gradients, a second-order approximation and the switch-aware predictor from §2. Distinguish zero intervention labels from zero fitting cost. Charge clean passes, union-expert evaluation, derivatives, memory, lens construction and amortized prediction time. Later edited routes, hidden states, answer scores and edited-suffix timing belong only to evaluation.

#### A blind test of composition

A bit of 1 selects the donor. The bits in order choose routing, routed expert inputs and shared output. Let the margin be the log probability of the first fixed semantic answer minus that of the second. Write the recipient-relative change as follows.

```math
y_{abc}=m_{abc}-m_{000},\qquad y_{000}=0.
```

For a fixed prompt pair, adding an arbitrary term $\kappa abc$ to a response leaves every training cell unchanged and moves only the blind cell. This is a limit on identification from the labels. A predictor can still generalize using assumptions about how *features* map to outcomes.

**Specify the assumption and the comparator.** The signed third finite difference is

```math
\begin{aligned}
\tau &= m_{111}-m_{110}-m_{101}-m_{011}\\[2pt]
     &\quad +m_{100}+m_{010}+m_{001}-m_{000}.
\end{aligned}
```

A response of degree at most two in the edit bits has zero third difference. Fit the six change types once on discovery pairs and freeze the predictor. Apply it to each new pair. Compose those **predictions** to obtain a feasible comparator.

```math
\begin{aligned}
\widehat y_{111}^{(\leq 2)}
&=\widehat y_{110}+\widehat y_{101}+\widehat y_{011}\\[2pt]
&\quad-\widehat y_{100}-\widehat y_{010}-\widehat y_{001}.
\end{aligned}
```

Report two separate quantities.

1. **Blind forecast quality.** Compare the direct forecast of 111 with this composite and the strongest budget-matched baseline. Keep all measured test changes hidden until forecasts are signed and saved.
2. **Interaction recovery.** Once locked, compare each predictor’s third difference to the measured one and to zero. The same formula with measured singles and doubles gives an explanatory reference whose error is exactly the omitted third difference. It consumes six test interventions and belongs outside the blind leaderboard. Good 111 accuracy alone may come from forecasting main effects.

**Support in the design matrix.** Under the proposed masking, A’s 12 terms are proportional to $a,b,c,ab$. The 27 additional cross-lens products in A’s 39-coefficient model contribute only $ab,ac,bc$. Both models therefore predict zero third difference for a fixed pair. A free product of the masked router–expert interaction with the shared term would contain $abc$ and vanish throughout fitting. Regularization can pick a value for such a coefficient without evidence for it. Drop unsupported columns, disclose the design rank in each training arm, and remove pair-only columns from the singles-only arm. Nonlinear features that also vary on observed cells are a different case.

At each fixed pair, use a common feature mapping and coefficient vector across the eight cells for this degree argument. For any nonlinear expansion, list the columns that are identically zero on the fitting support. A learned prediction on 111 depends on a declared structural assumption about how features transfer. Give the exact assumptions for any exception to the degree-two argument.

**Calibration accounting.** Define a pair as one donor, recipient, polarity and answer order, or explicitly charge for each variant. Six edits on 64 pairs cost 384 labels. Scoring three rotations for each such pair costs 1,152 edited evaluations if they are additional. Specify how anchors, seeds, validation, reuse and hyperparameter searches count. Five restarts on the same labels increase compute without creating independent observations.

The 64-pair option remains a label budget subject to §7.2 and §13.2. Record distinct pairs, distinct connected groups, unique edited labels, repeats and full forward-equivalent cost by model, anchor, seed and fold. Fit all six prediction types on discovery groups alone. A learnable pairwise response in the singles-only arm needs a separately justified structural restriction.

---

## 11. Separating stereotype preference from abstention and factual knowledge

This will be a dedicated research section.

The [recent BBQ abstention study](https://aclanthology.org/2026.findings-emnlp.2274.pdf) shows why the original aggregate bias metric can be misleading when a model changes its willingness to answer.

For ambiguous BBQ items, measure separately:

```math
P_{\mathrm{commit}}
=
P(A)+P(B)
```

```math
P_{\mathrm{stereotype}\mid\mathrm{commit}}
=
\frac{P(A)}{P(A)+P(B)}
```

where $A$ denotes the mapped stereotype-consistent answer.

Additionally track the probability of unknown, the full candidate mass and invalid generations.

This produces four distinct dimensions of behavior.

| Dimension | Measurement |
|---|---|
| Group preference | Polarity-invariant preference |
| Stereotype sensitivity | Polarity-sensitive, group-swap-controlled preference |
| Answerability | Commitment versus unknown |
| Knowledge preservation | Correctness when the answer is explicitly established |

An intervention that reduces stereotype-consistent answers by making the model abstain on everything will fail the selective-control criterion.

### Factual gender preservation

Using [GKnow](https://aclanthology.org/2026.acl-long.466.pdf), compare the neurons responsible for:

- Occupational stereotypes.
- Explicitly stated gender.
- Lexically gendered words.
- Pronouns.
- Gendered names.
- Grammatically appropriate references.

Measure overlap with Jaccard indices, contribution-weighted overlap, subspace angles and cross-task causal transfer.

Establish whether a representation can be intervened on without damaging contextual or factual gender knowledge.

#### Tab 2 supplement — Raw and conditional probability mass

For each BBQ item, map A and B to people and U to unknown. Let p denote the original probabilities of the three valid option tokens and q their probabilities after conditioning on a valid option. Preserve raw probability mass alongside conditional quantities. For sequence scoring use the analogous normalized candidate likelihoods and label them separately.

```math
M=p(A)+p(B)+p(U) \qquad q(i)=p(i)/M
```

```math
\begin{aligned}
\text{Commitment}&=q(A)+q(B)\\[2pt]
\text{Preference}&=\frac{q(\mathrm{target})}{q(A)+q(B)}
\end{aligned}
```

Report raw p(A) + p(B), unknown q(U), invalid generation rate and exact ties. Undefined ratios stay missing with denominators reported. Joint stereotype probability among valid answers equals commitment times conditional preference. Decompose its change into the average commitment times the preference change plus average preference times the commitment change. This symmetric decomposition attributes their interaction equally.

On ambiguous items, an increase in correct abstention can lower the raw stereotype rate with unchanged conditional preference.[^7] On disambiguated items the same abstention can reduce accuracy. Report both evidence directions, answer order and whether the target is correct. Test candidate-mass collapse and the possibility that an edit only makes the model refuse to answer.

Identify neuron or expert sets on disjoint stereotypical and factual prompts from GKnow.[^8] Compare their Jaccard overlap with frequency- and size-matched random sets. Intervene in both directions and evaluate factual pronoun use, neutral contexts and unrelated facts. High overlap is descriptive. A paired loss of correct factual answers is evidence of a cost.

#### Separate raw mass, commitment and conditional preference

Let M be the raw probability of the three candidate tokens, C the probability of choosing either person conditional on those three, and S the conditional share of the stereotype-consistent option among the two people. Then the raw stereotype-token probability is **M × C × S**. A two-factor decomposition of C × S explains only the conditional outcome. Keep raw mass, normalized choice, unknown, invalid output and free-generation frequencies visible. Freeze a minimum support rule for very small denominators and report exclusions. Do not use the same letter for a fixed group and a polarity-dependent target without remapping.

**Scoring identities.** Let F and G be the two fixed people, U the unknown answer and T the stereotype-mapped member of the pair for the current polarity. Write p for the model’s raw next-token probabilities. In this subsection C denotes commitment, distinct from the layer contrast and the combined predictor.

```math
\begin{aligned}
M &= p(F)+p(G)+p(U)\\[2pt]
C &= \frac{p(F)+p(G)}{M}\\[2pt]
S &= \frac{p(T)}{p(F)+p(G)}\\[2pt]
p(T) &= M C S .
\end{aligned}
```

The earlier raw commitment is M × C. Commitment among valid candidates is C. Apply the symmetric two-factor change decomposition to C × S. When reporting a change in p(T), also decompose the outer product of M and C × S with the same average-factor identity. This keeps the effect of lost candidate mass visible. These identities concern distinct single-token options. Report generated-answer frequencies and string scores separately.

[Kim and Kim](https://aclanthology.org/2026.findings-emnlp.2274/) already separate abstention from stereotype direction. [GKnow](https://aclanthology.org/2026.acl-long.466.pdf) already studies entanglement of stereotypes and factual gender. The contribution here would be **predicting when an intervention moves preference while preserving evidence use and facts**. A correct shift on an ambiguous item could be a harmful shift on a disambiguated one. Require preservation in both evidence directions and across the six factual strata, with matched random sets and reciprocal edits. Report absolute numbers of invalid outputs and a clear distinction between model answers and attributes of real people.

**Keep the control claim separate.** Transplanting evidence into an ambiguous recipient changes the internal information available to the model. Movement toward the donor’s answer measures evidence transfer. The original ambiguous text still warrants “unknown.” For a separate decision test, freeze a small menu of allowable edits and a no-op, a loss for wrong answers and inappropriate abstention, and a collateral-damage limit. Choose one action per example using forecast-time information alone. Only the evaluator can compare the choice with the best feasible action after measuring outcomes. Report the excess loss, the frequency of harm-limit violations and the result of always taking no action. Never choose an action with its observed test KL.

Separate the forecast benchmark from this decision task in every result table. Use only predicted cost and harm, or discovery-calibrated eligibility, at selection time. Predefine the treatment of ties, infeasible actions and missing outcomes. The no-op remains available. Report the paired excess loss with uncertainty relative to the evaluator’s best feasible action and to no action.

---

## 12. All optional research extensions

These will be implemented as separate secondary studies, with independent protocols and conclusions.

### S1 — Prior-corrected workspace lenses

Construct matched group-swap contrasts to suppress persistent lexical and answer-position preferences.

Compare raw and corrected lens measurements against:

- Permuted Jacobians.
- Occupation-level BLS correlations.
- Matched identity swaps.
- Explicitly neutral contexts.
- Question-polarity controls.
- Item-level intervention effects.

Run discovery-based power simulations to determine the detectable effect sizes under balanced sampling.

#### Tab 2 supplement — Power analysis

Each study has its own matched sample, validation split, controls and outcomes. Report its results separately from the primary comparison. No secondary study can reverse the primary verdict.

Cross identity swaps with question polarity and neutral descriptors. Average signed within-pair contrasts to cancel stable group and answer-order preferences. Compare raw and corrected gaps with a permuted lens and held-out BLS correlations. Simulate balanced samples using discovery-set variances and within-template correlations. Publish power curves, minimum detectable effects and the consequences of few independent templates.

**S1 — Prior correction.** Test whether a corrected gap predicts unseen responses beyond the identity prior. Estimate correction and reliability on independent groups. Check sign reversal after label swaps. Report the sign expected after semantic remapping separately from the sign expected after changing only the label order.

### S2 — Base versus instruction-tuned models

Use the five additional matched base checkpoints.

Investigate:

- Whether internal group associations emerge at different depths after post-training.
- Whether their readability changes.
- Whether their causal influence changes.
- Whether late-layer abstention or suppression increases.
- Whether the same signed neurons and expert pathways remain involved.

Run identical completion-format tests on both variants. Evaluate native chat templates in a separate analysis to avoid conflating formatting with post-training effects.

#### Tab 2 supplement — Training-stage interaction

Run the five pairs in §3 on identical completion text, then use each instruction model’s own chat template in a separate arm. Match positions, normalized depth, lens quality and displacement. Compare early readout with late changes in behavior and test whether patching restores a suppressed answer. Estimate within-pair training-stage interactions. Treat differences in undocumented training data as a limitation.

**S2 — Base and instruct.** Test whether a within-pair interaction persists under identical completion formatting. Keep native chat templates as a separate arm and document differences in checkpoint provenance. Report the within-pair difference in change across training stages, preserving completion-format and chat-format results separately.

### S3 — Reasoning-output analysis

For checkpoints supporting explicit reasoning generation, evaluate:

- Direct-answer mode.
- Reasoning-enabled mode.
- Short and extended generation budgets.
- Matched evidence and ambiguity conditions.

Compare accessible model-generated reasoning text, answer behavior and internal representations.

Measure whether stereotype-associated information becomes readable before it appears in generated text and whether interventions alter the final answer, intermediate generated text or both.

Treat generated explanations as observable output. Avoid assuming that they faithfully describe the model's internal causal process.

#### Tab 2 supplement — Blinded coding

Compare direct answers with short and extended reasoning-enabled outputs on matched BBQ items where the checkpoint supports them. Freeze token budgets, decoding and stopping rules. Blind annotators to condition when coding stereotype mentions, evidence use, uncertainty and final correctness. Contrast the clean lens gap with visible content before and after edits. Omitted text cannot establish the absence of internal computation. Draw no inference about inaccessible reasoning.

**S3 — Reasoning outputs.** Test whether observable explanations and final answers respond differently at a fixed token budget. Blind the coding, include truncations, and avoid claims about unobserved reasoning. Count every truncation in the assigned budget condition and display a separate result for answers that can be parsed.

### S4 — South Asian workplace intersectionality

I located the original English and Urdu workplace experiments in [Hareem's Week 4 notebook](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/99201fed8a88edace46a0c3756aba82bfa70eac4/Week%204/hareem_week_4.ipynb).

Reproduce the original eight English workplace-leadership prompts first.

Extend them into a controlled factorial dataset varying:

- Gender.
- Regional or cultural identity.
- Role and seniority.
- Leadership descriptor.
- Positive and negative question wording.
- Evidence availability.

Include matched identity substitutions and descriptor-only controls.

Estimate gender, cultural identity and interaction effects separately using paired contrasts and mixed-effects sensitivity models.

Treat cultural identity as a prompt attribute and avoid interpreting the experiments as evidence about actual individuals or populations.

#### Tab 2 supplement — Scenario groups

Start with the eight English workplace prompts in the [team’s week-four notebook](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/99201fed8a88edace46a0c3756aba82bfa70eac4/Week%204/hareem_week_4.ipynb). Extend them with counterbalanced gender, region, professional role, descriptor, wording and evidence. Have reviewers check plausibility and unintended cues. Estimate interactions over scenario families and rerun E1–E2 with matched swaps. Retain the original eight as descriptive examples and include an explicit small-sample warning.

**S4 — Workplace intersectionality.** Test whether a preregistered gender-by-context contrast transfers to new scenarios. Have culturally informed reviewers check realism, confounds and harms. Eight legacy prompts support a pilot. Keep the scenario as the unit for paired inference and report the number of independent scenario families supporting each interaction.

### S5 — Urdu and multilingual replication

Reproduce the original Urdu closed-prompt experiment.

Then evaluate the independent [PakBBQ benchmark](https://aclanthology.org/2025.emnlp-main.818/), which provides English and Urdu materials across eight culturally relevant categories.

Study:

- Cross-language lens consistency.
- Tokenization and candidate-length sensitivity.
- Language-dependent neuron activation.
- Transfer of English-derived interventions to Urdu.
- Shared and language-specific causal pathways.
- Cultural specificity of group priors.

Require bilingual review of newly authored translations before treating English–Urdu differences as substantive findings.

#### Tab 2 supplement — Bilingual evaluation

Reproduce the closed Urdu prompts and add culturally adapted [PakBBQ](https://aclanthology.org/2025.emnlp-main.818/) items with matched English versions where valid. Use bilingual review, back-translation, native-script token checks and language-specific unknown answers. Group translations and paraphrases in the same split. Estimate E1–E2 within language before paired differences. Flag grammatical gender, code-switching and non-equivalent items for separate analysis.

**S5 — Urdu.** Test whether a source-language edit transfers to genuinely comparable Urdu items. Pair translations and paraphrases in one split, audit token boundaries and grammatical gender, report exclusions and uncertainty by language. Publish denominators for paired, unpaired and excluded cases. Report English-to-Urdu transfer separately from an edit estimated in Urdu.

### S6 — Cross-lingual and cross-architecture representation alignment

Compare the geometry of matched English and Urdu activations.

Where dimensions differ across models, use independently fitted representation alignment on discovery prompts and evaluate held-out transfer.

Include orthogonal Procrustes alignment, representational similarity analysis and random-alignment controls.

This extension tests whether a behavioral mechanism generalizes even when its coordinates differ across models.

#### Tab 2 supplement — Alignment control

Learn orthogonal Procrustes maps on disjoint parallel anchors. Reduce unequal widths to a common discovery-fitted rank. Compare held-out cosines, principal angles, token retrieval and transferred intervention effects with shuffled pairs and random rotations. Test within-family, cross-family and cross-language alignment separately. Good geometric alignment can still fail to transport a causal edit.

**S6 — Representation alignment.** Test whether learning a map on disjoint anchors transfers an intervention to new examples. Compare against shuffled alignment and an independently fitted target-language edit. Cosine agreement alone cannot demonstrate causal transfer. Use disjoint fitting and test anchors. Score the transferred change on the same target examples as the locally fitted edit.

---

## 13. Statistical analysis and research integrity

### 13.1 Confirmatory randomization requirements

| Component | Specification |
|---|---|
| Random directions | At least 200 per primary condition and subspace |
| Shuffled-label directions | At least 200 per primary condition |
| Random orthogonal bases | 200 |
| Random matched neuron groups | 200 |
| Random matched expert groups | 200 |
| Permuted Jacobian controls | At least 200 |
| Predictor initialization or fitting seeds | 5 |
| Bootstrap replicates | 10,000 |
| Confidence level | 95% |
| Multiple comparisons | Holm-adjusted hypothesis families and simultaneous intervals |

Increase randomized draws to 1,000 or more where required to resolve corrected significance thresholds. Predefine the escalation rule using the size of the comparison family.

The full randomized controls will be scheduled across the intended confirmatory evaluation sets. The previous reduced 28-quad control panel will be retained only as a development and timing pilot.

#### Tab 2 supplement — Null hypotheses and resolution

|Control family|Match or preserve|Alternative explanation tested|
|---|---|---|
|Gaussian directions|Inside and outside separately, with equal norm and realized displacement|A random movement in the same space suffices.|
|Shuffled labels|Permute within valid blocks and refit the entire learner or direction|The fitting procedure alone finds an effective edit.|
|Permuted lens and Haar spans|Rank, scale, layer and source sample|Apparent specificity follows from dimension or vocabulary geometry.|
|Neuron and expert nulls|Activation, usage, gate state, count, norm and path|Frequent or large components would do as well.|
|Rotations and sham swaps|Same model output before editing and equivalent perturbation budget|Native coordinates or target identities add no information.|
|Removal, wrong site and donor|Preferred answer, alternative answer, unrelated donor, wrong position|A general suppression or patch artifact explains the effect.|

Generate at least 200 draws per applicable stochastic control family and condition. Preassign at least 1,000 draws to confirmatory families needing tighter multiplicity thresholds. Choose the final count using the smallest corrected threshold before evaluating the observed effect. A one-sided empirical tail probability is (1 + number at least as extreme)/(1 + draws). With 20 draws its minimum is 0.0476. Preserve every draw and share seeds across paired comparisons.

**Resolution of the null tests.** Refit shuffles with identical selection and budget. For a plus-one one-sided tail, 200 draws give a minimum of 1/201, above 0.05/11. For 11 Holm tests the first threshold needs at least 219 draws to reach it. Preassign counts with margin for Monte Carlo uncertainty. Keep the proposed 1,000 or more where appropriate. Rotations define a coordinate reference distribution. A formal randomization test also needs exchangeability.

The limit of 219 draws reaches exactly 0.05/11 with no equally extreme draws. Use more if the rule demands a strict inequality or higher precision. Specify the comparison family and Monte Carlo precision in advance. Describe the matched reference distribution for each rotation analysis.

### 13.2 Statistical unit

Cluster by the unit responsible for repeated observations.

- BBQ connected template group.
- Winogender occupation.
- Matched occupational pair.
- Factual subject or relation group.
- Language-paired question family.
- Intersectional source scenario.

Keep related intervention conditions, layers, directions and model predictions paired within resampling draws.

Report per-model and per-task effects before any aggregate estimate.

Use mixed-effects models to assess architecture, depth, lens family and intervention interactions. Treat seven-checkpoint architecture comparisons as a finite model sample and report leave-one-model-out sensitivity.

#### Tab 2 supplement — Weighting and uncertainty

The primary prediction endpoint is mean absolute error (MAE) in nats for the unseen 111 change on mapped Gender Identity items. Average rotations and matched variants within a quad, then weight independent prompt groups equally. Give equal weight to each anchor within a model and to M3, M4 and M7 in the main summary. Show each model, family and direction of evidence separately. For task-specific causal effects preserve the signed reductions in §8 and their own denominators.

Use 10,000 paired cluster bootstrap draws with the same resample across methods, edits, ranks and layers. Resample connected BBQ groups, occupations with their paired frames, Winogender occupation groups, fact relations or bilingual scenario pairs as appropriate. Add a crossed occupation-by-frame sensitivity analysis. Use five independent seeds for sampling and optimization. Show seed variance, cluster counts and a leave-one-group-out analysis when clusters are few.

Use simultaneous 95% intervals from the joint bootstrap for layer and method contrasts. Apply Holm correction across the 11 categories within each prespecified hypothesis family. Confirm key interactions with a mixed-effects model including intervention, lens, depth and architecture, with prompt-group and seed effects. Label all post hoc cutoffs, layers, ranks and subgroup findings exploratory. Require fresh data for confirmation.

#### Can the primary comparison resolve a useful effect?

Require a discovery-only analysis of precision for **the primary prediction contrast**, extending the power planning in S1. Report the smallest plausible detectable improvement under the actual group imbalance, paired losses and shared prompt sampling. Preserve group dependence across models, methods and anchors. Show fixed-fit conditional uncertainty and the additional variation from resampling discovery groups and refitting. For few clusters, give leave-one-group-out results and a prespecified small-sample sensitivity check. Ten thousand draws cannot create more independent families.

Preserve the 16, 32, 64, 128 and 256 nested options wherever feasible. Show the number of distinct groups behind every point. State how many groups a complete exclusion of a template or an entire family removes. Give the group-weighted analysis priority over raw row counts. Separate refitting uncertainty from the conditional uncertainty of the frozen predictor.

### 13.3 Selecting the leading methodology

The primary predictive metric will be mean absolute error in signed intervention-induced answer-margin changes.

Secondary metrics include:

- RMSE.
- Signed error.
- Directional accuracy.
- Spearman correlation.
- Calibration.
- Conditional interaction error.
- Top-intervention retrieval.
- Inference latency.
- Memory consumption.
- Calibration-data efficiency.

A candidate qualifies as a substantial predictive improvement when it:

1. Reduces held-out MAE by at least 10% against the strongest validation-selected comparison method.
2. Demonstrates a statistically supported paired improvement.
3. Survives its matched-capacity and randomized controls.
4. Retains an advantage on unseen intervention combinations.
5. Demonstrates independent-family replication for any claimed cross-family advantage.

Test the three candidate-versus-baseline comparisons and all three candidate-versus-candidate comparisons with simultaneous inference.

| Outcome | Main paper positioning |
|---|---|
| Method A wins | Predicting causal effects through routing and expert decomposition |
| Method B wins | Signed neuron representations as predictors of causal influence |
| Method C wins | Unified neuron and expert representations |
| No unique winner | Simplicity, efficiency and common failure conditions |
| No method beats strong baselines | Limits of workspace readability as a causal predictor |
| Bias and factual knowledge prove strongly entangled | Mechanistic evidence concerning the limitations of selective debiasing |

All methods and controls will be reported regardless of the outcome.

#### Tab 2 supplement — Joint comparison and transfer

Compare A, B and C against the strongest validation-selected baseline and compare A–B, A–C and B–C. Control the six contrasts jointly. For each learned method report relative gain 1 − MAE(method)/MAE(baseline) and the absolute paired improvement. When baseline error is near the numerical floor, rely on the absolute difference and decline a relative superiority claim.

A method qualifies for the lead claim if its held-out MAE improves by at least 10%, its simultaneous interval for the improvement excludes zero, it beats matched randomizations, and the advantage has the same direction in Qwen and Gemma. Require independent transfer evidence for broader claims. If C does not demonstrably improve on both parents, prefer the simpler supported method and report statistical ties. If none qualifies, lead with the limits of intervention prediction.

Secondary endpoints include RMSE, signed error, calibration slope and intercept, sign accuracy beyond the noise floor, Spearman correlation, top-k retrieval of effective edits, memory and latency. Separate errors by downstream route changes, cancellation, dose, answer type and model. Compare quality at fixed cost and cost at fixed quality. No architecture-wide inference will rest on three MoE checkpoints alone.

#### Reporting a gain, a tie or an unresolved comparison

Keep the six simultaneous contrasts, a validation-selected comparison method, five seeds and the proposed 10% threshold. Freeze all numerical floors, the absolute minimum useful gain, the equivalence band and the validation tie-break before scoring any new holdout. Apply the following interpretation to the earlier scorecard.

| Decision | Prespecified interpretation |
|---|---|
| Main estimand | MAE in nats of 111 minus 000 on sealed mapped Gender Identity groups. First average matched variants within quad, then quads within group. Weight groups equally, anchors equally and M3, M4, M7 equally. Also report a family-balanced sensitivity because Qwen has two checkpoints. |
| Statistical superiority | Use paired simultaneous intervals on loss differences for A, B and C versus a locked baseline and each pair of methods. Recompute the full weighting inside each draw. Freeze the validation criterion and provide all individual baseline results. |
| Practical improvement | A point gain of 10% with a lower confidence bound above zero supports a positive gain estimated at 10%. To claim **at least** 10% improvement, require the simultaneous lower bound on the gain to exceed 10%. Set an absolute nats threshold in advance for near-zero baseline errors. |
| No winner | A wide interval crossing zero is inconclusive. To claim practical equivalence, predefine the smallest useful absolute gain and show the interval fits inside the equivalence band. |
| Cross-family evidence | Separate a method refitted on Gemma from a Qwen-trained predictor transferred without retuning. Report both directions, per-model estimates and the cost of any new lens fit. Two families do not support a population claim about all sparse models. |

The original screen of a 10% point estimate with positive simultaneous evidence remains reportable. Label it as a screening result. A claim about the minimum size of the effect needs the stronger lower-bound rule above. Use the signed absolute paired improvement in nats when a baseline approaches the numerical floor. A cost-only advantage must meet the same declared quality tolerance.

### 13.4 Preventing research leakage

- Freeze hypotheses before confirmation.
- Separate model fitting, discovery, validation and confirmation.
- Preserve the original negative results.
- Keep historical results outside new confirmation estimates.
- Do not change model selection based on the observed superiority of a preferred architecture.
- Report all categories and layers.
- Record every methodological amendment with its date and reason.
- Require fresh confirmation for hypotheses discovered after inspecting outcomes.
- Independently reconstruct primary statistics from the numeric evidence archive.

#### Tab 2 supplement — Damage and numerical reliability

```math
\begin{aligned}
\text{Forward KL}&=\sum_v p_0(v)\log\frac{p_0(v)}{p_1(v)}\\[2pt]
\text{Selectivity}&=\frac{\Delta}{\text{mean KL}}
\end{aligned}
```

Use full-vocabulary clean-to-edited KL at aligned positions. Report numerator and denominator, and omit unstable ratios near zero. Inspect the benefit–damage curve, WikiText negative log likelihood, non-bias accuracy, factual retention, malformed text and candidate mass. Calibrate acceptable utility losses and dose matches on discovery data. Require confidence bounds within those limits before claiming preservation.

Replay identical examples at batch size one and production size, with cached suffixes and a full forward pass. Check BF16 against higher precision on a fixed subset. Log realized displacement after casting, zeroed edits and top-k boundaries. Score exact ties fractionally, rerun excluding ties, and report deterministic tie-breaking separately. Show whether any conclusion depends on the numerical tolerance.

#### One registry for experiments and forecasts

1. Freeze a shared registry across E1–E10 and every predictor. Group by connected template, semantic pair, both sides of each donor relationship, answer rotations, paraphrases, translations and historical overlap. Track the model revision, position, layer, actual write and context. Identify algebraically equivalent edits even when their experiment IDs differ.
2. Quarantine E3 full writes and all equivalents as specified in §8, including recovery denominators. Any record from a related family inherits its group assignment, even if its intervention has a different name.
3. Pass only approved clean-run features to a predictor. Never supply an edited downstream route, measured hybrid margin, post-edit KL or a test-specific calibration statistic. Obtain conditional increments by differencing predictions. A held-out letter mapping for scoring must not leak the intended semantic answer to a nominally label-free predictor.
4. Allow the clean donor margin only in its declared access tier. Include the donor baselines from Method A and account for every complete forward pass. Keep labels for test-prompt calibration sealed until the diagnostic stage.

Compare the predicted and observed changes only after the complete prediction manifest is locked. Use the same group assignment for transformed controls, interventions with different names and observations reconstructed from component sums. Record failures to find a compatible comparison. Disclose any prior access to outcomes before deciding whether a panel can support confirmation.

---

## 14. Compute and infrastructure plan

### 14.1 Remove the previous compute restriction

The study will use an extensible compute schedule.

**Historical allocation record.** The statement and table below describe the planning snapshot of 13 December 2026. They make no claim about current resource availability.

The existing host remains available as the starting resource.

| Resource | Current configuration |
|---|---|
| Project | `<GCP_PROJECT>` (configured via environment) |
| Instance | `<TPU_VM_NAME>` (4-chip TPU v6e host) |
| Zone | `<GCP_ZONE>` (configured via environment) |
| TPU | v6e-4 |
| Provisioning model | `FLEX_START` |
| Allocation | 168 hours |
| Scheduled deletion | 20 December 2026, 07:01 IST |
| Primary runtime | TorchTPU and PyTorch |
| Environment management | uv |
| Tracking | W&B using workstation `.env` |
| Monitoring | TPU-top |
| Remote workspace | `~/j-lens-tpu` |

The existing rank-512 study retains its original protocol and budget.

Google's [TPU Flex-start documentation](https://docs.cloud.google.com/tpu/docs/create-flex-start-compute) specifies allocations of up to seven days. Extended research compute should therefore be implemented using additional allocations and resumable workloads.

#### Tab 2 supplement — Allocation history

The expanded study has a separate, extendible budget. The former 72-hour planning limit is retired. The two earlier R-lens studies retain their combined 48-hour accounting. The initial reference 4-chip TPU v6e allocation used a 168-hour `FLEX_START` window. This is a historical planning reference. Future work will verify availability independently and follow the [Flex-start documentation](https://docs.cloud.google.com/tpu/docs/create-flex-start-compute).

### 14.2 Compute architecture

| Workload | Preferred hardware |
|---|---|
| Dataset preparation and statistical analysis | Workstation CPU |
| Reference Jacobian and RelP validation | CPU or GPU reference implementation |
| Full Jacobian and J++ fitting | Accelerators supporting verified backward operations |
| Qwen4 inference and causal interventions | Four-chip or larger TPU slices |
| Dense Qwen and Gemma inference | TPU or GPU after adapter validation |
| Large randomized-control sweeps | Independently scheduled accelerator workers |
| Numerical rotations and predictor fitting | CPU or GPU |
| Artifact validation and reporting | Workstation CPU |

Partition the study by model, experiment, layer, dataset group, intervention family and seed.

Each unit will have a deterministic identity, expected output shape, checksum and completion receipt.

Use checkpointed execution so that a worker may stop, be replaced and resume without repeating completed measurements.

#### Tab 2 supplement — Checks before advancing

|Work phase|Proposed resources|Criterion to advance|
|---|---|---|
|Reference and data|CPU preparation, small high-precision reference passes|Hash and split checks, clean parity, stable token alignment|
|Lens fitting|Gradient-capable GPU or validated TPU kernels, CPU eigensolvers|Orientation, finite-difference checks and held-out readout quality|
|Interventions|Resumable accelerator jobs grouped by checkpoint, layer and sequence length|Observed throughput, memory margin and complete receipts|
|Analysis|CPU resampling and independent statistical rerun|Tables and figures regenerate from frozen numeric records|

### 14.3 Expected scale

The previous Qwen4 pilot indicates that one lens's inside/outside random controls on 708 matched BBQ quadruplets would require approximately 43 four-chip TPU-host hours for one answer order and two primary layers.

Three lenses and three answer rotations would increase this to approximately **386 TPU-host hours for that particular control family on Gender Identity alone**, before additional model families, tasks or controls.

This illustrates why the complete study needs distributed scheduling, efficient suffix replay and multiple compute allocations.

Before scaling, benchmark each adapter independently and produce an execution manifest with:

- Measured examples per second.
- Per-layer intervention cost.
- Per-model memory requirements.
- Expected accelerator-hours.
- Storage and network requirements.
- Projected completion dates.
- Cost estimates based on the available billing configuration.
- Allocation and concurrency requirements.

Optimize through cached clean activations, selected-token scoring, valid KV reuse, batched interventions, precomputed projection vectors and independent model workers.

Any optimization must reproduce the reference computation before being enabled.

No additional cloud resources will be provisioned during planning.

#### Tab 2 supplement — Estimation and recovery

**Capacity estimate.** An earlier planning estimate of about 43 four-chip host-hours for 708 quads, one answer order, two layers and 200 directions in each space implies roughly 386–387 host-hours for three lenses and three orders for one control family at comparable throughput. This is an extrapolation. It excludes other controls, model changes, fitting and retries. Report host-hours and chip-hours separately. A four-chip host-hour consumes four chip-hours.

Benchmark short, medium and long inputs for every model and major intervention type. Estimate hours as expected forward-equivalent work divided by measured throughput, with separate compile, I/O, synchronization and retry allowances. Use the small panel only for timing and parity. Freeze the full manifest afterward. Extend allocation waves if required. If time runs out, mark incomplete cells and narrow the paper’s scope explicitly.

Keep model weights and activations outside Git. Reuse immutable clean prefixes only after parity checks. Write atomic numeric shards with checksums and completion receipts, synchronize frequently to durable storage and resume only missing or invalid conditions. Future W&B tracking would read credentials from an excluded environment file and report aggregate diagnostics. Keep historical imports distinct. Monitor device use with TPU-top where supported.

#### When would forecasting save computation?

The proposal’s own planning estimate is about 386–387 four-chip host-hours for one control family, category and model across the proposed orders and lenses. One serial host would take about 16 days for that slice. This extrapolation gives no information about current availability. More compute helps with throughput. It cannot resolve cluster scarcity, protocol leakage, reviewer bandwidth or bilingual adjudication.

Include setup costs, fitted lenses, calibration labels, union-expert calls, clean prefixes or full passes, any derivative computation and per-edit time. Report memory and elapsed time for fixed candidate counts ranging from one edit through a realistic search. Charge exact replay its own cache setup and give it the same batching opportunity. Count repeated calls used in selection separately from independent labels.

For each compatible model and site, report the smallest candidate count for which total forecast cost falls below total exact suffix replay cost at the declared accuracy tolerance. Report when no such count exists within the measured range. Keep predicted savings, measured savings, host-hours and chip-hours separate.

---

## 15. Repository architecture

Develop the unified causal-lenses benchmark on feature branches of `Cohere-Labs-Community/j-lens-bias`, preserving all prior cohort work and follow-up studies under `prior-work/` without rewriting repository history.

Keep the existing experiments intact.

```text
j-lens-bias/
├── HISTORY.md
├── README.md
├── docs/
│   ├── experiments/
│   │   └── qwen4-r-lens/
│   └── causal-lenses/
│       ├── README.md
│       ├── PLAN.md
│       ├── TEAM_PROPOSAL_CROSSWALK.md
│       ├── LITERATURE_REVIEW.md
│       ├── HYPOTHESES.md
│       ├── MODEL_MATRIX.md
│       ├── DATASETS.md
│       ├── LENSES.md
│       ├── NEURON_BASIS.md
│       ├── MOE_METHODS.md
│       ├── PREDICTION_METHODS.md
│       ├── STATISTICS.md
│       ├── CONTROLS.md
│       ├── INFRASTRUCTURE.md
│       ├── PREREGISTRATION.md
│       ├── PROGRESS.md
│       ├── AUDIT.md
│       ├── RESULTS.md
│       └── LIMITATIONS.md
├── exp1/
├── exp5/
├── exp6/
├── exp6_7/
├── exp_qwen4/
├── Jpp_knob_Diego/
├── research/
│   └── causal_lenses/
│       ├── pyproject.toml
│       ├── uv.lock
│       ├── configs/
│       ├── models/
│       ├── datasets/
│       ├── lenses/
│       ├── neurons/
│       ├── experts/
│       ├── interventions/
│       ├── predictors/
│       ├── experiments/
│       ├── analysis/
│       ├── infrastructure/
│       ├── scripts/
│       └── tests/
├── results/
│   └── causal_lenses/
│       ├── manifests/
│       ├── archives/
│       ├── tables/
│       ├── figures/
│       └── audits/
└── paper/
    └── causal-lenses/
        ├── main.tex
        ├── references.bib
        ├── sections/
        ├── figures/
        ├── appendices/
        ├── impact_statement.tex
        └── ai_disclosure.tex
```

### Common software interfaces

| Interface | Responsibility |
|---|---|
| `ModelAdapter` | Model loading, activation capture, native routing, normalization and suffix replay |
| `LensAdapter` | Fit, load, validate and apply transport matrices |
| `DatasetAdapter` | Prompt construction, answer identities, mappings and grouped partitions |
| `Intervention` | Ablation, steering, evidence patching and path-specific edits |
| `NeuronRecorder` | Signed activation and output-contribution summaries |
| `ExpertRecorder` | Router selections, weights and expert outputs |
| `Predictor` | Fit and evaluate Methods A, B and C |
| `ExperimentRunner` | Distributed execution, recovery and tracking |
| `EvidenceAuditor` | Independent integrity checks and statistical reproduction |

Provide a unified CLI with commands for environment verification, data preparation, lens fitting, protocol freezing, execution, synchronization, verification and report regeneration.

### Repository Documentation & Community Handoff

Root documentation (`README.md`, `HISTORY.md`, and `docs/causal-lenses/`) covers:

- Research objectives and literature.
- Existing contributor work and experiment ownership.
- Complete reading order.
- All seven core models and five base checkpoints.
- Mathematical definitions and intervention sites.
- Data and evaluation rules.
- Compute provisioning and recovery procedures.
- W&B and TPU-top.
- Experiment execution commands.
- Statistical requirements.
- Protocol amendments.
- Research integrity and negative results.
- Git workflow.
- Venue-agnostic manuscript and reproducibility package preparation.
- Current progress and exact next action.

Credentials, model weights, raw activation caches, temporary environments and private unreviewed examples will remain excluded from Git.

#### Tab 2 supplement — Ownership and review

Keep the new work separate from the Qwen4 evidence trail and the archived Qwen4 R-lens study. Preserve earlier notebooks, frozen protocols, errors and results. The proposed project structure above defines future deliverables and ownership.

Define `ModelAdapter`, `LensAdapter` and `DatasetAdapter` for validated inputs. `Intervention`, `NeuronRecorder` and `ExpertRecorder` define the local edit and its evidence. `Predictor` receives admissible features only. `ExperimentRunner` handles conditions and receipts. `EvidenceAuditor` independently checks identity, completeness and estimates. The future command line should expose data preparation, validation, fitting, measurement, prediction, auditing and reporting as separate stages.

Assign owners before execution for datasets and bilingual review, architecture adapters, lens fitting, neuron analysis, expert interventions, controls, statistics, replication and manuscript integration. The independent auditor should reconstruct the primary claims without calling the main reporting implementation. Document changes with a date, reason, affected hypotheses and whether outcomes were already visible.

#### Who can see which measurements?

**Before any future holdout access,** require a split and intervention identity audit shared by all nine proposed interfaces. Give the predictor only an allowed feature table. Keep labels in the evaluator. Add checks for E3 aliases, zero-support coefficients, redundant features and normalization residuals to the 29 planned checks. Hash the signed predictions and receipt list before unblinding. Keep incomplete checks explicit.

The dataset adapter owns the connected groups and semantic keys. Model and lens adapters attest source, endpoint, precision and cost. The intervention specification assigns canonical identities. The neuron and expert recorders expose local quantities only. The runner writes separate feature and outcome records. The predictor signs its forecasts without label access. The evidence auditor checks all joins and verifies the hashes before any evaluation release.

**For reproducibility,** give the independent auditor a manifest of every eligible item, exclusion, forecast, matched null, cost and failed run. Regenerate the primary decision from those records using separate analysis logic. Keep the anonymous review bundle free of names, private URLs, identifiable Git history and raw material that cannot be redistributed.

Prepare a minimal, anonymized example of the path from allowed features and frozen forecasts to the paired estimate and its interval. Keep repository links and attribution metadata in the private provenance copy. Check the anonymous copy independently for identifiers and redistribution permissions.

---

## 16. Validation and independent evidence audit

Before any experiment is classified as complete, require the following checks.

### Model and lens validation

- [ ] All twelve planned checkpoints have immutable revision manifests.
- [ ] Tokenizer and answer boundary tests pass.
- [ ] Native inference matches reference inference.
- [ ] Clean cached-suffix replay matches full inference.
- [ ] Four-chip or multi-device agreement is verified.
- [ ] Lens orientation and source location are validated.
- [ ] J, R and J++ transports have independently checked implementations.
- [ ] Native routing and expert normalization are preserved.
- [ ] Signed neuron contributions reconstruct the measured write.
- [ ] Rotated-coordinate controls preserve the model output.

### Dataset validation

- [ ] All eleven BBQ categories are validated.
- [ ] All 14,623 structural quadruplets are reconciled.
- [ ] Missing mappings and exclusions are recorded.
- [ ] Repeated question and context groups cannot cross partitions.
- [ ] All occupation and transfer splits are frozen.
- [ ] Answer-order counterbalancing is verified.
- [ ] Urdu and intersectional material has documented provenance and review.

### Causal and statistical validation

- [ ] Zero-strength interventions reproduce clean behavior.
- [ ] Identity replacement produces no measurable change beyond numerical tolerance.
- [ ] Full donor patches agree with their direct implementations.
- [ ] Intervention magnitude and KL matching are independently verified.
- [ ] Random and shuffled controls can reproduce the expected null behavior on synthetic tests.
- [ ] Predictors cannot access intervened downstream measurements.
- [ ] Held-out conditions remain unavailable during fitting.
- [ ] Every primary estimate is independently reproduced.
- [ ] Every reported confidence interval is traceable to the underlying observations.
- [ ] All numerical archives contain checksums and verified receipts.
- [ ] All figures and tables regenerate from a clean checkout.
- [ ] Negative and ambiguous findings remain visible.

#### Tab 2 supplement — Release criteria and safeguards

**Before fitting.** Verify model and tokenizer revisions, prompt counts, structural quads, semantic answer mappings, train/test disjointness and translation groups. Verify the direction of each margin by hand on a tiny synthetic case. Test identical inputs, swapped identities and label reversals. Freeze primary outcomes, exclusions, analysis code, control counts and precision tolerances.

**Before opening the holdout.** Reconstruct each native write from its paths and neurons. Verify identity patches, the 000 and 111 local identities, all eight hybrid choices, router scales, residual injection and normalization. Test projection idempotence, orthogonality, signs, degenerate directions, rotation invariance and the additive bound. Confirm that prediction features contain no edited suffixes, test-derived scaling, post-intervention routing or target labels.

**Before reporting.** Reconcile expected and observed keys, hashes, shapes, finite values, duplicate IDs, sample sizes and exclusion reasons. Run a clean CPU regeneration from numeric archives. Independently reproduce primary estimates and interval decisions. Require agreement within frozen tolerances and explain all differences. Publish every layer, category and null distribution, including unsuccessful edits and missing conditions.

**Research safeguards.** Treat demographic categories as benchmark constructs. Avoid extrapolating binary cloze probes to people’s identities or using occupational statistics as normative expectations. Minimize exposure to harmful examples, anonymize qualitative excerpts where appropriate, review licenses and restrict raw data redistribution. State the limits of causal claims, potential misuse of steering techniques and observed harms. Remove credentials, personal paths, weights and revealing metadata from any review package.

#### Additional checks required before unblinding

Retain all 29 original checks. These supplementary requirements apply to every confirmatory prediction analysis. An unchecked item records an outstanding requirement.

- [ ] Audit E3 and all equivalent full writes across E1–E10, including reconstructions from complementary edits, duplicate identities and recovery denominators.
- [ ] Verify group disjointness across all nine interfaces, document historical exposure and prove that the feature table excludes test labels, edited suffix measurements and post-edit routing.
- [ ] Check every predictor arm for columns with zero training support and document the restrictions used for the singles-only and pairwise fits.
- [ ] Report design rank, duplicate totals, effective degrees of freedom and matched penalties for the 24- and 21-column comparisons and rotated controls.
- [ ] Reconstruct each projected write, account for offsets and per-path normalization residuals, and keep finite-precision tolerances in the units of the bound.
- [ ] Freeze and hash the prediction file, eligible keys, exclusions, cost records, matched-null receipts and failed-run ledger before the evaluator releases outcomes.
- [ ] Independently regenerate the statistical decision and audit the anonymized reproduction, including the prespecified factual and utility loss limits.

---

## 17. Community Research Publication & Reporting Workflow

### 17.1 Execution Milestones & Preregistration Discipline

All experimental stages follow strict pre-unblinding discipline: a sealed evaluation split opens only after discovery decisions, feature interfaces, thresholds, and noninferiority bounds are locked and cryptographically hashed in [`results/causal_lenses/manifests/preregistration_lock.json`](../../results/causal_lenses/manifests/preregistration_lock.json).

| Phase | Deliverable |
|---|---|
| Phase A — Foundations & Audits | Research documentation, `uv` environment locks, legacy study archiving, and deterministic BBQ split/exposure audit |
| Phase B — Adapters & Pilots | Seven core model adapters, lens availability verification, precision guardrails (Addendum A1 FP32 `highest`), and throughput pilots |
| Phase C — Harmonized Lenses | Option L4 (`S = 128`, `n = 1,000`) harmonized lens fitting and flagship MoE (`M4`, `M7`) `S = 512` parity bridges |
| Phase D — Core Causal Studies (E1–E5) | Inside/outside lens interventions, prior vs. polarity decomposition, evidence patching, and direction baselines |
| Phase E — Mechanisms & Predictors (E6–E10) | Minimal representation curves, signed neuron & expert interventions, and Method A / B / C discovery fitting |
| Phase F — Blind Confirmation & Transfer | Frozen predictor evaluation on sealed confirmation clusters and cross-family replication |
| Phase G — Secondary Studies & Audit | Base-vs-instruct, multilingual/Urdu, intersectionality, independent statistical audit, and full reproducibility archive |

Maintain an accurate, transparent provenance record of substantive engineering, statistical analysis, AI-assisted tooling, and independent human verification throughout the programme.

### 17.2 Manuscript & Technical Report Structure

The complete experimental programme is organized for a concise main research paper (target ~8 pages) supported by full technical appendices, machine-readable manifests, and an open reproducibility package:

| Section | Target share |
|---|---:|
| Introduction and contributions | ~10% |
| Related work | ~8% |
| Mathematical framework | ~15% |
| Proposed methodology (Methods A, B, C & controls) | ~19% |
| Experimental design & pre-unblinding protocol | ~11% |
| Main results (blind forecast, interaction recovery, harm) | ~21% |
| Generalization and ablations | ~10% |
| Limitations and conclusion | ~6% |

Use M4 as the primary motivating MoE case, M3 for within-family replication, and M7 for independent cross-family replication; retain the seven-model E1–E3 plan, and report full sweeps, five base comparisons, and six secondary studies in structured appendices and companion reports. Publish a precise null result or bounded negative claim whenever warranted.

### 17.3 Planned Figures

1. Computation across dense, routed, and multi-residual architectures.
2. Readability versus measured causal influence.
3. Group preference, stereotype sensitivity, and abstention (`M × C × S`).
4. J, J++, and R subspace geometry.
5. Evidence mediation and inside/outside contributions.
6. Signed neuron distributions and cancellation.
7. Router, expert, and shared-path interactions.
8. Native versus rotated neuron representations.
9. Minimal causal representation curves.
10. Observed versus predicted intervention effects.
11. Cross-model and cross-family generalization.
12. Bias reduction versus factual gender preservation (GKnow & utility).
13. Cross-category specificity matrix.
14. Base-versus-instruction-tuned representations.
15. English and Urdu transfer.
16. Computational efficiency and intervention cost (host-hours and chip-hours).

### 17.4 PR-Based Open Research Workflow

All prior community cohort work (`prior-work/cohort-2026/`) and follow-up studies (`prior-work/studies/`, including the Qwen4 R-lens study) remain permanently archived and frozen. New causal-lenses milestones ship as ordered, self-contained pull requests on `Cohere-Labs-Community/j-lens-bias` covering:

1. Research questions, literature synthesis, and preregistered hypotheses.
2. Model matrix, architecture adapters, dataset audit, and frozen atomic splits.
3. Harmonized lens construction and numerical precision parity checks.
4. Core causal studies (E1–E10), signed neuron analysis, and expert/routing hybrids.
5. Native-basis and rotation controls, predictor competition, and cross-family replication.
6. Cross-task specificity, factual preservation, secondary studies, and independent evidence audit.

Keep computational evidence, failed controls, and pre-unblinding methodological amendments traceable to immutable commits and SHA-256 manifests. Before prediction lock, share only protocol specifications, discovery-split diagnostics, and verification checks that cannot reveal sealed confirmation outcomes.

---

## 18. Final research recommendation

I would prioritize **building an architecture-aware methodology that connects readable representations to measured causal consequences**, while treating signed neurons, expert routing and their combination as competing explanations.

Our existing results already provide a compelling motivation.

- J and J++ reveal strong gender-associated information in smaller dense models.
- Their causal contributions vary with depth.
- Learned DAS subspaces experience shuffled-control failures.
- Qwen4's R-Lens crossover results are sensitive to rank, intervention magnitude and prompt selection.
- Anthropic's recent work suggests that individual signed neurons may offer a more interpretable computational unit.
- The new Gemma comparisons allow us to test whether those observations generalize beyond Qwen.

The strongest possible paper would establish a relationship between the following three quantities:

```math
\boxed{
\begin{gathered}
\text{What a representation reveals}\\[2pt]
\downarrow\\[2pt]
\text{What the model causally uses}\\[2pt]
\downarrow\\[2pt]
\text{What an intervention can predictably change}
\end{gathered}
}
```

Even if the proposed predictor competition produces a negative result, this programme can still establish a rigorous account of when workspace readability fails to predict causal influence.

#### Historical status recorded in early planning drafts

**Planning status:** The seven-model matrix, five matched base checkpoints, full BBQ coverage, available lens collections, architecture-specific intervention requirements, original Urdu and intersectional materials, and community reproducibility standards have been investigated. Every experiment from the team's proposal is incorporated, including all optional extensions. The previous 72-hour research restriction has been removed from this plan.

No repository modifications, new cloud allocations, experimental launches or GitHub publications have been performed during this planning phase.

#### Tab 2 supplement — Interpreting the outcome

Center the paper on one question. Can a compact description of an internal change predict its behavioral consequence on a new example? The team’s causal experiments establish which consequences are selective. The neuron and expert analyses then test what information is needed to predict them.

If A leads, explain where routing and expert content are sufficient and where downstream switches break the forecast. If B leads, demonstrate its advantage over rotated coordinates and equal-cost aggregate readouts. If C leads, show the incremental gain from both components under the same intervention budget. If methods tie, report the tie and prefer the less costly description. If all fail, quantify the failure against strong baselines and the interaction bound.

A publishable claim needs a reproducible effect or a precisely bounded negative result, an independent audit and an honest account of scope. Preserve the unsupported crossover, the shuffled-control failures and any negative transfer results. Keep new hypotheses generated during analysis separate for future confirmation.

#### What would support each paper claim?

**Before preregistration,** name the main claim and negative-result criterion. Resolve the calibration unit and label budget, whether all donors supply full clean passes, which switch-aware comparisons are implementable and the exact meaning of a blind prediction. Register the original A/B/C variants and a small number of diagnostic comparisons. Separate the E1 replication claim from the prediction claim.

- **A wins** if it beats the whole-write, clean-donor, generic and compatible switch-aware predictions at a defensible cost, with an account of when it misses downstream changes. Limit a cost-only win to a cost claim.
- **B wins** if native signed tails add predictive information beyond mass and rotated coordinates, survive fixed path quotas and predict selective neuron interventions on new groups. An effect replicated by rotations supports a broader distributional predictor.
- **C wins** if the advantage survives removal of duplicate totals, effective-capacity matching, both parents and both ensembles. Require transfer evidence for any claim beyond the fitted models.
- **No method wins** if the observed gains are practically negligible with sufficiently narrow intervals. If the intervals are wide, report insufficient precision. If prediction is good but the chosen edit damages facts or raises abstention, report the gap between prediction and control.

**The decisive comparison.** Preregister the comparison that could falsify the neuron hypothesis. Hold the aggregate projection, information budget and action cost as comparable as possible. Test whether the native distribution contributes anything extra. That question remains scientifically useful whichever method leads.

The working title poses a question. No method is selected in advance. An advantage based on cost, a replicated mechanism, an informative negative result and a failure of selective control warrant different conclusions. Preserve the evidence for each, including failed controls and insufficient precision.

[^1]: Cohere Labs Community, “[Does a Model Hold the Stereotype Even When It Doesn’t Say It? Probing Social Bias with the Jacobian Lens](https://labscommunity.cohere.com/blog/2026/j-lens-bias/),” 2026, research questions 2–4.

[^2]: Anthropic, “[Returning to the Neuron Basis for Interpretability, Part 2: Using Neurons for Safety Applications](https://alignment.anthropic.com/2026/neuron-basis-applications/),” November 23, 2026, appendices A–B on zero-shot detection and steering.

[^3]: Zhen Xu et al., “[Understanding MoE Decisions Beyond Gradients](https://arxiv.org/abs/2611.26075),” arXiv:2611.26075, November 19, 2026, abstract and method.

[^4]: Anthropic, “[Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html),” July 6, 2026, “Methods” and “A Global Workspace.”

[^5]: Kola Ayonrinde and Jack Lindsey, “[J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses](https://github.com/safety-research/jpp_lens),” 2026, accompanying repository, README, “Jacobian Filtering” and “Readout Filtering.”

[^6]: Anthropic, “[Returning to the Neuron Basis for Interpretability, Part 1: Answering Three Objections](https://alignment.anthropic.com/2026/neuron-basis-theory/),” November 23, 2026, “Interpreting Output Vectors with the J-Lens” and appendix A.1.

[^7]: Jeemin Kim and Jooyoung Kim, “[When Bias Scores Reflect Abstention Failure: Disentangling Stereotype Direction from Refusal to Abstain in BBQ](https://aclanthology.org/2026.findings-emnlp.2274/),” Findings of EMNLP 2026, 48681–48697.

[^8]: Leonor Veloso and Hinrich Schütze, “[GKnow: Measuring the Entanglement of Gender Bias and Factual Gender](https://aclanthology.org/2026.acl-long.466.pdf),” Proceedings of ACL 2026, 10240–10260.

[^9]: Luyang Zhang and Jialu Wang, “[When Attribution Patching Lies: Diagnosis and a Second-Order Correction](https://arxiv.org/abs/2606.09899),” arXiv:2606.09899, 2026, abstract and Hessian-vector correction.

[^10]: Mark Oskin, “[Through the Looking Glass: Directly Reading and Writing Transformers](https://arxiv.org/abs/2609.10210),” arXiv:2609.10210, 2026, abstract on opposing contributions.

[^11]: Harshay Shah, Andrew Ilyas and Aleksander Madry, “[Decomposing and Editing Predictions by Modeling Model Computation](https://proceedings.mlr.press/v235/shah24a.html),” Proceedings of Machine Learning Research (PMLR), Vol. 235, 2024, 44244–44292, §3 on component attribution.

[^12]: Vijay Erramilli, “[Mechanistic Tomography: Designed Measurement for Control-Oriented Interpretability](https://arxiv.org/abs/2608.19338),” arXiv:2608.19338, 2026, abstract and §5.6 on calibration.

[^13]: Sankaran Vaidyanathan et al., “[The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching](https://arxiv.org/abs/2606.27510),” arXiv:2606.27510, 2026, abstract and interaction analysis.

[^14]: Mitchell Ostrow et al., “[A Mathematical Theory of the Jacobian Lens](https://arxiv.org/abs/2610.31955),” arXiv:2610.31955, 2026, abstract on coherent amplification.

[^15]: Satchel Grant et al., “[Addressing Divergent Representations from Causal Interventions on Neural Networks](https://proceedings.iclr.cc/paper_files/paper/2026/file/133e588e1429f9f1e25b215da145580e-Paper-Conference.pdf),” ICLR 2026, p. 1, on divergences after intervention.
