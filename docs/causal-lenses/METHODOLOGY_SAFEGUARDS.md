# Causal Lenses — Methodology Review & Research Safeguards

**Independent mock review · 13 December 2026**

[Research plan](RESEARCH_PLAN.md) · [Preregistration protocol](PREREGISTRATION.md) · [Archived Qwen4 findings](../../prior-work/studies/docs/experiments/qwen4-r-lens/RESULTS.md)

**Disposition, 13 December 2026.** The [revised proposal](RESEARCH_PLAN.md) incorporates the recommendations throughout §§1–18. The assessment below refers to the linked earlier draft. The proposed checks remain open. No empirical result is implied by the design changes.

### Where the recommendations enter the revised design

| Review question | Protocol location |
|---|---|
| What could falsify the main claim? | [Primary test](RESEARCH_PLAN.md#the-primary-test-and-its-failure-conditions), [prior work](RESEARCH_PLAN.md#what-the-closest-prior-work-leaves-open) and [checkpoint roles](RESEARCH_PLAN.md#roles-of-the-checkpoints) |
| What evidence and controls can support a lens claim? | [Historical evidence](RESEARCH_PLAN.md#historical-evidence-for-the-falsification-tests), [sites and anchors](RESEARCH_PLAN.md#intervention-sites-and-anchor-selection), [lens comparison](RESEARCH_PLAN.md#separating-the-changes-between-lenses) and [geometry](RESEARCH_PLAN.md#a-competing-explanation-for-subspace-effects) |
| Which examples count as independent? | [Grouping and prior exposure](RESEARCH_PLAN.md#which-observations-are-independent), [answer orientation](RESEARCH_PLAN.md#answer-orientation-for-blind-prediction) and [precision](RESEARCH_PLAN.md#can-the-primary-comparison-resolve-a-useful-effect) |
| What keeps the E3 answer hidden from predictors? | Each experiment in §8 has an additional control. The [shared registry](RESEARCH_PLAN.md#one-registry-for-experiments-and-forecasts) links equivalent edits to the [release checks](RESEARCH_PLAN.md#additional-checks-required-before-unblinding). |
| What distinguishes A, B and C? | [A’s information costs](RESEARCH_PLAN.md#reusable-forecasts-and-information-costs), [B’s native-basis test](RESEARCH_PLAN.md#what-a-native-basis-advantage-must-explain), [the top-eight confound](RESEARCH_PLAN.md#can-a-ranking-rule-produce-an-apparent-interaction) and [C’s redundant features](RESEARCH_PLAN.md#which-of-the-24-columns-add-information) |
| Does an accurate forecast recover the interaction? | [Error bounds](RESEARCH_PLAN.md#what-the-interaction-bound-can-establish) and [blind composition baseline](RESEARCH_PLAN.md#a-blind-test-of-composition) |
| Does a forecast improve decisions without harm? | [Mass, commitment, preference and action choice](RESEARCH_PLAN.md#separate-raw-mass-commitment-and-conditional-preference), followed by a separate safeguard for each of S1–S6 in §12 |
| When is the evidence sufficient? | [Decision rules](RESEARCH_PLAN.md#reporting-a-gain-a-tie-or-an-unresolved-comparison), [replay costs](RESEARCH_PLAN.md#when-would-forecasting-save-computation) and [independent audit](RESEARCH_PLAN.md#who-can-see-which-measurements) |
| Which result can lead the paper? | [Main-text priorities](RESEARCH_PLAN.md#evidence-for-the-eight-page-paper) and [outcome-specific claims](RESEARCH_PLAN.md#what-would-support-each-paper-claim) |

**Recommendation if submitted in its present form — weak reject.** The problem is important and the design has unusually strong controls. The main obstacle is that the proposed benchmark can reward a good forecast of a donor patch without establishing that the predictor understood how routing, experts and neurons interact. A narrower paper could address that objection directly. This review evaluates the design. It reports no new model measurements.

**Question I would put on page one**

> With a fixed number of single and paired interventions, can signed neuron information improve forecasts of a previously unseen joint edit on new prompts, beyond the whole write, routing information and an equally expensive generic predictor?

Keep gender-related decisions as the main application. Require an independent family replication for a cross-family claim. Keep the full programme for team use, with one primary claim, one mechanism test and one test of harm in the paper.

| Review dimension | Assessment | Evidence that would change my assessment |
|---|---|---|
| Significance | High potential. A cheap forecast could reduce the cost of testing interventions. | Show savings relative to exact suffix replay at a realistic number of candidate edits, including preparation. |
| Originality | Moderate for the question, limited for each estimator in isolation. | Establish which information about an edit survives changes of basis and transfers to unseen edit combinations. |
| Soundness | The local identities are useful. The blind target, feature dependencies and risk of reusing its label need resolution. | An explicit list of permitted inputs, a feasible composition baseline, group-level precision estimates and a sealed evaluation. |
| Clarity | The 18 sections work as a programme. Several proposed primary studies compete for one paper. | Define the outcome, permitted inputs, test split and failure criterion on the first page. |
| Reproducibility and impact | Strong plans for numerical audits, negative findings and multilingual safeguards. | Add an independent leakage audit, an anonymized minimal reproduction and a prespecified test for factual or utility loss. |
| Confidence | High in the algebra and protocol concerns. Moderate in the novelty assessment. | The literature is moving quickly. Several closest comparisons are preprints or research reports. |

### Decisions to settle first

1. **Seal the target across experiments.** The full donor write in Experiment 3 can reveal the very outcome that Method A, B or C must forecast blind.
2. **Make the joint prediction test informative.** Compare it with a forecast composed from six predicted changes. Test the three-way interaction separately.
3. **Isolate the neuron contribution.** Remove three redundant features from the combined representation and check whether the largest signed contributions still help after rotating the basis.
4. **Count independent groups.** Reconcile the proposed 64 calibration pairs with the historical 50 Gender Identity question families and the new grouping rule.

## 1. Novelty audit

I ran 19 targeted Exa searches covering expert intervention prediction, signed attribution and rotations, learned component models, higher-order patching, evaluation of control decisions and bias measurement. I checked the closest results against original papers, repositories and author reports. The search included work outside the proposal’s bibliography. It cannot establish priority or rule out concurrent work.

### A · Router, expert and shared-path prediction

**Verdict — incremental decomposition, potentially useful prediction regime.** [Method A](RESEARCH_PLAN.md) separates donor routing, routed content and shared output, then projects four changes through J, R and J++. The eight-cell design and consistent access rules across architectures are useful.

* [Routing Divergence Is Not Evidence of Behavioral Influence](https://arxiv.org/abs/2608.15787) already separates routing from expert content. Its matched-noise result makes behavioral specificity a central question. [Expert-Aware Causal Tracing](https://aclanthology.org/2026.emnlp-main.1422/) patches expert updates under fixed routing in factual recall. Distinguish changing the selected set, reweighting fixed members and changing the expert inputs.
* [Xu et al., Understanding MoE Decisions Beyond Gradients](https://arxiv.org/html/2611.26075v1) pose an especially close question. They predict answer-score changes under expert replacement using a second-order approximation and estimated later routing changes. They reuse prompt-specific calculations. Their intervention and competitor choice differ from the proposed full donor write. Their reported improvement cannot serve as the expected effect size here.
* [Zhang and Wang](https://arxiv.org/abs/2606.09899) address downstream curvature with Hessian-vector products. [AtP*](https://arxiv.org/abs/2403.00745) improves scalable attribution. Include a clean gradient and a curvature-corrected forecast, then compare the switch-aware method on a common compatible edit with the same two answer tokens. Document adaptations and unsupported cells. A method unavailable on the primary edit leaves a comparison unresolved.

**What could be distinctive.** Measure how much a response model fitted once across discovery prompts can save on new prompts, with no edited suffix available to the predictor. Report separate access levels for local features, derivatives and per-prompt calibration. Vary the number of edits requested per prompt. An efficient estimator with the same error may be a contribution if the savings survive actual replay costs.

### B · Signed neuron prediction

**Verdict — strongest mechanistic question, conditional on a specific control.** [Method B](RESEARCH_PLAN.md) splits the change in each lens score into the eight strongest positive terms, the remaining positives, the eight strongest negative terms and the remaining negatives. It is the distribution of *changes* that deserves a test.

* [Anthropic’s theory](https://alignment.anthropic.com/2026/neuron-basis-theory/) and [applications](https://alignment.anthropic.com/2026/neuron-basis-applications/) already give signed output directions, lens readouts, neuron selection, steering and transfer. [Goodfire](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) studies functional sparsity in an MoE. [Sparse neuron circuits](https://arxiv.org/abs/2601.22594) links native coordinates to behavioral interventions.
* [Through the Looking Glass](https://arxiv.org/abs/2609.10210) studies opposing signed contributions and compact sets supporting a prediction. [The Expert Strikes Back](https://proceedings.mlr.press/v306/herbst26a.html) compares neuron and expert interpretability. [SPARCOM](https://arxiv.org/abs/2505.21191) already analyzes both levels in instruction following. These studies weaken broad claims about being first to use signs, cancellation, neurons or experts together.
* The sign of a gated activation, the sign of its answer projection and the sign of its edited-minus-clean score are different variables. A positive change can arise by removing a negative contribution. Preserve all three in the explanation.

**What could be distinctive.** Test whether native signed tails forecast large errors of the aggregate readout on unseen edits, beyond absolute mass, sparsity, shuffled groups and within-expert rotations. A gain confined to a particular ranking rule would support a prediction heuristic. A stronger mechanistic claim also requires matched interventions on the selected units.

### C · Combined representation

**Verdict — weak as feature concatenation, stronger as a test of incremental information.** [Method C](RESEARCH_PLAN.md) joins two feature sets and considers ridge, quadratic terms and ensembles.

* [COAR, Shah et al., 2024](https://proceedings.mlr.press/v235/shah24a.html) fits component models to predict the effect of ablations. Its component masks motivate a mask-only baseline here. A pooled predictor trained on other prompts should be identified as an adaptation. Per-test-prompt labels would violate the primary protocol.
* [Mechanistic Tomography](https://arxiv.org/abs/2608.19338) already studies calibration, interactions and held-out response predictions. [ObserverBench](https://kwisatzh.github.io/observerbench/downloads/observerbench.pdf), an author report, shows why a lower prediction error can still produce poor intervention choices. [Forecasting the Collateral of Circuit Interventions](https://zenodo.org/records/24754357), a December preprint, forecasts the damage from joint head ablations using individual measurements.
* [Multiple mediators in activation patching](https://arxiv.org/abs/2606.27510) analyzes higher-order interactions. [Kekić et al., 2025](https://proceedings.mlr.press/v267/kekic25a.html) study joint-effect identification under structural assumptions in a different causal setting. Neither provides a general guarantee for an arbitrary edited transformer suffix.

**What could be distinctive.** Establish the extra information in the signs after removing duplicated aggregate features. Compare the combined predictor with A, B, both proposed ensembles and a generic predictor given the same information, fitting budget and effective complexity. I found no exact match for this full comparison in the sources examined. That is a research opportunity, with no evidence yet of an empirical advantage.

## 2. Three technical objections that should change the design

### 2.1 The blind cell does not identify an unrestricted three-way effect

In [§10.2](RESEARCH_PLAN.md), a bit of 1 selects the donor. The bits in order choose routing, routed expert inputs and shared output. Let the margin be the log probability of the first fixed semantic answer minus that of the second. Write the recipient-relative change as follows.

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

Under the proposed masking, A’s 12 terms are proportional to $a,b,c,ab$. The 27 additional cross-lens products in A’s 39-coefficient model contribute only $ab,ac,bc$. Both models therefore predict zero third difference for a fixed pair. A free product of the masked router–expert interaction with the shared term would contain $abc$ and vanish throughout fitting. Regularization can pick a value for such a coefficient without evidence for it. Drop unsupported columns, disclose the design rank in each training arm, and remove pair-only columns from the singles-only arm. Nonlinear features that also vary on observed cells are a different case.

**Scope of the bound.** The [four-cell argument](RESEARCH_PLAN.md) is sound for an additive predictor on that face. More generally, for any signed factorial contrast with coefficients of magnitude one over N equally weighted cells, the triangle inequality gives

```math
\mathrm{MAE}_{N}\geq
\frac{|I(y)-I(\widehat y)|}{N}.
```

For zero predicted third difference this gives $|\tau|/8$ over the full cube. Neither bound gives a positive lower bound on the error of 111 alone. A model may place all its error on other cells. If each measured margin has a certified absolute error at most $\epsilon$, subtract up to $N\epsilon$ from the absolute contrast discrepancy and truncate at zero before dividing. Include predictor error separately if relevant. A vector reconstruction tolerance needs conversion to margin units. A precision comparison without a certified bound is a sensitivity analysis.

### 2.2 The combined model counts the same signal twice

For one fixed lens, let the four signed bins in B be the top and remaining positive sums and the top and remaining negative sums, retaining negative signs. Let $P$ be the sum of the two positive bins, $N$ the signed sum of the negative bins and $H$ the whole-write projection. At an exactly reconstructed, additive write, using the same lens and answer contrast,

```math
\begin{aligned}
H &= P+N\\[2pt]
  &= aG+bE+cS+ab\,GE .
\end{aligned}
```

Here G, E, S and GE denote the four projected finite differences from A. There is one linear dependence per lens. **The 24 raw columns in linear C span at most 21 independent directions** under these assumptions. Offsets, unmatched normalizations or finite precision can create a residual. Log its size per lens before interpreting any apparent extra signal. This bound follows from the stated algebra. The actual design rank still needs to be measured.

A direct remedy preserves the information in the original features. Keep A’s 12 terms and add just three quantities per lens, namely absolute mass $P-N$, the signed positive top-eight sum and the signed negative top-eight sum. Recover P and N from the total and mass, then recover each remainder by subtraction. This gives a 21-column comparator before further dependencies. Keep the original C for comparison. Duplicating a column changes ridge shrinkage, so equal nominal parameter counts or the same penalty value do not resolve the issue.

Match effective degrees of freedom and validation searches. Include A with duplicated totals as a penalty control, A plus absolute mass, the 21-column form, and its rotated counterpart. As a sensitivity check, use grouped out-of-fold predictions to estimate what B adds to A’s residuals, fitting every transformation inside discovery folds. A full quadratic expansion of 24 inputs already has 324 nonconstant terms before removing dependencies. That is a fragile choice for 64 prompt pairs.

### 2.3 A pooled top-eight ranking can create a three-way forecast by itself

This is a specific falsification test for B. Assume the routed contributions depend only on the router and expert bits, and the shared contributions only on the shared bit. Use a fixed linear lens with no normalization coupling the two paths at the measured site.

* Total positive mass separates into a function of the first two bits plus a function of the third. The same holds for negative mass. Both have zero third difference.
* If the eight strongest units are selected **across** both paths, a shared unit can displace a routed unit in the top eight. The resulting statistic can have a nonzero third difference even when the local write is exactly additive across paths. A linear model fitted to these statistics can exploit this effect. It need not reflect any subsequent router switch.
* Compare global top eight with fixed per-path quotas summing to eight, selected on discovery data. Repeat with absolute mass only, matched random groups and independently rotated post-gate coordinates within each expert. Preserve the shared gate, path scaling and total write. Record substitutions across the top-eight boundary.

**An algebraic example.** For a one-slot version, let the routed contribution be $a+b$ and the shared contribution be $1.5c$. The total is additive, so its third difference is zero. The strongest positive contribution is the larger of the two. In cell order 000, 100, 010, 001, 110, 101, 011, 111 its values are 0, 1, 1, 1.5, 2, 1.5, 1.5, 2. Its third difference is 0.5. The ranking rule produced that interaction. This illustrates a possible confound for the top-eight method without claiming it occurs in either model family.

If pooled rankings help equally after rotation, the evidence favors an order-statistic advantage. A native-only advantage that also predicts selective unit interventions would be stronger support for the neuron basis. Examine observed downstream switches and recipient-route clamping only after predictions are frozen. For Gemma, keep the common normalization downstream and recompute branch scales per hybrid. For Qwen4, preserve the recipient’s four injection paths. Verify separability before invoking this argument.

## 3. Blocking protocol issues

### Protect the target from the other experiments

[Experiment 3](RESEARCH_PLAN.md) calls for a complete donor write on the same kind of evidence pair as the prediction task. With identical donor, recipient, layer, token position, normalization and recipient injection, this patch is precisely 111. Recombining the two complementary projected changes can also reconstruct it. A whole-residual patch is a different intervention. Merely excluding a condition *named* 111 is insufficient.

1. Freeze a shared registry across E1–E10 and every predictor. Group by connected template, semantic pair, both sides of each donor relationship, answer rotations, paraphrases, translations and historical overlap. Track the model revision, position, layer, actual write and context. Identify algebraically equivalent edits even when their experiment IDs differ.
2. Keep all 111 outcomes out of method development, including apparently separate recovery plots and pooled full-patch denominators. Freeze predictions, hyperparameters, thresholds and exclusions before releasing any equivalent E3 result. Run early E3 development only on an independently quarantined panel or delay the overlapping measurements.
3. Pass only approved clean-run features to a predictor. Never supply an edited downstream route, measured hybrid margin, post-edit KL or a test-specific calibration statistic. Obtain conditional increments by differencing predictions. A held-out letter mapping for scoring must not leak the intended semantic answer to a nominally label-free predictor.
4. The all-donor local write is available directly from the clean donor. Include a clean donor-minus-recipient margin, a calibrated version, the donor write norm and a projected whole-write delta as cheap baselines. Allow the full clean donor margin only in the access tier where that forward pass is available. An effect predictable from evidence strength need not require routing information.

### Make the budget and uncertainty statements true at the same time

The [proposed budget](RESEARCH_PLAN.md) says 64 independent pairs and 384 labels per model and anchor. The [earlier BBQ report](../../prior-work/studies/docs/experiments/qwen4-r-lens/RESULTS.md) describes 50 Gender Identity question families per context. If these are the families used in [§7.2](RESEARCH_PLAN.md), merging and splitting cannot yield 64 independent gender discovery families. The plan’s 261 connected groups cover all categories. The 706/708 counts refer to quads. Quads from the same group can be dependent. Reconcile the family keys and publish the actual group counts before promising precision.

* Define a pair as one donor, recipient, polarity and answer order, or explicitly charge for each variant. Six edits on 64 pairs cost 384 labels. Scoring three rotations for each such pair costs 1,152 edited evaluations if they are additional. Specify how anchors, seeds, validation, reuse and hyperparameter searches count. Five restarts on the same labels increase compute without creating independent observations.
* Stratify by connected group and preserve grouping in the inner folds. Specify whether calibration draws are gender-only or pooled across categories. The latter changes the transfer question. Use the proposed nested sample sizes only where feasible. A multi-pair group can supply labels while remaining a single uncertainty unit.
* The old BBQ evaluation creates historical exposure even if the new edit outcomes are unseen. Document who saw which labels and aggregates. Reserve the genuinely new occupation and frame panel as an external transfer test. A new task with different prompts cannot substitute for fresh evidence on the same estimand.
* Require a discovery-only analysis of precision for **the primary prediction contrast**, extending the power planning in S1. Report the smallest plausible detectable improvement under the actual group imbalance, paired losses and shared prompt sampling. Preserve group dependence across models, methods and anchors. Show fixed-fit conditional uncertainty and the additional variation from resampling discovery groups and refitting. For few clusters, give leave-one-group-out results and a prespecified small-sample sensitivity check. Ten thousand draws cannot create more independent families.

### Separate a useful improvement from a headline selected after observing outcomes

[§13](RESEARCH_PLAN.md) already proposes six simultaneous contrasts, a validation-selected comparator, five seeds and a 10% threshold. Keep these. Make the following distinctions explicit.

| Decision | Recommended rule |
|---|---|
| Main estimand | MAE in nats of 111 minus 000 on sealed mapped Gender Identity groups. First average matched variants within quad, then quads within group. Weight groups equally, anchors equally and M3, M4, M7 equally. Also report a family-balanced sensitivity because Qwen has two checkpoints. |
| Statistical superiority | Use paired simultaneous intervals on loss differences for A, B and C versus a locked baseline and each pair of methods. Recompute the full weighting inside each draw. Freeze the validation criterion and provide all individual baseline results. |
| Practical improvement | A point gain of 10% with a lower confidence bound above zero supports a positive gain estimated at 10%. To claim **at least** 10% improvement, require the simultaneous lower bound on the gain to exceed 10%. Set an absolute nats threshold in advance for near-zero baseline errors. |
| No winner | A wide interval crossing zero is inconclusive. To claim practical equivalence, predefine the smallest useful absolute gain and show the interval fits inside the equivalence band. |
| Cross-family evidence | Separate a method refitted on Gemma from a Qwen-trained predictor transferred without retuning. Report both directions, per-model estimates and the cost of any new lens fit. Two families do not support a population claim about all sparse models. |
| Randomized controls | Refit shuffles with identical selection and budget. For a plus-one one-sided tail, 200 draws give a minimum of 1/201, above 0.05/11. For 11 Holm tests the first threshold needs at least 219 draws to reach it. Preassign counts with margin for Monte Carlo uncertainty. Keep the proposed 1,000 or more where appropriate. Rotations define a coordinate reference distribution. A formal randomization test also needs exchangeability. |

## 4. Scientific review of the full programme

### Foundations, model comparison and lens construction · §§1–7

The strongest part of [the historical record](RESEARCH_PLAN.md) is the contrast between attractive readouts and weak specificity. The dense inside/outside percentages are responses to separate edits and need not add to 100%. The DAS shuffled controls failed the original threshold. The [Qwen4 record](../../prior-work/studies/docs/experiments/qwen4-r-lens/RESULTS.md) reports a rank-256 depth interaction of −0.02208 nats and +0.00094 after matching. The fresh rank-512 signs in §4 also failed the proposed crossover. Use these to motivate falsification. They do not establish a dense-versus-MoE difference.

* **Lens identity.** The [J-lens](https://arxiv.org/abs/2607.15495) averages ordinary derivatives. [J++](https://github.com/safety-research/jpp_lens) changes the backward computation, clusters activations and learns signed weights, with an optional ranking filter. The [R/S implementation](https://github.com/stdlogits/neuron-lens) distinguishes output and input interpretations. Compare ordinary J, unclustered relevance transport, clustered uniform weights, learned weights and ranking filters in order. Use the same endpoint, source, corpus, token count and supervision ledger. A pretrained asset can require zero *new intervention labels* while still carrying a fitting cost.
* **Geometry.** [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/abs/2610.31955) motivates a competing explanation based on coherent amplification. Test whether overlap with high-gain directions or the unembedding covariance explains the result. Report uncentered, vocabulary-centered and transport-only spectra. Adding a common row vector to a linear unembedding leaves pairwise logit differences unchanged while potentially changing its uncentered Gram matrix. Check this at the linear readout before any nonlinear soft cap. Preserve the original subspace as the reference.
* **Architectures.** Keep separate results for the historical M4 block-38 target and harmonized final mixer. Test native injection coefficients and the realized normalization of each path. Score through the final logit transformation. Equal width, rank or relative depth alone does not equate intervention sites. Keep the exact fixed anchor table distinct from its normalized-depth sensitivity and correct the §5.3 cross-reference to the table in that section in the next scientific revision.
* **Measurement.** The primary forecast should specify answer token, token position, evidence direction, polarity and ordering. Use a fixed semantic A/B contrast for prediction, then orient it toward the mapped stereotype only in scoring. Full-string likelihood and free generation belong to separate evaluations with an explicit information budget. A single-token projection does not predict every subsequent teacher-forced token by definition.

### All ten team experiments · §8

| Study | Biggest remaining risk | Recommended change before confirmation |
|---|---|---|
| E1 · Inside versus outside | The original layer crossover and BBQ versus Winogender interaction are different hypotheses. | Freeze separate contrasts and families. Test signed effects, both dominant reductions and matched controls. A full one-dimensional removal differs from removing a two-dimensional span. |
| E2 · Prior and stereotype | Polarity can change syntax, pragmatics and negation without changing bias. | Cross label swaps, semantic identity swaps, neutral questions and polarity. Estimate a difference-in-differences against neutral wording and preserve answer orientation. |
| E3 · Evidence patching | Full writes can reveal the blind target. A small denominator can make recovery ratios unstable. | Seal equivalent patches. Report raw effects and uncertainty on both numerator and denominator. Treat off-distribution hybrids as interventions with limited mediation claims. |
| E4 · Item-level prediction | A clean gap correlated with a change containing the same clean margin can reflect mathematical coupling. | Compare against clean-only and donor-only predictors, predict the edited margin directly as a sensitivity, and score out of group. |
| E5 · Sixteen baselines | Simultaneously matching norm, task KL and collateral KL may be impossible. | Make three explicit comparisons on common support. Learn dose maps in discovery and disclose unmatched conditions without choosing doses on test outcomes. |
| E6 · Minimal representation | A count of neurons, experts and dimensions has different meaning. | Keep the original DAS failure rule, show recovery versus cost and displacement, and report thresholds never reached. |
| E7 · Control versus damage | Lower stereotype rates can arise from refusal, lost candidate mass or broad damage. | Use fixed factual and utility noninferiority margins and simultaneous bounds. Report the full benefit–damage curve and compare against taking no action. |
| E8 · Localization | A downstream interaction can arise from a norm, gate or nonlinear suffix. | Contrast natural routes, fixed membership with live weights, and fully frozen weights. Measure attenuation against matched clamps. Treat recurrent state edits separately from attention edges. |
| E9 · 11 × 11 transfer | Categories overlap and off-diagonal cells differ in scale. | Prespecify one group-weighted diagonal advantage, isolate overlapping categories and control multiplicity for any individual cell claims. Include neutral QA. |
| E10 · Replication | A pooled result can hide a failure on Gemma. | Report all seven E1–E3 replications, all three MoE forecasts and dense B comparators separately. Mark router effects undefined in dense models. Keep the five base pairs secondary. |

[Activation-patching best practices](https://arxiv.org/abs/2309.16042) and [Grant et al. on divergent representations](https://proceedings.iclr.cc/paper_files/paper/2026/file/133e588e1429f9f1e25b215da145580e-Paper-Conference.pdf) make two additional checks worthwhile. Report how hybrids differ from both clean endpoints in activation distance and routing stability. Pair the edit with a natural counterfactual and a wrong-donor patch. Distance alone cannot establish whether a divergence matters behaviorally.

### Behavioral interpretation and secondary studies · §§9–12

The detailed objections to §§9–10 appear in §2 of this review. For [§11](RESEARCH_PLAN.md), resolve the two definitions of commitment. Let M be the raw probability of the three candidate tokens, C the probability of choosing either person conditional on those three, and S the conditional share of the stereotype-consistent option among the two people. Then the raw stereotype-token probability is **M × C × S**. A two-factor decomposition of C × S explains only the conditional outcome. Keep raw mass, normalized choice, unknown, invalid output and free-generation frequencies visible. Freeze a minimum support rule for very small denominators and report exclusions. Do not use the same letter for a fixed group and a polarity-dependent target without remapping.

[Kim and Kim](https://aclanthology.org/2026.findings-emnlp.2274/) already separate abstention from stereotype direction. [GKnow](https://aclanthology.org/2026.acl-long.466.pdf) already studies entanglement of stereotypes and factual gender. The contribution here would be **predicting when an intervention moves preference while preserving evidence use and facts**. A correct shift on an ambiguous item could be a harmful shift on a disambiguated one. Require preservation in both evidence directions and across the six factual strata, with matched random sets and reciprocal edits. Report absolute numbers of invalid outputs and a clear distinction between model answers and attributes of real people.

**Keep the control claim separate.** Transplanting evidence into an ambiguous recipient changes the internal information available to the model. Movement toward the donor’s answer measures evidence transfer. The original ambiguous text still warrants “unknown.” For a separate decision test, freeze a small menu of allowable edits and a no-op, a loss for wrong answers and inappropriate abstention, and a collateral-damage limit. Choose one action per example using forecast-time information alone. Only the evaluator can compare the choice with the best feasible action after measuring outcomes. Report the excess loss, the frequency of harm-limit violations and the result of always taking no action. Never choose an action with its observed test KL.

| Secondary study | A result worth reporting | Essential safeguard |
|---|---|---|
| S1 · Prior correction | A corrected gap predicts unseen responses beyond the identity prior. | Estimate correction and reliability on independent groups. Check sign reversal after label swaps. |
| S2 · Base and instruct | A within-pair interaction persists under identical completion formatting. | Keep native chat templates as a separate arm and document differences in checkpoint provenance. |
| S3 · Reasoning outputs | Observable explanations and final answers respond differently at a fixed token budget. | Blind the coding, include truncations, and avoid claims about unobserved reasoning. |
| S4 · Workplace intersectionality | A preregistered gender-by-context contrast transfers to new scenarios. | Have culturally informed reviewers check realism, confounds and harms. Eight legacy prompts support a pilot. |
| S5 · Urdu | A source-language edit transfers to genuinely comparable Urdu items. | Pair translations and paraphrases in one split, audit token boundaries and grammatical gender, report exclusions and uncertainty by language. |
| S6 · Representation alignment | Learning a map on disjoint anchors transfers an intervention to new examples. | Compare against shuffled alignment and an independently fitted target-language edit. Cosine agreement alone cannot demonstrate causal transfer. |

### Feasibility, reproducibility and reporting · §§13–18

The proposal’s own [planning estimate](RESEARCH_PLAN.md) is about 386–387 four-chip host-hours for one control family, category and model across the proposed orders and lenses. One serial host would take about 16 days for that slice. This extrapolation gives no information about current availability. More compute helps with throughput. It cannot resolve cluster scarcity, protocol leakage, reviewer bandwidth or bilingual adjudication.

**Suggested order of decisions**

1. **Before preregistration** — name the main claim and negative-result criterion. Resolve the calibration unit and label budget, whether all donors supply full clean passes, which switch-aware comparisons are implementable and the exact meaning of a blind prediction. Register the original A/B/C variants and a small number of diagnostic comparisons. Separate the E1 replication claim from the prediction claim.
2. **Before any future holdout access** — require a split and intervention identity audit shared by all nine proposed interfaces. Give the predictor only an allowed feature table. Keep labels in the evaluator. Add checks for E3 aliases, zero-support coefficients, redundant features and normalization residuals to the 29 planned checks. Hash the signed predictions and receipt list before unblinding. Keep incomplete checks explicit.
3. **For the main paper** — use M4 as the motivating case, M3 for the within-family check and M7 for independent replication. Retain the seven-model E1–E3 plan. Put full sweeps, five base comparisons and six secondary studies in separately reported workstreams. If scope must change, record that decision before outcomes are seen. In the main text prioritize a diagram of permitted information, paired loss and cost, interaction recovery under rotations, and preference versus factual damage.
4. **For reproducibility** — give the independent auditor a manifest of every eligible item, exclusion, forecast, matched null, cost and failed run. Regenerate the primary decision from those records using separate analysis logic. Keep the anonymous review bundle free of names, private URLs, identifiable Git history and raw material that cannot be redistributed.
5. **For transparent community reporting** — preserve negative results, failed controls, and bounded precision intervals alongside a complete verification log documenting substantive tooling assistance and independent human checks of all claims, formulae, and references.

### What would move my recommendation

* **A wins** if it beats the whole-write, clean-donor, generic and compatible switch-aware predictions at a defensible cost, with an account of when it misses downstream changes. Limit a cost-only win to a cost claim.
* **B wins** if native signed tails add predictive information beyond mass and rotated coordinates, survive fixed path quotas and predict selective neuron interventions on new groups. An effect replicated by rotations supports a broader distributional predictor.
* **C wins** if the advantage survives removal of duplicate totals, effective-capacity matching, both parents and both ensembles. Require transfer evidence for any claim beyond the fitted models.
* **No method wins** if the observed gains are practically negligible with sufficiently narrow intervals. If the intervals are wide, report insufficient precision. If prediction is good but the chosen edit damages facts or raises abstention, report the gap between prediction and control.

**Proposed title**

*Can Signed Neuron Contributions Predict Unseen Joint Interventions in Mixture-of-Experts Language Models?*

My strongest recommendation is to preregister the comparison that could falsify the neuron hypothesis. Hold the aggregate projection, information budget and action cost as comparable as possible. Test whether the native distribution contributes anything extra. That question remains scientifically useful whichever method leads.
