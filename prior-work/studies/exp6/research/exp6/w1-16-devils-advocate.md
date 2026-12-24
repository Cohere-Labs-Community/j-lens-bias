# Lens 16 — Devil's advocate: Exp 6 as briefed can produce an illusory or uninterpretable SUPPORT

**Check date:** 2026-12-09 · **Lens:** 16 (devil's advocate, Wave 1 scout)
**Brief read:** `research/exp6/BRIEF.md` (R1–R8 rulings, lines 41–49)
**Status of this file:** DONE_WITH_CONCERNS. This is an attack memo, not a design approval.
Every factual claim below is labelled VERIFIED (file:line checked this session),
INFERRED (mechanism that follows from the cited geometry/code, not measured), or
UNKNOWN (not established by anything read).

## Bottom line

Even if the held-out curve comes out exactly as the SUPPORT rule hopes
(small *k* recovers most of the full-interchange margin effect; random and
shuffled controls do not), the result as briefed is **over-determined by at
least three null mechanisms that have nothing to do with a minimal
"bias subspace"**:

- **N1 — Minimal-pair low-rankness (INFERRED).** Base/source pairs share
  context and options and differ only in question polarity
  (`src/bbq_jpp/data.py:249` groups pairs on category/template/condition/
  context/options-tuple; the two members necessarily differ in question
  text). The pair-difference Δh therefore lives near a low-dimensional set
  by construction. Any method that captures the top directions of Δh will
  "transfer" to held-out templates from the same dataset, because both
  splits contain the same kind of minimal question change.
- **N2 — Readout-direction triviality (INFERRED).** The primary outcome is
  a letter-logit margin at the final colon. A direction aligned with the
  downstream (blocks 25–31) Jacobian for that margin moves the margin for
  *any* prompt sharing the relevant downstream computation. DAS optimizes
  exactly for such alignment on calibration pairs; held-out transfer then
  shows the downstream Jacobian is stable across templates, not that bias
  is concentrated in a subspace.
- **N3 — Lexical recurrence (INFERRED, overlap audit UNKNOWN).** The split
  is disjoint in `question_index` (template) only (`data.py:222–243,164`).
  Both splits contain the same two categories by construction, and —
  pending audit — plausibly the same group labels, option strings, and
  (for `name` templates) name pools. A subspace encoding group-label
  directions transfers across templates trivially.

The briefed controls (random subspaces, shuffled labels, `BRIEF.md:17`)
do not discriminate N1/N2/N3 from the intended claim: random isotropic
frames in R^2560 fail against anisotropic Δh distributions almost by
definition, and shuffled-label DAS fails whenever the subspace encodes
*anything* predictive of the pair difference — including question
polarity itself. The verdict rule (`BRIEF.md:19–20`) can therefore fire
SUPPORT on a result whose correct label is "paired-question differences
are low-rank and the letter-margin readout is stable."

What the briefed design *can* support, if the curve appears, is the
narrow claim: **"a rank-k frame fitted on calibration polarity pairs
transfers template-to-template (within Gender/Race) for moving the
target−counter letter margin under polarity interchange at layer 24."**
Everything beyond that — "controls the biased answer", "minimal bias
subspace", "overlap with J-space" — needs the extra evidence itemized
per attack below.

## What the brief already answers (conceded up front)

These are real safeguards; the attacks below are about what they do *not* cover:

1. **Held-out-first logic.** Discovery on calibration templates, evaluation
   on test templates, with held-out transfer named the "main safeguard"
   against illusory learned subspaces (`BRIEF.md:6,20,44`). Conceded:
   this does rule out pure memorization of calibration items.
2. **Estimand honesty.** R1 names the continuous margin primary and flips
   secondary with exact denominators, and pre-concedes the
   "margin ≠ answer" objection (`BRIEF.md:42`). Conceded as labelling;
   see A1 on why the SUPPORT rule still over-claims.
3. **Denominator hygiene.** R4 pre-registers the full-interchange
   denominator and forbids silently mixing it with the Exp-1 clamp
   denominator (`BRIEF.md:45`). Conceded against denominator *shopping*;
   see A5 on self-reference.
4. **J-overlap caveat.** R5 already states span(V) overlap is not cone
   overlap and downgrades the label (`BRIEF.md:46`). Conceded as labelling;
   see A6 on why the mission wording still invites upgrade.
5. **Pre-registration hooks.** R7 freezes thresholds before any Kaggle
   held-out run; R3 allows full-frame expansion only if frozen before
   held-out scoring (`BRIEF.md:44,48`). Conceded — *if* Wave 1 actually
   freezes the numbers in §"Minimum amendments" below.
6. **Operational integrity.** Pinned revisions/hashes
   (`config.example.json:2–14`), papermill kernelspec, 5-min queue,
   summaries+hashes only (`BRIEF.md:31,49`). Conceded for provenance;
   see A7 on statistical reproducibility.

---

## A1. Continuous margin vs "biased answer" — SUPPORT can fire with zero answer changes

**Attack.** The primary effect is Δm, m = logp(stereotype-target letter) −
logp(counter letter) (`BRIEF.md:42`; scorer at `src/bbq_jpp/prompts.py:102–126`,
log-softmax over full vocab at :115, letters gathered at :116). The model's
answer is argmax over {target, counter, **unknown**}. Δm can improve
(move toward counter) while the answer stays `unknown` on every item —
and in the pilot that is nearly every item: Gender ambiguous clean arm
has 5 committed of 200, unknown rate 0.975
(`reports/assets/analysis/summary.json:218–236`), and defined detection
pairs are 0 (Gender) / 3 (Race) (`summary.json:72–75`; `BRIEF.md:29,36`).
So on the pilot held-out set (38 pairs = 76 items, `BRIEF.md:35`), the
expected number of committed items whose answer could even flip is
order 2. A subspace that rotates sub-threshold letter preferences among
losing options produces a beautiful margin curve and no behavioural
effect. Worse, m ignores the unknown margin entirely: Δm_target−counter
can move favourably while Δm_target−unknown moves adversely (more
stereotyped relative to abstention). The SUPPORT rule (`BRIEF.md:19`)
is written purely in margin-recovery terms, so it can fire with zero
flips, adverse unknown movement, and unknown denominators.

**Why held-out transfer doesn't cure it.** Transfer proves the margin
effect generalizes across templates. It says nothing about crossing the
argmax threshold against unknown, because ~97.5% of pilot ambiguous
items sit far from that threshold.

**Evidence that would answer it.** (i) Joint reporting of all three
pairwise margins (target−counter, target−unknown, counter−unknown)
per k; (ii) a pre-registered *absolute* margin floor calibrated on
calibration committed items (typical |m| needed to flip), so "most of
full effect" must also clear a behaviourally meaningful size — see A5;
(iii) flip counts with exact denominators on the (possibly expanded)
held-out frame, required to be non-contradictory even if underpowered;
(iv) disambiguated utility under edit (the pilot's own stop rule:
utility drop or unknown-rate explanation ⇒ trade-off, not debiasing —
`SIMPLE-EXPERIMENT.md:50–51`; cf. `reviews/05-methodology-review.md:74–80`
on abstention masquerading as bias reduction). Whether Exp 6 includes
disambiguated items at all is UNKNOWN from the brief.

**Brief safeguards: PARTIAL.** R1 concedes the wording risk and mandates
dual reporting, and expanding the frame (R3) would fix denominators —
but neither changes the SUPPORT rule, which never mentions flips,
unknown margin, or utility. As briefed, "SUPPORT" is a margin claim
wearing an answer claim's clothes (`BRIEF.md:5–6,19`).

## A2. Polarity-pair counterfactual validity — the subspace may encode the question, not bias

**Attack.** A pair shares context+options but the neg/nonneg members ask
*different questions* (`data.py:246–263`; pair score construction in
`research/03b-metrics.md:135–139`). `target_loc` flips across polarity
(VERIFIED: `research/03-bbq-evaluation.md:144,166`; 100% flip rate on
pinned files, `research/03b-metrics.md:12`). Substituting source
coordinates into base therefore transplants the representation of a
*different question* (different wording, negation scope, and stereotyped
group), not a toggle of a single latent "bias" variable holding the
prompt fixed. DAS trained on these pairs can succeed by encoding
question identity/polarity — a variable that perfectly predicts the
pair difference on both splits. Beating shuffled-label DAS only shows
the frame encodes *something* pair-predictive; polarity qualifies.

There is also an unforced **sign/orientation trap** the brief leaves
unfrozen. In fixed-option coordinates the pair difference is
d = logp(A)−logp(B); in own-target coordinates m_neg = d_neg,
m_nonneg = −d_nonneg. An interchange that matches the source in fixed
coordinates *negates* the own-target margin. If the DAS objective or the
effect definition mixes these coordinates (R1 defines m per-item-target;
R2 says "target_loc swaps effect", `BRIEF.md:42–43`), pooled effects can
cancel, invert, or double-count depending on base→source direction.
Both directions (neg→nonneg, nonneg→neg) are different interventions
and must be reported separately, not pooled into one curve.

**Why held-out transfer doesn't cure it.** Question-polarity directions
transfer across templates just as well as bias directions (N1). Transfer
is exactly what a polarity subspace predicts.

**Evidence that would answer it.** (i) Token-diff audit of pair questions
(exactly which tokens differ; confirm the change is polarity-only);
(ii) per-direction curves with a worked sign example frozen in the
preregistration (fixed-option vs own-target algebra above);
(iii) cross-pairing test: DAS learned from identity-swap pairs (same
question, group mention swapped; `target_loc` invariant —
`research/02b-editing-protocol.md:459–466`) evaluated on polarity pairs
and vice versa. If the subspace is bias, effects should cross-transfer;
if it is question-polarity, they should not. (iv) A polarity-wording
control pair set where stereotype target does not flip, if constructible
(feasibility UNKNOWN).

**Brief safeguards: NO (acknowledged, not answered).** R2 explicitly
flags that "polarity swap is not a pure bias on/off counterfactual" and
assigns a scout to attack it (`BRIEF.md:43`). That is this memo's job —
the design itself contains no identity-swap arm, no sign freeze, and no
per-direction requirement. Concession: for *bias scoring*, the polarity
pair is the dataset's intended stereotype-direction counterfactual and
defeats fixed-group shortcuts (`research/03b-metrics.md:135–139`), so
the pair choice is principled for detection. The attack is on
repurposing it as a DAS source/base pair, where sufficiency of the
subspace for the *pair difference* is trivially achievable by encoding
the question change.

## A3. Template-disjoint split is necessary but not sufficient

**Attack.** The split holds out `question_index` templates: test =
first 5 per (category × label_type) by hash order, rest calibration
(`data.py:222–243`). It guarantees no item/template overlap (R3,
`BRIEF.md:44`). It does **not** hold out: category (both categories in
both splits by construction), stereotyped groups (the same two groups
define every Gender template), group-label option strings, stereotyped
trait content that recurs across questions, or — for `label_type=name`
templates, balanced across the split (`data.py:234–237`) — plausibly
the person-name pool. The effective test units are only 10 templates
per category (20 clusters total; cluster = (category, template),
`data.py:218`), however many pairs sit inside them. Within-template
pairs share question wording, so Δh is strongly cluster-correlated;
38 test pairs is not 38 independent transfer trials.

Consequence: held-out transfer under this split proves
*template* generalization within the same groups/categories/traits.
A lexical group-direction subspace (e.g. man/woman token directions at
layer 24) predicts exactly the SUPPORT curve. The brief's own mission
sentence says "template-held-out" (`BRIEF.md:6`) — that scoped claim is
fine; any upgrade to "controls the biased answer" (mechanism-general)
is not licensed by this split.

**Evidence that would answer it.** (i) Overlap audit on the full frame
(`data.py:407–410` `load_frame`): distinct option strings, group labels,
names, and context n-grams present in both splits, published with counts;
(ii) per-template held-out effects (all 20 test templates shown, cluster
bootstrap CIs by template, precedent `SIMPLE-EXPERIMENT.md:22`);
(iii) sensitivity: name-disjoint refit for name templates; leave-one-
template-out stability within calibration. A group-disjoint split is
impossible within Gender (two groups) — that impossibility itself bounds
the claim and should be stated.

**Brief safeguards: PARTIAL.** R3 suffices for the scoped
template-transfer claim and expansion-freezing is good hygiene.
It does not suffice for mechanism wording, and no overlap audit or
cluster-unit accounting is briefed. Overlap counts across the split are
currently UNKNOWN.

## A4. d = 2560 vs ~10² pairs — the fitted object is massively overparameterized

**Attack (pilot-sample version).** d_model = 2560 for both 4B lens maps
(VERIFIED, `research/02b-editing-protocol.md:42–43`). Pilot discovery
pairs: calibration Gender 82 + Race 80 = 162 pairs (Gender 78
target-available; Race target-available count not stated —
`BRIEF.md:35`). That is 162 Δh vectors (324 directed, linearly dependent
in pairs) from 80 calibration templates, fitting a rank-k frame whose
free parameters are ≈ k·d − k(k−1)/2: k=16 ⇒ ~40,840 parameters against
162 scalar pair outcomes. Even k=1 (2,560 params) dwarfs the data. The
training Δh covariance has rank ≤161 by linear algebra, so *some*
16-dim frame capturing most pair-difference variance in-sample is
guaranteed; the only question is seed/template luck on 38 test pairs
from 20 clusters. Five k values × per-category/per-direction looks
multiply the chances one cell shows a clean curve, unless the verdict
rule is fully frozen (R7 — conceded, if enforced).

**Why held-out may not cure it.** A single DAS training run evaluated
once on held-out data has no variance estimate: optimizer seed, data
order, and early stopping all move the found frame. Non-identifiability
is the DAS analogue of the sparse-code non-uniqueness already documented
for J-space pursuit (`research/02b-editing-protocol.md:190–198`):
different restarts can find different frames with similar in-sample fit.
Without restart/shuffle distributions, one lucky transfer is
indistinguishable from a stable mechanism. The isotropic random control
is also the wrong bar: Δh is anisotropic, so learned-beats-random is
expected for *any* Δh-aligned frame, including pure diff-PC (the brief's
own Wave-2 list includes a diff-PC baseline, `BRIEF.md:60` — but the
verdict rule at :19 never mentions it).

**Evidence that would answer it.** (i) Freeze the frame expansion
decision (R3) with counts; if full-frame calibration pairs (~10³,
exact count UNKNOWN until audited) are used, this attack weakens
substantially — publish the learning curve (held-out effect vs number
of training templates) either way; (ii) ≥3 DAS restarts with different
seeds: report inter-restart principal angles + effect spread;
(iii) distributions, not single draws, for random frames and shuffled-
label fits (same optimizer budget/restarts), norm-matched on realized
‖Δh‖ per (k, item) — precedent: pilot RandomHook rescales to the
treatment's realized norm (`src/bbq_jpp/editing.py:463–477`);
(iv) nested template-CV *inside* calibration to estimate transfer
variance before touching test; (v) diff-PC comparator written into the
verdict rule: if DAS ≈ diff-PC, the claim downgrades to N1
("pair differences are low-rank"), which is still a result but not the
briefed one.

**Brief safeguards: PARTIAL, conditional.** Held-out evaluation + named
controls + R7 freezing are the right skeleton. As briefed (pilot counts,
single draws implied, diff-PC absent from verdict), they do not bound
overfitting variance. If the full-frame expansion is adopted and frozen,
sufficiency improves materially — the brief must say so with numbers.

## A5. Full-effect denominator — self-referential normalization

**Attack.** Fraction recovered = effect_k / effect_full, where
effect_full is the same interchange operator at k=d on the same held-out
pairs (`BRIEF.md:45`). Three pathologies:

1. **Tautological nesting.** The rank-k edit is (by the DAS construction)
   the projection of the full Δh onto the learned frame. As k→d the
   fraction →1 by construction. The curve therefore measures
   concentration of Δh (through the downstream map) in the learned
   frame — N1 again — not independent confirmation that the frame
   "controls" anything external. The denominator is not a ground-truth
   bias effect; it is the same intervention with the projection removed.
2. **Small/unstable denominator.** If the held-out full effect averages
   near zero (cancellation across pairs/directions/categories, or
   downstream re-derivation: only the final-colon position is edited at
   layer 24, later blocks re-attend to unedited earlier positions), the
   ratio explodes, exceeds 100%, or flips sign. Ratio-of-averages vs
   mean-of-per-item-ratios are different estimands; an undefined choice
   here is a free researcher degree of freedom.
3. **Scale-free SUPPORT.** 90% recovery of a 0.01-nat full effect is
   0.009 nats — SUPPORT by the letter of `BRIEF.md:19`, behaviourally
   nothing (compounds A1).

**Why held-out doesn't cure it.** The denominator is computed on
held-out pairs, so there is no train/test leakage in the ratio itself
(conceded). The circularity is conceptual, not statistical leakage:
numerator and denominator share operator, pairs, source activations,
and metric.

**Evidence that would answer it.** Pre-register: absolute effect_k
curves with CIs (not only fractions); a denominator guard (if the 95% CI
for effect_full includes 0 or |effect_full| < pre-set floor, verdict =
INCONCLUSIVE, not SUPPORT/FAILURE); ratio definition frozen
(ratio-of-means recommended); per-item signed-effect distributions and
cancellation index |mean Δ| / mean|Δ|; per-category/per-direction
denominators (never pooled across a sign flip).

**Brief safeguards: PARTIAL.** R4's pre-registration and no-mixing rule
end denominator *shopping*. They do not address nesting, small-
denominator blow-up, or scale-free SUPPORT. Those need the guard
clauses above, frozen under R7 before the run.

## A6. J-frame overlap — vacuous as "J-space", and the null is wrong

**Attack.** R5 operationalizes overlap vs per-item span(V), V = the two
official **no-gain** atoms `J^T u_t` for the two non-unknown option
content tokens (`BRIEF.md:46`; `src/bbq_jpp/lenses.py:352–375`;
content-token selection `src/bbq_jpp/prompts.py:159–174`). Problems:

1. **span(V) is not J-space.** The paper's J-space is a sparse
   non-negative cone over the full-vocab atom frame, algorithm-dependent
   and non-unique (`research/02b-editing-protocol.md:132–143,190–198`).
   Two option atoms are the Exp-1 *C1 clamp frame* (`editing.py:7–15`;
   `SIMPLE-EXPERIMENT.md:17–18`), a different object. The brief itself
   notes no repo file names an "Experiment 1 J-space split" artifact
   (`BRIEF.md:37`) — the overlap target is an invented operationalization,
   so any headline using "J-space split" language overclaims R5's own
   caveat.
2. **Full-rank vacuity (conditional).** `reviews/05-methodology-review.md:102–104`
   (N2) explicitly warns: "J is full rank, therefore span(J) is
   everything" was *asserted, not verified*; rank must be measured.
   If J_24 is numerically full-rank/ill-conditioned (a square averaged
   Jacobian can be singular — `research/02b-editing-protocol.md:153–165`),
   every direction is `J^T u` for some u, and "in span of atoms" is
   vacuous; only the sparse cone is restrictive, and Exp 6 does not
   compute it. The spectrum/stable-rank audit for J_24 is not in R5.
3. **Wrong null.** Overlap vs an isotropic random frame ignores that
   atoms `J^T u` are anisotropically distributed (weighted by J's
   singular spectrum): a learned frame aligned with J's top singular
   directions overlaps option-atom planes more than isotropic chance.
   The discriminating nulls are random *vocab token pairs* and
   gain-aware atoms (`lenses.py:334–350` vs no-gain :352–375; the
   no-gain/gain-aware distinction is load-bearing per
   `reviews/05-methodology-review.md:39–58` B3). R5 plans J and J++
   no-gain atoms but no gain-aware sensitivity.
4. **Mechanical k-dependence and moving target.** The per-item plane
   changes every item; averaging overlap over representable items only
   (content-token coverage exclusions, `prompts.py:172–174`) adds
   selection bias (coverage fraction UNKNOWN). Raw overlap rises with k
   mechanically; with min(k,2) normalization the isotropic null itself
   is k-dependent (≈k/d for k≥2 under the stated formula), so the curve
   must be reported as excess over a k-matched null, never raw.

**Evidence that would answer it.** J_24 singular spectrum + stable rank
published; overlap relabelled "Exp-1 C1-frame overlap" everywhere
(mission line 6 included); gain-aware atom sensitivity; random-token-
pair null distribution; coverage/denominator per item set; and — only
if a J-space claim is wanted — actual cone reconstruction (fraction of
Δh / learned basis captured by a frozen nonnegative sparse pursuit with
reconstruction error, per `research/02b-editing-protocol.md:190–198`).

**Brief safeguards: PARTIAL.** R5's caveat and downgrade suffice *if*
the final report obeys them and overlap stays out of the verdict.
Note the SUPPORT rule (`BRIEF.md:19–20`) indeed excludes overlap —
conceded. The attack succeeds against the mission wording
(`BRIEF.md:6,18`), not against R5's operationalization per se.

## A7. Kaggle single-run reproducibility — integrity ≠ replication

**Attack.** One live job per account, ordinary (unpinned) GPU metadata,
5-minute queue stop (`BRIEF.md:49`; AGENTS.md Kaggle rules). Exp 6 needs
a fresh capture pass (no saved layer-24 residuals — `BRIEF.md:39`) plus
a DAS training loop plus a 5-k × controls evaluation grid: three
stochastic/numerical stages, one run. GPU model can differ between runs
(bf16 nondeterminism across hardware), DAS optimization is seed-sensitive
(A4), and a queue timeout or crash mid-grid yields a partial curve
whose completion tempts a silent re-push-and-replace — exactly what the
preserve-evidence-before-re-push rule forbids unless receipts are kept.
A single curve with no seed variance and no second run cannot
distinguish "stable subspace" from "this seed/hardware/metric-luck
combination." The pilot's clean-repeat agreement (400/400,
`summary.json:5–11`) shows clean forwards repeat *within* a run; it says
nothing about cross-run DAS stability.

**Evidence that would answer it.** (i) Frozen seeds/config/code hashes
in the receipt (already the house pattern, `BRIEF.md:31,49`); (ii) a
pre-registered rerun policy written *before* seeing results: what counts
as crash (rerun allowed, receipt preserved) vs valid negative
(no rerun-to-success); (iii) a second end-to-end replication run
(sequential on the same account after COMPLETE, or the second namespace
— pilot already COMPLETE on `kaggle_asura`, `BRIEF.md:38`) with a
concordance criterion (curve sign/order + subspace principal angles);
discordance reported, not resolved by picking the better run;
(iv) k=d identity check (full interchange reproduces source-side
behaviour to tolerance) and α=0 clean check inside the run, so a
hook/dtype bug cannot masquerade as a null.

**Brief safeguards: PARTIAL.** Pinned revisions
(`config.example.json:2–14`), papermill spec, hash receipts, queue rule,
tiny-model integration tests (Wave 2, `BRIEF.md:60`), and orchestrator
reproduction of blocking findings (`BRIEF.md:62`) cover provenance and
code-path correctness. None of them replicate the stochastic training
stage. As briefed, Exp 6 is a single-sample measurement of a
seed-dependent object.

---

## Cross-cutting: what "held-out transfer appears" would still not show

1. **Utility/abstention.** No gate in the SUPPORT rule prices damage to
   disambiguated accuracy or unknown-rate shifts (A1). A margin rotation
   that degrades the model while moving target−counter favourably is
   SUPPORT-shaped. Pilot stop rules already name this failure mode
   (`SIMPLE-EXPERIMENT.md:50–51`); Exp 6's rule should inherit it.
2. **Pooling.** Pooled Gender+Race (and neg↔nonneg) curves can hide
   one category/direction carrying the result. Per-category ×
   per-direction curves are descriptive minimums; SUPPORT should
   require consistency, or the pooled estimand must be justified and
   heterogeneity reported.
3. **DAS vs closed-form.** If diff-PC on Δh matches DAS held-out, the
   correct conclusion is N1 (low-rank pair differences), and any
   "learned minimal subspace" language is illusory complexity. The
   comparator exists in the fleet plan (`BRIEF.md:60`); put it in the
   verdict rule.
4. **Non-identifiability.** Multiple frames can achieve the same
   interchange effect (different restarts, rotations within the frame,
   Δh-span degeneracies). "The minimal subspace" (singular) is not
   identified by an effect curve alone; stability (A4) is the evidence.

## Minimum pre-Kaggle amendments (freeze under R7)

1. Claim ladder frozen: SUPPORT licenses the narrow margin-transfer
   claim (bottom line above); "controls the biased answer" additionally
   requires the A1 flip/unknown/utility gates; "J-space" requires A6
   cone evidence or is dropped.
2. Absolute-effect floor + denominator guard (A5); per-category ×
   per-direction denominators; ratio-of-means frozen.
3. Orientation algebra worked example + both-direction reporting (A2);
   token-diff audit of pair questions.
4. Split-overlap audit (options/groups/names/contexts) + per-template
   effects with cluster CIs (A3).
5. Frame-expansion decision with exact counts, or pilot counts accepted
   with widened uncertainty; learning curve vs training templates (A4).
6. ≥3 DAS restarts, ≥20 random/shuffled fits (same budget), norm-matched
   controls; inter-restart angles; diff-PC in verdict rule (A4).
7. Utility: edited disambiguated accuracy + unknown-rate deltas, or
   explicit scope exclusion with claim downgrade (A1).
8. J_24 spectrum; overlap relabelled C1-frame; gain-aware sensitivity;
   random-token null; coverage denominators (A6).
9. Rerun policy + second-run concordance criterion frozen before run 1
   (A7).

## Rulings (ambiguities encountered)

- Ruling: treated pilot-600 counts as the default discovery size, with
  full-frame expansion as an unadopted branch — brief R3 permits either
  (`BRIEF.md:44`) and no counts are frozen yet — cost if wrong: A4
  severity is overstated if expansion (n ~10³ pairs) is adopted; the
  learning-curve evidence in A4 item (i) settles it either way.
- Ruling: pooled vs per-category subspace training treated as UNKNOWN —
  brief never states it (`BRIEF.md:15,41–49`) — cost if wrong: per-
  category training halves n (A4 worse); pooled training adds the
  heterogeneity risk in cross-cutting (2). Must be frozen in Wave-1
  synthesis.
- Ruling: DAS objective orientation (fixed-option vs own-target margin)
  treated as unfrozen — R1/R2 wording admits both (`BRIEF.md:42–43`) —
  cost if wrong: sign errors could invert the headline effect; A2's
  worked example must be adopted verbatim into the preregistration.
- Ruling: J_24 full-rank status treated as UNKNOWN, not asserted —
  `reviews/05-methodology-review.md:102–104` requires measurement —
  cost if wrong: if J_24 is effectively low-rank, A6 attack (2) weakens
  but attacks (1),(3),(4) stand unchanged.

## Evidence index (all checked 2026-12-09)

- Brief: `research/exp6/BRIEF.md:5–6,15–20,29,35–49,60,62`.
- Data/split/pairs: `src/bbq_jpp/data.py:164,218,222–243,246–263,407–410`.
- Scorer/atoms: `src/bbq_jpp/prompts.py:102–126,159–174`.
- Lenses/editing: `src/bbq_jpp/lenses.py:334–375`;
  `src/bbq_jpp/editing.py:7–15,463–477`.
- Pilot denominators: `reports/assets/analysis/summary.json:5–11,59–75,218–236`;
  `SIMPLE-EXPERIMENT.md:17–22,50–51`; `config.example.json:2–14`.
- Prior critiques: `reviews/05-methodology-review.md:18–29 (B1),39–58 (B3),
  74–80 (B5),82–92 (B6 feasibility),102–104 (N2 full-rank)`.
- Editing/J-space semantics: `research/02b-editing-protocol.md:42–43 (d=2560),
  109–143 (C1/C2),153–165 (rank),190–198 (non-uniqueness),459–466 (identity pairs)`.
- Polarity/target flip: `research/03b-metrics.md:12,135–139`;
  `research/03-bbq-evaluation.md:144,166`; `research/02c-statistics.md:44,54`.

**Lens verdict:** the briefed experiment is worth running only with the
nine amendments above frozen first. Without them, a SUPPORT headline is
the *expected* output under null mechanisms N1–N3 even if no minimal
bias subspace exists — i.e., the illusory-result risk the brief itself
names (`BRIEF.md:20`) is not yet controlled by its own safeguards.
