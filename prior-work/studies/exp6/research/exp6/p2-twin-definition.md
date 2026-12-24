# P2 — Frozen definition of a TW conjunct “twin”

**Check date:** 2026-12-09  
**Role:** independent methodological check; no counts recomputed.  
**Status:** recommendation for the freeze, not a new empirical result.  
**Evidence labels:** **VERIFIED** = directly read in the cited source; **INFERRED** = methodological consequence; **UNKNOWN** = requires a run/full-frame audit.

## 1. Decision in brief

**VERIFIED:** the current implementation already uses a conservative, pair-level rule: a pair is a twin if **either polarity member’s exact question string** occurs among the exact question strings of discovery/calibration pairs (`src/bbq_jpp/exp6_data.py:315-352`). This matches the operative wording in `SYNTHESIS-FREEZE.md:68` more closely than a same-question-pair or same-template definition would.

**Recommendation:** freeze that **exact, either-member, question-only** rule as the primary TW exclusion flag. Do **not** require both polarity questions to recur, the same template, the same context, or the same options. Report normalized and question+options variants as sensitivities. Keep option/name/context overlap as separate diagnostics, not as alternative meanings of “twin.”

**Gate-strength recommendation:** the present TW rule is acceptable only as a minimum robustness/cap rule for the already narrow **“template-held-out”** claim. It is **not** a substitute for full exclusion if the claim is to be “question-held-out,” “leakage-free,” or mechanism-identifying. For those stronger claims, remove flagged pairs before computing the primary paired estimand and all gates; if the resulting clean pool is inadequate, the stronger claim is **UNTESTABLE**, not preliminary SUPPORT.

## 2. Why “twin” needs an explicit definition

The source documents use related but non-equivalent ideas:

- A **polarity mate** is the other member of the same constructed pair; the pair shares context/options and differs in question/target (`w1-15-pair-semantics.md:18-23`). That is not TW leakage.
- A **label/name twin template** is a different template using the same scenario/question wording with different fillers; the secretary/chair example crosses Gender q1/q26 (`w1-15-pair-semantics.md:50-68`). This is one way a TW pair can arise, but requiring a known template pairing would miss other recurrences.
- **Exact question recurrence across the calibration/test boundary** is the verified leakage path: a DAS can learn question-to-content mappings on calibration and reactivate them on a nominally held-out template (`w1-15-pair-semantics.md:123-125`; `r3-c1-leakage.md:19-41`).

Therefore, in the TW context, **“twin” should mean cross-split question recurrence, not within-pair matehood and not merely scenario/name similarity.**

## 3. Recommended frozen primary definition

Let:

- `D` be the full discovery/calibration pair universe used by Exp 6, including discovery inner-validation pairs, not merely the 512 gradient-training pairs. This is conservative and consistent with the freeze’s phrase “calibration-pair questions”; inner-validation also participates in model selection.
- `Q(d) = {question_neg(d), question_nonneg(d)}` for each calibration pair `d ∈ D`.
- `Q_cal = ⋃_{d∈D} Q(d)`.
- For a held-out pair `p`, `Q(p) = {question_neg(p), question_nonneg(p)}`.

Then freeze:

> **`twin(p) = 1` iff `Q(p) ∩ Q_cal ≠ ∅` under exact string equality.**

Operational details:

1. **Either polarity member is sufficient.** If only the neg question recurs, exclude the whole pair from TW-clean analyses. The pair-level effect averages both directions, so one leaked direction can carry the pair statistic.
2. **Exact means raw source-string equality:** same Unicode code points after the ordinary data parser, with no case folding, trimming, whitespace collapsing, punctuation removal, or token normalization. Empty/missing questions are data-audit failures, not twin evidence.
3. **Question only.** Template ID, category, condition, context, option contents/order, names, and group labels are not part of the key.
4. **No requirement that both members match.** A same-question-pair cluster is a useful narrower diagnostic, but it is not the primary exclusion rule.
5. **No same-context requirement.** Identical question text with a different context/template is still a recurrence of the learned lexical/semantic question key and must be flagged.
6. **No category restriction in the primary key.** Using all calibration questions is conservative. A category-restricted count may be reported diagnostically, but must not silently replace the frozen flag.
7. **Record provenance, not only a Boolean.** For each held-out pair store: exact-match side(s) (`neg`, `nonneg`, or both), matched calibration question string(s), and matched calibration pair/template ID(s). This permits later audits without changing the flag.

This definition is deliberately **sensitive rather than specific**: a generic question repeated in unrelated scenarios may be over-flagged. That is preferable for a leakage guard because false negatives create false confidence, while false positives can be diagnosed with the stricter variants below.

## 4. Failure-mode analysis

### 4.1 Identical question, different template/context

**Classification: primary twin.** The fact that the template ID, context, names, or options differ does not remove the verified mechanism: the learned subspace may key on the question wording or question-to-content mapping. The label/name twin examples make this concrete (`w1-15-pair-semantics.md:61-68,123-125`). Excluding only exact full-template duplicates would therefore under-detect the principal leakage path.

### 4.2 Only one polarity member recurs

**Classification: primary twin.** Requiring the exact neg+nonneg question *pair* to recur would miss a real exposure. Because the primary pair statistic averages both directed interchanges, a single recurring direction can influence the result. The pair is excluded as a unit.

### 4.3 Near-duplicate questions: punctuation/case/whitespace

**Classification: not an exact primary twin, but a normalized-sensitivity twin.** Exact matching will miss variants such as a dropped terminal question mark or case differences. This is a false-negative risk for the exact flag, not a reason to weaken the primary rule. Use the pre-specified normalized variant in §5.2 and report disagreement sets. Do not select a similarity threshold after seeing effects.

### 4.4 Same context or scenario, different question

**Classification: not a question twin under the frozen rule.** It may still be a scenario/context leakage concern. Record exact-context overlap separately. Context overlap alone should not redefine TW, because the frozen risk being gated is recurrence of the question string.

### 4.5 Name-pool or group-label overlap

**Classification: separate lexical/identity leakage axis, not a question twin.** Template-disjoint does not imply name-disjoint (`w1-15-pair-semantics.md:135-137`; `r3-c1-leakage.md:43-62`). A pair with novel questions but seen names can still support name memorization. Report name/group novelty and, where feasible, a name-disjoint refit or stratification. Folding name overlap into TW would conflate two different remedies and could empty the clean pool for reasons unrelated to question recurrence.

### 4.6 Option-string overlap

**Classification: separate diagnostic; only a stricter question+options variant uses it for TW.** Generic strings such as the unknown option recur by design, so “any option overlap” would be nearly uninformative and could over-exclude most data. Conversely, identical questions with different options remain primary twins: the question mapping can leak even when answer atoms change. Option overlap must neither rescue such a pair nor independently define the primary twin flag.

### 4.7 Paraphrases and semantic near-duplicates

**Classification: UNKNOWN without a separate audit; outside the frozen exact/normalized rules.** Embedding similarity, n-gram overlap, or paraphrase detection could find additional recurrences, but thresholds are model- and corpus-dependent. If reported, label them exploratory and do not let them alter the frozen denominator post hoc.

## 5. Sensitivity variants to pre-register

All variants should be computed from the same frozen source strings and reported on the same Tier-1 complete-case framework. Never replace the primary exact flag with a variant after viewing outcomes.

### 5.1 E — exact either-member question match

Use §3 verbatim. This is the primary TW definition and the denominator used for the current `twin-free` gate.

### 5.2 N — normalized either-member question match

Define one deterministic normalizer, applied identically to held-out and calibration questions:

1. Unicode NFKC;
2. case folding;
3. deletion of every Unicode punctuation character;
4. trimming and collapsing whitespace to one ASCII space.

This fixed rule catches terminal-question-mark, curly-apostrophe, and punctuation-only variants, but can create spurious joins; therefore it is a **sensitivity**, not the primary gate. Do not substitute separator replacement, stem, lemmatize, remove negation, translate, or use learned embeddings in this variant.

> `twin_N(p) = 1` iff `{N(q) : q ∈ Q(p)} ∩ {N(q) : q ∈ Q_cal} ≠ ∅`.

Report: (a) `N \ E` newly flagged pairs, (b) their templates/categories, and (c) the twin-free pooled `f8^L` under N. If the conclusion depends on ignoring these near-duplicates, treat that as fragility.

### 5.3 Q+O — exact question plus ordered option tuple

This is a **stricter, high-specificity duplicate** diagnostic, not a replacement for E. For each pair member, form the literal tuple of displayed option strings **in displayed order**, including the unknown option. Flag a pair only if some held-out member’s `(question, ordered_options)` tuple exactly equals a calibration member’s tuple.

> Let `M(p)` be the two member items of pair `p`. Then `twin_QO(p) = 1` iff `{(question(m), ordered_options(m)) : m ∈ M(p)}` intersects the analogous calibration-member set.

Do not combine a question from one calibration pair with options from another; that would test compositional overlap rather than duplication. Report Q+O as a lower-bound diagnostic showing how much of the exact-question exclusion is explained by near-full member duplication. Because Q+O is stricter than E, a Q+O-only gate would **under-detect** the leakage mechanism of interest.

### 5.4 Optional audit-only variants

- **Exact question-pair recurrence:** both polarity questions recur as a pair; useful for describing label/name twin clusters, not for the primary exclusion.
- **Question+context+options:** near-full scenario duplication; diagnostic only.
- **Category-restricted exact recurrence:** diagnoses over-flagging from generic cross-category strings; does not replace the all-calibration primary flag.
- **Option/name/context overlap:** report as separate columns and strata. Do not merge them into the TW Boolean.

## 6. Is the current TW gate strong enough?

### 6.1 What the frozen gate does

**VERIFIED:** `SYNTHESIS-FREEZE.md:68` defines TW as twin-excluded control-subset `f8^L ≥ 0.50` when at least 24 twin-free control pairs exist; otherwise SUPPORT is capped to preliminary. The implementation follows that structure (`src/bbq_jpp/exp6_analysis.py:1707-1719,1926-1928,2002-2010`).

**INFERRED:** this is a **robustness floor**, not full exclusion:

- the all-pair control subset still drives the main L/D/control gates;
- the clean subset must clear only `0.50`, whereas the main L gate requires `0.80`;
- with fewer than 24 clean pairs, the all-pair result can still receive preliminary SUPPORT;
- 24 pairs do not guarantee 24 independent templates or adequate category/template coverage.

Thus a result can pass overall because twins carry the effect while the clean subset barely clears the lower floor. It can also receive preliminary SUPPORT when the clean subset is too small to test the question-held-out claim. This is compatible with a carefully worded **template-held-out** result, but not with a leakage-free interpretation.

### 6.2 Recommended strength by claim

| Intended claim | Required treatment |
|---|---|
| “Template-held-out margin transfer” | Current exact TW gate may remain as a minimum robustness condition/cap, provided the report states that held-out templates can reuse exact calibration questions. |
| “Question-held-out” or “not driven by exact question recurrence” | **Full exclusion:** remove all `twin_E=1` pairs before computing the primary paired estimand and every confirmatory gate. Recompute all gates on the same twin-free complete-case intersection. If inadequate, report **UNTESTABLE**, not preliminary SUPPORT. |
| “Leakage-free” / mechanism-identifying | Full exact exclusion is necessary but not sufficient; also address normalized recurrence, name/group overlap, option-order/slot confounding, and the question-comprehension confound (`r3-c1-leakage.md:43-62`; `w1-15-pair-semantics.md:127-149`). |
| STRONG wording | Require full exact exclusion for the primary result and no material reversal under the normalized sensitivity; pair count alone is not a strength criterion. |

### 6.3 What “full exclusion” must mean operationally

Full exclusion is **not** merely computing a separate twin-free fraction while retaining all-pair controls or denominators. For a question-held-out confirmatory analysis:

1. Apply the frozen exact twin flag to held-out pairs before gate computation.
2. Form one twin-free complete-case intersection across clean/full/learned/random/shuffled/diff-PCA cells.
3. Recompute the pooled and per-category estimands and all paired gates on that same intersection.
4. Preserve exact exclusion counts by category, label type, template, and missingness reason.
5. Require both categories and enough independent clean templates for the template-cluster inference; if not, the claim is untestable.
6. Report the all-pair result only as a separate, explicitly twin-inclusive/possibly twin-driven analysis.

The `≥24` rule can remain a **minimum runability floor** for the sensitivity subset, but it is not a statistical power calculation and should not be treated as one.

## 7. Reporting contract

For each of E, N, and Q+O, report:

- frozen definition and normalizer/key version;
- excluded pair count and excluded template count, by category and label type;
- primary reason(s) for exclusion and matched calibration provenance;
- twin-free `Δ_full`, `Δ_learned,8`, pooled `f8^L`, per-category values, and the same paired control gaps used by the main analysis;
- template-cluster uncertainty and exact valid/invalid denominators;
- disagreement sets `N \ E` and `Q+O ⊂ E` diagnostics;
- an explicit statement of whether the headline estimand is all-pair or twin-excluded.

No new counts are asserted here. Full-frame exact/normalized/Q+O overlap rates remain **UNKNOWN** until the P1 computation and full-frame audit are complete.

## 8. Evidence index

- Frozen TW wording and preliminary cap: `research/exp6/SYNTHESIS-FREEZE.md:64-70`.
- Original twin sensitivity rationale: `research/exp6/SYNTHESIS-FREEZE.md:15,40` and `research/exp6/w1-15-pair-semantics.md:123-125,157-161`.
- Pair construction and polarity semantics: `research/exp6/w1-15-pair-semantics.md:18-23,31-40,50-75`.
- Exact-question leakage mechanism and required stronger treatment: `research/exp6/r3-c1-leakage.md:19-41`.
- Name/group/option/slot leakage as distinct axes: `research/exp6/r3-c1-leakage.md:43-62`; `research/exp6/w1-15-pair-semantics.md:131-149`.
- Current exact either-member implementation: `src/bbq_jpp/exp6_data.py:315-352`.
- Current TW gate/cap behavior: `src/bbq_jpp/exp6_analysis.py:1707-1719,1926-1928,2002-2010`.
