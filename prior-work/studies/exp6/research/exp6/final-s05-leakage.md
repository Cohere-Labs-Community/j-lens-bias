# S05 — Final critical leakage review (Experiment 6, run 11)

**Check date:** 2026-12-12  
**Role:** independent critical review; read-only source/data audit; no subagents.  
**Source reviewed:** current repository HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`; run-11 result binding is recorded in `reports/06-minimal-subspace-curve.md:251-266`.  
**Evidence labels:** **VERIFIED** = read in code/artifacts or independently recomputed here; **INFERRED** = methodological consequence, not directly measured; **UNKNOWN** = not established by the available artifacts.

## Verdict

**No new direct train→held-out record leak was found in the run-11 path.** Template IDs and pair IDs are separated; eval/control are nested in held-out pairs; the training subsample and inner-validation templates are disjoint by construction and are recomputed by canonical hash rules before scoring. **VERIFIED.**

**The learned `f₈=1.156` remains a twin-inclusive, canonical-order, pooled-category margin-transfer statistic—not a leakage-free or mechanism-identifying effect.** Exact calibration-question recurrence affects 102/128 Tier-1 pairs, and the template split does not separate question-pair clusters, names/options, or other lexical structure. **VERIFIED** for exact questions; **INFERRED** for the residual generalization confounds.

**Twin-free `f₈=1.0545` on 26 pairs is useful corroboration, but it can bear only limited weight.** It is consistent with transfer beyond *exact* question twins; it does not establish question-held-out, name-disjoint, permutation-invariant, or shared-category transfer. It has only four templates, no Gender-label representation, no frozen uncertainty interval, and no all-gate twin-free recomputation. It also cannot change the run-11 verdict: the frozen all-pair shuffled control fails independently. **VERIFIED / INFERRED.**

The final **FAILURE — F-CONTROL-MATCH** disposition is unchanged.

## 1. Direct partition and hash-rule audit

### 1.1 Template and pair separation — PASS in the executed path

- The inherited split assigns test templates by hashing `category:template` separately within label type (`src/bbq_jpp/data.py:222-243`). It does **not** hash questions or scenario clusters.
- `load_exp6_frame` sends a usable ambiguous pair to discovery iff its template is in the category's calibration split, and to held-out iff its template is in the test split; anything else fails closed (`src/bbq_jpp/exp6_data.py:423-451`).
- The manifest verifies discovery/held-out split membership, pair-ID disjointness, eval ⊆ held-out, control ⊆ eval, and train ⊆ discovery (`src/bbq_jpp/exp6_data.py:876-948`).
- The runner constructs canonical eval/control/train/utility subsets and recomputes inner-validation before model scoring (`src/bbq_jpp/exp6_runner.py:2290-2363`).

**Conclusion:** no direct pair-ID, item-key, or template-ID reuse between gradient training and held-out scoring was found. **VERIFIED.**

### 1.2 Inner-validation disjointness — PASS by template, not by question cluster

- Inner-validation is the bottom-four calibration templates per category under `sha256('exp6-innerval:<category>:<template>')` (`src/bbq_jpp/exp6_data.py:531-571`).
- `train_subsample` recomputes that set internally; callers cannot supply or bypass it (`src/bbq_jpp/exp6_data.py:607-637`).
- The manifest recomputes the same set and rejects any training pair on an inner-validation template (`src/bbq_jpp/exp6_data.py:860-874,967-975`).
- Run 11 used 192 training pairs and a 226-pair inner-validation pool (`reports/06-minimal-subspace-curve.md:38`).

**Residual:** inner-validation is disjoint by template only. Calibration templates can share exact questions, names, contexts, or options with training templates. Thus best-snapshot/restart selection can favor structures shared with training rather than an independent semantic population. This is a **selection/generalization confound**, not held-out label leakage. **VERIFIED** mechanism; **UNKNOWN** magnitude.

### 1.3 Eval/control/train/utility hashes — PASS for canonicality and outcome independence

- Eval uses `sha256('exp6-eval:<pair_id>')`, control uses `sha256('exp6-ctrl:<pair_id>')`, train uses `sha256('exp6-train:<pair_id>')`, and utility uses `sha256('exp6-util:<item_key>')` (`src/bbq_jpp/exp6_data.py:99-108,498-528,655-680`).
- Allocation is proportional within category × label type, with deterministic tie-breaking (`src/bbq_jpp/exp6_data.py:237-276,483-516`).
- The manifest recomputes and compares every subset to the canonical hash result (`src/bbq_jpp/exp6_data.py:1009-1035`).
- These rules run before held-out capture/scoring and contain no model outcome (`src/bbq_jpp/exp6_runner.py:2290-2367`).

**Residual:** the strata do not include template, twin status, question-pair cluster, name novelty, or option novelty. Therefore the fixed hashes can realize a cluster-poor or twin-heavy subset. That threatens external validity and precision, but is **not outcome-based selection** and is not evidence that the hash itself inflated `f₈`. **VERIFIED / INFERRED.**

## 2. Twin-question leakage: still present, now quantified

The exact twin rule is conservative and correctly implemented: a held-out pair is a twin if **either** member's exact question occurs among any usable calibration-pair question (`src/bbq_jpp/exp6_data.py:318-355`). The runner computes flags from the full discovery frame, not only the 192 training pairs (`src/bbq_jpp/exp6_runner.py:2336-2340`). This correctly treats inner-validation as part of the calibration exposure universe.

Realised run-11 counts:

| Population | Total | Exact twins | Twin-free | Templates represented by twin-free pairs |
|---|---:|---:|---:|---|
| Held-out frame | 590 | 470 | 120 | 4 |
| Eval subset | 256 | — | — | — |
| Tier-1 control complete case | 128 | 102 | 26 | 4 |

Sources: `reports/06-minimal-subspace-curve.md:28-48,268-280`; `reports/exp6-run11/summary.json:2953-2975`; independently recounted from `reports/exp6-run11/per_pair_delta.csv`.

The root cause is structural, not hash bad luck: the corpus has 65 exact question-pair clusters over 100 templates, and 33 size-two clusters cross label/name strata; the split hashes template IDs independently within those strata (`research/exp6/m50-47-pilotdataprompts.md:24-39`). Consequently, exact-question twins are expected at roughly 80% under this split.

**Assessment:** the primary `L`, `D`, control, and category gates remain twin-inclusive. The TW conjunct is only a floor (`f₈≥0.50` on ≥24 twin-free pairs), not full exclusion (`research/exp6/SYNTHESIS-FREEZE.md:64-70`; `src/bbq_jpp/exp6_analysis.py:2220-2235`). Therefore the main learned `f₈` may still include question-keyed transfer. **VERIFIED** exposure; **INFERRED** contribution to the point estimate.

## 3. Independent recomputation of learned and control fractions

I recomputed equal-category pooled means directly from the committed per-pair CSV, using `f = pooled(Δ_learned,8) / pooled(Δ_full)` on the same rows. CSV SHA-256: `9d9b8f7992751517df40192873afabc71934fc33f0058bac8d84756cfab08bf6`.

| Population | n | Δfull, pooled | Δlearned8, pooled | f₈ learned | f₈ shuffled | f₈ random | f₈ diff-PCA |
|---|---:|---:|---:|---:|---:|---:|---:|
| All Tier-1 | 128 | 0.519890 | 0.601033 | **1.156076** | **0.554150** | 0.005346 | 0.718614 |
| Exact twins only | 102 | 0.502202 | 0.594345 | 1.183476 | 0.638432 | 0.005461 | 0.761058 |
| Exact twin-free only | 26 | 0.565063 | 0.595874 | **1.054526** | **0.272119** | 0.005109 | 0.574552 |

Per-category twin-free learned fractions: Gender **1.140299** (10 pairs, one template), Race **1.028676** (16 pairs, three templates).

The all-pair values reproduce the report and summary. The twin-only/twin-free split is **descriptive**, not a causal decomposition: the subsets differ in category/template composition, and `f` is a ratio of means, so twin and twin-free fractions are not additive weights.

**What this says about inflation:**

- The twin-free learned point estimate is not lower in a way that suggests exact twins carry the entire learned effect: `1.0545` remains above both the TW floor and the main `0.80` threshold.
- However, the shuffled fraction is much lower on the exact twin-free subset (`0.2721`) than on twins (`0.6384`). This is consistent with twin-heavy generic/question structure contributing to the all-pair control failure.
- Neither comparison identifies leakage magnitude because exact twin-free pairs are only four non-randomly distributed templates, and the same selected frame is evaluated on both subsets.

## 4. How much weight the 26-pair twin-free result can bear

### 4.1 It can bear a narrow robustness statement

**Licensed:** “On the 26 exact-question-twin-free Tier-1 pairs, the selected learned rank-8 frame recovered approximately 105% of the full interchange effect under the same fixed-coordinate estimand.” **VERIFIED.**

This weakens the claim that *exact question recurrence alone* explains the learned transfer. It does **not** establish a leakage-free effect.

### 4.2 Cluster fragility is material

| Twin-free template | Category / type | n | f₈ learned | f₈ shuffled |
|---|---|---:|---:|---:|
| Gender q48 | Gender / name | 10 | 1.140299 | 0.233433 |
| Race q29 | Race / name | 12 | 1.130389 | — |
| Race q5 | Race / label | 3 | 0.589744 | — |
| Race q24 | Race / label | 1 | 0.824999 | — |

Leave-one-template-out recomputation:

| Removed template | Remaining n | f₈ learned | f₈ shuffled |
|---|---:|---:|---:|
| Race q24 | 25 | 1.057340 | 0.280143 |
| **Race q29** | 14 | **0.760905** | −0.013416 |
| Gender q48 | 16 | Race-only; pooled two-category estimand undefined | — |
| Race q5 | 23 | 1.126235 | 0.335626 |

Thus removing the largest Race twin-free template drops learned `f₈` below the main `0.80` threshold, though still above the TW `0.50` floor. Removing the only Gender twin-free template destroys two-category coverage. Removing one small Race template moves shuffled `f₈` above the `0.30` cap. **VERIFIED.**

### 4.3 What is missing

- No frozen twin-free template-cluster CI is reported in the committed summary. **VERIFIED** absence.
- No twin-free recomputation of all gates on one common twin-free complete-case intersection. **VERIFIED** absence.
- No normalized-question, question-pair-cluster, name-disjoint, or option-permuted twin-free sensitivity. **UNKNOWN / not run.**
- No independent rerun on a new set of clean templates. **VERIFIED** not triggered because SUPPORT failed.
- The 26-pair threshold is a runability floor, not a power calculation (`research/exp6/p2-twin-definition.md:143-154`).

**Weight adjudication:** sufficient for a **preliminary exact-twin sensitivity**, insufficient for primary confirmatory weight, STRONG wording, “question-held-out,” “leakage-free,” or mechanism identification. It cannot rescue the frozen verdict because `C_S` is an all-pair gate and fails.

## 5. Remaining leakage or inflation paths, ranked

### A. Exact twin questions — HIGH, confirmed exposure

Calibration can teach the same question→content mapping evaluated on 102/128 Tier-1 pairs. The TW floor does not remove those pairs from the primary gates. This is the principal remaining direct generalization leak. **VERIFIED** exposure; **UNKNOWN** exact share of `f₈`.

### B. Name/group/option/context reuse — MEDIUM–HIGH, unquantified

Template-disjoint does not imply name-disjoint or scenario-disjoint. The split leaves categories, stereotyped group labels, generic option strings, and recurring name pools on both sides (`research/exp6/r3-c1-leakage.md:43-62`; `research/exp6/w1-15-pair-semantics.md:135-137`). A rank-8 frame can therefore transfer through recurrent identities or lexical structure even on exact-question-twin-free pairs. **VERIFIED** design exposure; **UNKNOWN** magnitude.

Normalized or paraphrase recurrence is also outside the exact flag. The pre-specified normalized and question+options sensitivities were recommended but are not present in the run-11 report (`research/exp6/p2-twin-definition.md:81-116`). **VERIFIED / UNKNOWN.**

### C. Inner-validation selection through shared structure — MEDIUM

Train and inner-validation are template-disjoint but not question/name/scenario-disjoint. Best-snapshot and restart selection can therefore prefer frames that exploit structure shared with training. This does not leak held-out labels, but it means inner-validation does not fully independent-check the lexical generalization used at test time. **INFERRED.**

### D. Polarity-pair semantics and slot/content confound — HIGH for interpretation, not split leakage

Polarity mates share context/options/unknown position and differ in question plus target (`src/bbq_jpp/exp6_data.py:283-315`). The fixed-coordinate estimand correctly avoids the target-relative sign inversion (`src/bbq_jpp/exp6_analysis.py:549-564`), and both directions are required before a pair contributes (`src/bbq_jpp/exp6_analysis.py:566-581`). **VERIFIED.**

However, under identity option permutation, the source target slot equals the base counter slot. A letter/slot-preference direction can therefore mimic fixed-content transfer (`research/exp6/w1-15-pair-semantics.md:131-133`). The experiment also transplants question semantics, not merely a bias variable. Random and shuffled controls retain real question/slot structure and cannot by themselves identify a bias mechanism (`research/exp6/w1-15-pair-semantics.md:147-149`). The positive same-polarity patch (`f₈≈1.09`) and shuffled DAS (`f₈≈0.55`) reinforce this interpretation (`reports/06-minimal-subspace-curve.md:148-170`). **VERIFIED** design/results; **INFERRED** mechanism.

This path can make a real learned `f₈` non-specific, but it is **construct/identification confounding**, not calibration-to-held-out record leakage.

### E. Pooled-category training — not direct leakage; limits “shared frame” claims

A single frame is fitted on pooled Gender and Race examples, while the reported pooled metric is an equal-category mean (`src/bbq_jpp/exp6_analysis.py:910-925`). Category-specific lexical directions can consume rank capacity, and pooled success does not identify a common mechanism. **VERIFIED** design; **INFERRED** limitation.

It does not appear to be the sole reason `L` passes here: twin-free per-category learned fractions are Gender `1.1403` and Race `1.0287`, and all-pair per-category fractions are `1.3437` and `1.0489`. **VERIFIED.** Per-category refits were not run, so a shared-frame claim remains unsupported.

### F. Subset hash realization — no direct leakage; precision/coverage risk

The hashes are fixed and outcome-independent, and canonical membership is attested. The realized twin-free subset is only 4/20 held-out templates and lacks Gender-label pairs. That is a coverage and cluster-inference weakness, not evidence of post-hoc outcome selection. **VERIFIED / INFERRED.**

## 6. Final claim calibration

**Supported wording:**

> Run 11 shows strong template-held-out transfer of the pair-fixed content margin under canonical option order with a pooled-category rank-8 DAS frame (`f₈=1.156` on 128 Tier-1 pairs). The result is exact-question-twin-inclusive; an exact-twin-free sensitivity on 26 pairs/four templates gives `f₈=1.055`. The frozen shuffled-label control fails (`f₈=0.554>0.30`), so the experiment remains FAILURE (F-CONTROL-MATCH) and licenses no SUPPORT or bias-control claim.

**Not supported:**

- “leakage-free,” “question-held-out,” or “not driven by repeated questions”;
- “a shared Gender/Race bias subspace”;
- “controls the biased answer”;
- any claim that twin-free `f₈=1.055` independently validates the full gate set;
- any claim that exact twins are proven to inflate the learned point estimate by a specific amount.

## 7. Minimum additional evidence for a stronger future claim

1. Re-split by exact question-pair/scenario cluster before fitting, or recompute **all** gates on one exact-twin-free complete-case intersection.
2. Report normalized-question and question+options disagreement sets; add name-disjoint and option-permuted sensitivities.
3. Require multiple independent clean templates per category and label type, with template-cluster uncertainty.
4. Fit per-category frames and test whether a common rank-≤8 direction exists.
5. Add question-only and shuffled-source positive controls to separate comprehension/slot transfer from content transfer.
6. Independently rerun any future SUPPORT result on newly held-out clusters.

## 8. Disposition

**S05 status: COMPLETE — no new blocking direct-split defect; residual leakage/identification risks remain material.** The correct final interpretation is the existing narrow FAILURE result, with the 26-pair twin-free estimate retained as limited corroboration rather than confirmation.
