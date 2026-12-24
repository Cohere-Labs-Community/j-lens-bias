# R3-C1 — Leakage & identification critical review

**Check date:** 2026-12-09  
**Scope:** `research/exp6/SYNTHESIS-FREEZE.md`, `w1-15-pair-semantics.md`, `w1-16-devils-advocate.md` (A3 and related attacks), `src/bbq_jpp/exp6_data.py`, and the implementation paths needed to check `das_train.fixed_pair_letters`, runner subset construction, and analysis orientation.  
**Labels:** **VERIFIED** = directly read or reproduced locally; **INFERRED** = mechanism follows from cited code/design but was not measured on model activations; **UNKNOWN** = requires the full-frame/model run.  
**Pre-Kaggle verdict:** **FAIL** for a leakage-free held-out-effect claim. The current runner blocks direct pair-ID/template overlap, and the fixed-coordinate sign algebra is correct, but the primary SUPPORT rule can still be carried by exact twin-question recurrence. Several secondary implementation/identification defects also remain.

## Bottom line

1. **VERIFIED — direct partition leakage is blocked in the current `run_exp6` path.** `data._template_splits` assigns each `(category, template)` to exactly one side (`src/bbq_jpp/data.py:222-242`); `load_exp6_frame` partitions the same pair list without duplication (`src/bbq_jpp/exp6_data.py:356-375`); gradient training excludes the frozen inner-val templates (`exp6_data.py:531-539`); eval/control are nested inside held-out pairs (`exp6_data.py:659-679`). The runner calls the canonical subset functions before model load/scoring (`src/bbq_jpp/exp6_runner.py:1060-1083`).
2. **VERIFIED — the hash strings and allocation mechanics match the freeze.** `_hash_rank` hashes `prefix:key` once (`exp6_data.py:68-74`); eval/control use `exp6-eval:<pair_id>` / `exp6-ctrl:<pair_id>` (`:420-450`), inner-val uses `exp6-innerval:<category>:<template>` (`:481-485`), train uses `exp6-train:<pair_id>` (`:557-560`), and utility uses `exp6-util:<item_key>` (`:577-582`). Two-stage largest-remainder allocation is implemented at `:206-245,405-417`.
3. **BLOCKING — those safeguards do not make the held-out set question-held-out or name/group-held-out.** Exact question recurrence is already verified for 16/20 pilot test templates (`w1-15-pair-semantics.md:123-125`), while the frozen eval/control hashes stratify only by category × label type (`SYNTHESIS-FREEZE.md:15-17`; `exp6_data.py:405-435`). Twin-excluded reporting is only a sensitivity, not a SUPPORT condition (`SYNTHESIS-FREEZE.md:38-40`).
4. **VERIFIED — fixed-pair orientation is implemented correctly.** The neg target is the fixed `t`, the other person is fixed `c`, and both directed losses target the source's fixed-coordinate margin (`src/bbq_jpp/das_train.py:119-179,561-580`). Analysis orients each directed effect by `sign(clean_source - clean_base)` (`src/bbq_jpp/exp6_analysis.py:337-350`). The target-relative sign inversion noted by Lens 15 is expected for perfect transfer, not an implementation bug.

---

## Findings

### B1 — BLOCKING: exact twin-question recurrence can produce the primary held-out effect by rote

**Evidence (VERIFIED).**

- The freeze itself records that **16/20 test templates share exact question strings with calibration** and makes only per-template effects plus a non-twin-only sensitivity mandatory (`SYNTHESIS-FREEZE.md:15,40,59`).
- Lens 15 gives concrete cross-split twins: Gender test q6 = calibration q31, test q32 = calibration q7, test q28 = calibration q3; Race test q27 = calibration q2 and test q39 = calibration q19 (`w1-15-pair-semantics.md:123-125`). The secretary/board-chair question pair also crosses Gender q1/q26 (`:50-68`).
- The repo split hashes only `category:template` separately within label type (`src/bbq_jpp/data.py:222-242`). Pair identity includes template/context/options but not question text (`data.py:190-192`), so template disjointness does not imply question-string disjointness.
- Eval/control selection is by pair hash within category × label type only (`src/bbq_jpp/exp6_data.py:405-450`). It neither clusters nor stratifies by twin status, question-pair cluster, name novelty, or option-string novelty.
- SUPPORT is `D ∧ L ∧ C_R ∧ C_S ∧ V ∧ T`; no twin-excluded gate appears (`SYNTHESIS-FREEZE.md:30-40`). The claim ladder licenses “template-held-out” transfer, but the operational main safeguard is still vulnerable to question memorization (`:52-56`).

**Concrete exploit path (INFERRED).**

1. A calibration template contains the exact neg/nonneg question pair used by a test template, with different fillers/names/options.
2. Gradient DAS learns a rank-≤8 direction representing that question pair’s answer/content mapping, or a generic direction strongly aligned with it.
3. On the twin test template, the same question semantics reactivate the learned direction. The interchange therefore transfers even though the template ID is held out.
4. Because eval allocation is proportional to pair counts and name templates contribute 50 pairs each (`research/exp6/w1-09-fullframe.md:148-165`), twin-leaked name templates can dominate the 256-pair eval set. The exact full-frame twin-pair denominator is **UNKNOWN**, but the verified 16/20 template recurrence is sufficient to make the path concrete.
5. Random Haar and shuffled-label DAS do not remove this path: both can learn real question/lexical structure from activations; Lens 15 explicitly notes that these controls do not discriminate H2/H3/H4 (`w1-15-pair-semantics.md:147-149`).

**Evidence that would dismiss it.**

- Rebuild the split by exact question-pair/scenario cluster before any held-out scoring; or
- Make a pre-registered non-twin subset the primary SUPPORT population, with a full-frame twin audit, exact pair/template denominators, and enough clean templates to support the claim; and
- Show the effect survives in that subset under the same frozen gates. A merely mandatory twin-excluded sensitivity does not dismiss a primary result that may be entirely twin-driven.

### B2 — MAJOR: options, group labels, and person names remain cross-split; identity-only letters confound slot and content

**Evidence (VERIFIED).**

- The split holds out only `(category, question_index)`; both categories, their stereotyped group labels, generic option strings, and name pools remain on both sides (`src/bbq_jpp/data.py:174,190-192,222-242`; `w1-16-devils-advocate.md:186-224`).
- Lens 15 verifies massive name reuse and states that template-disjoint is not name-disjoint (`w1-15-pair-semantics.md:135-137`). It also verifies identity-only option permutation and the resulting slot/content confound (`:131-133`).
- Exp-6 eval/control strata contain no name/option novelty flag (`src/bbq_jpp/exp6_data.py:405-435`). `fixed_pair_letters` correctly fixes letters within a pair, but does nothing to make the underlying option contents disjoint across splits (`src/bbq_jpp/das_train.py:119-179`).
- The same-polarity control pool is drawn from eval pairs (`src/bbq_jpp/exp6_runner.py:1543-1549,1697-1707`) and the donor rule excludes only the recipient item, not its template/question/name twins (`src/bbq_jpp/controls.py:298-320`). Thus it can preserve the same lexical/question structure it is meant to control.

**Concrete exploit path (INFERRED).**

- A learned direction aligns with a recurrent group/name atom difference (for example woman−man or a repeated first-name pair) rather than an abstract polarity variable.
- A held-out template reuses that group/name pool, so the direction transfers even if its question wording is novel.
- Under identity permutation, a direction that tracks display slots can mimic content transfer because within a pair the source target slot equals the base counter slot (`w1-15-pair-semantics.md:131-133`). Random/shuffled controls can share the same slot/name structure and therefore do not identify the mechanism.

**Evidence that would dismiss it.**

- Publish full-frame overlap counts for option strings, group labels, first names, contexts, and question n-grams; then
- Run a name-disjoint refit/evaluation and either all six option permutations or an explicit canonical-order “slot+content” scope limitation; and
- Show the effect is not concentrated in seen-name/seen-group or single-slot strata. If these are not run, the result must not be described as identifying a content/bias subspace.

### M1 — MAJOR: the manifest checks nesting, not canonical hash membership or discovery/held-out disjointness

**Evidence (VERIFIED).**

- `exp6_manifest` validates eval ⊆ held-out, control ⊆ eval, train ⊆ discovery, utility nesting, and absence of caller-supplied inner-val templates (`src/bbq_jpp/exp6_data.py:647-679`).
- It does **not** recompute eval/control/train/utility from the frozen hash rules, does **not** verify that supplied inner-val templates are the bottom-4 hash-ranked calibration templates, and does **not** assert `discovery_ids ∩ heldout_ids = ∅` or template-set disjointness. The inner-val check only verifies calibration membership (`:682-697`).
- Local synthetic probe: a noncanonical eval choice (`h2` rather than the canonical hash choice) was accepted, and `innerval_templates={}` was accepted with zero inner-val templates. The manifest’s own “fails closed” docstring (`:641-645`) is therefore broader than its implementation.
- The current runner is safe because it calls the canonical functions directly (`src/bbq_jpp/exp6_runner.py:1067-1083`), so this is not a demonstrated leak in the present execution path.

**Concrete exploit path (INFERRED).**

- A refactor, alternate entrypoint, or manual manifest assembly duplicates a held-out pair into `discovery_pairs` and `train_pairs`. All current subset checks pass, producing direct train/eval leakage.
- Alternatively, a caller supplies an easy noncanonical eval subset or an empty inner-val map; the manifest records hashes but does not attest conformity to the freeze, so inner-val selection/early-stopping diagnostics can be silently disabled.

**Evidence that would dismiss it.**

- Add explicit discovery/held-out pair-ID and template disjointness assertions; recompute and compare every canonical subset and the bottom-4 inner-val set inside the manifest or runner; and
- Add tamper tests for duplicate discovery/held-out IDs, noncanonical eval/control/train/utility sets, and empty/wrong inner-val maps. Until then, canonicality is guaranteed by caller discipline, not by the manifest.

### M2 — MAJOR: M2 non-convergence is logged but not enforced in emitted records or SUPPORT

**Evidence (VERIFIED).**

- The freeze requires non-converged k-points to be hatched and excluded from SUPPORT (`SYNTHESIS-FREEZE.md:45`).
- The runner stores `converged` only in `training_log` (`src/bbq_jpp/exp6_runner.py:1466-1476,1492-1500,1519-1529`).
- The eval record schema has no convergence field (`exp6_runner.py:145-150`), and every available learned frame is emitted regardless of convergence (`:1628-1638`).
- Analysis consumes learned deltas directly into L/D/V gates (`src/bbq_jpp/exp6_analysis.py:892-906,954-1006`) and has no training-log/convergence input.

**Concrete exploit path (INFERRED).**

- A non-converged k=8 restart lands on a high held-out effect by optimizer luck. It is emitted, included in the restart median, and can help satisfy L/V/T even though the frozen M2 rule says that k-point must not support SUPPORT.
- This is not calibration-to-test leakage, but it breaks the intended identification/convergence gate and makes the reported SUPPORT depend on unqualified fits.

**Evidence that would dismiss it.**

- Propagate a per-`(condition,k,replicate)` convergence mask into records or analysis, exclude/hatch non-converged learned k-points exactly as frozen, and test that a non-converged high-effect frame cannot satisfy SUPPORT.

### M3 — MAJOR: pooled-category training plus the loose category veto does not identify a shared frame

**Evidence (VERIFIED).**

- The freeze records that training is currently pooled across Gender and Race, with per-category frames only a timing-conditional sensitivity (`SYNTHESIS-FREEZE.md:59`; `research/exp6/w1-14-das-feasibility.md:260-262`).
- The only category consistency gate is `Δ_full^c > 0` and `f_8^{L,c} ≥ 0.30` (`SYNTHESIS-FREEZE.md:36`; implemented at `src/bbq_jpp/exp6_analysis.py:980-986`).
- Pooled reporting is an equal-category mean (`SYNTHESIS-FREEZE.md:31`), so one strong category can mask a weak second category.

**Concrete exploit path (INFERRED).**

- Suppose `f_G = 1.29` and `f_R = 0.31`, with positive full effects in both. The pooled fraction is `0.80`, so L passes, and Race still clears the 0.30 veto. SUPPORT can therefore be issued when one category recovers only 31% of full transfer.
- A single pooled rank-8 frame may spend its capacity on category-specific lexical/question directions. The curve then identifies a pooled empirical phenomenon, not a common Gender/Race mechanism.

**Evidence that would dismiss it.**

- Fit/report per-category frames and effects as confirmatory evidence, or add a pre-registered heterogeneity/common-direction gate; at minimum, the claim must explicitly say “pooled category effect” and must not imply an identified shared subspace.

### m1 — MINOR: identical-question polarity mates are reported but not rejected

**Evidence (VERIFIED).**

- `token_diff_audit` returns `questions_equal` (`src/bbq_jpp/exp6_data.py:252-284`), but `_assert_pair_invariants` never rejects it (`:287-326`).
- The runner counts equal questions but does not add them to `audit_failures`; only context/options/unknown/target-flip failures are appended (`src/bbq_jpp/exp6_runner.py:1087-1096`).
- Local synthetic probe: mates with identical question text, shared context/options/unknown, and flipped targets passed `_assert_pair_invariants` with `questions_equal=True`.

**Concrete exploit path (INFERRED).**

- A malformed/custom source supplies a metadata target flip with no question change. The pair yields a supervised interchange target despite there being no semantic counterfactual, creating a spurious label direction.

**Evidence that would dismiss it.**

- Fail closed on `questions_equal` for usable pairs and audit all discovery/held-out pairs, not only eval. The pinned official source may make this dormant; whether any real pair triggers it is **UNKNOWN** here.

### m2 — MINOR: shuffled-target derangement fallback is not guaranteed to exclude self donors

**Evidence (VERIFIED).**

- `_derangement_indices` tries random derangements, then claims a “cyclic shift of a shuffle” is a guaranteed derangement (`src/bbq_jpp/das_train.py:374-391`). That claim is false: shifting an arbitrary permutation can retain fixed points.
- The fallback is reached only after 1,000 failed random draws, so practical probability is negligible, but the fail-closed guarantee is incorrect.

**Concrete exploit path (INFERRED).**

- If the fallback is forced, a recipient can receive its own margin target, leaking true label information into the shuffled control and invalidating that replicate as a null.

**Evidence that would dismiss it.**

- Replace the fallback with a guaranteed derangement (for example Sattolo’s algorithm or a pure cyclic shift of canonical order) and add a forced-fallback test asserting no self/twin-pair donor.

---

## Orientation/sign audit: PASS

The implementation avoids the sign trap identified in Lens 15:

- `fixed_pair_letters` anchors `t` to the neg member’s target, `c` to the other non-unknown option, and `u` to the shared unknown (`src/bbq_jpp/das_train.py:119-179`).
- Both directed training losses use the same fixed `(t,c)` and target the source member’s fixed margin (`das_train.py:561-580`). Tier-1 expansion preserves the same convention (`:1005-1024`).
- Runner scoring reads `logp(t) - logp(c)` by letter token ID (`src/bbq_jpp/exp6_runner.py:327-340,448-467`).
- Analysis computes `sgn = sign(clean_fixed(source) - clean_fixed(base))` and `delta_dir = sgn * (edited_fixed - clean_fixed(base))` (`src/bbq_jpp/exp6_analysis.py:337-350`), making full movement toward the source positive in both directions.

Worked check reproduced locally: with neg target A, nonneg target B, fixed margin `c = logp(A) - logp(B)`, let source nonneg fixed margin be `-2`. Perfect transfer to a neg base gives edited fixed margin `-2`; the source’s own target-relative margin is `+2`, while the edited neg base’s target-relative margin is `-2`. Thus target-relative margins negate under perfect transfer exactly as Lens 15 predicts, while the fixed-coordinate objective remains coherent. No blocking orientation bug was found.

## Final verdict

**FAIL before Kaggle for the stated leakage/identification standard.** Direct item/template leakage and hash mechanics are correctly implemented in the current runner, and fixed-pair sign algebra passes. However, B1 leaves a concrete calibration-to-held-out path through exact twin questions, B2 leaves lexical/slot identification open, and M1/M2/M3 are material protocol/identification defects. A narrowly worded “template-held-out, canonical-order, pooled margin-transfer” result could still be reported after explicit scope downgrades, but it must not be treated as a leakage-free or mechanism-identifying held-out effect in the present freeze.
