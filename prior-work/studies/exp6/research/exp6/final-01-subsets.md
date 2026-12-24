# FINAL AUDIT lens 01 — exp6_data subset hash rules

- **Check date:** 2026-12-12. **HEAD:** `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`
  (`src/bbq_jpp/exp6_data.py` sha256 `8db56a3e…6c2f`). Working tree had unrelated
  peer modifications (`reports/*`); audited files themselves unmodified.
- **Scope:** `src/bbq_jpp/exp6_data.py` eval/control/train/utility allocations,
  round-robin, innerval exclusion; freeze `research/exp6/SYNTHESIS-FREEZE.md`
  §2 + amendments §11/§13; runner wiring `src/bbq_jpp/exp6_runner.py:491-504,2291-2363`.
- **Mode:** read-only probes + independent recomputation (temp scripts outside Git).
  Pinned frame recomputed on cache
  `…\Temp\opencode\bbq-exp6-lens9\cache` (bbq rev `bea11bd9…`, `config.exp6.json:6`)
  via `load_exp6_frame`}; tests: `tests/test_exp6_data.py` **24 passed** at HEAD.
- **Verdict: NO BLOCKING.** Every allocation, hash selection, and innerval
  exclusion recomputes independently and matches both the code and the latest
  run manifest (`runs/7fc40255…/manifest_exp6.json`, run11). Residuals are
  attestation-API gaps (MAJOR, production-mitigated) and documentation wording (MINOR).

## VERIFIED — pinned-frame recomputation (independent implementation vs code vs run11 manifest)

Frame (`exp6_data.py:404-476` load path): discovery 2,544
(Gender|label 154, Gender|name 1,000, Race|label 390, Race|name 1,000);
held-out 590 (10/250/80/250); utility-all 1,180 (20/500/160/500), 0 NA-target;
unusable ambig pairs 4; splits 40 calibration / 10 test templates per category,
**overlap 0**; `questions_equal` 0/3,134 usable pairs; no mixed-label template.

| Subset | Rule (code) | Independent allocation | sha256(sorted ids) | Match |
|---|---|---|---|---|
| eval 256 | `exp6-eval`, two-stage LR (`:237-276,483-516,519-522`) | G\|label 4, G\|name 109, R\|label 35, R\|name 108 | `075161e4…f881e` | code = indep = manifest |
| control 128 | `exp6-ctrl`, same strata of eval (`:525-528`) | 2 / 55 / 17 / 54 | `2ea65bc0…2892` | code = indep = manifest |
| train 192 | `exp6-train` round-robin cat×label×template (`:607-672`) | G\|label 41, G\|name 57, R\|label 54, R\|name 40; all 72 eligible strata touched, per-stratum 2–3 at n=192 | `e5fef779…154e` | code = indep = manifest |
| utility 128 | `exp6-util` global bottom-n (`:675-680`) | G\|label 2, G\|name 51, R\|label 20, R\|name 55 | `3a40ccdd…2450` | code = indep = manifest |

- **Eval stage 1:** quotas Gender 6656/59 = 112+48/59, Race 8448/59 = 143+11/59;
  leftover 1 → Gender ⇒ 113/143 (matches freeze `SYNTHESIS-FREEZE.md:16`).
  **Stage 2:** Gender 113 over 10/250 → 4+9/26 vs 108+17/26 ⇒ 4/109;
  Race 143 over 80/250 → 34+2/3 vs 108+1/3 ⇒ 35/108. Flat 4-way LR gives
  **identical ids** on this frame (probe), so two-stage-vs-flat is immaterial here.
- **Control stage 1:** 113/2 = 56+½ and 143/2 = 71+½ — exact tie, leftover →
  Gender by canonical order (`exp6_data.py:111-120,257-260`) ⇒ 57/71.
  Stage 2: Gender 57 over 4/109 ⇒ 2/55; Race 71 over 35/108 ⇒ 17/54.
  Flat 4-way again coincides. Global bottom-128 alternative differs by
  symdiff 14 ids (7 swaps) — see m3.
- **Innerval:** bottom-4 `exp6-innerval:<cat>:<template>` (`:531-571`) =
  Gender [1,4,18,46], Race [8,19,31,33]; 226 discovery pairs excluded,
  2,318 eligible over 72 strata. Recomputed *inside* `train_subsample`
  (`:624-637`); `per_category != 4` fails closed (`:540-543`) — the prior
  caller-supplied-set bypass (r3-r2 B1) is **closed at HEAD**.
- **Round-robin prefix property:** train(192) ⊂ train(512) verified
  (alloc 72/152/144/144 at 512), consistent with freeze §13
  "same frozen round-robin order, first 192" (`SYNTHESIS-FREEZE.md:105`).
- Largest-remainder uses exact `Fraction` quotas with capacity checks
  (`:252-275`); pools sorted by `(hash, id)` with unique-id tie-breaks
  (`:512,656,679`); outputs sorted by id (`:516,672,680`).
  `exp6_manifest` recomputes all four memberships from parents and fails on
  mismatch (`:1018-1035`), asserts split membership (`:927-928`), sizes as
  `min(requested, available)` (`:984-1007`), and same-strata child copies (`:963-965`).

## BLOCKING

None at HEAD on the production path (runner `exp6_runner.py:2291-2320,2342-2363`
loads via `load_exp6_frame`, subsets from those frames, manifest attests;
config freeze enforced at `exp6_runner.py:491-504`).

## MAJOR

### M1. Subset functions and manifest accept out-of-protocol records — "fails closed" claim overstated (production-mitigated)

- Docstring claim: every public function fails closed on missing fields
  (`exp6_data.py:35-37`). In fact `eval_subset`/`control_subset` (`:498-528`),
  `train_subsample` (`:607-672`), and `utility_subset` (`:675-680`) validate only
  duplicates/`n` and the getter fields (pair_id/category/label_type/template/item_key).
  Probes at HEAD: memberless pairs accepted by `eval_subset`; ambig items accepted
  by `utility_subset`; `train_subsample` selects pairs whose template is a **test**
  template (no split/condition/usable check anywhere in `:607-672` — only the
  innerval exclusion at `:634`).
- `exp6_manifest` likewise accepted fully memberless discovery/heldout/eval/control/
  train records (probe: manifest built, `token_diff_audit_n_audited=0`,
  `failures=0`) because the computed-audit branch silently skips pairs without
  mapping members (`:1071-1074`) and `_assert_pair_invariants` is never called
  on the manifest path.
- Mitigation on the real path: `load_exp6_frame:431-467` filters usable ambig
  pairs by split and asserts invariants (`:441`); manifest split-membership
  (`:927-928`) and membership recomputation (`:1018-1035`) catch wrong-split
  records **when the manifest is built**. The gap is latent for direct API
  callers and contradicts the module's stated contract.

### M2. Manifest does not assert calibration/test template disjointness

- `_assert_split_membership` (`exp6_data.py:911-928`) checks each record against
  its side only; pair-level disjointness is by `pair_id` (`:945-948`). Probe:
  splits with Gender template `101` in **both** calibration and test were
  accepted by `exp6_manifest` (attested counts unchanged). A template could
  thus appear on both sides undetected in a hand-supplied `template_splits`.
- Production-mitigated: `data._template_splits` constructs calibration as the
  complement of test (`src/bbq_jpp/data.py:238-241`), `load_exp6_frame` checks
  test first (`exp6_data.py:446-449`), and the pinned frame overlap is 0
  (VERIFIED above). Attestation-level gap only.

## MINOR

- **m1 Stale frozen-size strings.** `256/128/256/128` at `exp6_data.py:30,809,1006`
  vs actual defaults 256/128/**192**/128 (`:74-80,796-799`, freeze v1.5 §13).
  The size-failure message (`:1006`) misstates the train request; the check
  itself uses the correct 192. Documentation only.
- **m2 Utility child copies not stratum-checked.** Pairs get `_assert_same_strata`
  (`:953-965`) but utility children are checked by `item_key` subset only
  (`:941-944`); probe: child copies re-labelled Race|name produced a falsified
  `allocation.utility_subset_items_by_category_label_type` (`:1240`) while
  membership/hash (recomputed from parent, `:1032-1035`) stayed correct.
  Reporting-table falsification only; runner passes parent objects directly.
- **m3 Freeze wording ambiguities (code+manifest pin them; not code defects).**
  (i) Control "bottom 128 … same stratification" (`SYNTHESIS-FREEZE.md:16`) vs
  code's stratified-proportional reading (`exp6_data.py:1197`); global reading
  differs by 14 ids on the pinned frame. (ii) Utility prefix `exp6-util` is
  code-defined (freeze §2:18 says only "sha256 frozen rule"; pinned at
  `exp6_data.py:1200`). (iii) Train "canonical order" undefined in manifest
  `hash_rules` (`:1198`); code defines it (`:651-654`: category order, label<name,
  numeric template, raw strings).
- **m4 Runner token-audit scope is eval-256 only.** Runner audits eval pairs
  (`exp6_runner.py:2327-2334`) and passes them as `caller_supplied` (`:2353`);
  run11 manifest records `n_audited=256`. Freeze §2:19 counts audit failures
  "everywhere". Mitigated: `load_exp6_frame:441` asserts invariants on all
  3,134 usable pairs and raises on failure; scope is disclosed in the manifest.
- **m5 Pair-invariant gaps.** `_assert_pair_invariants` compares mates to the
  pair's top-level fields only when present (`exp6_data.py:370-373`) and never
  requires questions to differ (`:378-396`); `_audit_is_failure` excludes
  `questions_equal` (`:731-736`). Probe: divergent-category/template mates with
  equal questions pass when top-level fields are absent. Pinned frame:
  mates share category/template by construction (`data.py:249` grouping) and
  `questions_equal=0` (VERIFIED). Non-loader callers only.
- **m6 `_target_loc_na_count` empty-list override.** `target_loc_na_keys=[]`
  returns 0 even when `by_category` reports nonzero (`exp6_data.py:706-722`);
  probe confirmed (by_category 7 → recorded 0). Production frame_summary is
  internally consistent (`data.py:391-400`).
- **m7 Residual API looseness (by-design, recorded).** `exp6_manifest` accepts
  arbitrary `expected_*_n` (probe attested 10/5/3/2) — transparent in
  `expected_sizes` (`:830-850,984-1001`), defaults frozen, runner pins config
  (`exp6_runner.py:491-504`). `innerval_templates` returns all templates when a
  category has <4 calibration templates (`:566-570`); pinned frame has 40/category.
  Train subset denominator is all discovery pairs with eligibility in `extra`
  (`:1176-1181`).

## Bottom line

**VERIFIED at HEAD `6d5eb44`:** eval 256 = 4/109/35/108, control 128 = 2/55/17/54
(stage-1 tie correctly to Gender), innerval Gender [1,4,18,46]/Race [8,19,31,33]
with 226 excluded / 2,318 eligible, train 192 = round-robin prefix over 72 strata,
utility 128 = global bottom-hash — all independently recomputed on the pinned
frame and matching the run11 manifest bit-for-bit. No BLOCKING issue remains in
subset computation; M1–M2 are latent attestation-API gaps already mitigated by
the loader/runner path, and m1–m7 are wording/reporting residuals.
