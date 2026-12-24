# R3 Routine Review B — exp6_data subsets vs freeze §2

Check date: 2026-12-09. Reviewer: subagent R3-B (read-only; no code changed).
Scope: `SYNTHESIS-FREEZE.md` §2 (lines 14–19), `src/bbq_jpp/exp6_data.py` (798 lines),
`tests/test_exp6_data.py` (676 lines), `w1-05-denominators.md`, `w1-09-fullframe.md`;
`src/bbq_jpp/data.py` read only for loader/split semantics these functions delegate to.
Evidence: file:line code reading, this reviewer's probes (temp scripts outside Git,
results quoted inline), and a fresh test run — `pytest tests/test_exp6_data.py`:
**14 passed** (VERIFIED this session).

## Verdict: CHANGES REQUESTED

The happy-path subset arithmetic is correct and deterministic (VERIFIED below), but the
fail-closed/attestation layer the module advertises (`exp6_data.py:21-24` "Every public
function fails closed") is not actually enforced for the innerval exclusion, frozen sizes,
hash-rule compliance, or exclusion counts. **Do not record an `exp6_manifest` as the
pre-scoring protocol attestation (freeze §2, `SYNTHESIS-FREEZE.md:16`) until BLOCKING B1
is fixed.** Intended-path wiring (correct `innerval_templates(splits)` passed to
`train_subsample`, as in `tests/test_exp6_data.py:640-676`) produces correct subsets;
the findings are silent-failure modes if that wiring is wrong, empty, or bypassed —
exactly what a frozen manifest exists to exclude.

---

## VERIFIED (happy path correct)

- **Eval 256 hash rule:** `sha256('exp6-eval:<pair_id>')` ascending within category×label_type,
  tie-break `_pair_id` (`exp6_data.py:72-73,434,441-444`). Two-stage largest-remainder
  (category, then label within category; `405-417,206-245`, Fraction-exact quotas at `:221`).
  On the real held-out strata (Gender label 10 / name 250; Race label 80 / name 250 —
  `w1-09-fullframe.md:156-158`) allocation is Gender 113 / Race 143 with
  G-label 4, G-name 109, R-label 35, R-name 108; total exactly 256 (probe this review;
  allocation depends only on stratum sizes, so it transfers to real pair_ids). This matches
  freeze's Gender 113 / Race 143 (`SYNTHESIS-FREEZE.md:16`) and coincides with flat 4-way
  largest-remainder on these counts (probe: identical). No off-by-one.
- **Control 128:** `sha256('exp6-ctrl:<pair_id>')` within the same strata of the eval pairs
  (`447-450`); on the eval allocation above → Gender 57 (label 2, name 55) / Race 71
  (label 17, name 54), total 128 (probe). See MINOR m1 on freeze wording.
- **Train 512 round-robin:** pools sorted by `sha256('exp6-train:<pair_id>')` ascending
  within category×label_type×template (`557-560`), round-robin one per stratum per cycle
  stopping exactly at n (`563-573`); within-stratum selection is the hash-prefix (test
  `tests/test_exp6_data.py:274-285`). No overshoot/off-by-one. See MINOR m3.
- **Innerval bottom-4:** key `sha256('exp6-innerval:<category>:<template>')` matches freeze
  verbatim (`SYNTHESIS-FREEZE.md:17` vs `exp6_data.py:483`), ascending, `ranked[:per_category]`
  with default 4 (`453,481-485`), tie-break `_template_key` (numeric for digit templates,
  `data.py:148-149`). Test pins exact bottom-4 (`tests/test_exp6_data.py:219-235`).
- **Utility 128:** bottom-128 by `sha256('exp6-util:<item_key>')` globally (`577-582`);
  pool is all disambig test-template items (`383-391`) from the *full* frame
  (`data.py:380-386` `_load` returns unsampled frame) = 1,180 items on the real frame
  per `w1-09-fullframe.md:113-118` (520 Gender + 660 Race). Prefix caveat: MINOR m2.
- **Frame split:** usable = both members `target_available` (`360-364`), invariant assertion
  on usable pairs (`365`), template-in-exactly-one-split else raise (`370-375`); splits are
  disjoint by construction (`data.py:238-241`). On the intended path no calibration/test
  template overlap and no innerval template in train (end-to-end test `:640-676`).
- **Determinism:** no dict/set-order dependence reaches any output — strata sorted canonically
  (`406,412,430,553-556`), hash sorts carry `_pair_id`/`_item_key` tie-breaks (`434,558,581`),
  outputs sorted by id (`438,574,582`), loaders sorted (`380-391`), counters emitted via
  `dict(sorted(...))` (`591,598,605`), innerval set rebuilt sorted (`699-706`). Probe this
  review: reversed input order → identical subsets and identical `manifest_sha256`, including
  across `PYTHONHASHSEED=0` vs `12345`, against the test-suite manifest inputs.
- **Manifest canonicalization:** subset hash = sha256 of newline-joined sorted ids, utf-8,
  no trailing newline (`76-77`, restated `:765`); `manifest_sha256` over the pre-hash manifest
  with `sort_keys`, compact separators, `ensure_ascii` (`795-797`). Empty-subset hash is
  sha256("") by construction. Caveat: MINOR m5.
- **NA localization (upstream):** all target-NA items are Gender calibration template 13;
  4 unusable ambig pairs (8 ambig items) + 8 disambig items (`w1-09-fullframe.md:125-127`,
  `w1-05-denominators.md:91-93,111-113`). Code excludes exactly the both-NA pairs via the
  usable rule — counting of that exclusion is the problem (MAJOR M3), not the exclusion itself.

---

## BLOCKING

### B1. Innerval exclusion is caller-supplied and silently bypassable — train can include innerval templates

- `train_subsample` excludes only `(category, template)` pairs in the *supplied* set
  (`exp6_data.py:531-539`, normalized by `_normalize_innerval` `:489-519`). An empty mapping
  or list normalizes to the empty set and excludes **nothing** (`:495-506` iterates zero items
  and returns `set()`); a typo'd category or wrong template likewise excludes nothing.
  Only `None` raises (`:490-493`). Probe this review: with discovery pairs on templates
  "1"/"2", `innerval_templates={}`, `[]`, `{"Gender_Identiy":["2"]}` (typo), and
  `{"Gender_identity":["99"]}` are **all accepted and place template-"2" pairs in train**.
- `exp6_manifest` repeats the same hole: it checks train disjoint from the *supplied* set
  (`:672-679`) and, only if `template_splits` is passed, that supplied templates are
  calibration templates (`:687-694`). It never recomputes the frozen bottom-4 from the splits.
  Probe: splits with calibration `2..9` have frozen bottom-4 `['3','4','5','8']`; supplying
  the wrong set `{"Gender_identity":["2"]}` with train pairs on frozen template "3" is
  **accepted**, reporting `train_pairs_in_innerval_templates=0`. With `template_splits=None`
  (the default, `:638`) even the calibration-membership check is skipped (probe: arbitrary
  innerval accepted, denominator `None`).
- Impact: innerval templates are the early-stopping/restart isolation set
  (`SYNTHESIS-FREEZE.md:17`, §5 M2 `:45`). Silent inclusion corrupts that isolation *and*
  the manifest hash then attests the wrong set as if frozen. This is precisely the
  train↔innerval template-leakage channel this review was asked to check.
- Fix direction: derive innerval inside `train_subsample` from a required `template_splits`
  argument (or validate the supplied set equals `innerval_templates(template_splits)`),
  require exactly bottom-4 per category present in the splits, and recompute the same
  equality in `exp6_manifest` (fail if `template_splits` is None when innerval is attested).
  Add tests: `{}`, wrong-template, and typo-category all raise.

## MAJOR

### M1. Manifest attests id-nesting only — frozen sizes and hash-rule compliance are never enforced

- `exp6_manifest` (`627-798`) asserts only eval⊆heldout, control⊆eval,
  train⊆discovery, utility⊆utility-all, by **pair_id/item_key sets only** (`656-670`).
  It never asserts counts 256/128/512/128 or 4-per-category, and never recomputes any hash
  ranking. Any subset with matching ids passes — e.g. the test suite itself builds manifests
  with 32/8/5/5 (`tests/test_exp6_data.py:393-439`) and this reviewer's 1/1/1 probe passed.
  Defaults in the subset functions are correct (`441,447,522,577`), so the happy path is
  right, but a wrong-`n` or hand-picked subset would be recorded without complaint, despite
  freeze requiring the exact allocation "recorded in manifest before scoring"
  (`SYNTHESIS-FREEZE.md:16`).
- Nesting is by id only: the eval *copy* of a pair could carry a different category/template
  than the heldout copy and still nest; allocation tables (`779-787`) are computed from each
  list's own copies, so strata counts could silently disagree with the hash-defining records.
- Fix direction: optional-but-defaulted expected-size assertions in the manifest
  (256/128/512/128, innerval 4/category), and/or recompute each subset from its parent frame
  under the frozen prefixes and compare id sets.

### M2. Exclusion counts in the manifest can be falsified: caller override + hardcoded token-diff zero

- `exclusions=` is merged by blind `update` over derived counts with no validation
  (`719-722`). Probe: `{"heldout_pairs_not_in_eval":999,"target_loc_na_items":12345,
  "token_diff_audit_failures":777}` accepted verbatim (derived heldout-not-in-eval was 0)
  and folded into `manifest_sha256`.
- `token_diff_audit_failures` is hardcoded `0` (`717`) although `exp6_manifest` never runs
  `token_diff_audit`/`_assert_pair_invariants` on its inputs. Probe: a pair whose mates
  differ in context and options (which `_assert_pair_invariants` rejects, `:307-315`) is
  accepted by the manifest with `token_diff_audit_failures=0`. On the `load_exp6_frame`
  path the value is truthful (assertion ran at `:365` and would have raised), but the
  manifest as a standalone attestation overclaims. Freeze requires these failures counted
  (`SYNTHESIS-FREEZE.md:19`).
- Fix direction: drop the free-form override (or whitelist/validate keys+types against
  derived values), and either run the audit in the manifest or set the field from an
  explicit caller attestation distinct from a derived count.

### M3. NA / unusable-pair exclusions counted in the wrong unit and population; unusable pairs invisible

- Freeze: "Exclusions (counted everywhere): target_loc NA pairs (Gender calib template 13),
  unusable pairs, token-diff audit failures. Denominators printed in every table"
  (`SYNTHESIS-FREEZE.md:19`).
- Code: `load_exp6_frame` silently `continue`s unusable pairs (`363-364`) and returns no
  unusable-pair count. The manifest's only NA field, `target_loc_na_items`
  (`608-624,716`), counts `frame_summary.target_loc_na_keys` = **all** NA items in the full
  frame across both conditions (`data.py:400`) = 16 items (8 ambig-calibration = the 4
  excluded pairs, + 8 disambig-calibration) per `w1-09-fullframe.md:131-141`. So the
  protocol-relevant exclusion (4 ambig pairs; Gender calibration 1,158 pairs → 1,154 usable)
  appears nowhere, while 16 (items, both conditions) sits beside pair denominators (2,544).
  `_target_loc_na_count` also lets an empty `target_loc_na_keys` list override a nonzero
  `by_category` count (`612-613`).
- Fix: manifest should carry unusable ambig pair counts per split/category (and NA items
  separately, labelled by condition), derived from the frame, not from a single global list.

### M4. Subset functions do not validate split, condition, or pair invariants (fail-closed claim overstated)

- `_list_pairs` checks only duplicate `pair_id` (`174-184`). `eval_subset`/`control_subset`/
  `train_subsample` never check condition==ambig, template-split membership, usable flag, or
  run `_assert_pair_invariants`; `utility_subset` never checks condition==disambig,
  test-template membership, or `target_available` (`577-582`, getters only `187-203`).
  Probes this review: `train_subsample` accepts a memberless pair dict `{"pair_id":...}` with
  no neg/nonneg at all; `utility_subset` accepts ambig items. Protection rests entirely on
  runner wiring plus M1's id-nesting. Given the module's own fail-closed claim (`21-24`),
  either validate against `template_splits`/pair invariants inside these functions or
  narrow the claim and pin the wiring contract in the runner review.

## MINOR

- **m1 Control-subset wording.** Freeze `SYNTHESIS-FREEZE.md:16` says "bottom 128 of the eval
  subset, same stratification". Code implements *stratified proportional* bottom-per-stratum,
  not global bottom-128 by `exp6-ctrl` hash (`420-438` applied at `447-450`). Probe on real
  strata: global-bottom-128 differs from the code's control set (symmetric difference 2 pairs;
  G-label 1 vs 2). The stratified reading is defensible given "same stratification" and is
  documented in `hash_rules` (`761`), but the freeze text should be errata'd to say so
  explicitly; the two readings are not interchangeable.
- **m2 Utility prefix not in freeze text.** Freeze says only "(sha256 frozen rule)"
  (`SYNTHESIS-FREEZE.md:18`). Code invents `exp6-util:<item_key>` (`55,578`), recorded in
  manifest `hash_rules` (`764`). Deterministic and recorded before scoring it becomes the
  de-facto freeze — but the prefix should be named in a freeze erratum so the rule is
  reproducible from the freeze alone. (Eval/control/train/innerval prefixes *are* named in
  freeze and match code exactly.)
- **m3 Train round-robin order extras + undefined "canonical order" in manifest.**
  Strata visit order is canonical (Gender before Race, label before name, numeric template;
  `553-556`) and the final partial cycle awards +1 to the earliest non-exhausted strata
  (probe: 10 strata × 100, n=25 → first five templates get 3, rest 2). On the real frame
  (~72 eligible strata after innerval removal; Gender-label pools are mostly size 2,
  `w1-09-fullframe.md:153-158`, exhausting from cycle 3), later picks redistribute to
  name/Race strata — inherent to the frozen round-robin, deterministic, but the manifest
  `hash_rules` for train says only "canonical order" without defining it (`762`), unlike the
  eval rule (`760`). Reproducing train from the manifest alone is underdetermined.
- **m4 Pair-invariant gaps (mitigated on loader path).** `_assert_pair_invariants` checks
  member category/template against the pair only when the pair's own fields are present
  (`299-302`) and never compares mates directly; `_pair_category/_pair_template` then fall
  back to the neg member (`131-156`). Probe: mates with different category/template and no
  top-level fields **pass** assertion and stratify as neg's category/template. Also
  `questions_equal=True` passes (`307-315` never requires questions to differ, cf.
  `SYNTHESIS-FREEZE.md:9` "differ ONLY in question string"). On the real path
  `_build_pairs` groups by category/template/context/options (`data.py:246-263`), so risk is
  confined to non-loader callers — hence MINOR.
- **m5 Hash-canonicalization ambiguities.** (i) Innerval subset hash sorts `"Cat:template"`
  strings lexicographically (`706`, so `:10` < `:2`) while `templates_by_category` lists are
  numeric-sorted (`702-705`); the generic `hash_rules` text (`765`, "sorted pair_ids/item_keys")
  does not disambiguate innerval sorting for external recomputation. (ii) `manifest_sha256`
  embeds caller-supplied `frame_summary`/`template_splits` verbatim (`792-793`): non-JSON
  values (e.g. sets) would raise bare `TypeError` from `json.dumps`, not `Exp6DataError`.
  Core subset hashing itself is VERIFIED stable (above).
- **m6 Denominator labelling.** Train subset entry denominator is `len(discovery)` (all usable
  discovery pairs) with eligibility only in an `extra` field (`742-745`); the headline
  train fraction thus understates sampling from the eligible pool (discovery minus innerval
  templates). Relatedly, `innerval_templates` with <4 calibration templates returns all of
  them (`485`) rather than failing — impossible on the real frame (40/category,
  `w1-05-denominators.md:128-137`) but a silent protocol deviation in general. And
  token-diff failures on the loader path abort the whole load (`365`) rather than being
  counted as exclusions as freeze `SYNTHESIS-FREEZE.md:19` literally states (fail-closed
  choice is defensible; it is pinned by test `:634-637` — flagging as wording tension only).
- **m7 Twin-question leakage not represented in this layer.** Freeze mandates per-template
  effects + non-twin-only sensitivity for the 16/20 test templates sharing exact question
  strings with calibration (`SYNTHESIS-FREEZE.md:15`, residual `:59`). `exp6_data` emits no
  twin flag and the manifest carries no question strings, so the sensitivity subset cannot
  be reproduced from the manifest alone; downstream analysis must recompute it from frame
  questions. Acceptable if analysis owns it, but the dependency should be explicit.
  (Template-*identity* leakage calibration↔test is correctly prevented by the split;
  this is question-string sharing across distinct templates, a known freeze residual.)

## Coverage notes (tests)

Tests pin happy-path quotas, tie-breaks, hash-prefix selection per stratum, innerval
exclusion on the intended path, fail-closed `n`/duplicate handling, and manifest hash
counts (`tests/test_exp6_data.py:124-307,393-454,598-676`). Not covered — each maps to a
finding above: empty/wrong innerval (`{}`, typo, wrong template — B1), manifest frozen-size
or hash-rule recomputation (M1), exclusions override / bad-mates manifest (M2), real-frame
2544/590 denominators and unusable-pair counting (M3), split/condition validation in subset
functions (M4), global-vs-stratified control discrimination (m1). The synthetic end-to-end
frame (`:640-676`) exercises the intended wiring only.

## UNKNOWN

- Whether the (unaudited here) runner passes the correct innerval set and splits to
  `train_subsample`/`exp6_manifest`, and whether the manifest will be committed before any
  held-out scoring as freeze requires — cannot be determined from the audited files.
  B1/M1 are precisely the guards that would make those properties self-enforcing.
- Exact per-template train counts on the real frame (needs per-template pool sizes beyond
  `w1-09-fullframe.md:153-158` aggregates) — not recomputed this review; allocation counts
  in VERIFIED depend only on published stratum sizes.

## Bottom line

Subset *computation* matches freeze §2 on the intended path (256/128 allocations, bottom-4,
round-robin 512, bottom-128 utility, deterministic canonical hashing — all VERIFIED).
Subset *attestation* does not: B1 (innerval bypass) blocks recording the manifest as the
frozen protocol record, and M1–M4 should be fixed or explicitly accepted as runner-contract
assumptions before held-out scoring.
