# M50-06 — AUDIT lens 6: twin computation + TW gate/cap

**Check date:** 2026-12-09 **Role:** read-only audit subagent; no subagents spawned; no repo files edited (temp probes only).
**Scope:** `exp6_data.pair_twin` / `calibration_question_strings` (+ live F7 manifest recompute in the
uncommitted working tree), TW gate/cap in `exp6_analysis`, runner propagation, p1-twin-feasibility cross-check.

Labels: **VERIFIED** = executed/read directly this audit; **INFERRED** = derived judgement; **UNKNOWN** = needs a run.

> **Tree state warning (VERIFIED):** the working tree was being edited concurrently all audit (F7 + others).
> `exp6_analysis.py` changed hash at least twice mid-audit (a probe window returned Tier-1-empty results
> until the edit settled; identical probes then reproduced exactly). Line cites are as of the final grep
> (2026-12-09 ~21:03 +05:30). SHA-256 then: `exp6_data.py` `268CB6C8…031F`, `exp6_analysis.py` `B5AD79D0…D037D`,
> `exp6_runner.py` `C1649A6E…0712B`. Re-verify lines/hashes if F7 lands before relying on individual cites.
> The TW block itself was re-read after the last observed change and is semantically as cited below.

## 0. Verdict: DONE_WITH_CONCERNS

Core computation and TW cap logic match freeze v1.1 §9.7 as amended in code. One MEDIUM binding gap
(records' `twin` booleans are never reconciled with the manifest downstream) and several LOW/latent
items. No evidence the 26 twin-free control count or the either-member rule is wrong.

| # | Finding | Sev | Label |
|---|---|---|---|
| F1 | Analysis/collect never cross-check record `twin` vs manifest canonical flags; TW consumes runner booleans on trust | MEDIUM | VERIFIED (grep: no `twin` in `scripts/collect_analyze_exp6.py`; analysis validates only per-pair internal consistency of the bool) |
| F2 | Top-level `pair["question"]` is a third match source beyond the two members — diverges from the "either member" docstring/freeze wording; inactive on the real frame | LOW | VERIFIED (probe + frame scan: 0/3,134 pairs carry a top-level question) |
| F3 | Empty/missing/non-str member questions are silently skipped → `pair_twin=False`; calibration elements not type-checked. Fail-open for malformed pairs | LOW | VERIFIED (probes) |
| F4 | Manifest silently *overrides* divergent child-copy questions with the canonical parent instead of rejecting them; `canonical_by_id.get(pid, p)` fallback would mask a missing parent if subset assertions were ever reordered | LOW | VERIFIED (code + F7 test) |
| F5 | Cap requires both categories but only ≥1 pair in the thinner one (23+1 uncaps); TW is pooled-only — a per-category twin-free failure is masked by the pooled ratio | INFO/fragility | VERIFIED (probe A; `_pooled` equal-category means) |
| F6 | Capped-but-point-failing TW appears in `failed_gates` while verdict is SUPPORT (`pass=False`, `blocking_pass=True`) — consumers reading `pass`/`failed_gates` alone will misread | INFO | VERIFIED (probe B) |
| F7 | Manifest stores no question strings and no matched-side provenance; erratum-v1.2 normalized/Q+O sensitivities cannot be recomputed from the manifest alone (frame needed). Discovery/train twin counts are tautologically all-twin | INFO | VERIFIED (manifest schema read) |

## 1. Twin computation — exact-string either-member rule

**VERIFIED** (`src/bbq_jpp/exp6_data.py:315-352`):

- `_pair_question_strings` collects the `neg` and `nonneg` member `question` strings (+ top-level, see F2),
  keeping only non-empty strings.
- `calibration_question_strings` (L333-338) unions those over **all discovery pairs** (2,544 — incl.
  innerval pairs, not just the 512 train pairs; matches p2-twin-definition §3 recommendation).
- `pair_twin` (L346-352) = `any(q in calib_set)` over the pair's strings: raw set membership, **no
  normalization** (probe: trailing-space variant → False; case variant → False), **either member suffices**
  (probe: neg-only → True, nonneg-only → True). `calib_questions` as str/bytes/Mapping/None is rejected.

Caveats:

- **F2 (top-level):** a pair whose *neither* member matches but whose top-level `question` matches a
  calibration string returns True (probe VERIFIED). Docstrings at L316-317 disclose this ("plus a possible
  top-level `question`"), but `pair_twin`'s own docstring and the manifest `hash_rules.twin` string
  (L1199) say "either member". Symmetric on both sides (calibration also harvests top-level). On the pinned
  frame it is dead code: recompute scan found **0** pairs with a top-level question and **0** pairs missing
  a member question (VERIFIED this audit). Recommendation: drop the top-level source or assert its absence.
- **F3 (fail-open):** `pair_twin({}, calib)` → False, empty strings → False, no error (probes VERIFIED).
  p2 §3.2 recommends empty/missing be an audit failure. In the runner path pairs come from
  `load_exp6_frame`+`_assert_pair_invariants`, so real-frame impact is nil; the public helper itself is lax.
- Discovery pairs are twin-by-construction against their own union set; `twin.counts.discovery_pairs` /
  `train_pairs` will read all-twin. Not a bug, but those two counts carry no information (F7).

## 2. Manifest recompute (F7 in flight, uncommitted working tree)

HEAD (`git diff`) computed twin flags from the *child copies as supplied*; the working tree now
(**VERIFIED** `exp6_data.py:1082-1216`):

- Recomputes `calib_questions` from `discovery` (L1087) and evaluates every subset flag against the
  **canonical parent** (`heldout_by_id` for eval/control, `discovery_by_id` for train; L1171-1178,
  counts L1213-1215). `twin.pairs` (L1205-1209) covers discovery+heldout parents directly.
- Adds split-membership attestation (`_assert_split_membership`, L908/924-925): discovery templates ⊆
  calibration side, heldout ⊆ test side of the supplied `template_splits` — closes the audit-03 forged-parent repro.
- Freezes `innerval_templates(per_category=4)` exactly (L539) — non-4 raises.
- Records `calibration_question_count` + sorted-sha256 of the calibration set (L1203-1204) — provenance anchor.

F7 tests exist and pass this audit (**VERIFIED**, 4 passed):
`test_manifest_twin_flags_recomputed_from_canonical_parents` (test_exp6_data.py:905-938),
`test_manifest_rejects_discovery_pair_on_test_template` (:881), `test_manifest_rejects_heldout_pair_on_calibration_template` (:893),
`test_manifest_twin_flag_counts_and_pair_twin_helper` (:527).

Residuals:

- **F4:** divergent child questions are now *ignored*, not rejected — `_assert_same_strata` compares only
  (category, label_type, template), never questions/context/options. The manifest attests the canonical
  flag correctly, but a tampered child copy passes attestation silently. Fail-closed would raise on
  child≠parent question strings. (Pattern matches the F7 test's intent; flag as residual, not blocker.)
- `template_splits` itself is trusted input to `exp6_manifest` (membership + innerval recompute are
  relative to it). In the runner path splits come from `load_exp6_frame` → `data._load` (repo hash rule),
  so end-to-end provenance holds; the manifest function alone cannot detect wholesale-forged splits. **INFERRED** acceptable, worth one doc line.
- **F7:** no per-pair matched side (neg/nonneg/both), matched calibration pair/template, or the strings
  themselves — only booleans + the calib-set sha. Post-run normalized / question+options sensitivities
  (freeze erratum v1.2, p2 §5) must recompute from the frame, not the manifest.

## 3. Runner propagation and downstream binding

- Runner builds the map once from the same objects it hands the manifest:
  `calib_questions = calibration_question_strings(discovery_pairs)`,
  `twin_by_pair_id = {pair_id: pair_twin(p, calib_questions) for p in eval_pairs}`
  (`exp6_runner.py:1716-1719` as first read; map cite L1718 at final grep), then stamps every emitted
  record via `bool(twin_by_pair_id.get(pair_id, False))` (L2425 final grep; loop is over `eval_pairs`,
  so the `False` default is unreachable in current wiring — latent fail-open only).
- **F1 (MEDIUM):** nothing downstream reconciles those record booleans with the manifest's canonical
  recompute. `scripts/collect_analyze_exp6.py` contains no `twin` handling at all (grep VERIFIED
  post-restart), and `exp6_analysis` trusts the record bool after internal-consistency validation
  (per-pair metadata conflict check). The binding today is purely procedural: one `run_exp6` invocation
  writes records and manifest from identical in-memory objects. Any future path that emits records from a
  different pair source (or a stale map) would silently corrupt TW while the manifest still attests
  correctly. Recommended fix: assert record twins ⊆ manifest `twin.pairs`/`pair_entries` at collect time
  (fail closed), or have analysis accept an optional manifest-twin map and compare.

## 4. TW gate / cap logic (`exp6_analysis`)

**VERIFIED** (constants L175-176 `TWIN_TAU=0.50`, `TWIN_MIN_TWINFREE=24`; gate L1920-1934 at final grep):

- Denominator: twin-free ∩ **Tier-1** (control complete-case: clean-gap≠0, full, learned-8-selected,
  random-8, shuffled-8, diffpca-8 all present) — *not* the frozen control-128. This is the p1 caveat
  made structural: Tier-1 erosion directly shrinks `n_twin_free`.
- Point estimate: equal-category pooled ratio-of-means on the twin-free subset
  (`_pooled` full and learned-8, `_ratio` → None if twin-free full ≤ 0). `tw_pass ⇔ f ≥ 0.50`. No CI (freeze: point gate). Uncapped + `f=None` fails closed (blocks SUPPORT).
- **Cap:** `twin_capped = (n_twin_free < 24) or (not twin_free_both_cats)` where both-cats = both official
  names present (`_both_categories_present` = required ⊆ present; categories already restricted to the
  official two at record validation). This is stricter than the freeze literal (≥24 only) — documented
  L84-87 and correct per rv2-P12/rv6.
- **Blocking semantics:** capped ⇒ `tw_blocking_pass=True` (SUPPORT allowed), STRONG withheld
  (`strong_components.twin_not_capped` in the STRONG key set), label `SUPPORT-preliminary-twin`.
  Uncapped + point-fail ⇒ SUPPORT blocked; subtype falls through `_failure_subtype` to F-BORDERLINE
  (or an earlier control-match subtype), with `; failed gates: TW` appended when applicable.
  Sensitivity grid reuses `tw_blocking_pass` (extra_gates_pass), consistent.
- **F5 fragility:** no per-category minimum beyond ≥1 — probe A (23 Gender + 1 Race twin-free, f=0.9)
  ⇒ `twin_capped=False` (VERIFIED execution). And pooled-only: one category's twin-free f₈ can be <0.50
  while the pooled f₈ passes. Neither violates the freeze text; both matter for wording, given the real
  twin-free residue is 10 Gender + 16 Race over 4 templates (see §5), so one Tier-1 loss in Race-q24's
  single pair is immaterial, but the *rule* would also uncap a 23+1 split.
- **F6 consumer trap:** probe B (12 twin-free, f=0.2, capped) ⇒ verdict `SUPPORT-preliminary-twin`,
  `TW.pass=False`, `blocking_pass=True`, and **`failed_gates=['TW']`** (VERIFIED execution). Any consumer
  that treats `failed_gates`/`gates.TW.pass` as blocking will misreport. `fully_met`/`meets_threshold`/
  `blocking_pass` fields exist (gate record) but are easy to miss.

Existing tests (pass this audit, `-k twin`: 4 passed in test_exp6_analysis; exact boundary 24 uncapped
in `test_support_strong_large_fixture`, all-twin capped, weak-24 blocks, single-category-24 capped are
covered at test_exp6_analysis.py:398-676). Boundary at 23/25 and the 23+1 composition are **not** covered
(**VERIFIED** by reading; audit-16 already requested boundary parameterization).

## 5. Cross-check vs p1-twin-feasibility (26 twin-free control)

**VERIFIED by independent recompute this audit** (temp script importing current `exp6_data`, pinned cache
`%LOCALAPPDATA%\Temp\opencode\bbq-exp6-lens9\cache`; rerun after restart against post-F7 code — identical):

| Quantity | p1 (§4/§5) | This audit | Match |
|---|---|---|---|
| Discovery / held-out | 2,544 / 590 | 2,544 / 590 | ✓ |
| Distinct calibration questions | 118 | 118, sha `c464f1df…5f32dda` | ✓ identical |
| Held-out twin / non-twin | 470 / 120 | 470 / 120 (G 210/50, R 260/70) | ✓ |
| Eval-256 twin / non-twin | 203 / 53 | 203 / 53 (G 92/21, R 111/32); ids sha `075161e4…e881e` | ✓ |
| **Control-128 twin / non-twin** | **102 / 26** | **102 / 26** (G 47/10, R 55/16); ids sha `2ea65bc0…2892`, twin-free ids sha `2668716c…bfd782` | ✓ bit-for-bit |
| Control breakdown both/neg-only/nonneg-only/neither | 82 / 8 / 12 / 26 | 82 / 8 / 12 / 26 | ✓ (either-member matters: 20 pairs twin via one member only) |
| Twin-free templates | G q48×10, R q29×12, q5×3, q24×1 | identical | ✓ |

So: ≥24 holds on the frozen control subset with margin **+2**, both categories present (10/16). What
remains **UNKNOWN** (needs the run, per p1 §8.3): Tier-1 complete-case erosion — losing ≥3 of the 26 to
missing Tier-1 cells caps TW at analysis time even though the frozen subset passes; and whether
twin-free f₈ ≥ 0.50 holds. The analysis-side denominator (`n_twinfree_pairs`, `denominators.n_twin_free_tier1`)
must be reported from the actual run and checked against 24/both-cats before any STRONG wording.

## 6. Bottom line for the parent

1. Accept the twin computation + TW cap code as freeze-conformant (F7 canonical recompute verified + tested).
2. Before STRONG/public wording: (a) close or explicitly accept F1 (manifest↔record twin reconciliation);
   (b) decide F2/F3 (drop top-level source; fail closed on empty questions) — cheap, do before the run;
   (c) report realised Tier-1 twin-free n + categories + templates alongside any TW claim (F5/F6 wording).
3. Re-run §§1-2 checks once F7 lands/commits — this tree moved under the audit.
