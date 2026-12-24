# AUDIT lens 35 — Eval condition completeness in runner (A09-01 / A09-02)

Check date: 2026-12-09. Labels: VERIFIED = read/executed this session at cited file:line;
INFERRED = consequence of cited lines; UNKNOWN = needs a future code landing or real run.
Read-only source audit; only this file written. No subagents.

## Snapshot / mtime (F6 in flight — volatile)

| Item | Evidence |
|---|---|
| HEAD | `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69` (2026-12-09T19:09:30+05:30), audit-09 reviewed this commit (`research/exp6/audit-09-runner-train.md:3`) |
| `src/bbq_jpp/exp6_runner.py` | **mtime 2026-12-09T15:09:13.761723+00:00, 131,947 B, modified-uncommitted (F6 in flight)** at final snapshot; stable across the resumed check window |
| `src/bbq_jpp/exp6_analysis.py` | mtime 2026-12-09T15:24:02.660453+00:00, 126,800 B, modified-uncommitted during this audit (grew from 126,054 B at 08:29:38Z); `diffpca_shuffled` legal-condition lines re-verified after the change (`exp6_analysis.py:18,163`) |
| `tests/test_exp6_runner.py` | mtime 2026-12-09T15:02:22.190555+00:00, modified-uncommitted |
| Freeze / audit-09 / disposition | `SYNTHESIS-FREEZE.md` mtime 2026-12-09T08:50:35Z; `audit-09-runner-train.md` 14:37:59Z; `DISPOSITION.md` 08:42:50Z |

**VERIFIED:** the uncommitted F6 diff to `exp6_runner.py` at snapshot touches converged-flag
propagation and config freezes (steps/ladders); `git diff` contains no `diffpca_shuffled`,
all-590-clean, or `expected_records_breakdown`-comparison change. **INFERRED:** if F6 lands
further runner edits, this lens must be re-run against the new mtime before any frozen push.

## Verdict

- **A09-01 OPEN — VERIFIED.** Of the five freeze §3 SHOULD items, two are implemented+priced+
  decision-recorded (`random_in_complement`, dose), one is explicitly waived-by-scope
  (audits I–K), and **two are neither implemented nor explicitly disabled**
  (`diffpca_shuffled`, all-590 clean margins): no condition, fit/capture, emission, M1 price,
  `should_arms` key, breakdown key, or waiver row. They are silently absent, and because the
  expected breakdown is generated from the same reduced menu, the final count check cannot
  expose the omission.
- **A09-02 OPEN — VERIFIED (executed).** `expected_records_breakdown` is computed, stored in
  the manifest before eval, and mirrored in the summary — but post-emission validation compares
  only the grand total (`sum(record_counts) == expected_total`). Condition/subset (and dose-alpha)
  mismatches at equal total pass. Executed pure arithmetic confirms a same-total substitution
  satisfies the implemented check while differing from the breakdown.
- **VERIFIED:** all freeze §3 MUST arms are emitted by the runner (subject to the explicit,
  labelled EXECUTION_FAILURE path, freeze §5). Neither finding alters Tier-1 gate arithmetic
  for the implemented arms.

## Freeze §3 inventory vs runner

Freeze text: MUST arms `SYNTHESIS-FREEZE.md:22-26`; SHOULD menu `:27`; M1 SHOULD on/off only
by frozen projection `:44`.

### MUST arms — VERIFIED emitted

| Freeze §3 MUST arm | Runner emission (current lines) |
|---|---|
| Gradient DAS primary, k∈{1,2,4,8,16} × 3 restarts, selected per k (§9.2) | `condition="learned"` loop `:2460` (subset=`control` iff selected on control pair) |
| Diff-PCA S1 sensitivity, all k | `condition="diffpca"` `:2471` (k=8 `control` on control pairs, else `eval`) |
| Clean / full directed records (denominators for every Δ) | `:2434` / `:2441` (Tier-1 subset partition, no duplicate directed keys) |
| Shuffled-label DAS, B ladder, planned ks, control subset | `:2515` (`shuffled_B × shuffled_ks` from M1 plan; missing frame fails closed `:2504-2508` pre-edit numbering) |
| Random Haar, S ladder at k=8 + all-k S=5, deduped k=8 slices | `:2488`, `:2501` (skip k=8 when `s < random_s`) |
| Complement-full (k=8, control) | `:2523`, only when `complement_frame is not None` (built `:2329`-area from selected k8 frame) |
| C1 same-polarity null (k=8, control) | `:2547`, inside `learned8_selected is not None` block |
| Necessity vs random-k necessity ablation (control) | `:2558`, `:2566` |
| Selectivity: unknown-margin (record fields) + utility set (§2/§9.10) | `logp_unknown`/`committed` in `RECORD_FIELDS:202-208`; Phase 7 utility `:2594+` (clean / learned-k8 ablation / full ablation) |
| Overlap frames for ALL 590 held-out pairs (0 forwards) | Phase 8 `build_overlap_frames(tokenizer, heldout_pairs, …)` `:2656` — frames only, **not** clean margins/scores (see SHOULD #5) |

Runner `CONDITIONS` (`exp6_runner.py:217-221`) = the 11 implemented conditions:
clean, full, learned, diffpca, random, shuffled, complement_full, random_in_complement,
same_polarity, necessity, necessity_random. Analysis additionally legalises a 12th,
`diffpca_shuffled` (`exp6_analysis.py:151-164`), which the runner can never emit
(`record_from_scored` validates against runner `CONDITIONS`, `:615-616`).

Caveat (freeze-authorised, not silent): on the M1 EXECUTION_FAILURE path the expensive
control arms are skipped by design (`:2474-2478`), expected counts collapse to
clean/full/diffpca-eval, and summary status is `EXECUTION_FAILURE` (`:2688`) — measured
rates exceeding 5.5 h after fallbacks (freeze `:44`).

### SHOULD arms (freeze `:27`) — disposition per item

| # | SHOULD item | Implemented? | Priced in M1? | Explicit disable/waiver recorded? |
|---|---|---|---|---|
| 1 | C2 random-in-complement | **YES** — `ric_frame` built only if selected-k8 + plan flag (`:2331`-area), emitted `:2533` | YES — `should_random_in_complement = 2·control·1·capture_rate` (`:1007` totals; greedy `:1041-1043`) | YES (implicit-positive) — bool in `plan["should_arms"]`, stored in manifest `m1` and summary `m1 = plan` (`:2693`) |
| 2 | Dose α∈{0.5,2} at k=8 | **YES** — `condition="learned"`, α=0.5/2.0, selected replicate (`:2571-2585`) | YES — `should_dose_h = 2·control·2·capture_rate`; greedy add after RIC | YES — same `should_arms.dose_alpha` bool in manifest/summary `m1` |
| 3 | **Diff-PCA shuffled, B=20 fits, eval@k8** | **NO** | **NO** | **NO — silently absent (A09-01)** |
| 4 | Audits I–K (natural-variance vs Jacobian gain) | NO | NO | **YES, distinct:** `DISPOSITION.md:87` row 19 WAIVED-by-scope (margin-transfer claim only, freeze `:55`); OPEN only if mechanism wording used |
| 5 | **All-590 clean margins** | **NO** | **NO** | **NO — silently absent (A09-01)** |

**Item 3 detail (VERIFIED by grep this session):** `diffpca_shuffled` occurs in `src/` only at
`exp6_analysis.py:18,163` (docstring + legal `CONDITIONS`). It is absent from runner `CONDITIONS`
(`:217-221`), from every `should_arms` dict (`:1039`, `:1070` construct only
`{"random_in_complement", "dose_alpha"}`; `:1085` copies that dict), from `project_plan`
totals keys (`:1002-1008` price only RIC/dose SHOULDs; docstring `:895-897` names the same two),
from `expected_records_breakdown` keys (`:1209-1293`), and from all emission loops.
No `disabled_by_timing`/disable/waiver key exists anywhere in `src/` (grep: only the two
analysis hits above). No `DISPOSITION.md` row waives it (rows 19/25 cover audits I–K and the
B/S/C2 ladders, not this arm). `reports/06-minimal-subspace-curve.md:243` still carries the
placeholder "Diff-PCA shuffled | SHOULD | TBD / not run" — a report TODO, not a run record.

**Item 5 detail (VERIFIED):** Phase 4 captures only `eval_pairs` (256) plus utility items
(`:2040-2052`); the remaining 334 held-out pairs are never captured for clean scores
(corroborated `research/exp6/x2-runtime.md:72-74`). `project_plan` capture pricing counts
`2·eval_pairs` only (no 334-pair term). The expected breakdown's clean buckets
(`clean/eval` + `clean/control`, `:1267,1276`) sum to 512 directed = 256 pairs, so no
all-590 bucket exists. Phase 8 overlap over all 590 (`:2656`) computes lens frames with
0 model forwards — it does not yield clean margins. No waiver row found.

**INFERRED:** spare M1 budget cannot enable items 3 or 5 even in principle — there is no
switch to flip. Any future run manifest/summary produced by this code will likewise carry no
decision record for them (summary `m1` is the plan dict; the keys simply do not exist), so a
reader cannot distinguish "timing-disabled" from "never existed" from the artifacts alone.

## A09-02 — breakdown stored, total-only validated

**VERIFIED (read):**

- `expected_records_breakdown` (`:1209-1293`) enumerates 16 `condition/subset` buckets
  (clean/full/diffpca/learned × eval/control partition, random, shuffled, complement_full,
  same_polarity, necessity, necessity_random, random_in_complement, and `learned_dose/control`
  for the α dose rows, which are emitted as `condition="learned"` α≠1 records).
- Before eval, the manifest stores both `expected_n_records` and the full
  `expected_records_breakdown` (`:2340-2362`, freeze §9.12 `:73`).
- During emission, counters are marginal only: `record_counts[condition]` and
  `subset_counts[subset]` separately (`:2372-2373`); no joint `(condition, subset)` counter.
- After emission, the sole fail-closed check is
  `actual_n_records = sum(record_counts.values()); if actual != expected_total: raise`
  (`:2587-2592`). `expected_breakdown` values are never compared bucket-wise anywhere in the runner.
- The summary mirrors expected breakdown plus marginal `by_condition`/`by_subset` (`:2697-2703`)
  — observable post-hoc by a human, but not asserted.
- Tests pin the arithmetic only: `test_expected_records_breakdown_enumerates_conditions`
  and `test_expected_n_records_from_plan_and_execution_failure_path`
  (`tests/test_exp6_runner.py:719-771`) check bucket values/total, and `:539` asserts emitted
  conditions == runner `CONDITIONS` (tautological for the missing 12th arm). No test builds a
  same-total substitution or asserts a post-emission breakdown comparison.

**VERIFIED (executed, pure arithmetic, `python -B`):** with frozen defaults
(eval 256 / control 128, ks 1,2,4,8,16, restarts 3, S=20, B=10 all-k, both implemented SHOULDs on),
`expected_records_breakdown` sums to **36,096** (= `expected_n_records(plan=…)`; matches
`x2-runtime.md:108`). Mutating that breakdown by −256 `necessity_random/control` / +256
`random/control` (a same-total condition substitution) gives
`same_total_substitution_passes_total_only = True`, `breakdown_equal = False` — i.e. the
implemented check passes where a breakdown check would fail. **INFERRED:** no claim that such a
substitution occurs in the current hard-coded emission loops; the finding is that the promised
fail-closed contract (freeze §9.12 "expected-row validation") would not catch it, and the
self-sealing menu (breakdown built from the same arms the loops emit) means A09-01's omissions
are likewise invisible to it.

**Fix nuance (INFERRED from `:1290-1292` vs `:2580`):** a correct post-emission comparison must
use a joint counter keyed `(condition, subset)` **plus** an α split for learned
(`learned_dose/control` ↔ `condition="learned" ∧ α∈{0.5,2}` vs α=1 selected), else dose rows
double-count into `learned/control`. Compare the normalized counter to
`expected_records_breakdown` (zero-filled) and raise with the differing buckets, before Phase 7.

## Required disposition (unchanged from audit-09, sharpened)

1. **A09-01 — pick one per missing arm, before any frozen run:**
   (a) *Implement + price:* `diffpca_shuffled` (B=20 fits @k8 on eval pairs: fit, `CONDITIONS`,
   emission, `should_dose`-style M1 price, `should_arms` key, breakdown bucket) and all-590 clean
   capture (334 remaining pairs × 2 directed clean forwards; subset semantics for non-eval pairs
   must be frozen — current `eval`/`control` partition has no bucket for them); or
   (b) *Explicitly disable:* add `should_arms` keys (e.g. `diffpca_shuffled: False`,
   `all590_clean: False`) with reason in `project_plan` output so manifest `m1`/summary `m1`
   carry the decision, plus an orchestrator waiver row (`DISPOSITION.md`/`DECISIONS.md`)
   stating the arms are dropped, not timing-deferred. Do not describe output as a complete
   execution of the frozen SHOULD menu until one path lands.
2. **A09-02 —** implement the joint-counter breakdown assertion above; add a regression test
   injecting a same-total substitution and asserting failure.

## Limits

- No Kaggle/real-model run exercised; whether a future manifest would surface anything further
  is **UNKNOWN**. Static emission-loop reading shows the implemented MUST arms produce the
  breakdown marginals; A09-02 is a validation-contract gap, not an observed miscount.
- Snapshot is timestamped above; F6 (runner + analysis, uncommitted) was still in flight.
  Re-audit against the landed mtime is required before push.
