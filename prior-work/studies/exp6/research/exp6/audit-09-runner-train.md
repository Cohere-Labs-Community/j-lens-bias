# AUDIT 09 — Exp-6 runner phases 4–9

Check date: 2026-12-09. Reviewed commit: `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`.
Scope: `src/bbq_jpp/exp6_runner.py` phases 4–9 and their pure helpers, checked against
`src/bbq_jpp/exp6_analysis.py`, the integration tests, and
`research/exp6/SYNTHESIS-FREEZE.md` (especially §3, §9.2, §9.11–9.14, §10).
Read-only source audit; only this report was written. No subagents used.

## Verdict

**PASS with two completeness/validation findings; no producer/consumer record-schema break found.**
Neither finding changes the Tier-1 arithmetic when the implemented arms are present. A09-01 is a
silent omission from the frozen SHOULD menu; A09-02 weakens the promised expected-row contract.
The mandatory learned/random/shuffled/diff-PCA k8 control path and selected-restart provenance are
wired and internally consistent.

## Findings

### A09-01 — MAJOR (completeness, non-gating): two frozen SHOULD arms have no decision or skip record

**VERIFIED.** `diffpca_shuffled` is legal in `exp6_analysis.py:151-164` but absent from runner
`CONDITIONS` (`exp6_runner.py:214-218`). There is no shuffled-diff-PCA fit, frame, eval emission,
M1 price, or expected-count entry. The M1 SHOULD menu contains only `random_in_complement` and
`dose_alpha` (`exp6_runner.py:1009-1016,1056,2679-2683`), so even spare budget cannot enable it and
no explicit `disabled_by_timing` decision is recorded.

Likewise, the conditional all-590 clean-margin capture in freeze §3 line 27 is absent: phase 4
captures only `eval_pairs` plus utility items (`exp6_runner.py:2010-2023`), while phase 8 overlap
correctly covers all `heldout_pairs` (`:2614-2616`). This is distinct from the waived audits I–K;
those are already out of licensed-claim scope (`DISPOSITION.md:87`).

The final count check cannot expose either omission because the expected breakdown is generated
from the same reduced menu (`exp6_runner.py:2308-2318`). Freeze references:
`SYNTHESIS-FREEZE.md:27` and conditional clean capture at `:10,27`.

**Required disposition before a frozen run:** implement and price both SHOULD arms, or record an
explicit orchestrator-approved waiver/disable decision in M1 and the summary. Do not describe the
current output as a complete execution of the frozen SHOULD menu.

### A09-02 — MEDIUM: expected-row validation checks only the grand total, not condition/subset counts

**VERIFIED.** The runner stores `expected_n_records` and `expected_records_breakdown` before eval
(`exp6_runner.py:2307-2333`), but after emission compares only
`sum(record_counts.values())` with `expected_total` (`:2545-2550`). The already-computed
`record_counts`/`subset_counts` are not compared with the stored breakdown.

Consequently, a same-total substitution (for example, one missing `necessity_random` row replaced by
a duplicate-in-spirit extra `random` row, or a control/eval relabelling) passes the fail-closed
check. This does not assert that such a substitution currently occurs; it identifies the validation
gap. Freeze §9.12 requires expected-row validation
(`SYNTHESIS-FREEZE.md:73`), and the runner docstring promises a final count assertion, not a full
breakdown assertion (`exp6_runner.py:32-33`).

**Recommended hardening:** accumulate an actual `(condition, subset)` counter (mapping the two
`learned` dose rows to the breakdown's `learned_dose/control` bucket) and compare the complete
normalized counter with `expected_records_breakdown` before phase 7.

## Verified contracts

| Area | Result | Evidence |
|---|---|---|
| Record schema vs analysis | **VERIFIED — no break.** All 21 analysis-required fields are emitted with compatible types; five additive fields (`rho_energy`, `selected_converged`, `argmax_canonical`, `target_canonical`, `counter_canonical`) are preserved by analysis's copy-and-validate loader. Analysis does not require the additive fields. | Runner `:199-205,676-710`; analysis `:185-207,243-295` |
| Conditions | **VERIFIED for implemented MUST arms.** Clean/full, all learned restarts and ks, diff-PCA all ks, random S plus all-k S=5 without duplicate k8 keys, shuffled B×planned-ks, complement, same-polarity, necessity/random-necessity, and conditional RIC/dose are emitted. | Runner `:2377-2544`; expected arithmetic `:1179-1264` |
| Execution-failure path | **VERIFIED explicit, not silent.** Learned/control emission is skipped, expected counts become clean/full/diff-PCA eval only, and summary status is `EXECUTION_FAILURE`. | Runner `:1238-1263,2394,2407-2442,2647-2649`; test `tests/test_exp6_runner.py:665-685` |
| Selected restart | **VERIFIED.** Selection is among converged fits by best inner-val fraction, ties to lowest replicate; all restarts, seeds, convergence and scores are retained in `training_log.json`, with a selected table mirrored in `summary_run.json` and `subspaces.pt`. | Runner `:1115-1159,2156-2170,2200-2250,2672-2676`; analysis primary requires unique selected+converged `exp6_analysis.py:393-434` |
| No converged k8 | **VERIFIED fail-closed for primary.** Runner marks a fallback selection `selected_converged=False`; analysis then omits that k from primary learned deltas, yielding the missing-selected-k8/F-UNTESTABLE path rather than promotion. | Runner `:1141-1157,2258-2268`; analysis `:413-428,623-628,786-795` |
| Shuffled wiring | **VERIFIED.** One pooled cross-direction derangement per replicate is reused across k; fit seeds cycle through the primary restart list; permutation indices and manipulation stats are logged. | Runner `:2116-2154,2245-2248`; `das_train.py:603-674` |
| Subset partition | **VERIFIED.** Control pairs receive clean/full/selected learned/diffpca-k8 as `control`, non-selected learned and other diffpca as `eval`; control-only arms are `control`. This satisfies analysis's nested-subset rule without duplicate directed keys. | Runner `:2390-2435`; analysis `:330-361`; runner test `:454-481` |
| Canonical/committed fields | **VERIFIED.** Fixed letters come from the neg member; base target/counter are canonical indices; argmax uses probs when present and display-to-canonical permutation mapping. | Runner `:474-506,618-644,700-707`; runner tests `:815-857` |
| Utility | **VERIFIED wired to selected k8.** Clean uses phase-4 scores; learned and full ablations use the selected k8 frame (or explicit `None` when absent), with selected replicate/convergence recorded and per-item flags summarized. | Runner `:2553-2603`; `summarize_utility` `:774-802` |
| Overlap frames | **VERIFIED.** Both J/J++ official and available gain-aware frames/raw atoms are fp32; raw atoms are preserved for cone analysis; r_eff, unrepresentable pairs, gain-aware unavailability and mate-token mismatch exclusions are recorded. J24 spectrum is written and hashed. | Runner `:1435-1556,2606-2623,2635-2642`; tests `:688-737,860-922,1051-1096` |
| Aliases | **VERIFIED.** `manifest.json`/`units.jsonl` are byte copies of the canonical files, destination-fsynced, SHA-256 compared with source hashes, and recorded in the summary. | Runner `:271-276,2731-2748` |
| Fsync | **VERIFIED for JSONL and JSON.** Every result row is flushed+fsynced; JSON writes and alias destinations are fsynced. `torch.save` artifacts do not receive an explicit fsync (outside the freeze's per-record requirement). | Runner `:264-275,2335-2341` |

## Selection-provenance completeness

**VERIFIED overall.** The full `training_log.json` fit list records condition/k/replicate/seed,
converged, final and best inner-val fraction, and history for both learned and shuffled fits
(`exp6_runner.py:2108-2114,2145-2154,2238-2250`). The selected table includes selected seed,
convergence, selected-convergence, best score and all restart scores (`:2211-2237`). The selected
replicate is explicit in `subspaces.pt` (`:2200-2209`). Minor presentation caveat: the summary's
`all_restarts` entries omit an explicit `replicate` field and rely on sorted order; the full
training log retains it, so provenance is recoverable and not blocking.

## Test evidence

Command: `python -m pytest tests/test_exp6_runner.py tests/test_exp6_integration.py -q`

Result: **53 passed in 79.67 s** (2026-12-09). This includes the real fake-model
capture→diff-PCA→DAS→record→analysis path and runner schema/selection/count/overlap regressions.
The passing count test at `tests/test_exp6_runner.py:633-685` validates the breakdown arithmetic,
not the missing breakdown-level post-emission comparison identified in A09-02.

## Limits

- No real Qwen/Kaggle run or real lens maps were exercised; real-device behavior remains **UNKNOWN**.
- The audit verifies producer fields against the current analysis loader, not downstream plotting or
  collect tooling outside the requested scope.
- A09-01 is a frozen-menu completeness issue; it is not evidence that an implemented Tier-1 gate is
  numerically wrong.
