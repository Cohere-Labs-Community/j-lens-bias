# Audit lens 41 — `test_exp6_runner.py` + `test_exp6_integration.py` oracle quality

- **Check date:** 2026-12-09
- **Repository revision:** HEAD `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`, on a **dirty working tree** (19 files modified/added vs HEAD, including both test files, `exp6_runner.py`, `exp6_analysis.py`, `scripts/overlap_analysis.py`). All line citations are to the working tree at check time; another agent was actively editing `exp6_analysis.py` during the first combined run (see Execution evidence).
- **Scope:** `tests/test_exp6_runner.py` (1216 lines), `tests/test_exp6_integration.py` (574 lines), against `src/bbq_jpp/exp6_runner.py` and `src/bbq_jpp/exp6_analysis.py`. Prior baseline: `research/exp6/audit-16-tests.md` (A16-01/02/03/06).
- **Mode:** read-only audit; no subagents; only this report was created.
- **Overall assessment:** F6 (every-condition bool-flag emission) is now genuinely covered at the `evaluate_and_record` boundary in both files and passes. The two larger audit-16 gaps remain open: **zero tests invoke `run_exp6` orchestration (A16-01)**, and the integration flow has **no causal/gate oracle — verdict either-way, gates vacuous (A16-02)**. One runner test is currently red (overlap cone fallback).

## Execution evidence

VERIFIED — run by this audit (`python -m pytest tests/test_exp6_runner.py tests/test_exp6_integration.py -q`):

```text
1 failed, 50 passed, 5 errors in 625.54s
```

- The 5 errors were all fixture-setup errors in `test_exp6_integration.py` at `flow()` line 350 (`analyze_records` raising `NameError: name '_build_pair_table' is not defined` inside `exp6_analysis.py`). **INFERRED:** transient artifact of a concurrent in-tree edit to `exp6_analysis.py` during the 10-minute run, not an integration assertion failure — the symbol exists at `exp6_analysis.py:709` now.
- VERIFIED rerun, integration file alone: **6 passed in 216.82s** (includes the new F6 test).
- VERIFIED rerun of two runner tests (`test_overlap_frames_raw_atoms_drive_cone_end_to_end`, `test_evaluate_and_record_all_conditions_emit_bool_flags`): **1 failed, 1 passed in 29.40s**. The F6 runner test passes; the overlap test fails persistently (finding 41-04).

## Findings

### 41-01 — P1 — `run_exp6` orchestration still has zero coverage (A16-01 OPEN)

**VERIFIED.** `grep run_exp6|load_real_model|load_real_lens_maps tests/` returns no matches. `tests/test_exp6_runner.py:1-7` still declares itself “pure functions only”. `run_exp6` (`src/bbq_jpp/exp6_runner.py:1627-2789`, ~1160 lines, Phases 0–9) is never called by either file; the integration test hand-assembles capture → diff-PCA → `train_das` → `evaluate_and_record` → `analyze_records` itself (`tests/test_exp6_integration.py:271-356`).

Consequently none of this production wiring is exercised by these two files:

- Phase 0 frame/subsets/manifest + token-diff audit + twin flags (`exp6_runner.py:1663-1744`).
- M0 forward G-EQ tier decision and fallback-reason strings (`:1810-1891`), gradient-gate call and Tier-1-already-selected skip section (`:1899-1915`). The helper `_m0_grad_gate` is unit-tested with a monkeypatched `grad_equivalence_check` (`tests/test_exp6_runner.py:1039-1091`), but a prod caller that stopped invoking it would stay green.
- Tier-2 rerun / Tier-1 step probes (`:1919-1992`), M1 `project_plan` call (`:2000-2032`).
- Learned/shuffled training loops and selected-restart marking (`:2132-2211`). Helpers `select_restart`/`shuffled_fit_seed` are tested purely (`tests/test_exp6_runner.py:672-716`), and the shuffled 3-tuple unpack is tested by *copying* the runner pattern into the test body (`:832-898`), not by calling the runner block — drift in the real block escapes.
- The 13 `_emit_eval` call sites (`:2426-2580`): subset partition (`tier1_subset`, `:2424`; selected-learned `:2456`; diff-PCA-k8 `:2466`), execution-failure `continue` (`:2471-2475`), conditional arms (complement `:2513`, random-in-complement `:2523`, same-polarity donor `:2534-2545`, necessity mean `:2548-2564`, dose `:2569-2580`), and the actual-vs-expected count enforcement (`:2581-2586`). `expected_records_breakdown` is unit-tested (`tests/test_exp6_runner.py:719-771`), but nothing checks that the emitted rows actually match it.
- Phase 7 utility (`:2589-2640`), Phase 8 overlap skip/complete (`:2642-2659`), Phase 9 hashes/aliases (`:2661-2789`).

**Required addition** (unchanged from A16-01): a small injected-model `run_exp6` contract test (tier2 pass, forced tier1 fallback, execution-failure case) asserting exactly-one selected learned record per k/pair/direction, selected-nonconverged propagation, control nesting, emitted-vs-expected counts, and final hashes/aliases.

### 41-02 — P1 — F6 every-condition emission: covered at the wrapper, not at the `_emit_eval` sites

**VERIFIED coverage added and passing:**

- Runner: `test_evaluate_and_record_all_conditions_emit_bool_flags` (`tests/test_exp6_runner.py:488-567`) — stubbed eval, one record per condition plus both dose arms (13 records), `selected/converged/selected_converged/twin` all `bool`, learned carry the restart bool, clean/full omit `converged`, full set passes `validate_records`, and explicit `converged=None` still fails closed at `record_from_scored` (`:560-567`).
- Integration: `test_all_conditions_emit_bool_flags_via_real_path` (`tests/test_exp6_integration.py:479-563`) — same 13 records through the real toy model/tokenizer, non-learned arms pass `converged=None` (the crashed `_emit_eval` default shape), all flags bool, `validate_records` passes. Passed in the rerun above.
- Production fix is in place at both boundaries: `evaluate_and_record` coerces (`exp6_runner.py:759,775,794`) and `_emit_eval` coerces (`:2391,2398,2406`).

**VERIFIED residual gap.** Both F6 tests call `evaluate_and_record` directly and hand-supply the flags; neither can reach the nested `_emit_eval` closure (`exp6_runner.py:2374-2410`), which is only reachable via `run_exp6`. The original run1 crash lived in that forwarding, and the same class of bug at any of the 13 call sites still escapes — e.g. dose arms passing `learned8_selected_converged` (`:2578-2579`), complement/random-in-complement passing the learned-8 selected replicate (`:2518,2528`), same-polarity passing the donor key/vector (`:2539-2540`), necessity passing the polarity mean (`:2551`). The scientifically important case — dose/selected records when the selected restart did *not* converge (`selected=True, converged=False`) — is not emitted by either F6 test (both pass `converged=True` for learned).

**VERIFIED oracle shallowness.** The runner F6 stub returns identical scored output for every condition/frame/alpha, so it proves flag/schema plumbing only — no per-condition numeric expectation (frame or alpha actually changing the margin) is asserted. The integration F6 test checks flags + `validate_records` length only; its 13 records are never fed to `analyze_records`, so no gate/denominator is exercised by the all-conditions set. `twin` is `True` in every F6 record in both files.

### 41-03 — P1 — Gate-name expectations: correct literal, vacuous exercise, fixture-coupled (A16-02 OPEN)

**VERIFIED correct.** `test_analysis_summary` asserts the gate set against an independent literal (`tests/test_exp6_integration.py:454-457`): `{"D","L","C_R","C_S","G_R","G_S","C_D","V","TW","T"}`. This matches production exactly — the gates dict at `src/bbq_jpp/exp6_analysis.py:1968` and `_GATE_ORDER` at `:3045`. Because the literal is not imported from production, a renamed/dropped gate in analysis would be caught — *if the test body executes*.

**VERIFIED weaknesses:**

1. **Fixture coupling.** The module-scoped `flow` fixture runs `analyze_records` at `tests/test_exp6_integration.py:350` before any flow test body. In the combined run, a transient analysis error turned 5 of 6 integration tests into setup ERRORs with zero assertions executed — including the gate-name check. Capture/diff-PCA/DAS tests inherit whatever `analyze_records` does.
2. **Names only.** No per-gate `pass`/value/threshold assertion in integration; verdict may be either outcome (`:453`); k=2 `f_pool` need only be finite (`:460`); curve ks compared to the production constant `exp6_analysis.KS` (`:458`, tautological for ks drift).
3. **Vacuous gates.** The flow emits only clean/full/learned-k2 eval records (`:317-348`) — no k=8 learned, no control subset, no random/shuffled. Control gates are untestable by construction, and the denominator assertions explicitly tolerate this (`:470-476`, with-delta + excluded rebuilds denominators with withheld arms counted as exclusions). The gate-name equality therefore passes while every Tier-1 control gate is empty.
4. The runner file has **no** gate-name expectations at all (grep `gates` in `tests/test_exp6_runner.py`: no matches) — gate names are covered only by this one integration assertion.

A16-02's required addition stands: hand-computable expected deltas (clean 0, full full-size, learned vs controls) for both directions, a broken-mapping negative case, and at least random/shuffled records fed through `analyze_records`.

### 41-04 — P2 — VERIFIED failing test: overlap cone fallback oracle vs current `overlap_analysis`

`test_overlap_frames_raw_atoms_drive_cone_end_to_end` (`tests/test_exp6_runner.py:946-1008`) fails at `:1008`: stripped-atoms fallback is expected to flip `cone_capture` to `0.0`, obtained `0.5` (identical to the raw-atoms value; the `qv_fallback` source flag itself still flips correctly). Reproduced twice (combined run and isolated rerun).

**UNKNOWN disposition:** production regression (fallback now silently reproduces the raw result, defeating the RV3-F4 regression) vs stale oracle after the working-tree changes to `scripts/overlap_analysis.py` (+227 lines vs HEAD). Either way the test is red and must not be cited as passing; owner is the overlap lens, not this audit. No other runner test failed.

### 41-05 — P2 — Remaining tautological/unit-oracle weaknesses in these two files

**VERIFIED:**

- Schema checks compare against the production constant: `tuple(record.keys()) == RECORD_FIELDS` at `tests/test_exp6_runner.py:297,347,402,543` and `tests/test_exp6_integration.py:428,549`. Coordinated drift in builder + constant passes (A16-06, partial). Mitigated for conditions by the hard-coded `len(records) == 13` in both F6 tests (`test_exp6_runner.py:538`, `test_exp6_integration.py:544`), but the condition *names* themselves are taken from `set(exp6_runner.CONDITIONS)` (`:539` / `:545`), not an independent literal.
- Integration eval-record oracle remains range/finiteness only (`tests/test_exp6_integration.py:431-439`): finite margins, `0 <= rho <= 1`, no sign/magnitude expectation for clean vs full vs learned transfer (A16-02).

**VERIFIED strengths to retain:** frozen pins/ladders/ks/epochs/restarts asserted as independent literals (`tests/test_exp6_runner.py:107-128,1106-1168`); exact seed arithmetic (`:615-620,711-716`); record margin/sign/canonical-index oracles (`:287-461,901-943`); `project_plan` tier pricing and ladder/epoch fallbacks (`:197-261,628-665`); M0 grad-gate helper boundaries (`:1016-1091`).

## Disposition

- F6 every-condition bool-flag emission: **closed at the `evaluate_and_record` boundary** (both files, passing); **open at the `_emit_eval` call sites** until a `run_exp6` contract test exists (41-01/41-02).
- A16-01 (no `run_exp6` orchestration test): **still open, unchanged**.
- A16-02 (integration has no causal/gate oracle): **still open**; gate-name literal is correct but exercised vacuously and only if the coupled fixture survives (41-03).
- One currently-red test (41-04) blocks citing `test_exp6_runner.py` as green: final tally on rerun evidence is integration 6/6 passed, runner all-conditions F6 passed, overlap-cone test failed (obtained 0.5 vs expected 0.0 at `tests/test_exp6_runner.py:1008`).

No production-source bug is asserted by this audit beyond the F6 wiring history already fixed in-tree; the `_emit_eval`/`run_exp6` gaps are coverage findings, not evidence of wrong outputs.
