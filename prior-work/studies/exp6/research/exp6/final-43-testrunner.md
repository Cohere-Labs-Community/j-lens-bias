# Final audit lens 43 — `test_exp6_runner.py` + `test_exp6_integration.py` oracle quality

- **Check date:** 2026-12-12
- **Repository revision:** HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`, dirty tree at audit start (`M reports/README.md`, `?? reports/03-external-comparison.md`; neither touched by this audit). Line citations are to the working tree at check time.
- **Scope:** `tests/test_exp6_runner.py` (1989 lines, 73 tests), `tests/test_exp6_integration.py` (577 lines, 6 tests), against `src/bbq_jpp/exp6_runner.py` (3646 lines) and `src/bbq_jpp/exp6_analysis.py`. Prior baselines: `research/exp6/audit-16-tests.md` (A16-01/02/06) and `research/exp6/m50-41-testrunner.md` (41-01…41-05).
- **Mode:** read-only audit; no subagents; only this report was created.
- **Overall assessment:** Both files are green (79/79, below), and helper-level oracles are substantially stronger than at audit-16 — extracted seams (`_fit_das`, `_m0_grad_gate`, `_m0_tier2_batched_probe`, subspace checkpoint) now have genuine direct tests, and the F6 bool-flag emission is covered at the `evaluate_and_record` boundary in both files. **Neither load-bearing gap is closed:** A16-01 (`run_exp6` orchestration never executed; new mitigation is helper tests plus one source-string order test) and A16-02 (integration gate literal is correct but exercised vacuously — verdict either-way, Tier-1 gates empty by construction) both remain **OPEN** in substance.

## Execution evidence

VERIFIED — run by this audit:

```text
python -m pytest tests/test_exp6_runner.py tests/test_exp6_integration.py --collect-only -q
79 tests collected in 48.99s        (73 runner + 6 integration)

python -m pytest tests/test_exp6_runner.py tests/test_exp6_integration.py -q
79 passed in 1293.39s (0:21:33)
```

The only stderr was an unrelated langsmith/Pydantic-vs-Python-3.14 warning (also present in audit-16/41 runs); the PowerShell pipeline wrapper reported exit code 1 from that stderr redirection despite the `79 passed` summary above, which is the authoritative pytest result. No test in either file was skipped, xfailed, or deselected in the collected set.

## Findings

### 43-01 — P1 — A16-01 OPEN (mitigated, not closed): `run_exp6` is still never executed

**VERIFIED.** `grep 'run_exp6\(' tests/` returns no matches (only `inspect.getsource(exp6_runner.run_exp6)` at `tests/test_exp6_runner.py:1981`). The runner file still declares itself “pure functions only” (`tests/test_exp6_runner.py:1-7`). `run_exp6` (`src/bbq_jpp/exp6_runner.py:2245`, Phases 0–9 at `:2290,2421,2444,2676,2723,2743,3060,3406,3459,3478`, ~1400 lines) is called only by production `main` (`:3642`). The integration test still hand-assembles capture → diff-PCA → `train_das` → `evaluate_and_record` → `analyze_records` itself (`tests/test_exp6_integration.py:271-356`) instead of driving the production orchestration.

**What has genuinely improved since 41-01 (VERIFIED strengths, not closure):**

- Extracted helpers are now directly unit-tested with real routing/plumbing oracles: `_fit_das` Tier-2/Tier-1 dispatch captured via monkeypatched `train_das`/`train_das_tier1` (`tests/test_exp6_runner.py:1553-1645`, microbatch binding `:1840-1857`); `_m0_tier2_batched_probe` fake-clock plumbing into `project_plan` with exact seconds→hours arithmetic (`:1668-1731,1757-1805`); `_save_subspaces_checkpoint`/`_subspaces_payload` exact payload tensors, dtype, and empty-learned guard (`:1894-1972`); `_m0_grad_gate` scale-check via the real `grad_gate_pass` (`:1314-1337`).
- One new wiring test touches `run_exp6` without executing it: `test_run_exp6_phase5_checkpoint_wired_before_shuffled_fits` (`:1975-1989`) asserts source order `learned_frames[k][replicate] = …` < `_save_subspaces_checkpoint(` < shuffled permute, the guard string, and a later `_subspaces_payload(`.

**VERIFIED residual gaps — wiring that remains unexecuted and therefore drift-blind:**

1. **Phase 0–4 and 7–9 in full:** `load_exp6_frame`/subset/manifest checkpointing (`exp6_runner.py:2290-2420`), discovery capture loop, Phase-2 forward G-EQ provisional-tier selection and its exception/reason fallbacks (`:2444-2675`; only the `_m0_grad_gate` helper and a test-local mirror are executed — see below), Tier-2/Tier-1 probe call sites, the `project_plan` call with measured rates (`:2676-2677`), held-out capture, Phase-7 utility rows keyed to `learned8_selected_*` (`:3448-3453`), Phase-8 overlap, Phase-9 summary/hashes/collect aliases (`:3478+`).
2. **Phase 5 loops:** learned/shuffled/diffpca-shuffled fit loops and the `_fit` closure's argument assembly (`:2849+`), `select_restart` marking in situ (`:2952`), complement/random-in-complement frame construction. The shuffled 3-tuple unpack is still tested by *copying* the runner pattern into the test body (`tests/test_exp6_runner.py:847-914`, “Exact runner pattern” `:887`), not by calling the runner block — drift in the real block (`exp6_runner.py:2897-2899`) escapes.
3. **Phase 6 `_emit_eval` closure and its 14 call sites** (`exp6_runner.py:3162-3391`): subset partitioning (`tier1_subset :3217`, selected-learned `:3249`, diff-PCA-k8 `:3259`), execution-failure `continue` (`:3264-3268`), and every conditional arm (random trajectories `:3272-3291`, diffpca_shuffled `:3309-3323`, complement `:3324`, random-in-complement `:3334`, same-polarity donor `:3345-3356`, necessity mean `:3359-3375`, dose arms carrying `learned8_selected_converged` `:3389-3390`). `expected_records_breakdown`/`validate_records_breakdown` are unit-tested (`tests/test_exp6_runner.py:734-786,1372-1388`), but nothing checks that emitted rows from the real loop match them (`exp6_runner.py:3397-3403` unexecuted in tests).
4. **Two mirror/simulate oracles do not substitute for execution:** (a) `test_m0_geeq_boundary_003_…` rebuilds the provisional-tier rule in the test body (`_tier_after_grad_gate`, `:1128-1136`) — if production changed its forward-G-EQ selection, the test would still pass; (b) the checkpoint crash test (`:1894-1932`) hand-sequences stub fits around a direct helper call — it proves the helper writes correctly, not that `run_exp6` reaches it. The source-string test (`:1975-1989`) checks first-occurrence order and guard-string existence only: it does not check the checkpoint call's arguments (`exp6_runner.py:2885-2888`), that the guard actually controls the call, or that the final save executes and overwrites. String presence is necessary, not sufficient, wiring evidence.

**Required addition (unchanged from A16-01/41-01):** a small injected-model `run_exp6` contract test (Tier-2 pass, forced Tier-1 fallback, execution-failure case) asserting exactly-one selected learned record per k/pair/direction, selected-nonconverged propagation to analysis, control nesting, emitted-vs-expected counts, and final hashes/aliases. The new helper tests make this cheaper (seams exist to stub at), but do not replace it.

### 43-02 — P1 — A16-02 OPEN (unchanged in substance): gate literal correct, exercise vacuous

**VERIFIED correct part.** `test_analysis_summary` asserts the gate set against an independent literal (`tests/test_exp6_integration.py:455-457`): `{"D","L","C_R","C_S","G_R","G_S","C_D","V","TW","T"}`. This matches production exactly — `_GATE_ORDER` at `src/bbq_jpp/exp6_analysis.py:3381` and the `gates` dict constructed at `:2262`. Because the literal is not imported, a renamed/dropped gate in analysis would be caught — *if the number is ever exercised non-vacuously*.

**VERIFIED vacuity (all current-state):**

1. **Names only, either verdict.** The test asserts no gate `value`/`pass`/`threshold`/`n_valid`, permits `summary["verdict"]` to be either `SUPPORT` or `FAILURE` (`tests/test_exp6_integration.py:453` — unchanged), and requires only that k=2 `f_pool` be finite (`:460`). Production builds the 10-key `gates` dict unconditionally (`exp6_analysis.py:2262+`); with missing Tier-1 inputs the entries carry `None`/failed values yet the key set is identical, so the name equality passes while every Tier-1 gate is empty.
2. **Flow emits no controls.** The module-scoped `flow` fixture emits only clean/full/learned-k2 *eval* records in both directions (`tests/test_exp6_integration.py:317-348`); there is no k=8 learned, no control subset, and no random/shuffled/diffpca record fed to `analyze_records` (`:350`). The denominator assertions explicitly tolerate this absence — withheld arms counted as exclusions rebuild each denominator (`:470-476`). Curve ks are compared to the production constant `exp6_analysis.KS` (`:458`), tautological for ks drift.
3. **No causal oracle.** `test_eval_records` (`:423-447`) checks finite margins, `0 <= rho <= 1`, clean `rho==0`/full `rho==1` conventions, and that clean mate margins differ (`gap != 0.0`, `:446-447`) — orientation-nonzero only. It never asserts clean transfer is zero in delta terms, full transfer is full-size, learned exceeds its own random/shuffled controls, or that a deliberately broken edited-row mapping (base vector substituted / rolled) changes the result. A bug emitting finite-but-unrelated learned effects still passes.
4. **The richer all-conditions test does not feed gates.** `test_all_conditions_emit_bool_flags_via_real_path` (`:479-577`) now emits all 14 records (incl. random/shuffled/diffpca_shuffled) through the real toy model — but only asserts bool flags and `validate_records` length (`:576-577`); the records are never passed to `analyze_records`, use identity-slice frames, a single pair/direction, and `converged=True`-only learned flags. Schema richness did not become gate exercise.
5. **Fixture coupling persists.** `flow` runs `capture → diff-PCA → train_das → evaluate_and_record → analyze_records` at fixture setup (`:350`); 4 of the 6 integration tests (`test_capture_and_diffpca`, `test_das_training`, `test_eval_records`, `test_analysis_summary`) depend on it, so an `analyze_records` breakage turns them into setup ERRORs with zero assertions executed — including the gate-name check. (This run was green, so the coupling cost is latent, not observed.)

The runner file still has no gate expectations at all (no `gates` assertions in `tests/test_exp6_runner.py`). A16-02's required addition stands verbatim: hand-computable expected deltas (clean 0, full full-size, learned vs controls) for both directions, a broken-mapping negative case, and at least random/shuffled records fed through `analyze_records` with per-gate pass/value assertions.

### 43-03 — P2 — F6 bool-flag emission: closed at the wrapper, open at the `_emit_eval` sites

**VERIFIED covered and passing** (in the 79/79 run): runner `test_evaluate_and_record_all_conditions_emit_bool_flags` (`tests/test_exp6_runner.py:502-581`) and integration `test_all_conditions_emit_bool_flags_via_real_path` (`tests/test_exp6_integration.py:479-577`) each emit 14 records (one per condition + both dose arms), assert `selected/converged/selected_converged/twin` are `type is bool`, learned/dose carry the restart bool, non-learned carry `False` (including the `converged=None` crashed-shape input in integration), and the full set passes `validate_records`. Production coercion exists at both boundaries (`evaluate_and_record` and `_emit_eval`, `exp6_runner.py:3183-3195`).

**VERIFIED residual:** neither test reaches the nested `_emit_eval` closure — reachable only via `run_exp6` (43-01). The scientifically important case — dose/selected records when the selected restart did *not* converge (`selected=True, converged=False`, production `:3389-3390`) — is emitted by neither test (both pass `converged=True` for learned). The runner F6 stub returns identical scored output for every condition/frame/alpha (`:514-516`), proving plumbing only. Both tests hard-code `len == 14` (good) but take condition names from `set(exp6_runner.CONDITIONS)` (`tests/test_exp6_runner.py:553`, `tests/test_exp6_integration.py:559`), so a coordinated rename in production + test data passes.

### 43-04 — P2 — Remaining tautological oracles (A16-06 partial, current state)

**VERIFIED:**

- Schema checks compare against the production constant: `tuple(record.keys()) == RECORD_FIELDS` at `tests/test_exp6_runner.py:311,361,416,557,927` and `tests/test_exp6_integration.py:428,563`; direction membership via `exp6_runner.DIRECTIONS` (`:430`); curve ks via `exp6_analysis.KS` (`:458`). Coordinated builder+constant drift passes. No independently enumerated frozen field/condition/ks literal exists in either file (the gate-name literal at `test_exp6_integration.py:455-457` is the sole exception — and it is vacuous per 43-02).
- Overlap cone fallback (41-04, previously red): `test_overlap_frames_raw_atoms_drive_cone_end_to_end` now asserts the raw-atoms exact value `0.5` (`tests/test_exp6_runner.py:1013-1014`, retained) but weakens the stripped-fallback expectation to flag + bounds/`None` (`:1024-1029`, citing M50-12/M50-36 adjudication that the Qv-fallback value is convention-dependent and diagnostic-only). The test passes in this run; the weakening is documented and defensible, but the fallback path no longer has an exact-value regression oracle — the flip of `cone_rays_source` (`raw_atoms`→`qv_fallback`) is now the only discriminating assertion.

**VERIFIED strengths to retain:** independent frozen literals for config pins/ladders/ks/epochs/restarts and reject-cases (`tests/test_exp6_runner.py:107-128,1170-1233,1289-1311,1824-1837`); exact numeric record oracles incl. sign flips, canonical indices under permutation, and `logp_target/counter_abs` identities (`:283-461,917-959,1391-1417`); exact seed arithmetic (`:629-634,726-731`); `project_plan` ladder/epoch/tier pricing with exact breakdown-total identity (`:197-275,642-673,1867-1884`); `_fit_das` kwargs capture (`:1553-1857`); probe fake-clock exact plumbing (`:1668-1805`); checkpoint payload exact-tensor/dtype/guard checks (`:1894-1972`).

## Disposition

- **A16-01 (no `run_exp6` orchestration test): OPEN, mitigated at helper level only.** Zero executions of `run_exp6` in `tests/`; new `_fit_das`/probe/checkpoint helper tests and one source-order test narrow the gap but leave Phases 0–9 wiring, all 14 `_emit_eval` sites, and count/hash finalization unexecuted (43-01).
- **A16-02 (no causal/gate oracle): OPEN, unchanged in substance.** Gate-name literal is correct and independent, but verdict is either-way, no per-gate value/pass is asserted, the flow contains no control records for `analyze_records`, and denominators tolerate the withheld arms (43-02).
- **F6 bool-flag emission: closed at the `evaluate_and_record` boundary** (both files, passing); **open at the `_emit_eval` call sites** until the 43-01 contract test exists, including the selected-nonconverged dose case (43-03).
- **Suite status:** 79/79 passed on this revision — citable as green unit/helper evidence, **not** as sole release evidence for the production `run_exp6` orchestration or the scientific gate verdict. Address 43-01 and 43-02 before relying on these two files for a run/no-run or SUPPORT/FAILURE decision.

No production-source bug is asserted by this audit; findings 43-01…43-04 are coverage/oracle gaps (with the documented 41-04 oracle weakening), not evidence of wrong outputs.
