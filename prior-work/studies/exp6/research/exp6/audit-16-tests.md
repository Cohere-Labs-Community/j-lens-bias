# Audit 16 — New Exp6 test quality

- **Check date:** 2026-12-09
- **Repository revision:** `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`
- **Scope:** `tests/test_{frame_interchange,exp6_data,downstream,das_train,diffpca,controls,overlap,exp6_runner,exp6_analysis,exp6_integration,overlap_analysis,collect_analyze_exp6,plot_exp6}.py`
- **Mode:** read-only audit; no subagents; only this report was created.
- **Overall assessment:** VERIFIED useful unit coverage and many fail-closed tests, but three P1 test-assurance gaps remain before these tests can support the load-bearing runner/statistical claims. These are **coverage/oracle findings**, not evidence that production code currently computes the wrong result.

## Execution evidence

VERIFIED — sampled three files myself:

```text
python -m pytest tests/test_controls.py tests/test_diffpca.py tests/test_exp6_integration.py -q
51 passed in 108.11s (0:01:48)
```

The run emitted only an unrelated Python 3.14/langsmith Pydantic compatibility warning. I did not run the other ten files in this audit, so their execution status is UNKNOWN here. Static inspection covered all thirteen files.

## Findings

### A16-01 — P1 — No test invokes the actual Exp6 runner orchestration

**VERIFIED gap.** `tests/test_exp6_runner.py:1` describes itself as “pure functions only.” Across the thirteen audited files there is no call to `exp6_runner.run_exp6`, `load_real_model`, or `load_real_lens_maps`. The production orchestration starts at `src/bbq_jpp/exp6_runner.py:1604`; the M0 tier decision is wired at `:1870`, selected-restart marking at `:2157-2226`, record emission at `:2361-2546`, count enforcement at `:2548`, and summary/hash/alias finalization at `:2625-2753`.

The closest regression test, `tests/test_exp6_runner.py:746-812`, explicitly copies the “Exact runner pattern” into the test body (`:786`) instead of calling the runner. Consequently, drift in the real shuffled block, nested eval/control labels, selected/non-converged propagation, M0 G-EQ/fallback wiring, execution-failure behavior, final record counts, or output aliases is not caught by that test. Pure tests cover helpers at `tests/test_exp6_runner.py:953-1005`, but their monkeypatched `grad_equivalence_check` cannot detect a production caller failing to run the forward G-EQ check.

**INFERRED impact.** The highest-risk glue code can change while all runner unit tests remain green. This is the largest blocker to treating the suite as end-to-end assurance.

**Required addition.** A small injected-model/injected-frame `run_exp6` contract test, with real helper functions and fake model/tokenizer/data only, asserting: Tier-2 success and forced fallback paths; exactly one selected learned record per k/pair/direction; selected non-convergence reaching analysis as untestable; control nesting; expected-versus-actual record counts; and final hashes/aliases. Include an `execution_failure=True` case.

### A16-02 — P1 — The “end-to-end integration” test accepts either scientific outcome and has no causal known-effect oracle

**VERIFIED gap.** `tests/test_exp6_integration.py:450-476` permits `summary["verdict"]` to be either `SUPPORT` or `FAILURE` (`:453`), requires only that k=2 `f_pool` be finite (`:459-460`), and checks denominator reconstruction rather than transfer direction. `test_eval_records` checks finite margins and `0 <= rho <= 1` (`:431-439`), but never asserts that clean transfer is zero, full transfer is positive/perfect, learned transfer exceeds its own shuffled/random controls, or a deliberately broken edited-row mapping changes the expected result. There are no random/shuffled control records in the flow at all: it emits only clean/full/learned (`:317-348`), while the denominator assertions explicitly tolerate their absence (`:470-475`).

This means a bug that emits finite but unrelated learned effects—or maps every edited final to the base—can satisfy the integration assertions. Shape and schema checks at `:423-440` are valuable but not an oracle for the experiment's central causal quantity.

**INFERRED impact.** The suite can demonstrate that modules compose, but not that the composed path estimates interchange transfer correctly.

**Required addition.** Use a toy model with a hand-computable pair-fixed margin and expected clean/full/learned deltas for both directions; assert the exact signs and denominators. Add a negative case where the edited vector is replaced by the base or rolled and assert that the expected transfer disappears/changes. Add at least random and shuffled records so Tier-1 gates are exercised non-vacuously.

### A16-03 — P1 — Frozen gate boundaries and several STRONG vetoes lack negative/equality tests

**VERIFIED gap.** `tests/test_exp6_analysis.py` has many useful interior-point pass/fail cases, including D floor failure (`:460-472`), shuffled control failure (`:475-481`), paired-gap failure (`:483-504`), C_D failure (`:573-580`), tail failure (`:582-593`), TW failure (`:616-643`), and invalid bootstrap accounting (`:683-707`). However, no test places an effect exactly on a frozen boundary and asserts the intended inclusive/exclusive operator.

The implementation decisions are:

- D: full pooled `>= 0.25` and lower CI `> 0` (`src/bbq_jpp/exp6_analysis.py:1706-1713`).
- L: `>= 0.80` (`:1729`); C_R/C_S: `<= 0.30` (`:1736-1737`).
- Paired gaps: `>= 0.50 * full` (`:1739-1755`); C_D: `<= learned - 0.20` (`:1757-1762`).
- V: `>= 0.50` (`:1764-1781`); TW: `>= 0.50` and cap at `<24` twin-free pairs (`:1788-1803`).
- T: strict `>` against both tails (`:1814-1820`).
- STRONG: lower CIs `> 0`, invalid fraction `<= 0.05`, LOCO `>= 0.50`, and every converged restart `>= 0.50` (`:2027-2116`).

The audited tests do not isolate failures of the LOCO, all-converged-restart, paired-diff lower-CI, or invalid-fraction STRONG components. `test_support_strong_large_fixture` makes all components pass (`tests/test_exp6_analysis.py:426-440`), and the degenerate-CI test isolates only one veto (`:443-457`). There is also no dedicated G_S failure case, despite G_S being a separate frozen gate.

**INFERRED impact.** Mutating `>=` to `>` (or `<=` to `<`) at a decision boundary, or accidentally removing one STRONG conjunction term, can escape this suite. These are precisely the mutations that change frozen scientific claims.

**Required addition.** Parameterized exact-boundary and one-ULP/nextafter cases for D point and CI, L, both C gates, both G gates, C_D, V, T, and TW; 23/24/25 twin-free counts; 9/10 tail replicates; and one isolated negative test per STRONG component. Assert the literal frozen thresholds independently of implementation constants.

### A16-04 — P2 — DAS “recovery” oracle is embedded in the toy pair/downstream builder

**VERIFIED.** `tests/test_das_train.py:67-90` constructs every mate difference as a positive multiple of `e0` (`:78-80`) and computes fixture margins with `w=e0` (`:71`, `:86-87`). `_toy_downstream` is exactly `edited_final @ w` (`:93-97`). The recovery test then declares success when the learned direction aligns with `e0` (`:550-559`). Tier-1 similarly uses zero embeddings, unit blocks, and an LM-head margin equal to edited dimension 0 (`:649-673`). This is a legitimate optimizer smoke test, but the “true” direction is supplied by the same fixture design as the training signal; it cannot establish fidelity to Qwen's nonlinear downstream path.

**INFERRED impact.** Sign errors shared by the toy builder and downstream stand-in, or behavior specific to attention/normalization/numerical precision, remain invisible. The stronger downstream tests provide interface checks but do not close this scientific-fidelity gap.

**Required addition.** Keep the analytic test as a smoke test, but add a held-out nonlinear reference margin and an independently computed expected gradient/effect. Label the existing test as optimizer sanity rather than model-fidelity evidence.

### A16-05 — P2 — Synthetic data-loader fixtures self-mint the source hashes they purport to validate

**VERIFIED.** `tests/test_exp6_data.py:695-709` deep-copies `data.SOURCES`, writes toy files, then replaces each source entry's `bytes`, `sha256`, and `git_blob_sha1` with hashes of those just-written files. `load_exp6_frame` is called with that same `sources` object (`:745-747`). The positive test therefore cannot detect an incorrect production filename/source table, and there is no negative test for a stale source hash, byte-count mismatch, BBQ revision mismatch, or malformed metadata row in this file. The target-flip negative at `:786-789` is useful but covers only pair invariants.

**INFERRED impact.** Loader tests prove behavior on internally consistent synthetic sources, not that the frozen real BBQ inputs are pinned or that hash verification fails closed.

**Required addition.** Add mismatch tests that keep a previously computed hash constant and alter file bytes, byte count, or metadata; add a wrong `bbq_revision` case. Include one fixture with literal independently recorded source metadata rather than copying and updating `data.SOURCES`.

### A16-06 — P2 — Schema/hash assertions that reuse production constants or fixture-generated expectations are partially tautological

**VERIFIED examples.**

- `tests/test_exp6_runner.py:293`, `:343`, `:398`, `:825` and `tests/test_exp6_integration.py:428` assert `tuple(record.keys()) == RECORD_FIELDS`. If a field is accidentally removed from both the builder and its production constant, these checks still pass. There is no independently enumerated frozen record-schema assertion.
- `tests/test_collect_analyze_exp6.py:158-191` generates results and expected hashes from the same bytes, then `:233-234` compares the recorded hash to the recorded expected hash. The append/manifest tamper tests (`:252-270`) are genuinely useful negative tests, but the positive equality is self-consistency rather than an independent expected digest.

**INFERRED impact.** These assertions are not useless—they detect builder/constant divergence—but they cannot protect against coordinated schema drift or a fixture and verifier sharing the same digest mistake.

**Required addition.** Assert an explicit frozen field list and one literal digest for a tiny stable byte string. Retain the existing tamper tests.

### A16-07 — P2 — Plot tests validate file production, not plotted values or real summary-schema compatibility

**VERIFIED.** `tests/test_plot_exp6.py:95-134` checks file existence/size and PDF magic. Its failure fixture represents gates as bare booleans (`:76`), whereas production gates are dictionaries with a `pass` member (`src/bbq_jpp/exp6_analysis.py:1827-2020`); its support fixture also omits newer gates such as TW/G_R/G_S/C_D. No test inspects plotted series, labels, thresholds, CI error bars, or verdict text.

**INFERRED impact.** A plot can render successfully while displaying the wrong curve, swapped controls, or stale verdict labels.

**Required addition.** Feed at least one fixture emitted by `analyze_records`; expose/inspect the artist data or render helper's structured series; assert k/f/CI/threshold/control mappings and verdict text. Keep a separate malformed-schema fail-closed test.

### A16-08 — P2 / UNKNOWN — Real Qwen and pinned-Kaggle fidelity remains explicitly unproven

**VERIFIED documentation and test scope.** `tests/test_downstream.py:3-8` explicitly states that real Qwen compatibility is UNKNOWN until Kaggle M0. The integration model uses pointwise residual blocks plus a mean-context substitute (`tests/test_exp6_integration.py:92-121`), has no rotary module (`:124-154`), and runs fp32 rather than the runner's model-dtype path. Downstream unit tests do exercise required RoPE, causal/linear mask forms, and fp16 (`tests/test_downstream.py:593-821`), but only against hand-written toys. Runner M0 gate tests inject their own results (`tests/test_exp6_runner.py:935-1005`).

**UNKNOWN.** Whether the real pinned Qwen model/tokenizer/transformers combination satisfies forward G-EQ, gradient G-EQ, memory limits, and the frozen scaffold/candidate assertions. No audited test establishes this, and the code itself documents the uncertainty (`src/bbq_jpp/downstream.py:58-64`).

**Required evidence.** Preserve a bounded, sanitized Kaggle M0 receipt with exact model/tokenizer/transformers revisions and the real G-EQ/gradient-gate outputs. Do not promote the toy tests as a substitute for that evidence.

## Coverage strengths worth retaining

VERIFIED:

- Independent mathematical oracles are present for diff-PCA low-rank recovery and centering (`tests/test_diffpca.py:101-123`, `:178-196`), overlap identities/theory (`tests/test_overlap.py:168-257`, `:265-287`), Haar variance traps (`:355-369`), and cone NNLS (`:661-713`).
- Many validation paths are fail-closed: malformed pairs, nonfinite values, bad frame geometry, duplicate IDs, non-nested controls, missing selected/converged records, and empty records.
- The sampled controls/diff-PCA/integration files all passed (51 tests).
- Analysis fixtures generally use explicit pair-fixed F values rather than inverting the analysis formula (`tests/test_exp6_analysis.py:1-9`), which is better than deriving expected outputs with the implementation under test.

## Disposition

**Not sufficient as sole release evidence for the production Exp6 runner or scientific verdict.** Address A16-01 through A16-03 before relying on the suite for a run/no-run or SUPPORT/FAILURE decision. A16-04 through A16-07 are targeted quality improvements; A16-08 requires external M0 evidence rather than more toy assertions.

No production-source bug is asserted by this audit, and no unexecuted test is reported as passing.
