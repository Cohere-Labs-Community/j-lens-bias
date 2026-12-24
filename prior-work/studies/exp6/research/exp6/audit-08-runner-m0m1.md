# AUDIT 08 — Exp-6 runner phases 0–3

**Check date:** 2026-12-09  
**Scope:** `src/bbq_jpp/exp6_runner.py` config validation, Phase 0 manifest, Phase 2 M0 G-EQ/gradient gates, and Phase 3 M1 projection/ladder decisions; execution-failure wiring inspected through Phases 5–9. Read-only source audit; no subagents and no Kaggle/API contact.  
**Audited runner SHA-256:** `341e311757e41c48d68a438d1406eda4d17d3b63cba492ee634b90dbcd5aeee5`  
**Current local payload:** `build/kaggle/qj-exp6/build.json` records the same runner hash, payload `2bcb1fa28948b786e5fc7f6038f2d4e8920a256737076c89477abfca79a7e0ea`, slug `qj-2bcb1fa28948-s0`.

## Verdict

**CONDITIONAL PASS for the already-frozen RUNNING payload; BLOCKING for any re-push or alternate config until the residual config-freeze gap is closed or explicitly waived.**

- **VERIFIED:** The current embedded `config.json` has canonical `steps_per_fit=null`, `shuffled_ladder=[10,5,3]`, and `random_ladder=[20,10,5]`; the demonstrated config-gaming route below is **not active in this payload**.
- **BLOCKING for future payloads:** `parse_exp6_config` still accepts arbitrary positive `steps_per_fit` and arbitrary positive ladder sets. A newly built/hashed payload can therefore weaken the training schedule or change the ladder search space and still reach `status=COMPLETE`; the runner records the effective values but does not reject the non-frozen protocol.
- **VERIFIED:** Within a fixed payload, M1 decisions are deterministic functions of discovery-side counts and M0-measured rates, are persisted before held-out capture, and have no held-out-outcome feedback branch.
- **QUALIFIED:** The projection's arm arithmetic is largely consistent with emitted work, but it is an estimate, not a conservative upper bound: M0 work is undercounted, Tier-2/Tier-1 probes are small/noisy, and overlap uses an unmeasured constant.
- **VERIFIED:** The M1 execution-failure path triggers on the coded >5.5 h condition, skips gradient training/control arms, emits clean/full/diff-PCA records, and labels both manifest and summary `EXECUTION_FAILURE`; it does not silently promote S1 to a DAS verdict.

## A08-1 — BLOCKING for re-push/alternate payload: training schedule and ladders are not frozen

**Evidence (VERIFIED):**

- `parse_exp6_config` validates exact `ks`, `restarts`, `epochs`, counts, and model/data pins (`exp6_runner.py:378-431`), but only type/positivity-checks `steps_per_fit` (`:407-408`) and normalizes arbitrary positive ladder values (`:410-414`).
- The accepted value directly controls execution: `run_exp6` passes `cfg["steps_per_fit"]` to `project_plan` (`:1972-1990`) and trains with `plan["steps_per_fit"]` / `plan["epochs"]` (`:2067-2100`).
- The builder's Exp-6 validator also does not pin these knobs (`scripts/build_kaggle.py:331-398`): it checks pins/counts and allows subset `ks`, but has no `steps_per_fit`/ladder checks.
- The summary exposes `steps_per_fit_config` and `steps_per_fit_effective` (`exp6_runner.py:2695-2699`), which is good auditability but not prevention.

**Reproduction (VERIFIED, local pure-function probe):**

```text
parse_exp6_config({"steps_per_fit": 1,
                   "shuffled_ladder": [3],
                   "random_ladder": [5]})
=> accepted

project_plan(capture=0.17 s, step=0.4 s, counts=full frozen frame,
             steps_per_fit=1, innerval_pairs=254)
=> execution_failure=False, epochs=50, steps_per_fit=1,
   projected_hours_must=1.5138166667
```

The rates/counts above are illustrative, not measurements. The decisive fact is that a one-step-per-fit protocol is accepted and can change the M1 decision while still being reported as a normal completed run.

**Impact (INFERRED):** This is a protocol-gaming route for a future payload: set `steps_per_fit=1` (or otherwise reshape ladders), rebuild/re-hash, avoid the intended execution-failure gate, and obtain a `COMPLETE` run that no longer implements the frozen 50-epoch schedule. It is not held-out post-hoc selection, but it is post-hoc config selection unless the payload/config is explicitly pinned or waived.

**Current RUNNING payload:** `build/kaggle/qj-exp6/config.json:41` is `"steps_per_fit": null`; `:29-40` has the canonical ladders. Therefore this finding does **not** invalidate the already-frozen payload. It blocks reusing the current builder/runner gate for a modified or replacement payload.

**Required closure:** Pin `steps_per_fit=null` and exact ladders in both runner and builder/verify, or record an explicit freeze waiver in `DECISIONS.md` and the run manifest. A warning or summary field alone is insufficient for a confirmatory rerun.

## A08-2 — PASS: no held-out post-hoc decision branch in phases 0–3

**Evidence (VERIFIED):**

- Phase 0 loads the frame, constructs frozen subsets, audits eval-pair strings, and writes the data manifest before model scoring (`exp6_runner.py:1640-1709`).
- Phase 1 captures discovery finals and train/inner-val H24 only (`:1763-1774`).
- Phase 2 runs forward G-EQ, the gradient gate, and timing probes (`:1779-1963`).
- Phase 3 calls `project_plan` using measured rates and actual discovery/train/eval/control/inner-val/utility counts (`:1971-2004`). The resulting `m1` plan and `execution_failure` flag are persisted at `:1992-2003`.
- Held-out finals and utility captures begin only afterward at `:2006-2024`; edited held-out evaluation is later still.

**Assessment (INFERRED):** Given identical code, config, frame, and measured rates, the tier and ladder decision is deterministic. No held-out margin, flip, utility result, or analysis verdict feeds back into M0/M1. The manifest's execution section is mutable for append-style updates, but the original data-manifest hash is preserved under `data_manifest_sha256` (`:1582-1597`); this is not a cryptographic tamper-proof log, but no decision path exploits that mutability.

## A08-3 — QUALIFIED: projection arithmetic is mostly coherent, but not a sound upper bound

**What matches (VERIFIED):**

- Auto steps are `epochs * ceil(train_pairs / 8)` (`exp6_runner.py:934-947`), matching both training implementations (`das_train.py:1018-1021,1764-1767`).
- Learned fits are `restarts * len(ks)`; shuffled fits are `B * len(shuffled_ks)` (`exp6_runner.py:955-957`).
- Random unique forwards use `S + 5*len(ks) - min(S,5)` (`:958`), matching the nested-random emission logic (`:2444-2463`) and expected-record enumeration (`:1251-1252`).
- MUST control forwards include complement, same-polarity, necessity, and necessity-random (`:960-966`), matching emission (`:2479-2532`).
- Utility prices two ablation forwards per item (`:968`), matching the learned/full utility path (`:2570-2586`).
- The decision order is explicit and deterministic: epochs 50 then 30; shuffled ks all then `{4,8}`; B descending; S descending; first MUST total <=5.5 h wins; SHOULD arms are added greedily (`:1002-1030`).

**Why it is not conservative (VERIFIED):**

1. **M0 work is undercounted.** The projection adds only 40 G-EQ captures (`:952`). Forward G-EQ actually performs 40 captures plus 80 Tier-2 reruns and 80 Tier-1 hooked forwards (`downstream.py:1000-1032`); the gradient gate adds 10 captures plus 20 Tier-2 and 20 Tier-1 fwd/bwd comparisons (`downstream.py:1253-1302`), with further probe work. This is small relative to hours but in the optimistic direction.
2. **Tier-2 step probe is not a full optimizer step.** It times four `rerun_fixed_margin` + `backward` calls and multiplies by 16 (`exp6_runner.py:1889-1914`). It excludes QR, optimizer, scheduler, clipping, and minibatch overhead despite the projection docstring's claim (`:835-838`).
3. **Tier-1 step probe is one step on one repeated pair.** It includes a real optimizer step, but uses one pair's two directions repeated to 16 items (`:1916-1958`), so prompt-length and data-order representativeness are weak.
4. **Overlap is a hard-coded placeholder.** `overlap_sec_per_pair=0.05` (`:829`) is never measured at the call site (`:1972-1990`), while Phase 8 performs official and gain-aware atom construction for both lenses over all held-out pairs (`:1477-1523,2606-2623`).
5. **No safety factor or elapsed-M0 budget.** The comparison is directly against 5.5 h (`:890-892,1008`), with no uncertainty reserve and no subtraction of time already spent in Phases 0–2.

**Assessment (INFERRED):** The formulas are adequate for a transparent planning heuristic, but `projected_hours_must <= 5.5` must not be interpreted as a guaranteed runtime bound. A near-boundary pass can overrun. This is not evidence that the current run will overrun; actual M0 rates and phase timings are UNKNOWN until collection.

**Additional protocol ambiguity (VERIFIED, non-blocking for the current audit):** The runner tries shuffled `ks=[1,2,4,8,16]` before `{4,8}` (`:993-1000`), whereas `SYNTHESIS-FREEZE.md:24` describes shuffled evaluation at k=8 and k=4. The code's behavior is deterministic and recorded, but the freeze text should be reconciled before interpreting a shuffled curve.

## A08-4 — PASS: execution-failure trigger and labeling are honest

**Evidence (VERIFIED):**

- If no candidate fits, `project_plan` returns the minimum ladder with `execution_failure=True` and `projected_hours_must > max_hours` (`exp6_runner.py:1032-1044`).
- The runner persists `status="EXECUTION_FAILURE"` and the plan immediately at M1 (`:1991-2003`).
- Gradient training is skipped when the flag is true (`:2044`), and expensive control arms are skipped (`:2438-2442`).
- Expected-row enumeration on this path contains only clean/full/diff-PCA eval records (`:1237-1242`), matching emission (`:2396-2436`).
- `subspaces.pt` is still written with diff-PCA frames (`:2184-2210`), and the final summary uses `status="EXECUTION_FAILURE"` (`:2646-2652`); the manifest is updated to the same terminal status (`:2713-2725`).

**Assessment (INFERRED):** The path does not silently substitute diff-PCA for faithful DAS or issue a normal `COMPLETE` status. The S1 curve is explicitly secondary evidence under an execution-failure label, as frozen.

**Residual (VERIFIED):** The reduced failure path is not separately projected against the remaining session budget. If capture/eval alone is extremely slow, the kernel could still terminate before the honest summary is written. That is a runtime-completeness risk, not a false-success path.

## A08-5 — PASS with coverage caveat: M0 forward and gradient gates

**Evidence (VERIFIED):**

- Forward G-EQ uses the first 20 discovery pairs and k={1,16} (`exp6_runner.py:1780-1795`); fewer than 20 raises (`:1781-1784`). Tier-2 is kept only for finite `max_abs_margin_diff <= 2e-2`; exceptions select Tier-1 and are recorded (`:1797-1861`).
- The gradient gate runs only after a forward pass, on the first five G-EQ pairs (`:1863-1877`). `_m0_grad_gate` falls back for too few pairs, exceptions, or `cos_min < 0.99` (`:1295-1363`).
- The underlying gradient probe compares Tier-2 and Tier-1 `d(fixed margin)/d(edited final row)` at the identical edited vector, fails on missing/zero/non-finite gradients, and reports `n` (`downstream.py:1160-1319`). This is the relevant local derivative for composing the same interchange/QR map with either downstream path.
- Tier-1 training is wired directly to `train_das_tier1`; the Tier-2 callable refuses Tier-1 (`exp6_runner.py:1385-1403,2074-2101`).

**Caveats (VERIFIED / INFERRED):**

- The first 20/five pairs are taken in sorted discovery order, not stratified by category/template/prompt length. This is a coverage weakness, not a violation of the explicit >=20/>=5 cardinality freeze.
- `_m0_grad_gate` does not independently validate that returned `n` equals the expected 20 directed comparisons; the real downstream function currently constructs that count, but wrapper-level hardening would be preferable.
- These gates establish local implementation equivalence on sampled calibration pairs, not global equivalence for every possible prompt.

## A08-6 — PASS: Phase 0 manifest is fail-closed for subset identity

**Evidence (VERIFIED):**

- Requested counts are frozen in config (`exp6_runner.py:418-431`); actual sizes are `min(requested, available)` (`:1647-1670`).
- `exp6_manifest` recomputes inner-val templates, asserts frozen sizes, recomputes eval/control/train/utility membership under the hash rules, and fails on mismatch (`exp6_data.py:845-966`).
- Token-diff audit failures are derived, not caller-overridable (`exp6_data.py:977-1010,1031-1062`). Upstream pair invariants make the runner's audit-failure list unreachable for the current loader (`exp6_data.py:355-394`), so those pairs are not silently retained after a failed audit.
- The data manifest is written before Phase 1 scoring (`exp6_runner.py:1706-1709`).

**Residual (VERIFIED):** `main()` loads the model and lens maps before calling `run_exp6` (`:2768-2771`), so the module docstring's “manifest before model load” wording is stronger than the implementation. The load-bearing requirement—manifest and M0/M1 before held-out scoring—is satisfied.

## Current-payload disposition

**VERIFIED:** The local payload used by the RUNNING kernel has the canonical null step override and canonical ladders, and its recorded runner hash equals the audited file. No evidence was found that A08-1 is active in that immutable payload.

**Recommended action:**

1. **Let the current frozen payload proceed; do not re-push or substitute a config** until A08-1 is closed or explicitly waived.
2. On collection, inspect `summary_run.json:m0`, `m1`, `config_exp6.steps_per_fit_config/effective`, and `phase_timings_sec` before interpreting results.
3. Treat M1 <=5.5 h as a planning estimate, not a runtime guarantee; preserve any timeout/error as execution failure rather than salvaging a partial curve as a completed DAS result.
4. For any rerun, pin `steps_per_fit` and exact ladders in runner plus builder/verify, or document the waiver and report the realised schedule prominently.

## Verification performed

- **VERIFIED:** Local pure-function probe reproduced acceptance of `steps_per_fit=1` and custom ladders and a non-failure M1 plan at illustrative rates.
- **VERIFIED:** Current `build/kaggle/qj-exp6/config.json` contains canonical step/ladder values; `build.json` records the audited runner hash.
- **VERIFIED:** `python -m pytest tests/test_exp6_runner.py -q` => **48 passed in 90.78 s**. The existing suite checks defaults, exact ks/epochs/restarts, ladder selection, fallback, tier pricing, and gate wiring, but does not reject non-frozen `steps_per_fit`/ladder values.
- **UNKNOWN:** Remote kernel byte identity/current status, actual M0 measurements, actual M1 rung, actual phase runtimes, and whether the reduced failure path fits the remaining session. This audit made no Kaggle/API contact.
