# S07 — Critical review of M0/M1 gates and run-3–11 projection fidelity

Check date: **2026-12-12**. Status: **COMPLETE — PASS WITH QUALIFICATIONS**.
Scope: G-EQ tolerance amendment v1.4 (0.02→0.05 after run 3), gradient
co-gate, M1 `max_hours` 5.5→9.0 in v1.7, and projection versus actual execution
across runs 3–11. Read-only audit; no subagents, code edits, or Kaggle contact.
Labels follow `AGENTS.md`: VERIFIED = directly inspected/recomputed;
INFERRED = interpretation/counterfactual; UNKNOWN = unavailable evidence.

## Executive disposition

**VERIFIED: no evidence of favorable-outcome shopping or scientific-gate
gaming in the reviewed amendments.** v1.4 and v1.7 are explicitly post-hoc,
outcome-dependent *feasibility* changes, but both were committed before the
next run and before run-11 held-out scoring. They enabled a previously
untestable DAS arm; they did not relax D/L/C_R/C_S/G_R/G_S/C_D/V/TW/T or the
licensed-claim rule. The resulting run-11 outcome is **FAILURE
(F-CONTROL-MATCH)**, not SUPPORT. That is the opposite of shopping for a
favorable verdict.

**Qualification:** the changes remain adaptive and must not be described as
a priori. The DAS result is conditional on accepting the amended execution
gates; the original 0.02 forward tolerance and 5.5 h M1 gate would have left
the DAS arm untestable. M1 arithmetic is internally reproducible but its
training price is materially conservative (2.06× run-11 actual training
time), so the reported ~4-minute MUST margin is a planning artifact, not a
measured near-deadline escape.

## 1. Evidence and provenance

Primary sources inspected:

- Freeze/amendments: `research/exp6/SYNTHESIS-FREEZE.md:42-45,58-118`.
- Final report: `reports/06-minimal-subspace-curve.md:85-92,236-245,283-301`.
- Gate implementation: `src/bbq_jpp/exp6_runner.py:897-1195` (`project_plan`),
  `:1503-1586` (`_m0_grad_gate`), `:2444-2656` (M0 chain);
  `src/bbq_jpp/downstream.py` (`grad_gate_pass`, equivalence checks).
- Payload-level run-3→run-4 diff: only the forward tolerance and associated
  comments changed; the gradient co-gate was already present in run-3 code.
- Raw manifests/summaries under `runs/`: run 3 `380d9ab4…`, run 4
  `9341c5e1…`, run 5 `0bcfc17e…`, run 7 `625607e3…`, run 10
  `runs/run10-cli-output/outputs/`, run 11 `7fc40255…`.
- Run-8/run-9 error logs:
  `research/exp6/kaggle-evidence/asura-run8-error-log.txt:222-254` and
  `asura-run9-error-log.txt:225-260`.
- Git chronology: v1.4 commit `34109ea` at 2026-12-09T17:43:09Z; v1.7 commit
  `5d4fbc7` at 2026-12-10T17:47:09Z; final report commit `1faf9d3` at
  2026-12-12T01:24:54Z.

Independent run-11 SHA-256 recomputation matched `verified.json` and summary
declarations: manifest `2549aac2…`, summary `93ad1e71…`, training log
`d9566233…`, results `c12134b2…`.

## 2. G-EQ v1.4 and gradient co-gate

### 2.1 What changed, and when

**VERIFIED.** Run 3 measured forward max|Δmargin| = **0.0214841** (k=1:
0.0136719; k=16: 0.0214841), exceeding the frozen 0.02 tolerance. Its manifest
records `passed=false`, Tier-1 selection, and the gradient gate as skipped.
v1.4 raised the forward tolerance to 0.05 (`SYNTHESIS-FREEZE.md:98-100`). The
run-3→run-4 payload diff changes `GE_EQ_TOLERANCE = 2e-2` to `5e-2`; it does
**not** introduce the gradient co-gate, which already existed in the run-3
payload. The freeze phrase “additionally requires … grad_gate_pass” is
therefore inaccurate as implementation history, although the final combined
rule is correct.

Chronology is prospective relative to execution: run 3 completed at
2026-12-09T17:15:37Z; v1.4 committed 28 minutes later; run 4 pushed at
17:48:55Z. No held-out result was used to choose 0.05: run 3 took the M1
execution-failure path and ran zero DAS fits.

### 2.2 Is 0.05 defensible?

**INFERRED, defensible only as a disclosed adaptive feasibility tolerance.**
The measured 0.02148 is 7.4% above 0.02, so the failure was marginal. The new
bound is 2.33× the observed maximum and remains much smaller than the frozen
full-effect floor 0.25 and observed run-11 full effect 0.5199. The gradient
probe is training-relevant and independent of the forward scalar bound.

Residual limitations:

- The tolerance was selected after observing the value it admits. Calling it
  simply “frozen” would overstate prospective control.
- Forward coverage is 20 pairs × 2 directions × k{1,16} = **80 comparisons**;
  gradient coverage is 5 pairs × 2 directions × k{1,16} = **20 comparisons**.
  These are small, non-stratified discovery heads, not broad numerical
  certification.
- Gradient agreement at 5 pairs/20 comparisons does not prove equivalence at
  every learned/off-manifold edit or across all k.

### 2.3 Did the co-gate actually operate?

**VERIFIED.** Run 3: forward fail → gradient skipped → Tier-1. Runs 4, 5, 7,
10, 11: forward 0.0214841 ≤0.05 and gradient pass with `cos_min=0.9999809`,
`rel_norm_diff_max=0.0063721`, n=20. Run 5 then failed the separate batched
probe with OOM and fell back to Tier-1, showing that a forward+gradient pass
was not sufficient to bypass execution safeguards. Run 11 retained Tier-2
end to end.

Focused verification executed with bytecode/cache writing disabled:
`python -m pytest -q -p no:cacheprovider tests/test_exp6_runner.py -k "m0_grad_gate or m0_geeq_boundary or m1_9h or m1_9 or freeze_v1_7 or freeze_v1_4"`
→ **6 passed, 67 deselected**. Tests cover pass, low-cosine fallback,
exception fallback, too-few-pairs fallback, the 0.03 boundary, and the 9 h
M1 gate. Existing implementation review (`final-07-geq.md`,
`final-18-m0.md`) finds only latent wrapper-hardening issues, not a reachable
fail-open path in the frozen run.

**Assessment:** the co-gate is real and fail-closed, not decorative. It
strengthens the case that v1.4 did not merely wave through a failed shim.
It does not retroactively make the 0.05 choice a priori.

## 3. M1 v1.7: 5.5 h→9.0 h

**VERIFIED.** v1.7 followed run 7's 6.897501 h projection at the 15-epoch
fallback and changed only the resource ceiling (`SYNTHESIS-FREEZE.md:117-118`;
`5d4fbc7` diff). It did not change epochs, ladders, steps, estimands, or
scientific gates. Run 7 completed at 2026-12-10T17:31:41Z; v1.7 committed 16
minutes later; run 8 pushed at 17:51:58Z. Runs 8 and 9 had already entered
training under the amended gate before run 11 was pushed.

The 12 h papermill limit is a plausible external justification for a 9 h
planning cap. However, 9 h is not an enforced runtime deadline, and v1.6's
“no v1.7 budget amendment” promise was followed by a gate amendment (not a
budget amendment) one run later. This is adaptive governance, not concealed
post-result editing.

**VERIFIED counterfactual:** rerunning the frozen `project_plan` at run-11
M0 rates with `max_hours=5.5` returns `execution_failure=true`, minimum
ladder B=3/S=5, epochs=15/360 steps, projected MUST **7.2129998 h**. Thus
run-11's ability to execute DAS depends materially on v1.7. Under the old
gate the honest outcome would have been execution-failure/untestable, not a
test of C_S.

**Assessment:** no evidence that 9.0 was chosen to manufacture SUPPORT. It is
a disclosed resource-gate relaxation after repeated feasibility failures,
and it should be reported as such.

## 4. Projection versus actuals, runs 3–11

“Actual” below is the sum of recorded phase timings where available. For
M1 execution-failure runs 3–7, training was skipped, so actual total is **not
comparable** to the projected full-training path; it only confirms the
short-circuit occurred. `UNKNOWN` means no raw summary/manifest was available
in the inspected run directory.

| Run | M0 / M1 record | Gate and projection | Actual / outcome | Evidence status |
|---:|---|---|---|---|
| 3 | Tier-1; fwd 0.02148>0.02; grad skipped; 7.53 s/step | 5.5 h; **33.147 h**, B3/S5, ep15 | 0.811 h measured phases; training skipped; EXECUTION_FAILURE | VERIFIED raw manifest/summary |
| 4 | Tier-2; fwd+grad pass; 3.0824 s/step | 5.5 h; **14.643 h**, B3/S5, ep15 | 0.747 h; training skipped; EXECUTION_FAILURE | VERIFIED raw |
| 5 | fwd+grad pass; batched probe OOM → Tier-1 | 5.5 h; **32.696 h**, B3/S5, ep15 | 0.857 h; training skipped; EXECUTION_FAILURE | VERIFIED raw |
| 6 | Tier-2; 2.43 s/step | 5.5 h; **8.27 h** | Training skipped; EXECUTION_FAILURE | Projection/outcome VERIFIED in report+ledger; raw summary UNKNOWN |
| 7 | Tier-2 padded; 1.9446 s/step | 5.5 h; **6.897501 h**, B3/S5, ep15 | 0.766 h; training skipped; EXECUTION_FAILURE | VERIFIED raw |
| 8 | Tier-2; 2.02551 s/step | 9.0 h; **8.777 h**, B5/S20, ep15 | ERROR at 7,787 s (~2.16 h), shuffled derangement infeasible; no full-path actual | VERIFIED log line 222 + error line 254 |
| 9 | Tier-2; 2.00083 s/step | 9.0 h; **8.862 h**, B5/S20, ep15 | ERROR at 7,894 s (~2.19 h), twin matching infeasible; no full-path actual | VERIFIED log line 225 + error line 260 |
| 10 | Tier-2; 2.18956 s/step | 9.0 h; **7.915409 h**, B3/S20, ep15 | **5.342 h**, 16 fits/5,760 steps, 27,392 records; artifact `COMPLETE`, `execution_failure=false`; all fits non-converged | VERIFIED raw |
| 11 | Tier-2; 2.06807 s/step | 9.0 h; **8.927936 h**, B5/S20, ep15 | **5.568 h**, 20 fits/7,200 steps, 23,296 records; COMPLETE; scientific FAILURE C_S | VERIFIED raw + independent hashes |

### 4.1 Run-11 arithmetic and calibration

**VERIFIED.** The 8.927936 h MUST total reproduces exactly:
capture 0.500173 + learned training 3.366366 + shuffled training 3.366366 +
MUST eval 1.667447 + utility 0.019389 + overlap 0.008194 h. The chosen ladder
is the deterministic first fit in the frozen enumeration, not an ad hoc
in-kernel choice. With SHOULD arms the projection is **8.986102 h**, leaving
only **50 s**, not the report's headline ~4 minutes (that is MUST-only:
4.32 min).

Actual phase timings sum to **20,043.239 s = 5.567566 h**, 3.360 h below the
MUST projection. Training was projected at 6.733 h but took 3.275 h (2.06×
overprojection). Capture, MUST eval, and utility pricing are close (roughly
within 2%); overlap overpricing is negligible in absolute terms.

**VERIFIED causes/bounds:** the projection prices 8 inner-validation
evaluations per fit at every 2 epochs, while executed Tier-2 fits record 4
evaluations at 4-epoch cadence; it prices no-grad inner-val forwards at a
fraction of the fwd+bwd step rate; and the M0 timing probe (2.068 s) exceeds
the effective executed rate (≤1.6375 s/step even if inner-val were free).
Exact separate inner-val and optimizer-step times are **UNKNOWN** because
they were not logged.

**Assessment:** the mispricing is conservative. It reduced B/S and disabled
`diffpca_shuffled`; it did not inflate runtime to force failure or hide an
overrun. Nevertheless, the tiny projected margin is not evidence of precise
budget modeling.

### 4.2 Run-10 status wording

**VERIFIED discrepancy:** `reports/06:296` labels run 10 “COMPLETE,
EXECUTION_FAILURE,” but its raw manifest/summary say `status=COMPLETE` and
`execution_failure=false`; all 16 fits and 5,760 steps executed. The intended
meaning is analytical untestability from the inner-val metric bug, not M1
execution failure. This should be relabeled to avoid conflating a scientific
selection failure with the M1 short-circuit. It does not alter run 11's
verdict.

## 5. Outcome-shopping / gate-gaming assessment

| Concern | Finding |
|---|---|
| G-EQ threshold chosen after seeing 0.02148 | **Yes, explicitly post-hoc.** Not a priori; acceptable only with disclosure and conditional/exploratory framing. |
| Gradient co-gate introduced to rescue Tier-2 | **No.** It already existed in run-3 code and is genuinely consulted; final acceptance is forward AND gradient AND surviving batched probe. |
| M1 ceiling raised after repeated feasibility failures | **Yes, explicitly adaptive.** External 12 h limit supports 9 h, but run-11 testability depends on it. Not a scientific-verdict threshold change. |
| Changes made after favorable held-out results | **No evidence.** v1.4 pre-run-4; v1.7 pre-run-8; runs 8/9 failed before held-out scoring; run 10 could not yield SUPPORT because no fit converged. |
| Favorable verdict obtained by amended gates | **No.** Final verdict is FAILURE F-CONTROL-MATCH; no SUPPORT/STRONG wording is licensed. |
| Projection manipulated to force failure | **No evidence.** Run-11 projection is arithmetically exact and conservative; actual runtime was 5.57 h under a 9 h gate. |
| Residual selective-flexibility risk | **Present.** Strict gates would have left DAS untestable; amended gates enabled a test that failed. A reader must not treat the amended run as if the original execution gates had been met. |

## 6. Findings and required reporting treatment

### S07-01 — MEDIUM — adaptive execution gates must remain explicit

The v1.4/v1.7 changes are transparent in the freeze and report, but wording
such as “all amendments … none touches … gate thresholds” is too broad if
read to include M0/M1. They do touch **execution** gate thresholds. Scope that
sentence to scientific verdict gates and say “execution gates v1.4/v1.7
changed adaptively before run-11 scoring.” Required; no code rerun needed.

### S07-02 — MEDIUM — M1 projection is miscalibrated and margin disclosure incomplete

Report MUST-only 4.32 min and with-SHOULD **50 s**; add actual 5.568 h versus
projected 8.928 h and the 2.06× training overprojection. Do not present the
4-minute margin as a meaningful safety margin. The current evidence supports
“passed under a conservative but miscalibrated projection.”

### S07-03 — LOW — correct implementation history of the gradient co-gate

The freeze says v1.4 “additionally requires” the gradient gate. Payload diff
shows the gate already existed; v1.4 changed the forward tolerance. Reword to
“retains/requires the existing gradient co-gate.” This avoids overstating a
safeguard introduced in response to run 3.

### S07-04 — LOW — distinguish run-10 analytical failure from M1 execution failure

Raw run-10 artifacts say `COMPLETE`, `execution_failure=false`, with all
training executed. Label it “COMPLETE but analytically untestable (inner-val
metric bug; all fits non-converged)” rather than M1 EXECUTION_FAILURE.

### S07-05 — INFO — preserve strict-gate counterfactual

At run-11 rates, the old 5.5 h gate projects a minimum **7.213 h** and takes
the execution-failure path. Under the old 0.02 G-EQ tolerance, Tier-2 would
not have been admitted. State that the DAS test, including its C_S failure,
is conditional on the disclosed amendments.

## 7. Bottom line

**No demonstrated outcome-shopping or gate-gaming.** The amendments are
post-hoc and feasibility-driven, not prospectively innocent, but they are
chronologically before the decisive scoring, leave the scientific gates
unchanged, operate with a genuine gradient co-gate, and culminate in a
negative verdict. The main integrity task is accurate disclosure: call the
execution-gate changes adaptive, correct the co-gate history, report both M1
margins and actual-vs-projected runtime, and distinguish run 10's analytical
failure from M1 execution failure.
