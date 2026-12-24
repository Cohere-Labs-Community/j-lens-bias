# FINAL AUDIT 18 — Runner M0 (G-EQ, grad gate, batched probe)

**Check date:** 2026-12-12
**Scope:** Decision logic, exception fallbacks, and recorded `m0` sections for the three M0 gates in `src/bbq_jpp/exp6_runner.py` (`run_exp6` Phase 2, `_m0_grad_gate`, `_m0_tier2_batched_probe`), with gate internals in `src/bbq_jpp/downstream.py`. Read-only; no subagents; no Kaggle contact. Snapshot HEAD `6d5eb44` (git log at audit start).
**Supersedes for this lens:** `audit-08-runner-m0m1.md` A08-5 and `m50-10-phases-m0m1.md` §2 (tol now 5e-2 not 2e-2; grad NaN flaw L10-4 now closed via `grad_gate_pass` delegation — see F2 for what remains).

## Verdict

**PASS with MINOR latent residuals; no BLOCKING issue reachable on the frozen run path.**

The tier chain is fail-closed at every reachable branch: forward G-EQ → gradient gate → batched probe, each demoting Tier-2→Tier-1 with the reason recorded, and the Tier-1 probe then pricing M1. All three fallback routes are not only in code but in recorded artifacts: run-3 forward-fail → Tier-1, run-5 batched-probe OOM → Tier-1, COMPLETE run `7fc40255…` Tier-2 end-to-end (evidence §4). Residuals are wrapper-hardening on return values the real downstream functions cannot produce (F1–F2), recording completeness (F3–F4), and probe-semantics/doc nits (F5–F6).

## 1. Decision logic (VERIFIED by inspection)

Constants: `GE_EQ_TOLERANCE = 5e-2`, `GE_EQ_MIN_PAIRS = 20` (`exp6_runner.py:268-269`, mirrored `downstream.py:187,198`); grad thresholds `GRAD_GATE_COS_MIN = 0.99`, `GRAD_GATE_REL_NORM_DIFF_MAX = 0.5` (`downstream.py:193-194`); `BATCH_PAIRS = 8` (`exp6_runner.py:279`).

| Stage | Condition | Result |
|---|---|---|
| Cardinality | `< 20` discovery pairs (`:2445-2449`) | **Raise** `Exp6RunnerError` — crash, manifest stays Phase-0-only, no tier recorded. Stronger than Tier-1 fallback; honest fail-closed. |
| Forward G-EQ | exception from `equivalence_check` (`:2458-2463`) | Tier-1; `exception_class/message` in `geeq` section (`:2497-2499`), `fallback_reason` (`:2518-2522`); grad recorded skipped (`:2547-2554`). |
| Forward G-EQ | `max > 5e-2` (or hypothetical NaN: `NaN <= tol` is False) | Tier-1 (`:2515`), reason `:2524-2528`. Real downstream raises on non-finite diffs (`downstream.py:1678-1679`) → exception route above. |
| Forward G-EQ | `max <= 5e-2` (inclusive boundary, `:2495,:2515`) | Provisional Tier-2 → grad gate on first 5 G-EQ pairs (`:2537-2545`). |
| Grad gate | `grad_gate_pass` True: finite, non-bool numerics, `cos_min >= 0.99` **AND** `rel_norm_diff_max <= 0.5`, both inclusive (`downstream.py:1821-1839`) | Tier-2 kept. |
| Grad gate | gate False / probe exception / `<5` pairs (`exp6_runner.py:1537-1543,1549-1557,1575-1585`) | Tier-1 with reason. `<5` is dead code on the run path (caller guarantees ≥20, `:2539`). |
| Batched probe | success | Tier-2; rate = total accumulated elapsed, no ×16 scaling (`:2600-2605`, probe `:1871`); `project_plan` consumes it directly as one-step=`BATCH_PAIRS` pairs (`:996,1042-1054`). |
| Batched probe | **any** `Exception` incl. `_ensure_h24` capture failure and OOM (`:2574-2599`) | Tier flips to Tier-1 same block; sparse failure `rerun_probe` recorded; Tier-1 probe below prices M1. |
| Tier-1 probe | tier1 final: one pair ×2 directions repeated to 16 items, `k=min(8,d)`, one real `train_das_tier1` step (`:2613-2656`) | `rerun_sec_per_step = tier1_sec_per_step` (`:2653`); **unguarded** — failure propagates (F4). |

- `rerun_sec_per_step` is bound on every path reaching M1 (batched success `:2579`, Tier-1 `:2653`) — VERIFIED by tracing both branches; annotation-only declaration at `:2558` never leaks into `project_plan`.
- Wrong-path dispatch is fail-closed: `downstream_fn_tier1` always raises, `make_downstream_fn[_batched]` require `tier2` (`:1589-1660`); `_fit_das` branches strictly (`:1702-1735`).
- Probe pairs are nested heads of the discovery list — first 20 (G-EQ), first 5 (grad), first 8 (batched) — in frame order, not stratified by category/template/length. Coverage caveat carried from audit-08 A08-5; cardinality freeze satisfied.
- Batched probe internals (`:1738-1871`): ≥`batch_pairs` required else `ValueError` → caller fallback; per-slice tensor/shape/floating/finite validation before backward (`:1831-1846`); post-checks leaf grad exists/finite and elapsed finite ≥0 (`:1848-1855`). Induced order (neg-base then nonneg-base per pair, `:1801-1809`) matches `das_train._batched_directed_margins` (`das_train.py:1308-1318`).

## 2. Findings

### F1 — MINOR (latent): malformed gate *results* crash instead of falling back
The `try` in `_m0_grad_gate` wraps only the probe call (`:1544-1548`). Post-processing at `:1561-1573` calls `result.get(...)` outside any handler. **VERIFIED by probe** (fake `grad_equivalence_check`): `None`/`str` results → `AttributeError: 'NoneType'/'str' object has no attribute 'get'` propagates — no Tier-1 fallback, manifest M0 never persisted. Same class in `run_exp6`: `geeq_result["max_abs_margin_diff"]`/`["per_k"]` extraction (`:2471-2476`) sits outside the G-EQ `try`. Unreachable via real downstream (dict with float values guaranteed), hence MINOR — but the docstring claim “a probe exception falls back” (`:1521-1522`) is only true for exceptions *raised by* the probe, not malformed returns.

### F2 — MINOR (latent): grad wrapper trusts `n`/presence; bool recording misleading
**VERIFIED by probe** against current code:
- `{"cos_min":1.0,"rel_norm_diff_max":0.0,"n":1}` → **tier2** (n never checked). Real `grad_equivalence_check` yields n=20 for the runner's inputs (5×2k×2dir, `downstream.py:2024-2029`) and raises on 0 (`:2022-2023`), so unreachable in production; carried nit from m50-10 §2.2/audit-08.
- Missing `cos_mean` → tier2, recorded `cos_mean=None` (gate doesn't need it; harmless).
- `cos_min=True` → correctly tier1 (`grad_gate_pass` excludes bool, `downstream.py:1825-1831`) **but** recorded `cos_min=1.0`; `rel_norm_diff_max=False` → tier1, recorded `0.0` — wrapper `isinstance(...,int)` admits bool (`:1562-1566`). Decision right, recorded section unfaithful for such inputs.
- Closed since m50-10: NaN/`inf` cos or rel → tier1 (probe VERIFIED; `math.isfinite` in `grad_gate_pass:1835-1836`). The m50-10 L10-4 NaN fall-through is **fixed**.

### F3 — MINOR (recorded sections): per-pair G-EQ diffs dropped
`equivalence_check` returns 80 `per_pair_diffs` records (`downstream.py:1684-1702`; asserted in `test_downstream.py:463,476`), but the runner keeps only max/per-k/n (`exp6_runner.py:2472-2496`). Which pair/k/direction drove the max is unrecoverable from manifest/summary artifacts — limits post-hoc diagnosis exactly when the gate is marginal (e.g. run-3's 0.0215).

### F4 — MINOR/INFO (persistence & timing attribution)
- `_update_manifest_execution(...m0...)` fires only at `:2657`, after **all** probes including the unguarded Tier-1 probe (`:2648-2652`). A Tier-1-probe crash/OOM-kill loses the in-memory G-EQ+grad+batched-failure record; disk manifest remains Phase-0. Crash is honest (no fallback below Tier-1), forensic loss is the issue. stdout `[exp6] M0 tier=…` print (`:2659-2668`) is likewise after persistence.
- `_phase_done("phase2_m0")` at `:2508` precedes the grad gate (`:2537`) and both step probes (`:2560+`); their time lands in `phase3_m1_projection` (done `:2721`). Recorded `phase_timings_sec.phase2_m0` therefore understates M0 (carried from m50-10 L10-5). Decisions unaffected — `project_plan` uses measured rates, not phase timings.

### F5 — INFO (batched probe semantics)
The probe times reruns on **clean source finals** as edited rows (`:1805,1808,1810-1812`), not interchange-edited vectors, and its section records no frame/k. `passed=True` means “timing step ran and backpropagated”, **not** equivalence — equivalence is solely the §1 G-EQ+grad chain; the probe's only decision effect is exception→Tier-1. Single timing sample on the first 8 pairs (warmup-inclusive, `T`-distribution unrepresentative): rate noise flows straight into M1 (known planning-rate caveat, x2-runtime lens). `elapsed == 0` is accepted (`:1854` rejects `<0` only) and `project_plan` accepts a 0 rate (`:984-986`) — real `perf_counter` over GPU work is >0, latent only. Legacy keys `rerun_sec_per_call_probe`/`rerun_sec_per_step_probe` both hold the **total** accumulated-step seconds (`:2603-2604`; recorded equal 2.068… in `7fc40255…`) — “per_call” must not be read as per-microbatch (that is `rerun_sec_per_microbatch_call`, `:1867`).

### F6 — INFO (doc/constants drift)
- Probe docstring: “`MICROBATCH_PAIRS` = 2” (`:1760`) — stale; actual `das_train.MICROBATCH_PAIRS = 4` (`das_train.py:151`, freeze v1.6 §14). Code reads the constant dynamically and recorded sections carry the true value (run6 recorded 2 under §13; later runs record 4), so behaviour/records are right, prose is not.
- Runner `GRAD_EQ_COS_MIN = 0.99` (`:273`, exported) is **unused in the decision** (grep: only decl + `__all__`); the binding threshold is downstream's, recorded from downstream at `:1530-1531`. Both are 0.99 today — two sources of truth, drift risk only.
- `capture_sec_per_item_first20` is the discovery-wide capture average (`:2440-2442`), identical to `capture_sec_per_item_discovery` (`:2503-2504`; recorded equal in every inspected run) — misnamed alias, value itself is the M1 capture rate numerator input at `:2672-2674`.

## 3. Recorded `m0` sections — schema inventory (VERIFIED in code + artifacts)

Top-level `m0_record` (`:2500-2507` + mutations): `n_pairs_timed`, `n_geeq_pairs`, `capture_sec_per_item_first20/_discovery`, `qr_sec_per_step_d16`, `geeq`, `tier`, optional `fallback_reason`, `grad_equivalence`, `rerun_probe`/`rerun_sec_per_*_probe` (Tier-2 path only), `tier1_sec_per_step_probe`/`tier1_probe_items`/`tier1_probe_k` (Tier-1-final only). Persisted to manifest at `:2657` and again with M1 at `:2697-2708`; mirrored in summary as both `m0` and `geeq` (`:3503-3504`). Manifest `execution.m0` ≡ summary `m0` VERIFIED equal in run `7fc40255…`.

Schema variants (consumers must tolerate all):
- `geeq`: `{max_abs_margin_diff, n_directed_comparisons, n_pairs, per_k{max,n}, tolerance, passed}` + optional `exception_class/message`. On exception: max `None`, `n=0`, `per_k={}`, `passed=False`.
- `grad_equivalence` **run**: `{passed, n_pairs(=5 supplied), min_pairs, cos_min_threshold, rel_norm_diff_max_threshold, cos_min, cos_mean, rel_norm_diff_max, n(directed)}`; **exception/too-few**: same base with `cos_*=None, n=0` (+exception keys on exception); **skipped** (forward-fail): `{passed:None, skipped:True, reason, n_pairs:0, thresholds}` — missing `cos_min/cos_mean/rel/n/min_pairs` keys.
- `rerun_probe` **success**: `{kind:batched, passed, accumulated, batch_pairs, microbatch_pairs, microbatch_directed_items, n_microbatches, n_pairs, n_directed_items, layer, rerun_sec_per_microbatch_call, rerun_sec_per_accumulated_step, rerun_sec_per_step}`; **failure**: only `{kind, passed:False, exception_class/message, batch_pairs, microbatch_pairs, n_directed_items}`; **absent entirely** when Tier-1 was selected before the probe (e.g. run-3 `380d9ab4…`). Legacy payloads (run-4 `9341c5e1…`) lack `rerun_probe` altogether.
- `fallback_reason` present only when final tier is Tier-1; absent (not null) on Tier-2 finals.

## 4. Recorded-run evidence (VERIFIED by extraction from `runs/**/summary_run.json`)

| Run dir (short) | Status/tier | G-EQ (max≤tol?) | Grad | Batched probe |
|---|---|---|---|---|
| `380d9ab4…` (run-3, tol 0.02 era) | EXECUTION_FAILURE / tier1 | 0.02148 > 0.02 fail; `per_k` n=40+40 | skipped section | — (Tier-1 priced) |
| `0bcfc17e…` | EXECUTION_FAILURE / tier1 | 0.02148 ≤ 0.05 pass | pass cos 0.99998 / rel 0.0064 / n=20 | **OutOfMemoryError → tier1**, sparse failure section + Tier-1 probe keys |
| `9341c5e1…` (run-4) | EXECUTION_FAILURE / tier2 | pass | pass | legacy keys only, no `rerun_probe` |
| `625607e3…`, `run10-cli-output`, `7fc40255…` (latest COMPLETE) | tier2 | pass (same 0.02148) | pass | success, `microbatch_pairs=4, n_microbatches=2`, ~1.9–2.2 s/step |

Identical G-EQ/grad numbers across runs confirm determinism of the sampled pairs/frames; the variation is entirely in the probe stage — exactly as the code predicts.

## 5. Tests & verification performed

- **VERIFIED (probe, current code):** `_m0_grad_gate` edge cases — NaN/inf → tier1; bool cos/rel → tier1 with misleading recorded 1.0/0.0; `n=1` pass → tier2; missing `cos_mean` → tier2; `None`/`str` result → uncaught `AttributeError` (F1/F2).
- **VERIFIED (inspection):** §1 decision table, probe slicing/validation, `_fit_das`/callable fail-closed dispatch, `project_plan` tier pricing (`:987-996`), persistence points (`:2657,2697-2708,3503-3504`).
- **VERIFIED (artifacts):** §3/§4 schema variants and equality checks above.
- Existing coverage noted, not re-run this lens: grad-gate fake tests `test_exp6_runner.py:1063-1155` (note `:1118-1155` boundary test *mirrors* `run_exp6` logic rather than exercising it — run-path boundary itself is inspection-only), batched-probe fake-clock/chunking tests `:1668-1748,1757-1805`, `grad_gate_pass` unit tests `test_downstream.py:947-991`. Full suite status **UNKNOWN** in this lens (import-heavy; prior suite evidence is stale per m50-10 snapshot rule).

## Bottom line

On every path the real downstream functions can actually take, M0 accepts Tier-2 only through forward ≤5e-2 **and** grad cos≥0.99+rel≤0.5 **and** a surviving batched probe, demoting to Tier-1 with a recorded reason otherwise — and the recorded runs show each branch firing as coded. Fix F1/F2 (validate mapping + `n` + bool-excluded recording in the wrapper) and F3/F4 (record `per_pair_diffs`; persist `m0` before the Tier-1 probe; move the `phase2_m0` stamp) before the next confirmatory push; none of them can change a decision on the current frozen path.
