# AUDIT LENS 10 (M50) — exp6_runner phases 0–3 + M0/M1 (freeze §9.12)

**Check date:** 2026-12-09 (audit snapshot ~20:49 +05:30, runner re-verified 21:00 +05:30; files were edited concurrently by other fixes during this audit — see snapshot table; all citations below were re-verified against the snapshot hashes)
**Scope:** `src/bbq_jpp/exp6_runner.py` phases 0–3, M0 forward/gradient G-EQ gates, M1 `project_plan` ladders/steps freeze; adjacent `downstream.py` gate implementations and `scripts/build_kaggle.py` exp6 validator where they touch the same freeze. Read-only; no subagents; no Kaggle/API contact.
**Supersedes for this lens:** `research/exp6/audit-08-runner-m0m1.md` (mtime 20:14, predates the F6 fix) — its A08-1 BLOCKING (steps/ladder bypass) is **closed in current code** (see §3); do not cite audit-08's probe result against the current runner.

## Audited snapshot (VERIFIED, `stat` + sha256 at check time)

| File | mtime (+05:30) | sha256 |
|---|---|---|
| `src/bbq_jpp/exp6_runner.py` | 2026-12-09T20:56:22.58 | `c1649a6edc77d70cfc88de9f00653417d96759fd7cbb6af6fc35b27b2740712b` (re-verified after a concurrent +52 B edit at 20:56 touching unrelated record code; freeze/gate/phase logic and probe rejections unchanged — see §7) |
| `src/bbq_jpp/downstream.py` | 2026-12-09T14:15:24.62 | `8127d945a809dc33efd7673eee0f9e5eabada79e26abc8a7adaed8195425f865` |
| `scripts/build_kaggle.py` | 2026-12-09T20:42:33.99 | `66d532f4f6682ce3c4534b557c5fb33367d4e8d8208e22f21044957320b6c4db` |
| `tests/test_exp6_runner.py` | 2026-12-09T20:32:22.19 | `f0249013ab2caf8861a46b25f3c819c2bfa69c5cf1a3bc64a7fca0f6e8d113e0` |
| `research/exp6/SYNTHESIS-FREEZE.md` | 2026-12-09T14:20:35.84 | `de02307248ba52485802ceadc23455b14cd08caa04146e2e93ace58e853d4a06` |
| `research/exp6/audit-08-runner-m0m1.md` | 2026-12-09T20:14:53.72 | `d79129173e92a6f411bbf36f26b21b70c79c60a0a9a3f7cba820f19eb27d5777` |
| `build/kaggle/qj-exp6/config.json` | 2026-12-09T14:24:40.62 | canonical values present (see §3) |

## Verdict

**PASS (current code) with two MINOR residuals.** The audit-08 steps/ladder bypass is closed on every execution path (`main` → `parse_exp6_config` → `run_exp6` → `project_plan`): non-frozen `steps_per_fit`/ladders/grids are rejected before model load. G-EQ forward (`n≥20`, tol `2e-2`) and gradient (`n≥5`, `cos_min≥0.99`) gates fail closed to Tier-1 in the runner for every reachable downstream result. Phase order is correct: manifest (Phase 0) → discovery capture (1) → M0 (2) → M1 persisted to manifest (3) → held-out capture (4); no held-out outcome can feed M0/M1.

Residuals (both MINOR, neither reachable on the frozen run path):
1. `project_plan` as a standalone public function still accepts arbitrary explicit `steps_per_fit`/ladders/`epochs`/`max_hours` (direct-call bypass; the only in-`src` caller is `run_exp6`, which feeds parse-frozen values).
2. `_m0_grad_gate` would return Tier-2 on a hypothetical `cos_min=NaN` result (latent logic flaw; unreachable via the real `downstream.grad_equivalence_check`, which raises on non-finite gradients/cosines).

## 1. Freeze requirements (§9.12)

`SYNTHESIS-FREEZE.md:73` (item 12): "M0/M1 before held-out capture; G-EQ exceptions → Tier-1; G-EQ n≥20 enforced, tolerance 2e-2 logp…". Ladder/steps freeze basis: freeze §5 (`SYNTHESIS-FREEZE.md:44`, M1 ladder decisions by projection, epochs 50→30 fallback, >5.5 h ⇒ EXECUTION FAILURE), `SYNTHESIS-FREEZE.md:24-25` (shuffled B∈{10,5,3}, random S∈{20,10,5}), and erratum `SYNTHESIS-FREEZE.md:87`. Note the older §5 text at `:43` still says tolerance `1e-3`; item 12 (`:73`) and `downstream.py:930-935` explicitly supersede it with `2e-2` — documentation inconsistency only, code follows `2e-2` everywhere.

## 2. M0 gates — G-EQ forward and gradient

### 2.1 Forward G-EQ: n≥20, tol 2e-2 (PASS)

- Constants: `exp6_runner.py:238-239` (`GE_EQ_TOLERANCE = 2e-2`, `GE_EQ_MIN_PAIRS = 20`); mirrored in `downstream.py:119,123`.
- Runner cardinality: `exp6_runner.py:1809-1813` takes `discovery_pairs[:20]` and **raises** `Exp6RunnerError` if fewer than 20 exist (fail-closed, not a silent Tier-1 — stronger than the freeze minimum).
- Downstream cardinality (defense in depth): `downstream.py:986-990` raises before any forward if `n<20`; frames validated orthonormal `:970-982`; non-finite diffs raise `:1034-1036`.
- Gate decision: `exp6_runner.py:1877` — Tier-2 iff `geeq_max is not None and geeq_max <= GE_EQ_TOLERANCE`; exception (`geeq_result is None`) or numerical fail ⇒ Tier-1 with `fallback_reason` recorded (`:1853-1884` region). NaN `geeq_max` would also fall to Tier-1 here (`NaN <= tol` is False) — and is unreachable anyway since downstream raises on non-finite diffs.
- Probe pairs are the first 20 discovery pairs in frame order, frames at k∈{1,16} (`:1819`). Coverage caveat carried from audit-08 A08-5 (not stratified) — **INFERRED** minor, unchanged.

### 2.2 Gradient G-EQ gate: n≥5, cos_min ≥ 0.99 (PASS, one latent flaw)

- Constants: `exp6_runner.py:243-244` (`GRAD_EQ_COS_MIN = 0.99`, `GRAD_EQ_MIN_PAIRS = 5`).
- Wrapper `_m0_grad_gate` (`:1324`): fewer than 5 pairs ⇒ Tier-1 (`:1348-1360` region); probe exception ⇒ Tier-1 with exception class/message recorded (`:1360-1374`); `cos_min < 0.99` ⇒ Tier-1 (`:1384-1391`); else Tier-2 (`:1392`).
- Runner wiring: only a provisional Tier-2 (forward pass) runs the probe, on `geeq_pairs[:5]` (`:1892-1908` region); result + reason land in the manifest M0 record either way; forward-fail ⇒ gate recorded as skipped.
- Real downstream probe is fail-closed: missing/non-finite/zero gradients raise (`downstream.py:1146-1157`), non-finite cosine/rel-diff raise (`:1314-1317`), zero comparisons raise (`:1324-1325`), cosine clamped to [-1,1] (`:1309`). Expected `n` from the runner's inputs is 5 pairs × 2 directions × 2 ks = 20 directed comparisons.
- **MINOR (VERIFIED by inspection, unreachable in production):** in `_m0_grad_gate`, a hypothetical `cos_min=float('nan')` result gives `passed=False` (`:1378`) but `cos_min < GRAD_EQ_COS_MIN` is False, so execution falls through to `return "tier2", section, None` (`:1392`). The real downstream function cannot return NaN (raises first, above), so this is a wrapper-hardening nit (`math.isfinite` check / `not (cos_min >= threshold)`), not a live bypass. Related nit (carried from audit-08): wrapper records `n` (`:1382`) but never asserts `n==20`.
- The grad gate is an addition beyond the literal freeze text (freeze §9.12 mandates forward G-EQ only) but is strictly more conservative: it can only demote Tier-2→Tier-1, never promote. **INFERRED: acceptable, not a freeze violation.**

## 3. Steps/ladders freeze — audit-08 A08-1 status: CLOSED on the run path (F6)

### 3.1 Runner config freeze (VERIFIED by probe at snapshot hash)

`parse_exp6_config` (`exp6_runner.py:351`) now pins, fail-closed with `ValueError("…config freeze…")`:
- `steps_per_fit` is **None only** — any explicit int (incl. 0) rejected (`:413-423` region; comment explicitly cites "A08 BLOCKING"). Schedule is epochs-derived: `epochs * ceil(n_train/batch)`.
- `shuffled_ladder == [10,5,3]` and `random_ladder == [20,10,5]` **exactly** (`:234-235` constants; check `:425-437` region, `ladder != frozen_ladder` at `:432`) — subsets/supersets/duplicates/reorderings rejected; no sort/dedup normalisation on this path.
- Also exact: `ks` (`:388-394`), `restarts==3` (`:396-401`), initial `epochs==50` (`:406-411`; 30 exists only inside `project_plan`), frozen counts 256/128/512/128 (`:443-453`), pilot pins (`:330-348,454`).

Local probe (this audit, current code): `steps_per_fit=1`, `=0`, `shuffled_ladder=[3]`, `=[3,10,5]`, `random_ladder=[20,10]` all **REJECTED** (`ValueError`); canonical `{steps_per_fit: None, shuffled:[10,5,3], random:[20,10,5]}` accepted with `epochs=50`.

### 3.2 Execution path cannot bypass parse

- `main()` parses **before** model load: `exp6_runner.py:2809` (`parse_exp6_config`) precedes `load_real_model` `:2810` — a bad config dies before any GPU work.
- `run_exp6` re-parses unconditionally: `:1651` (`cfg = parse_exp6_config(config, …)`), so even a direct library caller cannot smuggle a raw config past the freeze.
- The sole in-`src` `project_plan` call (`:2001-2019`, grep-verified: only definition `:838` + this call) feeds post-parse values: `epochs=int(cfg["epochs"])`, `steps_per_fit=cfg["steps_per_fit"]` (forced `None`), frozen `ks`/`restarts`/ladders, real frame counts.
- With `steps_per_fit=None`, `project_plan`'s epochs candidates are auto-derived only: `[(50, 50·steps_per_epoch), (30, 30·steps_per_epoch)]` (`:1013-1025` region; explicit-steps branch at `:1013` is unreachable from `run_exp6`). Effective schedule actually trained with comes from the plan: `steps_cfg = int(plan["steps_per_fit"])` (`:2096`), passed to both tier trainers.
- Builder (defense in depth, F6 second half): `_validate_exp6_config_pins` (`scripts/build_kaggle.py:332-419`) now requires exact `ks` (`:384-393`), `epochs==50`/`restarts==3` when present (`:394-403`), `steps_per_fit` None-if-present (`:404-409`), frozen counts incl. `utility_items` (`:374-383`). **Gap:** builder does not check `shuffled_ladder`/`random_ladder` (no matches in file) — a ladder-gamed payload would build and push, then die at runner parse on Kaggle (fail-late, cannot execute). MINOR.

### 3.3 Residual: `project_plan` direct-call API (MINOR)

`project_plan` itself (`:838` ff.) still accepts explicit `steps_per_fit` (`:950`, positivity only), sorts/dedups arbitrary ladders (`:955-957`), arbitrary `epochs`/`ks`/`restarts`/`max_hours`/counts. Probe: `project_plan(0.17, 0.4, counts=SMALL, steps_per_fit=1, shuffled_ladder=[3], random_ladder=[5])` ⇒ `steps_per_fit=1, epochs=50, execution_failure=False` — the exact audit-08 repro, still valid **as a pure-function call**. The existing test suite even pins this behaviour (`tests/test_exp6_runner.py`, `test_config_freeze_steps_per_fit_none_and_exact_ladders`, asserting the explicit-steps path "still exists internally in project_plan only"). Since the only production caller feeds parse-frozen values (§3.2), this is an API-surface residual, not an execution bypass. **INFERRED severity: MINOR** — recommend pinning inside `project_plan` too (or `_`-privatising the explicit-steps branch) before any future non-`run_exp6` caller exists.

### 3.4 Current payload

`build/kaggle/qj-exp6/config.json` (mtime 14:24, predates F6) already carries canonical values (`steps_per_fit: null`, ladders `[10,5,3]`/`[20,10,5]`, `ks=[1,2,4,8,16]`, `epochs=50`, `restarts=3`) — **VERIFIED**. Note its embedded runner hash predates F6; any re-push must rebuild so the payload carries the freezing runner (the payload config itself is compliant either way).

## 4. Phase order 0–3 and held-out capture (PASS)

- **Phase 0** (`:1669` ff.): frame/subsets/token-diff audit, `manifest_exp6.json` written (`:1735-1736` region) before any capture/scoring in `run_exp6`. (Docstring "before model load" is still stronger than reality for the `main` path — model loads at `:2810` before `run_exp6` — but the load-bearing ordering, manifest before held-out scoring, holds; carried from audit-08 A08-6.)
- **Phase 1** (`:1792`): discovery finals + train/innerval `h24` only. No held-out pair is captured or scored here.
- **Phase 2 / M0** (`:1808`): forward G-EQ (§2.1), gradient gate (§2.2), tier probes; M0 record persisted via `_update_manifest_execution` (`:1998` region) before M1.
- **Phase 3 / M1** (`:2000-2032`): `project_plan` from measured capture/step rates + actual counts; plan + `execution_failure` flag written to the manifest (`:2021-2032`) and only then…
- **Phase 4** (`:2035`): held-out capture begins. **VERIFIED:** no code path reads a held-out margin/outcome before the M1 manifest write; M1 inputs are discovery-side counts and M0-measured rates only. Deterministic given identical inputs (pure function + recorded rates).
- Cosmetic: `_phase_done("phase2_m0")` fires at `:1870` (old numbering; before the gradient gate/probes), so `phase_timings_sec.phase2_m0` understates true M0 wall-clock and `phase3_m1_projection` absorbs the probes. Timing-label nit only; does not affect decisions (projection uses measured rates, not phase timings).

## 5. M1 decision logic (unchanged from audit-08 A08-3/A08-4, spot-verified)

Decision order in `project_plan`: epochs 50→30, shuffled-ks all→{4,8}, B descending, S descending, first MUST total ≤5.5 h wins, SHOULD arms greedy (`:1026-1067` region); no fit ⇒ minimum ladder + `execution_failure=True`. Projection remains an estimate, not an upper bound (40-capture G-EQ allowance at `:975` region vs actual ~200 probe forwards; Tier-2 probe excludes QR/optimizer overhead; overlap `0.05 s/pair` unmeasured; no elapsed-time subtraction) — audit-08 A08-3 stands **INFERRED/VERIFIED** and is out of this lens's freeze question. The steps/ladder *freeze* does not change these arithmetic caveats.

## 6. Findings summary

| # | Severity | Finding | Status |
|---|---|---|---|
| L10-1 | — (closed) | Audit-08 A08-1: arbitrary `steps_per_fit`/ladders reached a `COMPLETE` protocol | **CLOSED** in runner parse + builder (steps/ks/epochs/restarts); run-path probe-verified (§3.1–3.2) |
| L10-2 | MINOR | Builder does not validate `shuffled_ladder`/`random_ladder`; gamed payload builds/pushes, dies at Kaggle runner parse (fail-late, cannot execute) | Open (§3.2) |
| L10-3 | MINOR | `project_plan` public API still accepts explicit steps/ladders/epochs (audit-08 repro still works direct-call); unreachable from `run_exp6`/`main` | Open (§3.3) |
| L10-4 | MINOR | `_m0_grad_gate` returns Tier-2 on hypothetical NaN `cos_min` (`:1378` vs `:1384`/`:1392`); unreachable via real downstream (raises on non-finite) | Open, latent (§2.2) |
| L10-5 | INFO | `phase2_m0` timing stamp fires before grad gate/probes; timing mislabel only | Open (§4) |
| L10-6 | INFO | Freeze doc §5 (`:43`) still says tol `1e-3`; superseded by §9.12 `2e-2` (`:73`), code consistent at `2e-2` | Doc nit (§1) |

## 7. Verification performed

- **VERIFIED:** read current `parse_exp6_config`, `project_plan`, `_m0_grad_gate`, `run_exp6` phases 0–3/4 boundary, `downstream.equivalence_check`/`grad_equivalence_check`, builder `_validate_exp6_config_pins` at snapshot hashes above.
- **VERIFIED (probe, current code):** non-canonical `steps_per_fit` (0, 1) and ladders (`[3]`, `[3,10,5]`, `[20,10]`) rejected by `parse_exp6_config`; canonical accepted. Direct `project_plan(steps_per_fit=1, …)` still returns a non-failure 1-step plan (L10-3).
- **VERIFIED:** `pytest tests/test_exp6_runner.py::test_config_freeze_steps_per_fit_none_and_exact_ladders` — 1 passed (run pre-restart against the 20:32 test file; test file unchanged since, hash above). Full suite not re-run in this lens.
- **VERIFIED:** grep — sole in-`src` `project_plan(` caller is `run_exp6:2001`; builder has no ladder validation; payload config canonical.
- **UNKNOWN:** actual M0 measurements / M1 rung on any live kernel (no Kaggle contact in this audit); whether F6's runner hash has been rebuilt into a payload since the 14:24 build.

**Bottom line:** audit-08's blocking bypass is genuinely fixed for execution — a weakened-steps or reshaped-ladder config now raises in `parse_exp6_config` before model load on every entry path. Remaining items are defence-in-depth (builder ladder check, `project_plan` API pin, grad-gate NaN hardening), none of which can alter a run launched through `main`/`run_exp6` with the snapshot code.
