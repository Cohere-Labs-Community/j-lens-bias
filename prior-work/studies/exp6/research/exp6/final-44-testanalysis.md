# Final audit lens 44 — `test_exp6_analysis.py` + `test_exp6_data.py` oracle quality

- **Check date:** 2026-12-12
- **Repository revision:** HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`; both audited test files clean vs HEAD (`git status --porcelain` empty for them)
- **Snapshot SHA-256:** `f2353f1b…223` `tests/test_exp6_analysis.py` (1736 lines, 72 test functions), `d639d187…535bf` `tests/test_exp6_data.py` (1030 lines, 24 test functions)
- **Scope:** oracle quality of the two files, focused on (a) boundary negatives for frozen gates (audit-16 A16-03, prior status in `m50-42-testanalysis.md`), (b) bootstrap determinism pins. Production references: `src/bbq_jpp/exp6_analysis.py`, `src/bbq_jpp/exp6_data.py`.
- **Mode:** read-only audit; no subagents; only this report was created. No production bug is asserted; findings are coverage/oracle gaps unless marked VERIFIED-by-execution.

## Execution evidence (VERIFIED)

```text
$env:PYTHONPATH='src'; python -m pytest tests/test_exp6_analysis.py tests/test_exp6_data.py -q
101 passed in 116.82s (0:01:56)
```

- Breakdown: 77 analysis (72 functions; `test_tier1_never_backfilled_from_eval_records` parametrized over 6 cells) + 24 data = 101, matching the run.
- The shell wrapper reported exit 1 because PowerShell wrapped the unrelated langsmith/Pydantic-3.14 stderr warning as a `NativeCommandError`; pytest itself printed `[100%]` and `101 passed`. Not a test failure.
- Auditor probes (executed, not part of the suite): `summarize(make_dataset(), n_boot=50)` twice → identical dicts; reversed record order → identical dict; same for `make_large_dataset()`. Production bootstrap is deterministic and order-invariant today — the suite simply does not enforce it (§3).

## Verdict summary

| Lens | Disposition |
|---|---|
| A16-03 boundary negatives (analysis gates) | **NARROWED but STILL OPEN (P1).** Epsilon-helper unit pins + one e2e L case + rung-2 exact-0.10 are real progress since m50-42. Exact-equality e2e negatives are still missing for D, C_R, C_S, G_R, G_S, C_D, V, TW-value/count, T; G_S still has no isolated failure. |
| STRONG veto isolation | **Partially closed (P1→P2).** LOCO-undefined and converged-restart-coverage vetoes now have isolated negatives. Theta-CI, paired-diff-CI, invalid-fraction, defined-LOCO<0.50, and complete-coverage converged-f8<0.50 still lack one. |
| Bootstrap determinism pins | **Weak (P2), unchanged since m50-42.** Only signature/accounting pins; no literal seed, no repeat-equality, no order-invariance, no literal CI. Production passes auditor probes today. |
| Data-side boundaries + determinism | **Boundaries VERIFIED strong** (incl. new literal-anchored 192/256/128 pins); per-function reversed-input invariance still gap (P3, carried). |

## 1. A16-03 current state — what changed since m50-42 (VERIFIED)

New coverage in the current snapshot that m50-42 did not have:

- **Epsilon-gate unit pins** (`test_gate_epsilon_boundaries_and_exact_float_f`, `:1529-1550`): imports production `_gate_pass_f_ge/_gate_pass_f_le/_floor_pass` and asserts, for test-side literal taus 0.80/0.30/0.25, pass at `tau∓5e-13` and fail at `tau∓2e-12`. Plus one e2e case: `f_L = 0.80-2e-13` (full Δ=1, learned Δ=`0.80-2e-13`, literal F tuples) → L passes, verdict SUPPORT.
- **Rung-2 exact boundary** (`:1553-1563`): `unknown_delta=0.10` → margin `0.10000000000000003` passes the inclusive ≤+0.10 gate within 1e-12. Closes the rung-2 unknown-margin row from m50-42.
- **STRONG negatives added:** converged-restart coverage gap withholds STRONG (`:1327-1354`, asserts `all_converged_restarts_f8_ge_0_50 is False` with per-category missing counts); LOCO undefined drop withholds STRONG (`:1483-1522`, `loco_min_f8 is None`, `loco_all_defined is False`).
- **Tail-view negatives** (`:1423-1476`): eval rep-99 cannot flip T; incomplete control replicates excluded and counted — genuine negative oracles for the m50-28 fix.
- **Tier-1 backfill parametrize** (`:1288-1320`): each of the 6 required control cells removed + eval substitute → Tier-1 empty with exact reason counts. Denominator-exact, not threshold-exact.
- **Literal rung-2 unknown margin** (`:1634-1666`): hand-mutated `logp_target_abs` values (±0.5) with hand-computed orientation (+0.5 adverse blocks / −0.5 licensed). Partially de-couples the flips oracle from the builder-derived `unknown_delta` encoding noted in m50-42.

Why A16-03 is narrowed but not closed: all of L (`:2161`), C_R/C_S (`:2168-2169`), G_R/G_S (via `_ge_eps`, `:2175`), C_D (via `_le_eps`, `:2193`), V (`:2203`), TW-value (`:2231`), D-floor (`:2142`), STRONG loco/converged (`:2576,2588`) funnel through the three epsilon helpers (`exp6_analysis.py:1897-1917`, `value >= tau - 1e-12` etc.). The unit pin therefore catches tolerance removal/widening mutations *inside* the helpers for any gate. It does **not** catch:

1. **Exact-equality inclusivity.** No assertion sits exactly at `tau`, `tau-1e-12`, or `tau+1e-12`. Mutating `>=`→`>` *inside* a helper survives: at `tau-5e-13` both operators pass; at `tau` both pass.
2. **Per-gate wiring bypass.** If one gate were rewired to a raw `>= tau` comparison, the helper unit tests still pass; only L has an e2e eps case. C_R, C_S, G_R, G_S, C_D, V, TW wiring mutations survive.
3. **Non-helper comparisons.** D's CI-lo `> 0` (`:2144`), V's `cat_full > 0` (`:2203`), TW count `n < 24` (`:2230`), T's strict `>` tails (`:2253-2254`), and `_tail_stat`'s `>= 10` method switch (`:1330`) have no equality/edge test at all.

## 2. Per-gate inventory (VERIFIED by grep + read; current snapshot)

| Gate (frozen rule) | Best existing test | Exact-boundary negative? |
|---|---|---|
| D: full ≥0.25 (`_floor_pass`) and lo-CI >0 (`:2138-2145`) | 0.2 fail (`:482-494`), 2.0/1.0 pass | **No** 0.25-exact e2e; no lo-CI = 0/straddle case; no literal CI bound anywhere |
| L: f8 ≥0.80 | e2e `0.80-2e-13` pass (`:1541-1550`); 0.9 pass, 0.65/0.45 fail | **Partial** — inside-eps e2e only; no exact-0.80 float, no outside-eps (`0.80-2e-12`) e2e failure |
| C_R/C_S: f ≤0.30 | 0.1/0.05 pass; 0.4/0.6 fail | **No** e2e 0.30-exact or ±eps (helper tau=0.30 unit pin only) |
| G_R: gap ≥0.5·full | fail 0.6 vs 1.0 (`:505-525`); pass 1.6/1.7 | **No** equality `gap == threshold` e2e |
| G_S: gap ≥0.5·full | pass value 1.7 only (`:434`); grep: no `G_S` pass-is-False assertion in file | **No isolated failure exists.** Shared `_gap_fields` (`:2171-2187`) mitigates operator mutation, but a `gs_pass = gr_pass` wiring swap survives: in every fixture G_R/G_S pass flags coincide (controls symmetric). Fixture needed: learned Δ1.8, full 2.0, random Δ0.0 (gap 1.8 pass), shuffled Δ0.9 (gap 0.9 < 1.0 fail) |
| C_D: f_D ≤ f_L−0.20 | 0.5 pass vs thr 0.7; 0.75 fail (`:595-601`) | **No** equality `f_D == f_L-0.20` case |
| V: per-cat full>0 & f8≥0.50 | fail only via single-category presence (`:1038-1045`) | **No** per-cat f8=0.50-exact / just-below-with-pooled-pass; no `fullCat == 0` strictness case |
| TW: f8≥0.50 if ≥24 twin-free (`:2230-2231`) | 24 twin-free pass (`:448-462`), 24 single-category capped (`:668-698`), 0.2-value fail at 24 (`:638-665`) | **Partial count only.** **No 23-twin-free case** (grep: none), no f8=0.50-exact. Mutating `< 24`→`<= 24` or `< 25` survives one-sidedly |
| T: learned > tails, strict (`:2249-2255`); q95 iff ≥10 reps (`:1324-1332`) | 1.8>0.2 pass; 1.8<10 fail; max-method at 5 reps (`:604-615`); fragile at 1 rep (`:618-625`); 10-rep large fixture `fragile_tail is False` | **No** equality `learned == tail` (must fail); **no 9-replicate case.** At 10 reps with identical per-rep deltas, q95==max so the `>=10`→`>=9` mutation is invisible; only the `>10` direction is caught via the fragile flag |
| Subtypes | f16 0.9 vs 0.3; f8 0.45/0.2 interior | **No** exact 0.80 / 0.50 subtype-boundary cases |
| Rung-2 (secondary) | denom 16 (<20), flip 0.0, utility None; exact unknown=0.10 now (`:1553`) | **No** denom=20 exact, no flip=0.30 exact |

**STRONG vetoes** (`strong_components`, `exp6_analysis.py:2579-2627`): isolated negatives now exist for degenerate-CI (`:465-479`), fragile-tail (`:618-625`), twin-cap (`:628-634,:668-698`), converged-coverage (`:1327`), loco-undefined (`:1483`). **Still no isolated negative** for `theta_0_5_lower_ci_gt_0`, `paired_diff_{random,shuffled}_lower_ci_gt_0`, `invalid_fraction_le_0_05_per_gated_statistic` (grep: only `is True` at `:476`; the 100%-invalid fixture `:705-721` never asserts the component), defined-drop `loco_min_f8 ∈ [0,0.50)` on an otherwise-STRONG fixture, or complete-coverage converged f8<0.50.

**Data-side boundaries (VERIFIED strong, improved):** innerval `per_category` rejects 0,1,3,5,−1,`True`,`"4"`,4.0,None, exact 4 passes (`test_exp6_data.py:843-854`); train eligible n=24 pass / n=25 raise (`:329-336`); new 192-pin asserts literals `192/256/128` against both `exp6_data` constants, runner cfg, signature defaults, and manifest default, and rejects a 512 train set (`:946-1030`) — cross-module drift caught, coordinated literal change of all three sites would still pass, acceptable. Subset n=0/−1/len+1, largest-remainder tie-break to Gender-first, manifest size/nesting/innerval mismatches all raise. The data analogue of A16-03 is effectively closed for frozen counts.

## 3. Bootstrap determinism pins (VERIFIED weak)

What exists:

- `test_default_bootstrap_and_seed_are_frozen` (`test_exp6_analysis.py:754-759`): `n_boot` default pinned to literal `10_000 == DEFAULT_N_BOOT`; seed default compared only to the **imported** `DEFAULT_SEED`. Grep confirms literal `20261209` appears in neither test file (production: `exp6_analysis.py:177`). Renaming the production seed value passes the suite.
- Accounting (`:724-730`): `n_valid + n_invalid == 123` for seven gates; denominators record `seed == DEFAULT_SEED`. Accounting, not stream identity.
- Invalid-draw accounting at 100% invalid (`:705-721`, `ci95 is None` is the only CI assertion in the file).

What is missing (unchanged from m50-42 §3):

- **No same-seed repeat-equality** test (call twice, compare full summary dicts).
- **No record-order invariance** test (reverse/shuffle records, compare).
- **No literal CI bound.** The RNG stream (`np.random.default_rng(seed)` `:1068`, `rng.integers` `:1082`, sorted clusters `:1053`) could change algorithm (`integers`→`choice`/`permutation`, cluster-order or seed-derivation change) with all 77 analysis tests green. Exact-boundary CI behaviour (D lo-CI>0, STRONG theta/paired CIs) cannot be pinned without this.
- Tests use `n_boot` 20–200; the frozen 10,000 default is signature-checked only.

Auditor probes (this session, VERIFIED): repeat and reversed-order equality both hold today on `make_dataset` and `make_large_dataset` at `n_boot=50` with `DEFAULT_SEED`. Non-degenerate literal CIs available to pin from the large fixture at `n_boot=50` are D `[2.0, 2.3]`, L `[0.8217391304347827, 0.9]`, G_R `[1.57…, 1.5999…]`. (`make_dataset` CIs are degenerate `[2.0,2.0]`/`[0.9,0.9]` — useless as a stream pin.)

Required pin (concrete): in `test_default_bootstrap_and_seed_are_frozen` assert seed default `== 20261209` literally; add `test_bootstrap_same_seed_repeat_and_record_order_invariant` on `make_large_dataset()` at `n_boot=50` asserting (i) two calls dict-equal, (ii) reversed-records call dict-equal, (iii) literal D/L `ci95` values above (approx), (iv) a different seed changes CIs but not point gate values.

Data-side determinism (VERIFIED, minor gaps carried): eval reversed-input invariance (`test_exp6_data.py:173-177`), manifest full-reversal dict equality (`:471-476`), frame-reload ID equality (`:782-786`), same-order repeats for control/train/utility. Still no per-function reversed-input test for control/train/utility/innerval (grep `reversed`: only the sites above), and the module-global `_pair_counter` (`:31,58-62`) still makes fixture IDs process-order dependent (P3, unchanged).

## 4. Oracle independence notes (VERIFIED, carried with one improvement)

- Explicit literal-F primary oracles remain the strength (orientation/G>0 sign flips `:273-325`, ratio-of-means `:384`, weighting `:404`, Tier-1-vs-eval denominators `:565`). Expected gate values are literals, not imported production constants (only `DEFAULT_N_BOOT`/`DEFAULT_SEED` imported, `:20-29`).
- `_F(delta) = (1-d, -1+d)` (`:224-226`) remains the sole basis of all STRONG fixtures (large/degenerate/loco/converged): symmetric across directions by construction; an asymmetric-direction STRONG fixture still does not exist (P3, carried from 42-04).
- The epsilon test imports private helpers (`:1530`) with test-side literal taus — legitimate unit pinning of helper arithmetic, but see §1: it cannot detect a gate rewired around the helper.
- Improvement: rung-2 literal-margin test (`:1634-1666`) now hand-enters `logp_target_abs` mutations with hand-computed expectations, partially closing the builder-encoded unknown-margin oracle.

## Findings

- **44-01 (P1, carries A16-03 narrowed) — Exact-equality boundary negatives still missing e2e** for D point/CI-lo, C_R/C_S, G_R, C_D, V, TW-value, T-equality, subtype thresholds; L lacks exact/outside-eps e2e; TW lacks the 23-count and T lacks the 9-replicate edge. Helper-eps unit pins catch tolerance mutations inside helpers, not exact `tau`/`tau±1e-12` inclusivity or per-gate wiring. Required: parameterized exact + just-inside/just-outside e2e fixtures per gate (constructions in m50-42 §2 remain valid), 23/24 twin-free, 9/10 replicates, `learned == tail`, one category at f8=0.50-exact for V.
- **44-02 (P1) — No isolated G_S failure.** G_R/G_S pass flags coincide in every fixture; a wiring swap survives. Required fixture in §2.
- **44-03 (P2) — Three STRONG vetoes still lack isolated negatives** (theta-0.5 CI, both paired-diff CIs, invalid-fraction), plus defined-drop LOCO<0.50 and complete-coverage converged-f8<0.50 value failures. LOCO-undefined and converged-coverage vetoes are now properly isolated — credit.
- **44-04 (P2) — Bootstrap determinism unpinned:** literal seed `20261209`, same-seed repeat equality, record-order invariance, and one non-degenerate literal CI all absent; an RNG-stream change passes all 101 tests. Production currently passes auditor probes (repeat/order invariant) — the pin, not the behavior, is missing.
- **44-05 (P3, carried) — Data determinism minor gaps:** per-function reversed-input invariance (control/train/utility/innerval) and global `_pair_counter` fixture state. Data frozen-count boundaries are now exemplary, including the new literal 192/512 rejection.

## Disposition

Both files pass (101/101) on the current snapshot, interior oracles are largely independent, and A16-03 is materially narrowed (epsilon-helper pins, e2e L-inside-eps, rung-2 exact 0.10, two STRONG vetoes isolated, tail-view negatives). **A16-03 remains OPEN for exact-equality e2e boundary negatives and the isolated G_S failure; bootstrap determinism remains unpinned (44-04) despite correct production behavior today.** No production bug is asserted by this audit.
