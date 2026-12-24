# FINAL AUDIT lens 31 — STRONG components + LOCO in `exp6_analysis` (post-F10b) vs run11

Check date: 2026-12-12. Scope: STRONG extras + LOCO + fragile-tail wiring in
`src/bbq_jpp/exp6_analysis.py` (post-F10b snapshot) against freeze
`research/exp6/SYNTHESIS-FREEZE.md:38,69-70` and the run11 artefact
`reports/exp6-run11/summary.json` (anchored on the parent-supplied facts
`fragile_tail=true` from shuffled B=5, `loco_min=1.106`). Re-audits the prior
m50-07 findings A/B and m50-29 F29-1 against current code. Read-only; no
subagents; no source modified.

## Snapshot

| Item | Value |
|---|---|
| HEAD | `6d5eb44e7fe4632cc971d5cfa6756facc06edeea` (analysis file clean vs HEAD) |
| `src/bbq_jpp/exp6_analysis.py` | 157,969 B, mtime 2026-12-09 21:34:22, SHA-256 `79905102172D806B514FCB202A6C93368BA64E7A095CFAFBD1E9F3B623DFDCA2` |
| Run11 summary | `reports/exp6-run11/summary.json`; n_boot=10,000, seed 20261209 (`:3,1523-1525`) |
| Threshold constants | `STRONG_LOCO_MIN=0.50`, `STRONG_INVALID_MAX=0.05`, `STRONG_CONVERGED_RESTART_TAU=0.50`, `TAIL_MIN_REPLICATES=10` (`exp6_analysis.py:188-191`), compared with `GATE_EPS=1e-12` tolerance (`:1897-1917`) — immaterial at run11 margins |

## Verdict

**PASS (this lens). No fail-open found in STRONG/LOCO post-F10b.** The three
prior defects in this area are closed in current code (below). Run11
`strong=False` is over-determined and correctly computed: SUPPORT itself
fails (sole failed gate `C_S`), and among the ten STRONG components the sole
blocker is `no_fragile_tail=False`, driven purely by the shuffled arm having
only B=5 complete replicates (<10), with zero incomplete replicates on either
arm. LOCO genuinely passes: `loco_min=1.106160470247447` over 17/17 defined
cluster drops.

## Prior findings — disposition in current code

| Prior | Status | Evidence |
|---|---|---|
| m50-07 A / A11-01: incomplete converged restart could earn STRONG via available-case `_pooled` | **CLOSED** | Per-restart coverage now required: every converged restart must cover every Tier-1 pair per category (`:2519-2577`); `all_converged_ge` requires non-empty, all-defined, all-`complete`, all ≥0.50. Coverage exposed in `strong_components` (`:2598-2608`). Regression test `test_strong_withheld_when_converged_restart_misses_tier1_cells` (`tests/test_exp6_analysis.py:1327-1354`) passes. |
| m50-07 B: incomplete control replicates counted toward the ≥10 tail threshold | **CLOSED** | `_replicate_pooled_detail` (`:1278-1314`) admits only replicates present (both-directions, control-view) on every Tier-1 row; incomplete replicates are excluded from the pool/count and reported (`:2452-2467`). `fragile_tail` counts only complete pooled replicates (`:2241-2247`). Test `test_tail_incomplete_control_replicates_excluded_and_counted` (`tests:1447-1464`) passes. |
| m50-29 F29-1: LOCO min over defined entries only; `n_undefined` ignored | **CLOSED** | `_loco_tier1` (`:1217-1233`): any undefined drop ⇒ `loco_all_defined=False`, `loco_min=None` (never the defined-only min). STRONG component requires `loco_all_defined` **and** min ≥0.50 (`:2587-2594`), and both keys are in `_strong_keys` (`:2614-2625`). Own probes + test `test_loco_undefined_drop_blocks_strong` (`tests:1483-1522`) pass (below). |

## Run11 STRONG components vs code — item by item

`strong = support ∧ all(10 _strong_keys)` (`exp6_analysis.py:2614-2627`).
Run11: `strong=false`, `strong_components.all=false`
(`summary.json:6254-6256`), verdict `FAILURE / F-CONTROL-MATCH`,
`failed_gates=["C_S"]` (`summary.json:2028-2030`).

| STRONG key (`:2614-2625`) | Rule | Run11 value | Pass |
|---|---|---|---|
| `theta_0_5_lower_ci_gt_0` | θ₀.₅ CI-lo > 0 (`:2580`) | CI [0.20845, 0.47422] (`summary:2849-2852`) | ✓ |
| `paired_diff_random_lower_ci_gt_0` | diff L−R CI-lo > 0 (`:2581`) | CI-lo 0.38279 (`summary:2709-2712`) | ✓ |
| `paired_diff_shuffled_lower_ci_gt_0` | diff L−S CI-lo > 0 (`:2582`) | CI-lo 0.20733 (`summary:2734-2737`) — positive even though C_S itself fails, a different quantity (Δ diff vs f8≤0.30) | ✓ |
| `invalid_fraction_le_0_05_per_gated_statistic` | ≤5% per gated stat, n_boot>0 (`:2491-2495`) | 9/9 fractions 0.0, each 10,000/10,000 valid (`summary:6325-6335`) | ✓ |
| `no_degenerate_gated_ci` | no gated CI degenerate, n_boot>0 (`:2498-2502`) | `degenerate_gated_statistics=[]` (`summary:6322`) | ✓ |
| `loco_min_f8_ge_0_50` | all-defined ∧ min ≥0.50 (`:2587-2589`) | min 1.106160470247447 (`summary:6337-6339`) | ✓ |
| `loco_all_defined` | `n_undefined==0` (`:2590`) | true; 17 clusters, 0 undefined (`summary:3128-3129`) | ✓ |
| `all_converged_restarts_f8_ge_0_50` | all converged, complete, ≥0.50 (`:2571-2577`) | reps 0/1 f8 = 1.156076 / 1.130948, coverage 128/128 (57 Gender + 71 Race), 0 missing (`summary:6259-6303`) | ✓ |
| `no_fragile_tail` | not fragile (`:2609-2610`) | **false** — see fragile analysis below (`summary:6323,6343`) | ✗ sole component blocker |
| `twin_not_capped` | not twin-capped (`:2611`) | capped=false, 26 twin-free ≥24, both cats (`summary:2956,2969`) | ✓ |

Supporting gate context: C_S value 0.55415 > 0.30 threshold, `pass=false`
(`summary:2740-2743`) — hence `support=false` (`:2472-2475`) independently
forces `strong=false` at `:2626`, regardless of components.

## Fragile tail in run11 (shuffled B=5) — VERIFIED

- Random arm: B=20 complete replicates 0–19, 0 incomplete ⇒ q95 method,
  tail 0.006213 (`summary:2866-2887,2899,2903,2911,2914,2947,2949`).
- Shuffled arm: B=5 complete replicates 0–4, 0 incomplete ⇒ max method,
  tail = max = 0.35771915444348046 (`summary:2888-2894,2900,2902,2904,2912,2948,2950`).
- `fragile_tail = len(random)<10 ∨ len(shuffled)<10` (`:2245-2247`) ⇒ true
  solely from the shuffled universe size B=5<10 — no incompleteness involved.
  This is exactly freeze §9.8 (`SYNTHESIS-FREEZE.md:69`): <10 replicates →
  max + FRAGILE-TAIL, STRONG withheld.
- T gate itself **passes**: learned pooled Δ8 0.601033 > both tails (strict
  `>`, `:2249-2255`), T value 0.243313 (`summary:2895,2913,2951`). Fragility
  caps STRONG only; it does not fail T/SUPPORT. Correct per freeze §9.8-9.9.
- Internal q95 of the 5 shuffled pools is 0.349579 (own probe via
  `_tail_stat`); the gate uses max 0.357719 — stricter, fail-closed direction.

## LOCO in run11 — VERIFIED

- `_loco_tier1` (`:1189-1235`) drops each `(category, template)` cluster
  present in Tier-1, recomputes category-equal-pooled full/L8 on the remainder
  (`:1202-1207`), `f8=_ratio(...)` (None if pooled full ≤0, `:928-931`);
  category-emptying drops are undefined (`:1198-1201`).
- Run11: 17 clusters (7 Gender_identity + 10 Race_ethnicity), all f8 defined,
  range [1.106160470247447 (Gender template 47), 1.184662797839466]
  (`summary:3001-3129`). The same min value appears consistently at
  `gates.L.loco_min` (`summary:2840`), `loco.min_f8` (`summary:3127`) and
  `strong_components.loco_min` (`summary:6337`).
- Own probes against current `_loco_tier1` (executed):
  - category-emptying drop: `[None, 0.9, 0.9]`, `n_undefined=1` ⇒
    `min_f8=None`, `loco_all_defined=False` — **fail-closed** (both former
    m50-29 probe shapes now behave).
  - denominator ≤0 after drop (outlier clusters): `[None, 0.9, None, 0.9]`,
    `n_undefined=2` ⇒ `min_f8=None`, `loco_all_defined=False` — **fail-closed**.
  - all-defined control: min 0.7 exactly as hand-computed.
  - empty Tier-1: `min_f8=None`, `loco_all_defined=False` — fail-closed.
- Threshold application: `loco_all_defined ∧ loco_min ≥ 0.50−1e-12`
  (`:2587-2589,1897-1899`); 1.106 ≫ 0.50, eps immaterial.

## Remaining minor findings (non-blocking; none affects run11)

1. **MINOR disclosure — `loco.max_f8` is defined-only even when min is None**
   (`:1228`). Probes above: undefined cases still report `max_f8=0.9`.
   Not fail-open (STRONG keys require `loco_all_defined` AND the min gate,
   `:2620-2621`), but a consumer reading `max_f8` alone could misread.
   Recommend `None` (or explicit defined-only labelling) when
   `n_undefined>0`.
2. **MINOR disclosure (retained from m50-07 C1) — q95 masked under max**
   (`:2441-2442`): run11 exposes `q95_shuffled=null` (`summary:2915`) although
   the internal q95 (0.349579) exists and the gate correctly used max.
   Recommend exposing q95 always, alongside `tail_method_*`.
3. **MINOR/latent — LOCO cluster universe = Tier-1-present templates only**
   (`:1191`); a template with zero Tier-1 pairs is absent rather than
   undefined, and no minimum cluster count is enforced (cf. m50-29 F29-2).
   Run11 unaffected: Tier-1 is 128/128 with no exclusions
   (`summary:6350-6360`), so the 17 clusters are the full frame present.
4. **Structural (INFERRED design tension, not a code defect):** with the
   runner emitting only B=5 shuffled replicates, `fragile_tail=true` is
   guaranteed on every such run and STRONG is unattainable regardless of
   data, per freeze §9.8. Code implements the freeze faithfully; if STRONG
   is ever intended to be attainable, the shuffled arm needs ≥10 complete
   replicates. Intent **UNKNOWN** from analysis code alone.
5. Inherited, out of this lens' re-verification depth: exact-equality CI
   degeneracy (m50-29 F29-3) and freeze §9.16 rerun concordance, which is
   procedural/orchestrator-owned — analysis STRONG remains a single-run
   label (`SYNTHESIS-FREEZE.md:77,85`; code requires `support` at `:2626`).
   Moot for run11 (not SUPPORT).

## Test evidence (executed 2026-12-12, current tree)

- `pytest tests/test_exp6_analysis.py -k "loco_undefined or
  strong_withheld_when_converged or tail_incomplete_control or
  support_strong_large or degenerate_gated or tail_gate_uses_max or
  loco_tier1" -q` → **7 passed, 70 deselected** (21.45s).
- Own `_loco_tier1` / `_tail_stat` probes: category-emptying and
  denominator-≤0 undefined modes both → `min_f8=None`,
  `loco_all_defined=False`; all-defined min exact; `_tail_stat` 5→max
  (0.357719, internal q95 0.349579), 10→q95, empty→`(None,None,None)`.

## Claim summary

- **VERIFIED:** ten STRONG keys match freeze §4+§9.9 extras and require
  SUPPORT; run11 component table above (9 true, `no_fragile_tail` sole
  false); fragile_tail=true solely from shuffled B=5<10 complete replicates
  (0 incomplete either arm), T passing under max; LOCO post-F10b fails
  closed on any undefined drop (both modes probed) with run11
  `loco_min=1.106160470247447` over 17/17 defined clusters; m50-07 A/B and
  m50-29 F29-1 closed in code and regression tests.
- **MINOR (VERIFIED mechanism, non-blocking):** defined-only `loco.max_f8`;
  q95 masked as null under max; Tier-1-absent templates not counted
  undefined in LOCO universe.
- **INFERRED:** B=5 shuffled design structurally precludes STRONG under
  freeze §9.8 (intent UNKNOWN).
- **UNKNOWN:** post-hoc intent for B=5 vs the ≥10 threshold; §9.16 rerun
  enforcement outside analysis (orchestrator-owned, moot for run11).
