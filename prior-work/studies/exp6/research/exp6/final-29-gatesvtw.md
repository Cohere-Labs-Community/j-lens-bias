# FINAL AUDIT lens 29 — gates V / TW / T in `exp6_analysis` vs run11

Check date: 2026-12-12. Read-only audit; no subagents. Scope: per-category veto
(V), twin-cap logic (TW), and tail replicate completeness (T, post-F10b fix wave)
in `src/bbq_jpp/exp6_analysis.py`, cross-checked against freeze
`research/exp6/SYNTHESIS-FREEZE.md` §9.3–9.9 and run11 output
`reports/exp6-run11/summary.json` (+ `gates.csv`) for kernel
`qj-7fc40255a01c-s0`.

## Verdict

**PASS for run11 with one minor reporting defect (not affecting run11).**
V, TW, and T logic match the frozen §9 rules; every run11 V/TW/T value
reproduces by hand from the summary's own pooled denominators. Run11 verdict
FAILURE / F-CONTROL-MATCH rests solely on C_S (`failed_gates: ["C_S"]`,
`summary.json:2028-2030`); V/TW/T all pass and none of the findings below
changes the run11 verdict or any V/TW/T pass flag. One executed probe confirms
a cosmetic inconsistency in the capped-TW corner (`failed_gates` lists TW
while verdict is SUPPORT-preliminary-twin) — no Tier-1 decision impact.

## V gate — per-category veto (freeze §9.4: Δfull^c > 0 ∧ f8^{L,c} ≥ 0.50, both categories)

- **VERIFIED fail-closed.** `exp6_analysis.py:2196-2218`: accumulator starts as
  `bool(tier1_pairs and both_cats_present)` and is ANDed with each category's
  `cat_pass = cat_full > 0 ∧ _gate_pass_f_ge(f8, VETO_TAU=0.50)` (`:2203`,
  tolerance `GATE_EPS=1e-12` at `:1897-1899`). Empty Tier-1 or a missing
  category ⇒ `v_pass=False` even before the loop; schema validation restricts
  `category` to exactly `{Gender_identity, Race_ethnicity}` (`:273-276`), so
  the loop over `tier1_cats_raw` (`:2062`) cannot smuggle a third/generic
  category. Single-category fixture fails closed as F-UNTESTABLE with
  `gates.V.pass=False` (`tests/test_exp6_analysis.py:1038-1045`, executed in
  the targeted run below).
- **VERIFIED run11 arithmetic.** Gender: 0.5080180826940035 / 0.3780838700762966
  = 1.3436650513323576; Race: 0.6940470875149042 / 0.6616967479947587 =
  1.0488899781027814 = reported `gates.V.value` (the min), both fulls > 0 ⇒
  pass (`summary.json:2977-2997`; Tier-1 n = 57 Gender + 71 Race = 128,
  `:1552-1564`). Margins over the 0.50 veto are wide (min f8 ≈ 2.1× tau) —
  no boundary sensitivity.
- Minor (reporting only, INFERRED from `:2214-2218`): `v_value` is the min over
  *defined* per-category f8 only; if one category were undefined
  (Δfull^c ≤ 0 ⇒ `_ratio` None, `:928-931`) the reported value would silently
  be the other category's f8 while `pass=False`. Decisions unaffected; run11
  has both defined.

## TW gate — twin cap logic (freeze §9.7: twin-free f8 ≥ 0.50 when ≥24 twin-free pairs, else preliminary cap)

- **VERIFIED.** `exp6_analysis.py:2220-2235`: twin-free subset = Tier-1 pairs
  with `twin=False`; `twin_capped = n < 24 (TWIN_MIN_TWINFREE, :186) OR NOT
  both official categories present`; `tw_pass` is the ≥0.50 point test;
  `tw_blocking_pass = tw_pass` uncapped, `True` (non-blocking) when capped —
  cap blocks STRONG only, never SUPPORT (freeze §9.7 verbatim). Both-fields
  disclosure is complete (`pass`, `blocking_pass`, `fully_met`,
  `meets_threshold`, `capped`, `both_categories_present`, `:2415-2435`).
  Single-category twin-free subset caps even at n ≥ 24 — tested
  (`test_twinfree_single_category_is_capped_preliminary`,
  `tests:668-698`) and weak-but-uncapped subset blocks SUPPORT
  (`test_twin_gate_blocks_when_twinfree_subset_weak...`, `tests:638-665`).
- **VERIFIED run11 arithmetic.** n_twinfree = 26 ≥ 24, both categories,
  `twin_capped=false`, `fully_met=true`; f8 = 0.5958740226924419 /
  0.5650634922087192 = 1.0545257849932768 ≥ 0.50 ⇒ pass
  (`summary.json:2953-2976`). Denominators close: 26 twin-free + 102 twin =
  128 Tier-1 (`:1571-1572`). TW is uncapped here, so the run11 SUPPORT
  arithmetic (had C_S passed) would not have needed the cap carve-out.
- **MINOR DEFECT (VERIFIED by executed probe; reporting only).** When capped
  *and* the point test fails (including the n=0 all-twin corner where
  f8=None), `gates.TW.pass=False` while `blocking_pass=True`, and
  `failed_gates` is computed from `pass` (`:2630`), so the summary reports
  `verdict=SUPPORT-preliminary-twin` alongside `failed_gates=["TW"]`.
  Probe (all-twin fixture, `n_boot=20`): `SUPPORT SUPPORT-preliminary-twin /
  TW pass False capped True blocking True failed ['TW']`. Consumers must read
  `blocking_pass`/`fully_met`, not `pass`/`failed_gates`, in the capped
  corner. This is the mirror image of the `pass=True`-while-capped case noted
  in `rv5-gates.md:126-129`. **No run11 impact** (uncapped, pass=true).

## T gate — tail replicate completeness, post-F10b (freeze §9.8: <10 reps ⇒ max + FRAGILE-TAIL, STRONG withheld)

- **VERIFIED completeness fix present and control-view-correct.**
  `_replicate_pooled_detail` (`:1278-1314`) admits a replicate only if *every*
  Tier-1 pair has a both-directions control-view delta for it; incomplete
  replicates are excluded from q95/max and reported by id + count
  (`n_incomplete_replicates_*`, `:2456-2465`). This closes the m50-07-B
  available-case defect (incomplete replicate counted toward ≥10,
  `m50-07-strong.md:83-109`). Control-view enforcement is via
  `_control_replicate_map` (`:1238-1258`, prefers
  `replicate_deltas_by_subset["control"]`, never merged/eval) — the m50-28
  R28-2 fix. Regression tests executed: eval-only rep99 cannot flip T
  (`tests:1423-1444`) and incomplete control reps are excluded + counted
  (`tests:1447-1464`).
- **VERIFIED fragile/max/q95 wiring.** `_tail_stat` (`:1324-1332`): q95 iff
  n ≥ 10 (`TAIL_MIN_REPLICATES`, `:191`), else max; `fragile_tail` is the OR
  over arms (`:2245-2247`); T pass requires strict `learned > tail` for both
  arms with no EPS (`:2249-2255`); STRONG requires `no_fragile_tail`
  (`:2609,2623`). Rank-4 tails reuse the same detail helper (`:3003-3006`).
- **VERIFIED run11 arithmetic.** Random: 20 complete reps (0–19), 0 incomplete
  ⇒ q95 = 0.006212567860936719. Shuffled: 5 complete reps (0–4), 0 incomplete
  ⇒ max = 0.35771915444348046, `fragile_tail=true`
  (`summary.json:2865-2952`). Learned Tier-1 pool 0.6010325851044538 exceeds
  both tails ⇒ `T.pass=true`; `value` = 0.60103 − 0.35772 =
  0.24331343066097333 ✓. Robustness: even under a (non-frozen) shuffled q95
  (linear interp ≈ 0.3496 from the five listed pooled values) T still passes
  by ≈0.25 — the pass does not hinge on the max/q95 switch.
- **Design observation (INFERRED, not a code defect).** Shuffled carries only
  5 replicates by frozen runner design (`shuffled_ladder=[10,5,3]`,
  `exp6_runner.py:262`; run11 emits shuffled reps 0–4 at k=8) while random
  carries 20. The shuffled tail is therefore *structurally* fragile/max on
  every run11-configured execution and STRONG is unreachable via the tail
  extra regardless of data — consistent with freeze §9.8's conservative
  reading, but STRONG-via-runner would require ≥10 shuffled replicates.
  Moot for run11 (FAILURE via C_S; `strong=false` regardless).
- Residual minors (Tier-2/reporting, INFERRED): per-category rank-4 tails go
  through the `_replicate_pooled` wrapper (`:3037-3038`), so completeness is
  enforced but incomplete ids are not disclosed for rank-4; `_tail_stat`
  computes q95 under max but the gate exposes `q95_*` only under the q95
  method (run11 `q95_shuffled=null`, `max_*` exposed) — lossy, harmless
  (`m50-07-strong.md:113-117`). `_control_replicate_seen` falls back to the
  row's merged `replicate_ids_seen` only when the by-subset table lacks the
  arm (`:1261-1275`); on Tier-1 views that field is itself control-filtered,
  so the universe for run11 is clean — the fallback can only inflate the
  incomplete list, never admit a replicate, since `_control_replicate_map`
  gates admission.

## Test evidence (executed 2026-12-12)

`PYTHONPATH=D:\test2\src python -m pytest tests/test_exp6_analysis.py -k "tail or twin or veto" -q`
⇒ **8 passed, 69 deselected**. Plus the all-twin probe above (executed,
output quoted). A full-file run was attempted but aborted by a harness
restart; full-suite status is therefore **UNKNOWN** from this audit, not
claimed. Earlier hand-verification `rv5-gates.md` (300/300 checks, 2026-12-09
snapshot) remains consistent with the current V/TW/T code paths read here.

## Claims summary

- VERIFIED: V fail-closed both-categories veto at 0.50; run11 V pass
  (1.3437 / 1.0489, min reported correctly); TW cap = (n<24 ∨ single-category)
  blocking STRONG only; run11 TW uncapped pass (n=26, f8=1.0545); T admits
  only Tier-1-complete control-view replicates, q95@≥10 / max+fragile@<10,
  strict > both arms; run11 T pass (0.6010 > q95R 0.00621, > maxS 0.35772),
  fragile via shuffled n=5, value arithmetic exact.
- VERIFIED defect (minor, reporting): capped-and-failing TW yields
  SUPPORT-preliminary-twin with `failed_gates=["TW"]` — read
  `blocking_pass`/`fully_met` in the capped corner. No run11 impact.
- INFERRED: `v_value` masks an undefined category; rank-4 per-category tail
  incompleteness undisclosed; shuffled fragility is structural to the frozen
  5-replicate ladder (STRONG unreachable on this budget).
- UNKNOWN: full `test_exp6_analysis.py` suite status at HEAD (run aborted);
  whether any consumer keys on `failed_gates`/`TW.pass` alone.
