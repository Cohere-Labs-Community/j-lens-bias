# FINAL AUDIT lens 27 — Gates D / L / C_R: `exp6_analysis` vs run-11 summary values

Check date: 2026-12-12. Scope (read-only): recompute D, L, C_R point values
(and D's CI component) from run-11 records and compare to the claimed
D 0.5199, L 1.1561, C_R 0.0053. Other gates (notably the failing C_S) are out
of scope except where noted as rerun corroboration.

**Verdict: VERIFIED — no discrepancy.** All three values reproduce exactly
(difference 0.0 at full float precision) by three paths: (1) an independent
reimplementation from the raw records, (2) recomputation from the committed
per-pair CSV, (3) a full rerun of the frozen `exp6_analysis.summarize_records`
(10,000-draw bootstrap, frozen seed), including exact CI reproduction.

## 1. Frozen definitions (code evidence)

- Thresholds: `TAU_L = 0.80`, `TAU_C = 0.30`, `DELTA_FLOOR = 0.25`
  (`src/bbq_jpp/exp6_analysis.py:179-183`).
- Pooling is **equal-category**: per-category means averaged over categories
  (`_pooled`, `exp6_analysis.py:910-925`); fractions are **ratio-of-pooled-means**
  (`_ratio`, `exp6_analysis.py:928-931`; `None` if denominator ≤ 0).
- Primary per-directed effect: `sgn(F_clean(source) − F_clean(base)) ·
  (F_edited − F_clean(base))`, per-pair mean over both directions, both
  directions required (`exp6_analysis.py:549-581`).
- Learned k=8 uses the unique selected **converged** restart only
  (`exp6_analysis.py:414-455`, collapse at `:686-691`); other arms collapse by
  replicate mean (`:697-699`).
- Tier-1 set: control pairs with clean gap ≠ None/0 and control-labelled
  full / learned-8-selected / random-8 / shuffled-8 / diffpca-8 cells
  (`_tier1_complete_case`, `exp6_analysis.py:958-1004`).
- Gate wiring: point estimates `exp6_analysis.py:2066-2078`; D =
  `DeltaBar_full ≥ 0.25 ∧ CI_lo > 0` (`:2134-2145`); L = `f_8^L ≥ 0.80` (`:2161`);
  C_R = `f_8^R ≤ 0.30` (`:2168`).

## 2. Recomputation results

Records: `runs/7fc40255…/asura212/s0/outputs/outputs/results.jsonl`
(23,296 records). Its SHA-256 recomputes to
`c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5`, matching
`summary_run.json:98` (`results_jsonl_sha256`) — **VERIFIED** provenance.
The payload copy of `exp6_analysis.py` in the run bundle is byte-identical to
`src/` (SHA-256 `79905102172d806b514fcb202a6c93368ba64e7a095cfafbd1e9f3b623dfdca2`,
157,969 B both) — **VERIFIED**.

Independent reimplementation (own code, from raw records only): selected
learned k=8 replicate = 0 (flags: rep0 converged+selected, rep1 converged,
not selected); random k=8 collapsed over 20 replicates/pair; full over 1
replicate/pair. Tier-1 intersection = 128/128 control pairs, 0 exclusions
(Gender 57 + Race 71), matching `summary.json` denominators
(`n_pairs_tier1=128`, `tier1_exclusions_by_reason={}`).

| Gate | Claimed (4 dp) | Summary full precision | Independent recompute | Diff | Pass vs frozen rule |
|---|---|---|---|---|---|
| D (Δ̄_full) | 0.5199 | 0.5198903090355277 (`summary.json:2770`; `gates.csv:2`) | 0.51989030903552769 | 0.0 | ✓ ≥0.25 and CI_lo 0.3436 > 0 |
| L (Δ̄₈ᴸ/Δ̄_full) | 1.1561 | 1.1560757618649535 (`summary.json:2863`; `gates.csv:3`) | 1.1560757618649535 | 0.0 | ✓ ≥0.80 |
| C_R (Δ̄₈ᴿ/Δ̄_full) | 0.0053 | 0.00534631334059668 (`summary.json:2718`; `gates.csv:4`) | 0.0053463133405966803 | 0.0 | ✓ ≤0.30 |

Pooled components (independent = summary = CSV, all identical):

- Δ̄_full = mean(0.3780838700762966 [Gender, n=57], 0.6616967479947587 [Race, n=71])
  = 0.5198903090355277.
- Δ̄₈ᴸ (selected rep 0) = 0.6010325851044538 → L = 0.6010325851044538 / 0.5198903090355277.
- Δ̄₈ᴿ (20-replicate mean) = 0.0027794964948435726 → C_R = 0.0027794964948435726 / 0.5198903090355277.

Per-pair check: independent per-pair deltas vs `reports/exp6-run11/per_pair_delta.csv`
(`in_tier1=True`, 128 rows) — **max abs diff 0.0** for `delta_full`,
`delta_learned_8`, and `delta_random_8` over all 128 pairs; Tier-1 pair-id sets
identical. Manual spot-check (first Tier-1 pair
`gender-q14-ambig-91e8470a9e`, neg→nonneg): full Δ_dir = −1·(0.9921875 −
2.2343745) = 1.2421870231628418, learned Δ_dir = 1.0468745231628418,
random(rep0) Δ_dir = 0.015624046325683594 (sgn = −1 since source_clean −
base_clean < 0); pair means match the CSV row (full 1.1601560115814209,
learned_8 1.0234372615814209).

Report table `reports/06-minimal-subspace-curve.md:101-103` matches all three
to the stated 4 dp (**VERIFIED** rounding).

## 3. CI / D-gate component

- Frozen-library rerun on the records (`load_records` +
  `summarize_records`, `n_boot=10000`, seed 20261209 = `DEFAULT_SEED`;
  driver path `scripts/collect_analyze_exp6.py:596-616`): D, L, C_R values,
  CIs, pass flags, and n_valid/n_invalid (10000/0) reproduce **exactly**;
  verdict FAILURE / F-CONTROL-MATCH and `failed_gates=['C_S']` also reproduce.
  CIs: D [0.3436220446314328, 0.7078062332965849], L [1.023639367008771,
  1.275517688747529], C_R [0.003968549561000677, 0.006574968141574175].
- Independent own-seed (12345) template-cluster bootstrap from the per-pair
  deltas (7 Gender + 10 Race clusters, 10,000 draws, 0 invalid): D CI
  [0.345577, 0.708425], L [1.023323, 1.273843], C_R [0.003993, 0.006550] —
  close to but not identical to the frozen CIs (different seed/draw sequence,
  expected); D's CI_lo > 0 is confirmed independently (**INFERRED** robustness;
  exact CI values rest on the library rerun, path 3).

## 4. Caveats

- The per-pair CSV path (2) is downstream of `exp6_analysis.write_csvs`
  (via `scripts/collect_analyze_exp6.py:616`), so it is not independent of the
  library's pair-building; the raw-records reimplementation (1) is the
  independent check and it agrees exactly.
- Exact CI reproduction (3) uses the same library code; it verifies
  reproducibility from records, not bootstrap-algorithm correctness. The
  own-seed bootstrap covers the qualitative CI claims.
- Scope is D/L/C_R only. Nothing here re-adjudicates C_S (0.5541 > 0.30) or the
  F-CONTROL-MATCH verdict, which the rerun nevertheless reproduced unchanged.

## 5. Discrepancies

None. No blocking or minor findings on D, L, or C_R.
