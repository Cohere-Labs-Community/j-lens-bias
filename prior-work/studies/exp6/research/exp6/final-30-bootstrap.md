# FINAL AUDIT lens 30 — Cluster bootstrap in `exp6_analysis` vs run11 CIs

Check date: 2026-12-12. HEAD `6d5eb44`. Scope (read-only, no source modified):
stratified template-cluster resampling, same-draw pairing, validity accounting,
seed pinning in `src/bbq_jpp/exp6_analysis.py`, cross-checked against
`reports/exp6-run11/summary.json` (+ committed CSVs) and the run11 collected
records. Prior lens: `research/exp6/m50-29-bootstrap.md` (re-probed, not assumed).

## Verdict

Core mechanics **PASS**: stratification, same-draw pairing, and per-statistic
valid/invalid accounting are implemented as frozen, and the committed run11 CIs
reproduce **exactly** (see §4). One **MAJOR reporting** discrepancy (final
report states C=20 clusters; realised Tier-1 is 17, eval 18 — computation used
the realised clusters, so CIs are correct but the limitation text understates
cluster poverty). Remaining issues are MINOR/latent (seed pinning is code-only,
exact-equality degeneracy, no minimum-cluster guard, seen-names freeze).
None can change the run11 verdict: FAILURE is via the C_S *point* gate
(0.554 > 0.30), and its CI [0.392, 0.674] lies entirely above the cap.

| # | Severity | Finding |
|---|----------|---------|
| F30-1 | MAJOR (reporting only) | Final report `reports/06-minimal-subspace-curve.md:246-247` claims "C=20 clusters (10/cat)"; realised Tier-1 = 17 (7 Gender + 10 Race), eval = 18 (8 + 10) |
| F30-2 | MINOR (latent) | No minimum Tier-1 cluster-count guard; percentile-CI superpopulation coverage at C=7–10/cat is ≲ nominal (INFERRED, m50-29 F29-2 stands) |
| F30-3 | MINOR | Seed pinned in code only: not in `config.exp6.json`, no CLI `--seed`; numpy unpinned (`>=1.26`) |
| F30-4 | MINOR | Degeneracy = exact float equality; near-constant CIs escape; `n_valid=0` ⇒ `degenerate=False` |
| F30-5 | MINOR (latent) | Statistic-name set frozen at first successful draw; bootstrap pooled requires all categories present vs point `_pooled` averaging present ones |

Closed since m50-29: **LOCO fail-open minimum FIXED** — undefined drops now make
`loco_min=None` (`exp6_analysis.py:1219-1223`) and STRONG requires
`loco_all_defined` (`:2587-2593`). Run11 LOCO: `n_undefined=0`, min 1.106,
17 clusters — passes under both old and new semantics. **VERIFIED.**

## 1. Stratified resampling — VERIFIED

- Categories sorted (`_categories`, `exp6_analysis.py:896-897`); per category,
  templates sorted (`:1053`), per-template sums/counts over finite values only
  (`:1059-1065`).
- Each draw, per category in sorted order: `rng.integers(0, C_c, size=C_c)`
  (`:1082`) — exactly `C_c` clusters resampled with replacement **within**
  category, never across. Category mean = sampled sum/count (`:1083-1090`,
  pair-weighted, matching point `_pooled` `:910-925`); pooled = equal-category
  mean (`:1095-1098`).
- Capture probe (Gender values 0–9, Race 100–109, 500 draws): 0/500 draws with a
  category mean outside its own range, 0/500 violating `pooled = mean(cat means)`.
- Realised run11 stratification: Tier-1 resamples 7 Gender + 10 Race clusters per
  draw; eval 8 + 10 (denominators `n_clusters_tier1=17`, `n_clusters_eval=18`,
  `:3250-3252`; distinct-cluster count from committed `per_pair_delta.csv` 8/10).
  The engine handles unequal `C_c` correctly; only the report text (F30-1) is wrong.

## 2. Same-draw pairing — VERIFIED

- One `sampled` index set per category per draw feeds all columns at once
  (`sums[sampled].sum(axis=0)`, `:1083`); `_tier1_derived` (`:1136-1163`)
  computes `full`, all `f_Lk`, `f_R8/f_S8/f_D8`, both θ contrasts from that
  draw's means, with ratios using the **same draw's** full (`_ratio` den≤0 ⇒
  None, `:928-931`). Paired diffs are per-pair columns built once (`:2113-2114`)
  from the same pair rows as L8/R8/S8 (`:2108-2117`).
- Capture probe: 0/500 violations of `f_L8 = L8/full` or `diff_LR = L8−R8`
  within-draw identities.
- Tier-1 and eval families use independent derived seeds (`:2059-2060`) — correct,
  different pair sets; no cross-family draw sharing.

## 3. Validity accounting — VERIFIED, with latent edges (F30-4/F30-5)

- `None`/non-finite skipped (`:1110-1114`); `n_valid=len(values)`,
  `n_invalid=n_boot−len(values)` (`:1122-1123`); missing-name fallback
  synthesises `n_valid=0, n_invalid=n_boot, degenerate=False` (`:1020-1021`).
  A draw whose derived_fn raises (caught types `:1101`) contributes to
  `n_invalid` for every seen statistic via the subtraction.
- Probe (Gender 9×1.0 + 1×−100 template, Race 10×2.0, 2000 draws): `full`
  2000/0, θ₀.₅ 2000/0, diff 2000/0, but `f_L8` 714 valid / 1286 invalid (64.3%;
  theory 1−0.9¹⁰≈65.1% for the outlier cluster being drawn). Exactly the frozen
  mechanism: pooled full≤0 ⇒ all `f_*` invalid that draw, others stay valid.
- Run11: all 9 gated statistics `n_valid=10000, n_invalid=0` (`invalid_fractions`
  = nine 0.0 in `strong_components`); gated CIs all non-degenerate with widths
  0.003–0.37, far above float noise. Curve k=1/4/16 correctly show 0/10000,
  CI None (missing selected converged frames, not bootstrap failures) in
  `curve_tier1`/`curve_eval`/`curve`.
- F30-4 probes: exact-constant ratio ⇒ CI [2,2], `degenerate=True`; proportional
  0.9·full ⇒ CI [0.8999999999999999, 0.9000000000000001] (width ~2e-16),
  `degenerate=False` — escapes. All-invalid (full<0 every draw) ⇒ CI None but
  `degenerate=False`; STRONG is still blocked by the ≤5% invalid component
  (`:2491-2495`), so mislabelled, not fail-open.
- F30-5: `seen_names` frozen at first successful draw (`:1105-1116`); a key first
  appearing later is silently dropped. Latent: both derived fns build fixed key
  sets (`:1137-1163`, `:1167-1186`). Empty-category asymmetry: bootstrap pooled=None
  if any category is empty for a column (`:1092-1098`) vs point `_pooled` averaging
  present categories (`:922-924`). Tier-1 gated columns are complete by
  construction; run11's missing-k columns are all-None in both categories, so no
  run11 number is affected.
- `n_boot=0` fail-closed by inspection: engine returns `{}` (`:1043-1044`),
  entries 0/0 ⇒ invalid fraction None ⇒ STRONG false (`:2491-2495`), D fails on
  CI-lo None (`:2143-2144`). Existing tests: 6 passed this audit
  (`-k "bootstrap or loco or degenerate or frozen"`, 15.4s).

## 4. Run11 CIs — exact reproduction VERIFIED (two independent paths)

Code identity: `git diff cb18abc..HEAD -- src/bbq_jpp/exp6_analysis.py` is empty;
run11 was scored at `cb18abc` (report §8), so current engine == run11 engine.

**Path A (full):** in-memory `summarize_records` on the hash-verified collected
`results.jsonl` (sha256 `c12134b2…`, matching `_collect_analyze` receipt) +
`utility.json`, `n_boot=10000, seed=DEFAULT_SEED` (776s): the **entire**
recomputed summary equals committed `summary.json` exactly, excluding only the
`_collect_analyze` provenance block — every gate value/CI/`n_valid`, θ₀.₅/θ₀.₈
and paired-diff CIs, all three curves, LOCO min, denominators, verdict FAILURE /
F-CONTROL-MATCH.

**Path B (committed CSVs only):** Tier-1 bootstrap rebuilt from
`reports/exp6-run11/per_pair_delta.csv` (`in_tier1=True`, 128 rows) through the
same engine/derived fn: all 9 Tier-1 CIs bit-identical to summary.json —
full [0.3436220446314328, 0.7078062332965849], f_L8 [1.0236…, 1.2755…],
f_R8 [0.00397…, 0.00657…], f_S8 [0.39178…, 0.67440…], f_D8 [0.62631…, 0.79613…],
diff_LR [0.38279…, 0.81871…], diff_LS [0.20733…, 0.41701…],
θ₀.₅ [0.20845…, 0.47422…], θ₀.₈ [0.09483…, 0.27257…]; all 10000/0, non-degenerate.

**Seed sensitivity (Path B, seed 20261210):** full CI [0.34764, 0.71030]
(lo +0.004), f_L8 lo +0.0023, f_S8 lo +0.0008 vs frozen seed. Same-seed rerun
bit-identical. Reversing input row order changes 3 endpoints by 1 ulp
(float summation order inside clusters) — immaterial. No gate-relevant threshold
is within Monte-Carlo distance: D lo 0.344 ≫ 0 is the only CI-gated SUPPORT
component; C_S/L/C_R/G/C_D are point gates; STRONG θ/diff CIs are moot (FAILURE)
with lo ≫ 0 anyway. **VERIFIED.**

## 5. Seed pinning — VERIFIED in-environment; provenance good, pinning weak (F30-3)

- `DEFAULT_N_BOOT=10_000`, `DEFAULT_SEED=20261209` (`:176-177`), signature
  defaults frozen by test (`tests/test_exp6_analysis.py:754-759`); validated
  non-bool non-negative ints (`:2041-2044`).
- Derived streams `sha256("exp6-bootstrap:{seed}:{label}")[:16] mod 2^63`
  (`:1011-1013`), labels `tier1-stratified`/`eval-stratified` (`:2059-2060`) ⇒
  tier1=5817243394850404759, eval=6093217522494164842 — exactly the run11
  denominators (`:3292-3298`; Path A/B used these and matched). **VERIFIED.**
- Weaknesses: (i) `config.exp6.json:29` pins `bootstrap_draws=10000` but has **no**
  bootstrap seed — `sample_seed: 20261201` (`:30`) is the DAS-fit/sampling seed
  (`exp6_runner.py:2270`), a different quantity; the collect driver never reads
  config, passing `getattr(analysis, "DEFAULT_SEED", 20261209)` (`collect_analyze_exp6.py:391-394`)
  with CLI `--n-boot` only, no `--seed` (`:645`). Three separate 10000 constants
  (analysis `:176`, driver `:79`, config `:29`) must be kept in sync by hand.
  (ii) numpy `>=1.26` unpinned (`pyproject.toml:17`); local probe env numpy 2.3.4
  reproduced run11 bit-exactly, but cross-version PCG64 stream stability is
  **UNKNOWN** (not verified). (iii) Draw matrix not retained; seed-sensitivity
  post hoc requires rerun from records (done here, §4).

## 6. Small-C interpretation (F30-2) — INFERRED, unchanged from m50-29

No gate requires a minimum cluster count beyond both categories present
(`:900-907`, D gate `:2138-2145`); `n_clusters_tier1` is reported (`:3252`) but
not gated. Realised Gender Tier-1 has 7 clusters, two of them singletons
(templates 14, 22; per-template table in summary.json). m50-29's coverage sim
(superpopulation pooled mean coverage 0.888–0.900 vs nominal 0.95 at 10+10
clusters, `m50-29-bootstrap.md:124-137`) was not re-run; at 7 Gender clusters the
deficit would presumably be larger (**INFERRED**). Freeze §9 requires only the
percentile bootstrap (`SYNTHESIS-FREEZE.md:40`), so this is not a freeze
violation; D's CI-lo>0 is anti-conservative only under a superpopulation-of-
templates reading of the estimand, which the code cannot resolve (**UNKNOWN**
intent). Report §7 already discloses "≲ nominal" (`06…md:246-249`) but with the
wrong C (F30-1). No t/wild sensitivity exists in `exp6_analysis.py`.

## 7. Recommendations (no code changed by this audit)

1. **F30-1:** correct final-report §7 to C=17 Tier-1 (7 Gender + 10 Race) /
   C=18 eval (8 + 10); note the two singleton Gender templates.
2. **F30-3:** pin bootstrap seed in `config.exp6.json` (asserted equal to
   `DEFAULT_SEED`), expose `--seed` in the collect CLI, record numpy version in
   denominators; deduplicate the three `n_boot=10000` constants.
3. **F30-4/F30-5:** degeneracy via width tolerance; treat `ci95 is None` as
   failed explicitly; assert derived-fn key stability; align or document the
   empty-category pooled asymmetry.
4. **F30-2:** decide finite-20 vs superpopulation CI target in the freeze;
   if the latter, add a w1-11 t-sensitivity interval and a minimum-cluster report.

## Evidence index

- Engine: `exp6_analysis.py:1011-1133` (seed/entry/engine), derived `:1136-1186`,
  LOCO fix `:1219-1235`, columns/seeds `:2059-2060,2108-2120`, D gate `:2135-2145`,
  STRONG consumption `:2483-2502,2583-2593`, denominators `:3250-3252,3292-3298`;
  defaults `:176-177`; `_categories/_pooled/_ratio` `:896-931`.
- Run11: `reports/exp6-run11/summary.json` (sha256 `6e42fd6b…`), `gates.csv`,
  `per_pair_delta.csv`, `curve.csv`; collected records sha256 `c12134b2…`
  (matches committed receipt); report discrepancies `reports/06-minimal-subspace-curve.md:246-249`.
- Probes: stratification/pairing capture (500 draws, 0 violations); validity
  outlier probe (f 714/2000 vs full/θ/diff 2000/2000); degeneracy probes
  ([2,2] True; width-2e-16 False; all-invalid degenerate=False); missing-entry
  fallback; Path A full rerun (776s, whole-summary equality excl. provenance);
  Path B CSV reconstruction (9/9 CIs exact; seed+1 deltas ≤0.004; reversed rows
  ≤1 ulp on 3 endpoints); targeted tests 6 passed.
- UNKNOWN: numpy cross-version PCG64 stability; superpopulation-vs-finite CI
  target intent; coverage at realised C=7/10 (INFERRED worse than m50-29 sim).
