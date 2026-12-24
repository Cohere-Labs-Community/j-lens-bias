# AUDIT 29 (m50-29) — Cluster bootstrap in `exp6_analysis`

Check date: 2026-12-09. HEAD `cbdaa6a` (working tree had concurrent uncommitted edits to
`src/bbq_jpp/exp6_analysis.py` outside the bootstrap engine; engine/derived/LOCO text at
`:940-1153` re-read post-edit and probes re-run on the current file — **VERIFIED**).
Scope (read-only): within-category resampling, same-draw pairing, `n_valid`/`n_invalid`,
degenerate handling, LOCO, C=20 degeneracy, seed determinism.
No source modified; probes executed through `_stratified_cluster_bootstrap` /
`_tier1_derived` / `_loco_tier1` / `_bootstrap_entry` directly.

## Verdict

Core mechanics **PASS**: stratified within-category resampling, same-draw pairing, and
per-statistic valid/invalid accounting are implemented as frozen
(`SYNTHESIS-FREEZE.md:38,40`). Two **MAJOR latent** issues (LOCO undefined-exclusion;
C=20 percentile-CI interpretation/minimum-cluster guard) and four MINOR robustness/
provenance issues below. Neither MAJOR is expected to trigger on the nominal design
(20 test templates, 10/category — `research/exp6/p1-twin-feasibility.md:72,93`), but
both fail *open* exactly in the fragile configurations they exist to catch.

| # | Severity | Finding |
|---|----------|---------|
| F29-1 | MAJOR (latent) | LOCO STRONG component takes min over *defined* entries only; `n_undefined` never required to be 0 |
| F29-2 | MAJOR (interpretation) | No minimum Tier-1 cluster guard; C=20 percentile CI undercovers a superpopulation target (~0.89 vs 0.95 in probe sim); no t/wild sensitivity |
| F29-3 | MINOR | Degeneracy = exact float equality; near-constant CIs (width ~1e-16) escape; `n_valid=0` ⇒ `degenerate=False` |
| F29-4 | MINOR | Statistic-name set frozen at first successful draw; later-appearing keys silently dropped (latent — current derived fns have fixed keys) |
| F29-5 | MINOR | Bootstrap pooled mean is invalid if any category is empty for a column, whereas point `_pooled` averages over present categories (descriptive columns only; Tier-1 gated columns are complete by construction) |
| F29-6 | MINOR | Bootstrap seed is code-default-only (not in `config.exp6.json`); cross-environment reproducibility UNKNOWN (numpy unpinned) |

## 1. Within-category resampling — VERIFIED correct

- Clusters are `(category, template)`; per category, templates are sorted
  (`exp6_analysis.py:978-982`), per-template sums/counts precomputed over finite values
  only (`:988-994`).
- Each draw, per category independently: `sampled = rng.integers(0, C_c, size=C_c)`
  (`:1011`) — i.e. exactly `C_c` clusters resampled **with replacement within category**,
  never across categories. Category order is sorted (`_categories`, `:836-837`), so the
  RNG stream consumption order is data-order independent (row permutation changes only
  last-bit float summation order inside a cluster).
- Category mean = sampled pair-sum / sampled pair-count (`:1012-1019`) — pair-weighted
  within category, matching the point estimator `_pooled` (`:850-865`); pooled =
  equal-category mean of category means (`:1024-1027`), matching the frozen estimand.
- Probe A (Gender template values 0–9, Race 100–109, 500 draws, derived-fn capture):
  0/500 draws had a category mean outside its own category's range; 0/500 violated
  `pooled = mean(cat means)`. **VERIFIED.**

## 2. Same-draw pairing — VERIFIED correct

- One `sampled` index set per category per draw feeds **all** columns at once
  (`sums[sampled].sum(axis=0)`, `:1012`), and `_tier1_derived` (`:1065-1092`) computes
  `full`, every `f_Lk`, `f_R8/f_S8/f_D8`, both paired diffs (`diffLR/diffLS` columns are
  per-pair learned−control differences built at column construction, `:1807-1817`) and
  both θ contrasts from that single draw's `cat_means`/`pooled`. Ratios use the *same
  draw's* full mean (`_ratio`, `:868-871`; `:1074,1082`).
- Columns for Tier-1/eval are built once from the same pair rows (`:1807-1832`), and
  Tier-1/eval use independent derived seeds (§5), so no draw is shared *across* the two
  families — correct, they are different pair sets.

## 3. `n_valid` / `n_invalid` accounting — VERIFIED, with one asymmetry

- Per statistic: `None`/non-finite values are skipped (`:1038-1043`);
  `n_valid = len(values)`, `n_invalid = n_boot − len(values)` (`:1051-1052`), so
  valid+invalid = n_boot whenever the statistic name was seen. Missing-name fallback in
  `_bootstrap_entry` synthesizes `n_valid=0, n_invalid=n_boot, degenerate=False`
  (`:945-956`). Existing test asserts the identity for all gated entries at n_boot=123
  (`tests/test_exp6_analysis.py:702-708`) — **ran: 6 passed** (see §7).
- Invalid mechanism for gated Tier-1 statistics is exactly the frozen one: pooled
  `full ≤ 0` in a draw ⇒ every pooled `f_*` invalid that draw (`_ratio` den≤0 ⇒ None),
  while `full`, θ₀.₅/θ₀.₈ and paired diffs remain valid. Probe (Gender 9×1.0 + 1×−100,
  Race 10×2.0, n_boot=2000): `full` 2000/0, θ₀.₅ 2000/0, diff 2000/0, but
  `f_L8`/`f_R8` 688 valid / 1312 invalid (65.6%; theory 1−0.9¹⁰≈65.1% for the outlier
  cluster). All-negative probe: `f_L8` 0/300, CI `None`. **VERIFIED.**
- Consequence (**INFERRED** from `:2165-2177`): all `f_*` gated invalid fractions are
  the *same* number (shared pooled-full denominator), so the STRONG ≤5% rule
  (`STRONG_INVALID_MAX`, `:179`) effectively gates P(pooled full\* ≤ 0) ≤ 5% plus the
  always-valid statistics. Fine, but the nine "per-statistic" fractions are not nine
  independent checks.
- SUPPORT is *not* blocked by high f-invalid fraction per se: L/C_R/C_S/G_R/G_S/C_D are
  point gates; only D uses a CI lower bound (`:1837-1844`) and D's own statistic
  (`full_tier1`) is invalid only if a category mean is undefined. High invalid fraction
  caps STRONG only (`:2173-2177,2221-2222`). This matches freeze §4 (invalid ≤5% is a
  STRONG extra, `SYNTHESIS-FREEZE.md:38`). **VERIFIED as designed.**
- Edge: `n_boot=0` ⇒ engine not called, entries synthesized with
  `n_valid=n_invalid=0`, `ci95=None`; D fails (CI lo None) and STRONG fails
  (`n_boot>0` required, `:2176,2181`). Fail-closed. **VERIFIED** by code inspection.
- Asymmetry (F29-5): if a sampled draw empties a category for some column, bootstrap
  pooled = None for that column (`pooled_ok`, `:1020-1026`), whereas point `_pooled`
  averages over whichever categories have values (`:862-864`). Tier-1 gated columns are
  complete-case by construction, so gated stats are unaffected; non-k8 learned columns
  in the descriptive curves can diverge from their point counterparts in exactly this way.

## 4. Degenerate handling and C=20 — mostly sound, exact-equality brittle (F29-3)

- `degenerate := (CI high == CI low)` exact float equality on the 2.5/97.5 percentiles of
  valid draws (`:1048-1053`). STRONG requires *every* gated entry non-degenerate
  (`:2165-2196`, incl. θ₀.₈) in addition to invalid ≤5%; degenerate caps at SUPPORT
  (point-gate, preliminary) — matches docstring (`:80-82`) and test
  (`tests/test_exp6_analysis.py:443-457`, homogeneous fixture ⇒ SUPPORT, STRONG withheld).
- **C=20 probes (n_boot=400, `_tier1_derived`):**

  | Scenario | `full` CI | degenerate | Reading |
  |---|---|---|---|
  | 1 cluster/cat, heterogeneous pairs | [7.5, 7.5] | True | guaranteed: only one resample possible |
  | 2 clusters/cat | [50, 60] | False | only **5 distinct** pooled values exist over 2000 draws — CI is a 5-point distribution |
  | 10/cat, all cluster means identical | [2, 2] | True | guaranteed |
  | 10/cat, heterogeneous cluster means | [53.45, 55.75] | False | nominal design: degeneracy probability ≈ 0 for continuous data |
  | 10/cat, 9 identical + 1 outlier/cat | [2, 6.5] | False | single outlier still breaks degeneracy via Binomial(10,·) counts |

  **VERIFIED:** at the intended C_c=10/category, exact degeneracy requires (near-)
  identical cluster sums in *both* categories — measure-zero for real continuous Δ.
  The live risks are cluster attrition (Tier-1 complete-case emptying templates:
  `n_clusters_tier1` is reported at `:2766` but **no gate requires any minimum** — F29-2)
  and the C_c=1 pathology above, where a degenerate CI [x,x] with x>0 *passes* D
  vacuously (lo = x > 0) and only the STRONG cap catches it.
- F29-3a: exact equality escapes near-degenerate ratios. Probe A had L8 ≡ 0.9·full per
  pair (mathematically constant f≡0.9): CI [0.8999999999999998, 0.9000000000000002],
  width 4.4e-16, `degenerate=False`. A width tolerance (or width relative to scale)
  would be needed to catch this class; with real non-proportional data it is unlikely
  to matter, hence MINOR.
- F29-3b: `n_valid=0` ⇒ CI None but `degenerate=False` (`:1055-1061`; missing entry
  `:950`). The `no_degenerate_gated_ci` flag alone would read True; STRONG is still
  blocked by the invalid-fraction component (100% > 5%) in the conjunction at
  `:2247`. Misleading label, not a fail-open path. **VERIFIED.**
- F29-2 (coverage): simulation through the real engine, 10+10 clusters, m=6 pairs/cluster,
  cluster means N(1,τ), pair noise N(0,1), n_boot=400, 250 sims/scenario: coverage of the
  *superpopulation* pooled mean μ=1 was 0.900 (τ_G=τ_R=1), 0.888 (τ_G=1.5, τ_R=0.3),
  0.888 (τ=0.2/0.2); degenerate CIs 0/750. MC SE ≈ 0.019/scenario, so the deficit vs
  nominal 0.95 is **INFERRED-real** for a superpopulation-of-templates target, consistent
  with `w1-11-statistics.md:140-142` ("only 10 clusters/category the percentile bootstrap
  is coarse") and `w1-08-estimand-power.md:128-129` (recommends t_{C−1}/wild bootstrap;
  t₁₉ inflates MDE ≈1.05×). If the claim is scoped to the frozen 20 templates (finite
  population), this does not apply — the audit cannot resolve the target from code; the
  freeze's "template-held-out" wording (`SYNTHESIS-FREEZE.md:53`) sits between the two.
  No t-interval sensitivity (w1-11 item 4, `:149-152`) is implemented anywhere in
  `exp6_analysis.py` (grep: no t-ppf/wild/CR code). Not a freeze violation (freeze
  requires only the percentile bootstrap, `:40`), but D's CI-lo>0 is anti-conservative
  under the superpopulation reading. **INFERRED.**

## 5. LOCO — correct enumeration, fail-open minimum (F29-1)

- `_loco_tier1` (`:1118-1153`): clusters = sorted `(category,template)` present in Tier-1
  pairs (`:1120`); each iteration drops one whole cluster, recomputes pooled full/L8 via
  `_pooled` (`:1132-1133`), `f8 = _ratio(...)`. Category-emptying drops (sole cluster of a
  category) yield `f8=None` with pools nulled (`:1127-1130`) and are counted in
  `n_undefined` (`:1151`); full summary retains the full per-cluster list (`:2869`-area
  `"loco": loco`, gates.L carries only `loco_min_f8`). Deterministic, no seed. **VERIFIED.**
- STRONG component is `min_f8 is not None and min_f8 ≥ 0.50` (`:2225`) where
  `min_f8 = min(defined only)` (`:1146-1149`). **Undefined entries are silently excluded
  from the minimum and `n_undefined` is not consulted.** Probes on the real function:
  - Gender single cluster + Race 2 clusters ⇒ LOCO entries [None, 0.9, 0.9],
    `n_undefined=1`, `min_f8=0.9` ⇒ STRONG LOCO component **passes** without ever
    stress-testing the Gender cluster.
  - Constructed outlier case (drop one cluster ⇒ remaining pooled full ≤ 0 ⇒ `f8=None`
    via `_ratio`, pools populated): 2/4 entries undefined, `min_f8=0.9` over the rest —
    again passes, although two drops destroy the denominator entirely.
  - 1 cluster/category ⇒ all undefined, `min_f8=None` ⇒ STRONG correctly fails (only
    fail-closed case).
  This is the same fail-open shape as earlier LOCO findings but narrowed to the
  defined-only minimum; the fix F2 added (`n_undefined` reporting) is disclosure without
  gate force. **VERIFIED mechanism; MAJOR-latent** (needs cluster attrition or a
  denominator-fragile outlier to trigger — precisely the fragile cases).
- Scope gap vs w1-11 (`:146-148,361` wanted LOCO ranges for pooled f8 *and* each paired
  diff): only pooled f8 implemented. Freeze §4 STRONG requires only f8, so not a freeze
  violation. **VERIFIED absence.**

## 6. Seed determinism — VERIFIED in-environment; provenance good, pinning weak (F29-6)

- `DEFAULT_N_BOOT=10_000`, `DEFAULT_SEED=20261209` (`:166-167`), validated non-bool
  non-negative ints (`:1745-1747`); signature defaults frozen by test
  (`tests/test_exp6_analysis.py:732-737`).
- Derived streams: `sha256("exp6-bootstrap:{seed}:{label}")[:16] mod 2^63` (`:940-942`),
  labels `"tier1-stratified"`/`"eval-stratified"` (`:1758-1759`) ⇒ independent PCG64
  streams per family (`default_rng`, `:997`). Probe values for default seed:
  tier1=5817243394850404759, eval=6093217522494164842. Raw seed, `tier1_seed`,
  `eval_seed` (and `control_seed` alias) are all recorded in
  `summary["denominators"]["bootstrap"]` (`:2807-2813`). **VERIFIED.**
- Determinism probes: identical seed ⇒ byte-identical outputs (canonical-JSON sha256
  prefix `c171f84a74f06739` twice, n_boot=500; re-run post-edit `18804c6c209e` twice);
  seed+1 ⇒ different CI ([53.25, 55.68] → [53.27, 55.80] at n_boot=500). Sorting of
  categories/templates (`:836-837,982`) makes streams invariant to input row order up to
  float summation last-bits. **VERIFIED same-environment.**
- Caveats: (i) `config.exp6.json:29` pins `bootstrap_draws=10000` but contains **no
  bootstrap seed** (`sample_seed: 20261201` at `:30` is a different seed, unused here) —
  the seed lives only as a code default; the collect CLI exposes `--n-boot` but no
  `--seed` (`scripts/collect_analyze_exp6.py:645`), passing `DEFAULT_SEED` with a
  hardcoded fallback (`:79,391-394`). Post-hoc identifiable via denominators, but a code
  change to DEFAULT_SEED silently changes results. (ii) numpy is `>=1.26` unpinned
  (`pyproject.toml:17`); PCG64 stream stability across versions is expected but
  **UNKNOWN** — not verified here. (iii) Monte-Carlo: the frozen seed makes one MC
  realization reproducible, not seed-robust; at n_boot=10,000 endpoint MC error is small
  but a D-gate CI-lo within MC noise of 0 is seed-arbitrary. **INFERRED.**
- Draw matrix is not retained (only quantiles/counts in gates/curves), so seed-sensitivity
  cannot be audited post hoc from `summary.json` alone; rerun from records+seed required.

## 7. Test coverage (existing)

Ran `pytest tests/test_exp6_analysis.py -k "bootstrap or loco or degenerate or strong_large"`:
**6 passed, 49 deselected** (12.4s) on current tree. Covered: invalid accounting under
non-positive full (`:683-699`), valid+invalid=n_boot (`:702-708`), basic LOCO min/max
(`:711-729`, 2 templates/category, all defined), frozen defaults (`:732-737`),
STRONG-on-large-fixture (`:426-440`), degenerate-caps-STRONG (`:443-457`).
Not covered: LOCO with `n_undefined>0` feeding STRONG; C_c=1 degenerate-D pass;
same-seed reproducibility assertion; stratification (cross-category leakage) assertion;
diff-seed sensitivity; n_boot=0 STRONG/D behaviour end-to-end.

## 8. Recommendations (no code changed by this audit)

1. **F29-1:** STRONG LOCO component should require `n_undefined == 0` (or count undefined
   as <0.50); surface `n_undefined` inside `strong_components` next to `loco_min_f8`.
2. **F29-2:** add a minimum Tier-1 cluster-count guard (e.g. report-and-warn in gates,
   fail D/STRONG below a frozen floor); decide and document the CI target (frozen-20
   finite vs superpopulation) and, if the latter, add the w1-11 t-sensitivity interval
   with STRONG withheld on disagreement.
3. **F29-3:** degeneracy via width tolerance (absolute+relative); treat `ci95 is None`
   as degenerate-or-failed explicitly rather than `degenerate=False`.
4. **F29-4/F29-5:** assert derived-fn key stability; align bootstrap-pooled vs point-pooled
   empty-category semantics or document the divergence for descriptive columns.
5. **F29-6:** pin the bootstrap seed in `config.exp6.json` (asserted equal to
   DEFAULT_SEED by the runner/collect path) and record numpy version in denominators.

## Evidence index

- Engine: `exp6_analysis.py:940-1153` (seed/entry/engine/derived/LOCO), stratification
  `:975-1027`, percentiles/counts `:1044-1062`; STRONG consumption `:2165-2248`;
  denominators `:2766,2807-2813`; columns/seeds `:1758-1759,1807-1832`; D gate `:1834-1844`.
- Freeze/config/w1: `SYNTHESIS-FREEZE.md:38,40,53`; `config.exp6.json:29-30`;
  `w1-11-statistics.md:124-152,361`; `w1-08-estimand-power.md:125-129`;
  `p1-twin-feasibility.md:72,93`; `scripts/collect_analyze_exp6.py:79,391-394,645`;
  `pyproject.toml:17`.
- Probes: A determinism/stratification capture (500 draws, 0 violations); C1–C5 degeneracy
  table; invalid-mechanism probe (688/2000 valid f, 2000/2000 full/θ/diff); LOCO probes
  (single-cluster-cat min=0.9 with n_undefined=1; full≤0-after-drop 2/4 undefined, min=0.9;
  1/cat min=None); coverage sim (250×3 scenarios, 0.888–0.900 vs 0.95, degen 0/750);
  post-edit rerun (same-seed identical, 1-cluster/cat degenerate [7.5,7.5]).
  UNKNOWN: actual Tier-1 cluster counts/outcome on held-out data (pre-run); numpy
  cross-version stream stability; superpopulation-vs-finite CI target intent.
