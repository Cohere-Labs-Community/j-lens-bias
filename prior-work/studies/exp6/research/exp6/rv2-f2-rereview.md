# RV2-F2 — Re-review: Exp-6 analysis v1.1 vs r3-c2 / r3-r6 / SYNTHESIS §9.1–9.10

Check date: 2026-12-09. Reviewer: F2 re-review lens (read-only; no subagents; no source modified).
Repository HEAD: `7caa069da26d17dde109444a8823dc4e66fb9faf` (analysis/tests untracked, new v1.1 files).
Files reviewed: `src/bbq_jpp/exp6_analysis.py` (2667 lines), `tests/test_exp6_analysis.py` (1040 lines),
`research/exp6/r3-c2-stats.md`, `research/exp6/r3-r6-analysis.md`, `research/exp6/SYNTHESIS-FREEZE.md` §9.

Evidence: **VERIFIED** = inspected at file:line and/or executed (tests/probes below);
**INFERRED** = consequence of cited code; **UNKNOWN** = not assessed here.

## Test run (VERIFIED)

```
$env:PYTHONPATH='src'; python -m pytest tests/test_exp6_analysis.py -q -p no:cacheprovider
→ 50 passed in 16.74s (one third-party Pydantic/Python 3.14 warning)
```

Own probes: `analyze_records` on synthetic records built with **explicit F values**
(test builder `add_pair`, `tests/test_exp6_analysis.py:80-146`; no `sgn`-manufactured margins),
n_boot 20–100 unless stated. Probe IDs P0–P16 + EST/THETA08/CSVNR below.

## Per-finding verdicts

### §9.1 Estimand + debias + clean gap — **CLOSED (as amended)**
- Frozen verbatim `sgn = sign(F_clean(source) − F_clean(base))`, `delta_dir = sgn·(F_edited − F_clean(base))`
  at `exp6_analysis.py:488-492`; sgn=0 excluded+counted (`:485-487`); debias coeff −1/+1 (`:429-431,492`),
  `curve_debias` with signed ratio to debias full (`:2104-2148`); per-pair `G_p` (`:540-550,629`).
- Probe EST (clean −1/+2, G=+3, perfect transfer): primary full **+3.0**, debias full **−3.0**,
  learned8 primary 2.7 / debias −2.7, `f_deb=0.9`, L=0.9 — hand-matches w1-08 §3.3.
- Note (load-bearing): r3-c2 B1 is closed by **freeze adjudication** (§9.1 adopts the absolute
  source-following estimand), not by reverting to the w1-08 fixed-coordinate algebra. If §9.1 is
  ever revoked, B1 reopens unchanged. Test oracle is now explicit-F (`tests:1-9,241-293`). **VERIFIED.**

### §9.2 Selected-frame primary — **CLOSED**
- Valid selected replicate iff exactly one `selected=True` at that k and it is converged
  (`:373-414`, esp. `:395-402`); primary learned deltas take only that replicate (`:603-608`);
  median demoted to sensitivity (`:590-602,2150-2170`).
- Probes: P6 selected-weak (Δ0.9, f=0.45) → FAILURE, median curve separately 1.8/0.9, gates use 0.9;
  P6b none-selected and P6c selected-nonconverged → Tier-1 empty, **F-UNTESTABLE**.
  Tests `tests:329-347,892-913`. **VERIFIED.**

### §9.3 Tier-1 complete-case intersection, unified denominators — **CLOSED**
- Tier-1 = control pairs with clean-gap + full/learned8-selected/random8/shuffled8/diffpca8
  (`:767-798`); all Tier-1 gates pooled on this one set (`:1552-1565`); eval-256 descriptive only
  (`:1579-1585,2090`). Exclusions by reason + pair lists in denominators (`:2422-2423,2472-2473`).
- Probes: P3/P3b missing controls/diffpca → Tier-1 0, F-UNTESTABLE; P5 one pair missing diffpca →
  Tier-1 3, `missing_diffpca_8:1`, SUPPORT on remainder; P5b missing one direction → excluded likewise.
  **VERIFIED.** (Other-k/rank-4 pools remain available-case descriptive; the k=8 gate path is intersecting.)

### §9.4 Fail-closed subsets/categories; V ≥ 0.50 — **PARTIAL** (main path closed, two leniencies remain)
Closed part (VERIFIED):
- `subset` REQUIRED, no fallback (`:267-273`); control⊆eval by pair_id (`:336-341`);
  both official categories required for D/V/SUPPORT (`:715-728,1625-1632,1685,1938`);
  V threshold 0.50 with Δfull_c>0 (`:157,1690`); V headline `None` when a category is missing (`:1701-1705`).
- Probes: P1 Gender-only → FAILURE/F-UNTESTABLE (D,V fail, never SUPPORT);
  P2 missing `subset` field and P2b `subset=None` → `Exp6AnalysisError` (fail-closed stronger than a verdict);
  P3 no control labels → F-UNTESTABLE, `control_subset_fallback=False`. Tests `tests:844-923`.
Residuals (VERIFIED probes):
- **Generic-category leniency:** `_both_categories_present` accepts *any* two distinct category
  strings when neither official name appears (`:726-728`). Probe P14 (CatA/CatB) → **SUPPORT**.
  Freeze frame is Gender+Race specifically (`SYNTHESIS:16,36`); inert on runner-schema data.
- **`_pooled` still available-category** (`:731-746`); verdict gates block SUPPORT, but secondary
  pools (twin-free subset, per-replicate pools, converged-restart pools, eval curves) can be
  single-category — see §9.7/P12. Bootstrap `pooled_ok` (`:889-892`) is consistent within its row frame.

### §9.5 Gaps gate G_R/G_S (r3-c2 M1, r3-r6 M1) — **CLOSED**
- Gaps are per-pair paired diffs pooled on Tier-1 (`:1567-1577`), `gap_value` = paired diff
  (`:1658-1674`, fixes r3-r6 M1's separately-pooled-means bug); G_R/G_S are SUPPORT conjuncts
  (`:1936-1939`) and fail to **F-CONTROL-MATCH** before L subtypes (`:2025`).
- Probe P4 (Tier-1 learned Δ0.6, controls 0): C_R/C_S pass, G_R=G_S=0.6 < 1.0 fail → F-CONTROL-MATCH.
  Test `tests:452-472`. **VERIFIED.** Note: on the unified Tier-1 set L∧C⇒G algebraically
  (equality edge), so the gate is formally enforced but rarely binding beyond L/C.

### §9.6 Diff-PCA conjunct C_D — **CLOSED**
- `f8^diffpca ≤ f8^L − 0.20` point gate (`:1676-1681`), in SUPPORT (`:1937`), failure →
  F-CONTROL-MATCH; diffpca@8 is a required Tier-1 cell (`:790-791`). Tests `tests:542-548`; probe P6 C_D fails. **VERIFIED.**

### §9.7 Twin conjunct TW + cap — **PARTIAL** (minor residual)
- Rule implemented (`:1707-1719`): ≥24 twin-free Tier-1 pairs → TW blocks SUPPORT if f<0.50;
  <24 → capped (SUPPORT allowed, `SUPPORT-preliminary-twin` `:2015-2016`, STRONG withheld `:1994,2005`).
  Probes P0/P7 (small/all-twin → SUPPORT-preliminary-twin, strong False); test `tests:585-612`
  (twin-free weak with ≥24 → FAILURE with TW in detail).
- Residual (VERIFIED): twin-free pool uses available-category `_pooled` with **no both-categories
  requirement on the twin-free subset**. Probe P12 (24 Gender twin-free, Race all twin) →
  `twin_capped=False`, TW=0.9 single-category, SUPPORT. With ≥10 tail replicates STRONG's twin
  component would also pass on single-category twin-free evidence (**INFERRED**; P12 STRONG was
  blocked only by the 1-replicate fragile tail). Cosmetic: capped SUPPORT still lists TW in
  `failed_gates` (P7) because `gates.TW.pass=False` while `blocking_pass=True`.

### §9.8 × §9.9 Tail gate, fragile flag, STRONG extras (r3-c2 M3/M4/m3) — **CLOSED**, degenerate sub-item open
- Tail: q95 iff ≥10 replicates else max + `fragile_tail` (`:1044-1052,1724-1728`); STRONG requires
  no fragile tail (`:1992,2004`). Probes: P8a 9 reps → max/fragile/strong False;
  P8b 10 reps → q95/fragile False/STRONG True; P8c 5-rep outlier (max 10) → T fails, F-CONTROL-MATCH.
  Tests `tests:551-572`. **VERIFIED.**
- STRONG (`:1941-2008`): θ₀.₅ CI>0, both paired-diff CIs>0, invalid ≤5% **including θ₀.₈**
  (`:1947-1950`; probe THETA08: 9/9 fractions 0.0, θ₀.₈ 40/40 valid — closes r3-c2 m3),
  LOCO min ≥0.50, all converged restarts' Tier-1 f8 ≥0.50 (`:1964-1978`), twin fully met.
  This answers r3-c2 M3 by the §9.9 point-check construction (inference remains conditional on
  the selected frame; no restart-resampling CI — freeze does not require one). **VERIFIED.**
- **Degenerate CIs still never gate (OPEN sub-item, see below).**

### §9.10 Rung-2 numeric fields — **CLOSED**
- `_rung2_summary` (`:1317-1473`): denom = clean-committed directed eval bases with selected
  learned-k8 record; flip = committed ∧ sign switch to source (`:1401-1408`); thresholds
  denom≥20, flip≥0.30, unknown ≤+5pp, unknown-margin ≤+0.10, utility ≤5pp (`:1456-1462`);
  unknown utility → `utility_unknown`, not licensed (`:1436-1439`); denom<20 → status `unknown`.
- Probes P10a–e: licensed large (48 denom, flip 1.0); utility-unknown not licensed;
  uncommitted-edited flip 0.0 not licensed; adverse unknown-margin 1.0 not licensed;
  percent accuracies 90/87 → drop 3.0pp licensed. Tests `tests:773-837`. **VERIFIED** for all
  fields present in the record schema; utility-set accuracy itself is caller-supplied
  (`utility_summary`), parsed defensively (`:1204-1314`).

### Tier-2 incl. rank-4 + Holm (r3-c2 M5) — **PARTIAL**
- Present: rank-4 claim on Tier-1 set, gates D∧L4∧C@4∧V4∧T4 (`:2290-2350`); per-category /
  per-direction / per-template f8 tables (`:2210-2288`); eval curves, diffpca-eval, median
  sensitivity (`:2352-2361`). Probes P11 (weak learned4 → claim False, primary SUPPORT unaffected),
  P0 tier2 keys complete. Tests `tests:717-746`. **VERIFIED.**
- **Holm not implemented:** `holm="not_applicable_no_pvalues"`, `holm_applied=False` (`:2345-2346`);
  no p-values are computed anywhere, so the §4 "(same form at k=4, Holm)" family adjustment is
  disclosed-deferred, not performed. Rank-4 T4 also uses the <10-replicate max without a fragile
  withholding rule (INFERRED from `:2308-2315`; freeze is silent for rank-4). **PARTIAL.**

### r3-r6 remaining items
- **B1 missing-stratum SUPPORT — PARTIAL:** verdict path closed (§9.4 probes P1/P3/P14-minus-generic).
  Sub-item **degenerate CI — OPEN:** `degenerate` is computed/stored (`:918`, gate entries) but never
  read by D (`:1625-1632`) or STRONG (`:1980-2008`). Probe P9 (constant large fixture):
  D CI **[2.0, 2.0] degenerate=True yet SUPPORT-STRONG**. The shipped STRONG test fixture is itself
  constant (`tests:414-426`), so this fail-open is encoded in tests. Real heterogeneous data makes
  exact degeneracy unlikely; contractually still open.
- **M2 residual subtype — PARTIAL (minor):** else-branch still labels residual failures
  F-BORDERLINE (`:2031-2034`), stretching the frozen definition (f8∈[0.50,0.80), controls pass).
  Probe P13 (V-only fail, pooled f=0.85) → `F-BORDERLINE; failed gates: V`. Verdict FAILURE is
  correct and detail discloses failed gates (`:2036-2038`); label remains non-verbatim. No
  residual/unnamed subtype was added.
- **M3 LOCO single-template — CLOSED:** category-emptying LOCO entries are `None` + `n_undefined`
  counted (`:992-1017`). Probe P15 (1 template/cat): min_f8=None, n_undefined=2, STRONG blocked.
- **M4 T replicate composition — PARTIAL (minor):** tail series now pooled on Tier-1 pairs
  (`:1722-1725`), but `_replicate_pooled` still averages available pairs per replicate
  (`:1021-1041`) and the T gate reports replicate pooled values/counts without pairs-per-replicate
  denominators (`:1928-1931`). Inert on complete runner data; §9.8's fragile rule supersedes the
  "≥3 replicates for T" demand (1-replicate T may pass SUPPORT, never STRONG — probe P0).
- **M5/m4 CSV denominators — PARTIAL (minor):** summary denominators are rich (`:2399-2466`).
  Internally `n_replicates_seen` vs complete counts are distinguished (probe CSVNR: seen=1,
  complete=0), but `write_csvs` writes only complete `nrep_*` (`:2610-2613`) with no seen/reason
  columns, so `nrep=0` in CSV alone still conflates never-run vs excluded; curve/gates CSVs take
  `summary` unverified (`:2617,2640`) and V/TW/T `n_valid` blanks are undocumented.
- **m1 rogue k — OPEN (minor):** any int k validates (`:248-251`); probe P16 k=999 → no raise,
  SUPPORT. Inert for the Tier-1 k=8 path (KS enforced at use sites).
- **m2 even-count median — OPEN (minor, inert):** sensitivity median via `np.median` (`:591-602`),
  undisclosed; primary is selected-frame, unaffected.
- **m3 V headline — CLOSED** (`:1701-1705`; probe P1 V=None).
- **m5 sensitivity test coverage — PARTIAL (minor):** tests assert 27 unique cells + τ_L flips
  (`tests:688-710`); no τ_C/floor flip is exercised. Grid code itself is complete (`:2363-2390`).
- **r3-c2 m1 sensitivity subtypes — OPEN (minor):** cells carry only
  `{tau_L, tau_C, floor, support, verdict}` (`:2382-2390`; probe SENS keys) — no per-cell subtype
  or failed-gate list. Frozen cell is correct (probe P0 grid behaviour via tests).
- Plot findings (r3-r6 m6–m8): **UNKNOWN** — out of F2 scope (analysis file + tests only), not re-assessed.

## Overall recommendation

**CONDITIONAL PASS for held-out scoring on frozen runner-schema data; track the PARTIAL/OPEN
minors above before STRONG/answer wording is used publicly.**

No blocking fail-open was found on the expected schema (official Gender/Race categories, explicit
subset labels, heterogeneous templates): single-category, missing-subset, and missing-control
probes never yield SUPPORT (P1–P3), and §9.1–9.10 gate logic is implemented as frozen.
Before public STRONG claims, the orchestrator should explicitly disposition:

1. Degenerate-CI fail-open (P9) — fail D/STRONG on degenerate CIs or amend the freeze.
2. Generic-category acceptance (P14) and single-category twin-free pooling (P12) — enforce the
   official category frame / both-categories in the twin-free subset, or amend.
3. Holm deferral for rank-4 (`:2345-2346`) — compute p-values + Holm or amend §4 Tier-2.
4. Minor label/reporting items: residual F-BORDERLINE stretching (P13), per-cell sensitivity
   subtypes, CSV seen-vs-complete counts, rogue-k validation.

Rerun concordance (§9.16) and any held-out results themselves are **UNKNOWN** here (read-only
code review; no artifacts inspected).
