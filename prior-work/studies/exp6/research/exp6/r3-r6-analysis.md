# ROUTINE REVIEW F — Exp-6 analysis implementation (R3–R6 lenses)

Date: 2026-12-09. Reviewer role: routine, read-only (no source modified).
Scope: `src/bbq_jpp/exp6_analysis.py` (1458 lines), `tests/test_exp6_analysis.py` (573 lines),
`scripts/plot_exp6.py` (586 lines), audited against `research/exp6/SYNTHESIS-FREEZE.md` §3–§4.
Claims labelled VERIFIED (inspected + test/probe executed) or INFERRED (impact reasoning).

## Test run (VERIFIED)

```
$env:PYTHONPATH='src;scripts'; python -m pytest tests/test_exp6_analysis.py tests/test_plot_exp6.py -q
→ 34 passed in 72.97s   (test_exp6_analysis.py: 29 collected; test_plot_exp6.py: 5 collected)
```

(Without `PYTHONPATH=src` collection fails with `ModuleNotFoundError: bbq_jpp` — environment setup, not a code failure.)

## VERIFIED correct

- **Orientation sign, s=0** (`exp6_analysis.py:345-350`): `sgn = sign(clean_fixed(source) − clean_fixed(base))`;
  `gap == 0.0` records are excluded and counted in `zero_orientation_records`; missing clean base/source
  counted separately (`:337-344`). `test_exp6_analysis.py:153-197` anchors both clean orders and the s=0 count (4).
- **Both-directions requirement** (`:366-372`): a (pair, arm, replicate) bucket must contain both
  `DIRECTIONS`, else the replicate is excluded and counted (`incomplete_direction_replicates`);
  pair delta = mean of the two oriented directed effects. Duplicate oriented effects fail closed (`:359-361`).
  Test `:200-212` covers a deleted direction.
- **Restart median vs replicate-mean controls** (`:392-396`): per-replicate pair deltas first collapse by
  *median* for `learned` only (`np.median`), by *mean* for every other arm incl. random/shuffled/full.
  Test `:219-230` discriminates (learned median 1.8 vs mean 3.6; random mean 0.6).
- **Ratio-of-means, equal-category pooling (both categories present)** (`:450-471`): pooled = mean of
  per-category means; `f = Δ̄/Δ̄_full`, `None` when denominator ≤ 0. Tests `:233-262` discriminate
  ratio-of-means from mean-of-ratios and equal-category from pair-weighted pooling.
- **Bootstrap strata** (`:524-550`): clusters are `(category, template)` resampled *within* category,
  `n_templates` draws per category — the correct strata for the equal-category pooled estimand.
  **Same-draw pairing**: one sampled cluster set per category feeds all columns (`:550-558`), and all
  derived stats (ratios, θ contrasts, paired diffs) are computed once per draw (`:567-582`).
  Invalid (non-positive full denominator) draws are counted per statistic, `n_valid + n_invalid = n_boot`
  (`:584-600`). Tests `:372-394`. Eval/control families use separate derived seeds (`:888-889`) but no
  gated statistic crosses the two families except STRONG's combination of per-family entries — sound.
- **LOCO (basic case)** (`:643-668`): leave-one-`(category,template)`-out, pooled `f_8` recomputed, min
  reported. Test `:397-411` (min 0.25 / max 0.75) matches hand calculation.
- **Sensitivity grid completeness** (`:1249-1273` + `:841-860`): full Cartesian product
  τ_L∈{0.5,0.65,0.8} × τ_C∈{0.2,0.3,0.5} × floor∈{0,0.25,0.5} = 27 cells; D/L/C_R/C_S recomputed from
  the frozen point estimates; V and T passed unchanged (`:1259-1260`). Matches SYNTHESIS §4:39.
- **Gate formulas / thresholds** (`:953-958, :965-971, :977-999, :1015, :1021-1022, :1127, :1147-1166`):
  D (≥0.25 ∧ lower CI>0), L (f₈≥0.80), C_R/C_S (f₈≤0.30, control-subset full denominator re-estimated
  `:893,905-906,1231-1245`), V (both categories), T (learned > q95 of both control replicate series),
  SUPPORT = D∧L∧C_R∧C_S∧V∧T, STRONG components as frozen. Subtype precedence D→controls→large-k→
  no-transfer→borderline (`:1174-1183`) matches §4:39. Control-denominator test `:331-355` discriminates.
- **Defaults frozen** (`:127-128, :880-883`): `n_boot=10_000`, seed `20261209`; test `:414-417`.
- **Flips denominators** (`:736-784`): rates are `None` at zero denominator; definition explicitly says
  letter flips are not identifiable from the schema. Test `:452-469`.
- **CSV nulls** (§ CSV below): missing deltas/CIs write empty fields via `_fmt` (`:1341-1346,1400,1420-1426,1444-1451`), never 0.
- **Plot null handling — no fabricated CI** (`plot_exp6.py:45-75,375-383,437-448`): `_get_ci` returns `None`
  for missing/non-finite/inverted CIs; error bars and CI bands are drawn only when a CI exists; missing
  `f`/`CI`/controls are annotated "not estimable" (`:406-409,423-424,437-452`); empty panels print
  "not estimable" (`:447-448,498-499,536-537`). Nothing constructs a CI from a point estimate.

## BLOCKING

### B1. Available-category pooling fails open: SUPPORT (even STRONG) on a missing stratum — VERIFIED by probe
`exp6_analysis.py:450-465` (`_pooled`), `:521,563-566` (bootstrap), `:1127,1147-1166` (gates/STRONG).

- Point pooling averages only categories with an available mean (`means` list, `:462-464`); a category
  whose pairs are absent from the subset — or whose column is entirely missing at delta level — is silently
  dropped, so e.g. `f_8^{R,ctrl}` can be a single-category ratio while the gate still passes (`:1021-1022`).
  V guards only eval full/learned, not the control contrasts, so SUPPORT can issue on one-category control evidence.
- Bootstrap inconsistency: pooled requires all categories *present in the row list* (`pooled_ok`,
  `:563-566`). If rows are present but the column is empty in one category, every draw is invalid (CI `None`)
  while the point gate passes; if the category's pairs are absent entirely, the bootstrap happily pools the
  single remaining category and can produce degenerate CIs.
- `degenerate` (CI low==high, `:592`) is stored in gate entries (`:1045,1059,1079,1096`) but **never read**
  by D or STRONG (`:1147-1166`), so a zero-width CI satisfies "lower CI > 0".
- **Probe (executed)**: `make_dataset()` with all Race control pairs removed →
  `verdict=SUPPORT, strong=True`, `C_R value=0.1 pass=True, ci95=[0.1,0.1], n_valid=50/50`,
  `denominators.n_pairs_by_category.Race.control=0`. The denominators disclose the hole; the verdict ignores it.
- Freeze reference: SYNTHESIS §4:31 pooled = equal-category mean (both categories by the §2 stratified
  design, :16). Verdict machinery must fail closed on a missing stratum.
- Fix direction: freeze the category set from the eval pair rows; require ≥1 valid pair per category for
  every gated pooled statistic (else pooled = `None`, gates fail); make point and bootstrap use the same
  category set; treat degenerate CIs as failing D/STRONG (or require ≥2 clusters per category).

## MAJOR

### M1. `gap_value`/`gap_pass` are not the paired gaps of §4 — VERIFIED by probe
`exp6_analysis.py:1024-1033` vs `:908-918,933-945`; SYNTHESIS §4:31,35 ("subset-paired points").

`_gap_fields` computes `learned_ctrl8_pool − control_pool` from *separately available-case* pooled means,
while `paired_diff` in the same gate dict is the complete-pair mean difference. Under asymmetric
missingness they diverge. Probe (heterogeneous control pairs, random@8 removed for the Gender control
pair only): `gap_value=1.0` but `paired_diff=0.0` — the reported §4 gap criterion flips depending on
which field a reader uses. Gaps are not SUPPORT gates (`:1127`), hence MAJOR not BLOCKING; the fields
should be computed on the paired-complete set (or renamed/removed so only `paired_diff` carries the §4 meaning).

### M2. Residual failure invented as F-BORDERLINE, outside the frozen subtype definition — VERIFIED by probe
`exp6_analysis.py:1180-1187`; SYNTHESIS §4:39 and §7:56 (subtypes licensed verbatim).

The `else` branch labels *any* remaining failure F-BORDERLINE, including V-only failures with
`f_8 ≥ 0.80` and missing-data failures. The docstring (`:66-68`) discloses the deviation, but the label
still contradicts the frozen definition (`f_8 ∈ [0.50,0.80)`). Probe: Race learned@8 removed, all other
gates pass, `f_8=0.9`, V fails → `subtype=F-BORDERLINE`. Relatedly `:1180` labels `f_8 is None`
(missing learned@8) as F-NO-TRANSFER. A residual/unnamed subtype (or F-UNTESTABLE for missing data) is
needed instead of reusing a defined label.

### M3. LOCO silently becomes single-category when a category has one template — VERIFIED by probe
`exp6_analysis.py:643-657` (via `_pooled` `:450-465`), used by STRONG at `:1153`.

Leaving out the sole `(category,template)` cluster of a category leaves a one-category "pooled" ratio,
presented as pooled `f_8` and fed to the STRONG LOCO-min component. Probe: one template per category →
LOCO `f8` values are the single remaining category's ratio. Also clusters are enumerated from pair rows
(`:644`) including clusters with no valid full/learned deltas, inflating `n_clusters`. The ordinary
multi-template case is correct (test `:397-411`). Fix: LOCO entries that empty a category are `None`
(excluded from min, counted separately).

### M4. Gate T replicate series may pool different pair sets per replicate; per-replicate denominators unreported — INFERRED impact, code VERIFIED
`exp6_analysis.py:671-691,963-971,1113-1124`; SYNTHESIS §4:37, §3:24-25 (replicate ladders floored at 3).

`_replicate_pooled` pools, for each replicate id, whatever pairs have that replicate — replicate pooled
means are not composition-matched, yet their across-replicate q95 gates T. With a single surviving
replicate, q95 is that one value (`np.percentile` of a singleton) and T is decided by one draw.
Gate T reports replicate counts but not pairs-per-replicate. On complete runner data all replicates are
composition-matched and this is inert; under direction-exclusions it is not. Report per-replicate
denominators and require the paired-complete replicate sets (and ≥2, ideally ≥3, replicates) for T.

### M5. CSV/summary denominators conflate "never run" with "excluded", and per-pair exclusions are not recoverable — VERIFIED
`exp6_analysis.py:389-390,408,1304-1310,1378-1405`.

`n_replicates_seen` is computed per pair but `per_pair_delta.csv` writes only complete-replicate counts,
so `nrep_*=0` cannot distinguish "arm never recorded for this pair" from "recorded but both-directions
incomplete". No per-pair exclusion reason (zero-orientation / incomplete / missing-clean) is written;
`pairs_excluded_*` (`:1306-1309`) counts every pair without a delta, including pairs the arm was never
run on. Denominators are therefore not recomputable from the CSVs alone, against SYNTHESIS §2:19
("Denominators printed in every table").

## MINOR

- **m1. Fail-closed validation is overstated** (`:206-209,232-269`): any int `k` is accepted — probe:
  `k=-7` validates, `k=999` diffpca records validate and surface in `controls`. `KS` is enforced only at
  use sites (`:609,896,1191`); no verdict path consumes rogue `k`, hence MINOR. Likewise
  base/source-key membership in the pair and direction↔polarity mapping are never checked.
- **m2. Even-count restart median** (`:394`): `np.median` of 2 replicates is their mean — undisclosed and
  untested. Frozen design is 3 restarts/k (SYNTHESIS §3:22), so this only bites after exclusions,
  where the surviving-replicate count is not in the summary denominators (see M5).
- **m3. V headline value misleads when a category is missing** (`:996-999`): `value` = min over
  *non-None* category `f_8`, so probe E gives `gates.V = {value: 0.9, pass: False}`. `per_category` is correct.
- **m4. `write_csvs` summary↔records mismatch is silent** (`:1364` rebuilds per-pair from `records`;
  `:1408,1431` take curve/gates from `summary` unverified). Also gates.csv leaves `n_valid/n_invalid`
  blank for V/T (no such fields exist at `:1106-1124`) — honest blanks, but undocumented in the CSV.
- **m5. Sensitivity test coverage is partial** (`test_exp6_analysis.py:424-445`): asserts length 27 and a
  few cells; no Cartesian-product/uniqueness assertion and no τ_C or floor flip is actually exercised
  (the τ_C=0.2 cell checked still passes). The grid itself is complete (above).
- **m6. Plot connects lines across non-estimable points** (`plot_exp6.py:369-373,492-496`): missing-`k`
  points are dropped and neighbours joined; the "not estimable" annotations (`:437-445`) mitigate but the
  polyline still implies continuity. Error-bar lengths are clipped at 0 (`:382`), silently truncating a
  whisker if the point estimate lies outside its percentile CI.
- **m7. Plot scale heuristics are latent-correct only for analysis-shaped summaries** (`:205-214,226-237,266,305-316`):
  delta-vs-fraction classification by closeness to means can mis-scale scatter/q95 markers on foreign
  schemas, and the gate-T fallback divides by the *eval* full delta if the control entry lacks
  `delta_full_pool`. For real `summarize_records` output the exact keys (`replicate_pooled_*`, `q95_*`,
  control `delta_full_pool`) are used, so this is latent. `_denominators_text` (`:319-327`) truncates at
  180 chars and elides nested denominators (`exclusions`, `pairs_with_delta` never visible in the figure).
- **m8. Plot tests are smoke-only** (`tests/test_plot_exp6.py:95-134`): assert files exist/are non-empty;
  no assertion that null CIs stay absent, annotations appear, or heuristic scaling is right.
  Bootstrap robustness nit: derived-fn exceptions silently become invalid draws (`:567-572`) and stat
  keys freeze at the first successful draw (`:573-584`) — fail-closed in effect for this codebase's
  derived functions, but silent.

## Verdict

**CHANGES REQUESTED — do not freeze for verdict use until B1 is fixed.**

The core estimand mathematics is verified correct on designed-complete inputs: orientation with s=0
exclusion, both-directions requirement, learned restart-median vs control replicate-mean, ratio-of-means
equal-category pooling, within-category stratified template-cluster bootstrap with same-draw pairing and
honest invalid-draw accounting, LOCO (basic case), the complete 27-cell sensitivity grid, frozen
thresholds/gate logic, and a plot that fabricates no CI. All 34 tests pass.

However, B1 is verdict-integrity: the pooled estimand silently drops a missing category (probe-verified
SUPPORT + STRONG issuing with zero Race control pairs and degenerate CIs), and M1–M5 misreport or
under-denominates gate-adjacent quantities (paired gaps, failure subtype, LOCO edge, gate-T composition,
CSV denominators). Fixes are localised: enforce a frozen category set with per-category validity for
every gated pooled statistic (point and bootstrap alike), fail STRONG/D on degenerate CIs, compute gaps
on the paired-complete set, add a residual subtype instead of stretching F-BORDERLINE, and align LOCO/T/CSV
denominators with the paired-complete sets they claim.
