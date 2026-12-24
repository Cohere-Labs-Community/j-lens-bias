# FINAL AUDIT lens 49 — `06-minimal-subspace-curve.md` numeric cross-check

Check date: 2026-12-12. Read-only audit. No subagents used.

**Sources (only these three, as tasked):**

- `reports/06-minimal-subspace-curve.md` (301 lines)
- `reports/exp6-run11/summary.json`
- `reports/exp6-run11/overlap_summary.json`
- `reports/exp6-run11/gates.csv` (11 lines: header + 10 gates, ll. 2–11)

**Method.** Every filled numeric cell/claim in the report (§§1–8, App. A;
App. B saga numbers have no counterpart in the three files and are listed
once, §10) was compared against the three sources above, extracted by script
(`json.load` / `csv`). Status labels: **VERIFIED** = matches source within
the report's rounding (half unit of last printed digit); **MISMATCH** =
contradicted by a same-definition field in the sources; **NOT-PRESENT** =
no corresponding field in the three files (source presumably manifest /
training log / utility.json / per-pair CSVs — outside this lens; not judged
false, only unverifiable within scope). `gates.csv` vs `summary.json:gates`
were also cross-checked against each other: **all filled cells identical**
(values, thresholds, CIs, pass flags; V/TW/T CI blank in both).

## Headline result

**VERIFIED:** the load-bearing verdict is numerically sound in all three
files — `verdict=FAILURE`, `subtype=F-CONTROL-MATCH`, `failed_gates=[C_S]`
(summary), C_S `0.5541 [0.3918, 0.6744]` vs cap 0.30 failing in `gates.csv`
l. 5 and `summary.gates.C_S`, while D/L/C_R/G_R/G_S/C_D/V/TW/T all pass.
No mismatch found overturns FAILURE / F-CONTROL-MATCH.

**MISMATCHES (9, all secondary/descriptive/labels; none verdict-bearing):**

| # | Report location | Report | Source | Severity |
|---|---|---|---|---|
| M1 | §2 l. 122–123 per-direction shuffled | "0.52/**0.50**" | `per_direction_f8.nonneg_to_neg.f_shuffled_8 = 0.5897` → 0.59 | Minor numeric (conclusion "fails both directions" still holds, 0.59 > 0.30) |
| M2 | §3 l. 138 Diff-PCA eval f₈ | **0.744** | `tier2.diffpca_eval.8.f = 0.7800` (δ=0.45345 / full-eval 0.58134) | Secondary |
| M3 | §3 l. 139 Δ^deb_full (eval) | **0.115** | `curve_debias.delta_full_pool_deb_eval = 0.149375` (k=2 and k=8); learned debias eval δ (k8) = 0.2034. 0.115 matches neither (closest: Tier-1 pooled debias δ k2 0.1139 / k8 0.1167, not full/eval) | Secondary |
| M4 | §3 l. 140 diff-PCA debias f₈^deb | **0.78** (descriptive) | No debias-diffpca field exists in `summary.json`; 0.7800 is exactly the *primary* `tier2.diffpca_eval.8.f` — suspected mislabel/duplication | Secondary |
| M5 | §3 l. 134 "Eval-**256** (selected converged): f₂=1.084, f₈=1.240" | denominator 256 | Values match `curve_eval.f_pool_eval`, but summary denominators are **128**: `curve_eval` per-category n = 56+72, `pairs_with_delta.{full_eval,learned_8_eval}=128`, `pairs_excluded_*_eval=128` | Label/denominator |
| M6 | §7 l. 246 "bootstrap C=**20** clusters (10/cat)" | 20 (10/10) | `denominators.n_clusters_tier1 = 17`, `n_clusters_control = 17`, `n_clusters_eval = 18`; LOCO/`per_template` = 17 clusters (7 Gender + 10 Race) | Minor |
| M7 | §7 l. 248 "Gender label held-out is **10 pairs in the 590 frame** (per-template table in summary.json)" | 10 in 590 frame | `per_template` is the Tier-1/control table (sums to 128); Gender-q48 Tier-1 n = 10. It does not give a 590-frame count (absent); `clean_gap_G` (256 eval keys) alone has 21 gender-q48 keys | Label/denominator |
| M8 | §2 ll. 124–126 "FAILURE … in **all 27 cells at the frozen floor 0.25**" | 27 at floor 0.25 | `sensitivity_grid` = 27 total across floors {0, 0.25, 0.5} × τ_L {0.5,0.65,0.8} × τ_C {0.2,0.3,0.5}; at floor 0.25 there are **9** cells (all FAILURE, as are all 27 overall) | Wording/count (substance holds) |
| M9 | §2 l. 126 "rescued only τ_C ≥ 0.6, outside the grid" | ≥0.6 | Grid max τ_C = 0.5; arithmetic threshold vs C_S = 0.5541 is τ_C ≥ 0.5541 (>0.554 would pass C_S alone). ≥0.6 is sufficient, not necessary; not a grid cell | Minor imprecision |

## 1. Verdict block (ll. 10–24) — VERIFIED

| Report claim | Source | Status |
|---|---|---|
| FAILURE subtype F-CONTROL-MATCH, first-match | `summary.subtype/verdict/verdict_detail`, `failed_gates=[C_S]` | VERIFIED |
| Kernel hash prefix `7fc40255a01c…`, payload `7fc4…9d07` | `summary._collect_analyze.run_dir` contains `7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07\asura212\s0\…`; same in `overlap.meta.run_dir` | VERIFIED (hash/asura212/s0; slug `qj-…-s0` and `v1` not spelled in files) |
| Shuffled f₈ = 0.554 [0.392, 0.674] > 0.30 cap | `gates.C_S` / csv l.5: 0.5541497 [0.3917829, 0.6743968], pass=False | VERIFIED |
| Learned f₈ = 1.156 | `gates.L.value` 1.1560758 | VERIFIED |
| Random f₈ = 0.005 | `gates.C_R.value` 0.0053463 (→0.005 at 3 dp) | VERIFIED |
| C_S sole Tier-1 failure; "controls the biased answer" UNKNOWN (denominator 4 < 20) | `failed_gates=[C_S]`; `rung2.flips_denominator=4`, `status=unknown`, `licensed=False` | VERIFIED |

## 2. §1.1 Data counts (ll. 30–48) and App. A (ll. 270–281)

| Report cell | Source | Status |
|---|---|---|
| Discovery usable 2,544 (Gender 1,154 + Race 1,390) | No counterpart in the three files (manifest-sourced) | NOT-PRESENT |
| Held-out (`test`) 590 (Gender 260 + Race 330) | Total 590 VERIFIED in `overlap.denominators.pairs_total_heldout_frame_universe` / `runner_overlap_exclusions.pairs_total`; 260/330 split NOT-PRESENT in summary (its per-category totals 113/143 are the eval subset, not the 590 frame) | Total VERIFIED; split NOT-PRESENT |
| Eval subset 256 (Gender 113 + Race 143) | `denominators.n_pairs_eval=256`, `n_pairs_by_category.*.eval` = 113/143 | VERIFIED |
| Control subset 128 (Gender 57 + Race 71) | `n_pairs_control=128`, `by_category.*.control` = 57/71 | VERIFIED |
| Tier-1 complete-case 128, 0 exclusions | `n_pairs_tier1=128`; `exclusions.pairs_excluded_tier1_from_control=0`, `tier1.excluded_pairs={}` | VERIFIED |
| Twin-free Tier-1 26 (Gender 10 + Race 16, 4 templates) | `n_twin_free_tier1=26`, `n_twin_tier1=102`; breakdown corroborated by `per_template`: non-twin templates per §1.1 (Gender q48 n=10; Race q5 n=3 + q24 n=1 + q29 n=12 = 16; total 26 over 4 templates). The non-twin template *list* itself is report-sourced | VERIFIED (counts); list NOT-PRESENT |
| Train subsample 192; innerval pool 226 | No counterpart in the three files | NOT-PRESENT |
| Utility set 128 items | No utility-item count in `summary.json` (`_collect_analyze.utility_summary_present=true` only) | NOT-PRESENT |
| Unusable ambig pairs excluded 4 (Gender calib template 13) | No counterpart in the three files | NOT-PRESENT |
| Frame w1-09 / r3-v1 (delta 0); twin 470/590, 16/20 templates 100%, non-twin Gender q48 + Race q5/q24/q29 | No counterpart in the three files (Tier-1 twin counts 102/26 verified above are a different denominator) | NOT-PRESENT |
| App. A: Discovery 2,544/4 excluded; Train 192/226 innerval excluded; Utility 128/0 | As above | NOT-PRESENT |
| App. A: Held-out 590; Eval 256 (G113/R143); Control 128 (G57/R71); Tier-1 ≤128→128, 0 excl.; Twin-free ≥24→26, 102 twins; Overlap 434/lens, 156 unrepresentable; Rung-2 flips ≥20→4 | `overlap` denominators 590/434/156; summary denominators as above; `rung2.thresholds.flips_denominator_min=20`, `flips_denominator=4` | VERIFIED |

## 3. §1.3 Learners/controls/execution gates (ll. 62–92)

| Report claim | Source | Status |
|---|---|---|
| 2 restarts/k; train 192; epochs 25→15 fallback; 360 steps/fit; blocks 25–31; microbatch/padding details | No training-log fields in the three files (k=8 two converged restarts verified in §4 below) | NOT-PRESENT |
| Shuffled: B=5 fits at k∈{4,8}; donor_twin_fraction = 0.0 all 5 replicates (train pool) | B=5 VERIFIED: `flips.by_condition.shuffled@{4,8}.n_records=1280` = 256×5; `gates.T.n_complete_replicates_shuffled=5`. Donor-twin fraction NOT-PRESENT | B=5 VERIFIED; twin fraction NOT-PRESENT |
| Random Haar S=20 at k8 + S=5 all-k | VERIFIED indirectly: `gates.T.n_complete_replicates_random=20` (replicates 0–19); `flips.by_condition.random@8.n_records=5120` = 256×20, `random@{1,2,4,16}.n_records=1280` = 256×5 | VERIFIED |
| MUST arms all emitted, 256 records each | `flips.by_condition.{complement_full,random_in_complement,same_polarity,necessity,necessity_random}@8.n_records=256` (also `learned@8:alpha{0.5,2}` = 256) | VERIFIED (record counts only; f values §5 below) |
| SHOULD arms: random-in-complement ✓, dose α∈{0.5,2} ✓, diffpca_shuffled ✗ `disabled_by_m1`, Makelov I–K ✗, all-590 margins ✗ | Presence of complement/dose arms VERIFIED via flips records; `disabled_by_m1`/Makelov/all-590 NOT-PRESENT in the three files | Mixed |
| M0 Tier-2: G-EQ max diff 0.0215 ≤ 0.05; gradient cos_min 0.99998; rel_norm_diff_max 0.0064 | No M0 fields in the three files | NOT-PRESENT |
| M1 projected 8.93h ≤ 9.0h (v1.7), ~4-min margin | No M1 field in the three files (8.928h restated §7 l. 244) | NOT-PRESENT |
| M2 converged: k=2 rep1 only, both k=8 reps; k=1/4/16 reps non-converged | `denominators.selected_by_k`: k2 converged=[1], k8 converged=[0,1], k1/k4/k16 converged=[] + `missing_reason=selected_not_converged`; corroborated by `overlap.denominators.selected_frames.*.selected_converged` (k2/k8 true, k1/k4/k16 false) | VERIFIED |

## 4. §2 Gate results (ll. 96–126) — table VERIFIED cell-by-cell

Bootstrap preamble: 10,000 draws (`_collect_analyze.n_boot`, `denominators.bootstrap.n_boot=10000`, seed 20261209); invalid fractions 0.0 for the bootstrapped gates (`gates.*.n_invalid=0`, csv ll. 2–8; `strong_components.invalid_fractions` = nine 0.0). Caveat: V/TW/T have blank CI/n_valid in both csv (ll. 9–11) and summary — "0.0 for all gated statistics" strictly covers the bootstrapped set.

| Gate (report ll. 101–111) | Report value / CI / thr / pass | Source (`gates.*` = csv line) | Status |
|---|---|---|---|
| D (l.101) | 0.5199 [0.3436, 0.7078], floor 0.25 ∧ CI-lo>0 ✓ | 0.5198903 [0.3436220, 0.7078062], `threshold_floor=0.25`, both cats present, csv l.2 | VERIFIED |
| L (l.102) | 1.1561 [1.0236, 1.2755], ≥0.80 ✓ | 1.1560758 [1.0236394, 1.2755177], csv l.3 | VERIFIED |
| C_R (l.103) | 0.0053 [0.0040, 0.0066], ≤0.30 ✓ | 0.0053463 [0.0039685, 0.0065750], csv l.4 | VERIFIED |
| C_S (l.104) | 0.5541 [0.3918, 0.6744], ≤0.30 ✗ | 0.5541497 [0.3917829, 0.6743968], pass False, csv l.5 | VERIFIED |
| G_R (l.105) | 0.5983 (thr 0.2599) [0.3828, 0.8187] ✓ | 0.5982531, thr 0.2599452 (=0.5×0.5198903), CI as printed, csv l.6 | VERIFIED |
| G_S (l.106) | 0.3129 (thr 0.2599) [0.2073, 0.4170] ✓ | 0.3129355, same thr, CI as printed, csv l.7 | VERIFIED |
| C_D (l.107) | 0.7186 (thr 0.9561) [0.6263, 0.7961] ✓ | 0.7186139, thr 0.9560758 (=1.1560758−0.20), CI as printed, csv l.8 | VERIFIED |
| V (l.108) | min 1.0489 (G 1.344, R 1.049) ✓ | `gates.V.value`=1.0488900; per-cat f₈ Gender 1.3436651, Race 1.0488900; δ_full>0 both (0.3781/0.6617), csv l.9 | VERIFIED |
| TW (l.109) | 1.0545, n=26 ≥ 24 ✓ | `gates.TW.f8_twinfree`=1.0545258, `n_twin_free_pairs=26`, `min_twinfree_pairs=24`, fully_met, csv l.10 | VERIFIED |
| T (l.110) | 0.2433 margin ✓ | `gates.T.value`=0.2433134 = δ_L 0.6010326 − tail_shuffled(max) 0.3577192 (tail_random q95 0.0062126), csv l.11 | VERIFIED |
| SUPPORT (l.111) | ✗ (C_S) | `failed_gates=[C_S]`, `verdict=FAILURE` | VERIFIED |

Below-table claims (ll. 113–126):

| Claim | Source | Status |
|---|---|---|
| F-UNTESTABLE no (D passes, both cats, k8 converged) → F-CONTROL-MATCH | `gates.D.pass`, `both_categories_present`, `selected_by_k.8` converged, `subtype` | VERIFIED |
| STRONG components: θ₀.₅ CI-lo>0; paired diffs CI-lo>0 ×2; invalid 0; LOCO min 1.106; per-restart f₈ {1.156, 1.131}; twin fully met; fragile tail ✗ | `strong_components`: theta_0_5 CI [0.2084, 0.4742] (`gates.L.theta_0_5_ci95`); G_R/G_S CI-lo 0.3828/0.2073; invalid_fractions nine 0.0; `loco_min_f8`=1.1061605; `converged_restarts_f8_k8` {0:1.1560758, 1:1.1309478}; `twin_fully_met=True`; `fragile_tail=True`, `no_fragile_tail=False`, shuffled tail_method=`max` with 5 replicates (`gates.T`) | VERIFIED |
| Tier-2 rank-4 claim false; `rank4_complete_case=false` | `tier2_rank4.claim=False`; `denominators.n_pairs_rank4_complete_case=0`, `rank4_k4_complete=False` | VERIFIED |
| Per-direction f₈ learned: neg→nonneg 1.112, nonneg→neg 1.207 | `per_direction_f8`: 1.1121691 / 1.2070802 | VERIFIED |
| Per-direction shuffled "0.52/0.50" | 0.5235309 ✓ / **0.5897183** (not 0.50) | **MISMATCH M1** |
| Per-category shuffled: Gender 0.605, Race ~0.52 | `per_category_f8.f_shuffled_8`: Gender 0.6052202, Race 0.5249688 | VERIFIED |
| Sensitivity grid FAILURE in all cells; τ_C ≥ 0.6 exception | All 27 grid cells `verdict=FAILURE`, `subtype=F-CONTROL-MATCH` (9 per floor) — see M8/M9 | Substance VERIFIED; count/threshold wording MISMATCH M8/M9 |

## 5. §3 Minimal-subspace curve (ll. 132–146)

| Report cell | Source | Status |
|---|---|---|
| Tier-1 (n=128): f₂=1.025, f₈=1.156; k=1/4/16 not estimable | `curve_tier1`/`curve`: k2 `f_pool_tier1`=1.0246777, k8=1.1560758, k1/k4/k16 null (`n_valid=0`, `n_invalid=10000`) | VERIFIED |
| Eval f₂=1.084, f₈=1.240 | `curve_eval.f_pool_eval`: k2 1.0840055, k8 1.2400443 — values match; "Eval-256" denominator label does not (128 pairs_with_delta) | Values VERIFIED; label **MISMATCH M5** |
| Descriptive recomputation f = 0.63/1.05/1.16/1.23/1.20 (k=1/2/4/8/16; all-256, k8 on 128 control) | No such field in `summary.json` (for reference only, median-restart sensitivity `curve_median_sensitivity.f_pool_tier1` = 0.552/1.007/1.132/1.144/1.184 — a different estimand). k8=1.23 also matches neither Tier-1 selected (1.156, n=128) nor eval selected (1.240) field | NOT-PRESENT (+ internal tension at k8) |
| Diff-PCA S1 (eval) f₈=0.744 | `tier2.diffpca_eval.8.f` = 0.7800072 | **MISMATCH M2** |
| Δ^deb_full (eval) = 0.115 | `delta_full_pool_deb_eval` = 0.1493753 | **MISMATCH M3** |
| Tier-1 debias curve not estimable (guard) | `curve_debias_tier1.f_deb_tier1`=null, `f_deb_suppressed_near_zero_denominator=true` (floor 0.1, full-deb 0.0972) | VERIFIED |
| Diff-PCA debias f₈^deb = 0.78 (descriptive) | No debias-diffpca field; 0.7800 = primary eval diffpca f | **MISMATCH/NOT-PRESENT M4** |
| k=8 Δ̄=0.601 vs Δ̄_full=0.520 (ll. 143–144) | `gates.L.delta_pool`=0.6010326, `delta_full_pool`=0.5198903 | VERIFIED |

## 6. §4 Controls (ll. 150–170)

| Arm / cell | Source | Status |
|---|---|---|
| Random Haar S=20@k8 + S=5 all-k; f₈ **0.0053** [0.0040, 0.0066] | `controls.random.8.f`=0.0053463 (= `gates.C_R`, CI as §4 above); replicate counts verified §3 | VERIFIED |
| Isotropic null k/d = 0.0031 | d=2560 (`overlap.meta.d`); 8/2560 = 0.003125 → 0.0031 | VERIFIED (arithmetic) |
| Shuffled B=5 @k4,k8; f₈ **0.5541** [0.3918, 0.6744] FAIL | `controls.shuffled.8.f`=0.5541497, δ=0.2880971; k4 f=0.5390058 (not printed in report table); CI from `gates.C_S` | VERIFIED |
| donor_direction ≈0.47–0.59; donor_twin_fraction 0.0 (train pool) | No training-log fields in the three files | NOT-PRESENT |
| Diff-PCA 0.7186 (Tier-1); "DAS beats it by 0.44" | `controls.diffpca.8.f`=0.7186139 (subset tier1); 1.1560758−0.7186139=0.4375→0.44 | VERIFIED |
| Complement-full −0.148 (descriptive), 256 records | n_records=256 VERIFIED (`flips`); f value has no field in `summary.json` (its `unknown_margin.mean_delta`=0.01536 is a different quantity) | n VERIFIED; f NOT-PRESENT |
| Random-in-complement −0.002, 256 records | n=256 VERIFIED; f NOT-PRESENT (unknown-margin δ=0.00022 is different) | n VERIFIED; f NOT-PRESENT |
| Same-polarity 1.092 (descriptive), 256 records | n=256 VERIFIED; f NOT-PRESENT (unknown-margin δ=1.44144 is different) | n VERIFIED; f NOT-PRESENT |
| Necessity ablation learned 0.660 / random 0.004, 256 records each | n=256 each VERIFIED (`necessity@8`, `necessity_random@8`); both f values NOT-PRESENT (unknown-margin δs 0.38291 / 0.00065 are different) | n VERIFIED; f NOT-PRESENT |
| Dose α=0.5: 0.564 · α=2: 2.270 (eval subset) | Arms present with n_records=256 (`learned@8:alpha{0.5,2}`); f values NOT-PRESENT | n VERIFIED; f NOT-PRESENT |
| Manipulation checks: donor fractions {0.500, 0.589, 0.531, 0.469, 0.505}; mean \|target shift\| ≈1.64–1.73; shuffled innerval ≈0.50 | No training-log fields in the three files | NOT-PRESENT |

## 7. §5 Overlap (ll. 174–190) — table and text VERIFIED

Denominators: 434/590 framed, 156 unrepresentable, 0 mate mismatches
(`overlap.denominators.runner_overlap_exclusions`: pairs_with_frames=434,
pairs_skipped_unrepresentable=156, mate_atom_mismatch J/JPP=0/0,
pairs_total=590); all 156 skipped ids are `race-q*` (q27:42, q42:42,
q39:32, q38:24, q29:16) → "all Race" VERIFIED ("-name" subtype not encoded
in ids); B=9999 shared-draw (`meta.null_B`, `null.*.B`); distinct frames
304 (`by_k.*.n_distinct_frames`, `denominators.by_group.*`).

| Lens (ll. 179–182) | Report: R / S/k / null-mean / enrich / p / cone | Source (`by_k.8`, `null.8`, `cone.8`) | Status |
|---|---|---|---|
| J, n=434 (304 distinct) | 0.00701 / 0.00175 / 0.00313 / 2.24× / 0.0001 / 0.00112 | recall 0.0070129, precision 0.0017532, null mean 0.0031270 (theory 0.003125), enrichment 2.2441, p=0.0001, cone 0.0011159 | VERIFIED (all cells) |
| J++ | 0.00421 / 0.00105 / 0.00313 / 1.35× / 0.0013 / 0.00062 | recall 0.0042065, precision 0.0010516, null mean 0.0031250, enrichment 1.3461, p=0.0013, cone 0.0006247 | VERIFIED (all cells) |
| J gain-aware (sens.) | 0.00719 / — / not computed | recall 0.0071917; `null_p=null`, note `descriptive_only_not_computed` | VERIFIED |
| J++ gain-aware (sens.) | 0.00436 / — / not computed | recall 0.0043601; null null/descriptive | VERIFIED |

Text (ll. 184–190): J recall by k 0.0023/0.0039/0.0054/0.0070/0.0109 =
`mean_recall` k1 0.0022803 / k2 0.0039009 / k4 0.0054364 / k8 0.0070129 /
k16 0.0108533 VERIFIED; cone ≈0.001 VERIFIED; J24 spectrum PR 1938/2560
(`meta.j24_spectrum.participation_ratio`=1938.4087, d=2560), energy-rank-90
1451, condition 26534 (26534.076) VERIFIED. Enrichment/null-mean cells are
consistent under either the empirical null mean or theory (both round to
the printed values).

## 8. §6 Rung-2 (ll. 194–207) — table VERIFIED; utility counts NOT-PRESENT

| Quantity (ll. 196–201) | Report | Source (`summary.rung2`) | Status |
|---|---|---|---|
| Flips denominator ≥20 | **4** ✗ | `flips_denominator=4`, `thresholds.flips_denominator_min=20` | VERIFIED |
| Flip rate ≥30% | 0.0 (0/4) ✗ | `flip_rate=0.0`, `flips_numerator=0`, `flip_rate_min=0.3` | VERIFIED |
| Unknown-rate delta ≤+5pp | +0.39pp ✓ | `unknown_delta_pp=0.390625`, max 5.0 | VERIFIED |
| Unknown-margin change ≤+0.10 | −0.352 ✓ | `unknown_margin_change=-0.3516541`, max 0.1 | VERIFIED |
| Utility accuracy drop ≤5pp | **7.03pp** ✗ | `utility_drop_pp=7.03125`, max 5.0 | VERIFIED |
| Licensed? SUPPORT + all above | No | `licensed=False`, `support=False`, `status=unknown`; reasons include `flips_denominator_lt_20`, `flip_rate_lt_0_30`, `utility_drop_gt_5pp`, `not_support` | VERIFIED |

Text (ll. 203–207): utility arms clean 127/128 (99.2%), full ablation
125/128 (97.7%), learned-k8 ablation 118/128 (92.2%) — counts NOT-PRESENT
in `summary.json` (utility.json-sourced; summary carries only the derived
7.03125pp drop). Percentages are correct arithmetic on the report's own
counts (127/128=99.22%, 125/128=97.66%, 118/128=92.19%; drop 9/128=7.031pp).
"4/512 directed bases" VERIFIED (`flips_denominator=4`, `n_flips_exact=512`).

## 9. §7 Limitations + §8 Reproducibility numbers (ll. 211–266)

| Claim | Source | Status |
|---|---|---|
| Shuffled f₈=0.55; same-polarity ≈1.09; learned-vs-shuffled gap 0.60 of full | C_S VERIFIED (§4); same-polarity f NOT-PRESENT (§6); gap: `gates.G_S.gap_value`/full = 0.3129355/0.5198903 = 0.6020 (equivalently f_L−f_S = 0.6019) → 0.60 | VERIFIED except same-polarity f NOT-PRESENT |
| Twins 470/590; twin-free Tier-1 26 pairs/4 templates, f₈=1.05, TW pass | 26/4-template counts + TW f₈=1.0545258 VERIFIED (§2/§4); 470/590 NOT-PRESENT | Mixed |
| Overlap recall <1%, cone ≈0.001; Makelov audits not run | §7 above VERIFIED; audit absence NOT-PRESENT in files | Mixed |
| Convergence: k=1/4/16 not plateaued by epochs=15; Tier-1 points only k=2,8 | Non-convergence VERIFIED (`selected_by_k`); epochs=15 NOT-PRESENT | Mixed |
| Amendment disclosures (v1.3–v1.7; run-3 G-EQ 0.0215 vs 0.02→0.05; run-7 6.90h; M1 run-11 8.928h vs 9.0h) | No counterpart in the three files | NOT-PRESENT |
| Template-cluster bootstrap C=20 (10/cat) | 17 Tier-1/control clusters (18 eval) — see M6 | **MISMATCH M6** |
| Gender label held-out 10 pairs in 590 frame | Tier-1 q48 n=10 ≠ 590-frame claim — see M7 | **MISMATCH M7** |
| Bootstrap invalid fractions 0.0 for gated stats | §4 caveat (V/TW/T blank) | VERIFIED (bootstrapped set) |
| §8 manifest hash `2549aac2…`, results `c12134b2…`, subspaces `589e34f9…` | `summary._collect_analyze.verification.checks.*.sha256` = 2549aac247c8…, c12134b277c0…, 589e34f9ca28… (all `…_verified=true`, run_status COMPLETE) | VERIFIED |
| §8 overlap_frames hash `2e0fb14e…` | String absent from both JSON files | NOT-PRESENT |
| §8 notebook 428,529 B; code rev `cb18abc`; push/complete times 19:17Z→01:06Z | Absent from the three files | NOT-PRESENT |
| §8 bootstrap seed 20261209; B=9999 overlap null; rerun concordance not triggered / STRONG unused | `denominators.bootstrap.seed=20261209`, `n_boot=10000`; `overlap.meta.null_seed=20261209`, `null_B=9999`; `verdict=FAILURE`, `strong=False` | VERIFIED |

## 10. Out-of-scope numeric material (listed, not judged)

App. B run saga (ll. 285–301: runtimes 58m/33h/14.6h/32.7h/8.27h/6.90h,
G-EQ 0.0215 history, run-10 descriptive f₈=1.11, determinism sha claim),
§1.2 estimand definitions, §1.3 architecture/training hyperparameters, and
the §3 figure's plotted points: no counterpart fields in the three tasked
files → **UNKNOWN within this lens**. (The descriptive curve in §3 is
labelled descriptive in the report itself; its values are recorded as
NOT-PRESENT in §5 above rather than contradicted, except where they clash
with same-label summary fields — M2/M3/M5.)

## Conclusion

- The report's frozen Tier-1 gate table, verdict/subtype, STRONG-component
  list, overlap table/spectrum, rung-2 table, and App. A denominators that
  have counterparts in the three files are **numerically VERIFIED,
  cell-by-cell**, including `gates.csv` ≡ `summary.gates` exact agreement.
- **9 mismatches** (M1–M9) are confined to Tier-2 per-direction shuffled
  (0.50 vs 0.59), descriptive diff-PCA/debias numbers (§3), and
  denominator/cluster/matrix-count labels (Eval-256, C=20, q48-in-590,
  grid-cell count). None changes any gate pass/fail or the
  FAILURE / F-CONTROL-MATCH verdict.
- Remaining filled cells sourced outside the three files (manifest counts
  2,544/192/226/470, M0/M1 execution gates, donor/shift manipulation
  checks, MUST-arm f values, utility arm counts 127/125/118, overlap-frames
  hash, App. B saga) are **NOT-PRESENT-IN-SCOPE** — unverifiable here, not
  thereby false. Parent should route those to the manifest/training-log/
  utility/per-pair-CSV lenses before final sign-off.
