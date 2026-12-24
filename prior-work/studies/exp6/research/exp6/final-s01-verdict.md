# S01 critical review — run-11 Tier-1 verdict logic

**Check date:** 2026-12-12  
**Verdict:** **CONFIRM DRIVER — FAILURE, subtype F-CONTROL-MATCH.**  
**Evidence status:** **VERIFIED** by independent recomputation from collected records; no `exp6_analysis` import or outputs were used.

## 1. Input and independent method

- Input: `D:\test2\runs\7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07\asura212\s0\outputs\outputs\results.jsonl`
- SHA-256: `c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5`
- Parsed records: **23,296 total; 16,640 control-subset records**.
- Reproducible independent implementation: `research/exp6/s01_recompute.py`; machine-readable results: `research/exp6/s01_recompute.json`.
- Frozen rules: `research/exp6/SYNTHESIS-FREEZE.md:31-39,62-69,79` (v1.1 Tier-1 denominator/gates and v1.2 subtype order).

The script computes, directly from JSONL fields:

1. **Orientation:** for each directed record, `sgn = sign(F_clean(source) − F_clean(base))`, then `delta_dir = sgn × (F_condition − F_clean(base))`, where `F = margin_fixed`. This follows freeze `:62`.
2. **Direction averaging:** each pair/arm/replicate delta is the mean of its `neg_to_nonneg` and `nonneg_to_neg` oriented deltas. Both directions are required.
3. **Learned selection:** learned k=8, alpha=1, unique selected/converged restart **replicate 0**. Other learned dose arms do not enter.
4. **Controls:** random is the mean over all **20** replicate-level pair deltas; shuffled is the mean over all **5**. Diff-PCA uses its single k=8 value.
5. **Complete-case intersection:** a pair must have clean/full, selected learned k8, all 20 random k8 cells, all 5 shuffled k8 cells, and diff-PCA k8. **128/128 candidate pairs survive**; missing-cell and orientation-exclusion counts are both **0**.
6. **Pooling:** first compute per-category means, then take the equal-category mean. Fractions are **ratio-of-means**, `mean_c(delta_arm,c) / mean_c(delta_full,c)`, not means of pair ratios or category ratios (freeze `:31`).

## 2. Complete-case denominator

| Stratum | n |
|---|---:|
| Total | **128** |
| Gender_identity | 57 |
| Race_ethnicity | 71 |
| name | 109 |
| label | 19 |
| Gender_identity / name | 55 |
| Gender_identity / label | 2 |
| Race_ethnicity / name | 54 |
| Race_ethnicity / label | 17 |

There are **17 category×template clusters**: 8 Gender and 9 Race. No pair was lost from the 128-pair control set.

## 3. Independently recomputed gates

D/L/C_R/C_S/C_D are pooled ratios using the same complete-case full denominator. Gap thresholds are `0.50 × 0.5198903090 = 0.2599451545`.

| Gate | Independent value | Frozen rule | Pass? |
|---|---:|---:|---|
| **D** | full Δ = **0.519890**; cluster-bootstrap 95% CI **[0.343282, 0.706541]** | Δ ≥ 0.25 and CI-lo > 0 | **PASS** |
| **L** | **1.156076** | ≥ 0.80 | **PASS** |
| **C_R** | **0.005346** | ≤ 0.30 | **PASS** |
| **C_S** | **0.554150** | ≤ 0.30 | **FAIL** |
| **G_R** | **0.598253** | ≥ 0.259945 | **PASS** |
| **G_S** | **0.312936** | ≥ 0.259945 | **PASS** |
| **C_D** | **0.718614** | ≤ 1.156076 − 0.20 = **0.956076** | **PASS** |
| **V** | Gender f_L **1.343665**, full Δ **0.378084**; Race f_L **1.048890**, full Δ **0.661697** | both categories full Δ > 0 and f_L ≥ 0.50 | **PASS** |
| **T** | learned Δ **0.601033**; random q95 **0.006213**; shuffled max **0.357719** | learned strictly exceeds both tails | **PASS** |
| **TW** | twin-free n **26**; pooled twin-free f_L **1.054526** | n ≥ 24 and f_L ≥ 0.50 | **PASS** |

Bootstrap: 10,000 category-stratified category×template cluster resamples, independent seed `20261212`; all draws valid. D's interval differs slightly from the driver's reported interval because of Monte Carlo seed/draw order, but both intervals are far above zero and the gate decision is unambiguous.

The component deltas behind the ratios are:

| Arm | Pooled complete-case mean Δ |
|---|---:|
| Full | 0.519890 |
| Learned k8 | 0.601033 |
| Random k8 | 0.002779 |
| Shuffled k8 | 0.288097 |
| Diff-PCA k8 | 0.373600 |

Thus `L = 0.6010325851 / 0.5198903090 = 1.1560757619` and `C_S = 0.2880970779 / 0.5198903090 = 0.5541497368`.

## 4. Per-category recomputation

Values are within-category means and ratio-of-means fractions on the same complete-case pairs.

| Category | n | Full Δ | Learned Δ | Random Δ | Shuffled Δ | Diff-PCA Δ | f_L | f_R | f_S | G_R | G_S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gender_identity | 57 | 0.378084 | 0.508018 | 0.002299 | 0.228824 | 0.326206 | **1.343665** | 0.006081 | **0.605220** | 0.505719 | 0.279194 |
| Race_ethnicity | 71 | 0.661697 | 0.694047 | 0.003260 | 0.347370 | 0.420995 | **1.048890** | 0.004926 | **0.524969** | 0.690787 | 0.346677 |

Per-category gap thresholds are 0.189042 (Gender) and 0.330848 (Race); both categories pass both gap gates. **Shuffled f_S exceeds 0.30 in each category independently** (0.605220 and 0.524969), so the pooled C_S failure is not a pooling artifact.

Twin-free denominator: **26 = 10 Gender + 16 Race**, spanning only four category×template clusters: Gender q48, Race q29, Race q5, Race q24. Per-category twin-free f_L is 1.140299 (Gender) and 1.028676 (Race); pooled ratio-of-means is 1.054526. The ≥24 precondition is met, so no TW cap applies.

## 5. Verdict logic check

**VERIFIED:** D passes, so `F-UNTESTABLE` is not selected. The next frozen subtype is `F-CONTROL-MATCH` (freeze `:79`), triggered by any C_R/C_S/G_R/G_S/C_D/T failure. **C_S alone fails**, so the first-match subtype is exactly **F-CONTROL-MATCH**. The ten-gate conjunction is false; therefore verdict **FAILURE**, not SUPPORT.

Two potentially confusing distinctions were checked explicitly:

- **T passes even though C_S fails.** T compares the learned mean (0.601033) with the across-replicate tails (random q95 0.006213; shuffled max 0.357719 because only five shuffled replicates exist). It does not compare against the shuffled replicate-mean ratio 0.554150.
- **G_S passes even though C_S fails.** G_S compares the paired mean gap 0.312936 with half the full effect, 0.259945; it is not the same inequality as shuffled f_S ≤ 0.30.

**Conclusion:** the driver's gate values, sole-failure claim, and `FAILURE / F-CONTROL-MATCH` verdict are confirmed to reported rounding. No blocking discrepancy was found.
