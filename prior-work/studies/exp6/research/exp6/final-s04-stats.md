# S04 critical review — run-11 statistics

Check date: **2026-12-12**. Scope: run-11 bootstrap CIs, ratio-of-means gates, LOCO, shuffled tail, Tier-1/Tier-2 multiplicity, and the category veto. Read-only review; no subagents and no source changes. Current repository HEAD: `bff869e7000a8bea3d33a64520c825ff731774f0`; `src/bbq_jpp/exp6_analysis.py` is unchanged from the run-11 analysis revision `cb18abc829d200d0b355e7e81514a9ba48ce376c` (`git diff --stat cb18abc..HEAD -- src/bbq_jpp/exp6_analysis.py` empty).

Labels: **VERIFIED** = reproduced/read here; **INFERRED** = consequence of cited evidence; **UNKNOWN** = not established by the available artifacts.

## Verdict

**PASS for arithmetic and for the reported `FAILURE (F-CONTROL-MATCH)` verdict; QUALIFIED for inferential strength.**

The reported point estimates, percentile-bootstrap intervals, valid/invalid counts, LOCO range, tail values, and sole failed gate `C_S` reproduce exactly. The failure is **not** an artifact of the fragile B=5 tail: `C_S` independently fails its frozen point gate. However, the intervals are **nominal percentile-bootstrap intervals conditional on the observed clusters and selected frame**, not demonstrated 95%-coverage superpopulation intervals. Run-11 has **17 Tier-1 clusters (7 Gender + 10 Race), not 20**, and no t/wild-cluster sensitivity was frozen or reported. The category veto `V` is trustworthy as implemented but is not a per-category control-specificity veto and has no formal power guarantee.

No blocking statistics defect changes the run-11 verdict. Block any stronger wording that treats the displayed CIs as exact 95% superpopulation inference, treats `V` as proving category-level shuffled specificity, or treats the B=5 tail as a well-estimated 95th percentile.

## 1. Bootstrap and ratio-of-means — VERIFIED

Independent recomputation from `reports/exp6-run11/per_pair_delta.csv` used the 128 `in_tier1=True` rows, within-category template resampling, the recorded derived seed `5817243394850404759`, 10,000 draws, same-draw numerator/denominator ratios, and equal-category pooling. Results match `summary.json` and `gates.csv` exactly:

| Statistic | Point | Reproduced 95% percentile CI | Valid / invalid | Reported gate |
|---|---:|---:|---:|---|
| `D`: full mean | 0.5198903090 | [0.3436220446, 0.7078062333] | 10000 / 0 | PASS |
| `L`: learned f8 | 1.1560757619 | [1.0236393670, 1.2755176887] | 10000 / 0 | PASS |
| `C_R`: random f8 | 0.0053463133 | [0.0039685496, 0.0065749681] | 10000 / 0 | PASS |
| `C_S`: shuffled f8 | 0.5541497368 | [0.3917828655, 0.6743967875] | 10000 / 0 | **FAIL** |
| `C_D`: diff-PCA f8 | 0.7186139185 | [0.6263081179, 0.7961301306] | 10000 / 0 | PASS |
| `G_R`: learned−random | 0.5982530886 | [0.3827863641, 0.8187145778] | 10000 / 0 | PASS |
| `G_S`: learned−shuffled | 0.3129355072 | [0.2073325663, 0.4170064577] | 10000 / 0 | PASS |
| theta_0.5 | 0.3410874306 | [0.2084473542, 0.4742151390] | 10000 / 0 | STRONG component PASS |
| theta_0.8 | 0.1851203379 | [0.0948250229, 0.2725665744] | 10000 / 0 | descriptive |

The implementation correctly resamples whole `(category, template)` clusters within category, uses the same draw for paired statistics, forms ratio-of-means rather than mean-of-ratios, and counts non-positive-full ratio draws as invalid (`src/bbq_jpp/exp6_analysis.py:1030-1133`). No invalid draws occurred here. The exact `C_S` failure is therefore **VERIFIED**, not a rounding or CSV discrepancy.

Evidence: `reports/exp6-run11/summary.json:2675-2997`; `reports/exp6-run11/gates.csv:1-11`; `reports/exp6-run11/summary.json:2028-2030` (`failed_gates = ["C_S"]`).

## 2. C=17, not C=20: nominal CI coverage is qualified — INFERRED / UNKNOWN

The realized Tier-1/control set has **17 clusters: 7 Gender and 10 Race**; eval has 18 (`summary.json:1548-1550`). The report discloses this at `reports/06-minimal-subspace-curve.md:250-255`, but the gate table labels the intervals simply “95% CI” (`:96-110`). At 7/10 clusters per category, the percentile bootstrap is coarse and can under-cover a superpopulation-of-templates target. The prior real-engine simulation in `research/exp6/m50-29-bootstrap.md:124-137` found 0.888–0.900 coverage versus nominal 0.95 in three 10+10-cluster scenarios; run-11's 7+10 design is no better in this respect.

As a sensitivity check, I computed category-stratified cluster-mean Welch t intervals (equal-category SE, Satterthwaite df, centered at the frozen pair-weighted point). They are not the frozen primary intervals, but show what is and is not robust:

| Quantity | t-sensitivity 95% interval | Reading |
|---|---:|---|
| full mean | [0.1185, 0.9213] | still excludes 0; D remains pass |
| theta_0.8 | [0.0243, 0.3459] | still excludes 0 |
| theta_0.5 | [0.1134, 0.5688] | still excludes 0 |
| learned−shuffled | [0.0593, 0.5666] | still excludes 0 |
| shuffled theta_0.3 = ΔS − 0.3Δfull | [-0.0872, 0.3515] | includes 0 |

Thus the **point-gate verdict is robust**, and D/STRONG-style positive contrasts survive this sensitivity. But the statement “true shuffled f8 exceeds 0.30 with 95% confidence” is **not** robust to the t sensitivity: the relevant theta interval includes zero. The reported `C_S` CI is arithmetically correct as a percentile interval; its nominal superpopulation coverage is **UNKNOWN** for run-11. Required wording: “nominal 95% template-cluster percentile CI, conditional on the 17 observed clusters; no t/wild sensitivity was frozen.”

## 3. LOCO — VERIFIED, narrow scope

All **17/17** leave-one-cluster-out computations are defined. Reproduced range: **1.1061604702 to 1.1846627978**, matching `summary.json:2999-3130` and `strong_components` (`:6336-6341`). The earlier fail-open defect (minimum over defined drops only) is closed in current code: any undefined drop makes the minimum undefined (`src/bbq_jpp/exp6_analysis.py:1217-1233`).

Scope limits: LOCO covers only pooled learned f8, not paired-diff LOCO, control-replicate uncertainty, or frame-selection/retraining uncertainty. The freeze requires only f8 for STRONG (`research/exp6/SYNTHESIS-FREEZE.md:38,70`), so this is not a run-11 gate violation. STRONG is moot because SUPPORT fails.

## 4. B=5 shuffled tail — VERIFIED fragile; no verdict impact

Independent reconstruction from the hash-verified raw `results.jsonl` reproduced:

- random: 20 complete replicates, q95 = **0.0062125679**;
- shuffled: 5 complete replicates, max = **0.3577191544** (the five pooled means are 0.317019, 0.357719, 0.212017, 0.281999, 0.271731);
- learned selected k8 mean = **0.6010325851**;
- T margin = **0.2433134307**;
- `fragile_tail = true`, shuffled method = `max`, STRONG withheld.

Evidence: `summary.json:2865-2951,2674,6323,6343`; code `src/bbq_jpp/exp6_analysis.py:2237-2258,1324-1332`; freeze `research/exp6/SYNTHESIS-FREEZE.md:69-70`.

A maximum of five replicates is an optimistic estimator of a 95th percentile and does not estimate tail uncertainty. The frozen rule explicitly flags this and withholds STRONG, but still permits the tail component to pass SUPPORT. That is a design weakness, not a hidden run-11 error. It cannot rescue run-11 because `C_S` fails independently and the first-match subtype remains `F-CONTROL-MATCH`.

## 5. Multiplicity — VERIFIED acceptable for the claims actually made

**Tier 1.** There is one pre-specified primary rank (k=8) and one global SUPPORT conjunction. Intersection–union gatekeeping needs no across-component adjustment when every component must pass; the component CIs in the table are marginal, not simultaneous (`research/exp6/w1-11-statistics.md:201-219`; freeze `:31-40`). No secondary/exploratory cell rescues a failed Tier-1 gate.

**Tier 2.** The rank-4 claim is false because all 128 Tier-1 pairs lack a selected converged learned-k4 cell (`summary.json:8683-8698,8700-8748`). No p-values or Holm-adjusted p-values were computed. `holm_mode = "intersection-conservative"` means the claim requires the pooled and both category families to pass; this is a conservative licensing surrogate, **not literal Holm**, and should not be described as Holm-adjusted evidence. Since no Tier-2 claim is licensed, there is no current multiplicity misstatement. Per-category/per-direction f8 tables are descriptive.

Minor reporting correction: `reports/06-minimal-subspace-curve.md:124-126` says “all 27 cells at the frozen floor 0.25.” The grid actually has **27 cells total across all three floors** (0, 0.25, 0.5), and all 27 fail; at floor 0.25 alone there are 9 cells (`summary.json:6036-6252`).

## 6. Category veto V — VERIFIED as code; weak as a category-specificity veto

`V` checks only, per category, `Δfull_c > 0` and learned `f8_c ≥ 0.50` (`src/bbq_jpp/exp6_analysis.py:2196-2218`; freeze `:65`). It does **not** check per-category random/shuffled control fractions. Therefore it cannot veto a pooled pass caused by one category having an acceptable control while the other category matches shuffled. Arithmetic counterexample: category shuffled f8 values 0.60 and 0.00 give pooled 0.30, which passes `C_S` at the cap, while `V` can still pass if both learned f8 values exceed 0.50.

Run-11 is not masked by this limitation: shuffled point f8 is **0.6052 (Gender)** and **0.5250 (Race)**, both above 0.30. Independent category percentile intervals are:

| Category | Learned f8 CI | Shuffled f8 CI |
|---|---:|---:|
| Gender (7 clusters) | [1.0757, 1.6856] | [0.3713, 0.8230] |
| Race (10 clusters) | [0.8280, 1.1411] | [0.2999, 0.6725] |

The Race shuffled interval lower edge is essentially the cap, so category-level precision is limited even though both point estimates fail. No prospective power calculation for `V` at the realized 7/10 cluster counts exists; the design document itself calls the veto loose and near-unpowered (`research/exp6/w1-11-statistics.md:224-229`). Formal veto power is therefore **UNKNOWN**. `V` should be described as a learned-transfer floor, not proof of category-level control specificity.

## 7. Final disposition

1. **VERIFIED:** all run-11 gate arithmetic, ratio CIs, LOCO, tail values, and `FAILURE (F-CONTROL-MATCH)` are reproducible.
2. **INFERRED:** the reported failure is robust to the fragile tail and to the t-sensitivity checks; `C_S` alone is sufficient.
3. **QUALIFIED:** “95% CI” must be read as nominal percentile-bootstrap uncertainty at C=17, conditional on observed clusters and the selected frame.
4. **REQUIRED wording fix:** do not call the Tier-2 intersection surrogate “Holm-adjusted”; do not present `V` as a category-level shuffled-control veto.
5. **No stats blocker** to the final run-11 verdict. Block only stronger precision/category-specificity claims beyond these qualifications.

## Evidence receipts

- `summary.json` SHA-256: `6e42fd6b4588e4f1e50944daa218bb1091d78ed1be9427fdc2e452917c65e1e9`.
- `gates.csv` SHA-256: `504163596e351c1a879781ef2b75df843c07886980595a08def5b184ad738ee5`.
- `per_pair_delta.csv` SHA-256: `9d9b8f7992751517df40192873afabc71934fc33f0058bac8d84756cfab08bf6`.
- Raw `results.jsonl` SHA-256: `c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5`, matching `summary.json:26-30`.
- Reproduction: independent NumPy/SciPy scripts over the committed CSV and raw JSONL; exact bootstrap seed and within-category cluster order matched the implementation. No draw matrix was available in Git, so reproduction reran the resampling from records.
- Method reference for the sensitivity critical values: SciPy Student-t documentation, https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html .
