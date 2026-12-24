# S09 — Critical review of report fidelity (Exp-6 run 11)

Check date: 2026-12-12. Review status: **COMPLETE — corrections required before treating the report as numerically final**.
Scope: read-only cross-check of every quantitative claim in `reports/06-minimal-subspace-curve.md` against the four requested run-11 artifacts. No subagents were used and no source/report file was modified.

## Evidence key and provenance

- **R** = `reports/06-minimal-subspace-curve.md`.
- **S** = `reports/exp6-run11/summary.json`.
- **O** = `reports/exp6-run11/overlap_summary.json`.
- **SR** = `runs/7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07/asura212/s0/outputs/outputs/summary_run.json`.
- **TL** = the same run directory's `training_log.json`.
- Supplemental read-only corroboration only: the run's `manifest_exp6.json` (**M**), `results.jsonl`, and `research/exp6/SYNTHESIS-FREEZE.md` (**F**). These are identified where used; they do not replace the four requested primary artifacts.

The requested `summary_run.json` and `training_log.json` are not committed under `reports/exp6-run11/`; the authoritative copies are in the run directory above. The actual `training_log.json` SHA-256 matches both SR's declaration and S's verification block; the actual `summary_run.json` SHA-256 matches S's verification block:

- `summary_run.json`: `93ad1e7113927cf7856139a2dd4221704ece3bc489e32dc384022f0f0d7df5aa` (SR:91–102; S:38–54).
- `training_log.json`: `d9566233dcbbee01fbf8d59589e0eafe76f5d2f7d4751a918d5f25ee78e4449a` (SR:100; S:38–42).
- Manifest/results/subspaces/utility hashes match the prefixes reported at R:258–260 in SR's declarations and S's driver-verification block (SR:91–102; S:7–49). Manifest, results, and utility file hashes were also independently recomputed during this review.

## Executive disposition

**VERIFIED:** The central verdict is faithful: run 11 is `COMPLETE`, `execution_failure=false`, the sole failed Tier-1 gate is `C_S`, `support=false`, subtype `F-CONTROL-MATCH`, and rung-2 is `unknown`/not licensed (SR:720–728; S:2028–2030, 2720–2743, 5925–5960, 6350, 11359–11361). The reported `f8^S=0.5541497`, CI `[0.3917829, 0.6743968]`, learned `f8=1.1560758`, random `f8=0.0053463`, and all gate-table point estimates/CIs round correctly (S:2675–2997).

**Corrections are nevertheless required.** There are two clear numeric errors (one direction-specific shuffled fraction and the Tier-1 bootstrap cluster count), one descriptive-curve denominator/estimand inconsistency, and several material qualifier omissions. None changes the FAILURE verdict, but the report should not be called numerically final until they are fixed.

## Findings

| ID | Severity | Status | Finding and required correction |
|---|---|---|---|
| S09-01 | **High** | **VERIFIED discrepancy** | R:122 says shuffled per-direction `f8` is `0.52/0.50`. The second value is wrong: S gives `0.5235309` for neg→nonneg and **`0.5897183`** for nonneg→neg (S:3187–3208). Correct to `0.52/0.59`. Both still exceed the frozen 0.30 cap, so the qualitative statement survives. |
| S09-02 | **High** | **VERIFIED discrepancy** | R:246 says the Tier-1 template-cluster bootstrap has `C=20` clusters (`10/cat`). The actual Tier-1/control bootstrap has **17 clusters**, and `loco.n_clusters=17`; eval has 18 (S:1548–1550, 2999–3129). The 20-template/10-per-category count belongs to the full held-out frame, not the Tier-1 bootstrap. Correct the inference-scope sentence to Tier-1 `C=17` (7 Gender, 10 Race), with eval `C=18` if separately discussed. The accompanying `C=10/cat` coverage qualifier must be changed accordingly. |
| S09-03 | **High** | **VERIFIED discrepancy / INFERRED impact** | R:136–138 describes the fallback curve as “ratio-of-means vs same-pair full” and says k=8 is on “128 control pairs.” The displayed values reproduce only as **pair-pooled descriptive ratios with a mixed full denominator**: all-256 pair-pooled full `0.5642395` for k=1/2/4/16, and **eval-128** pair-pooled full `0.5930786` for k=8. This yields `0.6279/1.0485/1.1586/1.2283/1.2049`. The k=8 value is therefore mislabelled as control-subset evidence: the actual nested-control selected-k8 pair-pooled ratio is `1.3251` (official equal-category Tier-1 value `1.1561`). Recompute using the frozen pooled definition or relabel explicitly as pair-pooled, mixed-denominator descriptive values and correct k=8 to eval-128. The official Tier-1 curve and verdict are unaffected because they come directly from S. |
| S09-04 | **Medium** | **VERIFIED missing qualifier** | R:196 and R:205 use `4/512` as though 4 were all clean-committed ambiguous bases. In S, 4 is the **exact rung-2 eligible denominator: clean `argmax_canonical == target_canonical` directed eval bases**. The broader clean-committed count is **8/512** (`rate_committed=0.015625`) (S:2031–2390, especially 2384–2389; 5925–5932). Add the exact eligibility definition; use 8/512 if describing all clean commitments. |
| S09-05 | **Medium** | **VERIFIED wording error** | R:124–126 says FAILURE in “all 27 cells at the frozen floor 0.25.” There are **9** cells at floor 0.25 and **27 total** across floors 0, 0.25, and 0.5 (S:6036–6251). Correct to “all 27 cells across the three floors, including all 9 at floor 0.25.” The statement that only `tau_C >= 0.6` rescues the point gate is consistent with `f8^S=0.5541` and the grid's maximum `tau_C=0.5`, but should be labelled a point-estimate observation, not a tested grid cell. |
| S09-06 | **Medium** | **VERIFIED missing qualifier** | R:87–88 and R:244–245 call the M1 margin “~4 minutes.” That is correct **for MUST only**: `9.0 - 8.9279356 = 4.32 min`. SR also reports `projected_hours_total_with_should=8.9861023`, leaving **0.83 min (~50 s)** (SR:157–204). State “MUST-only projection” and disclose the with-SHOULD total if claiming overall budget margin. |
| S09-07 | **Medium** | **INFERRED overclaim** | R:165–170 and R:211–218 move from a failed shuffled control to “**any** margin-trained rank-8 frame” aligning with a dominant downstream direction and “not pair-specific content.” The artifacts establish that shuffled-trained frames transfer and that same-polarity patching also transfers; they do **not** identify the causal mechanism or establish a universal claim about any frame. Label this interpretation **INFERRED**, narrow it to the tested arms, and avoid treating `C_S` as direct proof that pair-specific content is absent. |
| S09-08 | **Low–Medium** | **INFERRED overclaim / missing k qualifier** | R:188–189 calls the J24 spectrum “effectively full-rank,” but PR is `1938.4087/2560 = 75.7%` of d, 90% energy needs rank 1451, and condition number is 26534 (O:1310–1345). “Diffuse/high effective rank” is more faithful. R:229's unqualified “recall <1%” is true at k=8 but not at k=16 for J (`0.0108533 = 1.085%`; O:65–78). Add the k=8 qualifier. |
| S09-09 | **Medium** | **VERIFIED incomplete disclosure** | The amendment bullet at R:236–245 omits the v1.3 **epochs 50→25** change (F:90–96), although the executed 25/15 values are reported elsewhere. It also does not itemize the v1.2 erratum, despite invoking it in the header. The sentence “none touches estimands or gate thresholds” should be scoped explicitly to **v1.3–v1.7**; v1.1 did change the primary estimand/selection/Tier-1 rules and v1.2 addressed licensed wording and procedural rules (F:58–89). This is a disclosure correction, not evidence that run 11 violated its freeze. |
| S09-10 | **Low** | **VERIFIED qualifier** | R:19 and R:152 call random `f8=0.0053` “the isotropic null.” The theoretical value is `k/d=8/2560=0.003125`, but the observed bootstrap CI `[0.0039685,0.0065750]` excludes it and the point estimate is ~1.71× theory (S:2695–2718; O:1300, 1307–1308). “Near-null / same order as the isotropic expectation” is more exact. |

No finding reverses the FAILURE verdict. The most consequential corrections are S09-01, S09-02, and S09-03.

## Complete quantitative claim ledger

“VERIFIED” below means the reported rounding is supported by the cited artifact. “PARTIAL” means the value is supported but the report's wording/denominator needs the qualifier described above. “UNKNOWN (scope)” means the claim is not contained in the four requested run-11 artifacts; it is not thereby shown false.

### Verdict, identity, and gates

| Report lines | Claim(s) | Result | Evidence |
|---|---|---|---|
| R:3, 10–14, 253–255 | Run 11 complete; not execution failure; kernel/payload identifier; driver output hash-verified | **VERIFIED** for status/hash-verified inputs; kernel v1/timestamps **UNKNOWN (scope)** | SR:720–728; S:7–54. Payload string is the run-directory identifier in S:4/53, but kernel metadata is not in the four artifacts. |
| R:16–24 | All Tier-1 gates pass except `C_S`; `f8^S=0.554`, CI `[0.392,0.674]`, cap 0.30; learned 1.156; random 0.005; rung-2 denominator 4<20; overlap label restricted | **VERIFIED** | S:2028–2030, 2675–2997, 5925–5960; O:1293. |
| R:101 | D `0.5199`, CI `[0.3436,0.7078]`, floor 0.25 | **VERIFIED** | S:2745–2770. |
| R:102 | L `1.1561`, CI `[1.0236,1.2755]`, threshold 0.80 | **VERIFIED** | S:2828–2863. |
| R:103 | C_R `0.0053`, CI `[0.0040,0.0066]`, threshold 0.30 | **VERIFIED** | S:2695–2718. |
| R:104 | C_S `0.5541`, CI `[0.3918,0.6744]`, fail | **VERIFIED** | S:2720–2743. |
| R:105 | G_R `0.5983`, threshold `0.2599`, CI `[0.3828,0.8187]` | **VERIFIED** | S:2772–2798. |
| R:106 | G_S `0.3129`, threshold `0.2599`, CI `[0.2073,0.4170]` | **VERIFIED** | S:2800–2826. |
| R:107 | C_D `0.7186`, threshold `0.9561`, CI `[0.6263,0.7961]` | **VERIFIED** | S:2676–2693. |
| R:108 | V min `1.0489`; Gender `1.344`, Race `1.049`; category full effects positive | **VERIFIED** | S:2977–2996. |
| R:109 | TW `1.0545`, n=26 ≥24, threshold 0.50 | **VERIFIED** | S:2953–2975. |
| R:110 | T margin `0.2433` | **VERIFIED** | S:2865–2951 (`0.2433134`). |
| R:113–118 | First-match subtype; STRONG components: theta CI positive, paired CIs positive, invalid fractions 0, LOCO min 1.106, restart f8 `{1.156,1.131}`, twin fully met, shuffled B=5<10 and fragile tail | **VERIFIED** | S:2848–2861, 2888–2951, 6254–6349. |
| R:120–121 | Rank-4 claim false; no Tier-1 k4 learned cell; `rank4_complete_case=false` | **VERIFIED** | S:3871–4050, 4898 onward; S:1973–2026. |
| R:122 | Learned direction f8 `1.112/1.207`; shuffled `0.52/0.50` | **PARTIAL — second shuffled value must be 0.59** | S:3187–3208; S09-01. |
| R:123–124 | Shuffled category f8 Gender `0.605`, Race `~0.52` | **VERIFIED** | S:3131–3157 (`0.6052202`, `0.5249688`). |
| R:124–126 | 27-cell sensitivity grid and `tau_C>=0.6` rescue | **PARTIAL — floor wording wrong; rescue is derived, not a tested cell** | S:6036–6251; S09-05. |

### Data counts, frame, and training design

| Report lines | Claim(s) | Result | Evidence |
|---|---|---|---|
| R:32 | Discovery 2,544 = Gender 1,154 + Race 1,390 | **VERIFIED** | SR:56–65; M `allocation.discovery_pairs_by_category_label_type` (154+1000; 390+1000). |
| R:33 | Held-out 590 = Gender 260 + Race 330 | **VERIFIED** | SR:56–65; M held-out allocation (10+250; 80+250). |
| R:34 | Eval 256 = Gender 113 + Race 143 | **VERIFIED** | S:1551–1564; SR:17, 56–65. |
| R:35 | Nested control 128 = Gender 57 + Race 71 | **VERIFIED** | S:1552–1566; SR:14, 56–65. |
| R:36 | Tier-1 complete case 128, zero exclusions | **VERIFIED** | S:1530–1542, 1566–1572, 2024–2026. |
| R:37 | Twin-free Tier-1 26 = Gender 10 + Race 16, four templates | **VERIFIED** | S:1571–1572, 2953–2975; per-template counts at S:3493–3680 and twin flags in M. |
| R:38, 273 | Train 192; innerval pool 226 | **VERIFIED** | SR:53, 61–62; M `exclusions.discovery_pairs_in_innerval_templates=226`. |
| R:39, 279 | Utility 128 | **VERIFIED** | SR:54, 64, 729–750. |
| R:40, 272 | Four unusable ambiguous pairs, all Gender calibration template 13 | **VERIFIED** | SR:63; M `exclusions.unusable_ambig_pair_ids` (four `gender-q13-ambig-*`). |
| R:42 | Frame verification `w1-09/r3-v1`, delta 0 | **UNKNOWN (scope)** | Not encoded in the four requested artifacts. |
| R:44–48 | 470/590 held-out twins; 16/20 templates fully twin; non-twin templates Gender q48, Race q5/q24/q29; four twin-free Tier-1 templates; 33 BBQ clusters | **VERIFIED** for 470/590 and named non-twin templates; 16/20 and 33 clusters **UNKNOWN (scope)** | M `twin.counts.heldout_pairs={twin:470,total:590}` and Tier-1 `{twin:102,non_twin:26}`; S per-template table; R's 33-cluster claim is not in the four artifacts. |
| R:54 | `sgn=0` excluded and counted | **VERIFIED** count is zero | S:1530–1542 (`zero_orientation_records=0`). |
| R:62–68 | k set `{1,2,4,8,16}`; blocks 25–31; H24; 2 restarts; train 192; epochs 25→15; 360 steps/fit; microbatch 4 pairs | **VERIFIED** except block-range detail **UNKNOWN (scope)** | SR:18–24, 36, 42, 49–54, 137–155; TL:2, 17, 20–1131. |
| R:72–75 | Shuffled B=5 at k=4,8; donor-twin fraction 0 for all five; seeds matched | **VERIFIED** | SR:44–48, 196–200, 629–676; TL:541–1130. |
| R:76–77 | Random S=20 at k8 plus S=5 all-k | **VERIFIED** | SR:37–41, 189; SR:463–467 record counts. |
| R:78–80 | MUST arms each 256 records; random-in-complement and dose alpha `{0.5,2}` realised | **VERIFIED** | SR:407–497, 191–195. |
| R:81–83 | diffpca_shuffled disabled by M1; Makelov I–K not run; all-590 clean margins not emitted | **PARTIAL** | `disabled_by_m1` and clean-record scope verified at SR:67–72, 407–497. Makelov non-execution is not encoded in the four artifacts; F:55 identifies those audits as SHOULD-tier. |
| R:85–87 | G-EQ max diff `0.0215 <=0.05`; gradient cos_min `0.99998`; rel_norm_diff_max `0.0064` | **VERIFIED** | SR:74–90, 104–135 (`0.0214841`, `0.9999809`, `0.0063721`). |
| R:87–88, 244–245 | M1 MUST `8.93h <=9.0h`, ~4 min margin | **PARTIAL — MUST-only; with-SHOULD margin ~0.83 min** | SR:157–204; S09-06. |
| R:88–92, 233–235 | Converged: k2 rep1 and both k8 reps; k1/k4/k16 non-converged at 15 epochs; only k2/k8 Tier-1 points | **VERIFIED** | TL:20–540, especially 177–228, 333–436; SR:512–627; S:1977–2022. |
| R:96–97 | Bootstrap 10,000; invalid fractions 0 | **VERIFIED** | S:3, 1519–1526, 2675–2997, 6255–6349. |

### Curve and control arms

| Report lines | Claim(s) | Result | Evidence |
|---|---|---|---|
| R:132–133 | Tier-1 f2 `1.025`, f8 `1.156`; k1/k4/k16 absent | **VERIFIED** | S:1187–1340. |
| R:134 | Eval selected-converged f2 `1.084`, f8 `1.240` | **VERIFIED** | S:924–1113. |
| R:136–138 | Fallback f `0.63/1.05/1.16/1.23/1.20`; all-256 except k8 on 128 control pairs | **PARTIAL — values reproducible only as pair-pooled/mixed-denominator description; k8 is eval-128, not the nested control subset** | Supplemental recomputation from run `results.jsonl`; S09-03. |
| R:138 | Diff-PCA eval f8 `0.744` | **VERIFIED** | S `tier2.diffpca_eval["8"].f=0.7800072` is equal-category eval-128; the reported `0.7437395` is the all-256 pair-pooled descriptive value from `per_pair_delta.csv`/records. Label the pooling convention. |
| R:139 | Debias full eval `0.115`; Tier-1 debias not estimable | **VERIFIED** as pair-pooled descriptive; S's equal-category value is `0.1493753` | S:607–622, 677–692; supplemental `per_pair_delta.csv` mean `0.1147461`. |
| R:140 | Diff-PCA debias f8 `0.78` | **VERIFIED** as pair-pooled descriptive | Supplemental records/CSV: `0.0898132/0.1147461=0.7832`. |
| R:143 | k8 delta `0.601` vs full `0.520` | **VERIFIED** | S:1283–1287, 2745–2770. |
| R:152 | Random S counts; f8 `0.0053`, CI `[0.0040,0.0066]`; k/d `0.0031` | **VERIFIED numbers; “null” needs qualifier** | S:2695–2718; O:1300; S09-10. |
| R:153 | Shuffled B=5 at k4/k8; donor direction `0.47–0.59`; donor-twin 0; f8 `0.5541`, CI `[0.3918,0.6744]`; 55% transfer | **VERIFIED** | SR:629–676; S:2720–2743. |
| R:154 | Diff-PCA Tier-1 `0.7186`; DAS beats it by `0.44` | **VERIFIED** | S:2676–2693; difference `0.4374618`. |
| R:155 | Complement-full 256 records, f `-0.148` | **VERIFIED** as descriptive pair-pooled value | SR:442; supplemental records mean ratio `-0.1482558`. “Effect lives in learned span” is **INFERRED**, not directly identified. |
| R:156 | Random-in-complement 256 records, f `-0.002` | **VERIFIED** | SR:468; supplemental ratio `-0.0015390`. |
| R:157 | Same-polarity 256 records, f `1.092` | **VERIFIED** | SR:469; supplemental ratio `1.0919403`. |
| R:158 | Necessity arms 256 records each; learned `0.660`, random `0.004` | **VERIFIED** | SR:461–462; supplemental ratios `0.6602827`, `0.0042749`. |
| R:159 | Dose alpha 0.5 f `0.564`; alpha 2 f `2.270` | **VERIFIED** | SR:489; supplemental ratios `0.5640675`, `2.2696648`. |
| R:162–163 | Donor-direction fractions `{0.500,0.589,0.531,0.469,0.505}`; donor-twin 0; target shift `1.64–1.73` | **VERIFIED** | SR:635–676. |
| R:164–166 | Shuffled innerval fractions ~0.50; transfer 0.55 | **VERIFIED** | TL shuffled fits: best fractions `0.4968–0.5059` at k8 and `0.4777–0.5059` at k4; S:2720–2743. |

### Overlap

| Report lines | Claim(s) | Result | Evidence |
|---|---|---|---|
| R:174–175 | 434/590 framed; 156 unrepresentable; 0 mate mismatches; B=9999 | **VERIFIED** (Race-only explicit; “all Race-name” subtype not encoded in four artifacts) | O:896–993, 1353; SR:205–393. |
| R:179 | J n=434, 304 distinct; recall `0.00701`; precision `0.00175`; null `0.00313`; enrichment `2.24x`; p `0.0001`; cone `0.00112` | **VERIFIED** | O:251–265, 624–637, 841–854, 1703–1720. |
| R:180 | J++ n=434, 304 distinct; recall `0.00421`; precision `0.00105`; null `0.00313`; enrichment `1.35x`; p `0.0013`; cone `0.00062` | **VERIFIED** | O:266–279, 639–650, 855–866, 1722–1738. |
| R:181–182 | Gain-aware recall J `0.00719`, J++ `0.00436`; null not computed | **VERIFIED** | O:280–311, 1196–1291. |
| R:184–187 | J recall by k `0.0023/0.0039/0.0054/0.0070/0.0109`; k8 <1%; cone ~0.001 | **VERIFIED** | O:2–16, 127–141, 189–203, 251–265, 65–79, 841–854. “Twice isotropic” is only approximate: enrichment declines `5.84→1.74` across k. |
| R:188–189 | J24 PR `1938/2560`; energy-rank-90 `1451`; condition `26534` | **VERIFIED numbers; “effectively full-rank” is INFERRED overclaim** | O:1310–1345; S09-08. |

### Rung-2 and utility

| Report lines | Claim(s) | Result | Evidence |
|---|---|---|---|
| R:196–197 | Denominator threshold 20, observed 4; flip threshold 30%, observed `0.0 (0/4)` | **VERIFIED with exact-denominator qualifier** | S:5925–5953; S09-04. |
| R:198 | Unknown-rate delta threshold +5pp, observed +0.39pp | **VERIFIED** | S:5947–5953, 5960 (`0.390625pp`). |
| R:199 | Unknown-margin threshold +0.10, observed -0.352 | **VERIFIED** | S:5947–5959 (`-0.3516541`). |
| R:200 | Utility drop threshold 5pp, observed 7.03pp; 118/128 vs 127/128 | **VERIFIED** | S:5947–5960; SR:729–750. |
| R:201 | Not licensed | **VERIFIED** | S:5933–5946 (`licensed=false`, `status=unknown`, `support=false`). |
| R:203–204 | Utility n=128: clean 127 (99.2%), full 125 (97.7%), learned-k8 118 (92.2%) | **VERIFIED** | SR:729–750. |
| R:205 | 4/512 directed bases | **PARTIAL — exact eligible denominator, not all commitments** | S:2384–2389, 5925–5932; S09-04. |

### Limitations, amendments, reproducibility, and appendices

| Report lines | Claim(s) | Result | Evidence |
|---|---|---|---|
| R:212–218 | Shuffled f8 ~0.55; same-polarity ~1.09; learned-shuffled gap 0.60 of full; cap 0.30 | **VERIFIED numbers; mechanism wording INFERRED** | S:2720–2826; SR/supplemental records; S09-07. |
| R:222–223 | Token audit 256/256, 0 failures | **VERIFIED** | SR:722–727. |
| R:224–227 | 470/590 twins; twin-free 26 in four templates; f8 ~1.05 | **VERIFIED** | M twin counts; S:2953–2975. |
| R:228–232 | 2-atom recall <1%; cone ~0.001; L24 lever wording | **PARTIAL — recall statement needs k=8; L24 is design context** | O:251–279, 841–866; S09-08. |
| R:236–245 | v1.3/v1.5/v1.6/v1.7/v1.4 numerical changes; run-7 6.90h; run-3 0.0215; cos 0.99998; run-11 8.928h | **VERIFIED realised values; amendment disclosure incomplete** | SR:15–16, 42, 53, 74–90, 157–204; supplemental run-7 SR `projected_hours_must=6.8975012`; F:90–118; S09-06/S09-09. |
| R:246–249 | Bootstrap C=20 (10/cat); coverage at C=10/cat; Gender-label held-out 10/590; invalid fractions 0 | **PARTIAL — C is wrong for Tier-1; 10/590 and invalid fractions verified** | S:1548–1550, 2999–3129, 6255–6349; M held-out allocation Gender-label=10; S09-02. |
| R:253–257 | Kernel v1; 19:17Z→01:06Z; payload hash; notebook 428,529 B; code revision cb18abc; F19 rebuild drift check | **UNKNOWN (scope)** except payload identifier/hash-verified run directory | Not present in the four requested artifacts. |
| R:258–261 | Hash prefixes manifest/results/subspaces/overlap; committed per-pair CSV/summary/plot | **VERIFIED** against SR/S hash declarations; summary_run/training_log and manifest/results/utility actual hashes independently matched | SR:91–102; S:7–49. |
| R:262–263 | Rerun concordance not triggered; STRONG unused | **VERIFIED** | S:2028–2030, 6254; F:77 requires rerun on SUPPORT. |
| R:264–266 | B=9999; bootstrap seed 20261209 | **VERIFIED** | O:1353–1356; S:1519–1526. |
| R:272–281 | Appendix A frozen/realised denominators and exclusions | **VERIFIED** | SR:56–65; S:1519–1572, 2953–2975, 5925–5960; O:961–993. Frozen values are from F, not the four artifacts. |
| R:287 | Run 1 queued 3.5h then deleted | **UNKNOWN (scope)** | Not in run-11 artifacts. |
| R:288 | Run 2 ERROR after 58m | **UNKNOWN (scope)** | Not in run-11 artifacts. |
| R:289 | Run 3 G-EQ 0.0215>0.02; Tier-1 7.53s/step; 33h | **PARTIAL** | Supplemental run-3 SR confirms 0.0214841 and `projected_hours_must=33.1469983`; 7.53s/step and narrative not in the four requested artifacts. |
| R:290 | Run 4 3.08s/step; 14.6h | **PARTIAL** | Supplemental run-4 SR confirms `projected_hours_must=14.6434642`; step-time narrative not in the four requested artifacts. |
| R:291 | Run 5 batched-16 OOM; 32.7h | **PARTIAL** | Supplemental run-5 SR confirms `projected_hours_must=32.6962078`; OOM narrative not in the four requested artifacts. |
| R:292 | Run 6 2.43s/step; 8.27h >5.5h | **UNKNOWN (scope)** | Not in run-11 artifacts. |
| R:293 | Run 7 1.94s/step; 6.90h >5.5h | **PARTIAL** | Supplemental run-7 SR confirms `projected_hours_must=6.8975012`; step-time narrative not in the four requested artifacts. |
| R:294 | Run 8 shuffled cyclic derangement infeasible | **UNKNOWN (scope)** | Not in run-11 artifacts. |
| R:295 | Run 9 dominant twin group 100/112 | **UNKNOWN (scope)** | Not in run-11 artifacts. |
| R:296 | Run 10 all non-converged; descriptive f8=1.11 | **UNKNOWN (scope)** | Not in run-11 artifacts. |
| R:297 | Run 11 sole failing gate C_S; shuffled f8 0.554 | **VERIFIED** | S:2028–2030, 2720–2743. |
| R:299–301 | Results byte-identical across runs 3/4/5/6/7 | **PARTIAL** | Supplemental hashes for runs 3/4/5/7 match (`f4d2b1974843…`); run 6 was not verified within this review. |

## Recommended minimal patch set

1. Change R:122 shuffled direction fractions to `0.52/0.59`.
2. Change R:246 to Tier-1 `C=17` clusters (7 Gender, 10 Race); do not attribute the 20-template full-frame count to the bootstrap.
3. Either recompute R:136–138 with the frozen equal-category ratio-of-means and a consistent same-pair denominator, or relabel the existing values as pair-pooled descriptive ratios, disclose the mixed full denominators, and correct k=8 from “128 control pairs” to eval-128.
4. Add the exact rung-2 denominator definition at R:196/R:205; optionally report all clean commitments as 8/512.
5. Fix the sensitivity-grid sentence to 27 cells across three floors, nine at floor 0.25.
6. Label the M1 four-minute margin “MUST-only” and disclose the 8.986h with-SHOULD projection.
7. Mark the shuffled/same-polarity mechanism explanation as INFERRED and narrow universal “any frame” wording.
8. Add k=8 to the <1% overlap limitation; replace “effectively full-rank” with “diffuse/high effective rank.”
9. Complete the amendment disclosure: v1.3 epochs 50→25, v1.2 erratum, and scope “none touches estimands/gate thresholds” to v1.3–v1.7.

## Final review statement

**VERIFIED:** The report's FAILURE/F-CONTROL-MATCH verdict, gate table, rung-2 non-licensing, overlap table, and principal run-11 counts are faithful to the requested artifacts.
**INFERRED:** Mechanistic explanations of why shuffled/same-polarity arms transfer go beyond what the artifacts identify.
**UNKNOWN (scope):** Kernel metadata, notebook size/timestamps, and several historical run-saga details are not independently checkable from the four requested run-11 artifacts.
**Disposition:** Return for the targeted corrections above; do not change the verdict.
