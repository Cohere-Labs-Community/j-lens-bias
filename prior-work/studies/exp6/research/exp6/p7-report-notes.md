# P7 report notes — what fills each placeholder in reports/06-minimal-subspace-curve.md

Check date: 2026-12-09. Companion to the skeleton report. Rule: **no number
enters the report unless it traces to a named source artifact below.**
Frozen thresholds and VERIFIED frame counts already in the skeleton are not
results. Pilot numbers stay labelled pilot and never fill Exp-6 placeholders.

Canonical run artifacts (freeze §5, §9.12): `manifest_exp6.json` (alias
`manifest.json`), `results.jsonl` (alias `units.jsonl`), `summary_run.json`
(output of `exp6_analysis.analyze_records`), `subspaces.pt`, training log,
overlap frames + spectrum, utility summary. Raw activations/results stay in
`runs/` (outside Git); commit summary + per-pair CSV + hashes only.

## Placeholder → source map

| Placeholder (report §) | Fill with | Source artifact / field | Fill-time check |
|---|---|---|---|
| Verdict line (§Verdict) | `verdict`, `verdict_detail`, `subtype`, `strong`, `failed_gates` verbatim | `summary_run.json` top-level keys | Licensed wording (§7.1) only if SUPPORT; subtype by first match |
| D value + CI (§2) | Tier-1 `Δ̄_full` pooled point, 95% CI, `n_valid`/`n_invalid`, pass | `summary_run.json: gates.D` (+ `tier1`) | Denominator = Tier-1 complete-case; floor 0.25 is frozen τ, not result |
| L value + CI (§2) | Tier-1 `f_8^L`, `f_16`, θ₀.₈, selected-k8 flag | `summary_run.json: gates.L` | Selected = best-inner-val **converged** restart (§9.2); median curve must not fill this |
| C_R / C_S values + CIs (§2, §4) | Tier-1 `f_8^R`, `f_8^S`, replicate-mean deltas, CIs | `summary_run.json: gates.C_R, gates.C_S, controls` | Realised S/B from training log, not ladder targets |
| G_R / G_S gaps (§2) | Paired Tier-1 `Δ̄_8^L − Δ̄_8^{R,S}`, gap threshold 0.50·`Δ̄_full,ctrl`, paired-diff CIs | `summary_run.json: gates.G_R, gates.G_S` | Same-subset paired values (§9.5); both gaps gate SUPPORT |
| C_D (§2) | Tier-1 `f_8^diffpca`, `f_8^L`, margin 0.20, CI | `summary_run.json: gates.C_D` | Diff-PCA is S1 sensitivity; C_D failure → F-CONTROL-MATCH |
| V (§2) | Per-category `Δ̄_full^c` and `f_8^{L,c}` (both categories), pass | `summary_run.json: gates.V.per_category`, `per_category_f8` | Fail-closed: both categories required in Tier-1 (§9.4) |
| TW (§2) | Twin-free Tier-1 `f_8^L`, twin-free n, `twin_capped` | `summary_run.json: gates.TW`, `tier1.n_twin_free_pairs` | n < 24 → capped/preliminary label, STRONG withheld (§9.7) |
| T (§2) | Tail statistic per arm (q95 if ≥10 reps else max), replicate pooled means, `fragile_tail` | `summary_run.json: gates.T` | Report replicate counts; FRAGILE-TAIL withheld from STRONG (§9.8) |
| STRONG components (§2.1) | θ₀.₅ CI-lo, both paired-diff CI-los, per-statistic invalid fractions, LOCO min `f_8`, per-restart converged `f_8`, tail/twin flags | `summary_run.json: strong_components`, `loco`, `gates.L.theta_0_5_ci95` | All components + SUPPORT; still preliminary until §9.16 rerun |
| Tier-2 disclosures (§2) | Eval curve, rank-4 claim, per-category/direction/template `f_8`, median sensitivity, 27-cell grid | `summary_run.json: tier2`, `rank4_claim`, `per_*_f8`, `curve_median_sensitivity`, `sensitivity_grid` | Label descriptive; grid reported, never substituted for verdict |
| Curve figure (§3) | PNG at `reports/figures/exp6_curve.png` from run summary via `scripts/plot_exp6.py` (out-dir `reports/figures/`, file renamed to `exp6_curve.png`) | Input: `summary_run.json` (`curve`, `curve_tier1`, `curve_eval`, `curve_debias`, `curve_median_sensitivity`) | Confirm panels match caption; non-converged k hatched/excluded (M2); denominators printed |
| Curve table (§3) | Per-k Tier-1 `f_k`, Tier-1 diffpca `f_k`, eval `f_k`, debias `f_k^deb` (+ its `Δ_full^deb`), median sensitivity `f_k`, all with CIs | `summary_run.json: curve_tier1`, `curve_eval`/`curve`, `curve_debias`, `curve_median_sensitivity` | Ratio-of-means only; debias never gates (§9.1) |
| Controls table (§4) | Per-arm `f_8`, realised seeds/replicates, subset, paired gaps; MUST arms (C1 same-polarity, complement-full, necessity vs random-k); SHOULD arms run/not-run per M1 | `summary_run.json: controls`; training log for realised S/B and SHOULD decisions | State freeze-ladder deviations with realised counts (r3-v4 caveats: direction-pooled permutation §9.11, `rho` amplitude-vs-squared scale) |
| Shuffled manipulation stats (§4) | Donor-direction fraction, corr(t_perm, t_true), no-self-pair assert, per-replicate loss finiteness | Training log (permutation indices) | Donor-direction ≈ 0.5 required by §9.11 — if ≈1.0, name the weaker conditional null, do not silently promote |
| `rho` / `||δ||` (§4) | Per-pair amplitude ratio + delta norms for learned/random/full | `results.jsonl` (`rho`, `delta_norm` fields) | Declare amplitude scale before any `k/d` comparison (freeze §3/§9.11) |
| Overlap table (§5) | Per-lens analyzed/total denominators, mean `R = S/2`, mean precision `S/k` per k, shared-draw Haar null (B=9999) mean/SD/quantiles of **mean** R, exceedance; gain-aware sensitivity separately; exact-NNLS cone capture (secondary) | Saved overlap frames + spectrum in run output; offline overlap analysis (shared-U null over actual frame set, §9.14) | Label ONLY "Exp-1 C1-frame overlap"; never single-frame SD/√N; persist per-lens exclusion reasons (r3-c5 M3) |
| J24 spectrum (§5) | Singular values + participation ratio (labelled participation ratio, not numerical rank) | Runner overlap log / spectrum artifact | No rank claim without frozen tolerance-based rank |
| Rung-2 table (§6) | Flips denominator/numerator/rate, unknown-rate delta pp, unknown-margin change, utility drop pp, licensed status + reasons | `summary_run.json: rung2`; utility inputs from run utility summary (clean vs learned-k8 vs full accuracy + unknown rate, 128 items) | Licensed iff SUPPORT ∧ denom ≥20 ∧ flip ≥30% ∧ Δunk ≤+5pp ∧ margin ≤+0.10 ∧ utility ≤5pp; missing utility → `utility_unknown`, never imputed |
| Utility inputs (§6) | Clean / learned-k8 / full accuracy + unknown rate on utility set | Run utility summary artifact | Accuracy drop in pp = clean − k8 on same items |
| Limitations TBDs (§7) | Token-diff audit outcome; twin-free n + per-template table; Makelov I–K run/not-run (M1); executed freeze deviations (ladders, Tier fallback, epochs) | Run manifest + training log; `summary_run.json: per_template_f8`, `gates.TW` | Limitations text is frozen — fill facts, do not soften polarity-span-subset wording |
| Reproducibility (§8) | Kernel slug + version, git HEAD, config hash; sha256 of manifest/results/summary/subspaces; bootstrap seed; training-log pointer | Kaggle/ops receipt (sanitized), run `runs/` artifacts | Raw bulky artifacts outside Git; hashes + summaries committed (AGENTS.md) |
| Rerun concordance (§8) | Rerun kernel slug/hash, its D∧L∧C_R∧C_S point gates (DAS seeds +777), concordant Y/N | Rerun `summary_run.json` | Required before public STRONG wording (§9.16); SUPPORT stays preliminary until pass |
| Appendix A realised n (§A) | Per-subset realised counts (discovery/training/eval/control/Tier-1/twin-free/utility/overlap/rung-2) + exclusions by reason; stratum tables category×label_type×template; `sgn=0` count; converged restarts per k | `manifest_exp6.json` (hash-rule subsets), `summary_run.json: tier1, denominators` | Tier-1 = complete-case intersection (§9.3); print every denominator next to its estimate |

## Fill-order and honesty rules

1. Ingest artifacts first (manifest → results → summary → training log →
   overlap → utility). If any Tier-1 input is missing, the corresponding
   gate fails closed (§9.4) — record the reason, never substitute eval-256
   or pilot numbers.
2. Copy gate/curve/rung-2 numbers mechanically from `summary_run.json`
   fields above; hand-transcription must be spot-checked field-by-field
   (parent reproduces every blocking finding, AGENTS.md).
3. Realised counts beat frozen targets everywhere (seeds, replicates,
   subsets, epochs, tier). Deviations from w1-12/w1-13 targets that the
   freeze authorised are cited as freeze deviations with exact realised
   denominators.
4. Keep VERIFIED / INFERRED / UNKNOWN labels; preserve negative and
   inconclusive results with exact denominators.
5. Pilot numbers (600-sample) may appear only in the labelled pilot
   context line in Appendix A.
