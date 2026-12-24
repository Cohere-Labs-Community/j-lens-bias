# Final audit lens 48 — SYNTHESIS-FREEZE (§9–15), DISPOSITION, LEDGER vs current code + run11

Check date: 2026-12-12. Repository HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`
(`docs(exp6): run10 analysis + kernel evidence archives`); tree clean except user files
`M reports/README.md`, `?? reports/03-external-comparison.md` (not touched).
Mode: read-only audit; no subagents; only this file written. Labels per AGENTS.md:
**VERIFIED** = read/executed this session; **INFERRED** = consequence of cited lines;
**UNKNOWN** = not re-run / not in artifacts inspected.

## Verdict up front

Freeze §9–§15 numeric core is implemented in current code and was realised as written
in run11 (claims 1–8). Two post-freeze implementation changes are **not recorded in
§11–§15 text** — soft-twin derangement matching (F17/F18) and the ratio-of-means
innerval fraction (F19) — both disclosed in `reports/06-minimal-subspace-curve.md`
(§1.2–1.3), neither affecting run11 gate arithmetic adversely (claim 3/8 notes).
**DISPOSITION.md is a stale snapshot, not a current gate**: its stated scope is
Freeze §§1–9 (`DISPOSITION.md:5`) and its “NOT push-ready” gate (`:19-22`) predates
§10–§15, RV6–RV8, F1b/F3c/F6–F19, all pushes, and run11. **LEDGER.md:108 (run11 line)
is accurate in every checked number**; its test-count chronology is superseded
(449 → 580 → 659 → current collect 721) and the `:37` arithmetic error persists.

## Ten spot-verified claims

| # | Claim (doc source) | Verdict | Evidence |
|---|---|---|---|
| 1 | Denominators: discovery 2,544 / held-out 590 / eval 256 / control 128 / utility 128; train per §13 = 192 (not §1–2’s 512); innerval pool 226; unusable 4 | **VERIFIED** | Run11 `summary_run.json:counts` = {discovery 2544, heldout 590, eval 256, control 128, train 192, innerval 226, utility 128, utility_all 1180, unusable 4}; manifest `expected_sizes` actual=requested 256/128/192/128. Analysis denominators: Tier-1 128 (Gender 57 + Race 71), twin-free 26, records 23,296. Matches report §1.1/App.A and Freeze §2 as amended by §11 (`SYNTHESIS-FREEZE.md:92`, 512→256) and §13 (`:105`, 256→192). Cite §13 for train_n, never §2 alone. |
| 2 | Run11 artifact hashes (report §8 truncated prefixes; LEDGER:108 kernel) | **VERIFIED** | Independently recomputed SHA-256 of `runs/7fc40255…/outputs/outputs/`: manifest_exp6 `2549aac2…4812`, results `c12134b2…c4e5`, subspaces `589e34f9…41e8a`, overlap_frames `2e0fb14e…455b`, summary_run `93ad1e71…f5aa`, training_log `d9566233…4449a`, utility `acaf3c24…440f5a` — all byte-identical to `summary_run.json:hashes` and to `reports/exp6-run11/summary.json:_collect_analyze.verification.checks` (all `sha256 == expected`, `run_status COMPLETE`). Aliases byte-identical: `manifest.json`==`manifest_exp6.json`, `units.jsonl`==`results.jsonl`. Report §8 prefixes (`2549aac2…`, `c12134b2…`, `589e34f9…`, `2e0fb14e…`) match. |
| 3 | Tier-1 gates on control-subset complete-case only; selected = converged restart, best innerval; both official categories required (§9.2–9.4:63-65) | **VERIFIED in code; realised in run11** | `exp6_analysis.py:204` `_REQUIRED_CATS`, `:443` selected_not_converged, `:958` `_tier1_complete_case`, `:1938-1944` subtype order. Run11 `selected_by_k`: k=2 rep1 converged, k=8 reps 0–1 converged, k=1/4/16 none converged → Tier-1 curve exists only k=2,8; `rank4_claim.complete_case=false`, claim false. **Doc gap (INFERRED)**: §9.2 says “best inner-val fraction” unspecified; F19 ratio-of-means definition (`reports/06…:56-58`, commit `cb18abc`) is not in Freeze text. |
| 4 | Run11 verdict FAILURE/F-CONTROL-MATCH, sole failing gate C_S (LEDGER:108; report §2) | **VERIFIED** | `reports/exp6-run11/summary.json`: `verdict=FAILURE`, `verdict_label/subtype=F-CONTROL-MATCH`, `failed_gates=["C_S"]`, gates pass = {D,L,C_R,G_R,G_S,C_D,V,TW,T}=True, C_S=False. Values (`gates.csv`): D 0.5199, L f8 1.1561, C_R 0.00535, **C_S 0.5541 > 0.30**, C_D 0.7186 ≤ 0.9561, V min 1.0489, TW 1.0545 (n=26). LEDGER:108 rounded values (0.554/1.156/0.520/0.005) all match; its duplicated “C_R” in pass list is harmless. |
| 5 | Budget amendments: restarts 3→2, train 256→192, epochs 25→fallback 15, M1 gate 5.5h→9.0h (§11:92-95, §13:104-107, §15:118) | **VERIFIED** | Code: `exp6_runner.py:253-257` FROZEN_KS/EPOCHS=25/TRAIN=192/RESTARTS=2, `:278` MAX_PROJECTED_HOURS=9.0, `:437-457` exact asserts; `config.exp6.json:15-25` carries ks/restarts2/train192/epochs25. Run11 `summary_run.m1`: epochs 15, steps_per_fit 360, restarts 2, train 192, `projected_hours_must=8.9279 ≤ max_hours 9.0` (≈4.3 min margin, as report §7 discloses), `execution_failure=false`. |
| 6 | G-EQ v1.4 (§12:99-100): forward tol 0.05 AND grad co-gate cos_min≥0.99, rel≤0.5 | **VERIFIED** | `downstream.py:193-194` GRAD_GATE constants, `:1837-1838` both required; `exp6_runner.py:1503-1578` `_m0_grad_gate`. Run11 `m0.geeq`: max_abs_margin_diff 0.021484 (k16) / 0.013672 (k1), tolerance 0.05, passed; `grad_equivalence`: cos_min 0.999981, rel_norm_diff_max 0.006372, passed; tier=tier2. Matches report §1.3/§8. |
| 7 | Rung-2 numeric gates (§9.10:71): flips denom ≥20, flip ≥30%, unknown Δ ≤+5pp, margin ≤+0.10, utility drop ≤5pp | **VERIFIED in code; run11 UNKNOWN** | `exp6_analysis.py:1867-1871` thresholds 20/5.0pp/5.0pp (+0.30/0.10 in gate logic). Run11 `summary.json:rung2`: flips_denominator 4, flip_rate 0.0, unknown_delta_pp 0.390625, unknown_margin_change −0.3517, utility_drop_pp **7.03125**, status `unknown`, licensed false, reasons include `flips_denominator_lt_20`, `utility_drop_gt_5pp`. Utility arms 127/128 clean vs 118/128 learned-k8 (`summary_run.utility_arms`). |
| 8 | Overlap fixes (§9.14:75): exact 2-atom NNLS cone; shared-draw Haar B=9999; “Exp-1 C1-frame overlap” only | **VERIFIED** | `overlap.py:425` `shared_haar_null`, `:947-957` `cone_capture_2atom` exact NNLS active-set enumeration. Run11 `overlap_summary.json`: label `Exp-1 C1-frame overlap`, B=9999, n=434/lens, J k8 recall 0.007013 vs null mean 0.003127, p=0.0001; JPP k8 0.004207, p=0.0013; cone J k8 0.001116 with `cone_rays_source=raw_atoms`; exclusions 156 unrepresentable, 0 mate mismatch; gain-aware `null_p=null, descriptive_only_not_computed`. Matches report §5. |
| 9 | Test counts “274 / 659+” (LEDGER:107 full suite 659 at `f0b591e`; superseded 449@Freeze§9:60, 580@LEDGER:98,113) | **274 VERIFIED (executed); 659+ VERIFIED as collect lower bound, pass-status of full current suite UNKNOWN** | This session, `PYTHONPATH=src python -m pytest <9 exp6 files: test_exp6_data, test_exp6_analysis, test_frame_interchange, test_diffpca, test_controls, test_overlap, test_overlap_analysis, test_plot_exp6, test_collect_analyze_exp6> -q` → **274 passed in 298.60s** (exact match). Full-suite `--collect-only -q` → **721 tests collected in 188.91s** (>659). LEDGER:107 “659 passed” is the `f0b591e` snapshot; commits after it (F13/F15/F17/F18/F19) added tests, so 659 is now a floor, not the current count. Full 721-pass execution was **not** re-run here (runner+integration alone = 79 tests/1293s per `final-43-testrunner.md:14-18`, cited as prior evidence, not re-executed). Note: without `PYTHONPATH=src` the package is not importable in system Python (pyproject `where=["src"]`, `pyproject.toml:24-25`) — earlier collect errors were env, not code. |
| 10 | DISPOSITION currency + §10 errata (rerun procedural; V-only→F-BORDERLINE; §9.16 +777) | **DISPOSITION STALE; §10 VERIFIED as stated** | DISPOSITION scope `DISPOSITION.md:5` = Freeze §§1–9 only; header gate `:19-22` “NOT push-ready, F1b in flight” is superseded by LEDGER:93-98 (RV6 PASS, RV8 conditional, F1b DONE 123, F3c DONE, 580@5a93f76), LEDGER:107 (659@f0b591e), LEDGER:108 (run11 complete FAILURE), and Freeze §10–§15 (`SYNTHESIS-FREEZE.md:81-118`). Specific DISPOSITION “open” items now closed in code/run11: F1b grad gate (claim 6), mate-equality+r_eff (claim 8: 0 mismatches), exact-ks freeze (claim 5), explicit `--required` collect + hash-verify (claim 2). §10: `exp6_analysis.py` grep `777|rerun|concordance` = 0 matches (procedural, as §10:85 states); subtype order `:1938-1944` = F-UNTESTABLE→F-CONTROL-MATCH→…; run11 FAILURE ⇒ rerun not triggered (`reports/06…:262-263`). |

## Stale / gap register (flagged, not silently corrected)

1. **DISPOSITION whole gate list (§§2,5; G1–G10)** — superseded per claim 10. Read only as a
   pre-F1b/pre-push snapshot. Its per-row evidence was accurate at its check date;
   several OPEN/IN-FLIGHT rows (20, 29, 30, 37–38, 46) are closed (claims 5, 6, 8).
2. **LEDGER:37 arithmetic** — “78 new tests verified total: 31+36+30+14+32+16+15=174”:
   sum is 174, “78” unexplained. Persists unchanged.
3. **LEDGER test totals** — 449 (pre-amendment), 580/17 subtests (`:98`, duplicated `:113`),
   659 (`:107`, at `f0b591e`) are successive snapshots. Current: 274-subset passed (claim 9),
   full collect 721. Quote none of 449/580/659 as the current suite pass count.
4. **LEDGER chronology** — run11 line (`:108`) sits before older run-saga notes (`:109-110`)
   and interleave with pre-amendment notes (`:111-117`); duplicated F3c/580 lines (`:98`,`:113`).
   Numbers checked still reconcile (claims 1, 4, 9); ordering is a readability hazard only.
5. **Freeze §9.11 permute text vs F17/F18 soft-twin matching** — §9.11 (`:72`) freezes pooled
   cross-direction pair-exclusion; current `das_train.py:691-745,1009-1055` implements
   two-phase soft-twin perfect matching (same-twin donors allowed only when forced),
   added after run8/run9 crashes (commits `a719aa6`, `6ae2a94`) and **absent from §11–§15**.
   Run11 realised `donor_twin_fraction=0.0` for all 5 shuffled replicates (`summary_run.shuffled`),
   so the hard constraint held on the train pool; disclosure lives in report §1.3, not the freeze.
6. **Freeze §9.2 innerval metric** — “best inner-val fraction-recovered” (`:63`) does not specify
   ratio-of-means; F19 (`cb18abc`, report §1.2) changed the metric after run10’s collapse.
   Code now uses `best_innerval_fraction` (run11 `selected_by_k`, claim 3). Freeze text lags code.
7. **§9.13 plateau wording** — “final-10-epoch relative improvement <1%” (`:74`) paraphrases the
   implemented half-mean window rule (`das_train.py:1195-1254`: `abs(mean_last−mean_first) < tol·abs(mean_first)`,
   abs load-bearing). Use the code/DISPOSITION-row-21 description, not the §9.13 paraphrase.
8. **§9.12 manifest-size wording** — “asserts subset sizes 256/128/512/128” (`:73`) is conditional
   in code (`actual == min(requested, available)`; 512 superseded by §11/§13 anyway). Run11
   realised exact sizes (claim 1), so no numeric impact.
9. **§14 innerval cadence / padded batching** — implemented (`das_train.py:1633,1703` every-4-epochs;
   `:62,1291` right-padded batch; run11 phase5 11790.01s matches LEDGER:108) but §14 text
   (`:110-115`) is the only freeze record; no gate/estimand change. VERIFIED, no action.

## Bottom line

Cite Freeze §9–§15 + current code + run11 artifacts for the verdict: **FAILURE
(F-CONTROL-MATCH), sole failing gate C_S f8=0.554>0.30**, Tier-1 n=128 complete-case,
rung-2 UNKNOWN (denominator 4), overlap near-null — all hash-verified (claims 1–8).
Cite test evidence as: 274-subset passed this session; full collect 721 (>659@f0b591e);
full-suite pass of 721 **UNKNOWN** (not re-run here).
Do **not** cite DISPOSITION’s gate list as current, LEDGER:37’s “78”, or 449/580/659 as
current counts. Freeze-text lags to fix in any erratum: soft-twin matching (gap 5),
F19 innerval metric (gap 6), plateau paraphrase (gap 7).
