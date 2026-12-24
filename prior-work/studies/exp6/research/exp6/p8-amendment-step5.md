# P8 — Critical consistency review of SYNTHESIS-FREEZE §9 amendment v1.1

Check date: 2026-12-09. Reviewer: Step 5 (read-only; no subagents; no source or freeze edits).
Scope: the whole of `research/exp6/SYNTHESIS-FREEZE.md` §9 and conflict checks against §§1–8; producer/consumer record-contract checks against the Wave-2 data/downstream/runner/analysis implementations and the available R3 reviews.

Evidence labels: **VERIFIED** = directly read in the cited file or reproduced by static data-flow inspection; **INFERRED** = consequence of the cited rules; **UNKNOWN** = requires the orchestrator's intent or a real run. No held-out result or model execution was used. Other workers were editing producer files during this review; runner line numbers below are the final verification snapshot, and function names are the stable locators.

## Bottom line

The amendment resolves the original estimand and subset defects, but it is not yet safe to hand to fix-workers as “the new freeze” without an erratum pass. The highest-risk issues are:

1. **VERIFIED producer/consumer schema break:** the current runner emits `converged=None` on ordinary records, while the current analyzer requires a bool on every record; `selected` and `twin` are never propagated by the runner's evaluation calls. As wired, the planned `results.jsonl` cannot be loaded by the amended analyzer.
2. **VERIFIED selection/audit gap:** the required artifact list omits the restart-selection table. `results.jsonl` flags can assert a selected restart but cannot establish that it maximized discovery-inner-val fraction or that the frame is the restored best snapshot.
3. **INFERRED estimand discontinuity:** §9.1 deliberately replaces §1's signed fixed-coordinate pair effect with an absolute source-following directed effect. The old notation `Δ`, `Δ̄_full`, “full transfer,” and §7 claim wording remain in places and can easily be implemented under the old algebra.
4. **INFERRED complete-case scope gap:** §9.3 defines the common intersection only at k=8, but `F-LARGE-K-ONLY`, the rank-4 claim, and STRONG's all-converged-restarts check also consume other k/restart cells.
5. **INFERRED subtype gap:** new V/TW failures have no licensed first-match subtype; the old F-BORDERLINE definition covers only `f8 ∈ [0.50,0.80)`.
6. **INFERRED TW/STRONG ambiguity:** “TW fully met,” twin-free denominator, and the exact twin population need one mechanical definition.
7. **INFERRED C_D ambiguity:** the `−0.20` is an absolute fraction of the common full-effect denominator, not a relative reduction and not a threshold to clamp at zero.
8. **INFERRED rerun ambiguity:** §9.16 does not say whether rerun concordance means four point gates or a fresh full SUPPORT, how its complete-case set is fixed, or how the extra kernel is budgeted.

Recommended adoption approach: adopt the exact readings below as a v1.1 erratum, then require the producer and analyzer tests to use the same field-level contract. Do not “fix” only the analyzer while leaving producer defaults and artifact collection unresolved.

---

## Numbered ambiguities and recommended exact readings

### 1. Scope of supersession is too narrow for actual conflicts

**VERIFIED.** §9's heading says it supersedes conflicting §1/§4/§7 text (`SYNTHESIS-FREEZE.md:58`), but §9.12 changes the G-EQ tolerance from §5's `1e-3` to `2e-2` (`:43` versus `:73`). §8 still lists “median-of-restarts estimand” and the old V rationale as live residuals (`:82`), and §4 still states the old support equation and eval/control split (`:31–40`).

**Two readings:** (a) §9 overrides only the three named sections, leaving §5's tolerance authoritative; (b) every explicit §9 numeric/algorithmic fix overrides any earlier conflicting text, while untouched earlier text survives.

**Recommended exact reading:** (b). Add: “§9 supersedes any conflicting text in §§1–8, including §5 and §8. Where §9 is silent, earlier text remains. §§1, 4, 5, 7, and 8 must be read through the v1.1 erratum.” Replace the stale §8 median/V residuals with the new selected-frame and `f8≥0.50` V residuals.

### 2. Primary estimand notation still invites the superseded algebra

**VERIFIED.** §1 defines `δ = c_edited − c_base` in fixed coordinates, oriented so full transfer is positive, and pair-averages both directions (`:8`). §9.1 instead freezes `delta_dir = sgn·(F_edited − F_clean(base))`, `sgn=sign(F_clean(source)−F_clean(base))` (`:62`). Under perfect transfer the old raw pair mean is zero, while the new pair mean is `|F_clean(nonneg)−F_clean(neg)|`. This is an intentional estimand change, not a sign-convention cleanup.

**Two readings:** workers may keep the old raw `δ` because §1 calls it PRIMARY, or implement §9.1 and accidentally mix raw full effects with absolute learned/control effects.

**Recommended exact reading:** §9.1 is the sole primary estimand. For every condition, including full, random, shuffled, and diff-PCA, compute the directed effect with that directed record's clean source/base sign; then average the two directions. `Δ̄_full` everywhere means the mean of these **absolute source-following full-interchange effects**. It is not the clean cross-member gap `G_p`, not the signed raw interchange change, and not the old §1 pair-fixed raw effect. Report `G_p = F_clean(nonneg)−F_clean(neg)` separately and never substitute it for `Δ_full`.

### 3. `sgn=0` and incomplete-direction exclusion units are unspecified

**VERIFIED.** §9.1 says `sgn=0` is “excluded+counted” (`:62`); §9.3 excludes pairs missing any Tier-1 cell (`:64`); §2 says denominators are printed everywhere (`:19`).

**Two readings:** drop only the zero-sign directed record and average the surviving direction, or drop the entire pair from the affected arm/gate population. Counting can also be per directed record, per pair-arm, or both.

**Recommended exact reading:** a pair-arm contributes only when **both directed effects are finite and have nonzero clean source/base gaps**. If either direction has `sgn=0`, exclude that whole pair-arm from every Tier-1 gate and count one excluded pair plus one excluded directed record. Do not average one direction or impute zero. Maintain separate exact counters for zero-sign directions, incomplete pair-directions, missing clean base/source, and each missing Tier-1 arm. Rung-2 has its own directed denominators and must not inherit Tier-1 pair exclusion silently.

### 4. Secondary `Δ^deb` direction convention and denominator need an explicit sign example

**VERIFIED.** §9.1 freezes coefficients `−1` for neg-base and `+1` for nonneg-base on `F` changes and requires a separate `Δfull^deb` (`:62`). It does not explicitly say whether `F_edited−F_clean(base)` is raw or source-sign-oriented, nor how to treat its own zero/invalid denominator in the reported curve.

**Two readings:** apply the coefficients to raw fixed-coordinate changes, or to the already source-oriented primary change.

**Recommended exact reading:** use **raw** fixed-coordinate changes: `delta_dir^deb = −1·(F_edited−F_clean(neg))` for neg-base and `+1·(F_edited−F_clean(nonneg))` for nonneg-base. Pair-average both directions. Report `f_k^deb = Δ̄_k^deb / Δ̄_full^deb` as a signed ratio of pooled means; if `Δ̄_full^deb=0`, report the ratio as undefined with its denominator, not zero or infinity. This curve never enters any gate.

### 5. Selected-frame selection metric is not tied to the new estimand

**VERIFIED.** §9.2 selects the converged restart with best “inner-val fraction-recovered” (`:63`). The earlier training definition is a **signed directional** fraction `(F_edited−F_base)/(F_source−F_base)` (`w1-14-das-feasibility.md:256–258`; `das_train.py:757–795`). Under the new absolute estimand, the aligned fraction is `sgn·(F_edited−F_base)/|F_source−F_base|`, i.e. the absolute value of the old directed fraction. Mean signed and mean absolute fractions can rank restarts differently.

**Two readings:** retain w1-14's signed selection metric, or align selection with §9.1's absolute source-following estimand.

**Recommended exact reading:** align it. For discovery-inner-val only, define the selection fraction per directed example as `sgn·(F_Q−F_clean(base))/|F_clean(source)−F_clean(base)|`; exclude zero-gap directions, average both directions within pair, then average pairs. Select the converged restart maximizing this statistic at its **restored best-inner-val snapshot**. Convergence remains a run-level property of the final-10-epoch history. Break exact ties by lowest replicate index. Record the exact statistic, best epoch, seed, convergence flag, and selected flag in a required restart table.

### 6. “Best snapshot” versus “converged run” is a two-clock definition

**VERIFIED.** §9.2 selects a converged restart; §9.13 requires plateau convergence and best-inner-val snapshot restoration (`:63,74`). A run can converge late while its best snapshot occurred earlier.

**Two readings:** require the restored snapshot itself to satisfy a final-10-epoch plateau, or label the whole restart converged and return its best snapshot.

**Recommended exact reading:** the second. `converged` describes the run's final-10-epoch history; `selected_frame` is that run's restored best-inner-val snapshot. Store both `best_epoch` and `final_epoch` so the distinction is auditable. A non-converged restart is ineligible even if its best fraction is highest.

### 7. Plateau wording and the implemented test disagree on small monotone declines

**VERIFIED.** §9.13 says “final-10-epoch relative improvement <1% (monotone decline ⇒ not converged)” (`:74`). `das_train.py:662–704` implements absolute relative change; a monotone decline smaller than 1% can therefore be marked converged.

**Two readings:** any monotone decline fails, or only a decline exceeding the 1% tolerance fails.

**Recommended exact reading:** the literal freeze wording. Let `a` and `b` be mean valid inner-val fractions in the first and second halves of the final 10 epochs. If `b<a`, not converged. Otherwise converged iff `b=a=0` or `(b−a)<0.01·|a|`, with at least one valid point in each half and a full 10-epoch span. Define the epoch cadence and inclusive endpoints in code. Do not use absolute change to re-admit a decline.

### 8. Primary frame selection and restart-median sensitivity population differ

**VERIFIED.** §9.2 excludes non-converged restarts from selection/eval-primary and demotes restart-median to sensitivity (`:63`). It does not say whether the sensitivity median includes non-converged restarts.

**Two readings:** median over all three restarts, or median over converged restarts only.

**Recommended exact reading:** the named restart-median sensitivity uses **converged restarts only**, with `n_converged` printed. An all-restart median may be reported under a distinct label, never as `curve_median_sensitivity`. Primary learned values at every k use the unique selected converged restart; random/shuffled remain replicate means.

### 9. Tier-1 complete-case scope does not cover every quantity called a gate or subtype

**VERIFIED.** §9.3 lists only clean/full/learned-selected/random/shuffled/diffpca at k=8 (`:64`). Yet `F-LARGE-K-ONLY` uses k=16 (`:79`), Tier-2 rank-4 uses k=4 (`:40`), and STRONG uses every converged k=8 restart (`:70`).

**Two readings:** compute non-k=8 quantities on their own available cases, or force one common intersection containing all of those cells too.

**Recommended exact reading:** define `T1` as the k=8 six-arm complete-case intersection for the primary SUPPORT gates. Use `T1` unchanged for STRONG's per-restart k=8 fractions; if any converged restart lacks a cell on `T1`, that STRONG extra fails. Compute `f16` and rank-4 on explicitly labelled secondary complete-case sets and report their n/exclusions; they may assign `F-LARGE-K-ONLY` or a secondary rank-4 result but may not alter `T1`. Eval-256 curves are descriptive available-case curves with per-cell n, unless a separately named complete-case curve is reported.

### 10. “ALL Tier-1 gates on control” conflicts with eval curve/rank-2 wording

**VERIFIED.** §4 originally computes D/L on eval-256 and controls on control-128 (`:31`); §9.3 moves all named Tier-1 gates to the control complete-case subset (`:64`). §9.10 deliberately keeps rung-2 on eval directed bases (`:71`). §7's licensed margin claim still says “transfers to template-held-out pairs” without naming the nested control estimand (`:53`).

**Two readings:** all answer-related quantities, including rung-2, move to control; or only the margin verdict moves and rung-2 remains eval.

**Recommended exact reading:** the second. `T1` (nested within the 128 control pairs, after complete-case exclusions) supplies D/L/C_R/C_S/G_R/G_S/C_D/V/T/TW and all primary denominators. Eval-256 is descriptive except rung-2, which uses eval directed bases exactly as §9.10 says. Amend §7's claim to: “on the frozen nested control subset (complete-case n=…; categories …), reaching ≥80% of full absolute source-following interchange; random/shuffled ≤30% and the additional amended gates passed.” Do not call the control estimate an eval-256 estimate.

### 11. Control records need an explicit clean/full join rule

**VERIFIED.** §9.3 requires a complete-case intersection across clean/full and control arms (`:64`), and §9.4 forbids subset fallback (`:65`). The current runner plan emits clean/full only with `subset="eval"` and the expensive arms with `subset="control"` (`exp6_runner.py:76–85,2013–2023,2042–2078`). The analyzer currently builds a global clean map without filtering subset (`exp6_analysis.py:437–440`).

**Two readings:** control clean/full records are mandatory, or control arms may join to eval-labelled clean/full for the same nested pair.

**Recommended exact reading:** require explicit **control-labelled clean and full records for every control pair**, plus control-labelled k=8 cells. Eval-labelled copies remain for descriptive/rung-2 use. Tier-1 computation must filter to `subset="control"` only; no eval-to-control imputation. Across-subset duplicate copies are allowed only when all shared numeric fields are identical; conflicting copies fail validation.

### 12. Current producer cannot satisfy the amended record schema

**VERIFIED — blocking contract defect.** The runner's `RECORD_FIELDS` includes `subset`, `selected`, `converged`, `selected_converged`, `twin`, and `rho_energy` (`exp6_runner.py:186–192`). But `record_from_scored` defaults `converged=None` and writes it unchanged (`:533,650`); `_emit_eval` never forwards `selected`, `converged`, or `twin` (`:1974–1998`), so all emitted learned records get `selected=False`, `converged=None`, `twin=False`. The analyzer requires `converged` and `selected` to be bools on every record (`exp6_analysis.py:170–192,274–275`). Static data flow therefore implies immediate schema rejection, and default `twin=False` would silently disable TW even if validation were relaxed.

**Recommended exact reading:** every emitted record has real bools, never null. Learned records repeat the run-level `converged` flag and the per-k global `selected` flag on both directions and all applicable subset copies. Non-learned records use `selected=False`, `converged=False`, `selected_converged=False`. `selected_converged == (selected and converged)` is redundant and must be validated, not trusted alone. `twin` comes from the F2 per-pair map, never a default. Exactly one selected converged replicate exists per k across the run. Missing flags are an analysis/producer error, not an untestable scientific result and never a reason to substitute values.

### 13. Restart selection is not auditable from the four required artifacts

**VERIFIED.** §9.12's required collection list is `manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt` (`:73`). The runner writes a separate `training_log.json` containing convergence, final fraction, and history (`exp6_runner.py:1867–1872,1915–1925`), but that file is not required. Frames in `subspaces.pt` carry no selection metadata. Results flags alone cannot prove maximal inner-val selection or best-snapshot restoration.

**Recommended exact reading:** add `training_log.json` to required artifacts, or embed a `restart_selection` table in `summary_run.json` with: condition, k, replicate, actual init seed, converged, best epoch, best inner-val selection fraction, final-epoch fraction, selected, frame SHA256, and permutation ID for shuffled fits. Analysis must cross-check this table against result flags and saved frame hashes. Without it, label selection provenance UNKNOWN and do not issue STRONG.

### 14. `F-LARGE-K-ONLY`, rank-4, and STRONG need selected/non-converged rules

**VERIFIED.** §5 says non-converged k-points are excluded from SUPPORT (`:45`); §9.2 excludes non-converged restarts and makes missing converged k=8 `F-UNTESTABLE` (`:63`). It does not explicitly extend the rule to shuffled control replicates or rank-4/k=16 diagnostics.

**Two readings:** evaluate every trained frame regardless of convergence, or exclude non-converged fits from every named learned/control quantity.

**Recommended exact reading:** primary learned k-points use only the selected converged restart. Shuffled control replicate means and tails use only converged shuffled fits; report excluded replicate IDs/counts, then apply the <10 max/fragile rule to the remaining count. Random and diff-PCA have no convergence flag. Rank-4 and k=16 are unavailable if their selected learned restart is missing/non-converged; they cannot rescue SUPPORT. No silent substitution of a non-converged frame.

### 15. C_D denominator and algebra should be frozen verbatim

**VERIFIED.** §9.6 states `f8^diffpca,ctrl ≤ f8^L,ctrl − 0.20` (`:67`). §9.3 supplies the common Tier-1 full denominator (`:64`).

**Two plausible misreadings:** require a 20% relative reduction from the learned fraction (`fD≤0.8·fL`), or clamp the allowable diff-PCA fraction at zero.

**Recommended exact reading:** neither. With `F=Δ̄_full,T1>0`, `L=Δ̄8^L,T1`, and `D8=Δ̄8^diffpca,T1`, C_D is exactly `D8/F ≤ L/F − 0.20`, equivalently `L−D8 ≥ 0.20·F`. The `0.20` is an absolute fraction of full effect. Do not clamp the threshold: when `L/F<0.20`, a negative diff-PCA fraction may be required. Because control failure precedes no-transfer, this can classify a very low-learned case as F-CONTROL-MATCH; that is the specified consequence, not a bug to hide. Missing/nonpositive pooled full makes C_D fail closed.

### 16. V threshold is changed, but old references remain

**VERIFIED.** §4 sets per-category `f8≥0.30` (`:36`); §9.4 raises it to `0.50` (`:65`); w1-11 and §8 still discuss the loose 0.30 veto.

**Recommended exact reading:** V passes iff the complete-case Tier-1 set contains both frozen categories, and for **each** category `Δ̄_full^c>0` and `Δ̄8^{L,c}/Δ̄_full^c≥0.50`. Pooled D cannot rescue a failed category. Use canonical Gender/Race identities (aliases may normalize to them); do not accept any arbitrary two categories as satisfying the frozen frame. Report category-specific full denominators and n.

### 17. TW population, denominator, and cap semantics need one definition

**VERIFIED.** §9.7 defines TW on the “twin-excluded control-subset” and caps SUPPORT when fewer than 24 twin-free control pairs exist (`:68`). §9.9 requires “TW fully met” for STRONG (`:70`). The text does not say whether the 24 count is before or after Tier-1 complete-case exclusion, nor whether the twin-free ratio uses the twin-free full mean or the all-control full mean. “Pair's question string” is also underspecified for a pair with two different mate questions.

**Recommended exact reading:**
- Twin iff **either mate's exact, unnormalized question string** appears among exact question strings of usable calibration-pair members. No trimming, case folding, or template matching.
- Let `T1_twinfree = {p∈T1 : not twin[p]}`; `n_twinfree=|T1_twinfree|`.
- If `n_twinfree≥24`, TW passes iff `Δ̄8^L,T1_twinfree / Δ̄_full,T1_twinfree ≥0.50`, using the twin-free full denominator and equal-category pooling over categories present. Failure blocks SUPPORT.
- If `n_twinfree<24`, TW is **capped**, not failed: it does not block SUPPORT, forces `strong=False`, and labels an otherwise successful verdict `SUPPORT-preliminary-twin`, regardless of the observed twin-free point.
- “TW fully met” means `n_twinfree≥24` and the TW point passes. If n≥24, SUPPORT already implies this; if n<24, STRONG is impossible.
- Missing/unknown twin status is a schema failure, never `twin=False`.

### 18. Tail statistic scope and replicate counting are ambiguous

**VERIFIED.** §9.8 says “<10 replicates for random or shuffled ⇒ use max” (`:69`). It does not specify whether the max substitution is per arm or global, nor whether configured, emitted, or valid paired replicates count.

**Recommended exact reading:** for each arm separately, form one pooled Tier-1 `Δ̄8` per replicate on the same `T1` pairs. A replicate counts only if it has finite values for every `T1` pair and is eligible under the convergence rule. If that arm has ≥10 valid replicates, use the linearly interpolated 95th percentile; otherwise use its maximum and set `FRAGILE-TAIL`. Overall fragile is true if either arm is fragile. Learned pooled k=8 must be strictly greater than both arm tail statistics. Configured B/S values are not denominators.

### 19. STRONG “all converged restarts” needs a fixed denominator and missing-cell rule

**VERIFIED.** §9.9 adds “all converged restarts' k=8 f (control subset) ≥0.50” (`:70`), while §9.3 defines the Tier-1 complete-case subset (`:64`).

**Two readings:** each restart gets its own available-case control mean/full denominator, or every restart is evaluated on the primary `T1` set.

**Recommended exact reading:** the second. For every globally converged primary learned restart r, compute `f_r = Δ̄8^{L,r}(T1)/Δ̄_full(T1)`. Require all such fractions to be defined and ≥0.50. A missing cell on `T1` fails this STRONG extra; it does not shrink the denominator for that restart. Non-converged restarts are excluded. If only the selected restart converged, this extra is evaluated on that one restart and reported as such.

### 20. STRONG's inherited statistic list should be enumerated

**VERIFIED.** §4 requires invalid-draw fraction ≤5% “per gated statistic” (`:38`); §9.9 adds extras but does not enumerate the list (`:70`). The current analyzer includes full, L ratio, θ0.8, θ0.5, C_R, C_S, C_D, and both paired gaps (`exp6_analysis.py:1937–1948`).

**Recommended exact reading:** freeze the list as: pooled full mean, pooled L8 fraction, θ0.8, θ0.5, C_R fraction, C_S fraction, C_D fraction, and the L−R/L−S paired gaps. V/T/TW are point gates without a primary CI requirement and do not add bootstrap statistics. Report n_valid/n_invalid for each. Rank-4 is a secondary family and does not enter primary STRONG. Any reported CI with >5% invalid draws prevents STRONG even if its point gate passes.

### 21. Failure subtype order leaves V/TW failures without a licensed definition

**VERIFIED.** §9 repeats the old first-match order (`:79`). §4 maps control failures to F-CONTROL-MATCH, but defines F-BORDERLINE only for `f8∈[0.50,0.80)` (`:39`). A case with D/L/controls/gaps/C_D/T passing and V or TW failing has no matching old subtype.

**Two readings:** assign F-BORDERLINE as a catch-all, or invent a new V/TW failure label.

**Recommended exact reading:** do not invent an unlicensed label. Extend F-BORDERLINE explicitly to mean “SUPPORT failed for a residual reason not assigned to an earlier subtype,” including V failure, active TW failure, and L in `[0.50,0.80)`. Preserve first-match order exactly: F-UNTESTABLE → F-CONTROL-MATCH (C_R/C_S/G_R/G_S/C_D/T) → F-LARGE-K-ONLY → F-NO-TRANSFER → F-BORDERLINE. Append the failed gate names, e.g. `F-BORDERLINE; failed gates: V`. Missing selected k=8, missing category, empty `T1`, or failed D is F-UNTESTABLE before all other subtypes.

### 22. Rung-2 flip denominator and unknown denominators are not the same population

**VERIFIED.** §9.10 defines the flip denominator as clean-committed directed eval bases, but describes unknown-rate delta and oriented unknown-margin change only as “eval directed” (`:71`). The current analyzer uses all paired eval directed records for the latter (`exp6_analysis.py:1373–1392`).

**Recommended exact reading:** keep three explicit denominators:
1. `N_flip`: selected converged learned k=8, α=1, eval directed records whose clean base is committed and whose clean base/source fixed margins exist. Numerator requires edited `committed=True`, nonzero edited/source margins with equal signs, and edited sign different from clean base sign.
2. `N_unknown_rate`: all selected learned k=8 eval directed records with both clean and edited committed flags. Unknown means `committed=False`; delta is `100·(mean_edited_unknown−mean_clean_unknown)` percentage points.
3. `N_unknown_margin`: all such eval directed records with clean and edited `margin_target_rel` and `logp_unknown`. For each, compute `(margin_target_rel−logp_unknown)_edited−(margin_target_rel−logp_unknown)_clean`; report the unweighted directed mean. “Oriented” means base-target-relative, not an extra source-sign multiplier.

Print all three denominators. Do not condition unknown metrics on the clean-committed flip denominator. No extra minimum-n threshold is authorized beyond the flip denominator's 20.

### 23. Rung-2 UNKNOWN precedence and utility field contract are unresolved

**VERIFIED.** §9.10 says rung-2 is licensed only with SUPPORT and all thresholds, and denominator <20 ⇒ UNKNOWN (`:71`). The analyzer currently returns `status="unknown"` whenever the flip denominator is <20, even when SUPPORT is false (`exp6_analysis.py:1441–1442`). Utility data are outside `results.jsonl`; the analyzer accepts many loosely typed utility-summary shapes (`:1204–1314`).

**Recommended exact reading:** first require margin SUPPORT. If SUPPORT is false, rung-2 is `not_licensed`/not applicable regardless of n. If SUPPORT is true and `N_flip<20`, status is `UNKNOWN`. If SUPPORT is true and `N_flip≥20`, every numeric criterion must pass; missing utility or missing paired unknown metrics fails closed as `not_licensed`, with the missing reason. Freeze one utility-summary schema containing, at minimum, the exact 128 item IDs/hash, clean and selected-k8 per-item correct/unknown flags, n, accuracies, unknown rates, and `accuracy_drop_pp=(clean_accuracy−k8_accuracy)·100`. “k8 ablation” means the selected learned k8 interchange arm, not the necessity ablation. Negative drop (improved utility) passes the ≤5pp criterion.

### 24. Shuffled seed matching is undefined when B exceeds three

**VERIFIED.** §3 freezes three primary restarts (`:22`); shuffled B can be 10, 5, or 3 (`:24`). §9.11 says shuffled init seeds equal primary restart seeds (`:72`), but only three primary seeds exist. The current runner uses `fit_seed(sample_seed,k,0)` for every shuffled replicate (`exp6_runner.py:1885–1889`), which does not match replicate r to restart r for r=1,2 and gives all B replicates the same init.

**Recommended exact reading:** define a cyclic map `shuffled_init_seed(k,r)=primary_init_seed(k,r mod 3)` for `r=0,…,B−1`; keep permutation π_r fixed across k and pair-excluding both recipient directions. Record the actual seed and permutation ID per fit. If identical-init replicates are intended instead, state that explicitly, but it is not “matched to primary restarts” for r≥1.

### 25. `rho_energy` is named but not mathematically frozen

**VERIFIED.** §3 defines amplitude `rho=||P_kΔh||/||Δh||` (`:25`); §9.11 says “rho records: amplitude + rho_energy” (`:72`) without defining the energy field. The runner assumes `rho_energy=rho**2` (`exp6_runner.py:478–511`).

**Recommended exact reading:** freeze `rho_energy = ||P_kΔh||²/||Δh||² = rho²`. Both exclude dose α and describe the actual edit vector used by that arm (including same-polarity donor or polarity-mean source where applicable). Clean is `(0,0)`, full is `(1,1)`, and zero `||Δh||` yields `(0,0)` with a zero-norm count. Validate `rho_energy==rho²` numerically for every non-clean record; do not accept an independently supplied inconsistent override. These are diagnostics, not verdict gates, and cannot be recomputed from margins alone.

### 26. Rerun concordance, seed scope, and budget are underspecified

**VERIFIED.** §9.16 requires one rerun after any SUPPORT, with DAS seeds +777, before public STRONG; concordance is only `D∧L∧C_R∧C_S` point gates (`:77`). §5's M1 budget projects capture/train/eval but no rerun contingency (`:44`). The text does not define the rerun's complete-case set, shuffled seed scope, or whether the other new gates must pass again.

**Recommended exact reading:** reserve the rerun in M1 planning or explicitly classify inability to run it as preliminary-only. “Any SUPPORT” includes twin-capped and point-gate preliminary SUPPORT. For the rerun, add 777 to primary **and shuffled DAS** init seeds; keep random-Haar seeds, diff-PCA, data split, subsets, and permutation π fixed. Require the rerun to achieve a fresh full amended SUPPORT on its own explicitly reported complete-case set, and additionally require D (including its CI), L, C_R, and C_S to pass. Do not issue STRONG unless the original run's STRONG extras pass and rerun concordance passes. Report both runs' n and exclusions; if the rerun's `T1` differs, disclose the symmetric difference and do not claim pair-identical concordance without a paired comparison on the intersection.

### 27. Required record/artifact contract should be stated in §9 itself

**VERIFIED.** §9 names several fields but does not provide a complete producer schema or validation rules. The current runner and analyzer already disagree about required bools and about which artifact proves selection (`exp6_runner.py:186–192,629–653`; `exp6_analysis.py:170–192`).

**Recommended exact reading:** add a schema table to the erratum with the following requirements:
- Identity: `pair_id, category, label_type, template, direction, base_key, source_key`.
- Cell identity: `condition, k, replicate, alpha, subset`; uniqueness is within subset. Across-subset copies must agree numerically.
- Margins/answers: `margin_fixed, margin_target_rel, logp_unknown, committed`.
- Geometry: `rho, rho_energy, delta_norm`.
- Run metadata: `selected, converged, selected_converged, twin`, all bool with the semantics in item12.
- Required selection table and utility summary as in items13 and23.
- Missing fields, null bools, unknown subset, duplicate cell, conflicting twin/metadata, multiple selected restarts, or selected non-converged restart are hard validation failures. Missing scientific cells are counted exclusions and may yield F-UNTESTABLE; they are not schema defaults.

---

## Gate-to-record computability cross-check

| Quantity | Minimum planned inputs | Computable from amended §9 alone? | Contract gap / required resolution |
|---|---|---|---|
| Primary directed/pair Δ | clean base/source `margin_fixed`, edited `margin_fixed`, direction | Yes | Use §9.1 for **all** arms; keep raw debias separate (items2–4). |
| `G_p` | both clean mate margins | Yes | Report only; never full denominator (item2). |
| Selected frame | per-k selected/converged flags | Partly | Flags assert selection; required restart table must prove best-inner-val and best snapshot (items5–6,13). |
| Tier-1 membership | explicit `subset`, six k=8 cells, twin | Partly | Need control-labelled clean/full and no cross-subset fallback (items9–12). |
| D/L/C_R/C_S/G_R/G_S | Tier-1 full/learned/random/shuffled pair deltas + template/category | Yes after membership fix | Random/shuffled collapse by eligible replicate mean (items9,14,18). |
| C_D | Tier-1 diffpca and learned k=8 + same full | Yes | Freeze algebra and do not clamp (item15). |
| V | Tier-1 category, full, learned k=8 | Yes | Both frozen categories; 0.50 threshold (item16). |
| TW | per-pair twin + Tier-1 cells | Yes after twin contract | Exact-string either-mate rule; twin-free denominator; cap semantics (item17). |
| T | per-replicate random/shuffled deltas on fixed T1 | Yes after replicate rule | Valid paired replicate count, per-arm max substitution (item18). |
| STRONG all-restarts | all converged restart k=8 records on T1 | Partly | Eval copies must carry all restart flags; control selected copies alone cannot identify non-selected converged restarts (items12,19). |
| STRONG CIs/invalid fractions | same-draw cluster bootstrap fields | Yes | Enumerate statistic list (item20). |
| Rung-2 flips/unknown | eval selected-k8 directed records, clean committed, target-relative and unknown margins | Yes | Three separate denominators; exact flip definition (items22–23). |
| Rung-2 utility | external utility summary | **No, not from `results.jsonl`** | Require typed utility summary with 128-item identity and per-arm outcomes (item23). |
| `rho_energy` | emitted geometry fields | **No, not from margins** | Emit at evaluation; define as rho² (item25). |
| Rerun concordance | second run's full outputs + original | Partly | Full SUPPORT plus four-gate concordance; seed and budget scope (item26). |

## Producer-side evidence that should be treated as blocking until fixed

These are contract observations, not a request to redesign the experiment:

- **VERIFIED:** `exp6_runner.py:650` can emit `converged=None`; `exp6_analysis.py:274` rejects it.
- **VERIFIED:** `exp6_runner.py:1974–1998` does not pass `selected`, `converged`, or `twin` into `evaluate_and_record`; defaults at `:532–535` therefore erase the amended semantics.
- **VERIFIED:** `exp6_runner.py:1932,1956–1961,2093–2126` hard-codes replicate 0 as the learned k=8 frame for complement/necessity/dose arms rather than the selected converged restart.
- **VERIFIED:** `exp6_runner.py:1885–1889` gives all shuffled replicates the primary replicate-0 init seed, not a defined match to each primary restart.
- **VERIFIED:** `exp6_runner.py:1967–1972` flushes but does not `fsync`, despite §9.12's explicit per-flush fsync requirement (`SYNTHESIS-FREEZE.md:73`).
- **VERIFIED:** `exp6_runner.py:1898–1913` saves subspaces as fp16, while §9.14 requires frames saved fp32 (`SYNTHESIS-FREEZE.md:75`).
- **VERIFIED:** the four required artifacts at `exp6_runner.py:196–199` omit `training_log.json`, so selection provenance is not guaranteed to be collected.

## Recommended minimal erratum block

The orchestrator can resolve most implementation ambiguity by adding the following condensed text to §9:

> **v1.1 erratum (controlling).** Section 9 overrides every conflicting earlier section. All primary effects, including full, use the absolute source-following directed formula in §9.1; `G_p` and signed `Δ^deb` are separate descriptors. Define `T1` as the nested control complete-case intersection of clean, full, selected learned k8, random k8, shuffled k8, and diff-PCA k8; every primary denominator uses `T1`. Control clean/full records must themselves carry `subset="control"`. Selected learned restarts maximize the absolute source-following inner-val fraction at the restored best snapshot among plateau-converged runs; ties use lowest replicate. C_D is `fD ≤ fL−0.20` on the common `T1` full denominator, without clamping. V requires both frozen categories at `f8≥0.50`. TW uses exact either-mate question recurrence, the twin-free `T1` full denominator, and the <24 cap exactly as §9.7; capped TW blocks STRONG but not SUPPORT. Residual V/TW failures are F-BORDERLINE with failed gates named. STRONG's all-converged-restart fractions use the same `T1` denominator for every restart. Rung-2 uses eval directed records with separate flip, unknown-rate, and unknown-margin denominators. Every record carries explicit bool subset/selection/convergence/twin metadata; the restart-selection table and utility summary are required artifacts. Rerun STRONG requires a fresh full amended SUPPORT plus D/L/C_R/C_S concordance.

## Final review status

**CHANGES REQUESTED before treating amendment v1.1 as an implementation-complete freeze.** The scientific direction of the amendment is coherent, and the intended primary estimand, control denominator, V threshold, C_D margin, TW cap, subtype precedence, and rung-2 population can each be given a precise reading. Those readings should be adopted explicitly because at least twelve items above admit two reasonable implementations, and the current producer/consumer contract has verified schema and provenance breaks. No source files or freeze text were modified.
