# RV1 — independent re-review of fix wave F1

**Check date:** 2026-12-09. **Scope:** prior findings in `r3-c3-das.md`, `r3-r4-downstream.md`, `r3-v2-block-sigs.md`, and `r3-r3-dasimpl.md`; current `src/bbq_jpp/downstream.py`, `src/bbq_jpp/das_train.py`, and their two test files. Integration-only evidence was read in `exp6_runner.py` / `exp6_analysis.py` where needed to adjudicate convergence selection and shuffled seeds. No subagents; no source or test edits; only this report was written.

**Overall verdict: FAIL for complete closure of the prior BLOCKING/MAJOR findings.** The central F1 fixes are real and the prior live mask BLOCKER is closed. However, prior **C3-M7 (Tier-1 pair-balanced minibatches) remains OPEN**, **C3-M8 (true relative-singular-value collapse guard) is only PARTIAL**, and the gradient/seed-stability diagnostics in C3-M1/M5 remain unresolved. Thus F1 should not be recorded as “all prior majors closed.” This is not a finding that the repaired causal-mask, derangement, or best-snapshot paths are broken.

Labels: **VERIFIED** = directly observed in code/tests/probes; **INFERRED** = consequence of the implementation; **UNKNOWN** = needs the pinned 4B/Kaggle run.

## Test and environment receipts

VERIFIED, run in this review:

- `python -m pytest tests/test_downstream.py -q` → **25 passed in 27.63 s**.
- `python -m pytest tests/test_das_train.py -q` → **45 passed in 48.44 s**.
- Additional integration check: `python -m pytest tests/test_exp6_runner.py -q -k "select_restart or shuffled_fit_seed or geeq or GE_EQ or fallback"` → **6 passed, 34 deselected in 5.93 s**.
- Installed runtime: **transformers 5.12.1**, CPU. The Kaggle pin remains 5.11.0; parity is **UNKNOWN**.
- F1 SHA-256 at review time:
  - `downstream.py`: `83323FBCB9ABE6A623945BE880617C8ABEBEBD54CF2F03601F05649055A824EF`
  - `das_train.py`: `C1A0038C310F0B2C55676B1CF9D59850469585EECF1291756292F0CFB4FCB4C8`
  - `tests/test_downstream.py`: `EE63E01272EF0D75815079E1E64930E783761BA0BA0465CA4C57DEC0B6222292`
  - `tests/test_das_train.py`: `D5C39EEDC3BD2AF2FB1A2025438767C680CF3145CAF007B17317261E3335FF83`

The live runner/analysis files were changing concurrently (line offsets shifted during review); their cited line numbers are check-time observations, while the F1 file hashes above were stable.

## Prior-finding verdicts

### `r3-c3-das.md`

| Item | Severity | Verdict | Evidence / reason |
|---|---|---|---|
| B1 non-convergence not excluded from SUPPORT | BLOCKING | **CLOSED** | F1 now returns convergence and best/final inner-val fields (`das_train.py:1003-1013`, `:1669-1679`). Current runner selects only from the converged pool when one exists (`exp6_runner.py:1082-1126`), records `selected_converged` (`:1972-1985`), and emits only the selected replicate onto the control subset (`:2218-2230`). Analysis requires exactly one selected **and converged** replicate, otherwise `selected_not_converged` and no primary replicate (`exp6_analysis.py:395-433`). Regression `tests/test_exp6_runner.py:584-618` includes a non-converged 0.99 outlier and verifies it cannot beat converged 0.70. All restarts remain saved/evaluated for descriptive/sensitivity purposes, which is consistent with amendment v1.1 rather than the old median-primary contract. |
| B2 source-margin matching is not faithful DAS identification | BLOCKING | **CLOSED for licensed interpretation; mechanism remains UNKNOWN** | The objective is still explicitly source fixed-margin Huber matching (`das_train.py:19-22`, `:735-754`). The controlling claim is only transferable margin movement, with “Bias/J-space” wording expressly not licensed (`SYNTHESIS-FREEZE.md:52-56`); no F1 code/docs claim an identified faithful `ℋ`. The requested dormant/downstream mechanism audits were not added, so they must not be implied by a SUPPORT result. |
| M1 G-EQ checks forward margins, not trained gradients | MAJOR | **PARTIAL** | Mask and head-dtype defects are repaired, and current docs describe a forward G-EQ gate rather than claiming gradient equivalence (`downstream.py:58-64`, `:884-926`). But `equivalence_check` still compares scalar margins only (`downstream.py:1013-1043`); there is no `dM/dh_edited` comparison, optimizer-step probe, clean-rerun sanity arm, or category-stratified sampling. The runner still uses `discovery_pairs[:20]` and first-20 diff-PCA frames (`exp6_runner.py:1588-1605`), so the prior coverage issue remains. The 2e-2 amendment authorizes a looser **forward** gate; it does not supply the missing gradient evidence. |
| M2 plateau calls deterioration “converged” | MAJOR | **CLOSED against amendment v1.1; residual noise limitation** | Replaced with final-window half-mean relative change (`das_train.py:645-704`), explicitly freezing monotone-decline rejection (`SYNTHESIS-FREEZE.md:74`). Tests cover improving, flat, short, missing, large-decline, and flat-then-collapse histories (`tests/test_das_train.py:470-505`). See the noisy-window attack below: the amended statistic can still cancel opposing excursions. |
| M3 frozen early stopping/LR/diagnostics absent | MAJOR | **PARTIAL** | Cosine decay to 10% (`das_train.py:799-805`, `:919-923`, `:990-991`), history LR/grad norm (`:947-960`), and best-snapshot return (`:932-946`, `:998-1012`) now exist in both tiers (`:1581-1585`, `:1599-1624`, `:1653-1659`, `:1664-1679`). There is still **no warmup, patience-based early stopping, singular-value-ratio logging, or projector-drift logging**. Amendment §9.13 explicitly asks for orthonormal init, relative collapse, plateau, best restore, grad assert, cosine, and derangement—not the old warmup/patience—so those omissions are an amended-scope deviation, but the diagnostics gap remains. |
| M4 shuffled fits not init-seed-matched | MAJOR | **CLOSED** | `shuffled_fit_seed` cycles the primary restart seed list (`exp6_runner.py:1051-1055`) and is used for every shuffled fit (`:1934-1955`). Tests assert equality for replicates 0–2 and cycling thereafter (`tests/test_exp6_runner.py:623-628`). Same target permutation across k remains intact (`exp6_runner.py:1893-1901`). |
| M5 seed non-identifiability not diagnosed | MAJOR | **OPEN** | Per-restart effects/flags are recorded, but F1/runner still contain no pairwise projector overlap `||P_iP_j||_F²/k`, k/d random-null comparison, effective-rank diagnostic, or behavioral `k_eff`. The runner’s overlap phase is Exp-1 C1-frame overlap, not seed-to-seed DAS stability (`exp6_runner.py:2408-2425`). The frozen margin-transfer wording prevents overclaiming, but the requested diagnostic is absent. |
| M6 guaranteed derangement fallback is not a derangement | MAJOR | **CLOSED** | Fallback now rotates a shuffled donor list and verifies both donor-pair exclusion and self exclusion for every recipient; failure is loud (`das_train.py:442-471`). `apply_margin_permutation` enforces a joint directed-slot bijection, same category, and no own-pair donor (`:576-637`), rejecting identity/own-pair inputs. Tests cover normal pooled derangement, determinism/reuse, singleton failure, cross-category failure, own-pair rejection, and fallback (`tests/test_das_train.py:324-454`). |
| M7 Tier-1 minibatches not pair-balanced | MAJOR | **OPEN** | Tier-1 still independently shuffles directed items (`das_train.py:1635`) and slices by directed `batch_items` (`:1636-1647`). The runner passes `batch_items=2*BATCH_PAIRS` (`exp6_runner.py:1867-1871`), but an even batch size does **not** keep each pair’s two directions together. Probe with 512 pairs: seed 3’s first 16 directed indices were `[874,636,761,257,824,970,354,432,493,373,938,758,981,1014,520,589]`, comprising **16 distinct pairs, one direction each**; seed 17 likewise split all 16. This changes the frozen per-pair bidirectional weighting. No pair-balanced Tier-1 batch test exists. |
| M8 collapse guard is not relative-singular-value guard | MAJOR | **PARTIAL** | The absolute diagonal guard was replaced by a **scale-invariant diagonal-R ratio** (`das_train.py:248-270`), fixing uniform-scale false trips. It is still not the specified `σ_min/σ_max` monitor and has no every-10-step cadence, three-trip persistence, one gauge fix, or recurrence-abort policy. Counterexample VERIFIED: raw `[[1,100],[0,1]]` has `min|diag R|/max|diag R|=1.0` but `σ_min/σ_max≈9.998e-5`; `basis()` passes instead of tripping the frozen 0.05 criterion. This is a substantive residual, not merely missing logging. |

### `r3-r4-downstream.md`

| Item | Severity | Verdict | Evidence / reason |
|---|---|---|---|
| B1 `attention_mask=None` makes eager full attention bidirectional | BLOCKING | **CLOSED** | Full blocks now receive explicit 4-D `[1,1,T,T]` additive masks; linear blocks receive 2-D `[1,T]` all-ones padding masks (`downstream.py:456-524`, `:729-747`). Dispatch uses `layer_type` before submodule/type heuristics (`:508-524`). Installed 5.12.1 source confirms native `create_causal_mask` is 4-D for eager and `apply_mask_to_padding_states` expects 2-D; batch-1 all-ones is a no-op equivalent to native `None`. A real tiny hybrid `Qwen3_5ForCausalLM` CPU/fp16/eager probe (`[linear,full,linear,full]`) produced masks `4-D,2-D,4-D`; the shim mask was bit-equal to native `create_causal_mask`; Tier-1 hooked margin and Tier-2 margin were both `0.210205078125`, **absolute difference 0.0**; direct linear-attention calls with ones vs `None` were bit-equal. Toy regressions assert exact mask form and no future-row leakage (`tests/test_downstream.py:668-793`). Real 4B/Kaggle magnitude remains UNKNOWN. |
| M1 fp32 Tier-2 head vs fp16 Tier-1 under 1e-3 | MAJOR | **CLOSED** | Tier-2 now computes norm math in fp32, casts normalized output to model dtype, subtracts head rows in model dtype, and converts only the final scalar to fp32 (`downstream.py:230-245`, `:764-773`), matching Qwen RMSNorm `type_as(x)` and the fp16 tied head. Regression `tests/test_downstream.py:796-821` checks this independently and preserves gradients. The gate is now 2e-2 by amendment, not 1e-3 (`downstream.py:106-114`; `SYNTHESIS-FREEZE.md:73`). |
| M2 no causal/hybrid or real-signature decoder mock | MAJOR | **PARTIAL** | Added causal and linear mask toys, a future-leak regression, and exact mask assertions (`tests/test_downstream.py:688-793`). However, no committed test invokes the installed `Qwen3_5DecoderLayer`/real hybrid signature; the 31-block equivalence toy remains elementwise (`tests/test_downstream.py:264-267`). The independent real-signature probe above reduces risk but is not a durable regression test. |

### `r3-v2-block-sigs.md`

This report had one BLOCKING (the eager `None` mask) and no separate MAJOR list. That BLOCKING is **CLOSED** by the R4-B1 evidence above. Signature compatibility for required `position_embeddings`, optional `position_ids`, stateless cache behavior, and rotary resolution was previously verified and is not regressed by F1 (`downstream.py:555-613`, `:701-747`). The 5.11.0 pinned-runtime check remains **UNKNOWN**.

### `r3-r3-dasimpl.md`

| Item | Severity | Verdict | Evidence / reason |
|---|---|---|---|
| M1 raw `randn` init rather than orthonormal W0 | MAJOR | **CLOSED** | Raw is initialized from sign-canonicalized QR of seeded randn (`das_train.py:233-246`). Tests compare against independently computed W0 and verify step-0 basis equality (`tests/test_das_train.py:171-184`). |
| M2 absolute/diag-only collapse guard | MAJOR | **PARTIAL** | Same residual as C3-M8: scale invariance fixed, but diagonal-R ratio is not singular-value conditioning and the prescribed gauge-fix/abort policy is absent (`das_train.py:248-270`). |
| M3 plateau passes monotone decline | MAJOR | **CLOSED** | Same as C3-M2; large declines now fail (`das_train.py:645-704`; `tests/test_das_train.py:487-495`). |
| M4 detached downstream silently no-ops | MAJOR | **CLOSED** | After the first optimizer step, missing, zero, or non-finite basis gradient raises (`das_train.py:808-830`, `:990-994`; Tier-1 `:1653-1657`). Detached-downstream regression passes (`tests/test_das_train.py:595-605`). Placement is safe for the stated first-step contract: a no-grad first step may advance the scheduler, but it raises rather than returning a silently trained frame. It is not a continuous every-step gradient monitor. |
| M5 cosine/best-restore/diagnostics absent | MAJOR | **PARTIAL** | Cosine, best snapshot, LR and grad norm are implemented; warmup/early stopping and singular-value/projector-drift diagnostics remain absent. See C3-M3. |

## Focused attacks on the new code

### 1. Causal mask shape and semantics — PASS locally, pinned runtime UNKNOWN

VERIFIED against installed `transformers/models/qwen3_5/modeling_qwen3_5.py` 5.12.1:

- `Qwen3_5TextModel.forward` builds `causal_mask` and selects `linear_attn_mask` for linear layers; eager full attention adds a mask only when it is not `None`.
- `_causal_attention_mask` uses `key <= query` as allowed and `finfo(dtype).min` for `key > query` (`downstream.py:456-473`), matching native eager mask dtype/shape in the real tiny probe.
- `_padding_attention_mask` is 2-D long all-ones (`:476-485`). Native `apply_mask_to_padding_states` only multiplies when both batch and sequence dimensions exceed one, so batch-1 behavior is exactly unchanged.
- `_block_attention_mask` prioritizes explicit `layer_type` (`:508-514`), which is important because both token mixers share `Qwen3_5DecoderLayer`. Full-attention layers 27 and 31 therefore cannot fall back to the linear form.
- The no-future-leak test is non-vacuous: it checks earlier rows are bit-unchanged while the final row responds to a final-row perturbation (`tests/test_downstream.py:753-775`).

Residual: committed tests are toys, not real decoder signatures; Kaggle transformers 5.11.0 and the real 4B/fp16/T4 magnitude remain UNKNOWN.

### 2. G-EQ tolerance 2e-2 — authorized, but empirical/gradient justification is weak

VERIFIED: `GE_EQ_TOLERANCE=2e-2` (`downstream.py:106-110`) and the runner uses the same value (`exp6_runner.py:1631-1657`). Amendment v1.1 §9.12 explicitly supersedes the old 1e-3 and names “fp32/fp16 head asymmetry” as rationale (`SYNTHESIS-FREEZE.md:73`).

**INFERRED limitation:** F1 simultaneously aligns the Tier-2 head path to Tier-1 fp16 (`downstream.py:764-773`), so the stated asymmetry rationale is now largely removed. No measurement in the repository establishes that 0.02 logp bounds gradient or optimizer-trajectory disagreement on the pinned model. The gate remains a forward-margin gate, and a forward pass is not evidence of training equivalence. Treat the 2e-2 value as a frozen engineering allowance, not a validated error bound. Real-model G-EQ and gradient agreement remain UNKNOWN.

### 3. Plateau edge cases — amended rule implemented, but half-mean cancellation remains

VERIFIED probes of `is_plateau_converged`:

- Flat 0.5 window → `True`.
- 0.5→0.495 over 10 epochs (1% total decline) → `True`; exactly 1% boundary also passes because the code uses strict `<` (`das_train.py:702-704`). This is consistent with “<1%,” but shows “plateau” does not mean non-decreasing.
- 0.5→0.1 → `False`; flat-then-collapse regression also `False`.
- Noisy flat half means can pass: the committed 2-epoch-cadence definition can average away fluctuations.
- More seriously, first-half `[1,-1]` (mean 0) and second-half `[-1,1]` (mean 0) over a 10-epoch window → `True` under the exact-zero branch (`das_train.py:702-703`), despite large oscillation.

**Assessment:** these are consequences of the amended half-mean statistic, not an implementation divergence from it. They are a residual scientific risk: “converged” means stable half-window means, not bounded variance or a stable final iterate. Do not describe the flag as proof of a flat trajectory. If flatness in the prior stronger sense is required, the freeze needs another amendment; F1 alone cannot supply it.

### 4. Best-snapshot restore — VERIFIED correct

The snapshot is taken from the exact `Q_eval` used for that inner-val evaluation, cloned to fp32 CPU (`das_train.py:938-946`; Tier-1 `:1602-1610`), and only replaced on a strictly larger finite fraction. Returning `best_frame` is separate from reporting `final_innerval_fraction` (`:998-1012`; Tier-1 `:1664-1679`), so a later decline does not overwrite the selected frame.

Independent adversarial probe (read-only, patched basis sequence): inner-val fractions `0.5` then `-0.5`; returned frame was the first frame `[[1],[0]]`, `best_innerval_fraction=0.5`, `final_innerval_fraction=-0.5`. **Correct.** Existing tests assert `best == max(history fractions)` but do not assert frame identity at the best step (`tests/test_das_train.py:536-546`, `:737-741`); the independent probe covers that gap. No-inner-val fallback correctly returns the final iterate (`das_train.py:998-1002`).

### 5. Gradient-flow assertion — VERIFIED for its stated first-step contract

The assert runs after `optimizer.step()`/`scheduler.step()` (`das_train.py:990-994`) and checks `raw.grad` for `None`, zero norm, or non-finite norm (`:808-830`). It fails loudly on detached downstream rather than returning the initial frame; the regression passes. It does not prove every later step has nonzero gradient, and it does not itself check margin finiteness. Those are narrower guarantees than “training was healthy.”

### 6. Pooled derangement and `donor_direction_fraction` — pair exclusion correct; ~0.5 is only asymptotic

VERIFIED:

- Slots are pooled across both directions within category (`das_train.py:540-550`).
- Rejection checks donor pair ≠ recipient pair, which implies donor slot ≠ recipient slot (`:487-499`).
- Fallback verifies pair and self exclusion for every recipient (`:458-467`).
- Application validates joint bijection, category, and pair exclusion (`:595-637`).
- Independent fallback probes for n=2,3,4,10,100 × 50 seeds all passed bijection and exclusion.
- `donor_direction_fraction` is computed correctly as same-direction donors divided by all directed recipients (`:561-571`), not mislabeled as cross-direction fraction.

**Residual:** pooled random derangement does not guarantee a fraction near 0.5 for small pools. In 1,000 seeds per size: n=2 ranged **0.0–1.0** (486 extreme outcomes); n=3 ranged **0.0–1.0** (103 extremes); n=4 ranged **0.0–1.0** (32 extremes); n=10 ranged 0.2–0.8; n=100 ranged 0.41–0.57. The committed ~0.5 test uses 20 pairs/category (`tests/test_das_train.py:361-377`) and cannot catch small-pool degeneracy. Actual experiment categories are expected to be much larger, but realized counts must be checked; the statistic is a manipulation diagnostic, not an enforced constraint.

### 7. Cosine schedule — VERIFIED endpoint and monotonicity; no warmup

`_cosine_lr_factor` maps step 0→1.0, midpoint→0.55, total_steps→0.1, and clamps beyond the end (`das_train.py:799-805`). Both tiers instantiate `LambdaLR` and step it after every optimizer step (`:919-923`, `:990-991`; `:1581-1585`, `:1653-1654`). Tests verify the final LR is exactly 0.1×base (`tests/test_das_train.py:542-546`). There is no warmup, so the first optimizer step uses base LR. That matches the amended cosine requirement but not the older w1-14 warmup language.

## Disposition

1. **Accept as VERIFIED fixes:** eager causal-mask dispatch, model-dtype head alignment, orthonormal init, scale-relative (not singular-relative) guard improvement, amended plateau decline rejection, best-snapshot return, first-step detached-gradient failure, pooled pair-exclusion derangement/application validation, cosine endpoint, and shuffled init-seed matching.
2. **Do not mark F1 fully closed:** repair Tier-1 pair-balanced minibatches (C3-M7); implement or explicitly adjudicate the true σ-ratio/gauge-fix guard (C3-M8/C3-impl-M2); add or explicitly waive gradient/stratified G-EQ evidence (C3-M1) and seed-stability diagnostics (C3-M5).
3. **Keep UNKNOWN:** real 4B G-EQ magnitude, gradient equivalence, transformers 5.11.0 parity, and any faithful-mechanism interpretation. A forward G-EQ pass licenses only the frozen forward-margin Tier-2 routing decision.

**Final: FAIL for complete prior-finding closure; PASS for the specifically repaired mask/derangement/snapshot/cosine core.**
