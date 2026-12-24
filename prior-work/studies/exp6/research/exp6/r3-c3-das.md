# R3-C3 — Critical review: DAS validity

Check date: 2026-12-09. Scope: `SYNTHESIS-FREEZE.md` §3–5, `w1-02-illusory.md` M1–M10 / safeguards A–H, `w1-14-das-feasibility.md`, `src/bbq_jpp/das_train.py`, `downstream.py`, and `frame_interchange.py`; integration points in `exp6_runner.py`, `exp6_data.py`, and `exp6_analysis.py` were inspected where needed. No source files were modified and no subagents were used.

Labels: **VERIFIED** = directly established from cited code; **INFERRED** = consequence of the implemented design; **UNKNOWN** = requires the pinned-model M0 run.

## Verdict

**BLOCKING for the current implementation's SUPPORT path.** The M2 convergence flag is computed but never enforced: non-converged restarts remain in `subspaces.pt`, are evaluated, and enter the restart median. This directly violates `SYNTHESIS-FREEZE.md:45`. Separately, the trained object is behaviorally source-margin-matching, not an identified faithful DAS representation `ℋ`; with 40,824 Stiefel dof at k=16 versus only 1,024 directed scalar targets at the frozen 512-pair cap, source/control-handle solutions are a real non-identifiability path. The frozen wording may support only a *transferable interchange lever*, never “the natural bias subspace” or a faithful `ℋ` mechanism.

**VERIFIED negative result:** I found no direct path in the inspected training code that copies source sequence rows or leaks source information through the edit-site complement. I also found no held-out early stopping or held-out restart selection. The blocking problems are convergence enforcement, objective non-identifiability, and incomplete equivalence/control diagnostics—not a demonstrated source-row copy bug.

## BLOCKING

### B1. M2 non-convergence is logged but not excluded from SUPPORT

**VERIFIED.** `train_das` returns a per-run `converged` flag (`das_train.py:757-765`), as does Tier-1 (`das_train.py:1386-1394`). The runner records that flag (`exp6_runner.py:1466-1475`, `:1495-1500`) but then saves every learned frame without filtering (`exp6_runner.py:1502-1518`). Held-out evaluation iterates over every stored restart (`exp6_runner.py:1628-1638`). Analysis takes the median over all learned replicates present in the results (`exp6_analysis.py:391-396`); its input schema has no convergence field.

This violates `SYNTHESIS-FREEZE.md:45`: “non-converged k-points hatched, excluded from SUPPORT.” A k-point with zero converged runs can still supply the primary `f_8`/`f_16` values and pass L. The same issue lets a non-converged outlier enter the three-restart median.

**Required fix:** propagate `(condition,k,replicate,converged)` into the evaluation/analysis contract; exclude non-converged learned replicates before the median; exclude a k-point from SUPPORT unless its pre-registered convergence requirement is met. Add a regression test in which one learned restart is non-converged and verify it cannot affect the verdict.

### B2. Source-margin matching is not identification of a faithful DAS `ℋ`

**VERIFIED design; INFERRED validity consequence.** Both directions optimize only `Huber(M_edited - M_source)` (`das_train.py:561-580`, `:186-205` of `w1-14-das-feasibility.md`). There is no objective term or constraint requiring the edited subspace to carry the natural content variable, preserve clean-base behaviour, remain on-manifold, or prevent downstream re-derivation. Seven frozen blocks still see all untouched base context (`downstream.py:553-609`), exactly the re-derivation route described in `w1-14-das-feasibility.md:385-399`.

At the frozen cap, supervision is 512 pairs × 2 directions = **1,024 scalar targets**. Stiefel dof are:

| k | dof `dk - k(k+1)/2` | dof per directed target |
|---|---:|---:|
| 1 | 2,559 | 2.50 |
| 2 | 5,117 | 5.00 |
| 4 | 10,230 | 9.99 |
| 8 | 20,444 | 19.96 |
| 16 | 40,824 | 39.87 |

These are the dimensions stated in `w1-02-illusory.md:20-28` and `w1-14-das-feasibility.md:117-118`, recomputed at the amended 512-pair training cap rather than the obsolete 162-pair pilot denominator. **INFERRED:** the optimizer can use pair-specific source fingerprints plus base context to reproduce source margins through arbitrary downstream-sensitive handles; held-out transfer and shuffled refits reduce but do not eliminate this M2/M3 ambiguity. Shuffled *train* loss is logged, but shuffled *train fraction-recovered* is not, so the required M5 diagnostic that a shuffle can fit its own training budget is incomplete.

**Required interpretation/fix:** retain the frozen margin-transfer estimand, but explicitly label the fitted object “a source-margin-matching interchange frame.” Do not call it faithful DAS `ℋ`. Before any mechanism wording, require the dormant/downstream audits I–K and report inner-val complement re-derivation, train-vs-held-out gaps, and per-seed subspace stability. If “faithful DAS” is a hard requirement rather than wording only, this objective is **BLOCKING** without an additional identification argument or mechanism audit.

## MAJOR

### M1. Tier-2 G-EQ validates forward margins only, not the gradients being trained

**VERIFIED.** `equivalence_check` compares only the final scalar edited margins (`downstream.py:829-847`). Tier-2 applies final RMSNorm and the two head rows in fp32 (`downstream.py:606-608`), whereas Tier-1 trains through the full FP16 model (`runner.py:96-117`; `das_train.py:1173-1184`). A forward difference ≤1e-3 logp does not establish equal gradients, optimizer trajectories, or equality at learned-frame off-manifold edits.

The runner also constructs G-EQ frames from diff-PCA on the first 20 pairs (`exp6_runner.py:1159`, `:1183-1185`), not random or learned-like frames. Because discovery pairs are sorted by category/template/pair id (`exp6_data.py:377-380`), `discovery_pairs[:20]` is not category-stratified and can be entirely one category. **UNKNOWN:** whether the pinned Qwen model passes the margin gate; **INFERRED:** even a pass is weak evidence for training equivalence.

**Required fix:** add calibration-only gradient probes (same edited row, compare `dM/dh_edited` and ideally one optimizer step), a clean Tier-2 rerun sanity check, and category-stratified G-EQ coverage at k=1,16. Until then, describe Tier-2 as forward-margin-equivalent, not training-equivalent. The Tier-1 routing itself is correct: failure selects Tier-1 (`exp6_runner.py:1218-1229`) and `_fit` never mixes tiers (`exp6_runner.py:1449-1464`).

### M2. The M2 plateau predicate calls deterioration “converged”

**VERIFIED.** `is_plateau_converged` returns true when `window_max - baseline <= tol` (`das_train.py:520-530`). A collapse from 0.80 to 0.10 during the final window therefore returns `True`; there is no requirement that the final value remain near the window maximum or that the curve be non-decreasing. The metric also drops directed examples whose full margin gap is ≤1e-12 (`das_train.py:604-619`; Tier-1 `:1208-1212`), making the convergence denominator behavior-dependent and undisclosed.

**Required fix:** require stability in both directions (e.g. bounded final-window range and final value close to the window maximum), report the exact number of omitted zero/near-zero-gap directions, and add a deterioration regression test.

### M3. Frozen early stopping, LR schedule, and optimizer diagnostics are not implemented

**VERIFIED.** The specified schedule is AdamW with warmup and cosine decay, inner-val evaluation every two epochs, patience eight, and best-`W` restore (`w1-14-das-feasibility.md:246-263`). The implementation uses constant-lr AdamW (`das_train.py:701-703`; Tier-1 `:1328-1330`) and always runs the full fixed step budget (`das_train.py:731-759`; Tier-1 `:1361-1388`). It never restores the best inner-val frame and never stops early. It also does not log the required gradient norm, singular-value ratio, or subspace drift.

This is not held-out leakage—inner-val is correctly calibration-only—but it changes the pre-registered learner and makes M2 measure a different optimization process. Returning the final rather than best inner-val frame can discard a valid solution.

**Required fix:** implement the frozen warmup/cosine/patience/best-restore behaviour, or amend the freeze before scoring and rerun all affected fits. Log grad norm, relative singular values, and projector drift.

### M4. Shuffled fits are not init-seed-matched to the primary restarts

**VERIFIED.** The freeze requires shuffled init seeds matched to primary restarts (`SYNTHESIS-FREEZE.md:24`). The runner uses `fit_seed(sample_seed,k,0)` for *every* shuffled replicate (`exp6_runner.py:1489-1494`). Thus B=10/5 controls reuse primary restart 0's initialization while primary SUPPORT uses the median of restarts 0,1,2. The shuffled null has a different and narrower initialization distribution.

**Required fix:** pre-register an explicit matched mapping (for example cycle through the three primary init seeds, with the mapping committed) and use it for every shuffled replicate. Preserve the same target permutation across k, which the current code does correctly (`exp6_runner.py:1481-1494`).

### M5. Seed non-identifiability is not diagnosed

**VERIFIED.** Three restarts and per-replicate held-out records are produced (`exp6_runner.py:1466-1475`, `:1628-1638`), but no pairwise projector overlap `||P_i P_j||_F²/k`, random-null comparison, effective rank, or leave-one-out dimension diagnostic is computed. These are demanded by `w1-02-illusory.md:79-83` and `w1-14-das-feasibility.md:375-383`.

**INFERRED:** a median of per-pair effects can be high even when the three frames are functionally different or orthogonal; the median is an estimand, not evidence that one stable frame exists. This does not invalidate the frozen point estimand, but it blocks any “the subspace” interpretation.

**Required fix:** report per-k seed-pair projector overlap against k/d, per-seed effects, and behavioral `k_eff`; downgrade wording to “a lever exists” when seed solutions do not align.

### M6. The guaranteed derangement fallback is not a derangement

**VERIFIED.** After 1,000 rejected random permutations, `_derangement_indices` maps recipient `i` to `shuffled[(i+1)%n]` (`das_train.py:384-391`). A cyclic shift of the *recipient index* is not a cyclic shift of the donor permutation and can retain fixed points. Counterexample: n=3, `shuffled=[1,0,2]` produces donor map `[0,2,1]`; recipient 0 keeps its own target. The comment claiming a guarantee is false.

The normal path is protected by rejection sampling, so exploitation is improbable, but the fallback violates the pair-exclusion contract. Additionally, `apply_margin_permutation` validates permutation/category only (`das_train.py:453-466`); it accepts identity or fixed points if called directly.

**Required fix:** use a guaranteed construction such as `donor[i] = group[(i+1)%n]` after a random group rotation, and make `apply_margin_permutation` reject every `donor[i] == i`.

### M7. Tier-1 fallback does not preserve pair-balanced bidirectional minibatches

**VERIFIED.** Tier-2 shuffles and batches whole pairs, then computes both directions for each pair (`das_train.py:732-746`). Tier-1 shuffles directed items independently (`das_train.py:1362-1374`), and the runner passes 16 directed items per step (`exp6_runner.py:1455-1458`). A Tier-1 batch can contain both directions of some pairs and only one direction of others, changing per-pair weighting and the realized batch composition relative to the frozen “8 pairs = 16 interchange forwards” design (`w1-14-das-feasibility.md:246-253`).

**Required fix:** construct Tier-1 minibatches as whole pairs and emit their two directed items together, using the same pair-order generator policy as Tier-2.

### M8. Collapse guard is not the frozen relative-conditioning guard

**VERIFIED.** The implementation checks `min|diag(R)| < 1e-6` on every basis call (`das_train.py:212-227`). The frozen guard is a relative singular-value check (`sigma_min < 0.05*sigma_max`) every 10 steps, sustained three checks, followed by one gauge fix and then failure on recurrence (`w1-14-das-feasibility.md:147-154`). An absolute diagonal threshold can miss ill-conditioned raw parameters with large scale and can abort a perfectly valid projector after uniform raw-parameter shrinkage.

**Required fix:** implement the relative singular-value monitor and prescribed gauge-fix/abort policy; log the condition ratio. Keep an orthonormality/finite-value fail-closed check as a separate guard.

## MINOR

### m1. CapturedPair does not verify that cached H24 and final vectors come from the same capture

**VERIFIED.** `CapturedPair` validates widths but never checks `h24_full_neg[-1] == final_neg` after the storage cast, nor the nonneg analogue (`das_train.py:346-354`). The current runner assembles them from the same capture (`exp6_runner.py:1412-1425`), so this is not an observed leak. It is nevertheless a source-association footgun: mismatched inputs could train an edit whose base context and base/source final vectors come from different forwards.

**Fix:** assert last-row equality after fp16 conversion at construction and include capture hashes/ids in the record.

### m2. Training does not fail closed on detached/non-finite downstream outputs or absent gradients

**VERIFIED.** `_downstream_margin` checks only tensor/scalar shape (`das_train.py:538-549`). The training loop conditionally calls backward only when the loss requires grad (`das_train.py:747-750`). A mistakenly detached downstream could therefore perform no-op optimizer steps and return the initial frame rather than raising. Non-finite margins are not explicitly rejected there.

**Fix:** require finite scalar margins and a finite nonzero basis gradient each step; fail loudly if autograd is disconnected.

### m3. Tier-1 retains eval-style `.tolist()` diagnostics in the training hot path

**VERIFIED.** `_Tier1TrainHook` calls `_record` for every directed item (`das_train.py:1079`), and `_record` performs `.tolist()` conversions (`editing.py:297-304`). This contradicts the explicit trainable-hook requirement to drop per-step records (`w1-14-das-feasibility.md:48-53`). M1 measures the real rate, so this is primarily a performance/timing issue, not a validity leak.

## Safeguard audit and cheat-path conclusions

| Requested attack | Conclusion | Evidence |
|---|---|---|
| Source rows copied | **No direct path found.** Tier-2 clones base H24 and replaces only the final row; source contributes only through `final_*` coordinates. | `downstream.py:540-548`; `das_train.py:281-284`, `:569-579` |
| Complement leakage at edit site | **Blocked algebraically.** `(I-P)h'=(I-P)h_b`; tests also assert this. | `das_train.py:281-284`; `tests/test_das_train.py:226-234` |
| Downstream complement/context leakage | **Still possible and not identified away.** Untouched base context is read by seven downstream blocks; complement-full is a held-out control, not an inner-val training diagnostic. | `downstream.py:553-609`; `w1-14-das-feasibility.md:385-411` |
| Early stopping on held-out | **Not found.** Training/evaluation uses `innerval_pairs`; runner trains before held-out evaluation. | `das_train.py:714-716`; `exp6_runner.py:1466-1476`, `:1604-1638` |
| Held-out restart selection | **Not found.** All three restarts are evaluated and analysis uses the frozen median. | `exp6_runner.py:1628-1638`; `exp6_analysis.py:391-396` |
| Source-cloning vs faithful `ℋ` | **Behavioral source matching is the only objective; faithful `ℋ` is not identified.** | `das_train.py:561-580`; B2 above |
| Same shuffle across k | **Implemented.** Permutations are generated once and reused for every shuffled k. | `exp6_runner.py:1481-1494` |
| Pair-exclusion derangement | **Normal path yes; guaranteed fallback no.** | `das_train.py:374-391`; M6 above |
| Tier-1 fallback correctness | **Routing is correct; optimization fidelity is incomplete.** | `exp6_runner.py:1222`, `:1449-1464`; M1/M7 above |

## Final disposition

1. **Do not run or accept a SUPPORT verdict from the current code path** until B1 is fixed and regression-tested.
2. Treat Tier-2 adoption as **UNKNOWN pending pinned-model M0**, and strengthen G-EQ beyond forward margins before calling it training-equivalent.
3. Preserve the frozen claim ladder: even after B1, a pass licenses only “a rank-≤8 frame fitted on calibration polarity pairs transfers … for moving the pair-fixed content margin,” not a natural-bias/J-space or faithful-`ℋ` claim.
4. Keep all negative, non-converged, and seed-heterogeneous results. They are evidence about DAS execution/identifiability, not noise to be silently dropped.
