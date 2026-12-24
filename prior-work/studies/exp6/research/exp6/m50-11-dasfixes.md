# AUDIT lens 11 (m50-11) — DAS §9.13 fixes presence in `das_train.py` / `downstream.py`

- **Check date:** 2026-12-09
- **Scope (tasked):** orthonormal init, σ guard, plateau, best snapshot, grad assert, cosine, pair batching — verified in `src/bbq_jpp/das_train.py` and `src/bbq_jpp/downstream.py`, both tiers (Tier-2 `train_das`, Tier-1 `train_das_tier1`).
- **Freeze text:** `SYNTHESIS-FREEZE.md:74` (§9.13) lists orthonormal init, relative collapse guard, plateau, best-inner-val snapshot, grad-flow assert, cosine LR, and derangement. Pair batching is the tasked substitute for derangement in this lens; derangement is **not** audited here (covered in `audit-05-dastrain.md` §5). Six of the seven tasked items map verbatim onto §9.13.
- **Mode:** read-only source audit + fresh spot probes (script in temp dir, repo sources untouched); no subagents. This file is the only repo file written.
- **Hashes (SHA-256):** `das_train.py` = `aaeab906a0b43c536c2a4384cf23b6000db2c380a1694679721d3e4617b71cb1`; `downstream.py` = `8127d945a809dc33efd7673eee0f9e5eabada79e26abc8a7adaed8195425f865` (identical to the hashes in `audit-04-downstream.md:7` / `audit-05-dastrain.md:10`, so line refs there remain valid; all refs below were re-read at these hashes).

## Verdict

**All seven tasked fixes are PRESENT in `das_train.py`** (shared `QRStiefelBasis` / shared plateau-cosine-grad-snapshot logic used by both tiers), **with one wording deviation** (plateau, §3 below) and bounded-scope caveats noted per item. **`downstream.py` implements none of the seven directly** — its only §9.13-relevant role is carrying gradient to the edited row for the grad assert (§5); its `cos` at `downstream.py:1306-1328` is G-EQ gradient *cosine similarity*, unrelated to the cosine LR schedule.

| # | Fix | `das_train.py` | `downstream.py` | Probe |
|---|---|---|---|---|
| 1 | Orthonormal init | **VERIFIED** `:252-265` | n/a | Gram err 2.4e-07; `basis()==raw` to 8.9e-08 |
| 2 | σ (relative collapse) guard | **VERIFIED** `:280-311` | n/a | trips at σ-ratio 9.998e-05, 5e-04; passes at 2e-03, any scale |
| 3 | Plateau | **PRESENT-WITH-DEVIATION** `:746-805` | n/a | small decline passes; equal-half-mean oscillation passes |
| 4 | Best snapshot | **VERIFIED** `:1039-1050,1102-1106`; `:1787-1798,1856-1860` | n/a | exact frame identity at peak, both tiers (fresh probe) |
| 5 | Grad assert | **VERIFIED (first-step)** `:909-931,1097-1098,1848-1849` | **VERIFIED prerequisite** `:676,702-705,776-782` | None/zero/NaN grads raise; detached training raises; toy rerun grad ‖·‖=4.56 finite |
| 6 | Cosine LR | **VERIFIED** `:900-906,1025-1027,1771-1773` | n/a (G-EQ cosine ≠ LR cosine) | factor 1.0 → 0.55 → 0.1 |
| 7 | Pair batching | **VERIFIED** Tier-2 `:1071-1088`; Tier-1 `:1571-1640,1823-1839` | n/a | recording probes: every step holds both directions |

**No BLOCKING absence found.** Documentation drift: `DISPOSITION.md:97-98` still marks pair batching (row 29) and the true σ guard (row 30) "IN-FLIGHT… absent" — contradicted by the current code and probes below; those rows are stale at this hash.

## Per-fix evidence

### 1. Orthonormal init — VERIFIED

- `QRStiefelBasis.__init__` seeds a local CPU generator, draws `randn`, sign-canonicalizes reduced QR, stores the result as `raw` (`das_train.py:259-262`, helper `:224-231`). Both tiers construct the basis the same way (`:1023`, `:1769`), so the fix covers Tier-1 and Tier-2 by construction.
- **Probe:** `d=16,k=4,seed=42` — `‖QᵀQ−I‖∞ = 2.4e-07`, `‖rawᵀraw−I‖∞ = 3.0e-07`, `max|basis()−raw| = 8.9e-08` (fp32 QR round-trip; "exactly the init frame" in the docstring `:13,240` holds to fp32 tolerance, not bitwise). Same seed ⇒ bitwise-equal `raw`.
- Committed test `test_das_train.py:171-184` reproduces the construction independently; re-run here, passed.

### 2. σ guard (relative collapse) — VERIFIED, stronger than the rv1-era code

- Two scale-relative guards in `forward()`, run on **every** call: diagonal ratio `min|diag R|/max|diag R| < 1e-6` (`:272-286`, tol `:101`) and true singular-value ratio `svdvals(R)[-1]/svdvals(R)[0] < 1e-3` (`:291-311`, tol `:110`); `svdvals` failure also raises fail-closed (`:295-299`). This closes the rv1 counterexample (`rv1-f1-rereview.md:40,59`: `R=[[1,100],[0,1]]`, diag ratio 1.0, σ-ratio ≈1e-4 previously passed).
- **Probes:** `R=[[1,100],[0,1]]` σ-ratio = 9.998e-05 ⇒ raises "relative singular values" at scales ×1, ×1e6, ×1e-7 (scale-invariant ✓); `diag(1, 2e-3)` passes, `diag(1, 5e-4)` raises (threshold bracketed at 1e-3 ✓); `1e-7·I` and `1e7·I` pass; duplicated-column raw at ×1e6 raises via the diagonal guard.
- **Residuals (non-blocking):** the ratio is logged only inside the exception message — no per-step σ-ratio/projector-drift logging on success (consistent with `DISPOSITION.md:90` "OPEN σ-ratio logging"); the guard is parametric (condition of `R`/`raw`), not a behavioral effective-rank check; a trip aborts the whole fit (no try/pass in either training loop) — fail-closed by design, with failed-fit accounting owned by the runner lens.

### 3. Plateau — PRESENT-WITH-DEVIATION

- Implementation (`das_train.py:746-805`): valid `(epoch, innerval_fraction_recovered)` points sorted; history must span ≥10 epochs with ≥2 points; final window `[last−10, last]` split at midpoint (`first: start ≤ e ≤ mid`, `last: mid < e ≤ last`, `:795-800`); converged iff `|mean_last − mean_first| < 0.01·|mean_first|` (strict), with `mean_first==0` requiring `mean_last==0`. Called for both tiers (`:1107-1109`, `:1861-1863`).
- **Probes:** flat ⇒ True; improving 0.5→0.6 ⇒ False; large decline 0.5→0.1 ⇒ False; short history ⇒ False; exact 1% step (0.5→0.495 halves) ⇒ False (strict `<`).
- **Deviation from literal freeze wording** (`SYNTHESIS-FREEZE.md:74`: "final-10-epoch relative improvement <1% (monotone decline ⇒ not converged)"): the absolute half-mean change **passes a small monotone decline** — probe 0.5→0.495 linear over 10 epochs ⇒ `True`. This is the exact conflict flagged in `p8-amendment-step5.md:75-81`, which recommended the literal reading; `DISPOSITION.md:89` instead records the half-mean rule as the amended fix ("FIXED in F1 (amended half-mean rule)"). The mechanism is present and rejects large declines; the residual risk is wording-level: a gently declining run can be labelled converged.
- **Residual (documented):** opposing oscillations with equal half means pass — probe with values in [0.3, 0.7] and equal half means ⇒ `True`. "Converged" certifies stable half-window means, not bounded trajectory variance or monotonicity.
- **Two-clock caveat:** `converged` describes the full history's final window (`:1107-1109`), while the returned frame is the best snapshot, possibly from earlier (§4). No `best_epoch`/`best_step` is returned (return keys `:1111-1117`, `:1865-1871`), so the snapshot-vs-final-window distinction is only recoverable by argmax over `history`.

### 4. Best snapshot — VERIFIED (exact identity, both tiers; closes `audit-05` UNKNOWN)

- Tier-2: `_record_history` computes `Q_eval = basis()` under `no_grad`, evaluates that exact tensor, and on a strictly greater finite fraction clones it to fp32 CPU (`:1042-1050`); the clone is returned (`:1102-1106`). Ties keep the earlier snapshot.
- Tier-1: `_record_history` evaluates first (`:1790-1792`), then snapshots `basis()` (`:1795-1798`). The eval (`_evaluate_tier1_items`, `:1557` under `no_grad`) performs no optimizer step and does not mutate `raw`, so the post-eval snapshot equals the evaluated parameters — verified by inspection and by the probe below (which captures `basis()` inside a patched eval).
- **Fresh identity probe (new evidence vs `audit-05-dastrain.md:43` UNKNOWN):** patched the eval functions to return prescribed fractions `[0.1, 0.9, 0.2]` over 3 records while training for real (lr=0.2 Tier-2 / 0.05 Tier-1). Tier-2: returned frame **bitwise-equal** to the `Q_eval` captured at the 0.9 record, not equal to the final record's Q (max|Δ|=0.067). Tier-1: same result (max|Δ| peak-vs-final = 0.027). `best_innerval_fraction=0.9`, `final_innerval_fraction=0.2` recorded separately ✓.
- **Caveat:** if no finite inner-val fraction is ever recorded, `best_frame` stays `None` and the final iterate is returned with `best_innerval_fraction=None` (`:1104-1106,1116`; documented `:973-975`; test `test_das_train.py:571-580`). That is a defined fallback, not a silent substitution.

### 5. Grad assert — VERIFIED for its first-step contract; downstream carriage VERIFIED

- `_assert_basis_grad_flow` raises `RuntimeError` iff `basis.raw.grad` is None, non-finite, or zero-norm (`das_train.py:909-931`). Called at `step==1`, after `optimizer.step()`+`scheduler.step()` and before the next `zero_grad`, in both tiers (`:1094-1098`, `:1845-1849`; Tier-1 zeroes at `:1832`, Tier-2 at `:1077`).
- **Unit probes:** grad=None / all-zero / NaN ⇒ raise; all-ones ⇒ pass. **Integration probe:** `train_das` with a detached downstream (`edited.detach() @ w`) raises "grad-flow assert failed… basis grad is None" on step 1 ✓ (also committed test `test_das_train.py:595-605`).
- **Downstream prerequisite (`downstream.py`):** `rerun_fixed_margin` detaches only the base sequence (`:667`), **preserves** a grad-carrying `edited_final` (`:676`: detach only when `not requires_grad`), replaces only the final row of a cloned sequence (`:702-705`), and keeps autograd through the fp16/model-dtype casts and head rows (`:776-782`). The runner binds it without detaching the edited row (`exp6_runner.py:1427-1431`).
- **Probe:** toy 3-block model (`tests/test_downstream.py:247-261`), leaf edited row ⇒ margin.backward() populates a finite grad (‖g‖=4.56) ✓; committed `test_rerun_grad_flows_to_edited_row_only` re-run, passed.
- **Residual:** first-step only — a downstream that detaches *later* steps is not caught; Tier-1 integration relies on the identical assert call site + hook carriage (`_Tier1TrainHook._edit_vectors` no-detach, `:1426-1431`) rather than a fresh detached-Tier-1 probe here.

### 6. Cosine LR — VERIFIED

- `_cosine_lr_factor(step,total) = 0.1 + 0.45·(1+cos(π·progress))`, progress clamped to [0,1] (`das_train.py:900-906`). **Probe:** step 0 ⇒ 1.0, 25% ⇒ 0.868, 50% ⇒ 0.55, 100% ⇒ 0.1, beyond-end clamped to 0.1 ✓.
- Both tiers instantiate `LambdaLR` over `total_steps` and step it after every optimizer step (`:1025-1027,1094-1095`; `:1771-1773,1845-1846`); history logs current `lr` (`:1061`, `:1809`); committed test asserts final logged LR = 10% of base (`test_das_train.py:545-546`, re-run passed).
- Note: `downstream.py:1306-1328` "cosine" is gradient-equivalence cosine similarity — a different quantity; do not conflate.

### 7. Pair batching — VERIFIED (Tier-2 unconditional; Tier-1 conditional on item shape)

- **Tier-2:** per epoch, pair order is `randperm`-shuffled and sliced into whole-pair batches (`:1072-1076`); each pair contributes **both** directed losses to the same step, weighted `(l1+l2)·0.5/len(batch)` (`:1080-1088`). Since a `CapturedPair` intrinsically carries both directions, the guarantee is unconditional. **Recording probe:** 4 steps × batch_pairs=2 ⇒ 16 downstream calls, every 4-call chunk = both directions of exactly 2 pairs ✓ (matches committed `test_das_train.py:899-922`).
- **Tier-1:** `_tier1_pair_units` groups by `pair_id`, pairs occurrences by direction, and **fails closed** on >2 directions or unequal direction counts (`:1609-1636`); the sampler shuffles whole units and batches `batch_pairs` units (`:1823-1831`), loss averaged over directed items (`scale=1/len(batch)`, `:1833-1839`). The primary path emits `pair_id`+`direction` for both items of every pair (`expand_directed_pairs_tier1`, `:1356-1376`), so the guarantee holds on the runner path.
- **Direct probes of `_tier1_pair_units`:** paired input ⇒ `[p1:neg,p1:nonneg],[p2:neg,p2:nonneg],[p3:neg]`; duplicated `p1:neg` ⇒ `ValueError` "both directions must occur equally" ✓.
- **Fallbacks (documented, legacy inputs only):** no `pair_id` ⇒ singleton units (`:1591`); single-direction group ⇒ per-item singletons (`:1614-1616`, probe-verified); no direction info ⇒ consecutive chunks of 2 within the group (`:1637-1639`, probe-verified). On such inputs "pair batching" is vacuous/arbitrary-pairing, and mixed singleton+pair batches weight by directed item (`:1833`), not by pair. The primary runner path does not hit these fallbacks.

## Test execution (this audit)

```text
python -m pytest <15 targeted tests: init W0, collapse x3, plateau x4,
  train loss/best/cosine-endpoint, detached-grad, pair batching x3,
  downstream rerun-grad> -q
→ 15 passed in 108.50s
```

Plus the fresh probe script (init/σ boundaries/plateau matrix/cosine endpoints/grad unit+integration/downstream toy grad/pair-unit direct/Tier-2 recording/best-snapshot identity ×2 tiers) — all outcomes as reported inline above.

## Residuals / UNKNOWNs

1. **Plateau wording conflict (open, MINOR-to-MAJOR depending on adjudicator):** literal freeze text (`SYNTHESIS-FREEZE.md:74`) vs implemented half-mean absolute rule (`das_train.py:805`) vs `DISPOSITION.md:89` "amended… FIXED" vs `p8-amendment-step5.md:81` recommending the literal reading. Code follows DISPOSITION; freeze text was never amended. Do not cite plateau as "monotone decline ⇒ not converged" without the half-mean qualifier.
2. **Two-clock snapshot:** converged runs may return an early best snapshot; no `best_epoch` in the return dict.
3. **Grad assert is first-step only** (both tiers); no later-step detach protection.
4. **σ-ratio/drift logging absent on success** — guard trips loudly but leaves no per-step diagnostic trail.
5. **Real-model magnitudes UNKNOWN** (toy probes only): pinned-runtime Tier-1/Tier-2 gradient equivalence and σ-guard trip rates on the real 4B remain M0/G-EQ territory (`audit-04-downstream.md:69-76`); nothing here certifies them.
