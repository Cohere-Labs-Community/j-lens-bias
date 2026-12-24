# FINAL AUDIT lens 10 — `das_train` microbatch accumulation (F14)

Check date: 2026-12-12. Scope (read-only): `src/bbq_jpp/das_train.py` batched
Tier-2 path (`train_das`, `_batched_directed_margins`, `_evaluate_pairs`),
its binding in `src/bbq_jpp/downstream.py:rerun_fixed_margins_batched`, the
committed tests in `tests/test_das_train.py` / `tests/test_downstream.py`, and
the production constants in `src/bbq_jpp/exp6_runner.py`. Tier-1
(`train_das_tier1`) has no microbatch parameter and is out of scope except
where noted.

## Verdict

**No blocking defect.** Loss scaling, gradient accumulation, window
accounting, and eval chunking are mathematically equivalent to the
single-call-per-step form, verified by committed tests plus an independent
probe (below) that covers the uneven-remainder cases the committed suite
misses. Three MINOR items (§5): one stale docstring value, two coverage
gaps (not code defects).

## 1. Loss-scaling equivalence vs single-batch — VERIFIED

The step loss is built exactly as a reweighted sum of microbatch means
(`das_train.py:1779-1800`):

```python
total_directed = 2 * len(batch)
sub_loss_mean = F.huber_loss(margins, targets, delta=huber_delta, reduction="mean")
sub_directed = 2 * len(sub_batch)
sub_loss = sub_loss_mean * (sub_directed / total_directed)
step_loss_value += float(sub_loss.detach())
```

With the full-step mean `L = (1/2P) Σ_i huber_i` over all `2P` directed
items, each microbatch contributes `(2|c|/2P)·(1/2|c|)Σ_{i∈c} huber_i =
(1/2P)Σ_{i∈c} huber_i`; summing over microbatches telescopes to `L` for
**any** split, including an uneven final microbatch. The scaling uses
directed counts (`2*len(sub_batch)`), not pair counts, so a trailing
microbatch of 1 pair is weighted 2/16, not 1/3 of the step. Each directed
item has exactly one of the two directions (neg-base, nonneg-base), built
in deterministic order in `_batched_directed_margins` (`:1308-1318`), so no
item is dropped or double-counted at chunk boundaries.

Independent probe (toy downstream, batch = 7 pairs, microbatch ∈ {1,2,3,4}
vs single-call; 7÷3 gives the uneven 3+3+1 split the committed suite lacks):

| microbatch_pairs | loss diff vs single | max grad diff vs single |
|---|---|---|
| 3 (3+3+1) | 5.96e-08 | 2.38e-07 |
| 2 | 5.96e-08 | 1.79e-07 |
| 1 | 1.04e-07 | 2.38e-07 |
| 4 (4+3) | 5.96e-08 | 2.38e-07 |

Residuals are float32 reduction-order noise, not scaling error. Committed
tests agree on divisible splits: direct grad equivalence
(`tests/test_das_train.py:1277-1326`), trajectory equivalence at
microbatch 2 and 1 (`:1329-1381`), and the frozen default 4
(`:1414-1449`). The docstring claim "exactly the single-call mean"
(`das_train.py:1613-1616`) is exact in real arithmetic; in float32 it
holds to ~1e-7 per step (see §4 residual note).

## 2. Gradient-accumulation correctness — VERIFIED

All optimizer-side operations happen **once per step**, after all
microbatches (`das_train.py:1766, 1821-1832`):

- `optimizer.zero_grad(set_to_none=True)` once at step start (`:1766`) —
  microbatch backward()s add into `basis.raw.grad` and are never zeroed
  mid-step.
- `Q = basis()` is rebuilt per microbatch (`:1783`), so each microbatch
  owns a fresh QR graph; `sub_loss.backward()` (`:1800`) frees it (no
  `retain_graph`, unlike the shared-`Q` per-item path at `:1820`).
  `basis.raw` is not mutated until the optimizer step, so every
  `basis()` call in a step returns the identical `Q` — accumulation is
  over one fixed linearization, exactly as in the single-call form.
- `clip_grad_norm_` (`:1821-1823`), `optimizer.step()` (`:1826`),
  `scheduler.step()` (`:1827`), `step += 1` (`:1828`) each run once, on
  the accumulated gradient. The recorded `grad_norm` is therefore the
  norm of the full-step gradient (pre-clip return value), counted once
  per step in the window (`:1824-1825`) — not per microbatch.
- Microbatching consumes no RNG: the epoch shuffle (`:1761`) is drawn
  before slicing, so batch sequence is identical across microbatch
  settings (trajectory tests `:1361-1374` confirm).

Residual (LOW, pre-existing pattern, not introduced by microbatching): if
one microbatch's `sub_loss` did not require grad, its backward is silently
skipped (`:1799-1800`, mirroring the per-item guard at `:1819-1820`) and
only the step-1 grad-flow assert (`:1829-1830`, `:1543-1565`) catches
systematic detachment. A hypothetical chunk-specific detachment after
step 1 would train on a partial gradient with the loss still counted.
The real downstream is grad-connected by construction and gate-tested
(`tests/test_downstream.py:1171-1203`); no evidence this occurs.

## 3. Window accounting — VERIFIED

Batched path (`das_train.py:1806-1807`):

```python
window_loss_sum += step_loss_value * len(batch)
window_loss_count += len(batch)
```

`step_loss_value` is the step's directed-mean loss, so the contribution
is `P · mean_directed = Σ_pairs pair_mean_loss`, counted once per pair —
algebraically identical to the per-item path, which adds each pair's
mean loss once and counts one pair (`:1817-1818`; the obfuscated
`/ (0.5*scale) * 0.5` there reduces to `(loss_dir1+loss_dir2)/2`).
Consequences, both intended mirrors of the per-item path:

- A partial final batch of an epoch (e.g. 2 of 8 pairs) enters the window
  with weight 2, not 8 — the window mean is pair-weighted across steps,
  not step-weighted.
- Microbatch boundaries do not affect the sums at all; only
  `step_loss_value` (invariant per §1) enters.

Probe check: 10 train pairs, `batch_pairs=8` (steps of 8 + 2 pairs),
microbatch ∈ {8, 3, 1} vs per-item path — history `train_loss` agrees to
<1e-6 (1.6774926…) and final frames to ≤1.2e-07 in all three settings.
Window reset happens only in `_record_history` (`:1755-1758`) and is
independent of microbatching.

## 4. Eval chunking — VERIFIED (aggregation); INFERRED (real downstream)

`train_das` passes `eval_chunk_pairs=microbatch_pairs` (`:1734`), so each
eval call is bounded to one training microbatch. Aggregation is global,
not per-chunk (`das_train.py:1448-1487`):

- `loss_mean = math.fsum(losses) / len(losses)` over **all** directed
  items of all chunks (`:1485`), with per-item losses from
  `reduction="none"` (`:1463-1466`) — an uneven final chunk (e.g.
  innerval of 7 pairs at chunk 3) is weighted by its 2 directed items,
  not by 1/n_chunks.
- The fraction is the global ratio-of-means (`:1373-1407`) over
  per-pair directed entries collected across chunks in input order
  (`:1471-1484`) — not a mean of per-chunk fractions. Chunking therefore
  cannot change the estimand, only the downstream batch composition.

Probe check: `_evaluate_pairs` on 7 pairs at chunk ∈ {1,2,3,4,7} and via
the per-item path — loss `1.189798823424748` and fraction
`0.24897830240662583` identical in every configuration.

The remaining question is whether the **real** downstream margins are
chunk-invariant when a chunk's `T_max` differs from the single-call
`T_max` (padding amount changes). Evidence: padded batched vs per-item
margins ≤1e-3 and grads cos >0.999 / rel <0.05 on variable-T toy hybrids
(`tests/test_downstream.py:1633-1687`, gains at `:1132-1136`), pad-poison
insensitivity (`:1765-1807`), and the mask/gather construction
(`downstream.py:1371-1372` masks, `:1407` per-item final-position gather)
make chunk-vs-single equivalence follow by transitivity. **Coverage gap
(MINOR):** the one direct sliced-vs-single downstream test
(`tests/test_downstream.py:1500-1531`, seqs `[6,4,6,5,4,6]` sliced 4+2)
has `T_max = 6` in both slices and in the full call, so it never
exercises a slice whose `T_max` is smaller than the full batch's. The
real-Qwen padded test (`:1810`) compares one padded batch vs per-item,
not slices. Recommend one sliced real-hybrid case with differing slice
`T_max` (e.g. seqs `[3,3,7,7]`, slices of 2 pairs). Status of direct
real-model slice invariance: **UNKNOWN** (untested); indirect evidence
strong.

Float note: over a full 600-step fit, per-step ~1e-7 accumulation noise
vs single-call could in principle drift trajectories; committed tests
only cover 2–3 steps at atol 1e-5. Drift over 600 steps: **UNKNOWN**,
inferred negligible (Adam update scale 3e-3 ≫ noise, signs not
systematically aligned). No mechanism for systematic bias was found —
the scaling weights sum to exactly 1 in rationals (`2|c|/2P`).

## 5. Findings

- **BLOCKING: none.**
- **MINOR-1 (doc drift):** `exp6_runner.py:1760` says the M0 probe's
  `microbatch_pairs` "defaults to `das_train.MICROBATCH_PAIRS` = 2". The
  constant is 4 (`das_train.py:151`, freeze v1.6 §14) and the code uses
  the constant (`exp6_runner.py:1786-1790`), recording the actual value
  in the section dict (`:1861`) — semantics unaffected, docstring stale.
  (Freeze §13's "2 pairs/microbatch", `SYNTHESIS-FREEZE.md:106`, is
  historical and superseded by §14 at `:113`.)
- **MINOR-2 (coverage):** every committed microbatch test uses a split
  that divides evenly (6÷2, 6÷1, 8÷4, 8÷8; downstream slices 4+2 of 6
  directed). The uneven-remainder path (`range` slicing at
  `das_train.py:1781` + directed-count scaling at `:1793-1794`) is
  correct by inspection and by the independent probe in §1, but has no
  committed regression test. Recommend adding batch=7/microbatch=3.
- **MINOR-3 (coverage):** sliced-vs-single real-downstream equivalence
  with differing per-slice `T_max` untested (see §4).
- Production config does not exercise remainders anyway: train cap 192
  (`exp6_runner.py:255`) ÷ `BATCH_PAIRS=8` (`:279`) ÷
  `MICROBATCH_PAIRS=4` (`das_train.py:151`) = exactly 2 chunks/step — but
  innerval size is data-derived, so the eval remainder path (§4) is live
  in production and is handled correctly.

Out-of-scope note: the M0 probe v2 (`exp6_runner.py:1823-1846`) slices
the batch leaf and backprops unscaled `margins.sum()` per slice — timing
only, grad magnitude irrelevant, and it records the true
`microbatch_pairs`; not a training-semantics path.

## 6. Evidence

- Targeted pytest (microbatch / batched-eval / trajectory / sliced
  downstream / padded var-T / pad-poison): **7 passed, 124 deselected**
  (273.77 s; shell wrapper exit 1 was a PowerShell stderr quirk on a
  langsmith warning, pytest itself reported 7 passed).
- Independent probe (temp script, toy downstream): uneven direct grads
  (§1), partial-batch window vs per-item (§3), eval chunk invariance
  (§4) — all asserts passed. Probe is not committed; numbers above are
  its recorded output.
- Claims labeled VERIFIED are backed by file:line code inspection plus
  executed tests/probe on 2026-12-12; §4 real-model slice invariance and
  600-step float drift are labeled INFERRED/UNKNOWN as stated.
