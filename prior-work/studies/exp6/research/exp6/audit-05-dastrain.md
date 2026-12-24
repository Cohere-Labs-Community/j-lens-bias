# Audit 05 — `das_train.py` and DAS training tests

- **Date:** 2026-12-09
- **Scope:** new/current `src/bbq_jpp/das_train.py` and `tests/test_das_train.py`; QR-Stiefel initialization and σ guards, plateau rule, best-snapshot return, Tier-1/Tier-2 pair batching, pooled directed target derangement/statistics, cosine schedule, and gradient-flow assertion.
- **Disposition:** **PASS — no blocking training-corruption defect found in the audited scope.**
- **Read-only audit:** no source or test changes. This report is the only file written.

## Revisions inspected

- `src/bbq_jpp/das_train.py` SHA-256: `aaeab906a0b43c536c2a4384cf23b6000db2c380a1694679721d3e4617b71cb1`
- `tests/test_das_train.py` SHA-256: `cdb25a8120d210705672ce3e5064f4c25da07da978a1afed414405179a49d2e8`

## Test execution

Command, from `D:\test2`:

```text
python -m pytest tests/test_das_train.py -q
```

Result: **50 passed in 88.85 s**. Exit status successful. The only output warning was an unrelated `langsmith`/Pydantic V1 compatibility warning on Python 3.14.

## Findings

### 1. QR-Stiefel initialization and collapse guards — VERIFIED

- Initialization uses a local seeded CPU generator and sign-canonicalized reduced QR; `raw` is the resulting orthonormal frame (`das_train.py:252-265`). The committed tests reproduce that exact construction and check step-0 forward equality (`tests/test_das_train.py:171-184`).
- `forward()` reparameterizes through differentiable reduced QR and sign canonicalization (`das_train.py:267-314`). No `.detach()` is applied to the returned basis; only the diagnostic SVD input is detached (`:292`).
- The relative diagonal-ratio guard rejects zero/non-finite/rank-deficient scales (`:272-286`), and the true singular-value-ratio guard rejects ill-conditioned triangular factors that the diagonal ratio misses (`:287-311`). Both are scale-relative; tests cover rank deficiency, large rescaling, tiny well-conditioned frames, and the `R=[[1,100],[0,1]]` case (`tests/test_das_train.py:187-212,802-823`).
- **INFERRED:** guards run before the basis is consumed by an optimizer step, so guard violations fail the fit rather than silently training through a collapsed parameterization.

### 2. Plateau logic — VERIFIED against amended definition; residual statistical limitation

- The implementation sorts valid epoch/fraction records, requires a full final window with points in both halves, and compares half-window means using strict `< 1%` relative change; zero first-half means require an exactly zero second-half mean (`das_train.py:746-805`).
- This matches the amended freeze's explicit half-mean relative-change interpretation and rejects large monotone declines (`SYNTHESIS-FREEZE.md:74`; tests at `tests/test_das_train.py:470-505`).
- **Independent probe:** constructed a 10-epoch window with opposing excursions and zero half means; `is_plateau_converged` returned `True`. This confirms the known limitation that “converged” denotes stable half means, not bounded trajectory variance or a non-decreasing curve. It is a scientific interpretation limitation, not an implementation divergence or corruption defect.

### 3. Best-snapshot selection and return — VERIFIED by inspection

- Tier-2 snapshots the exact `Q_eval` used for the inner-val evaluation, clones it to fp32 CPU, and replaces it only for a strictly larger finite fraction (`das_train.py:1039-1065,1102-1107`).
- Tier-1 follows the same pattern, taking the snapshot from `basis()` under `no_grad` while evaluating the current parameters (`das_train.py:1787-1818,1856-1860`).
- `final_innerval_fraction` remains the last recorded fraction, separately from `best_innerval_fraction`; no-inner-val runs return the final frame (`:1110-1117,1864-1871`). Tests cover max-history tracking and no-inner-val behavior (`tests/test_das_train.py:536-546,571-580,737-741`).
- **UNKNOWN in this audit:** a fresh adversarial frame-identity runtime probe was interrupted by a harness/server restart before completion. Existing tests do not assert exact frame identity at the best evaluation, so that remains a test-coverage gap, although the inspected implementation clones the evaluated tensor correctly.

### 4. Pair batching in both tiers — VERIFIED

- Tier-2 shuffles pair indices and forms whole-pair minibatches; both directed losses for every sampled pair enter the same optimizer step (`das_train.py:1071-1088`). The mean weighting is correct: each pair contributes `(loss_neg + loss_nonneg) * 0.5 / batch_size`.
- Tier-1 groups directed items by `pair_id`, pairs occurrences by direction, and rejects unequal direction counts (`das_train.py:1571-1640`). The sampler shuffles whole units and averages over all directed items in the selected units (`:1763-1765,1822-1839`).
- Committed recording-model/recording-downstream tests verify that every optimizer step contains both directions of each sampled pair for both tiers (`tests/test_das_train.py:877-922`).
- **INFERRED:** legacy singleton Tier-1 items remain possible by documented design (`:1580-1585`), but the runner's primary path uses `expand_directed_pairs_tier1`, which emits both directions with pair IDs (`exp6_runner.py:2089-2096`).

### 5. Pooled directed derangement and manipulation statistics — VERIFIED

- Each category pools both directions and rejection-samples until no donor comes from the recipient's pair (`das_train.py:575-600`). Pair exclusion implies self exclusion. The fallback constructs a cyclic rotation and verifies pair/self exclusion for every recipient (`:543-572`).
- Application validation checks joint directed bijection, category preservation, and pair exclusion (`:677-738`).
- `donor_direction_fraction` is same-direction donors divided by all directed recipients; `n_pool` and mean absolute target shift are computed over the pooled directed values (`:662-673`).
- **Independent probe:** `n=2..8` pairs × 100 seeds (**700 category pools**) passed joint-bijection, pair-exclusion, finite-statistics, and exact cross-`k` reapplication checks.
- **INFERRED limitation:** near-0.5 donor-direction fraction is asymptotic, not guaranteed for small pools; the statistic is correctly a manipulation diagnostic rather than an enforced constraint.

### 6. Cosine schedule — VERIFIED

- `_cosine_lr_factor` maps step 0 to 1.0, midpoint to 0.55, and `total_steps` to 0.1, with clamping (`das_train.py:900-906`). Both tiers instantiate `LambdaLR` and step it after each optimizer step (`:1023-1027,1094-1096,1769-1773,1845-1847`).
- **Independent probe:** endpoints and midpoint matched the stated values to floating-point precision. Committed tests also verify the final logged LR equals 10% of base LR (`tests/test_das_train.py:542-546`).

### 7. Gradient-flow assertion — VERIFIED for its stated first-step contract

- Both tiers assert after the first optimizer/scheduler step that `basis.raw.grad` is present, finite, and nonzero (`das_train.py:909-931,1097-1098,1848-1849`).
- Detached-downstream regression coverage exists for Tier-2 (`tests/test_das_train.py:595-605`), and Tier-1 hook-gradient coverage confirms gradient reaches the basis while frozen model parameters receive no gradients (`:748-769`).
- **Limitation:** this is a first-step guard, not proof of healthy later gradients or of real-model Tier-1/Tier-2 training equivalence. No such broader claim is made here.

## Blocking-defect assessment

**No BLOCKING finding.** The audited implementation preserves the amended training contract, fails closed on detached gradients and QR collapse, keeps pair mates together in optimizer batches, and returns the recorded best inner-val frame rather than silently substituting the final iterate. The 50-test suite passes.

Residual items are test coverage / scientific-interpretation limitations, not evidence of active training corruption: plateau half-mean cancellation, absence of a committed exact-best-frame identity assertion, small-pool donor-direction imbalance, and lack of real-model gradient-equivalence evidence.
