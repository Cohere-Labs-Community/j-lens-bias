# Audit 06 — `diffpca.py`, `controls.py`, and tests

Check date: 2026-12-09. Repository revision: `cbdaa6a`. Scope: new S1 diff-PCA implementation and frozen control helpers, especially SVD nesting/sign, centered ruling, Haar seed/nesting behavior, complement validity, donor determinism, and energy-ratio definitions. Read-only audit; no source files changed and no subagents used.

Evidence labels: **VERIFIED** = inspected code or reproduced locally; **INFERRED** = mathematical/interpretive consequence; **UNKNOWN** = requires production data or another runtime.

## Verdict

**PASS WITH FINDINGS (non-blocking for the frozen production ranks, but two API/specification defects should be resolved before treating these helpers as a general reusable interface).**

- Targeted tests: **46 passed in 50.75 s**.
- Core constructions inspected and independently reproduced: directed SVD prefixes are exactly nested; column signs are canonicalised; centering removes the undirected mean; Haar prefixes are exactly nested with the frozen seed mapping; complement bases satisfy coverage/orthogonality; donor choice is deterministic and pool-order independent for sequences.
- Findings: the diff-PCA rank bound admits zero-singular-value directions; `explained_energy` is a mean per-pair ratio rather than the S1 aggregate reconstruction spectrum; donor group discovery consumes one-shot iterables. None changes the expected production `k<=16`, large-`N` learned/random paths, but the first two are load-bearing definition issues.

## Test evidence

Command, from `D:\test2`:

```text
python -m pytest tests/test_diffpca.py tests/test_controls.py -q
```

Result: **46 passed in 50.75 s**. Environment observed: Python 3.14, torch `2.10.0+cpu`, NumPy `2.3.4`, pytest `9.0.2`.

Independent checks were run with throwaway `python -c` commands (no files written):

| Check | Observed result |
|---|---|
| Unequal-norm S1 aggregate vs `explained_energy` | aggregate `0.9615384340`; function `0.3333333433` |
| `N=1` directed singular values | `[3.1622774601, 0.0]` |
| `N=1`, `k=2` | accepted, frame shape `(5, 2)` |
| Haar exact prefix equality | true for `k=(1,2,4)` within `k=8` trajectory |
| Haar index/absolute-seed alias | bitwise equal |
| Complement coverage at `d=96`, learned `k=8` | max error `2.95e-7` |
| Complement cross-Gram | full `1.66e-7`; random-in-complement `2.49e-8` |
| Projection ratio for `delta=(3,4)`, `Q=e0` | amplitude `rho=0.6`; squared energy `0.36` |
| Donor pool order | reversed pool gives identical donor |

## 1. SVD construction, nesting, and sign — VERIFIED

### What is correct

- `diffpca.py:168-197` forms `Δ_i = h_nonneg_i - h_neg_i`, optionally subtracts the undirected mean, then interleaves `Δ_i, -Δ_i`.
- `diffpca.py:216-229` performs one reduced SVD and returns the leading right singular vectors as `[d,k]`.
- `diffpca.py:270-300` computes the widest requested frame once and returns exact contiguous column prefixes. The independent prefix check passed bitwise.
- `diffpca.py:205-213` flips each column using its first largest-absolute component (`argmax` tie behavior), making the pivot positive. The test at `tests/test_diffpca.py:126-133` checks this directly.
- Duplicating rows as `±Δ` multiplies nonzero singular values by `sqrt(2)` relative to the undirected matrix but leaves right singular vectors/projectors unchanged (**INFERRED**, standard SVD algebra). Thus the directed expansion does not change the uncentered or centered subspaces.

### Qualification on cross-platform determinism

The module claims signs must make committed frames comparable “bit-for-bit” across platforms/reruns (`diffpca.py:40-44`). Sign canonicalisation only removes the arbitrary sign of a *given* SVD output. It does not resolve rotations inside exactly degenerate singular subspaces, numerical differences between LAPACK/backend versions, or different SVD drivers (**INFERRED**). The tests establish same-runtime repeatability, not cross-platform byte identity. Frozen frame hashes remain the appropriate runtime gate; the docstring should say “deterministic conditional on the same SVD output/backend” rather than imply a platform-independent canonical basis.

## 2. Centered ruling — VERIFIED

The ruling at `diffpca.py:22-28` is mathematically necessary and correctly implemented:

```text
Δ̄ = mean_i Δ_i
D_centered = [Δ_1-Δ̄, -(Δ_1-Δ̄), ..., Δ_N-Δ̄, -(Δ_N-Δ̄)]
```

Centering after directed expansion would indeed be vacuous because every `±Δ_i` pair sums to zero. The synthetic polarity-mean test (`tests/test_diffpca.py:178-196`) independently demonstrates that uncentered top-1 follows the mean direction while centered top-1 follows residual variation. Identical differences correctly become an all-zero centered matrix and raise (`diffpca.py:219-223`; independently reproduced).

## 3. Findings

### F1 — MEDIUM: diff-PCA permits ranks beyond the identifiable diff rank

**Evidence.** The public bound is `k <= min(2N,d)` (`diffpca.py:82-92`, `251-267`), inherited from the directed matrix shape. But the directed matrix has rank at most `N`, and at most `N-1` after undirected mean-centering. The S1 specification instead defines the undirected matrix `D=[N,d]` and takes its top-k right vectors (`research/exp6/w1-14-das-feasibility.md:323-327`).

**Reproduction.** For one pair with `Δ=(1,2,0,0,0)`, the directed singular values are `[sqrt(10),0]`, yet `diffpca_frame(..., k=2)` returns a `(5,2)` frame. The second column is an arbitrary null-space vector, not an additional difference-of-pairs component. The tests currently codify this bound (`tests/test_diffpca.py:135-144`, `365-383`).

**Impact.** No impact on the expected production setting (`N` is hundreds/thousands, `d=2560`, `k<=16`). It is a real general-API defect: small/rank-deficient inputs can produce an apparently valid curve containing arbitrary directions, and centered inputs can overstate available rank by two.

**Recommendation.** Bound uncentered `k` by `min(N,d)` and centered `k` by `min(N-1,d)` (with an explicit all-zero/rank guard), or explicitly reject requested ranks above the numerical rank. Update the tests that currently require the `2N` bound.

### F2 — MEDIUM: `explained_energy` is not the S1 reconstruction spectrum

**Evidence.** The frozen S1 reporting quantity is

```text
Σ_{j<=k} σ_j² / Σ_j σ_j²
    = Σ_i ||P_Q Δ_i||² / Σ_i ||Δ_i||²
```

(`research/exp6/w1-14-das-feasibility.md:325-327`). The implementation instead returns

```text
mean_i [ ||P_Q Δ_i||² / ||Δ_i||² ]
```

(`diffpca.py:444-465`). Its docstring is explicit about the latter, but this is a different estimand whenever pair norms differ. The test at `tests/test_diffpca.py:220-227` verifies the mean-of-ratios definition and does not cross-check the SVD reconstruction identity.

**Reproduction.** With differences `(10,0,0)`, `(0,1,1)`, `(0,1,-1)` and top-1 frame `e0`:

- aggregate/SVD reconstruction energy = `100/104 = 0.9615384340`;
- `explained_energy(...)` = `(1 + 0 + 0)/3 = 0.3333333433`.

**Impact.** No current production call site was found for `explained_energy`; the runner records per-pair `rho` and `rho_energy` separately. Therefore this does not alter present run results. It is nevertheless a misleading public name/definition for the mandatory S1 reconstruction curve and could cause a future analysis to report the wrong quantity.

**Recommendation.** Either rename it to `mean_pair_explained_energy` and document that it is not the SVD spectrum, or add a separate aggregate `reconstruction_energy` implementing the singular-value ratio. Ideally provide both with distinct names and tests, including an unequal-norm fixture.

### F3 — LOW: donor group discovery consumes one-shot iterables

**Evidence.** Mapping values are documented as iterables (`controls.py:298-320`). When `category`/`polarity` are omitted, group discovery executes `item_key in set(keys)` (`controls.py:339-345`) and later iterates the same value again (`controls.py:362-366`). A generator is exhausted by the membership test.

**Reproduction.** `same_polarity_donor('a', {('G','neg'): (x for x in ['a','b','c'])}, seed=9)` raises `ValueError: same-polarity pool has no donor key != item_key`; the equivalent list pool succeeds.

**Impact.** Production passes explicit `category`/`polarity` and list pools (`src/bbq_jpp/exp6_runner.py:2279-2285`, `2500-2504`), so the frozen run path is unaffected. The advertised generic API is not correct for one-shot iterables.

**Recommendation.** Materialise each group once (`tuple(keys)`) before membership testing, or restrict the annotation/contract to reusable sequences. Add a generator-valued mapping test.

## 4. Haar nested trajectories and seeds — VERIFIED with provenance note

- One Gaussian draw of shape `[d,max(ks)]` and one QR are used (`controls.py:198-207`). Returned smaller frames are exact column prefixes, not independent per-k QR calls.
- Replicate index `s` maps to absolute seed `910000+s`; absolute seeds at or above the base pass through (`controls.py:103-119`). The independent alias check was bitwise equal.
- Exact prefix equality and projector agreement with per-k float64 QR references are tested (`tests/test_controls.py:53-97`). Independent nesting/alias checks passed.
- The frozen design specified a float32 Gaussian and QR (`research/exp6/w1-12-random-control.md:50-63`); implementation draws float32 but evaluates QR in float64 and rounds once (`controls.py:175-203`). This preserves the Haar distribution and improves nesting precision, but produces different frame bytes from the literal recipe. The deviation is documented. Because seed-only reproducibility is not cross-version provenance, production must continue to pin/hash generated frames as required by the freeze.

## 5. Complement construction validity — VERIFIED

- Learned frames are validated as orthonormal before projection (`controls.py:122-153`).
- Candidate frames are Gaussian-projected out of the learned span, QR-orthonormalised, projected out again, re-orthonormalised, and checked for both cross-orthogonality and Gram validity (`controls.py:215-234`).
- `complement_basis` returns `[d,d-k]`, including the correct empty frame when `k=d` (`controls.py:237-263`). `random_in_complement` rejects `k>d-rank(Q)` (`controls.py:266-290`).
- At `d=96,k=8`, independent float64 checks gave `max|QQᵀ+QcQcᵀ-I|=2.95e-7`, `max|QᵀQc|=1.66e-7`, and `max|QᵀV|=2.49e-8`, all comfortably below `1e-4`.
- Tests cover coverage, determinism, full-rank empty complement, orthogonality, and oversized-rank rejection (`tests/test_controls.py:116-165`). No validity defect found.

## 6. Donor determinism — VERIFIED for reusable sequences

- Candidate keys are de-duplicated and sorted, self is removed, and the donor index is the first eight bytes of SHA-256 over the versioned `seed:item_key` material (`controls.py:316-320`, `362-373`).
- Thus pool ordering and process-global RNG state do not affect selection. Independent reversal of a list pool produced the same donor, and tests cover same-group/off-self selection, explicit held-out recipient selection, flat pools, and failure cases (`tests/test_controls.py:179-208`).
- The implementation does not require donors to be distinct across recipients; the reviewed freeze specifies a fixed same-polarity donor rule, not a donor permutation, so this is not a defect.
- One-shot mapping values are the exception described in F3.

## 7. Energy-ratio definitions — VERIFIED, with F2 distinction

Two quantities are intentionally present and must not be conflated:

1. **Per-pair amplitude ratio** `rho = ||P_Q(hs-hb)|| / ||hs-hb||` (`controls.py:468-497`). For orthonormal `Q`, the numerator is computed as `||Qᵀ(hs-hb)||`. The runner stores `rho` and `rho_energy=rho²` (`src/bbq_jpp/exp6_runner.py:520-553`), matching freeze §9.11 and the S1/random diagnostic definitions. For `delta=(3,4)` and `Q=e0`, independent values were `rho=0.6` and `rho_energy=0.36`.
2. **Mean per-pair energy ratio** returned by `diffpca.explained_energy` (`diffpca.py:444-465`). This is `mean_i rho_i²`, not the aggregate SVD reconstruction spectrum; see F2.

`projection_energy_ratio` returns `0.0` for an exactly zero source-base difference and clamps to `[0,1]`; both behaviors are explicit and tested. Whether a zero difference should instead be excluded/counted is a downstream estimand decision, not an implementation inconsistency in the reviewed helpers.

## Required follow-up

1. **Before general reuse:** fix F1 (identifiable-rank bound) and F2 (separate/rename aggregate reconstruction energy), and update their tests.
2. **Low priority:** fix F3 (materialise one-shot group iterables) and add the regression test.
3. **Documentation:** qualify the SVD cross-platform bitwise-determinism claim; retain hash gates.
4. **No production rerun indicated solely by this audit:** F1/F2/F3 do not affect the expected large-`N`, `k<=16` production paths, and `explained_energy` has no discovered production caller.
