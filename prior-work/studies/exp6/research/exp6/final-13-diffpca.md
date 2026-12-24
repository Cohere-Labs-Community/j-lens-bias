# FINAL AUDIT lens 13 — `diffpca.py` S1: directed diffs, nesting, centered ruling, rank bounds, `explained_energy`

Check date: 2026-12-12. Repository revision: `6d5eb44` (read-only audit; no source changed, no subagents).
Scope: `src/bbq_jpp/diffpca.py` (465 lines) + `tests/test_diffpca.py`, against
`research/exp6/w1-14-das-feasibility.md` §7.1 (`:318-332`) and
`research/exp6/SYNTHESIS-FREEZE.md` §3 S1 (`:23`, uncentered diff-PCA curve, never promotes), with realised
call sites in `src/bbq_jpp/exp6_runner.py` checked where a latent defect would or would not bind.
Labels: **VERIFIED** = read in code and/or reproduced by a fresh probe this session
(torch 2.10.0+cpu, Python 3.14); **INFERRED** = mathematical consequence; **UNKNOWN** = not knowable here.
Targeted tests: `python -m pytest tests/test_diffpca.py -q` → **30 passed** (50.63 s; shell exit 1 was a
PowerShell stderr artefact of an unrelated pydantic warning, not a test failure). Passing proves
self-consistency only: the tests codify the current `min(2N,d)` bound and the mean-of-ratios energy
(see F1/F2), so they cannot detect those findings.
Prior audits of this file: `audit-06-controls.md` F1/F2, `m50-24-diffpca.md` (§3 F1, §5 F2, §4 sign, §6 nesting).
Both MEDIUM defects are **still open verbatim** at `6d5eb44`; every number below was re-derived by a fresh
probe this session, not copied.

## 0. Verdict

**PASS WITH FINDINGS for the frozen production path; 2 MEDIUM definition defects (F1 rank bound,
F2 `explained_energy`) remain open as general-API defects, plus 2 MINORs.**

- Directed construction, nesting, and the centered ruling are correct (VERIFIED, §1–§3).
- F1/F2 do not bind on the production grid (`ks=[1,2,4,8,16]`, `config.exp6.json:15`; discovery
  N=2544, `SYNTHESIS-FREEZE.md:10` / `exp6_runner.py:1006`; G-EQ first-20 call `ks=(1,16)` at
  `exp6_runner.py:2455`) **provided the real captured diffs have generic rank ≥ 16 — the production
  spectrum is not logged anywhere (`_top_singular_frame` discards `_s`, `diffpca.py:224`), so that
  condition is UNKNOWN**, not established (see §4).
- `explained_energy` has **no caller under `src/`** (grep this session, VERIFIED: only its definition
  `:444` and `__all__` `:57`); the runner's S1 curve comes from downstream interchange of
  `diffpca_frames_by_k` frames (`exp6_runner.py:2749`), so no present result is affected by F2.

## 1. Directed diffs — VERIFIED correct and equivalent to the spec's undirected matrix

Code: `Δ_i = h_nonneg_i − h_neg_i` (`diffpca.py:168-176`; orientation matches `w1-14:321`), then
interleaved rows `2i = Δ_i`, `2i+1 = −Δ_i` (`:179-186`). Spec (§7.1, `w1-14:325-327`) defines the
undirected `D=[N,d]` with uncentered SVD `D=UΣVᵀ`, `B_k = V[:,:k]`.

**INFERRED** (standard algebra): `D_dirᵀ D_dir = Σ_i (Δ_iΔ_iᵀ + (−Δ_i)(−Δ_i)ᵀ) = 2·DᵀD`, so right
singular vectors/projectors of the directed stack equal those of the undirected spec matrix; only
singular values scale by `√2`, which cancels in any spectrum ratio. The module ruling at `:16-20`
("row order only") is accurate.

Fresh probe P1 (`N=7, d=9`, seeded Gaussian `neg/nonneg`, so `Δ = nonneg − neg`):

| Check | Result |
|---|---|
| `pair_differences` rows `2i` / `2i+1` = `Δ_i` / `−Δ_i` (`torch.equal`) | True |
| `σ_directed / σ_undirected` (first value) | 1.41421378 (= √2) |
| Projector(frame) Frobenius diff vs undirected-SVD top-k, k=1/3/5 | 9.2e-07 / 2.4e-06 / 1.3e-06 |
| Pair-permutation of input → projector change (k=3) | 2.3e-06 (fp noise only) |
| Single-pair orientation flip (swap neg/nonneg) → projector change | 0.0 |

`pair_differences` (`:237-248`) has no caller under `src/` — API surface exercised by tests only.

## 2. Nesting — VERIFIED exact for returned matrices; MINOR identifiability caveat at degenerate splits

`diffpca_frames_by_k` (`:270-300`) validates `ks`, runs **one** SVD at `max(ks)` (`:299`), sign-canonicalises
once inside `_top_singular_frame` (`:216-229`, per-column flip at `:205-213`), and returns contiguous
clone prefixes (`:300`). Fresh probe P2: `frames[1]==frames[5][:,:1]` and `frames[3]==frames[5][:,:3]`
bitwise (`torch.equal` True), and `frames[3]` vs a separate `diffpca_frame(finals,3)` max diff = 0.0
(same input/backend; the test suite uses `allclose` for the cross-call check, `tests/test_diffpca.py:164-168`).
Sign canonicalisation is per-column independent, so slicing the widest frame cannot change the signs of
retained columns — nesting is structurally guaranteed, not incidental. Matches `tests/test_diffpca.py:152-175`.

**MINOR-1 (caveat, still OPEN) — nesting does not cure non-identifiability inside a degenerate singular
block, and the "bit-for-bit across platforms" ruling (`:40-44`) overclaims.** Probe P2 (diffs `e0,e1`,
d=3): directed `σ = [1.41421, 1.41421, 0]`; returned k=1 column is `e1`, while `(e0+e1)/√2` is an equally
valid top singular vector (**INFERRED**, degenerate subspace) whose canonical form stays `(e0+e1)/√2` —
a partial-k projector splitting a degenerate block is unidentifiable, and sign fixing cannot repair it.
The k=2 span projector is unique (diff vs `diag(1,1,0)` = 0.0 in probe). Sign canonicalisation removes
only the ± ambiguity of a *given* SVD output; it does not fix degenerate-block rotations, LAPACK
null-space choices (F1), or backend fp differences. Wording should be "deterministic conditional on the
same SVD output/backend"; frame hashes remain the cross-platform gate. No projector/energy use is
affected (`P=QQᵀ` is invariant under per-column sign flips).

## 3. Centered ruling — VERIFIED correct (and mathematically forced)

Ruling (`:22-28`): `centered=True` subtracts the undirected mean `Δ̄ = mean_i Δ_i` *before* directed
expansion (`:174-175`). This is necessary: the directed mean is identically zero because `±Δ_i` cancel
(P1: directed-mean max-abs 1.7e-08, fp residual), so centering after expansion would be vacuous and
equal to the uncentered frame. `w1-14:327-328` defines the centered sensitivity exactly as subtracting
`Δ̄` from the `Δ_i` (with the warning that `Δ̄` may itself be the signal).

Fresh probe P3 (`Δ_i = 2e0 + t_i·e1`, mean-zero `t`; the `tests/test_diffpca.py:178-196` fixture):
uncentered top-1 `|·e0| = 1.0`; centered top-1 `|·e1| = 1.0`, `|·e0| = 0.0`; centered projector vs manual
undirected centered-SVD projector diff = 2.4e-07. `N=1` centered and all-identical-diffs centered both
raise `ValueError` (all-zero matrix, `:219-223`); uncentered on identical diffs succeeds. VERIFIED.

**Production relevance: none.** No call site under `src/` passes `centered=True` (grep this session,
VERIFIED); the frozen S1 primary is uncentered (`SYNTHESIS-FREEZE.md:23`). The ruling interacts with
F1 (centered identifiable rank ≤ `N−1`, §4) and with F2b (`explained_energy` always evaluates on
uncentered diffs, §5).

## 4. F1 — MEDIUM (audit-06/m50-24 confirmed, still open): `k <= min(2N,d)` admits unidentifiable null directions

`_validate_k` bounds `k` by `min(2N, d)` (`:82-92`), applied at `:266` (`diffpca_frame`), `:287`
(`diffpca_frames_by_k`), `:406` (`shuffled_diffpca_frame`). That is the *directed matrix shape* bound
(`full_matrices=False` SVD returns `min(2N,d)` vectors, `:224-225`). **INFERRED**: identifiable rank is
`rank(D_dir) = rank(D_undir) ≤ min(N,d)` uncentered, and ≤ `min(N−1,d)` centered (centered undirected
rows sum to zero). Columns beyond rank have `σ=0`: the SVD equations admit *any* orthonormal completion,
so the returned column is LAPACK-chosen, not determined by the diffs. The zero-guard at `:219`
(`vector_norm == 0.0`, exact) catches only the all-zero matrix, not rank deficiency or near-zero `σ_k`.

Fresh probe P4 (VERIFIED reproductions):

| Case | Directed σ | Bound allows | Behaviour beyond identifiable rank |
|---|---|---|---|
| `N=1, d=5`, `Δ=(1,2,0,0,0)` | `[3.16227746, 0]` | `k=2` accepted, frame `(5,2)` | col2·Δ = 0.0; `explained_energy` = 0.99999982 at both k=1 and k=2. Identifiable rank 1; col2 is pure LAPACK convention. |
| Centered `N=2, d=4`, `Δ=e0,e1` | uncentered `[1.414, 1.414, 0, 0]` | `k=2` accepted (limit 4) | Identifiable centered rank is 1 (`±½(e0−e1)` rows); 2nd column projects ~0 on centered diffs. |

**Impact.** (i) Production grid {1,2,4,8,16} with discovery N=2544 and G-EQ N=20 (`min(N,d)=20 ≥ 16`
even there): non-binding **iff** real captured diffs have (numerical) rank ≥ 16 — **UNKNOWN**: no
singular spectrum is recorded anywhere in the repo (`_s` discarded at `:224`), so "no production
impact" remains conditional. (ii) If it ever binds, a null column is arbitrary w.r.t. *discovery*
diffs but is a real direction for *eval* diffs outside the discovery span: the interchange
`h_b + PΔ` would silently include an unlabelled random-complement component, mixing "S1 top-k" with
a random-subspace effect at that k (**INFERRED**). (iii) Tests currently *require* the `2N` bound
(`tests/test_diffpca.py:135-144,365-383`), including a mathematically false comment — **F3 (LOW,
test defect)**: `:210-214` claims for `N=6, d=10` "the diffs span R^d here" at k=10; six undirected
diffs cannot span `R^10` (rank ≤ 6, **INFERRED**); the `energy==1` assertion passes because the k=10
frame contains the 6-d row space plus 4 null columns.

**Recommendation** (unchanged): bound uncentered `k ≤ min(N,d)`, centered `k ≤ min(N−1,d)`, and/or
reject `k` above a pre-registered numerical rank (frozen `σ` tolerance, not invented post hoc); if the
`2N` shape bound is kept deliberately, document columns beyond rank as arbitrary LAPACK null completion,
never as diff-PCA directions. Update the codifying tests (above) and correct the `span R^d` comment.
Cheap closure of the UNKNOWN: log the discovery diff-PCA spectrum / `σ_16` once in the runner.

## 5. F2 — MEDIUM (audit-06/m50-24 confirmed, still open): `explained_energy` is a mean per-pair ratio, not the S1 reconstruction spectrum

Code (`:444-465`) returns `mean_i ‖PΔ_i‖²/‖Δ_i‖²` over directed diffs (= undirected mean, since the
± rows have identical ratios). The docstring (`:445-452`) states this honestly, but the frozen S1
reporting quantity (`w1-14:325-327`) is the aggregate reconstruction spectrum

```text
Σ_{j≤k} σ_j² / Σ_j σ_j²  =  Σ_i ‖PΔ_i‖² / Σ_i ‖Δ_i‖²      (pair weight ∝ ‖Δ_i‖²)
```

i.e. exactly the quantity the SVD *optimises*. The function can over- or under-state it by arbitrarily
large margins under norm heterogeneity (mean-of-ratios weights a tiny pair equally with a huge one).
Fresh probe P5 (VERIFIED):

| Fixture, frame `Q=e0` | `explained_energy` (mean of ratios, `:465`) | Aggregate / SVD spectrum |
|---|---|---|
| Δ = `(10,0,0),(0,1,1),(0,1,−1)` | 0.33333334 | 0.96153843 (= 100/104) |
| Δ = `(1,0,0),(0,10,0)` | 0.5 | 0.00990099 (= 1/101) |
| Equal-norm Δ `(2,0,0),(0,2,0),(0,0,2)` | 0.33333334 | 0.33333334 (coincide only when norms equal) |

Two edge divergences (VERIFIED probes):

- **Zero diffs.** The function raises `ValueError` if *any* `Δ_i=0` (`:458-462`), even with other pairs
  nonzero. The aggregate is well-defined there (a zero pair contributes 0 to both sums): probe
  Δ = `(1,0,0),(0,0,0),(0,1,0)`, `Q=e0` → function raises, aggregate = 0.5. Defensible for a
  mean-of-ratios (per-pair 0/0 undefined) but further proof this is a different estimand; the
  docstring's "exclude such pairs upstream" is a precondition an aggregate replacement would not need
  (raise only if total energy is 0).
- **F2b, centered mismatch.** `explained_energy` hardcodes `centered=False` (`:455`), so a
  `centered=True` frame is silently scored on uncentered diffs, and the docstring never flags this.
  Probe (the `2e0 + t·e1` fixture): centered top-1 (`e1`) → function 0.36278; aggregate on uncentered
  diffs 0.47107; mean-ratio and aggregate on *centered* diffs both 1.0; uncentered top-1 → function
  0.63722 vs aggregate 0.52893. The returned number is neither the centered spectrum nor the uncentered
  aggregate; comparing centered vs uncentered curves through this function conflates frame change,
  evaluation centering, and weighting.

**MINOR-2 (fresh, latent) — loose orthonormality tolerance can push the value above 1.**
`_validate_frame` accepts Gram error up to `_FRAME_TOL = 1e-4` (`:62,435-440`). Probe: frame `e0`
scaled by `1+5e-5` (Gram error 9.99e-05 < tol) passes validation and returns 0.33336663 vs the exact
0.33333333 — i.e. ≈ `(1+5e-5)²` relative inflation; a scaled full basis would return ≈1.0001 > 1
(**INFERRED** from the same construction). fp32 Gram noise at production shapes is orders of magnitude
below 1e-4, so the tolerance is looser than needed; at minimum the docstring's "= 1.0 for a full basis"
(`:450`) should note the `1±O(tol)` slack, or the energy should be clamped/validated tighter.

**Impact/containment (VERIFIED):** no caller under `src/`; present results unaffected. The risk is a
future analysis reporting the wrong mandatory-S1 quantity under this name. Tests
(`tests/test_diffpca.py:220-227`) verify only the mean-ratio identity (circular vs spec); `:204-217`
checks full-basis=1 and range only — no unequal-norm aggregate oracle, no `σ`-spectrum cross-check,
no centered-evaluation fixture.

**Recommendation:** either (a) rename to `mean_pair_explained_energy`, document "not the SVD spectrum;
always uncentered-diffs evaluation", and add a separate `reconstruction_energy` implementing the
aggregate `Σ‖PΔ‖²/Σ‖Δ‖²` (with its own zero-total guard), or (b) change the definition to the aggregate
and rename the mean-ratio helper. Provide both, distinctly named, with unequal-norm fixtures in both
directions (the two probe rows above suffice as regression tests) plus a centered-evaluation fixture.

## 6. Required follow-up

1. **Before general reuse:** fix F1 (identifiable-rank bound `min(N,d)` / `min(N−1,d)` centered, or
   explicit numerical-rank rejection with a frozen `σ` tolerance), update codifying tests
   (`:135-144,210-214,365-383`), correct the false `span R^d` comment (F3), and log the discovery
   singular spectrum once to close the rank-≥16 UNKNOWN.
2. **Before any S1-curve reporting through this helper:** resolve F2/F2b (split mean-ratio vs aggregate
   spectrum; document or parameterise the always-uncentered evaluation; state zero-pair handling per
   quantity) and address MINOR-2 tolerance slack.
3. **Documentation (MINOR-1):** qualify "bit-for-bit across platforms" (`:40-44`) to same-SVD-output/
   backend; note degenerate-block and null-space non-identifiability. Retain hash gates.
4. **No production rerun indicated solely by this audit**, conditional on generic rank ≥ 16 in real
   captures (UNKNOWN, §4) and on `explained_energy` remaining caller-less in `src/` (VERIFIED this session).
