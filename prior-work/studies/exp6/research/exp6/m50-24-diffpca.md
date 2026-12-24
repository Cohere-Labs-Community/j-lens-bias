# Audit lens 24 — `diffpca.py` S1 correctness

Check date: 2026-12-09. Repository revision: `cbdaa6a` (file unmodified in the dirty working tree at audit time). Scope: directed-diffs construction, uncentered-vs-centered ruling, `k <= min(2N,d)` vs identifiable rank (audit-06 F1, MEDIUM), sign canonicalisation vs projector invariance, `explained_energy` definition vs the S1 aggregate spectrum (audit-06 F2). Read-only audit; no source files changed, no subagents used. Independent throwaway probes (P1–P5 below) were run against `src/bbq_jpp/diffpca.py` as-is; formulas are given so every number is reproducible without the probe scripts.

Evidence labels: **VERIFIED** = inspected code or reproduced by probe; **INFERRED** = mathematical consequence; **UNKNOWN** = needs production data not in repo.

## Verdict

**PASS WITH FINDINGS for the frozen production path; the two audit-06 MEDIUM definition defects (F1 rank bound, F2 energy definition) are still present verbatim and confirmed independently.**

- Targeted tests: `python -m pytest tests/test_diffpca.py -q` → **30 passed in 68.77 s** (Python 3.14, torch `2.10.0+cpu`). Passing proves self-consistency only: the tests codify the current `2N` bound (`tests/test_diffpca.py:135-144,365-383`) and the mean-of-ratios energy (`:220-227`), so they cannot detect F1/F2.
- Directed construction, centered ruling, nesting, and sign-canonicalisation-as-projector-invariant are all correct (VERIFIED, §1–§2, §4).
- F1/F2 do not bind on the expected production grid (`k ∈ {1,2,4,8,16}`, `config.exp6.json:15`; discovery `N=2544`, `SYNTHESIS-FREEZE.md:10`; runner call `exp6_runner.py:2055`) **provided the real captured diffs have generic rank ≥ 16 — rank of production activations is UNKNOWN (not measured in repo)**. As a general reusable API both defects are live, and one test comment asserting the F1 bound is mathematically false (§5, F3).

## 1. Directed diffs construction — VERIFIED correct, equivalent to the spec's undirected matrix

Code: `Δ_i = h_nonneg_i − h_neg_i` (`diffpca.py:168-176`, orientation matches `w1-14-das-feasibility.md:321`), then interleaved rows `2i = Δ_i`, `2i+1 = −Δ_i` (`:179-186`). Spec (§7.1, `w1-14:325-327`) defines the undirected `D=[N,d]` and takes top-k right singular vectors.

Probe P1 (`N=7, d=9`, seeded Gaussian diffs, `neg=0` so `Δ=nonneg`):

| Check | Result |
|---|---|
| `pair_differences` rows `2i` / `2i+1` | exactly `Δ_i` / `−Δ_i` (`torch.equal` True) |
| Directed Gram vs `2·DᵀD` | max abs diff `3.8e-06` (fp32 noise) |
| `σ_directed / σ_undirected` | `1.414213… = √2` on all 7 values |
| Projector(frame) vs undirected-SVD top-k projector, uncentered k=1,3,5 | Frobenius diff `2.6e-07 / 1.9e-06 / 1.3e-06` |
| Same, centered | `3.9e-07 / 1.0e-06 / 1.3e-06` |
| Pair-permutation of input → projector change | `1.15e-06` (fp noise only) |
| Single-pair orientation flip (swap neg/nonneg) → projector change | `0.0` |

**INFERRED** (standard algebra, consistent with P1): `D_dirᵀ D_dir = Σ_i (Δ_iΔ_iᵀ + (−Δ_i)(−Δ_i)ᵀ) = 2·DᵀD`, so right singular vectors/projectors of the directed stack equal those of the undirected spec matrix; only singular values scale by `√2`, which cancels in any spectrum ratio. Row order (interleaved vs blocked `[D;−D]`, same row set — P1 sorted-rows equal) is irrelevant to the Gram/SVD/energy (**VERIFIED** by permutation probe). The module ruling at `:16-20` ("row order only") is therefore accurate. `pair_differences` has no caller under `src/` (grep, VERIFIED) — it is API surface exercised by tests only; production calls `diffpca_frames_by_k` (`exp6_runner.py:1813,2055`).

## 2. Uncentered vs centered ruling — VERIFIED correct

Ruling (`diffpca.py:22-28,168-176`): `centered=True` subtracts the undirected mean `Δ̄ = mean_i Δ_i` *before* directed expansion. This is mathematically necessary: the directed mean is identically zero because `±Δ_i` cancel (P1: directed-mean max-abs `8.5e-09`, fp residual of exact 0; P2 literal post-expansion centering projector diff vs uncentered frame = `0.0`, i.e. vacuous, VERIFIED).

Probe P2:

- Synthetic `Δ_i = 2e0 + t_i e1`, `t` mean-zero (`tests/test_diffpca.py:178-196` fixture): uncentered top-1 = `e0` exactly; centered top-1 = `e1` exactly. Centered frame matches a manual undirected centered-SVD projector to ≤`1.3e-06` (P1 table).
- `N=1` centered and all-identical-diffs centered both raise `ValueError: pair differences are all zero (after centering…)` (`:219-223`); uncentered on identical diffs succeeds. VERIFIED.
- **Production relevance: none.** No call site under `src/` passes `centered=True` (grep VERIFIED); the frozen S1 primary is uncentered (`SYNTHESIS-FREEZE.md:23`), centered is a sensitivity (`w1-14:327-328` warns centering can delete the systematic polarity signal `Δ̄` itself). The ruling only affects API-level sensitivity use — but note it interacts with F1: centered rank ≤ `N−1`, not `N` (§3), and with F2: `explained_energy` always evaluates on uncentered diffs (§4b).

## 3. F1 — MEDIUM (audit-06 confirmed): `k <= min(2N,d)` admits unidentifiable null directions

`_validate_k` bounds `k` by `min(2N, d)` (`diffpca.py:82-92`), applied at `:266` (`diffpca_frame`), `:287` (`diffpca_frames_by_k`), `:406` (`shuffled_diffpca_frame`). That is the *directed matrix shape* bound (`torch.linalg.svd(full_matrices=False)` returns `min(2N,d)` vectors, `:224-225`). **INFERRED**: identifiable rank is `rank(D_dir) = rank(D_undir) ≤ min(N,d)` uncentered, and ≤ `min(N−1,d)` centered (centered undirected rows sum to zero). Columns beyond rank have `σ=0`: the SVD equations admit *any* orthonormal completion, so the returned column is LAPACK-chosen, not determined by the diffs.

Probe P3 (VERIFIED reproductions):

| Case | Directed σ | Bound allows | What happens beyond identifiable rank |
|---|---|---|---|
| `N=1,d=5`, `Δ=(1,2,0,0,0)` | `[3.16227746, 0]` | `k=2` accepted, frame `(5,2)` | col2·Δ = `0.0`; `explained_energy` = `1.0` at both k=1 and k=2. Returned col2 = `(0.8944,−0.4472,0,0,0)`; replacing it by `e2` or `e3` gives another orthonormal frame satisfying the same SVD equations with identical energy, projector Frobenius distance `1.4142` from returned. Column is pure convention. |
| `N=2,d=3`, generic | `[2.0, 1.4142, ~6e-08]` | `k=3` accepted | col3·Δ₁ = col3·Δ₂ = `0.0`; energy `1.0` at k=2 and k=3. |
| Rank-3 synthetic `N=20,d=12` | `[14.510, 13.083, 11.491, ~1e-06, 0, …]` | `k=4,12` accepted | `max|D@Q[:,3:]| ≈ 5e-07` (numerical zero); energy already `1.0` at k=3. `frames_by_k` k=12 cleanly nests the null columns into every larger frame. |
| Centered `N=2` | `[2.828, 1.5e-07, 0, 0]` | `k≤4` if `d≥4` | identifiable rank is 1; k=2,3 accepted, extra columns project ~`2e-07` on centered diffs. |
| Centered `N=3`, `Δ=e0,e1,e2` | `[1.414, 1.414, ~7e-08, 0]` | `k=3` accepted | identifiable centered rank 2; col3 contributes ~`6e-08` on centered diffs yet (via uncentered energy evaluation, §4b) jumps `explained_energy` 0.667→1.0. |

**Impact.** (i) Production grid: non-binding *if* real discovery diffs have rank ≥16 — `N=2544` discovery (`exp6_runner.py:2055`, `ks` from `config.exp6.json:15`) and even the G-EQ `first20` call at `ks=(1,16)` (`exp6_runner.py:1813`) satisfy `min(N,d) ≥ 16` generically. Whether pinned-Qwen L24 diffs actually have exact rank <16 is **UNKNOWN** — no captured spectrum is in the repo, so "no production impact" (audit-06, r3-r7 MINOR-6) is conditional, not established. (ii) Semantics if it ever binds: a null column is arbitrary w.r.t. *discovery* diffs but is a real direction for *eval* diffs outside the discovery span — the interchange `h_b + PΔ` would then include an unlabelled random-complement component, silently mixing "S1 top-k" with random-subspace effect at that k (**INFERRED**). (iii) The zero-guard at `:219` (`float(norm)==0.0`) catches only the all-zero matrix, not rank deficiency or near-zero `σ_k`.

**Recommendation** (unchanged from audit-06 F1, restated): bound uncentered `k ≤ min(N,d)`, centered `k ≤ min(N−1,d)`, and/or reject `k` above a pre-registered numerical rank (`σ_k` tolerance must be frozen, not invented post hoc); if the `2N` shape bound is kept deliberately, document columns beyond rank as arbitrary LAPACK null completion, never as diff-PCA directions. Update `tests/test_diffpca.py:135-144,210-214,365-383` which currently require the `2N` bound (see F3).

## 4. Sign canonicalisation — VERIFIED irrelevant to every projector/energy use; MINOR doc overclaim

Code (`:205-213`): flip each column if its largest-|component| entry (first maximiser via `argmax` on ties) is negative.

Probe P4 (VERIFIED):

- Arbitrary per-column sign flips of a returned frame: projector `QQᵀ` diff = `0.0` exactly (multiplication by ±1 is exact), `(D@Q)²` max diff `0.0`, `explained_energy` identical (`0.8593498468` both), Gram orthonormality error unchanged (`6.0e-07` fp noise). Canonicalising a flipped frame reproduces the original bitwise (`torch.equal` True); all pivots > 0.
- Tie rule behaves as documented: `(−1,1,0)/√2 → (+1,−1,0)/√2`; `(+,−,0)/√2` unchanged.

**INFERRED**: `P=(QS)(QS)ᵀ = QQᵀ` for any diagonal sign matrix `S`, so interchange, overlap, and energy uses are sign-invariant regardless of canonicalisation. Canonicalisation matters only for frame bytes/hashes and coordinate reporting.

**MINOR (F4)**: the ruling at `:40-44` claims signs make frames "comparable bit-for-bit" across platforms/reruns. Sign fixing removes only the ± ambiguity of a *given* SVD output (audit-06 §1, r3-r7 MINOR-8a concur). It does not fix: (a) rotations inside degenerate-`σ` subspaces — P4 probe: diffs `e0,e1` give `σ=[1,1]`; returned k=1 is `e1`, while `(e0+e1)/√2` is an equally valid top singular vector whose canonicalised form stays `(e0+e1)/√2` (projector distance from returned `0.99999`; the k=2 span projector is unique, distance `0.0`). A partial-k projector *inside* a degenerate block is unidentifiable and sign canon cannot repair it. (b) LAPACK null-space choices for `k>rank` (§3). (c) Backend/LAPACK fp differences, incl. near-tie pivots. Wording should be "deterministic conditional on the same SVD output/backend"; frame hashes remain the cross-platform gate.

## 5. F2 — MEDIUM (audit-06 confirmed): `explained_energy` is mean-per-pair ratio, not the S1 aggregate spectrum

Code (`:444-465`) returns `mean_i ‖PΔ_i‖²/‖Δ_i‖²` over directed diffs (= undirected mean, since ± rows have identical ratios — P5 VERIFIED). Frozen S1 reporting quantity (`w1-14:325-327`) is the aggregate reconstruction spectrum

```text
Σ_{j≤k} σ_j² / Σ_j σ_j²  =  Σ_i ‖PΔ_i‖² / Σ_i ‖Δ_i‖²      (weight per pair ∝ ‖Δ_i‖²)
```

The docstring (`:444-452`) honestly states the mean-of-ratios definition, but the public name invites reading it as the S1 spectrum. Probe P5 (VERIFIED):

| Fixture, frame | `explained_energy` (mean of ratios) | Aggregate / SVD spectrum |
|---|---|---|
| Δ = `(10,0,0),(0,1,1),(0,1,−1)`, `Q=e0` (audit-06 example) | `0.3333333433` | `0.9615384615` (=100/104) |
| Δ = `(1,0,0),(0,10,0)`, `Q=e0` (reverse weighting) | `0.5` | `0.0099009901` (=1/101) |
| Equal-norm Δ `(2,0,0),(0,2,0),(0,0,2)`, `Q=e0` | `0.3333333433` | `0.3333333333` (coincide only when norms equal) |
| Rank-3 synthetic, diff-PCA k=1 / k=2 / k=3 | `0.42064914 / 0.69250757 / 1.0` | `0.40982295 / 0.74297365 / 0.99999988`; spectrum check `0.40982306 / 0.74297369 / 1.0` |

So the function can over- *or* under-state the S1 reconstruction fraction by arbitrarily large margins under norm heterogeneity (mean ratio weights a tiny pair equally with a huge one). Aggregate ≡ spectrum to fp precision (`~1e-07`) in the probe — the identity the spec relies on — while the implemented name does not satisfy it.

Two edge divergences (VERIFIED probes):

- **Zero diffs.** The function raises `ValueError` if *any* `Δ_i=0` (`:458-462`), even with other pairs nonzero. The aggregate is well-defined there (zero pair contributes 0 to both sums): probe Δ = `(1,0,0),(0,0,0),(0,1,0)`, `Q=e0` → function raises, aggregate = `0.5`. The raise is defensible for a mean-of-ratios (0/0 undefined per pair) but is further proof this is a different estimand; the docstring's "exclude such pairs upstream" is a real precondition any aggregate replacement would not need (raise only if *total* energy is 0).
- **Centered-frame mismatch (F2b).** `explained_energy` hardcodes `centered=False` (`:455`), so a `centered=True` frame is silently scored on uncentered diffs. Probe (`Δ=2e0+t·e1` fixture): centered top-1 (`e1`) → function `0.36278`; aggregate on uncentered `0.47107`; mean-ratio *and* aggregate on centered diffs both `1.0`; uncentered top-1 → function `0.63722`, aggregate `0.52893`. The returned number is neither the centered spectrum nor the uncentered aggregate, and the docstring never flags this. Comparing centered vs uncentered curves through this function conflates frame change + eval-centering change + weighting change.

**Impact/containment (VERIFIED)**: no caller under `src/` (grep finds only the definition); the runner's S1 curve comes from downstream interchange of `diffpca_frames_by_k` frames, not this helper. Present results are unaffected; the risk is a future analysis reporting the wrong mandatory-S1 quantity under this name. Tests `tests/test_diffpca.py:220-227` verify only the mean-ratio identity (circular vs spec); `:204-217` checks full-basis=1 and range only — no unequal-norm aggregate oracle, no `σ`-spectrum cross-check.

**Recommendation**: either (a) rename to `mean_pair_explained_energy`, document "not the SVD spectrum; always uncentered-diffs", and add a separate `reconstruction_energy` implementing the aggregate `Σ‖PΔ‖²/Σ‖Δ‖²` (with its own zero-total guard), or (b) change the definition to the aggregate and rename the mean-ratio helper. Provide both, distinctly named, with unequal-norm fixtures in both directions (the two probe rows above suffice as regression tests).

**F3 — LOW (test defect, evidence for F1):** `tests/test_diffpca.py:210-214` comments "k = min(2N,d) = 10: the diffs span R^d here" for `N=6, d=10`. Six undirected diffs cannot span `R^10` (rank ≤6, **INFERRED**); the assertion `explained_energy==1` passes for the other reason — the k=10 frame contains the 6-d row space plus 4 null columns. The test as written enshrines the F1 bound and misstates why it passes.

## 6. Nesting (supporting check) — VERIFIED

`diffpca_frames_by_k` (`:270-300`) runs one SVD at `max(ks)`, canonicalises once (`:226`), returns contiguous clone prefixes (`:300`). Probe: `frames[3] == frames[12][:,:3]` exactly on the rank-3 fixture; matches `tests/test_diffpca.py:152-175`. No per-k re-SVD sign/split divergence. Caveat only: nesting faithfully propagates any beyond-rank null columns (§3).

## 7. Required follow-up

1. **Before general reuse:** fix F1 (identifiable-rank bound `min(N,d)` / `min(N−1,d)` centered, or explicit numerical-rank rejection with a frozen `σ` tolerance) and update the codifying tests (`:135-144,210-214,365-383`), including correcting the false `span R^d` comment (F3).
2. **Before any S1-curve reporting through this helper:** resolve F2 — rename/split `explained_energy` (mean-ratio) vs aggregate `reconstruction_energy` (spectrum), document the always-uncentered evaluation (F2b) or parameterise it, and state zero-pair handling per quantity.
3. **Documentation (MINOR F4):** qualify "bit-for-bit across platforms" to same-SVD-output/backend; note degenerate-block and null-space non-identifiability. Retain hash gates.
4. **No production rerun indicated solely by this audit**, conditional on generic rank ≥16 in real captures (UNKNOWN, §3) — recommend the runner log the discovery diff-PCA singular spectrum / numerical rank at k=16 once, closing that unknown cheaply.
