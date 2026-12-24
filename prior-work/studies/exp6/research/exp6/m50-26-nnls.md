# Audit lens 26 — `overlap.py` NNLS cone + shared Haar null + spectrum energy-rank

Check date: 2026-12-09. Read-only audit (no code edited, no subagents); the only file written by this lens is this report. Probes were run from a scratch script outside the repo against the working-tree snapshot below.

Evidence labels: **VERIFIED** = reproduced by an independent probe in this audit; **INFERRED** = consequence of verified behavior; **UNKNOWN** = needs run artifacts not audited here.

## Snapshot integrity (concurrent-edit record)

- **VERIFIED** `src/bbq_jpp/overlap.py`: 45404 bytes, SHA256 `BEF0646897CCCCC19799DF819B81FC12FBB1257C61FB99D401C689A9D6EC7203`, mtime `2026-12-09T15:00:42Z`.
- The same hash and mtime were re-read after a mid-audit server restart: **no F7 edit landed during this audit** (file unchanged start→finish).
- The snapshot is the *working tree*, not HEAD (`5a93f76`): `git diff` shows the uncommitted F7 change is confined to `orthonormalize_atoms` (greedy re-orthogonalization replacing unpivoted-QR diagonal rule). The three functions audited here (`cone_capture_2atom`, `shared_haar_null`/`haar_null_recall`, `j_spectrum_report`) are byte-identical to HEAD in that diff.
- Repo tests (targeted rerun): `pytest tests/test_overlap.py -k "cone_capture or spectrum"` → **20 passed** (41 deselected, 11.89 s). The full shared/Haar test subset was not re-run to completion in this lens (interrupted by the restart); the independent probes below cover those claims directly.

## Verdict

**PASS in the intended production domain; two MINOR robustness defects outside it.** Active-set NNLS, the shared-draw null (including the variance trap), and the 90%-energy rank are all correct for unit-scale atoms/frames and ordinary conditioning — verified against independent implementations, not just the repo's own tests. The defects are (a) Gram-matrix squaring in the NNLS path, which loses accuracy for near-antiparallel atoms and breaks at extreme finite scales, and (b) unscaled squaring in the spectrum path, which overflows/underflows at extreme finite scales. Neither affects the primary span-overlap statistic; cone capture is the secondary S3 measure. Whether any real atom pair/Jacobian approaches the failing regimes is **UNKNOWN** without artifacts.

## 1. NNLS cone capture (`cone_capture_2atom`, `overlap.py:947-1080`) — VERIFIED correct in-domain

Method: per-column capture compared against (i) `scipy.optimize.nnls` (Lawson–Hanson, direct residual `‖u−Va‖²`), (ii) exhaustive subset enumeration with direct residuals via `lstsq` on `V` subsets, and (iii) a dense 801×801 grid over `a≥0` on a subset. All probes use the function's own mean-over-nonzero-columns convention.

| Stratum | n | Result |
|---|---|---|
| General random (`d∈{2,3,8,16,64}`, ≤6 cols, non-unit `V`/`U`) | 300 trials | max \|got−scipy\| = **1.11e-15**; max \|got−enum\| = 1.11e-15 |
| Near-parallel same-sign atoms (cos up to `1−1e-12`) | 100 trials | max \|got−scipy\| = **7.1e-14** |
| Near-antiparallel atoms (cos −0.9…−0.999999) | 60 trials | max \|got−scipy\| = **9.3e-11** (mean over columns; single-column sweep below shows where this grows) |
| Identical / opposite / zero-first / zero-second / both-zero atoms | 6 cases | exact match with scipy (0.0 diff) |
| c5 counterexample (cos=0.999, `q∝v1−1.5v2`) | 1 | got **0** = scipy = grid; clipped-pinv proxy = **3.95** (impossible >1), confirming the docstring regression claim at `:971-976` |
| Grid cross-check subset | 30 trials | max diff 3.4e-6, consistent with grid step |
| Zero `U` columns mixed in | 1 | `(1.0, 2)` — skipped and counted, matches scipy over valid columns |

Mechanics verified: enumeration over `{}`, `{1}`, `{2}`, `{1,2}` with per-set re-solves (`:1040-1074`), feasibility tolerance `1e-12` relative with clipping, zero-atom singletons skipped (`:1042`), singular-Gram `lstsq` fallback (`:1061`), capture clipped to `[0,1]` (`:1076`). **INFERRED:** the solver is a correct exact NNLS for 2 variables wherever the Gram matrix retains the geometry (see finding m1 for where it does not).

Probe artifact noted and resolved: on disparate atom scales (1e-10 vs 1e10) the probe's own direct-enumeration differed from both the function and scipy by 0.167, because `lstsq`'s default `rcond` truncates the small atom. Function vs scipy agreed to 5.6e-17 there — counted as evidence *for* the function.

### MINOR m1 — Gram squaring limits the NNLS path (conditioning and extreme finite scales)

`cone_capture_2atom` forms `gram = VᵀV` and `b = VᵀU` (`:1033-1034`), solves via the Gram inverse (`:1056-1059`) or `lstsq(gram, b)` (`:1061`), and computes residuals in Gram form (`:1066-1071`). Squaring loses half the digits and the small singular direction when atoms are near-parallel:

- **VERIFIED** near-antiparallel sweep (`v2 = −√(1−s²)e₁ + s·e₂`, `u = e₂`, true capture 1, true `a ≈ (1/s, 1/s)`): error stays 0 through `s=1e-6`, then **8.4e-3 at s=1e-7** and **capture 0 vs scipy 1.0 at s=1e-8** (cos = −1+5e-17). At that point `det = 1−cos² ≈ 1e-16` falls below the `1e-14·det_scale` closed-form threshold (`:1056`), the `lstsq` fallback truncates the cancelling direction, and `g01` itself rounds to exactly −1 — the Gram matrix no longer contains `s`. Same-sign near-parallel cases are rescued by the singleton candidates (errors ≤1e-16 in the sweep).
- **VERIFIED** finite extreme scales (unit atoms scaled by `sv`, expected mean capture 0.5): correct at `1e±150` and `1e-154`, but **crashes with `LinAlgError: SVD did not converge`** at `sv ≥ 1e155` (Gram overflow → inf/nan into `lstsq`), and **silently wrong** at `sv ≤ 1e-155` (0.333 at 1e-155/1e-160, 0.0 at 1e-170…1e-200; Gram underflow makes every candidate infeasible/empty). Finite inputs, no exception in the underflow branch.

**INFERRED impact:** production atoms are unit-scale and (presumably) not within `s<1e-7` of antiparallel, so this is an API-robustness defect, not evidence of wrong Exp-6 numbers. **UNKNOWN:** the actual cos distribution of Exp-1 atom pairs. **Suggested fix (not applied):** column-normalize `V` before forming the Gram (cone is scale-invariant per ray), and compute the both-active residual directly as `‖u − Va‖²`; or solve the 2-var problem on `V` directly. Add the `s=1e-8` antiparallel and `sv=1e±160` cases as regressions.

## 2. Shared-draw Haar null (`shared_haar_null`, `overlap.py:425-596`) — VERIFIED, trap handled correctly

Method: analytic covariance prediction `Cov(S_i,S_j) = 2B₀[tr(P_iP_j) − r_i r_j/d]`, `B₀ = k(d−k)/[d(d−1)(d+2)]` (w1-10 §4.3), an independent explicit per-replicate loop (one QR draw applied frame-by-frame), and `haar_null_recall` for the single-frame marginal.

- **Variance trap — VERIFIED.** 16 identical frames (`d=128,k=8,r=2,B=8000`): MC var `4.514e-04` vs single-frame theory `4.472e-04` (ratio 1.010) and vs naive `Var/N` ratio **16.15×** — averaging identical frames buys nothing, exactly as documented (`:444-455`). The implementation never divides by `N`; it stacks count-weighted blocks into one matrix (`:551-558`) so one shared draw per replicate is applied to all frames.
- **VERIFIED** mixed repeats (3×A, 2×B, 1×C; `d=64,k=4,B=20000`): MC var `3.3488e-04` vs covariance theory `3.3626e-04` (ratio 0.996); naive `Var/N` would be 2.30× too small.
- **VERIFIED** 8 distinct random frames: MC/theory = 1.003, MC/naive = 0.975 (cross-covariances near zero on average, as w1-10 predicts). Varying `r_i ∈ {1,2,3}`: MC/theory = 1.002, mean matches `k/d`.
- **VERIFIED** explicit independent loop reproduces the function's draws (identical mean/var at `B=4000`, same seed); chunk-size invariance is exact (max diff 0.0 for chunk 1/7/256 at `B=137`); frame-permutation invariance to 4.2e-17; `k=d` gives mean 1, var ~1e-33; `haar_null_recall` MC var matches `Var(S)/r²` theory (8.775e-04 vs 8.737e-04).

### MINOR m2 — orthonormality precondition is unchecked (carried from audit-07 m1, still present)

Both `subspace_overlap` (`:269-320`) and `shared_haar_null` document orthonormal frames as a precondition (`:274-278`, `:475-476`) but never check it, and clipping hides violations:

- **VERIFIED** `subspace_overlap(2e₁, e₁)` returns `S=1.0`, recall 1.0 (singular values clipped at `:302`; literal projector trace would be 4).
- **VERIFIED** `shared_haar_null([2Qv])` returns mean 0.487 vs theory `k/d=0.125`, with draws clipped to 1.0 (`:572`) masking the ×4 inflation; a zero-column `Qv` frame is silently accepted and biases the mean recall toward 0.

Severity stays MINOR because the precondition is documented and upstream code orthonormalizes. **Suggested fix:** validate `QᵀQ≈I` (or at least column norms/rank > 0) under a frozen tolerance before clipping.

### NIT m3 — `n_distinct_frames` counts byte-identical frames, not distinct spans

**VERIFIED:** 4 rotated bases of the same span report `n_distinct_frames=4`. The MC variance is still correct (each block contributes the same `‖UᵀQv‖²`, stacked weighting is exact; var/single = 0.984), so this is reporting/efficiency semantics only (`:542-550` dedup key is `qv.tobytes()`). Note `aggregate_overlap`'s distinct grouping is by atom-pair key (`:604-637`), which is the correct distinct-frame notion for the primary statistic.

## 3. Spectrum energy-rank (`j_spectrum_report`, `overlap.py:859-939`) — VERIFIED in-domain; MINOR scale defect

- **VERIFIED** against brute force from the sorted singular values: identity-8 → `energy_rank_90=8` (7/8 = 87.5% < 90%), rank-1 → 1, zero → 0 (effective rank 0, condition inf), two-dominant → 2, exponential decay → 4, and the exact-90% tie `[√0.9, √0.1]` → **1** (the `>=` in `:913-915` takes the smallest qualifying `r`, correct). 20/20 randomly rotated spectra match brute force. Effective rank (participation ratio, `:904`), top-16/128 energy fractions, and condition number all match independent recomputation. Scale invariance verified at `1e±100` and `1e±150` (energy 2, eff 1.679321, cond 30 for `diag(3,1,0.1)·s`).
- The docstring correctly states participation ratio is not a numerical rank (`:876-887`) — the earlier interpretation risk is closed.

### MINOR m4 — unscaled squaring breaks at extreme finite scales (carried from audit-07 m2, sharpened)

`j_spectrum_report` squares singular values without scaling (`:902-904`, `:912`):

- **VERIFIED** overflow: `diag(3,1,0.1)·1e154` and above raise `OverflowError: (34, 'Result too large')` from `sum_sigma**2` (after a NumPy overflow warning in `sig**2`).
- **VERIFIED** underflow (new in this lens): at scale `1e-170`, `sig²` underflows to 0, so the function returns `energy_rank_90=0`, `effective_rank=0`, `frac_energy=0` — silently wrong for a nonzero matrix — while `condition` (an unscaled ratio) still returns the correct 300. The partially-sane output makes this more dangerous than the crash.

**Suggested fix (not applied):** scale `sig` by `sigma_max` before all squared sums (all reported quantities except the raw singular values are scale-invariant). Production Jacobians are presumably O(1)-scaled, so impact is API robustness; **UNKNOWN** without artifacts.

## Summary of findings

| ID | Severity | Claim | Label |
|---|---|---|---|
| m1 | MINOR | Gram-form NNLS: antiparallel `s≲1e-7` error grows (0 vs 1 at `s=1e-8`); finite `V` scales ≥1e155 crash, ≤1e-155 silently wrong | VERIFIED |
| m2 | MINOR | Orthonormality precondition unchecked; clipping masks violations in `subspace_overlap`/`shared_haar_null` (audit-07 m1 carryover) | VERIFIED |
| m3 | NIT | `shared_haar_null` `n_distinct_frames` is byte-identity, not span-identity; variance unaffected | VERIFIED |
| m4 | MINOR | `j_spectrum_report` unscaled squaring: `OverflowError` ≥1e154, silent zeros ≤1e-170 (audit-07 m2 carryover, underflow sharpened) | VERIFIED |
| — | PASS | NNLS vs scipy/enumeration/grid (≤1.1e-15 general, c5 = 0); shared-draw trap (16.15× naive for identical frames; MC/theory 0.996–1.003); energy-rank vs brute incl. exact-90% tie | VERIFIED |
| — | UNKNOWN | Whether real atom pairs/Jacobians enter the m1/m4 regimes | UNKNOWN |

No load-bearing claim in the frozen definitions is contradicted: the primary span overlap and its shared-draw null are correct as specified. Findings m1–m4 are robustness hardening, with concrete fixes and regression cases identified above.
