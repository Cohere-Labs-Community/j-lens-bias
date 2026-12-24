# FINAL AUDIT lens 15 — `overlap.py` NNLS cone + shared-draw Haar null + spectrum

Check date: 2026-12-12. Reviewer: final-audit lens 15 (read-only; no subagents; no source edited — only this deliverable written, plus scratch probes outside the repo). Repository HEAD: `6d5eb44e7fe4632cc971d5cfa6756facc06edeea` (unchanged across a mid-audit server restart).

Evidence labels: **VERIFIED** = reproduced by an independent probe or test run in this audit; **INFERRED** = consequence of verified behavior; **UNKNOWN** = needs run artifacts not audited here.

## Snapshot integrity

- **VERIFIED** current hashes: `src/bbq_jpp/overlap.py` SHA256 `BEF06468…EC7203` (same as `m50-26-nnls.md` snapshot); `tests/test_overlap.py` `C0CD9E46…3378`; `scripts/overlap_analysis.py` `3E3DB3D5…DC9E`; `src/bbq_jpp/exp6_runner.py` `F63570A1…2DC78`.
- Test execution (VERIFIED, run separately after a combined-run harness timeout): `tests/test_overlap.py` **61 passed**; `tests/test_overlap_analysis.py` **20 passed**; `tests/test_exp6_runner.py -k overlap` **4 passed** (the previously-red `test_overlap_frames_raw_atoms_drive_cone_end_to_end`, F12-08 in `m50-12-overlap.md`, now passes).

## Verdict

**QUALIFIED PASS in the intended production domain** (unit-scale atoms/frames, ordinary conditioning). The frozen quantities — exact 2-atom NNLS cone capture (S3 secondary), the shared-draw Haar null of mean recall, and the `j_spectrum_report` energy-rank/participation-ratio summaries — are correct as specified, verified against independent implementations (SciPy NNLS, explicit per-replicate loop, analytic covariance, brute-force spectrum), not just the repo's own tests. Four MINOR robustness/API defects outside that domain remain open (m1–m4 below), plus one NIT (m5). Whether any real atom pair or Jacobian enters the failing regimes is **UNKNOWN** without artifacts; production atoms are unit-normalized by construction, so these are hardening items, not evidence of wrong Exp-6 numbers.

Pipeline status vs prior blockers: the RV3-F4 S3 blocker is **closed end-to-end** — the runner now saves raw `*_atoms` (fp32) separately from the span `Qv`, persists `r_eff` and per-lens mate-mismatch exclusions (`exp6_runner.py:1990-2111`), and the script's headline cone aggregates raw-atom pairs only, with Qv-fallback values isolated as a diagnostic and the headline null when no raw pairs exist (`scripts/overlap_analysis.py:942-1035`). Gain-aware groups are now explicitly `descriptive_only_not_computed` with `null_p=None` (`:1062-1078`) rather than silently absent.

## 1. NNLS cone capture (`cone_capture_2atom`, `overlap.py:947-1080`) — VERIFIED

Method: per-column capture vs `scipy.optimize.nnls` (direct residual) over general, near-parallel, degenerate, and disparate-scale strata; c5 counterexample; near-antiparallel and extreme-scale sweeps.

| Stratum | n | Result |
|---|---|---|
| General random (`d∈{2,3,8,16,64}`, non-unit `V`/`U`) | 300 | max \|got−scipy\| = **3.8e-15** |
| Near-parallel same-sign (cos up to `1−1e-12`) | 100 | max diff **1.7e-16** |
| Disparate scales (`1e-10` vs `1e10`, etc.) | 4 | max diff **4.2e-17** |
| Identical / opposite / zero-first / both-zero atoms; zero `U` column | 6 | exact match; zero columns skipped+counted `(1.0, 1)`; all-zero `U` raises `ValueError` |
| c5 counterexample (cos=0.999, `q∝v1−1.5v2`) | 1 | got **0.0** = scipy; clipped-pinv proxy = **3.95** (impossible >1) |

Mechanics verified: enumeration over `{}`, `{1}`, `{2}`, `{1,2}` with per-set re-solves (`:1040-1074`), `1e-12`-relative feasibility tolerance with clipping, zero-atom singletons skipped (`:1042`), singular-Gram `lstsq` fallback (`:1061`), capture clipped to `[0,1]` (`:1076`). **INFERRED:** a correct exact 2-variable NNLS wherever the Gram matrix retains the geometry (see m1).

### MINOR m1 — Gram squaring limits the NNLS path

`cone_capture_2atom` forms `gram = VᵀV`, `b = VᵀU` (`:1033-1034`) and computes residuals in Gram form (`:1066-1071`). Squaring loses the small singular direction for near-antiparallel atoms:

- **VERIFIED** sweep (`v2 = −√(1−s²)e₁ + s·e₂`, `u = e₂`, true capture 1): exact through `s=1e-6`; **0.9916 at `s=1e-7`**; **~0 vs scipy 1.0 at `s=1e-8`** (singular value falls below the `1e-14·det_scale` closed-form threshold at `:1056`, the `lstsq` fallback truncates the cancelling direction, and `g01` rounds to exactly −1). Multi-column mean shows the same cliff (0.6639 / 0.3333 vs scipy 0.6667 at `s=1e-7`/`1e-8`). Same-sign near-parallel cases are rescued by the singleton faces.
- **VERIFIED** finite extreme scales (`V = sv·I₂`, `u` in-cone): correct at `1e±150`; **crashes** `LinAlgError: SVD did not converge` at `sv ≥ 1e155` (Gram overflow into `lstsq`); **silently 0.0** at `sv ≤ 1e-170` (Gram underflow skips every candidate); overflow warnings at `1e-155`.

**Suggested fix (not applied):** column-normalize `V` before the Gram (the cone is per-ray scale-invariant) and compute the both-active residual directly as `‖u − Va‖²`; add the `s=1e-8` antiparallel and `sv=1e±160` cases as regressions. Note the script's local fallback (`scripts/overlap_analysis.py:128-161`) duplicates this exact Gram algorithm, so it inherits m1 rather than curing it.

Minor related denominator note (NIT, carried from `m50-12` F12-05): the script calls `_cone_capture` with the default `return_zero_count=False` (`:205-216`), so a zero learned column would silently shrink the cone denominator. Unreachable for Stiefel-orthonormal learned frames.

## 2. Shared-draw Haar null (`shared_haar_null`, `overlap.py:425-596`) — VERIFIED

Method: independent explicit per-replicate loop (one QR draw applied frame-by-frame), analytic covariance `Cov(S_i,S_j) = 2B₀[tr(P_iP_j) − r_i r_j/d]` with `B₀ = k(d−k)/[d(d−1)(d+2)]` (w1-10 §4.3), and `haar_null_recall` (`:328-422`) for the single-frame marginal.

- **VERIFIED** explicit loop vs library stacked implementation (`d=12,k=3`, 5 frames incl. duplicate + mixed `r`): max diff **1.7e-16**, `n_distinct_frames=4`, `n_pairs=5`. Chunk-size invariance exact (max diff 0.0 for chunk 1/7/256).
- **Variance trap — VERIFIED.** 16 identical frames (`d=128,k=8,r=2,B=8000`): MC var `4.517e-04` vs single-frame theory `4.472e-04` (ratio 1.010) and vs the incorrect `Var/N` by **16.16×** — averaging identical frames buys nothing, exactly as documented (`:444-455`). The implementation never divides by `N`; one Haar draw per replicate is applied to count-weighted stacked blocks (`:551-558`).
- **VERIFIED** mixed repeats (3×A, 2×B, 1×C; `d=64,k=4,B=20000`): MC var `3.3712e-04` vs covariance theory `3.3749e-04` (ratio 0.9989). `haar_null_recall` MC var `4.477e-04` vs theory `4.472e-04`. `k=d` gives mean exactly 1, var ~1e-33.
- **VERIFIED** script fallback equivalence: `_local_shared_haar_null` (`overlap_analysis.py:164-181`) reproduces the library draws bit-for-bit (max diff 0.0) — it re-blocks per frame instead of deduping, which is algebraically identical, just slower. Caveat (MINOR, carried from RV3): `_shared_null_draws` (`:219-254`) swallows *any* library exception and falls back locally; the fallback is flagged in metadata (`local_shared_haar_null_fallback`) but the underlying exception is not surfaced.

### MINOR m2 — Orthonormality precondition is unchecked (still open from audit-07 m1)

`subspace_overlap` (`:269-320`) and `shared_haar_null` document orthonormal frames as a precondition (`:274-278`, `:475-476`) but never check it, and clipping hides violations:

- **VERIFIED** `subspace_overlap(2e₁, e₁)` returns `S=1.0`, recall 1.0 (singular values clipped at `:302`; literal projector trace would be 4); a zero-column `Qv` silently returns a normal-looking zero-overlap record with `r=1`.
- **VERIFIED** `shared_haar_null([2Qv])` returns mean 0.486 vs theory `k/d=0.125`, with draws clipped to 1.0 (`:572`) masking the ×4 inflation.

Severity stays MINOR: the precondition is documented and upstream code orthonormalizes (the script re-orthonormalizes saved frames; the runner's greedy `orthonormalize_atoms` at `:178-261` is now correct on zero-leading/intermediate columns — **VERIFIED** by probe, closing audit-07 M1). **Suggested fix:** validate `QᵀQ≈I` / rank > 0 under a frozen tolerance before clipping.

### MINOR m3 — `aggregate_overlap` accepts a mismatched precomputed null

**VERIFIED:** `aggregate_overlap(records_n=2, shared_null=<null over n=1 frame>)` embeds the dict and returns a p-value (`0.0099` at `B=100`) with no population/B check (`:789-850`); the docstring states the like-with-like requirement but nothing enforces it. Also **VERIFIED:** `shared_null=False` combined with `pairs_Qv=…` raises `TypeError` instead of disabling. Neither affects the script path, which recomputes the null per `(k, group)` over the actual frames (`:1045-1061`).

### NIT m4 — `n_distinct_frames` counts byte-identical frames, not distinct spans

**VERIFIED:** four rotations of one span report `n_distinct_frames=4`; the MC variance is nonetheless **identical to the byte-copy case to all printed digits** (rotation invariance of `‖UᵀQv‖²_F`), so this is reporting semantics only (dedup key is `qv.tobytes()`, `:545`). The script's `_distinct_key` (`overlap_analysis.py:715-718`, projector sketch `P·ω` hashed) groups same-span rotations correctly.

## 3. Spectrum (`j_spectrum_report`, `overlap.py:859-939`) — VERIFIED in-domain

- **VERIFIED** against brute force from sorted singular values: identity-8 → energy-rank-90 `8`; rank-1 → 1; zero → 0 (effective rank 0, condition inf); exact-90% tie `[√0.9, √0.1]` → **1** (the `>=` at `:913-915` is correct); `d<10` top/bottom slices and `d=1` behave. Scale invariance verified at `1e±100` and `1e±150` (energy 2, participation 1.67932, condition 30 for `diag(3,1,0.1)·s`).
- **VERIFIED** participation-vs-rank distinction holds: `[1]×10 + [1e-8]×247 + [0]×2303` gives participation ratio `10.00000494`, energy-rank-90 `10`, but numerical rank `257` at relative tolerance `1e-12`. The docstring (`:876-887`) correctly states the participation ratio is not a numerical rank — the earlier interpretation risk stays closed, provided the legacy `effective_rank` alias is never read as rank in reports.

### MINOR m5 — Unscaled squaring breaks at extreme finite scales (still open from audit-07 m2)

`j_spectrum_report` squares singular values without scaling (`:902-904`, `:912`):

- **VERIFIED** overflow: `diag(3,1,0.1)·1e154` and above raise `OverflowError: (34, 'Result too large')` (after a NumPy overflow warning in `sig**2`).
- **VERIFIED** underflow: at scale `1e-170`, `sig²` underflows to 0 → `energy_rank_90=0`, `effective_rank=0`, `frac_energy=0` — silently wrong for a nonzero matrix — while `condition` (an unscaled ratio) still returns the correct 30. At `1e-160` the participation ratio is already slightly off (`1.67937` vs `1.67932`).

**Suggested fix (not applied):** scale `sig` by `sigma_max` before all squared sums (everything except the raw singular values is scale-invariant); add `1e±160`/`1e-170` regressions.

## Summary of findings

| ID | Severity | Claim | Label |
|---|---|---|---|
| m1 | MINOR | Gram-form NNLS: antiparallel `s≲1e-7` degrades (0 vs 1 at `s=1e-8`); finite `V` scales ≥1e155 crash, ≤1e-170 silently wrong. Script local fallback duplicates the algorithm | VERIFIED |
| m2 | MINOR | Orthonormality precondition unchecked; clipping masks violations in `subspace_overlap`/`shared_haar_null` (audit-07 m1 carryover) | VERIFIED |
| m3 | MINOR | `aggregate_overlap` embeds a precomputed null without population/B validation; `shared_null=False`+`pairs_Qv` raises instead of disabling | VERIFIED |
| m4 | NIT | `shared_haar_null` `n_distinct_frames` is byte-identity, not span-identity; variance unaffected (script's sketch key is correct) | VERIFIED |
| m5 | MINOR | `j_spectrum_report` unscaled squaring: `OverflowError` ≥1e154, silent zeros ≤1e-170 (audit-07 m2 carryover) | VERIFIED |
| — | PASS | NNLS vs SciPy (≤3.8e-15 general; c5 = 0 vs clipped-pinV 3.95); shared-draw trap (16.16× naive for identical frames; MC/theory 0.999 mixed); energy-rank vs brute incl. exact-90% tie; greedy orthonormalize zero-column fix; raw-atom headline cone end-to-end (runner 4/4, analysis 20/20, overlap 61/61) | VERIFIED |
| — | UNKNOWN | Whether real atom pairs/Jacobians enter the m1/m5 regimes; actual held-out overlap values, p-values, denominators (no artifacts audited) | UNKNOWN |

No load-bearing claim in the frozen definitions (§9.14 / R5 AMEND) is contradicted: the primary Exp-1 C1-frame span overlap, its shared-draw null, the raw-atom S3 cone quantity, and the spectrum summaries are correct as specified at production scales. Findings m1–m5 are robustness hardening with concrete fixes and regression cases identified above; none blocks the frozen quantities, and m1/m5 should be fixed before the library is reused at non-unit scales.
