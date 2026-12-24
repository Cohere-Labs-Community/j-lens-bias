# Audit 07 — `src/bbq_jpp/overlap.py` and overlap tests

Check date: 2026-12-09. Reviewer: independent read-only audit; no subagents. Repository HEAD: `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`. Working tree was not modified by this audit.

Evidence labels: **VERIFIED** = code read or command/probe reproduced locally; **INFERRED** = consequence of verified behavior; **UNKNOWN** = requires runtime artifacts.

## Verdict

**MAJOR — do not sign off the degenerate-frame API yet.** Principal-angle overlap, the shared-draw Haar null, exact two-atom NNLS, and ordinary spectrum summaries are correct in the tested domain. However, `orthonormalize_atoms` silently returns the wrong rank/projector when a zero column precedes a later independent column. This contradicts its documented contract to drop zero columns and retain the span, and can turn a valid nonzero frame into `r_eff=0` or discard an independent direction. The current test suite does not cover zero-leading or zero-intermediate columns.

This finding blocks unconditional approval of the module's degenerate-frame handling. It is **not** evidence that current production results are numerically wrong: official atom construction normally rejects zero atoms (`research/exp6/w1-10-overlap-math.md:24,27`), and no held-out artifacts were audited. Impact on real runs is **UNKNOWN**.

## Scope and integrity

Reviewed:

- `src/bbq_jpp/overlap.py` — SHA256 `0149046882e752de0d4e21692803cb54694df98619b1b828141dc156f7b3d575`.
- `tests/test_overlap.py` — SHA256 `8a6efa53280ac6e3ca538380665f697d5adfb5046881e396ab1a72ea57601d4d`.
- `tests/test_overlap_analysis.py` — SHA256 `b6330829fa97ae25c20ac468cf38eb7b08d37d9ec758048bf00328e1f0b6bc61`.
- `scripts/overlap_analysis.py` and relevant runner/freeze references for integration context.
- Frozen definitions: `research/exp6/SYNTHESIS-FREEZE.md:11,75`; `research/exp6/w1-10-overlap-math.md:54-217,233-248,272-317`.

## Test execution — VERIFIED

Commands run from `D:\test2`:

1. `python -m pytest tests/test_overlap.py tests/test_overlap_analysis.py -q`
   - **70 passed in 75.98s**.
2. `python -m pytest tests/test_exp6_runner.py -q`
   - **48 passed in 72.00s**.

Both runs emitted only the existing LangSmith/Pydantic Python 3.14 compatibility warning. No test failures occurred. NumPy version: `2.3.4`.

## What is correct — VERIFIED

1. **Principal-angle math.** `subspace_overlap` (`src/bbq_jpp/overlap.py:245-296`) computes singular values of `Q^T Qv`, clips them to `[0,1]`, and returns `S=sum(cosines**2)`, recall `S/r`, precision `S/k`, and affinity `S/min(k,r)`. Independent projector-trace checks for `(d,k,r)=(8,3,2),(8,2,5),(8,8,3),(3,3,3)` agreed with `tr(P_Q P_V)` to at most `8.88e-16`. Containment, orthogonality, rotation invariance, and `k=1` recall cap are covered by tests.

2. **Shared Haar null.** `shared_haar_null` (`overlap.py:401-572`) draws one Haar `k`-frame per replicate and applies it to every supplied frame. Its weighted stacked-matrix construction correctly implements the unweighted mean of per-frame recall, including mixed ranks and duplicate weights. For `d=12,k=3,N=4,r=2,B=2000,seed=99`, its draws matched an independent explicit per-replicate/per-frame loop to `1.67e-16`. Empirical variance `0.0038686478835948794` agreed with the independent covariance formula after the required `/r^2` recall normalization: `0.003828874787729438` (MC-scale difference). Identical-frame variance-trap and chunk-invariance tests pass.

3. **Single-frame Haar moments.** `haar_null_recall` (`overlap.py:304-398`) uses the valid rotational-invariance construction of a Haar `r`-frame for the fixed-frame marginal. The analytic mean/variance formulas and `k=d` zero-variance behavior match `w1-10` §4 and pass tests.

4. **Exact NNLS cone capture.** `cone_capture_2atom` (`overlap.py:923-1056`) enumerates the empty, singleton, and both-active sets, re-solves each candidate, and chooses the feasible minimum residual. It does not merely clip pinv coordinates. An independent comparison against `scipy.optimize.nnls` over 200 random cases, including parallel and zero atom columns, had maximum capture error `6.66e-16`. The prior nonorthogonal >1 counterexample is now a regression test (`tests/test_overlap.py:661-675`).

5. **Spectrum summaries.** `j_spectrum_report` (`overlap.py:835-915`) correctly reports the singular spectrum, participation ratio, 90%-energy rank, top-energy fractions, and condition number for ordinary finite inputs. The docstring explicitly says participation ratio is not numerical rank, addressing the earlier interpretation risk. Identity, rank-1, zero, and known-diagonal cases pass.

6. **Integration tests.** `tests/test_overlap_analysis.py` exercises the saved-frame pipeline, selected-restart handling, raw-atom versus Qv-cone provenance, rank-1 denominator behavior, gain-aware descriptive-only handling, and same-seed J/J++ null sharing.

## Findings

### MAJOR M1 — Unpivoted QR drops valid directions after a zero column

**Locations:** `src/bbq_jpp/overlap.py:178-237`, especially the unpivoted reduced QR at `:228` and diagonal-only rank rule at `:229-236`; contract at `:185-205`; missing tests around `tests/test_overlap.py:94-119`.

The docstring states that non-unit finite columns are accepted and that all-zero columns have `|R_ii|=0` and are dropped. Unpivoted QR does not guarantee that later independent columns remain discoverable after a zero pivot. NumPy's Householder QR can give the later column a zero diagonal residual, so the diagonal rule silently discards real span directions.

**VERIFIED reproductions:**

- `atoms = [[0,1],[0,0]]` (zero first column, nonzero second):
  - Expected rank `1`, projector `diag(0,1)`.
  - Actual: `r_eff=0`, `Qv.shape=(2,0)`, projector error `||Qv Qv^T - V V^+||_F = 1.0`.
- `atoms = [[1,0,0],[0,0,1]]` (zero intermediate column; two independent rows):
  - Expected rank `2`.
  - Actual: `r_eff=1`, `Qv=[[1],[0]]`, projector error `1.0`.

**INFERRED impact:** downstream code that trusts `r_eff` can exclude a nonzero frame as `degenerate_r0` or compute overlap on an incomplete projector. The offline analysis excludes `r_eff=0` (`scripts/overlap_analysis.py:722-725`), so it fails closed there rather than reporting a false nonzero overlap; however, the saved frame/rank is still wrong and other callers can misuse it. The runner saves these ranks without an `r_eff>0` guard (`src/bbq_jpp/exp6_runner.py:1504-1507`).

**Required correction:** use rank-revealing QR with column pivoting, or use SVD with the frozen singular-value tolerance. If unpivoted QR is retained for ordering reasons, remove/compress zero and dependent columns and re-factor until all independent directions are captured. Add regression tests for zero-leading and zero-intermediate columns, plus mixed zero/dependent/nonzero columns and `r>d`.

### MINOR m1 — Principal-angle functions silently accept invalid frames and clip away violations

**Locations:** `src/bbq_jpp/overlap.py:245-280`; shared-null validation at `:498-515`; tests at `tests/test_overlap.py:233-241` cover shape/finiteness but not orthonormality.

Both functions document orthonormality as a precondition but do not check it. Singular values are clipped to `[0,1]`, concealing invalid input.

**VERIFIED reproductions:**

- `Q_learned=[[2],[0]]`, `Qv=[[1],[0]]` returns `S=1.0`, recall/precision `1.0`; the projector-trace overlap for the literal frames is `4`, and the learned frame is not orthonormal.
- A zero `Qv` column of shape `[2,1]` returns a normal-looking zero-overlap record with `r=1`, rather than rejecting a rank-0 frame.

This is lower severity than M1 because the precondition is documented and the production analysis re-orthonormalizes frames before calling these APIs. It remains an auditability hazard: clipping makes malformed inputs indistinguishable from valid orthogonal geometry.

**Required correction:** validate `Q^T Q ≈ I` and `Qv^T Qv ≈ I` under a frozen tolerance before SVD/clipping, or explicitly expose an unchecked variant. Reject rank-0 frames and record the validation failure in pipeline exclusions.

### MINOR m2 — Finite extreme Jacobians can crash spectrum reporting through overflow

**Location:** `src/bbq_jpp/overlap.py:870-897`, especially `sum_sigma**2` and `sig**2` at `:879-885`.

Inputs are checked for finiteness, but squared sums are not scaled. For finite `J24=1e200*I_3`, the function emits overflow warnings and raises:

```text
OverflowError: (34, 'Result too large')
```

at `overlap.py:880`. Participation ratio and energy fractions are scale-invariant, so valid large-scale matrices should not fail.

**Required correction:** scale singular values by `sigma_max` before squared sums/cumulative sums, and guard nonfinite derived results. Add a finite large-magnitude regression test. This is not a likely Jacobian-scale failure in the current model, so severity is minor.

## Test-quality gaps

- No test covers zero-leading or zero-intermediate atom columns (M1).
- No test asserts rejection of non-orthonormal or rank-0 `subspace_overlap`/`shared_haar_null` frames (m1).
- No test covers finite spectra whose squared singular values overflow float64 (m2).
- NNLS tests are strong on the known counterexample and bounds; the independent SciPy cross-check performed in this audit adds evidence that ordinary and singular active-set cases agree.

## Minimum correction set

1. Replace the diagonal-only unpivoted-QR rank decision with rank-revealing QR/SVD; add zero-column regressions.
2. Add orthonormality/rank checks before principal-angle and shared-null computation.
3. Make spectrum reductions overflow-safe by scaling singular values.
4. Re-run the overlap, overlap-analysis, and runner test files after correction.

No claim about real held-out overlap values, p-values, or spectrum magnitudes is licensed by this offline audit; those remain **UNKNOWN** without run artifacts.
