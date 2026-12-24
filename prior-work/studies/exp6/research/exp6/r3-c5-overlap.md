# R3-C5 — Critical review: overlap / J-space claim

Check date: 2026-12-09. Reviewer: independent overlap/semantics lens (read-only; no subagents). Repository HEAD: `7caa069da26d17dde109444a8823dc4e66fb9faf`.

Files reviewed:

- `research/exp6/SYNTHESIS-FREEZE.md` §1 R5 and §7 (plus §§2–5 where they define the overlap universe).
- `research/exp6/w1-03-jspace-semantics.md`, `w1-10-overlap-math.md`, `w1-04-exp1-inventory.md`.
- `src/bbq_jpp/overlap.py` — SHA256 `a5d129a3bc107206110eeb424206880a349538586219e1549a595ccee093de4e`.
- `src/bbq_jpp/exp6_runner.py` Phase 7 / `build_overlap_frames` — SHA256 `8ec43f41fbc22b06cc75e8f86868fc0a17fd66105958d36bebf0fed1d9a800a4`.
- `tests/test_overlap.py` — SHA256 `2a63f089eb3e6450490d6cc729ee20cefe81b673843786a9718e61a9ec70508d`.
- Supporting wording scan across `src/`, `research/exp6/`, and `reports/`; `src/bbq_jpp/exp6_analysis.py` currently contains no overlap analysis.

Evidence labels: **VERIFIED** = read from cited code or reproduced locally; **INFERRED** = consequence of verified code plus the frozen definition; **UNKNOWN** = requires held-out artifacts.

## Verdict

**BLOCKING for sign-off of the frozen overlap analysis; not a blocker to the separate margin-transfer SUPPORT rule, which does not gate on overlap.** The core span formulas are correct, but the shipped API does not implement the frozen shared-draw Haar null. The secondary function named `cone_capture_2atom` is not the frozen S3 NNLS quantity and can exceed 1. The mandatory gain-aware sensitivity is absent, and Phase 7 does not preserve enough frame identity / degeneracy metadata to support the required exact denominators and distinct-frame sensitivity without reconstruction from other data.

No held-out overlap result or J-space claim was found in `reports/`. Production code uses the licensed **“Exp-1 C1-frame overlap”** label. Remaining wording problems are in source notes, not a demonstrated report overclaim.

## What is correct (VERIFIED)

1. **Span overlap algebra.** For orthonormal `Q [d,k]` and `Qv [d,r]`, `src/bbq_jpp/overlap.py:193-200` computes `S = ||QᵀQv||_F²`, recall `S/r`, precision `S/k`, and affinity `S/min(k,r)`. With the frozen `r=2`, this is exactly `R=S/2`, `P=S/k` (`SYNTHESIS-FREEZE.md:11`). Principal-angle cosines are singular values. `k=1` correctly caps recall at `1/2`; perfect containment correctly gives recall 1 and precision `2/k` for `k≥2` (`tests/test_overlap.py:114-167`).
2. **QR/pinv projector equivalence.** `overlap.py:21-27,94-153` uses an orthonormal span basis, not raw atom energy. The identity `VV⁺ = QQᵀ` is correct for full column rank and matches the Exp-1 clamp (`w1-10-overlap-math.md:107-123`).
3. **Single-frame Haar moments.** `overlap.py:273-299` uses `E[S]=kr/d`, `Var(S)=2kr(d−k)(d−r)/(d²(d−1)(d+2))`, hence `E[R]=k/d` and `E[P]=r/d`. Its marginal Monte Carlo construction is valid for one fixed frame (`overlap.py:228-248`).
4. **Semantics label in production code.** `src/bbq_jpp/overlap.py:6`, `src/bbq_jpp/exp6_runner.py:26`, and the frozen §7 correctly prohibit calling `span(V)` overlap “J-space overlap.” The paper object is a sparse nonnegative cone union, not a plane (`w1-03-jspace-semantics.md:23-43`).

## Findings

### BLOCKING B1 — The frozen shared-frame Haar null is not implemented, and the available helper cannot safely substitute for it

**Locations:** `src/bbq_jpp/overlap.py:220-312` (especially `:246-248`); `src/bbq_jpp/exp6_runner.py:1781-1798`; requirement `SYNTHESIS-FREEZE.md:11`; correct shared-`U` derivation `w1-10-overlap-math.md:200-217,233-248`.

`haar_null_recall` returns the **single-fixed-frame marginal** distribution. It accepts no actual held-out frame set and generates no shared learned `U` to apply across pairs/lenses. Phase 7 saves frames and a J spectrum only; it computes no Haar null. Therefore the frozen primary null — `B=9999`, one shared Haar draw across pairs and lenses — is absent.

This is not cured by calling `haar_null_recall` once per frame with the same seed. The helper fixes the learned `k`-plane at canonical axes and draws a random `r`-frame (`overlap.py:228-235`). Reusing that random `r`-frame for different fixed `Qv_i` is **not** the same experiment as reusing one `U` across different fixed `Qv_i`; it does not reproduce the actual cross-frame covariances.

**VERIFIED variance trap reproduced locally** (`d=512, k=8, r=2, N=38, B=3000`, seed 5): for 38 repeated uses of one fixed frame, `Var(mean R)/(Var(R)/N) = 38.0`; for independently regenerated distinct Haar frames the corresponding ratio was `1.027`. Thus dividing the per-item SD by `sqrt(N)` can understate shared-frame uncertainty by a factor of 38 in the repeated-frame case. Real atom-pair recurrence lies between these extremes, as `w1-10:353-357` states.

**Required correction:** add a null routine that takes the actual `(lens, pair, r)` frame collection, draws one Haar `U_k^(b)` per replicate, evaluates every frame with that same `U`, and returns the exact primary aggregate null distribution. Preserve one draw across J/J++ for their paired difference. Validate null mean against `k/d` and report empirical SD/quantiles of the aggregate, never `single-frame SD/sqrt(N)`. A pair bootstrap is a separate population-sampling interval, not a replacement.

### MAJOR M1 — `cone_capture_2atom` is clipped pinv, not the frozen S3 NNLS cone projection, and is not bounded by 1

**Locations:** `src/bbq_jpp/overlap.py:547-590` (formula `:588-590`; admission `:559-566`); frozen reference `SYNTHESIS-FREEZE.md:11`; S3 definition `w1-03-jspace-semantics.md:151`.

The frozen S3 estimand is `a* = argmin_{a≥0} ||q − Va||²` and capture `||Va*||²`. The code instead clips the unconstrained pinv coordinates and reconstructs `V relu(V⁺q)`. With nonorthogonal atoms, clipping one coordinate requires re-solving the surviving coordinate; clipped pinv is not NNLS. The docstring acknowledges this, but the function name and returned scalar still read as cone capture.

**VERIFIED counterexample** (local NumPy, current function):

- `v1 = (1,0)`, `v2 = (0.999, sqrt(1−0.999²))`; `cos(v1,v2)=0.999`.
- Unit `q ∝ v1 − 1.5 v2`.
- Current function returns **3.952569169960478**.
- Exhaustive two-variable NNLS (empty support, each atom, and the all-active unconstrained solution when feasible) returns capture **2.22e−16**, with `a*=(0,0)`.

A capture fraction above 1 is impossible for the defined projection quantity. Because this arm is explicitly secondary (`SYNTHESIS-FREEZE.md:11`), this does not by itself invalidate margin-transfer SUPPORT; it does block publishing this number as the frozen cone-capture result.

**Required correction:** either implement exact two-variable NNLS with a frozen active-set rule and assert `0≤capture≤1` (up to tolerance), or rename the current statistic “clipped-pinv positive-coordinate proxy,” never “cone capture,” and do not present it as S3. Add a nonorthogonal mixed-sign counterexample to `tests/test_overlap.py`; current tests at `:399-436` cover orthonormal mixed signs and positive-cone membership only.

### MAJOR M2 — Mandatory gain-aware sensitivity is absent

**Locations:** `src/bbq_jpp/exp6_runner.py:937-978,1784-1795`; requirement `SYNTHESIS-FREEZE.md:11`; rationale `w1-03-jspace-semantics.md:99,131`; available adapter `src/bbq_jpp/lenses.py:377-399`.

Phase 7 calls only `official_unit_atoms` and saves only `"J"` / `"JPP"` no-gain frames. There is no gain-aware frame construction, output, exclusion accounting, or overlap sensitivity. The adapter already provides `unit_atoms`, so this is a missing implementation, not an infeasible request.

**Required correction:** build a separately labelled gain-aware frame sensitivity for both lenses with its own exact denominator and degeneracy/exclusion counts. Do not silently replace the primary official no-gain Exp-1 frame.

### MAJOR M3 — Phase 7 does not preserve the metadata needed for exact exclusion denominators or a valid distinct-frame sensitivity

**Locations:** `src/bbq_jpp/exp6_runner.py:948-977`; `src/bbq_jpp/overlap.py:320-353,393-471`; requirements `SYNTHESIS-FREEZE.md:11,19`, `w1-10-overlap-math.md:294-308`.

Verified gaps:

1. `build_overlap_frames` records only total, framed, and unrepresentable pair counts (`exp6_runner.py:972-977`). It discards `_r_eff` (`:969`), does not count rank-1 / near-parallel frames, and does not report per-lens denominators. If a custom adapter returned a zero atom, `orthonormalize_atoms` can return `r_eff=0`; that pair would still be counted in `pairs_with_frames` and saved as an empty tensor. Production `official_unit_atoms` normally raises on a zero atom (`lenses.py:371-374`), so this last path is principally an adapter-contract issue, but it is not guarded.
2. The code checks that both mates have tokens (`exp6_runner.py:961-965`) but never asserts that their unordered token sets agree, despite `w1-10:294-298` requiring that audit. It uses only the negative member's tokens (`:950,968`).
3. Saved entries contain only tensors (`:966-971`), not canonical atom-pair identity. Recovering distinct-frame counts therefore requires re-tokenizing or joining back to the manifest.
4. `_frame_key` groups only by atom tokens (`overlap.py:320-351`). If J and J++ records (or no-gain and gain-aware records) are ever aggregated together, identical token pairs are incorrectly merged even though their geometric frames differ. Lens and gain convention must be part of the identity, or calls must be explicitly partitioned and labelled.
5. `aggregate_overlap` reports means but no per-item distribution, recall thresholds, category/lens stratification, or uncertainty (`overlap.py:450-471`), all requested by `w1-03:97,131` and `w1-10:305-311`.

**Required correction:** persist canonical unordered atom IDs, lens, gain convention, `r_eff`, atom cosine / degeneracy status, and exclusion reason per pair; assert mate-token equality; report total and analyzed denominators by lens/category and by exclusion reason; include lens/gain in distinct-frame keys. Add runner-level tests for unrepresentable mates, discordant mates, rank-1 frames, and per-lens counts. No current runner test references `build_overlap_frames`, `overlap_frames`, or `j24_spectrum` (repository test scan, 2026-12-09).

### MINOR m1 — fp16 serialization violates the orthonormal-input precondition; clipping can hide the violation

**Locations:** `src/bbq_jpp/exp6_runner.py:969-970`; `src/bbq_jpp/overlap.py:166-170,182-200`.

Phase 7 computes `Qv` in float64, then casts it to fp16. `subspace_overlap` assumes orthonormal inputs and clips every singular value into `[0,1]` without checking `QᵀQ≈I` or `QvᵀQv≈I`. Upcasting later does not restore orthonormality.

**VERIFIED local probe:** a random float64 `[2560,2]` orthonormal basis cast to fp16 and back had `||QᵀQ−I||_F = 2.98e−5`, with Gram singular values `1.00002389` and `0.99998220`. The absolute error is small relative to the frozen null means, so this is not evidence of a materially wrong current result; it is an avoidable numerical-contract violation, especially for rank-1 and near-degenerate frames.

**Required correction:** retain fp32/float64 frames, or re-orthonormalize after loading and record that operation. Add an orthonormality assertion with a frozen tolerance before computing principal angles; do not rely on clipping to conceal invalid inputs.

### MINOR m2 — J24 “effective rank” is participation ratio, not numerical rank

**Locations:** `src/bbq_jpp/overlap.py:479-539` (definition `:496-500,515`); runner `exp6_runner.py:1793-1794`; interpretation risk `w1-03-jspace-semantics.md:45-48,164-169`.

The implemented participation ratio `(Σσ)²/Σσ²` is a valid spectral summary and is correctly documented. It does **not** establish whether `J24` is numerically full rank, whether its row space is all of `R^d`, or how many singular values exceed a tolerance. The output has `sigma_min`, condition number, and the full spectrum, but no numerical-rank / stable-rank field with a frozen threshold.

**VERIFIED interpretation probe:** a diagonal matrix with ten singular values 1, 247 values `1e−8`, and 2303 zeros has participation ratio `10.00000494`, while its rank at relative tolerance `1e−12` is 257. A single “effective rank” scalar cannot settle the full-rank vacuity question.

**Required correction:** label the field explicitly “singular-value participation ratio” in reports. If numerical rank is to be concluded, add a separately defined tolerance-based rank (and optionally stable rank); never equate participation ratio with rank or with cone dimensionality.

### MINOR m3 — Source-note wording still occasionally upgrades `span(V)` toward “J-space”

**Locations:** `research/exp6/w1-04-exp1-inventory.md:226,236`; `research/exp6/w1-06-runtime-reuse.md:196`; ambiguous `research/exp6/w1-10-overlap-math.md:312`.

`w1-04:226,236` says “define ‘the Exp-1 J-space split’ = per-item `span(V)`,” and `w1-06:196` calls `span(V)` a “J-space frame.” These formulations conflict with the same inventory's correct instructions at `:216,228-232` and with frozen R5/§7. `w1-10:312` calls plain J atoms “the literal ‘J-space’ of the mission,” although `:315-317` immediately imposes the correct never-“J-space overlap” label.

No production-code or final-report upgrade was found. `BRIEF.md:6,18,46` retains historical mission wording but is explicitly superseded by `SYNTHESIS-FREEZE.md:11,55`.

**Required correction:** in any reused prose, replace these with “Exp-1 C1 frame `span(V)`” or “Exp-1 C1-frame overlap.” Keep “J-space” only when explicitly describing the paper's full-vocabulary sparse nonnegative cone, not the two-atom plane.

## Claim-discipline conclusion

- **Licensed now:** “Exp-1 C1-frame overlap (official no-gain atoms, layer 24),” with J and J++ separate, exact analyzed/total denominators, and recall/precision definitions stated.
- **Not licensed:** “J-space overlap,” “bias lives in J-space,” or any inference from span containment to cone membership. The 2-atom cone proxy, even after correction, is not the paper's full-vocabulary sparse cone.
- **UNKNOWN until corrected analysis exists:** shared-frame Haar null SD / p-values, distinct-frame effective sample count, gain-aware sensitivity, and actual J/J++ numerical-rank implications.

## Minimum correction set before overlap sign-off

1. Implement the actual shared-`U`, all-frame Haar null and aggregate variance reporting.
2. Replace or rename clipped-pinv “cone capture”; add the reproduced >1 counterexample as a regression test.
3. Add gain-aware sensitivity for J and J++.
4. Persist frame identity / rank / degeneracy metadata and exact per-lens exclusion denominators; add runner tests.
5. Re-orthonormalize after fp16 loading or store higher precision; assert orthonormality before SVD.
6. Report participation ratio as such; add numerical rank only under a frozen tolerance if making rank claims.
7. Scrub the cited source-note wording; keep final claims at “Exp-1 C1-frame overlap.”
