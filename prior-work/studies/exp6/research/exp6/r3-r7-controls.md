# R3-R7 (ROUTINE REVIEW G) — controls + diff-PCA implementation audit

Check date: 2026-12-09. Scope (read-only): `src/bbq_jpp/controls.py`,
`src/bbq_jpp/diffpca.py`, `tests/test_controls.py`, `tests/test_diffpca.py`
against `research/exp6/w1-12-random-control.md` (random Haar) and
`research/exp6/w1-13-shuffled-control.md` (shuffled target + complement C1/C2),
plus `SYNTHESIS-FREEZE.md` §3. Runner/`das_train` wiring counts were covered by
`r3-v4-controls.md` and are out of Review-G scope (not re-scored here).
Labels: VERIFIED = read in code / reproduced numerically this session;
INFERRED = derivation/judgement; UNKNOWN = not knowable here.
Severity: BLOCKING = changes the null/estimand; MAJOR = spec count/seed/provenance;
MINOR = latent/numeric/test gap.

## 0. Verdict

**PASS (implementation scope) — no BLOCKING, no MAJOR; 8 MINORs (all latent, none
realised on the production call paths at d=2560, k≤16, N=2544).**
Tests: **46 passed** (`tests/test_controls.py` 16 + `tests/test_diffpca.py` 30;
torch 2.10.0+cpu, one combined pytest run, 50.3 s). All findings below were
probe-verified this session unless marked INFERRED.

## 1. Compliant items (VERIFIED)

### 1.1 `haar_trajectory` nesting + 910000 seed convention (`controls.py:161-207`)
- One seeded `[d, max(ks)]` Gaussian (`:151-153,199`), one reduced QR, returned
  frames are contiguous clones of `Q[:, :k]` (`:204-207`); mutation-isolation of
  returned slices probe-verified. Nesting holds by construction; per-k projector
  equals the sliced-QR projector in exact arithmetic (test `<1e-10` against the
  float64 reference, `tests/test_controls.py:69-84`).
- `HAAR_SEED_BASE = 910000` (`:65`); default `seed=0` → absolute 910000 and
  index `s` → `910000+s` (`:103-113,198`), matching w1-12 §2 (`w1-12:62`):
  `traj(seed=7) == traj(seed=910007)` bit-equal (probe; also `tests:87-97`).
  `k≤d`, duplicate/empty `ks`, non-int seed rejected (`:182-196`).
- No norm rescaling anywhere in `controls.py` (module `:9-10`) — w1-12 D5 and
  freeze §3 (`SYNTHESIS-FREEZE.md:25`) satisfied at function level.
  Production anchor: d=2560, k=16 gram error 1.2e-07 (probe), timing 0.02 s.

### 1.2 Float64 QR rounding rationale (`controls.py:175-178,200-203`)
Documented and numerically real: fp32 full-vs-sliced QR projectors differ by
3.7e-07 (probe, d=64) — same order as the claimed ~5e-8 — while the float64-QR-
then-round path makes the per-k identity hold to `<1e-10` in the test.
The Haar **distribution** is unchanged (the Gaussian draw itself stays fp32,
`:153`); see MINOR-1 for the literal-recipe/hash consequence.

### 1.3 `complement_basis` at k close to d (`controls.py:237-263`)
- k=d−1: returns `[d,1]`, cross max|QᵀQc| = 6.0e-08, gram err 1.2e-07 (probe).
  k=d: empty `[d,0]` (`:260-261`, tested `tests:139-142`). k=0 (empty learned
  frame, `:127-135`): full `[d,d]` basis returned (probe).
- Construction: project → QR+sign → re-project → re-QR → cross/gram validation
  (`:215-234`); coverage `QQᵀ+QcQcᵀ=I` tested (`tests:116-127`).
- No spurious rank-rejections observed at the square boundary: max-rank draws
  succeeded 30/30 (d=64) and 10/10 (d=128) (probe).

### 1.4 `random_in_complement` bounds (`controls.py:266-290`)
`1 ≤ k ≤ d − rank(learned_Q)` enforced (`:284-288`; oversize tested `tests:162-165`),
seed `132000+r` (`:66,116-119,289`) per w1-13 C2 (`w1-13:162`), double
re-orthogonalisation with `max|QᵀV| ≤ tol=1e-4` asserted (`:229-233`, stricter
than the spec 1e-3). Max-k (`k=d−k_learned`) verified working (probe, §1.3).
`complement_basis(seed=r)` is bit-equal to `random_in_complement(k=d−k, seed=r)`
(probe) — consistent shared draw definition.

### 1.5 `same_polarity_donor` determinism (`controls.py:298-373`)
Sorted, de-duplicated candidates minus self (`:367`), index from
`sha256(f"exp6-same-polarity-donor:v1:{seed}:{item_key}")[:8]` mod count
(`:371-373`): pool-order invariant, process-RNG independent, never returns self
(empty candidate set raises, `:368-369`); membership/ambiguity fail-closed
(`:339-351`). Tests `tests:179-208` cover determinism, group confinement,
held-out-recipient explicit category/polarity.

### 1.6 `polarity_means` (`controls.py:410-465`)
Exact on synthetic fixtures (`tests:216-247`), fail-closed `KeyError` on a
missing final (`:446-447`), single-width enforcement (`:449-454`), `[d]`/`[1,d]`
accepted (`:391-392`), first-appearance group order. fp32 sequential-sum error
vs a float64 reference at production-like scale (n=1390, d=2560): relative L2
6.8e-07 (probe) — negligible for the necessity arm.

### 1.7 diff-PCA: SVD sign, nesting, centered ruling (`diffpca.py`)
- Sign canonicalisation flips each column so its largest-|component| entry
  (first maximiser on ties, `argmax`) is positive (`:205-213`); tested
  (`tests:126-132`). Projector/energy uses are sign-invariant regardless.
- `diffpca_frames_by_k` canonicalises the widest frame once and slices clones
  (`:299-300`): prefixes bit-equal (`tests:152-175`). Default grid (1,2,4,8,16)
  matches freeze §3 S1 (`:272`); uncentered default per freeze (`:252`,
  `SYNTHESIS-FREEZE.md:23`).
- **Centered ruling is correct** (`:22-28,168-176`): directed rows are ±Δᵢ, so
  the directed mean is identically zero and post-expansion centering would be
  vacuous; subtracting the undirected mean Δ̄ before expansion matches w1-14
  §7.1 ("Centered variant (subtract Δ̄)", `w1-14:327-328`). Probe: centered and
  uncentered directed frames match undirected-SVD projectors to ~1.3e-06
  (fp32 SVD noise). Orientation Δ = h_nonneg − h_neg (`:173`) matches `w1-14:321`.

### 1.8 `shuffled_diffpca_frame` derangement (`diffpca.py:331-413`)
Valid derangement verified by sweep: permutation, no fixed points, group-
preserving, for m=2..12 × 200 seeds, 0 failures (probe; single-fixed-point swap
and ≥2 rotation repairs at `:356-368` are algebraically sound). Deterministic
in `seed` (tested `tests:235-300`); singleton groups raise (`:346-350`).
The function explicitly disclaims primary-shuffle status (`:30-38,392-399`) —
correctly **not** the w1-13 §5 primary (that is gradient-DAS target permutation);
freeze lists diff-PCA-shuffled only as a timing-conditional SHOULD
(`SYNTHESIS-FREEZE.md:27`).

## 2. Findings

### BLOCKING
None in the Review-G implementation scope.

### MAJOR
None in the Review-G implementation scope.

### MINOR

- **MINOR-1 [literal recipe / circular test] Float64 QR deviates from the frozen
  fp32 recipe.** w1-12 §2 algorithm and the pilot are fp32 randn → fp32 QR
  (`w1-12:54-60`; `src/bbq_jpp/editing.py:449-454`); code QRs in float64 and
  rounds once (`controls.py:200-203`). VERIFIED: at d=2560, k=16 the projector
  differs from the literal fp32 recipe by 1.49e-06 Frobenius (bytes differ) —
  distribution unchanged, but frame hashes generated from the spec-literal recipe
  would not match this implementation's. The supporting test mirrors the
  implementation dtype (`tests/test_controls.py:74-84`), so it proves
  self-consistency, not spec-literal equality; the `<1e-10` identity it protects
  is not an operational requirement (nesting holds by construction, §1.1).
  Consistent with prior `r3-v4-controls.md` F12-2 [MINOR]. Fix: either amend the
  freeze to name the float64-rounded recipe normatively, or revert to fp32 QR
  and relax the test tolerance to ~1e-5. Decide **before** manifest hashes freeze.

- **MINOR-2 [seed API] Dual index/absolute convention is ambiguous out-of-domain;
  seed-type handling differs across modules.** `_effective_seed` passes any
  `seed ≥ base` through verbatim (`controls.py:103-107`), so
  `haar_trajectory(seed=910000)` ≠ `haar_trajectory(seed=haar_seed(910000))`
  (probe: `haar_seed(910000)=1820000`) — SAFE only because in-domain indices are
  `<100` (`:29-31` documents this). Separately, `controls` accepts any
  `numbers.Integral` and rejects negatives (`:76-82`), while `diffpca` requires
  exact `int` (rejects `np.int64`, probe) and **wraps** negative seeds mod 2⁶³
  (`diffpca.py:76-79`; `seed=-1` probe runs deterministically there but raises in
  `controls`). Latent manifest-reproduction trap only.

- **MINOR-3 [validation bypass] `complement_basis` skips seed validation at k=d.**
  The early return (`controls.py:260-261`) precedes seed resolution (`:262`), so
  `complement_basis(full_rank_Q, seed="bad")` and `seed=-5` silently return
  `[d,0]` (probe). Fix: resolve/validate the seed before the k=d return.

- **MINOR-4 [donor latent] One-shot iterables and flat-pool misuse.**
  (a) Membership inference consumes each group's iterable via `set(keys)`
  (`controls.py:339-343`) before `pool` is re-iterated (`:363`), so a mapping of
  generators raises a spurious "no donor" `ValueError` (probe; explicit
  category/polarity mode works). (b) A flat pool plus `category=/polarity=` is
  silently unfiltered (`:352-355`, probe). (c) A mapping value given as a string
  is iterated character-wise (`:342,363`). Production callers pass lists of keys
  (e.g. `tests:172-176`) — latent only.

- **MINOR-5 [polarity_means latent] Duplicate items double-count.**
  No duplicate-`item_key` check (`controls.py:433-461`): the same item listed
  twice weights its final twice in the group mean (probe: `[4/3, 2/3]` instead of
  `[1,1]`). Caller-built item lists from pair members are unique — latent only.
  Fix optionally: track seen keys per group and raise.

- **MINOR-6 [diffpca bound] k bound `min(2N, d)` exceeds the matrix rank
  `min(N, d)`.** Directed rows come in ± pairs, so rank ≤ min(N,d), yet
  `_validate_k` allows up to `min(2N,d)` (`diffpca.py:82-92,266,287`). VERIFIED:
  N=2, d=3 gives singular values [1.414, 1.414, 0] and k=3 silently returns a
  LAPACK-chosen null-space column; the test even enshrines k=2 for N=1
  (`tests/test_diffpca.py:141-144`), i.e. a purely null direction presented as a
  diff-PCA frame. No production impact (N=2544 pairs, k≤16 ≪ rank generic
  rank), but the bound should be `min(N, d)` — or columns beyond the numerical
  rank should raise.

- **MINOR-7 [derangement distribution] Fixed-point repair is non-uniform.**
  Uniformity probe at m=4, n=4000 seeds: per-derangement counts range 320–511
  vs 444 expected under uniformity (m=3 is uniform: 1976/2024). The repair at
  `diffpca.py:355-368` biases the shuffle distribution (vanishing as group size
  grows; production category groups are large). Acceptable for this explicitly
  disclaimed cheap S1 control (§1.8); it must not be cited as the uniform
  rejection-sampled permutation w1-13 §5.2 specifies for the primary scheme.

- **MINOR-8 [docs/test gaps] Overclaims and uncovered edges.**
  (a) Sign ruling claims frames are "comparable bit-for-bit" across
  platforms (`diffpca.py:40-44`): canonicalisation fixes sign ambiguity only;
  LAPACK SVD entries (and near-tie pivots) still platform-vary.
  (b) `complement_basis` at production d=2560 runs two square QRs
  (`controls.py:215-234`; cost already flagged `:252-254`): measured 1.37 s at
  d=1024 (2 threads) → ~21 s cubic-extrapolated at 2560, one-time — acceptable,
  but the projector shortcut remains preferable. Directed-SVD cost at production
  scale is likewise one-time (~9.3 s at N=512 probed).
  (c) Test gaps: no k=d−1 / max-k complement tests (only oversize rejection,
  `tests/test_controls.py:139-165`); no donor one-shot/duplicate-means tests;
  Haar reference test circular (MINOR-1).

## 3. Priority for parent reproduction

Nothing blocking. If the orchestrator wants the two cheapest hardenings before
the manifest freezes: (1) resolve MINOR-1 by naming the operative QR recipe in
the freeze (fp64-rounded vs literal fp32); (2) validate the seed before the
k=d return (MINOR-3, one line). MINOR-6 is worth fixing before any small-N reuse
of `diffpca` (e.g. G-EQ-style frames on ≲20 pairs).

UNKNOWN (out of scope): realised runner wiring (S/B/R counts, C2 single-draw),
Kaggle timing outcomes, and cross-platform frame-hash stability.
