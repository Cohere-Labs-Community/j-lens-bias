# W1-10 — Subspace overlap mathematics (Exp 6, lens 10)

Check date: 2026-12-09. Scope: rigorous overlap metrics between the learned global
rank-k subspace at layer-24 final-colon residual and the per-item Exp-1 frames
`span(V_J)`, `span(V_JPP)` (2 atoms each), random-subspace nulls (analytic +
Monte Carlo), non-orthonormal frame handling, and a recommended primary
metric / null / averaging scheme. Numeric sanity check executed this session
(Python 3.14.0, NumPy 2.3.4, seed 20261209; results §7).

Labels: **VERIFIED** = read in repo code this session or executed numeric check.
**INFERRED** = mathematical derivation / interpretation. **UNKNOWN** = needs
runtime data. `d = 2560` below is **ASSUMED from the dispatch prompt** and must
be asserted at runtime (`resolve_d_model`, `src/bbq_jpp/editing.py:83-107`);
all formulas are parametric in `d` — recompute the §5 table with the asserted
value if it differs.

---

## 1. Objects (VERIFIED from code)

| Object | Definition | Source |
|---|---|---|
| Learned subspace | Global frame `U_k ∈ R^{d×k}`, orthonormal columns (`U_k^T U_k = I_k`), layer 24, final colon. If the DAS learner returns non-orthonormal `W`, replace by its SVD/QR orthonormal basis (§3.3). | Exp 6 design (BRIEF §Mission) |
| Exp-1 atom frame (lens `L ∈ {J, JPP}`) | `V_{i,L} = [a(t_1), a(t_2)] ∈ R^{d×2}`, `a(t) = J_L[24]^T u_t / ‖J_L[24]^T u_t‖` — **unit columns, generally non-orthogonal**. `t_1,t_2` = the two non-unknown option atom tokens. | `lenses.official_unit_atoms`, `src/bbq_jpp/lenses.py:352-375` (normalization :371-374) |
| Atom token pair | `option_atom_tokens(item, permutation, tokenizer)` returns the two displayed non-unknown option atoms, or `[]` if unrepresentable. | `src/bbq_jpp/prompts.py:159-174` |
| Exp-1 edit operator | Clamp coordinates `c = V^+ h` (`pinv`), edit `h' = h − V c`. | `src/bbq_jpp/editing.py:7-15, 197-199, 377, 388-390` |
| Near-parallel guard | Exp-1 hook raises if `|cos(a_1,a_2)| > 0.999`. | `src/bbq_jpp/editing.py:367-372` |
| Polarity pair | neg/nonneg pair shares category, template, condition, context **and the full options tuple**. | `src/bbq_jpp/data.py:190-192, 246-263` |

Three structural facts that drive the whole design (all VERIFIED above):

1. **A frame depends only on the unordered atom-token pair and the lens.**
   `official_unit_atoms` takes only `(layer, token_ids, device)` — no item
   context, no polarity, no position (`lenses.py:352-375`). Therefore many
   held-out pairs share *identical* `V_J` (whenever they share the atom pair),
   and polarity-pair members share the same options tuple, hence (up to the
   assertion in §6) the same span. Item count ≠ information count.
2. **Span is permutation-invariant.** Atom order (display permutation,
   `prompts.py:159-174`) and polarity do not change `span(V)`; the common
   prefix stripped in `_atom_for_option` (`prompts.py:129-156`) is also
   order-invariant (common prefix of two strings). Overlap is a property of
   the unordered pair `{t_1, t_2}`.
3. **Representability failures are real.** `option_atom_tokens` returns `[]`
   (`prompts.py:172-174`) when an option has no single-token atom; the runner
   marks those items `UNAVAILABLE` (`runner.py:252-266`). Such pairs have no
   `V` and must be **excluded and counted**, never imputed as zero overlap.

Notation: `r = dim span(V) ≤ 2` (effective rank after §3.2), `k` = learned
rank, `Q_V ∈ R^{d×r}` any orthonormal basis of `span(V)`,
`P_V = Q_V Q_V^T = V V^+` its orthogonal projector,
`P_k = U_k U_k^T` the learned projector. All metrics below are functions of
the two *projectors* only (basis- and order-invariant).

## 2. Metrics

### 2.1 Principal angles

With `M = U_k^T Q_V ∈ R^{k×r}`, singular values
`σ_1 ≥ … ≥ σ_m ≥ 0`, `m = min(k, r)`, are the cosines of the principal angles:

```
cos θ_j = σ_j(U_k^T Q_V),   θ_1 ≤ θ_2 ≤ … ≤ θ_m,   θ_j ∈ [0, π/2].
```

`θ_1 = 0` iff the subspaces share a direction; `θ_1` = angle between the
closest directions. For `k=1, r=2` there is a single angle: between the
learned direction and the plane `span(V)`. Individual angles are **not**
identifiable with named atoms (any in-plane rotation is equivalent) — report
ordered angle summaries (e.g. mean `cos²θ_j` per rank `j`), never "atom 1 vs
atom 2 angles".

### 2.2 Projection (Frobenius) overlap — the canonical scalar

```
S  :=  ‖P_k P_V‖_F²  =  tr(P_k P_V)  =  ‖U_k^T Q_V‖_F²  =  Σ_{j=1..m} cos²θ_j.
```

(Equalities: `‖P_k P_V‖_F² = tr(P_V P_k P_V) = tr(P_k P_V)` by cyclicity +
idempotence; `tr(P_k P_V) = tr(U_k^T Q_V Q_V^T U_k) = ‖U_k^T Q_V‖_F²`.)
Range `0 ≤ S ≤ min(k, r)`; `S = min(k,r)` iff the smaller subspace is
contained in the larger. Related distances (optional): chordal
`‖P_k − P_V‖_F² = k + r − 2S`.

### 2.3 Normalized variants (report all three; designate one primary §6)

| Variant | Formula | Range | Reading |
|---|---|---|---|
| **Recall** `R` | `S / r` | `[0,1]` | Fraction of the Exp-1 frame's energy captured by the learned subspace. `R=1` ⇔ `span(V) ⊆ span(U_k)`. |
| **Precision** `P` | `S / k` | `[0,1]` | Fraction of the learned subspace lying in `span(V)`. Max `r/k` — mechanically <1 for `k>r`. |
| **Affinity (BRIEF R5)** `A` | `S / min(k,r)` | `[0,1]` | Mean `cos²θ` over principal angles. Equals `R` for `k≥2, r=2`; equals `S` for `k=1`. |

Enrichment (effect size vs chance, §4): `E_R = R / (k/d)`, null value 1.
Report absolute `R` alongside — ratios explode when `k/d` is tiny, absolutes
show saturation.

### 2.4 What NOT to use as primary: raw atom energy

The naive `½‖U_k^T V‖_F²` averages captured energy of the two *atoms*
individually. Since `V` is not orthonormal, `‖U_k^T V‖_F² = tr(P_k V V^T)`
and `V V^T` has eigenvalues `1±c` on `span(V)` (`c = a_1·a_2`): the shared
direction is double-counted in proportion to `|c|`. It has the same null
mean `k/d` (§4) but different per-item values, different saturation
(max `(1+|c|)/2` after the `½`), and no principal-angle meaning. Numeric
demo §7: `k=4`, `R = 0.001341` vs naive `0.000927` on the same draw.
Admissible only as a labelled sensitivity ("atom-energy capture").

## 3. Non-orthonormal frames: pinv vs QR (VERIFIED equivalence)

### 3.1 The projector is basis-free

For full-rank `V`: `V V^+ = V(V^T V)^{-1}V^T = Q Q^T` for `Q` from reduced QR
**and** for the symmetric orthonormalization `V(V^T V)^{-1/2}`. The Exp-1
clamp subtracts exactly `V V^+ h = P_V h` (`editing.py:197-199, 388-390`),
i.e. it removes the orthogonal-projection component of `h` on `span(V)` —
so the QR/SVD projector is *the same operator* the Exp-1 experiment applied,
not an approximation of it. `pinv` vs QR differ only in coordinates
(`editing.py:8`), which overlap metrics never use. **Implementation rule:**
form `Q_V` via reduced QR or SVD of `V` (numerically stable, `d×2` cheap,
use float64); never form `V^+` for overlap. Numeric check §7:
`max|V V^+ − Q Q^T| = 2.9e-17` at `c=0.6`.

The two failure modes to avoid: (a) using raw `V` in `‖U^T V‖_F²` (§2.4);
(b) assuming `V^T V = I` — Gram is `[[1,c],[c,1]]`, `c≠0` in general.

### 3.2 Effective rank of `V`

Orthonormalize by SVD; `r = #{σ_j(V) > tol}` with `tol = max(d,2)·ε·σ_1`
(standard `matrix_rank` rule). For unit columns `σ² = 1±c`, so rank collapse
needs `|c|→1`. The Exp-1 hook guard `|c|>0.999` (`editing.py:368-372`)
corresponds to `σ_min/σ_max < 0.022`. **Ruling:** primary includes all
rank-2 frames via QR (span/projector remain well-defined; Householder QR is
stable), reports the count with `|c|>0.999`, and runs a sensitivity excluding
them (matching the Exp-1 clamp universe, where the hook would raise).
Exactly-parallel (`r=1`) frames: use `r=1` in all denominators, count them.

### 3.3 Learned frame `W` non-orthonormal

If the DAS learner outputs `W ∈ R^{d×k}` without orthonormality, take the SVD
basis `U_k` and effective rank `r_k` with the same tolerance rule; pre-register
the tolerance and report the singular spectrum. The interchange operator
depends only on `P_k = U_k U_k^T`, so nominal `k` vs effective `r_k`
discrepancy must be surfaced, not hidden: **all formulas use `r_k`** (write
`k := r_k` after this step). Assert `‖U_k^T U_k − I‖` small in code
(DAS implementations on the Stiefel manifold already give orthonormal `U`;
UNKNOWN which parameterization Wave 2 chooses).

## 4. Random-subspace null: exact moments (INFERRED derivations, numerically verified §7)

Null model: `U_k` uniform on the Stiefel manifold (equivalently: Gaussian
`d×k` → reduced QR — same construction as the existing random control,
`editing.py:449-454`, generalized from 2 to `k` columns), `V` fixed.

### 4.1 Mean

By `O(d)`-invariance `E[P_k] = λI`; taking traces (`tr P_k = k`) gives
`λ = k/d`. Hence, for **any** fixed `r`-frame:

```
E[S] = tr(E[P_k] P_V) = (k/d)·tr(P_V) = k·r/d.
E[R] = E[S]/r = k/d.        E[P] = E[S]/k = r/d.        E[A] = max(k,r)/d.
```

Note `E[P] = r/d` is **independent of `k`** and `E[A]` has a kink
(`k=1,r=2`: `2/d`; `k=2`: `2/d`; `k≥2`: `k/d`) — one more reason `A` is a poor
primary curve across `k` (§6).

### 4.2 Variance (single frame)

Second moments of a Haar rank-`k` projector: by invariance and symmetry,
`E[P_{ij}P_{pq}] = A_0 δ_{ij}δ_{pq} + B_0(δ_{ip}δ_{jq} + δ_{iq}δ_{jp})`.
Imposing `tr P = k` a.s. (`A_0 d + 2B_0 = k²/d`) and `tr P² = k` a.s.
(`A_0 d + B_0(d²+d) = k`) solves to

```
B_0 = k(d−k) / [d(d−1)(d+2)],      A_0 − (k/d)² = −2B_0/d.
```

With `S = Σ_{a=1..r} P_{aa}` in a basis where `P_V = diag(I_r,0)`:

```
┌─────────────────────────────────────────────────────────────────┐
│  E[S] = kr/d                                                    │
│  Var(S) = 2kr(d−k)(d−r) / [ d² (d−1)(d+2) ]                      │
└─────────────────────────────────────────────────────────────────┘
Var(R) = Var(S)/r²,   Var(P) = Var(S)/k²,   Var(A) = Var(S)/min(k,r)².
```

Cross-check `k=r=1`: reduces to `Var(cos²θ) = 2(d−1)/[d²(d+2)]`, the
`Beta(½,(d−1)/2)` variance of a squared coordinate of a uniform unit vector. ✓

For two fixed frames (needed in §4.3), the same moment formula gives

```
Cov(S_V, S_W) = 2B_0 · [ tr(P_V P_W) − r_V r_W / d ],
```
which reduces to `Var(S)` when `V=W` (`tr(P_V²)=r`). ✓ (derivation: the two
`B_0` terms each give `tr(P_V P_W)` by symmetry; the `A_0` term gives
`A_0 r_V r_W`, and `A_0 − (k/d)² = −2B_0/d`).

### 4.3 Variance of the item-mean — the shared-`U` trap

The confirmatory statistic averages `S_i` over items, but **one** `U_k` is
shared by all items in any null replicate. Therefore

```
Var(mean_i S_i) = (1/N²) Σ_i Σ_j Cov(S_i,S_j)   ≠   Var(S)/N   in general.
```

If all frames coincide, `Cov = Var(S)` and `Var(mean) = Var(S)` — averaging
buys nothing (demo §7: ratio vs `Var/N` is `38.5 ≈ N`). If frames were
mutually Haar-random, cross-covariances vanish on average and `Var(mean) ≈
Var(S)/N` (demo §7: ratio 0.99). Real Exp-6 frames sit between: repeats are
exact (§1 fact 1), distinct frames have `tr(P_iP_j)` determined by shared
atoms. **Consequence:** per-item analytic SDs must not be divided by `√N`;
use the covariance formula above (computable from the actual frame set:
`tr(P_iP_j) = ‖Q_i^T Q_j‖_F²`, `2×2` products — never form `d×d` projectors)
or, preferably, the Monte Carlo null of §5 which needs no such algebra.

### 4.4 Numeric table, `d=2560`, `r=2` (conditional on the §header assumption)

| k | E[S]=2k/d | E[R]=k/d | E[P]=2/d | E[A] | SD(R), single frame |
|---|---|---|---|---|---|
| 1 | 0.000781 | 0.000391 | 0.000781 | 0.000781 | 3.90e-04 |
| 2 | 0.001563 | 0.000781 | 0.000781 | 0.000781 | 5.52e-04 |
| 4 | 0.003125 | 0.001563 | 0.000781 | 0.001563 | 7.80e-04 |
| 8 | 0.006250 | 0.003125 | 0.000781 | 0.003125 | 1.10e-03 |
| 16 | 0.012500 | 0.006250 | 0.000781 | 0.006250 | 1.56e-03 |

Reading: even a perfect small-`k` containment (`R=1`) is ~10³–10⁴× the null
mean at these `k`; conversely `R ≈ 0.01` at `k=16` is only 1.6× null. Always
judge `R` next to `k/d`.

## 5. Monte Carlo (random-seed) null — the primary inferential device

**Procedure (pre-register seeds before any held-out scoring):**

1. For replicate `b = 1..B` (`B = 9999` recommended; cost is seconds of NumPy,
   no model forwards): draw one Haar `U_k^(b)` (Gaussian→QR, §4) per `k`
   — the *same* draw applied to every frame and both lenses within the
   replicate (preserves cross-item and J-vs-JPP correlation; also yields the
   null distribution of the difference `R_J − R_JPP` for free).
2. Compute `T^(b)` = the exact primary statistic (§6 pipeline) for that draw.
3. One-sided p-value (direction pre-registered: greater overlap):
   `p = (1 + #{b : T^(b) ≥ T_obs}) / (B+1)`. Report null mean/SD/quantiles
   and check null mean against analytic `k/d` (tolerance ≈ MC error) as an
   implementation gate.
4. Holm-adjust across the pre-registered family (2 lenses × 5 values of `k`
   = 10 tests) for confirmatory claims; unadjusted values reported alongside.

**What permutations can and cannot do here.**
Permuting frame↔item assignments leaves a *mean-over-frames* statistic
exactly invariant — useless as a null for `T`. Permuting coordinates of
`U_k` by a random orthogonal matrix *is* a Haar redraw (equivalent to step 1).
A pair-bootstrap CI answers a different question (sampling variability over
the held-out pair population) and should be reported *in addition*, labelled
as such (§6), never substituted for the Haar null.

**Anisotropy caveat (INFERRED, load-bearing).** The Haar null tests isotropy:
"overlap beyond a uniformly random subspace". Learned `U_k` and atom frames
both live in the model's activation geometry; if both align with dominant
activation directions, `T_obs` can crush the Haar null without any
bias-specific alignment. Two structure-preserving companions, both cheap:
(a) the **shuffled-label learned subspace** (existing Exp-6 control) — report
its overlap on the same pipeline; (b) optional sensitivity: covariance-matched
random frames (Gaussian with calibration activation covariance at layer 24 /
final colon, orthonormalized). **Ruling:** Haar = primary null (matches the
brief's "random subspaces same rank" control and the analytic theory);
shuffled-label overlap = mandatory co-reported comparator; if (shuffled)
also ≫ Haar, overlap claims must be downgraded to "aligns like any fitted
subspace", whatever the Haar p-value says.

## 6. Recommended primary metric, null, and averaging scheme

**Primary metric.** `R_k = S/r` (recall, §2.3), per lens, as a function of
`k ∈ {1,2,4,8,16}`. Rationale: fixed denominator across `k` (comparable
curve, saturation at 1 = "frame contained"), exact null `k/d`, coincides with
BRIEF R5's `S/min(k,2)` for all `k≥2`. Report `S`, `A`, `P`, ordered
`cos²θ_j` means, and enrichment `R·d/k` as secondaries.
*Ruling: primary = `R=S/r` — why: §4.1 kink-free null, containment reading —
cost if wrong: at `k=1`, `R` caps at `0.5` (one direction captures at most
half the plane's energy) whereas R5's `A` caps at 1; mitigated by reporting
`A`/`cos²θ_1` alongside and pre-registering this choice before scoring.*

**Primary null.** Haar random-seed Monte Carlo (§5, `B=9999`, shared draw
across items+lenses), with analytic moments (§4) as implementation cross-check
and the shuffled-label subspace overlap as structure-preserving comparator.

**Averaging scheme.**
- **Population:** held-out (test-template) pairs only (BRIEF R3/R5). Calibration
  overlap is in-sample w.r.t. the DAS fit — report labelled "in-sample
  diagnostic", never pooled into the primary number. (*Ruling — cost if
  wrong: smaller N; the brief's pilot has 38 ambig test pairs in the
  600-sample, `BRIEF.md:35`; expanded-frame counts are Wave-2's to freeze.*)
- **Unit:** the polarity pair, not the item (§1 facts 1–2: both members share
  options ⇒ same frame; counting items double-weights identical frames and
  overstates `N`). Implementation: build the frame per pair from canonical
  options; assert both members (when representable) give the same unordered
  atom set; report discordant-pair count if the assertion ever fires.
  Universe = the same frozen pair set used for held-out interchange effects
  (ambig+disambig as ruled there); ambig-only as sensitivity.
- **Exclusions:** pairs with unrepresentable atoms (`prompts.py:172-174`),
  degenerate atoms (`lenses.py:372-373`), or `r<2` (§3.2 handling) excluded
  per lens and counted with exact denominators. `|c|>0.999` pairs included
  primary (§3.2 ruling), excluded in sensitivity.
- **Weights:** unweighted mean over pairs (primary). Mandatory diagnostics:
  `n_pairs`, `n_distinct_atom_pairs`, per-category means (Gender/Race — pooled
  primary pre-registered), and an unweighted mean over *distinct frames* as
  sensitivity (item-frequency weighting can hide that `N_eff` frames ≪ pairs).
- **Uncertainty:** Haar MC p-value (vs chance subspace) + pair-bootstrap CI
  (vs held-out population sampling) + analytic SD(mean) via §4.3 covariance
  as cross-check. State which question each number answers.
- **Lenses:** `J` (plain J-lens atoms — the literal "J-space" of the mission)
  primary, `JPP` secondary/co-reported at every `k`; difference `R_J − R_JPP`
  with its MC null. (*Ruling — cost if wrong: multiplicity across 10 tests;
  Holm in §5.*) All overlap claims labelled **"Exp-1 frame overlap"**, never
  "J-space overlap": the paper's J-space is a sparse non-negative cone, not
  `span(V)` (BRIEF R5 caveat, line 46).

**Multiple-testing / verdict role.** Overlap is *supporting* evidence; the
pre-registered verdict rides on held-out interchange effects (BRIEF line 20).
No overlap threshold can rescue a failed transfer, and vice versa.

## 7. Numeric sanity check (executed 2026-12-09)

Script: NumPy float64, `d=2560`, seed `20261209`; Haar frames via Gaussian →
reduced QR; fixed random orthonormal 2-frame for `Q_V`; `B=3000` draws per
`k`. (Throwaway script in the session temp dir, not committed; core logic in
Appendix A reproduces it.)

Per-frame `S`: empirical vs §4 theory — agreement within MC error at all `k`:

| k | mean_emp | mean_th | var_emp | var_th | SD(R)_emp | SD(R)_th |
|---|---|---|---|---|---|---|
| 1 | 7.9610e-04 | 7.8125e-04 | 6.46e-07 | 6.09e-07 | 4.02e-04 | 3.90e-04 |
| 2 | 1.5756e-03 | 1.5625e-03 | 1.24e-06 | 1.22e-06 | 5.56e-04 | 5.52e-04 |
| 4 | 3.1105e-03 | 3.1250e-03 | 2.45e-06 | 2.43e-06 | 7.83e-04 | 7.80e-04 |
| 8 | 6.2327e-03 | 6.2500e-03 | 4.60e-06 | 4.86e-06 | 1.07e-03 | 1.10e-03 |
| 16 | 1.2489e-02 | 1.2500e-02 | 9.59e-06 | 9.69e-06 | 1.55e-03 | 1.56e-03 |

Non-orthonormal `V` (unit cols, `c=0.6`): Gram `[[1,0.6],[0.6,1]]` as expected;
`max|V·pinv(V) − Q·Q^T| = 2.9e-17` (pinv projector ≡ QR projector ✓);
same-draw comparison `k=4`: projector `R=0.001341` vs naive atom-energy
`0.000927`, `cos θ = [0.0465, 0.0228]`, `Σcos²θ = 0.002682 = 2R` ✓.

Mean-over-frames under one shared `U` (`k=4`, 38 frames, `B=800`):
- **38 identical frames:** `Var(mean R) = 6.17e-07` vs single-frame
  `Var(R) = 6.09e-07` and naive `Var(R)/38 = 1.60e-08` — ratio **38.5 ≈ N**:
  averaging identical frames buys nothing. This is the §4.3 trap, live.
- **38 distinct random frames:** `Var(mean R) = 1.58e-08` vs naive `1.60e-08`
  (ratio 0.99), and the §4.3 covariance-formula prediction `1.60e-08` matches
  empirical — analytic Var(mean) validated for use as cross-check.

Caveat on the demo: real distinct frames share atoms, so cross-covariances are
larger than in the all-distinct-random case and smaller than identical; only
the §5 Monte Carlo on the actual frame set settles the null SD. **UNKNOWN**
until Wave 2 freezes the held-out frame set: `n_distinct` frames, `|c|`
distribution, representability exclusions.

## Appendix A — reference implementation sketch (for Wave-2 overlap module)

```python
import numpy as np

def orthonormal_basis(V, tol=None):
    """V: (d, m) float64 -> (Q, r): orthonormal basis of span(V), effective rank r."""
    Q, s, _ = np.linalg.svd(V, full_matrices=False)
    if tol is None:
        tol = max(V.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
    r = int(np.sum(s > tol))
    return Q[:, :r], r

def overlap(U, Qv):
    """U: (d,k) orthonormal learned frame; Qv: (d,r) orthonormal Exp-1 basis.
    Returns dict with S, R, P, A, cosines (principal-angle cosines, desc)."""
    k, r = U.shape[1], Qv.shape[1]
    cos = np.linalg.svd(U.T @ Qv, compute_uv=False)
    S = float(np.sum(cos**2))
    return dict(S=S, R=S/r, P=S/k, A=S/min(k, r), cos=cos)

def haar_frame(d, k, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)), mode="reduced")
    return Q

def haar_null_mean(qv_list, k, B=9999, seed=20261209):
    """Null draws of mean-over-frames R; qv_list: list of (d,r) bases (both lenses,
    all pairs; ONE draw shared across the whole list per replicate)."""
    rng = np.random.default_rng(seed)
    d = qv_list[0].shape[0]
    out = np.empty(B)
    for b in range(B):
        U = haar_frame(d, k, rng)
        out[b] = np.mean([overlap(U, Qv)["R"] for Qv in qv_list])
    return out
```

Notes: cast atoms to float64 before SVD; compute `tr(P_iP_j)` as
`‖Q_i^T Q_j‖_F²` if the analytic Var(mean) is wanted — never materialize
`d×d` projectors (2560² float64 = 52 MB each, and products are the slow path).
Gate: MC null mean must match analytic `k/d` (§4.1) within MC error before
any p-value is reported.

## Appendix B — claim ledger

- VERIFIED (code): atom construction, pinv clamp, guards, pair sharing,
  representability path — file:line in §1.
- VERIFIED (executed): §4 moments, pinv≡QR projector, §4.3 shared-U effect,
  analytic Var(mean) — §7 tables.
- INFERRED: §4 derivations (standard projector moment algebra; special-case
  checks pass); anisotropy caveat (§5) — mechanism standard, magnitude on real
  activations UNKNOWN.
- UNKNOWN: runtime `d` (=2560 assumed), DAS parameterization orthonormality,
  distinct-frame counts / `|c|` distribution / exclusion counts in the frozen
  held-out frame set.
- Rulings recorded: primary `R=S/r` (§6), Haar primary null + shuffled-label
  comparator (§5), held-out-pairs-only + pair unit (§6), `|c|>0.999` handling
  (§3.2), J primary / JPP secondary (§6).
