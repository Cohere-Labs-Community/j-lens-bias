# Lens 12 — Random-subspace control design (interchange, not clamp)

Check date: 2026-12-09. Scope: design of the random-subspace control for
Experiment 6 only (w1-12). Read-only scout; no results claimed.
Evidence labels: VERIFIED = read in repo / reproduced numerically this session;
INFERRED = derivation or planning judgement; UNKNOWN = not yet knowable.
Key repo anchors: `research/exp6/BRIEF.md:6,15-20,42-46`;
`src/bbq_jpp/editing.py:1-20,419-557`; `src/bbq_jpp/data.py:16-20`;
`src/bbq_jpp/runner.py:94`; `reports/01-run-integrity.md:25,47`.

## 0. Decision summary (proposed freeze for Wave-1 synthesis)

| # | Decision | One-line reason |
|---|---|---|
| D1 | PRIMARY random control = unscaled Haar-random orthonormal k-frames, same interchange operator as learned, same k ∈ {1,2,4,8,16}, d=2560 | Matches BRIEF "random subspaces same rank" (BRIEF:17); no other operator is a like-for-like null |
| D2 | One frame per (seed, k) trajectory, shared across **all** held-out pairs/categories/directions; seeds are replicates of the whole curve | Mirrors the single learned subspace; per-pair fresh frames would be a different estimand and would hide common-mode frame variance |
| D3 | Nested frames across k: one Gaussian draw per seed, QR once, U_k = first k columns | Marginally Haar at every k (VERIFIED numerically, §2), energies monotone in k, paired curve, 1 QR/seed |
| D4 | Target S=100 seed trajectories; cost ladder {100,50,32,20} chosen by a calibration timing benchmark **before** any held-out scoring | Seeds are the only replication of frame randomness; item N (38 pilot pairs) is the binding power constraint, so >100 is waste and <20 cannot resolve even p≈0.05 |
| D5 | **No norm/energy rescaling in the primary control.** Per-pair delta-norm-matched random interchange is a Tier-2 sensitivity (first 20 seeds), never the primary gate | Rescaling destroys interchange semantics (extrapolation ≫ source, §4); pilot clamp logic does not transfer (§5) |
| D6 | Mandatory reporting of retained energy ρ and delta norms for learned vs random at every k | Makes the magnitude-vs-direction confound visible instead of hidden; random ρ̄ must ≈ k/2560 (implementation gate) |
| D7 | Random rotation of the learned frame is **not** an additional control arm | Within-frame rotation leaves the projector exactly unchanged (vacuous); ambient rotation ≡ Haar draw (same distribution) — §6 |
| D8 | Seed list, frame hashes, and chosen S frozen in the manifest before held-out forwards; hash mismatch at runtime = hard fail | Torch RNG streams are not guaranteed stable across versions (UNKNOWN); seed alone is not provenance |

## 1. Operator being controlled

Interchange edit at layer 24, final-colon position (BRIEF:43, R6 frozen),
for pair i with base activation h_b,i and source activation h_s,i
(same context/options, opposite polarity), Δ_i = h_s,i − h_b,i ∈ R^d, d=2560
(VERIFIED: `runner.py:94` asserts hidden_size 2560 for the pinned 4B):

    U ∈ R^{d×k}, UᵀU = I_k;   P_U = UUᵀ
    h' = h_b + P_U(h_s − h_b) = (I−P_U)h_b + P_U h_s
    δ(U,i) = P_U Δ_i;   retained energy ρ(U,i) = ‖P_U Δ_i‖²/‖Δ_i‖²
    "full effect" = interchange with k=d (P=I, ρ=1) (BRIEF R4, line 45)

Direction(s) of interchange (which polarity is base) are fixed by the
estimand/pair lenses; the random control **mirrors the learned evaluation
exactly** — same direction(s), same pairs, same site, same scorer
(margin m, BRIEF R1 line 42). If both directions are evaluated, the same
(seed,k) frame is reused for both (paired), and costs in §3 double.

Effect record per (pair i, seed s, rank k): e_{i,s,k} = m_edit − m_base.
Per-seed curve value ē_{s,k} = mean_i e_{i,s,k}; fraction recovered
f_{s,k} = ē_{s,k} / effect_full. All per-(i,s,k) records are retained
(19,000 rows at N=38, S=100 — trivial); never store only means, so the
statistics lens can resample items and/or seeds as pre-registered.

## 2. PRIMARY control: exact construction

Algorithm (generalizes the pilot's seeded QR construction,
`editing.py:448-454`, from k=2 to k_max=16; CPU generator, float32):

```python
def haar_trajectory(seed: int, d=2560, kmax=16):
    g = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn(d, kmax, generator=g, dtype=torch.float32)   # [2560,16]
    Q, R = torch.linalg.qr(G, mode="reduced")                    # Q [2560,16]
    signs = torch.sign(torch.diagonal(R)); signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)        # canonical signs, as pilot editing.py:452-454
    return Q  # U_{seed,k} = Q[:, :k]

SEED(s) = 910_000 + s,  s = 0..S_max-1,  S_max = 100   # frozen list, prefix used
```

Properties (VERIFIED numerically this session, numpy, d=2560, 400 seeds,
fixed unit Δ):
- Marginal Haar: E[ρ]=(k/d): k=1,2,4,8,16 →
  0.00039, 0.00078, 0.00156, 0.00313, 0.00625 (empirical means matched
  theory within MC error). Exact law for fixed Δ: ρ ~ Beta(k/2,(d−k)/2);
  relative sd ≈ √(2/k) (measured 1.53, 0.98, 0.71, 0.50, 0.36).
- Nesting is exact: span(Q[:,:k]) equals span of QR(G[:,:k]) up to column
  signs (projector Frobenius diff ~1e-16 in test), so U_k ⊂ U_{k'} for
  k<k' and ρ(U_k,i) is non-decreasing in k for every (i,s). Signs are
  irrelevant anyway: P_U is invariant to per-column sign flips.
- Expected delta norm under Haar: E‖P_UΔ‖ ≈ √(k/d)·‖Δ‖
  (k=16: 7.9% of ‖Δ‖; k=1: 2.0%).

Rules that make this a valid null (all pre-registered, before held-out):
1. Frames are drawn **independently of everything**: no conditioning on
   held-out (or calibration) Δ_i, learned frames, or outcomes; no rejection
   sampling, no seed cherry-picking. All S trajectories are reported
   (faint per-seed curves + mean), not just the mean.
2. One global frame per (s,k) for all pairs, both categories, both
   directions. Per-category or per-pair frames would give the null extra
   chances to align and would not mirror the single learned subspace.
3. Learned frames must be orthonormalized the same way (QR/SVD of the DAS
   matrix) before the hook, so both arms feed the hook a [d,k] orthonormal
   U and the hook computes the same projector formula. (DAS-side lens owns
   this; flagged as dependency.)
4. Runtime identity gates per frame: shape [2560,k], dtype float32,
   max|UᵀU−I| < 1e-4, min|diag(R)| > 0 (full rank; a.s. for k≤16≪d).
5. Provenance per frame: seed, S index, k, d, dtype, torch version,
   sha256 over the contiguous float32 bytes of Q16 (and derived U_k).
   Frames are generated inside the Kaggle kernel from seeds and the hash
   asserted against the committed manifest before scoring; mismatch =
   hard fail, no silent regeneration with different libraries. Storage is
   trivial: 100 × [2560,16] fp32 ≈ 16 MB (outside Git, per AGENTS.md).
6. Seed-range disjointness: random-control seeds [910000, 910100) must not
   overlap DAS-init or shuffled-label learner seeds (their ranges are
   UNKNOWN to this lens; synthesis must register all three ranges).

Why nested rather than independent-per-k draws? The per-k marginal null is
Haar either way (VERIFIED above), so nesting does not bias any per-k test.
It buys: (a) paired/common-random-number curve (smoother, lower-variance
slopes), (b) monotone random energy in k by construction, matching the
learned curve's within-frame nesting if the learner nests, (c) one QR per
seed. Cost: the 5 null points of one trajectory are correlated — the
statistics lens must not treat curve points as independent (but per-k
marginals/CIs remain valid). If synthesis prefers independence, substitute
seed = 910000 + 1000·k_index + s with identical everything else; the
estimand per k is unchanged.

## 3. How many seeds per k: power vs Kaggle cost

### 3.1 Cost is forwards, and forwards are exact arithmetic

Random-arm forwards = 5 · S · N_dir, where N_dir = directed held-out pairs
(N_pairs × directions evaluated). Frame generation and hook application
are negligible next to a 4B forward (INFERRED; QR of [2560,16] is ms-scale).

| N_dir | S=20 | S=32 | S=50 | S=100 |
|---:|---:|---:|---:|---:|
| 38 (pilot held-out pairs, 1 direction; BRIEF:35) | 3,800 | 6,080 | 9,500 | 19,000 |
| 76 (38 pairs × 2 directions) | 7,600 | 12,160 | 19,000 | 38,000 |
| 200 (expanded-N illustration) | 20,000 | 32,000 | 50,000 | 100,000 |

Per-forward wall time for the **production interchange path** is UNKNOWN:
the pilot kernel's total runtime was 1,910.894 s on a Tesla T4
(`reports/01-run-integrity.md:25`), but its `forward_count` is a PASS-unit
count and "must not be cited as compute cost" (line 47), and pilot units
included 31-layer lens readouts that interchange scoring does not need.
Time conversion must therefore come from a benchmark, not the pilot:
run ≥50 calibration-pair forwards through the exact production code
(batched or not, as it will ship), take median sec/forward t_b, and use
projected(S) = 1.5 · t_b · 5 · N_dir · S (1.5 = safety factor).
Illustrative only (not measurements): at t=0.1 s/fwd, 19,000 fwd ≈ 32 min;
at t=0.5 s/fwd ≈ 2.6 h. Batching pairs under one shared frame is possible
in principle (pilot `_BlockHook` already applies one edit across batch
rows, `editing.py:276-292`) but source-per-row plumbing is Wave-2 work;
whether it is implemented changes t_b by an UNKNOWN factor — the benchmark
must use the shipping path.

### 3.2 What seeds buy statistically

Decompose a seed's aggregate random effect ē_{s,k} = μ_k + b_s + ε̄_s,
where b_s is the frame's common-mode propensity across items (a frame that
happens to align with the shared Δ direction moves all pairs alike).
Then Var(mean over seeds) ≈ σ²_b/S + σ²_ε/(S·N). Two consequences:
- **Item/template variance is untouched by seeds.** With N=38 pilot pairs
  (BRIEF:35; expanded N is lens-09's UNKNOWN), generalization error is
  item-bound. S beyond ~100 buys almost nothing; spending the Kaggle
  budget on items (expansion lens) beats spending it on seeds.
- **Seed variance is common-mode**, so it does not average down with N —
  only with S. SE_seed = σ_b/√S: S=20→0.22σ_b, 50→0.14σ_b, 100→0.10σ_b.
- Monte-Carlo rank resolution: a "learned beats all random seeds" p-value
  has floor 1/(S+1): S=20→0.048, 50→0.020, 100→0.0099. Per-k rank-p gates
  under Holm over 5 ranks would need S≥99; this lens recommends the
  SUPPORT gate rest on effect fractions with CIs (learned fraction high,
  random fraction CI low, paired learned−random difference CI > 0 —
  numbers owned by the statistics lens/BRIEF R7), with rank-p reported at
  its stated resolution, not as the sole gate. S=100 keeps that option open.

### 3.3 Recommended freeze rule (D4)

```
Target S = 100 (seeds 910000..910099, prefix rule).
Before any held-out scoring: benchmark t_b on calibration pairs (timing only).
Choose the largest S in {100, 50, 32, 20} with projected(S) ≤ 150 min,
where projected includes the Tier-2 arm: 1.5 · t_b · 5 · N_dir · (S + 20)
(150 min is a proposed guardrail for synthesis to set/confirm; the Kaggle
 session quota is UNKNOWN to this lens).
Floor: if even S=20 projects over budget, do NOT silently cut seeds —
escalate (batching fix / drop Tier-2, §4) and record an orchestrator
ruling. Choosing S by calibration timing/variance only — never by
held-out outcomes — does not bias the null (frames are outcome-independent).
Optional calibration variance check: estimate σ_b from the first 20 seeds
on calibration pairs; if σ_b/√S_chosen > 0.02·|effect_full^calib| and a
larger ladder step fits the time budget, take it. Log t_b, σ_b, chosen S.
```

Note the linear-null reference: since E[P_U]=(k/d)I, the linearized
expected random effect is (k/d)·(full linearized effect) — i.e. 0.04%…0.63%
of full for k=1…16. The random curve should sit near zero but slightly
positive-proportional to k; a large random effect at small k signals
nonlinear downstream sensitivity to perturbation, which is itself
reportable (negative/inconclusive results preserved per AGENTS.md).

## 4. Should random frames be energy/norm-matched to learned frames?

**Short answer: no for the primary control; yes as a clearly-labelled
Tier-2 sensitivity. The alignment-dependence of ‖δ‖ is the hypothesis,
not a nuisance to be normalized away — but it must be measured and shown.**

The concern is real: ‖δ(U,i)‖ = √ρ(U,i)·‖Δ_i‖ depends on frame alignment
with Δ_i. A DAS-learned frame is trained so its coordinates reproduce the
source behaviour under swapping; it will typically capture ρ_L ≫ k/d,
while Haar captures ρ_R ≈ k/d (≤0.63% at k=16, §2). So learned-vs-random
outcome differences mix two ingredients: (a) direction specificity,
(b) sheer displacement magnitude. Downstream of layer 24 sit 7 more blocks
+ final norm/head; a large off-target displacement can move the margin by
disruption alone. A skeptic can therefore say "of course the learned frame
wins — it moves the activation 10–30× farther." Options:

- **A. Unmatched Haar (PRIMARY, D1/D5).** Estimand: "a rank-k subspace with
  no training, given the same interchange operator." This is exactly the
  BRIEF control ("random subspaces same rank", line 17) and the standard
  DAS-style random-interchange baseline (INFERRED from the brief's framing;
  DAS lens owns literature verification). It does **not** by itself separate
  (a) from (b) — hence D6 diagnostics and Tier-2 below.
- **B1. Per-pair delta-norm-matched random (Tier-2 sensitivity).**
  δ^matched_{R,i} = λ_i·P_RΔ_i, λ_i = ‖P_LΔ_i‖/‖P_RΔ_i‖ (λ_i:=0 and flagged
  if ‖P_RΔ_i‖=0). This mirrors the pilot's per-item matching (§5) applied
  to interchange deltas. It answers: "given the *same per-pair displacement
  magnitude* as the learned edit, does a random direction (constrained to
  the random frame's projection of Δ_i) move the margin?" Typical λ is
  large (√(ρ_L/ρ_R); e.g. ρ_L=0.3, k=4 ⇒ λ≈14), so h′ is an extrapolation
  far beyond the source activation along P_RΔ_i — off the (h_b,h_s) manifold
  — and any effect (or damage) admits a magnitude reading. That is precisely
  why it is a sensitivity, not the gate: if B1 also produces large effects,
  the interpretation is downgraded to "magnitude-consistent"; if it produces
  ~none despite equal norms, direction specificity is strengthened.
  Report per k: λ_i median/p90/max and fraction λ>5, >10. Cost: run only
  the first 20 seeds (prefix) × 5 × N_dir extra forwards; no cap on λ
  (capping breaks the matching it exists to provide).
- **B2. Constant-factor matching** (one λ_{s,k} from mean energies,
  computed on calibration Δ only): preserves per-pair relative magnitudes
  but matches no individual pair's norm; still extrapolates by the same
  huge factor. Rejected in favour of B1 (pilot precedent is per-item;
  downstream sees per-pair norms).
- **C. Energy-matched frame selection** (choose/reject Haar frames until
  ρ̄_R ≈ ρ̄_L): infeasible and biased — P(Haar k-frame with ρ̄≈0.3 at k=4)
  is astronomically small, conditioning on held-out Δ leaks, and the
  conditioned distribution is no longer the null. Rejected.
- **E. Random subspace inside the Δ-span** (e.g. random rotation within a
  top-m PC span of calibration Δ's): matches energy much better and tests
  "any Δ-aligned subspace?" — but that question is already covered by the
  diff-PC baseline worker (LEDGER:26) and it partially trains on Δ. Optional
  Tier-3 only if budget remains; not required for the SUPPORT/FAILURE rule.

Mandatory diagnostics (D6) regardless of arm: per k and condition —
mean/median ρ_i, mean/median ‖δ_i‖, ‖Δ_i‖, ‖P_LΔ_i‖ (learned reference),
and for random the theory check ρ̄_R ≈ k/2560 within MC error
(SE from §2 Beta sd /√(S·N) for the mean, with the common-mode caveat).
A random ρ̄_R far from k/d indicates a construction bug (non-Haar draw,
frame reuse, wrong slice) and must hard-fail the run before scoring.

## 5. Contrast with pilot RandomHook: why the norm logic differs

Pilot facts (VERIFIED, `editing.py`): treatment is a **zero clamp** —
δ_treat = −α·P_V h (remove h's component in the 2-atom J frame,
lines 7-15, 385-400); RandomHook draws a seeded random **2-D** orthonormal
frame by the same Gaussian+QR recipe (lines 448-454), forms the analogous
removal δ_raw = P_R h, then **rescales per item to the treatment's realized
norm** ‖δ‖ = ‖δ_treat‖, asserting the match within ±10% (lines 463-489;
`build_random_hook` docstring lines 543-549). The pilot ran a single
seeded frame (UNIT_SEEDS=(0,), `data.py:18`) — adequate as one matched
perturbation comparator, not as a distribution over subspaces; Exp 6 needs
the distribution (§3).

| Aspect | Pilot clamp + RandomHook | Exp 6 interchange + random |
|---|---|---|
| Treatment operator | h′ = h − P_V h (delete a component toward absolute zero) | h′ = h_b + P_U(h_s−h_b) (swap U-coords to source values) |
| What δ is made of | h itself, projected | the *pair difference* Δ, projected |
| Why rescale the control? | The claim is "removing *this* direction matters"; unscaled, random removal is ‖P_R h‖≈√(2/2560)‖h‖≈2.8%‖h‖ — a near-no-op whose nullity would say nothing about direction. Matching norms isolates direction in a *deletion* whose magnitude is item/frame-accidental | The learned frame's large ρ_L is **trained-for**: capturing Δ's causally relevant components *is* the subspace hypothesis. Rescaling random δ by λ≈10-30× breaks the swap semantics — h′ is no longer any partial source activation but an extrapolation beyond h_s, off-manifold; its effect measures extrapolation damage, not interchange |
| Frame fitted to maximize/control the moved quantity? | J atoms fixed by lens; ‖P_V h‖ not optimized by frame choice | DAS frame fitted precisely so swapping its coords reproduces source behaviour ⇒ ρ_L ≫ k/d expected under the hypothesis |
| k=d consistency | No analogue (clamp at k=d deletes everything) | Matched and unmatched coincide at k=d (λ=1), tying the control to the R4 full-effect denominator; rescaling would sever that |
| Role of norm matching | Primary fairness device (without it the pilot control is vacuous) | Secondary sensitivity only (Tier-2 B1): informative if it also moves the margin, but it estimates a *different* quantity (norm-matched perturbation), so it must never silently replace the same-rank null |

In one line: in the pilot, norm is a confound to be removed because the
treatment did not earn its norm; in interchange, earned norm (energy
capture) is part of the treatment, so the primary null keeps its natural
norm and the burden is met by reporting ρ/‖δ‖ (D6) plus the Tier-2
matched sensitivity with its interpretation pre-registered (§4).

## 6. Random rotation of the learned frame: needed?

**No — as an additional arm it is either vacuous or identical to D1.**
Two distinct meanings must not be conflated:

1. **Rotation within the learned frame**, U′ = U_L·Q, Q∈O(k) (includes
   permutations, sign flips, any invertible basis change):
   P_{U′} = U_LQQᵀU_Lᵀ = P_{U_L} exactly. Every δ, ρ, and margin is
   bit-for-bit the learned result (up to fp rounding). It controls nothing.
   Its only legitimate use is a **unit test**: assert hook outputs are
   invariant under U→UQ (catches implementations that secretly depend on
   basis — per-coordinate clipping, partial-coordinate swaps, pinv
   tolerance artefacts). No Kaggle forwards should be spent on it.
   (For a non-orthonormal learned basis W with P=WW⁺, the same invariance
   holds for any invertible k×k transform, since WW⁺ is the orthogonal
   projector onto range(W).)
2. **Ambient rotation**, U′ = R·U_L, R Haar-distributed in O(d): the span
   of U′ is a uniform Haar k-subspace (Haar measure is rotation-invariant;
   VERIFIED maths, standard), i.e. **distributionally identical to a fresh
   Haar draw**. It preserves the learned frame's internal Gram (=I after
   orthonormalization, so nothing to preserve) and, if one R_s is shared
   across k, the cross-k principal angles between nested learned frames —
   a cosmetic coupling benefit only. Running both D1 and ambient-rotated
   learned frames would double-count one null under two names and double
   the seed cost for zero new evidence. Verdict: not required; if Wave-2
   generation is implemented via ambient rotation for convenience, label
   it D1 (same tier, same seed budget), not a separate control.

What *would* add evidence beyond Haar — and is not a "rotation" — is the
Tier-2 norm-matched arm (§4 B1) and the already-planned shuffled-label arm
(trained frame on scrambled supervision; separate lens). Graded
Grassmannian interpolation between learned and random frames (dose–response
in principal angle) is conceivable but introduces an arbitrary angle
parameterization; Haar is its θ≈90° endpoint. Optional future work, not
needed for the pre-registered rule. Cost if this ruling is wrong: low —
D1 already draws from the exact distribution ambient rotation would produce.

## 7. Wave-2 implementation interface and tests (for synthesis)

Hook: generalize `EditHook`/`RandomHook` into one frame-interchange hook
taking an explicit orthonormal U [d,k] + per-row source vectors (batching
as in `editing.py:276-292`; pilot builders at lines 507-557 show the
install/remove lifecycle to reuse). Signature sketch:

```
InterchangeHook(model, layer=24, U, position=-1, seed=None, k, frame_sha256,
                delta_scale=None)  # delta_scale=None -> primary; callable/array -> Tier-2 λ_i
diagnostics per forward: rho_i, delta_norm_i, lambda_i (1.0 primary), frame_sha256, seed
```

Tests to require (each cheap, synthetic-small-d where possible):
T1 orthonormality/rank gates (§2 rule 4); T2 seed reproducibility —
regenerate → identical hash; distinct seeds → distinct projectors
(‖P1−P2‖_F > 0); T3 within-frame rotation/permutation/sign invariance of
δ (exact to fp tolerance) (§6.1); T4 nesting ⇒ ρ non-decreasing in k per
(seed,pair); T5 Haar energy law — mean ρ over seeds ≈ k/d within MC
tolerance on synthetic Δ (catches biased frame generation); T6 k=d ⇒
δ=Δ (full interchange identity); T7 Tier-2 identity — ‖δ_matched‖ =
‖P_LΔ‖ per pair, cosine(δ_matched, P_RΔ)=1, λ distribution recorded;
T8 same frame hash asserted across all forwards of a condition (shared-
frame rule, D2); T9 batched-vs-single-row numerical agreement.

Dependencies/UNKNOWNs: expanded N_dir and direction(s) (estimand/data
lenses); DAS orthonormalization convention (DAS lens); shuffled/DAS seed
ranges (§2 rule 6); production sec/forward t_b and batching (benchmark,
§3.1); learned ρ_L(k) magnitude (known only after DAS fit — determines
typical Tier-2 λ); Kaggle session quota (sets the §3.3 guardrail).

## 8. Rulings (BRIEF output rule: what — why — cost if wrong)

- Ruling: Primary random = unscaled Haar, S target 100 nested trajectories,
  shared frames, Tier-2 per-pair norm-matched sensitivity on 20 seeds —
  why: same-rank/same-operator null per BRIEF:17 with the magnitude
  confound measured (D6) and probed (Tier-2) rather than normalized away —
  cost if wrong: a skeptic attributes the learned advantage to δ magnitude;
  mitigated by pre-registered Tier-2 reading (large B1 effect ⇒ downgrade
  to "magnitude-consistent", never silent SUPPORT).
- Ruling: Nested-across-k frames — why: Haar marginals preserved (VERIFIED),
  paired monotone curve, 1 QR/seed — cost if wrong: cross-k null correlation
  handled by statistics lens; per-k tests unaffected.
- Ruling: Rotation-of-learned controls rejected as arms — why: projector
  invariance (within-frame) / distributional identity with Haar (ambient) —
  cost if wrong: negligible; retained as unit test T3.
- Ruling: S chosen by calibration timing ladder before held-out scoring —
  why: forwards are the scarce resource and t_b is UNKNOWN until benchmarked;
  timing-based choice is outcome-independent — cost if wrong: if t_b is
  mismeasured, S may be suboptimal (not biased); floor/ladder + logging bound it.

## 9. Bottom line for synthesis

Freeze: Haar frames by the §2 algorithm (seeds 910000+, nested, shared,
hash-gated), S by the §3.3 ladder (target 100, floor 20 by benchmark),
ρ/‖δ‖ diagnostics with the k/2560 theory gate, Tier-2 norm-matched
sensitivity on 20 seeds with pre-registered reading, and no separate
rotation arm. The pilot's norm-matching was correct *for a clamp*; for
interchange it would change the estimand, so Exp 6 keeps the control
unscaled and makes the energy confound a reported, tested quantity instead.
