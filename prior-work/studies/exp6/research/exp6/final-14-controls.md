# FINAL AUDIT lens 14 — `controls.py`: Haar nesting/seeds, complement basis, donor, `polarity_means`, energy ratio

Check date: 2026-12-12. Repository revision: `6d5eb44` (read-only audit; no source changed).
Scope: `src/bbq_jpp/controls.py` (497 lines) + its validation dependency
`src/bbq_jpp/frame_interchange.py:154-223`, against `w1-12-random-control.md`,
`w1-13-shuffled-control.md` §6 (C1/C2), `SYNTHESIS-FREEZE.md` §3/§9.11, with realised
call sites in `src/bbq_jpp/exp6_runner.py` checked where a latent is or is not realised.
Labels: **VERIFIED** = read in code and/or reproduced by a fresh probe this session
(torch 2.10.0+cpu, Python 3.14, 4 threads); **INFERRED** = derivation/judgement;
**UNKNOWN** = not knowable here. Severity: BLOCKING (changes a null/estimand/gate),
MAJOR (spec count/seed/provenance), MINOR (latent/numeric/cost).
Prior audits of this file: `r3-r7-controls.md`, `r3-v4-controls.md` §1–2/§4, `m50-25-controls.md`;
findings below state whether each carried item is still open (all are — `controls.py` has
not changed since those reviews, git log shows one commit touching it).

## 0. Verdict

**PASS WITH FINDINGS — no BLOCKING, no MAJOR in `controls.py` scope; 7 MINORs, all
latent or documentation/provenance-level at production parameters (d=2560, k≤16,
indices s<100, list pools, seed=0).** Tests: `tests/test_controls.py` **16 passed**
(67.7 s; the shell exit code 1 was a PowerShell stderr artefact of a pydantic warning,
not a test failure). The one substantive risk carried forward is cost/availability of
the explicit `[2560, 2552]` complement frame (MINOR-4/5), not validity: a fresh
production-shape probe passed with ≥100× tolerance margin.

## 1. Haar trajectory — nesting/seeds (VERIFIED correct; 2 MINORs)

Construction (`controls.py:151-153,161-207`): one seeded fp32 Gaussian
`[d, max(ks)]`, one reduced QR of its float64 cast with `sign(diag(R))`
canonicalisation, rounded once to fp32, each returned frame a contiguous clone of
`Q[:, :k]` (`:204-207`), Gram-validated per slice at tol 1e-4
(`frame_interchange.py:181-185`). No norm rescaling anywhere (`:9-10`) — w1-12 D5 /
freeze §3 satisfied. Fresh probes at d=2560, seed 0 (absolute 910000):

| Check | Result |
|---|---|
| Prefix bit-equality `traj[k]==traj[16][:,:k]`, k∈{1,8,16} | True (all) |
| Gram error (float64 recompute), k=1/8/16 | 2.6e-10 / 1.6e-09 / 2.6e-09 |
| Projector Frobenius vs literal fp32 recipe (w1-12 §2, pilot `editing.py:449-454`) | **differs**: 2.0e-07 (k=1), 6.1e-07 (k=8), 1.5e-06 (k=16); bytes not equal |
| E[ρ²], d=64 k=8, 200 seeds, fixed unit Δ | 0.1265 ± 0.0042 vs theory 0.125 — Haar marginal holds |
| `dj`/`ks` validation: k>d, duplicate k, empty ks, non-int seed | raises `ValueError`/`TypeError` as coded (`:182-196`) |

- **MINOR-1 [recipe/provenance, still OPEN] Float64 QR deviates from the literal
  fp32 recipe.** Distribution and nesting are exact (probes above); only frame
  *bytes* differ from a spec-literal implementation, so a manifest hash computed
  elsewhere from the w1-12 algorithm will not match. The supporting test
  (`tests/test_controls.py:69-84`) mirrors the float64 path, proving
  self-consistency, not spec-literal equality. The freeze (`SYNTHESIS-FREEZE.md:25`)
  says "one QR per seed" without naming precision. Fix is documentation: name the
  float64-rounded recipe normatively before/regardless of frame-hash freezing.
- **MINOR-2 [seed API, still OPEN, dormant] Dual index/absolute convention.**
  `_effective_seed` (`:103-107`) maps `s -> 910000+s` but passes any `seed >= 910000`
  through verbatim. Probe: `traj(seed=7)==traj(seed=910007)` bitwise (True), but
  `traj(seed=910000)==traj(seed=0)` (True) while `haar_seed(910000)=1820000` and
  `traj(seed=910000)!=traj(seed=haar_seed(910000))` — so `haar_seed` and the
  frame-taking functions disagree out-of-domain. Same trap at the complement base
  (`complement_seed(132000)=264000`). Safe only because production indices are
  small (runner `exp6_runner.py:3105` passes replicate `s`; docstring `:29-31`
  states <100). Negative/bool/str seeds raise correctly; `np.int64` is accepted
  (`numbers.Integral`, `:76-82`); a huge seed (`10**30`) raises a raw torch
  `ValueError: Overflow when unpacking long long` instead of a clean validation
  error — cosmetic, latent.
- Missing w1-12 rule-4 sub-gate `min|diag(R)|>0` (`signs[==0]=1`, `:201-202`):
  unreachable at k≤16≪d (continuous draw); latent only for k=d square calls.
  (Carried from r3-v4 F12-6; unchanged.)

Runner wiring realises the intended use: one cached trajectory per seed index
shared across pairs/categories/directions (`exp6_runner.py:3100-3106`), k=8 for
S<5 seeds emitted once (`:3280-3291`), α=1.0 unscaled — all consistent with
w1-12 D2/D3/D5 as amended by freeze §3 (S ladder, k=8 Tier-1). Frame-hash
provenance (w1-12 D8) remains a runner/manifest question, out of this lens.

## 2. Complement basis / random-in-complement (VERIFIED; 3 MINORs)

Construction (`:215-234,237-290`): seeded Gaussian (`132000+r`,
`COMPLEMENT_SEED_BASE`, `:66,116-119`), project out learned frame, QR+sign fix,
re-project + re-orthonormalise, assert `max|QᵀV| ≤ tol=1e-4` (stricter than
w1-13's 1e-3), final Gram validation. Bounds: `complement_basis` returns
`[d, d-k]` (empty `[d,0]` at k=d, `:260-261`); `random_in_complement` requires
`1 ≤ k ≤ d-k_learned` (`:284-288`). Fresh probes:

- d=64, learned k=8: cross `max|QᵀQc| = 1.7e-07`, Gram err `4.7e-07`, coverage
  `max|QQᵀ+QcQcᵀ−I| = 3.4e-07`; `complement_basis(seed=r)` is bit-equal to
  `random_in_complement(k=d−k, seed=r)` (True) and to its absolute-seed alias
  (True). Empty learned frame `[d,0]` returns a full `[d,d]` basis (special case
  `:127-135`); that branch also silently accepts a complex-typed empty frame
  (`.to(float32)` at `:130` — no elements exist, so harmless, but it is a
  validation bypass in form).
- **Production shape probe (new this session):** `complement_basis` at d=2560,
  learned k=8 (generic random frame, seed 132000 draw) **passed**: fp32 Gram max
  error `8.3e-07`, cross max `2.4e-07` — both ≥100× under tol 1e-4. This resolves
  the m50-25 "fp32 Gram tail beyond d=1024 UNKNOWN" for a generic orientation;
  the realised DAS-frame outcome is still a separate draw (see MINOR-4).
- **MINOR-3 [validation bypass, still OPEN] `complement_basis` skips seed
  validation at k=d.** The early return (`:260-261`) precedes seed resolution
  (`:262`): probe — `seed="bad"`, `-5`, `None`, `True` all silently return
  `[16,0]` for a full-rank frame, while k<d correctly raises `TypeError`.
  One-line fix (validate before the return). No production path (k=8 frame).
- **MINOR-4 [availability, still OPEN] Near-square rank gate.** `orthonormalize`
  rejects `min|diag(R)| ≤ 1e-4·max|diag(R)|` (`frame_interchange.py:215-219`).
  For the first QR inside `complement_basis` the input is effectively an
  m×m Gaussian in complement coordinates (m=2552); Bartlett decomposition gives
  diag(R)ⱼ ~ χ_{m−j+1} independent, so the binding term is χ₁ and
  P(χ₁ < 1e-4·√2552 ≈ 0.00505) ≈ **0.40%** per fresh draw (fresh analytic value;
  empirical m=512 square-Gaussian probe: 0/30 crossings, min ratio 7.4e-04).
  Failure is fail-closed (raises, never a wrong frame) — availability only.
  The production draw is seed-fixed (132000) against the DAS-selected k=8 frame:
  **UNKNOWN** whether that specific trial passes until run; do not relax tol or
  silently redraw — a failure is an orchestrator seed decision. The production
  `random_in_complement(k=8)` call (`exp6_runner.py:3113`) is deep-interior
  (df≥2545) and unaffected.
- **MINOR-5 [cost, quantified fresh] Explicit 2552-column frame.** Local probe:
  one construction at d=2560 took **353 s on this host (4 threads, CPU)** —
  reported as a local measurement only; Kaggle CPU cost is **UNKNOWN** and is
  not extrapolated here (the earlier cubic anchor from d=1024 suggested ~21 s
  on a less loaded machine; treat both as environment-dependent). Runner-side
  amplifier still present: `frame_validated=True` (`exp6_runner.py:3330`)
  bypasses only the rho-side Gram (`:618-623`); every complement record still
  builds a hook via `evaluate_frame_interchange`, whose constructor
  re-validates the full `[2560,2552]` frame (a 2552² Gram) and SHA-256-hashes
  26 MB per record (`frame_interchange.py:389,405-409`) — ×256 directed control
  records (128 pairs × 2 directions). The projector form
  `h_s − Q(QᵀΔ)` (w1-13 C1 definition; code itself flags it at `:252-254`)
  avoids both the basis and the per-record cost; semantics identical.

Realised wiring (freeze-authorised reductions, for the record): C1 only at k=8
vs the selected frame, one eval (`exp6_runner.py:3108-3110,3324-3333`); C2 a
single seed-0 draw, SHOULD-gated (`:3111-3113,3334-3342`) — no distribution or
95th-percentile claim is supportable from C2 as wired (r3-v4 F13-C1/C2,
unchanged). Note also the complement/RIC records carry
`replicate=learned8_selected_replicate`, not 0 as the runner docstring states
(`:72-73` vs `:3329,3339`) — a runner-doc inconsistency, flagged here because it
sits on the complement path; it does not affect the basis itself.

## 3. Same-polarity donor (VERIFIED; 1 MINOR, dormant)

Mechanism (`:298-373`): sorted, de-duplicated candidates minus self; index from
`sha256(f"exp6-same-polarity-donor:v1:{seed}:{item_key}")[:8]` mod count
(`:371-373`); membership inference requires exactly one owning group when
category/polarity are not passed (`:339-351`); empty candidate set raises
(`:368-369`). Fresh probes: donor invariant to global RNG perturbation, pool
order, and duplicate pool entries; `np.int64` seed accepted; 250-call sweep
(5 keys × 50 seeds) — **0 self-donors, 0 cross-group**. Donors are an iid-style
choice per recipient, not a derangement (collisions allowed) — matches the
freeze's fixed-rule wording; must not be cited as a permutation.

- **MINOR-6 [latents, still OPEN, none realised]** (a) One-shot generator pools
  in a mapping **without** explicit category/polarity raise a spurious
  "no donor" — `set(keys)` exhausts each generator at `:342` before re-iteration
  at `:363` (probe-confirmed; explicit mode works). (b) Flat pool + explicit
  `category=/polarity=` is silently **unfiltered** (`:352-355`; probe: recipient
  claiming (Race,neg) drew `g-001` from a Gender pool). (c) A mapping value given
  as a string iterates character-wise (probe: donor `'c'` from pool `"abc"`).
  Production passes a `dict[tuple, list[str]]` built from eval pairs with
  explicit group and seed=0 (`exp6_runner.py:3091-3097,3345-3348`) — reusable
  sequences, so (a)–(c) are dormant. Realised semantics are correct: pool is
  same `(category, polarity)` as the **base** item (`:3344`), donor ≠ base, and
  the mate (opposite polarity) is excluded by group construction.

## 4. `polarity_means` (VERIFIED; 1 MINOR latent)

Mechanism (`:410-465`): fail-closed `KeyError` on a missing final (`:446-447`),
single-width enforcement (`:449-454`), finiteness + complex/bool rejection in
`_as_vector` (`:389-399`), `[d]`/`[1,d]` accepted, aliases `key` /
`question_polarity` supported (`:403-407,436-438`), first-appearance group
order; empty `items` → `{}`. Fresh probes: exact on synthetic fixtures;
duplicate-key probe — listing item `"a"` twice yields mean `[1.667, 2.667]`
instead of `[2,3]`, i.e. **duplicates double-count** (no seen-key check,
`:433-461`). **MINOR-7 [latent]:** whether that is realised depends on global
uniqueness of `item_key` in the runner's `discovery_items_all`
(`exp6_runner.py:3086-3089`, flattened pair members) — a data-level property
this lens cannot settle from `controls.py` alone (**UNKNOWN**); pair members
are neg/nonneg mates with distinct keys by construction, and each pair is a
unique context, so double-counting would require the same `item_key` in two
discovery pairs. Cheap hardening: track seen keys and raise. fp32 sequential
accumulation at production scale (n=1390, d=2560, synthetic randn): relative L2
vs a float64 reference **2.5e-08**; order-reversal max-abs diff 1.8e-07 —
negligible for the necessity arm. Group means include the recipient itself
(weight 1/n) — that is the defined same-polarity-mean estimand, not leakage.
Realised use (`exp6_runner.py:3359`): mean of the **base** polarity group as
the edited source vector, `source_key` kept as the directional mate for
analysis orientation — consistent with the runner docstring (`:73-75,116-117`).

## 5. Energy ratio (VERIFIED amplitude; naming residual MINOR)

`projection_energy_ratio` (`:468-497`) returns the **amplitude**
`‖PΔ‖/‖Δ‖ = ‖QᵀΔ‖/‖Δ‖` (`:496-497`), clamped to [0,1]; Δ=0 returns 0.0 by
convention (`:494-495` — ρ is undefined there; 0 is a reporting choice, matched
by the runner's clean/full handling). Probe: Q=e₁, Δ=(3,4) → 0.6 (the squared
energy would be 0.36); scaled/non-orthonormal Q raises `ValueError` (Gram gate,
tol 1e-4); empty `[d,0]` frame raises `ValueError` via
`validate_orthonormal_frame` (k≥1 required) — so the k=0 complement edge cannot
flow through this function (runner uses the `frame_validated` shortcut for the
2552-column frame instead, algebraically the same `‖QᵀΔ‖`, `exp6_runner.py:618-623`).

Disposition of the r3-v4 F12-1 naming issue: **substantially resolved at the
freeze/runner level, residual at the function-name level.** Freeze §3 defines
ρ as the amplitude ratio (`SYNTHESIS-FREEZE.md:25`) and §9.11 requires records
to carry both (`:72`); the runner now stores `rho` (amplitude) and
`rho_energy == rho**2` (`exp6_runner.py:51-54,604,624-627,771-772`), and
`controls.py`'s own docstring discloses the square (`:480-481`). What remains:
(a) the function/field name `projection_energy_ratio` still denotes a squared
quantity in w1-12's convention — any gate applying E[ρ]=k/d must use
`rho_energy` (E[rho]=k/d theory is for the square; amplitude mean at k=8,
d=2560 is ≈0.0545, r3-v4 §2, re-confirmed in form by the §1 probe);
(b) `record_from_scored` accepts a caller-supplied `rho_energy` checked only
for finiteness, not against `rho**2` (`exp6_runner.py:732-737`) — no caller
passes it (grep: only the pass-through at `:854`), so dormant. Analysis
validates `rho` only as numeric-or-null (`exp6_analysis.py:229`) — fine, since
no gate in the freeze thresholds ρ directly.

## 6. Findings summary

| # | Sev | Finding | Status |
|---|---|---|---|
| 1 | MINOR | Haar float64-QR vs literal fp32 recipe: bytes differ (Frob ≤1.5e-06 @2560), distribution/nesting exact; test circular | OPEN (name recipe in freeze) |
| 2 | MINOR | Dual index/absolute seed trap (haar + complement bases); huge-seed raw overflow. Dormant at s<100 | OPEN |
| 3 | MINOR | `complement_basis` skips seed validation at k=d (probe-confirmed) | OPEN |
| 4 | MINOR | Near-square rank gate: ~0.4%/draw spurious fail-closed for complement basis; production-seed outcome UNKNOWN | OPEN (availability only) |
| 5 | MINOR-cost | Explicit 2552-col complement: 353 s local construction (this host); per-record hook Gram+hash ×256. Projector form avoids both | OPEN |
| 6 | MINOR | Donor latents: one-shot pools, flat+explicit unfiltered, string values char-wise. Dormant on production list pools | OPEN |
| 7 | MINOR | `polarity_means` duplicates double-count; runner discovery key uniqueness UNKNOWN; plus `energy_ratio` naming residual (§5) | OPEN (latent) |

No BLOCKING, no MAJOR. Nothing in `controls.py` changes a null distribution, an
estimand, or a gate threshold at production parameters. The production-shape
complement probe (§2) is the one new piece of evidence this session: validity
margins at d=2560 are ≥100×; cost, not correctness, is the open complement issue.

## 7. Follow-up priority (all optional hardening; none blocks a frozen run)

1. Name the operative Haar recipe (float64-QR-rounded) in the freeze; keep the
   frame-hash gate at the runner level (out of this lens).
2. Validate the seed before the k=d return in `complement_basis` (one line).
3. If C1 timing matters, emit complement-full via the projector form instead of
   materialising + per-record-validating a 2552-column frame.
4. Before general reuse: materialise donor pool groups once, reject string pool
   values and flat+explicit combos, duplicate-key check in `polarity_means`,
   and guard `rho_energy == rho**2` at record build.

UNKNOWN (out of scope / needs the production run): the seed-132000 rank-gate
outcome against the realised DAS k=8 frame; Kaggle CPU cost of complement
construction and per-record hook validation; global uniqueness of discovery
`item_key`s; realised S/B/R denominators and C2 gating outcome.
