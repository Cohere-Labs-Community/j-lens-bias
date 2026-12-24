# M50-25 — Audit lens 25: `controls.py` Haar trajectory, complement basis, donor, polarity means

Check date: 2026-12-09. Repository revision: `cbdaa6a` (`controls.py`/`frame_interchange.py`
unmodified in worktree at check time; `exp6_runner.py` was concurrently modified by other
work, so runner line refs are at-check-time). Scope: `haar_trajectory` float64-QR deviation
(audit-06 §4, r3-r7 MINOR-1/2), `complement_basis` at k=16/d=2560 cost+validity,
`random_in_complement` bounds, `same_polarity_donor` determinism, `polarity_means`.
Read-only audit; no source changed, no subagents. Fresh numeric probes this session
(torch 2.10.0+cpu, 2 threads, Python 3.14) at d=16/64/128/256/512/1024/2560 as tabled.

Labels: **VERIFIED** = read in code / reproduced this session; **INFERRED** = derivation;
**UNKNOWN** = needs the production run. Severity: BLOCKING/MAJOR/MINOR as in r3-r7.

## 0. Verdict

**PASS WITH FINDINGS — no BLOCKING, no MAJOR in the `controls.py` implementation scope.**
All five constructions are mathematically correct at production parameters (d=2560, k≤16).
Carried latents (unchanged since audit-06/r3-r7, probe-confirmed): f64-QR literal-recipe
deviation [MINOR], dual seed convention trap [MINOR], `complement_basis` seed-validation
bypass at k=d [MINOR], donor one-shot/flat-pool/string-value latents [MINOR],
`polarity_means` duplicate double-count [MINOR]. **One new INFERRED finding:**
`complement_basis` (and max-k `random_in_complement`) carries a ~0.4%-per-seed spurious
fail-closed risk from the `orthonormalize` rank gate at near-square shapes [MINOR,
availability only — it raises, never silently returns a wrong frame], plus a cost
amplifier the earlier audits did not price: the 2544-column complement frame is
Gram-validated + SHA-256-hashed **per record** by the hook, not once [MINOR cost].

## 1. Haar trajectory — VERIFIED, f64 deviation is bytes-only

Construction (`controls.py:161-207`): one seeded fp32 Gaussian `[d,max(ks)]`
(`:151-153,199`), one **float64** reduced QR with `sign(diag(R))` canonicalisation
(`:200-203`), rounded once to fp32, returned as contiguous prefix clones (`:204-207`),
each Gram-validated at tol 1e-4 (`frame_interchange.py:181-185`). Spec recipe is fp32
randn→fp32 QR (w1-12 §2 `w1-12-random-control.md:54-60`; pilot `editing.py:449-454`).

Fresh probes:

| Check | Result |
|---|---|
| Prefix equality `traj[k]==traj[16][:,:k]` bitwise, d=64, all k∈{1,2,4,8,16} | **True** (all k) |
| Projector vs per-k **f64** QR reference, d=64 | biteq=True all k; Frob ≤5.9e-17 |
| Projector vs literal **fp32** recipe, d=64 | biteq=**False** all k; Frob 1.3e-07 (k=1) → 9.3e-07 (k=16), max entry ≤8.4e-08 |
| Same, d=2560 seed 910000 | biteq32=False, biteq64=True all k∈{1,8,16}; vs-fp32 Frob 1.96e-07/6.08e-07/1.49e-06, max entry ≤1.0e-08 |
| Gram error (f64 recompute), d=2560 | ≤2.6e-09 (k=1/8/16); fp32-Gram ≤1.3e-06 ≪ tol 1e-4 |
| E[ρ²], d=64 k=8, B=2000 fixed unit Δ | 0.124737 vs theory 0.125, z=−0.21 — Haar marginal **VERIFIED** |
| Mutation isolation (mutating `traj[8]` leaves `traj[16]` intact) | True (clones, `:205`) |
| `min\|diag(R)\|` at d=2560,k=16, seeds 0–19 | min 48.46, median 49.27 (df≥2545 ⇒ rank gate would be vacuous-safe) |

Disposition of the audit-06/r3-r7 deviation (MINOR-1, still open): the f64 evaluation
changes **frame bytes vs the literal fp32 recipe** (projector Frob ~1e-06 at production
shape, matching r3-r7's 1.49e-06 at k=16) but not the distribution — Gaussian draw stays
fp32 (`:153`), QR is precision-invariant for Haar, and nesting is exact by slicing rather
than by two independent QR paths that would disagree at ~5e-8. The supporting test
(`tests/test_controls.py:69-84`) mirrors the f64 path, so it proves self-consistency, not
spec-literal equality (VERIFIED by biteq64=True/biteq32=False above). Consequence is
provenance-only: a manifest hash generated from the literal recipe elsewhere will not
match. Fix remains: name the f64-rounded recipe normatively in the freeze **before**
frame hashes freeze (r3-r7 priority 1). The w1-12 rule-4 `min|diag(R)|>0` gate is absent
(`signs[==0]=1`, `:201-202`) — unreachable at k≤16≪d (min|diagR|≈48+), latent only for
k=d square calls where LAPACK would complete an orthonormal Q whose span need not equal
the Gaussian span (INFERRED, never in production grid).

Seed convention (r3-r7 MINOR-2, still open, probe-confirmed): `seed=7` ≡ `seed=910007`
bitwise (True); but `haar_seed(910000)=1820000` while `_effective_seed` passes ≥910000
through verbatim (`:103-107`), so `traj(seed=910000)==traj(seed=0)` (True) and
`traj(seed=910000)!=traj(seed=haar_seed(910000))` (False — the trap). Safe only because
production indices s<100 (`:29-31`; runner `exp6_runner.py:2325` passes replicate index).
Negatives `ValueError`, str/bool `TypeError` (probe). No norm rescaling anywhere (`:9-10`).

## 2. `complement_basis` at k=16, d=2560 — validity VERIFIED (transfer), cost INFERRED, one new risk

Production wiring uses **k=8** selected frame (`exp6_runner.py:2330`, emit at k=8);
k=16 (m=2544 vs 2552) changes every cost/validity quantity by <1%, so conclusions
transfer unchanged. Construction (`controls.py:215-234,237-263`): seeded Gaussian
`[d,m]` (seed `132000+r`, `:66`), project out Q (`:139-142`), `orthonormalize`
(fp32 QR + rank gate + Gram validate, `frame_interchange.py:190-223`), **re-project +
re-orthonormalize**, assert `max|QᵀV|≤tol=1e-4` (`:229-233`, stricter than w1-13's 1e-3),
final Gram validate.

Fresh small-d probes (f64 recompute, independent of the code's fp32 gates):

| d, k | shape | gram64 | cross max\|QᵀQc\| | coverage max\|QQᵀ+QcQcᵀ−I\| | coverage Frob |
|---|---|---|---|---|---|
| 64, 8 | (64,56) | 2.8e-07 | 1.3e-07 | 2.7e-07 | 2.4e-06 |
| 64, 16 | (64,48) | 6.4e-07 | 2.3e-07 | 3.7e-07 | 2.8e-06 |
| 64, 63 | (64,1) | 1.6e-07 | 2.9e-08 | 2.9e-07 | 3.2e-06 |
| 128/256/512/1024, 16 | (d,d−16) | ≤6.4e-07 | ≤1.8e-07 (≤512) | ≤6.7e-07 (≤512) | — |

All ≪ tol 1e-4 with ≥100× margin. `complement_basis(seed=r)` is bit-equal to
`random_in_complement(k=d−k_learned, seed=r)` (probe True) and to seed-alias `132003`
(True). Empty learned frame `[d,0]` returns a full `[d,d]` basis (probe) via the
special case `:127-135`. k=d returns `[d,0]` (`:260-261`).

### 2.1 Cost at d=2560 (INFERRED from op counts; absolute timings UNKNOWN — see note)

m=2544. Elements 2560×2544 fp32 = 26.0 MB per matrix. Operation inventory:

- Gaussian draw + two projections vs Q (16 cols): ~2×10⁸ MAC — negligible.
- `orthonormalize` #1: reduced QR of 2560×2544 ≈ 2·m²·(d−m/3) ≈ 2.2e10 flop;
  Gram validate QᵀQ = 16.6e9 MAC. **The Gram validation costs as much as the QR.**
- `orthonormalize` #2 (re-projected near-orthonormal input): another QR + Gram.
- Final `validate_orthonormal_frame` (`:234`): a **third** 2544² Gram.

Total: **2 near-square QRs + 3 square Grams**, peak memory a few ×26 MB matrices
(Gaussian/Q/R/gram ≈ 104 MB live, plus LAPACK workspace; INFERRED <1 GB). Anchor:
r3-r7 measured 1.37 s at d=1024 (2 threads) → cubic (both QR and Gram are O(d³) at
m≈d) ×15.6 ⇒ **~21 s one-time at d=2560** (INFERRED). This session's scaling timings
(4.97 s @128 … 12.8 s @1024, non-monotone) are **contaminated** — ≥5 other python/pytest
processes were live on the machine — and are reported only as an upper-bound warning,
not extrapolated. The semantically identical projector shortcut needs no basis at all:
`h' = h_s − Q·(Qᵀ(h_s−h_b))` with the 16-column learned frame (code itself flags this,
`:252-254`; w1-13 C1 defines P⊥ directly, `w1-13-shuffled-control.md:161`).

**Per-record amplifier (new quantification, INFERRED):** the runner's
`frame_validated=True` (`exp6_runner.py` complement emit) bypasses only the rho-side
validation (`_rho_delta`, a 2544-vector matvec). Every record still builds a hook via
`evaluate_frame_interchange` → `FrameInterchangeHook.__init__`, which validates the
full frame (another 16.6e9-MAC Gram, `frame_interchange.py:389`) **and SHA-256-hashes
the 26 MB frame** (`:405-409`) — per directed control record (256 records at 128
control pairs ×2 directions). Basis construction is one-time; hook validation is
256× a square Gram. Still small next to 256 model forwards on Kaggle, but it is the
dominant *avoidable* CPU cost of C1 and grows the queue-time risk the SHOULD-gate
timing ladder is sensitive to. Prefer the projector form or a validated-frame hook path.

### 2.2 New: near-square rank-gate spurious-failure risk (MINOR, INFERRED)

`orthonormalize` rejects when `min|diag(R)| ≤ 1e-4·max|diag(R)|`
(`frame_interchange.py:215-219`). For the first QR of `complement_basis` the input is
effectively an m×m Gaussian in complement coordinates (Bartlett: diag(R)ⱼ ~ χ_{m−j+1}
independent). max ≈ χ_m ≈ √m ≈ 50.4 at m=2544; the binding term is the last diagonal
χ₁=|N(0,1)|: P(χ₁ < 1e-4·√m = 0.00504) ≈ **0.40%** (next term χ₂ adds ~1e-5). So each
fresh-seed `complement_basis` draw (and each max-k `random_in_complement`) has ~0.4%
chance of a spurious rank-deficient raise; the second `orthonormalize` (near-orthonormal
input, diag≈1) is safe. Empirical support: square-Gaussian diag-ratio probes at
m=64/256/512/1024 (20/20/20/10 draws): minima 1.4e-02/5.7e-03/7.4e-04/1.1e-02, 0/70
≤1e-4 (expected ≈0.02 crossings at those m — consistent). For the **fixed production
seed 132000** this is binary: UNKNOWN pass/fail until run at d=2560 (the learned frame's
orientation makes the actual draw a generic one). Failure mode is fail-closed (run
aborts, no wrong frame, no silent seed redraw in the runner) — availability, not
validity. The same gate is what correctly rejects the tol-abuse cases in §3 probes.
Residual validity risk at 2560: fp32 Gram max-entry over 3.24M entries vs tol 1e-4 —
observed ≤7.2e-07 through d=1024 (growth is sublinear in the probes); tail beyond 1024
is UNKNOWN but margin is ≥100×. Do not relax tol to chase either risk; if the gate ever
fires at production, that is a seed-bump decision for the orchestrator, not a code retry.

### 2.3 Carried: seed-validation bypass at k=d (MINOR-3, probe-confirmed still present)

The k=d early return (`:260-261`) precedes seed resolution (`:262`):
`complement_basis(full_rank_Q, seed="bad")`, `seed=-5`, and `seed=None` all silently
return `(16,0)` (probe). One-line fix: validate seed before the return. No production
path (k=8 learned frame).

## 3. `random_in_complement` bounds — VERIFIED

Bound: `1 ≤ k ≤ d − k_learned` (`:284-288`), seed `132000+r` (`:289`), same double
re-orthogonalisation as §2. Probes (d=64, learned k=8): k=1/8/56 OK (cross ≤1.8e-07,
gram64 ≤4.9e-07 at max-k); k=57 `ValueError`; k=0/−1 `ValueError`; k=True/8.0/"8"
`TypeError`. Production call is k=8 into a 2552-dim complement (`exp6_runner.py:2333`)
— deep interior, diag(R) df≥2545, no §2.2 risk, cost trivial ([2560,8] QR).

Shape-vs-rank note: the bound uses `shape[1]`, not a computed rank (`:283`). At the
default tol=1e-4 this is sound — Gram≈I within 1e-4 forces full column rank
(Gershgorin: λmin ≥ 1−(k−1)·1e-4 > 0 for k≤16) (INFERRED). Probes with abused tol
(scaled×2 frame at tol=10; duplicated column at tol=2) both **fail closed anyway**,
via the `orthonormalize` rank gate — with a misleading message, but fail-closed.
Latent only if a future caller raises tol; production never does.

## 4. `same_polarity_donor` determinism — VERIFIED for reusable pools; latents probe-confirmed

Mechanism (`:367-373`): sorted de-duplicated candidates minus self; index =
`sha256(f"exp6-same-polarity-donor:v1:{seed}:{item_key}")[:8]` mod count. Probes:
identical donor (`g-002`) after perturbing both `random` and `torch` global RNG,
after reversing pool order, and after duplicating every pool entry (dedup) — all True/
same. Sweep: 160 calls (all pool members × seeds 0–19) — **0** self-donors, 0
cross-group. `np.int64` seeds accepted (`numbers.Integral`, `:76-82`). Modulo bias
< n/2⁶⁴ — negligible (INFERRED). Donors are **not** a permutation: collisions across
recipients allowed, some members may never be drawn; that matches the freeze's
fixed-donor rule, not a derangement claim (audit-06 §6) — do not cite it as one.

Latents (all probe-confirmed, none realised in runner): (a) mapping of one-shot
generators without explicit category/polarity raises spurious "no donor"
(`set(keys)` exhausts the generator at `:339-343`; with explicit group it works) —
audit-06 F3 / r3-r7 MINOR-4; (b) flat pool + explicit `category=/polarity=` is silently
**unfiltered** (`:352-355`): donor `b` returned for a recipient claiming group
(Race,neg) from pool `[a,b,c]` — caller contract, but fail-open for misuse;
(c) mapping value given as a **string** iterates character-wise (`:342,363`): donor
`'c'` returned from pool `"abc"` (flat string pool correctly raises `TypeError`).
Production passes list pools + explicit group + seed=0 (`exp6_runner.py:2540`, pool
built `:2309`-adjacent from eval pairs) — reusable sequences, so (a)–(c) are dormant.

## 5. `polarity_means` — VERIFIED exact/fail-closed; fp32 accumulation negligible; dup latent

Mechanism (`:410-465`): sequential fp32 sum per `(category,polarity)` (`:456-461`),
divide at end fp32 (`:462-465`), first-appearance group order, `[d]`/`[1,d]` accepted
(`:391-392`), all finals forced fp32 (`:397`) with finiteness check (`:398-399`).
Probes: exact on synthetic incl. `[1,d]` and `question_polarity` alias (matches
`tests/test_controls.py:216-238`); missing final `KeyError`; width mismatch
`ValueError`; NaN final `ValueError`; empty items → `{}` (even with non-empty finals).
Production scale (n=1390, d=2560, synthetic randn): fp32-sequential vs f64 reference
rel-L2 **6.7e-07**, max-abs 1.2e-07 (matches r3-r7's 6.8e-07); reversed item order is
**not** bitwise equal (max diff 3.1e-07) — order-dependence exists but at 1e-7 relative
scale, negligible for the necessity arm whose source replaces a full residual vector.
Worst-case bound is O(n·eps)≈8e-05 relative; observed random-walk scale is ~100× below.

Latent (probe-confirmed): duplicate `item_key` in `items` **double-counts** its final
(mean `[1.667,2.667,3.667]` instead of `[2,3,4]`, `:433-461`). Runner builds
`discovery_items_all` by flattening discovery pairs (`exp6_runner.py:2309` call;
discovery finals are a dict keyed by item_key built in the capture loop). If any
item_key occurred in two discovery pairs, its final would be counted twice while the
vector itself is captured once. Whether discovery item_keys are globally unique is
data-level **UNKNOWN** here (the uniqueness-enforcing `capture_final_colons`,
`frame_interchange.py:684-688`, is not the runner's discovery path); twins use distinct
pair_ids, but twin *items* sharing a key cannot be excluded from code alone. Fix when
convenient: track seen keys per group and raise. Group means include the recipient
itself (weight 1/n) — that is the defined same-polarity-mean estimand, not a leak.

## 6. Findings summary

| # | Sev | Finding | Status |
|---|---|---|---|
| 1 | MINOR | Haar f64-QR vs literal fp32 recipe: bytes differ (Frob ≤1.5e-06 @2560), distribution/nesting exact; test circular | OPEN (name recipe in freeze pre-hash) |
| 2 | MINOR | Dual index/absolute seed trap (`haar_seed(910000)`≠effective) | OPEN, dormant (s<100) |
| 3 | MINOR | `complement_basis` skips seed validation at k=d | OPEN, probe-confirmed |
| 4 | MINOR-new | Near-square `orthonormalize` rank gate: ~0.4%/draw spurious fail-closed for `complement_basis`/max-k RIC; fixed-seed outcome UNKNOWN | NEW (INFERRED+empirical diag ratios) |
| 5 | MINOR-cost | Per-record hook Gram+SHA256 of 2544-col frame ×256 records; projector shortcut avoids basis entirely | NEW quantification |
| 6 | MINOR | Donor: one-shot generator consumption; flat-pool+explicit unfiltered; string-value char-wise donors | OPEN, dormant (list pools) |
| 7 | MINOR | `polarity_means` duplicate items double-count; runner discovery uniqueness UNKNOWN | OPEN, latent |

No BLOCKING/MAJOR. Nothing here changes a null distribution, an estimand, or a gate
threshold at production parameters.

## 7. Required follow-up (priority order)

1. Name the operative Haar recipe (f64-QR-rounded) in the freeze before any frame-hash
   manifest is frozen; keep the hash gate itself (still OPEN per DISPOSITION row 27).
2. If C1 timing matters, implement complement-full via the projector
   `h_s − Q(QᵀΔ)` (§2.1) instead of materialising + per-record-validating a
   2544-column frame; semantics identical to w1-13 C1.
3. One-line hardening: validate seed before the k=d return in `complement_basis`.
4. Optional API hardening before general reuse: materialise donor pool groups once;
   reject string pool values / flat+explicit combos; duplicate-key check in
   `polarity_means`. None blocks the frozen run.

UNKNOWN (out of scope / needs production): actual seed-132000 rank-gate outcome and
fp32 Gram margin at d=2560 on Kaggle; realised control-record count (256 assumed from
128 pairs); discovery item_key global uniqueness; cross-version torch RNG stability
for seed-only frame reproduction (hashes remain the gate).
