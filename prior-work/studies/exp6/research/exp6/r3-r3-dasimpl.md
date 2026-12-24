# Routine Review C — DAS implementation (`das_train.py`)

Scope: `src/bbq_jpp/das_train.py`, `tests/test_das_train.py`, w1-14 §§3–4
(`research/exp6/w1-14-das-feasibility.md`), plus §5.5/§9 only where the
`train_das` docstring/code themselves invoke them. Read-only review; no code changed.

Test receipt (VERIFIED, this review, 2026-12-09, torch 2.10.0+cpu):
`python -m pytest tests/test_das_train.py -q` → **38 collected, 38 passed in 78.91s**.

## Verdict

**PASS-WITH-MAJORS — no BLOCKING findings.** The audited paths are correct on the
toy/CPU regime the tests cover (sign canonicalization, edit operator, derangement
main path, bidirectional target mapping, determinism, cadence). Five MAJOR
spec-conformance / silent-failure issues should be fixed (or formally
pre-registered as deviations) before a real-scale PRIMARY run is read as
faithful to w1-14 §§3–5: raw-init scale is not the §3.1 orthonormal `W₀`,
the collapse guard is not the §3.4 relative-σ guard, the plateau test passes a
monotone decline, a detached downstream silently trains nothing, and the
§5.5 schedule / best-`W` restore / diagnostics are absent.

---

## BLOCKING

None found in the audited scope.

## MAJOR

### M1 — Raw init is `randn`, not the §3.1 orthonormal `W₀`; Adam angular travel differs at real `d`
`src/bbq_jpp/das_train.py:205-207` (raw = seeded `randn`) vs
`w1-14-das-feasibility.md:119-120` and pseudocode `:467-468`
(`W₀ = random_orthonormal_frame(d,k,seed)`, the only optimized tensor).
- VERIFIED (probe): initial operator is **identical** — `basis()` at
  `d=2560,k=4,seed=7` is bit-equal to `random_orthonormal_frame(2560,4,7)`,
  because that helper is itself seeded-`randn` + QR
  (`frame_interchange.py:240-242`). What differs is raw scale: measured raw
  column norms 49.6–52.3 vs 1.0 for the orthonormal `W₀`.
- VERIFIED (probe, toy loss max `Q[0,0]`, `d=2560,k=1`, AdamW `lr=3e-3`, 20 steps):
  randn-raw rotated 1.94° (attained component 0.0139) vs orthonormal-`W` 5.24°
  (0.0303). INFERRED: at the pre-registered `lr=3e-3` / 1,050-step budget the
  `randn` parameterization moves the subspace materially slower per step; the
  M2 gate would flag this honestly as non-convergence rather than silently
  mis-score, hence MAJOR not BLOCKING. Tests (`d=8`, `lr=0.05`) cannot see this.
- Fix: initialize `raw` from `random_orthonormal_frame(d,k,seed)` (or unit-norm
  rescale the `randn` columns); update seed-expectation tests. Cost: trajectories
  change vs current code — that is the point; do it before any recorded run matters.

### M2 — Collapse guard is absolute/diag-only, not the §3.4 relative σmin monitor + gauge fix
`das_train.py:73`, `:215-224` (`min|diag(R)| < 1e-6` → `RuntimeError`, checked in
every `forward()`) vs `w1-14:149-154` (monitor `σ_min/σ_max(W)` every 10 steps;
`σ_min < 0.05·σ_max` sustained 3 checks → gauge fix `W←B` once; re-trip → abort).
No σ logging, gauge fix, or sustained-trip logic exists in `train_das`
(`das_train.py:731-753`).
- VERIFIED (probe): a perfectly conditioned `1e-7·I` raw (σ ratio = 1) **false-trips**
  the guard — the absolute threshold is not scale-invariant. Conversely init
  `diag(R)` entries are O(column norm ≈ 50) at `d=2560`, so `1e-6` sits ~7 orders
  of magnitude below init scale: the guard only fires at catastrophic
  rank-deficiency, long after QR backward ill-conditioning (only mitigated by
  the 1.0 grad clip). Diag-only also misses triangular ill-conditioning with
  moderate diagonal (e.g. `R=[[1,100],[0,1]]`, `σ_min≈0.01`, diag = 1).
- Mitigating (VERIFIED): failure direction is safe — NaN downstream grads surface
  as a loud collapse-guard `RuntimeError` on the next `basis()` call (probe), and
  the returned frame is always the QR basis (orthonormal by construction).
- Fix: implement the relative criterion (`svdvals` on `[d,k]`, cheap per §3.4) with
  the pre-registered gauge-fix/abort response, or amend the freeze to record this
  deliberate deviation with a scale-relative threshold.

### M3 — Plateau test passes a monotone collapse of inner-val fraction
`das_train.py:523-530`: converged iff `max(window) − baseline ≤ tol`. A window
that only declines has `max ≈ baseline`, so it passes.
- VERIFIED (probe): fractions `0.5 @ep0…12 → 0.45, 0.4, 0.2, 0.1 @ep22` →
  `is_plateau_converged == True`. The spike-then-fall case correctly returns
  `False` (max check), and short/no-fraction histories correctly fail closed
  (`:515-529`). Impact today is reporting-grade: `exp6_runner.py:1470-1476`
  records `converged` but uses the final frame regardless — so a diverged run
  would be *labelled* converged (M2 gate record) rather than gated.
- Fix: also require `|last − baseline| ≤ tol` (and/or window range ≤ tol), i.e.
  test flatness, not only absence of improvement. Note §9 wording (`:444-445`)
  literally says "no improvement >1%"; if decline-passes is intended, amend §9
  explicitly — as written vs the convergence intent it is a trap.

### M4 — A detached / `no_grad` downstream silently trains nothing (contradicts the module's own ruling)
`das_train.py:28-33` claims a wrongly bound `downstream_fn` "fails loudly …
never silently". But `das_train.py:747-750` skips `backward()` whenever
`loss_pair.requires_grad` is False; grad clip on a `None` grad and AdamW step
then no-op.
- VERIFIED (probe): with `downstream_fn` returning `edited.detach() @ w`, 
  `train_das` completes, frame is **bit-identical to init**, history loss is
  constant. INFERRED (composition with M3's logic): over a ≥10-epoch span that
  flat fraction would additionally be labelled `converged=True`.
- The current runner binding is grad-carrying
  (`exp6_runner.py:900-904`), so this is latent, not live — hence MAJOR.
- Fix (one line class): after the first batch, require ≥1 `loss_pair.requires_grad`
  and a finite, non-`None` `basis.raw.grad`; raise otherwise.

### M5 — §5.5 schedule, best-`W` restore, and convergence diagnostics are absent
`train_das` cites §5.5 (`das_train.py:641`) but implements only its static
defaults. Absent: cosine decay `3e-3→3e-4` + 20-step warmup (`w1-14:251-252`;
code is constant-lr AdamW, `das_train.py:702`); inner-val early stopping with
patience 8 and best-`W` restore (`w1-14:256-258`; code returns the final iterate,
`das_train.py:755-766` — `plateau_patience_epochs`, default 10, is the §9 M2
window, a different concept); per-run diagnostics `‖∇W‖`, `σ_min/σ_max` every
10 steps, subspace drift (`w1-14:262-263`; history records only
step/epoch/train_loss/innerval_*, `das_train.py:717-726`; clip norm at `:749`
is discarded). The runner inherits all of this — it passes no `lr`/scheduler
and consumes `result["frame"]` directly (`exp6_runner.py:1460-1464,1470`).
 (§5.5 sits just outside the assigned §§3–4, flagged here because the loop and
its docstring claim it.) Fix or pre-register the simplification before PRIMARY runs.

## MINOR

- **m1 Derangement fallback is not a derangement (latent).** `das_train.py:389-391`
  claims a cyclic shift of a shuffle "is itself a derangement" — false.
  VERIFIED counterexample: `n=4`, shuffle `[3,2,1,0]` → shift-map has fixed
  points `{1,3}`; 15/24 permutations of 4 yield ≥1 fixed point under the shift.
  Reachability is negligible (fallback needs 1000 consecutive non-derangements;
  ≤ ~0.632¹⁰⁰⁰ for large `n`, 2⁻¹⁰⁰⁰ for `n=2`), so latent only. Fix trivially:
  plain cyclic rotation of the donor list is always a derangement for `n≥2`.
- **m2 `apply_margin_permutation` does not enforce derangement.**
  `das_train.py:457-466` validates permutation + within-category only; an
  identity perm (unshuffled control) is accepted. The reuse-across-`k` contract
  (`:405-407`) rests entirely on the caller. Consider asserting `donor[i] != i`
  unless explicitly overridden.
- **m3 Partial last batch is over-weighted.** `das_train.py:696,733-748`: each
  chunk is normalized by its own size and stepped separately, so the final
  2-pair chunk at `N=162` gets a dedicated full-`lr` step (vs §5.4/§5.5
  micro-batch accumulation to an effective batch of 8, `w1-14:241-249`).
  Reported `train_loss` weights pairs equally (`:745-746`), so it differs
  slightly from the gradient weighting on partial batches. Small at large `N`.
- **m4 dtype/device contract is implicit.** `forward()` always computes in fp32
  (`das_train.py:215`): VERIFIED probe — `.half()`/`.double()` on the module
  still yield fp32 `Q` with grads cast back to the parameter dtype, so a stray
  `.half()` would silently degrade master-weight precision (spec wants fp32
  master weights, `w1-14:105`). Device follows `raw`; init is always CPU
  (`:205-206`) and `train_das` has no device argument (pairs are CPU-forced,
  `:327`), so `downstream_fn` receives CPU tensors — unstated in the docstring
  contract (`:643-645`). A GPU downstream expecting CUDA inputs fails loudly on
  mismatch (safe), but the contract should say "CPU tensors in".
- **m5 Seed range unvalidated.** `das_train.py:204,666`: negative seeds are
  silently accepted (VERIFIED: `-1` works, deterministic wrap); `>2⁶⁴−1` raises
  torch's overflow `ValueError` mid-construction. Deterministic either way;
  document or clamp to `[0, 2⁶³)`.
- **m6 `edited_row` assumed-orthonormal `Q`, unbounded `alpha`, per-call scans.**
  `das_train.py:249` ("assumed orthonormal") with no check; `_check_alpha`
  (`:254`) enforces finiteness only, so `alpha∉[0,1]` extrapolates silently
  (fine if diagnostic-only, but unstated); mismatched input dtypes silently
  promote (`:281-284`). The finite scans (`:264-265`) plus the basis
  `min().detach()` sync (`:218`) run per pair-direction — a GPU sync per call;
  acceptable at this scale, worth noting for T4 timing.
- **m7 Plateau baseline granularity.** `das_train.py:524-525` takes the last
  point ≤ window start; at the default 2-epoch cadence the effective
  improvement window is 10–12 epochs. Benign, fold into the M3 fix discussion.

## Verified conformances (no action)

- **Sign canon / orthonormality:** `q * sign(diag R)` (`das_train.py:225-227`)
  is correct; test `test_basis_sign_canonical_diag_positive` (`tests:164-168`)
  plus orthonormality/fp32/shape and gradient-flow tests pass. `sign==0`
  remap (`:226`) is dead code behind the collapse guard — harmless.
- **`edited_row`:** `[d]` and `[B,d]` formulas (`das_train.py:282-284`) correct;
  `alpha=0` exact identity, square-`Q` full replacement, complement
  preservation (`(I−P)h'=(I−P)h_b`) all tested (`tests:206-246`); shape/finite
  checks fail closed (`:254-280`).
- **`permute_targets` main path:** independent derangements of both directed
  pools within each category, pair-exclusion in both directions, singleton
  category fails closed (`das_train.py:380-383,422-429`; tests `279-345`),
  deterministic in seed (sorted categories `:419`), indices reusable verbatim
  via `apply_margin_permutation` (`:438-474`). Matches §4.3 (`w1-14:204-205`).
- **Loss/directions:** neg→nonneg targets `margin_fixed_nonneg` and reverse
  targets `margin_fixed_neg` (`das_train.py:569-580`, mirrored in eval
  `:597-619`) — matches §4.1/§4.3; Huber δ=1 default (`:635`), no auxiliary
  terms, no effect-size filtering, `weight_decay=0` explicit (`:702`).
- **Loop mechanics:** effective batch 8 pairs default (`:636`), grad clip 1.0
  on `raw` only (`:749`, matches §5.5/§10), per-pair `backward(retain_graph=…)`
  correctly retains the shared per-batch `Q` graph except on the last pair
  (`:747-748`); inner-val cadence defaults to every 2 epochs plus a final
  record (`:698-699,752-753`); same-seed determinism verified by test
  (`tests:428-434`, frame + history bit-equal on CPU toy).
- **Fail-closed inputs:** empty train set, non-callable downstream, `k>d`,
  `δ≤0`, bad letters/shapes all raise (`das_train.py:662-694`; tests `448-457`).

## Coverage gaps in `tests/test_das_train.py` (for the fix PRs above)

No test exercises: real-scale `d` init trajectory (M1), relative-σ collapse or
scaled-well-conditioned `W` (M2), declining-window plateau (M3), detached
downstream (M4), scheduler/best-`W`/diagnostics (M5, features absent),
derangement fallback (m1, unreachable by construction), partial-batch weighting
(m3), or parameter dtype casts (m4).
