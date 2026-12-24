# FINAL AUDIT lens 08 — QRStiefelBasis (init, σ guard), plateau definition, best-snapshot restore in `das_train.py`

- Check date: 2026-12-12. Scope (read-only except this deliverable): `src/bbq_jpp/das_train.py`
  QR init + collapse guards, `is_plateau_converged`, and best-snapshot capture/restore in both
  `train_das` (Tier-2) and `train_das_tier1` (Tier-1). No subagents; probes ran from
  `%TEMP%\opencode\probe08.py|probe08b.py`.
- Code: `das_train.py` SHA-256 `B14EFB2C1C82DBEB4691E8C3DA9AAA96681DFF553E1F1DEF2DB67626AA6F767B`
  (changed since audit-05/m50-20, `aaeab906…`; last touch `cb18abc` ratio-of-means fraction F19);
  `tests/test_das_train.py` SHA-256 `2FF47D63C6B4A871448DC374135D59B9650065BC664CF9223539717161259D56`.
  Specs: `SYNTHESIS-FREEZE.md:74` (v1.1 §9 item 13), `:110-115` (v1.6 cadence), `w1-14-das-feasibility.md:151` (§3.4 σ spec).
- Labels: VERIFIED = executed/read here; INFERRED = consequence of cited code; UNKNOWN = not checked.

## Verdict

**PASS-WITH-NOTES — no blocking defect.** QR init, both σ guards, the plateau rule, and
best-snapshot restore all implement the amended freeze contract at the current revision, and
snapshot frame identity is now runtime-verified in both tiers at an interior best step
(closing audit-05's coverage gap). One new quantification from the v1.6 cadence change
(F08-1): at production scale the Tier-2 plateau test runs on as few as 1 point in its first
half (15-epoch fallback), and Tier-1/Tier-2 defaults now diverge (4 vs 2 epochs) with the
runner passing neither `eval_every_steps` nor plateau args, so the divergence is live.

## What changed since audit-05 / m50-20 (context for the findings)

1. **v1.6 §14 eval cadence (Tier-2 only):** default innerval eval every 4 epochs
   (`das_train.py:1702-1705`, was 2), final-step eval retained (`:1831-1832`).
   Tier-1 default remains 2 epochs (`:2572-2573`, docstring `:2498`). Freeze text
   (`SYNTHESIS-FREEZE.md:114`) states "Innerval evaluation every 4 epochs" without tier qualifier.
2. **Ratio-of-means innerval fraction** (`cb18abc`, `_ratio_of_means_fraction` `:1373-1407`):
   plateau/snapshot inputs are now `sum(Δ_pair)/sum(|gap_pair|)` over complete pairs, replacing
   the per-item ratio that produced run-10 fractions of ±25000. Plateau probes below use
   synthetic histories (rule unchanged); snapshot criterion is now this ratio (unclamped, F08-8).
3. Test file hash changed; committed tests still assert only `best == max(history fractions)`
   (`tests/test_das_train.py:544,744`), not frame identity — covered here by probe08b instead.

## Findings

### F08-1 (MINOR, new) — v1.6 cadence makes the Tier-2 plateau/snapshot coarse at production scale; Tier-1/Tier-2 defaults diverge live

VERIFIED by arithmetic on the runner configuration (192 train pairs, batch 8 ⇒
`steps_per_epoch=24`, `config.exp6.json:19,24`; runner `_fit_das` passes no
`eval_every_steps`/plateau args, `exp6_runner.py:1724-1735`, so defaults govern):

| Path | Epochs | Eval epochs | Plateau window halves (10 ep) | Snapshot candidates |
|---|---|---|---|---|
| Tier-2 (4-ep) | 25 | 4,8,12,16,20,24,25 | first {16,20} vs last {24,25} — 2v2 | 7 |
| Tier-2 (4-ep) | 15 (fallback) | 4,8,12,15 | first {8} vs last {12,15} — **1v2** (span check passes via first point epoch 4, span 11) | 4 |
| Tier-1 (2-ep) | 15 | 2,4,6,8,10,12,14,15 | first {6,8,10} vs last {12,14,15} — 3v3 | 8 |

Consequences: (a) the Tier-2 fallback-epoch `converged` flag rests on a single first-half
point, and best-snapshot selection is best-of-4 — both much coarser than m50-20's
50-epoch/2-epoch-cadence assumptions (3v3, 25 candidates); (b) `converged` and
best-fraction are not tier-comparable, yet both feed the same `select_restart` pool logic
(`exp6_runner.py:1282-1291`) if the tier ever falls back mid-experiment; (c) adjacent:
the M1 cost projection still hardcodes a 2-epoch cadence (`exp6_runner.py:1051`), so Tier-2
innerval cost is overestimated ~2× (conservative for the 9 h gate — informational).
Freeze v1.6 discloses coarser Tier-2 snapshot selection (`SYNTHESIS-FREEZE.md:114`) but not
the plateau point-count or tier asymmetry. Severity MINOR: Tier-1 is the
execution-failure fallback path, and the Tier-2 coarseness is disclosed in kind.

### F08-2 (MINOR latent, retained) — `plateau_tol=0` never converges except exact-zero means

VERIFIED probe: flat 0.5 history with `tol=0` → `False`; flat 0.0 with `tol=0` → `True`.
Cause: strict `<` against `tol*|mean_first| = 0` (`das_train.py:1254`), zero-mean special
case `:1252-1253`. Both trainers accept `tol=0` (`:1690-1691`, `:2559-2560`). Runner never
passes `plateau_tol` (defaults 0.01), so unreachable on the production path.

### F08-3 (INFO latent) — NaN innerval fraction raises in plateau instead of returning False

VERIFIED probe: a history containing a NaN fraction raises
`ValueError: innerval_fraction_recovered must be finite` (via `_check_finite_float`, `:1236`).
In-trainer asymmetry: snapshot capture skips non-finite fractions (`:1736`, `:2599`) but the
end-of-training plateau call (`:1839-1841`, `:2667-2669`) would raise after the full training
budget is spent. INFERRED near-unreachable in-trainer: a NaN margin poisons Huber/gradients
and the raw goes non-finite, tripping the QR guard on the next `forward()`. Fail-closed
either way; only the failure point/message differs.

### F08-4 (INFO, retained) — σ guards: diag guard redundant behind SVD guard; computed σ-ratio discarded

VERIFIED (probe08, current revision): `_COLLAPSE_REL_TOL=1e-6` (`:131`),
`_COLLAPSE_SVD_REL_TOL=1e-3` (`:140`), checked diag-then-SVD on every `forward()` (`:308-355`),
SVD on detached `R` (singular values of `R` = those of `raw`), exceptions → `RuntimeError`.

| Raw | Outcome |
|---|---|
| diag(1, 1.1e-3), diag(1, 1e-3) | PASS (equality passes; strict `<`) |
| diag(1, 9e-4), diag(1, 5e-7) | RAISE (SVD msg; diag msg respectively) |
| shear [[1,100],[0,1]] diag-ratio 1.0, σ-ratio 1e-4 | RAISE (SVD) |
| shear s=20, σ-ratio 2.5e-3 | PASS |
| 1e-20·I, 1e20·I | PASS (scale-invariant) |
| zero / NaN / Inf; k=1 zero | RAISE (diag) |
| k=1 raw=1e-35 | PASS (guards vacuous at k=1 except 0/non-finite) |

Redundancy (VERIFIED by proof): for triangular `R`, `σmax ≥ max|diag|` (column norms) and
`σmin ≤ min|diag|` (apply the same to `R⁻¹`), so σ-ratio ≤ diag-ratio always; a raw passing
the SVD guard (>1e-3) automatically passes the diag guard (>1e-6). The diag guard only
changes which message fires in the <1e-6 corner / non-finite case — harmless defense-in-depth.
Retained notes from m50-20, re-verified in kind: hard-fail at cond > 1000 on every forward
with no logging or gauge fix (deviation from §3.4's 0.05/persistence/gauge-fix spec,
`w1-14:151`; accepted as documented deviation); gradient amplification near the boundary is
real (probe08: ‖∇raw‖ for `.sum()` on diag(1,ε) = 3.16 at ε=0.5, 28.3 at 0.05, 1286 at
0.0011); `clip_grad_norm_(…,1.0)` (`:1821-1823`, `:2646-2648`) bounds step size, not
direction distortion. The σ-ratio is computed every forward and discarded unless it trips —
logging it per history record remains the cheap fix.

### F08-5 (INFO, retained) — plateau half-mean residuals

VERIFIED probes (rule at `:1195-1254`; window `[last−10,last]`, midpoint point → first half
`:1246-1247`, count-weighted means, span from first overall point `:1242`):
Λ/V opposing excursions pass (`True`); linear decline 0.5→0.4925 across the window passes
(effective endpoint tolerance ~2%, since half-means sit ~5 epochs apart); 0.5→0.1 correctly
`False`; sparse [(0,.5),(20,.5),(30,.5)] passes (1 point per half is legal);
first-half-empty `False`; short span `False`. "Converged" certifies stable half-means only —
known/accepted (DISPOSITION row 21 per m50-20); failure direction is conservative for M2.

### F08-6 (VERIFIED positive) — QR init exact, deterministic, fp32-limited

`__init__` (`:293-306`): local `torch.Generator().manual_seed(seed)`, sign-canonicalized
reduced QR of seeded randn, `raw` = cloned orthonormal W0; `k>d`, bool/non-int seed, and
non-positive dims rejected (`:295-299`, tests `:215-221`). Probe08: independent of global
RNG state (bitwise-equal raw under different `torch.manual_seed`); orthonormality error
≤5e-7; `forward()` at step 0 equals `raw` to ≤3e-7 max-abs across (d,k) ∈
{(8,1),(8,8),(16,16),(512,16),(32,4)} — bitwise only for k=1. The docstring's "exactly the
init frame" (`:12-13`, `:281-282`) is exact-arithmetic true; fp32 QR round-trip costs ~1e-7,
far below any tolerance in play (tests assert atol 1e-6, `tests/test_das_train.py:171-184`).
Cosmetic: seed > int64 max raises torch `OverflowError`, not a validation `ValueError`
(probe08c-style check; runner seeds are bounded, no production impact).

### F08-7 (VERIFIED positive) — best-snapshot restore returns the exact evaluated frame, both tiers

Tier-2 clones the evaluated `Q_eval` to CPU fp32 (`:1739`) only on strictly greater finite
fraction (`:1736-1737`); Tier-1 re-derives via a second `basis()` call after eval
(`:2601-2604`) — asymmetric but safe, since eval runs under `no_grad` and never steps the
optimizer, so `raw` is unchanged between eval and snapshot. Probe08b (monkeypatched
`QRStiefelBasis.forward` logging every call):

- Tier-2, interior best (lr 0.5, best step 20 of 50, eval_every=1): returned frame is
  **bitwise equal** to the eval-Q at the best step and not equal to the final-Q.
- Tier-1 (toy model, steps=40, eval_every=5): 8 grad-disabled call segments (eval groups);
  best group (index 2, interior) has all-identical Qs (12 eval calls + 1 snapshot call);
  returned frame **bitwise equal** to that group's Q, not the last group's.

Ties keep the earliest frame (strict `>`). No-innerval fallback returns the final iterate
with `best_innerval_fraction=None` (`:1834-1838`, `:2662-2666`); provenance is docstring-only,
and the runner helper falls back consistently to max-over-history (`exp6_runner.py:1228-1240`).
This closes audit-05 §3's "no committed exact-best-frame identity assertion" gap at the
probe level (committed tests still assert only the fraction, F-context above).

### F08-8 (INFERRED residual) — selection-on-innerval double-max; unclamped overshoot

Snapshot selection maximizes the same innerval fraction that `select_restart` then maximizes
over converged restarts (`exp6_runner.py:1284-1291`): trajectory + restart selection on the
reporting set, optimistic vs held-out fractions. This matches the §9.13 contract
("best-inner-val snapshot restored/returned", `SYNTHESIS-FREEZE.md:74`), so it is a
reporting caveat, not a divergence. The ratio-of-means fraction is unclamped (an overshoot
frame with Δ > ideal scores > 1 and can win the snapshot regardless of Huber loss — the
criterion at `:1737`/`:2600` is fraction-only); no toy instance observed in probes
(max 0.998 in probe08b sweep). Magnitude on the real model: UNKNOWN without a
per-step-eval instrumented run (between-eval peaks are unobservable by construction;
with F08-1's 4-epoch cadence there are only 4–7 chances to observe a peak).

## Test execution

- Targeted subset (basis/plateau/SVD/snapshot-adjacent):
  `python -m pytest tests/test_das_train.py -q -k "basis or plateau or svd or train_das_loss or train_das_steps_cap or train_das_recovers"`
  → **20 passed** (13.3 s; the PowerShell exit-1 wrapper is the unrelated langsmith/Pydantic
  stderr warning on Python 3.14).
- Full suite not rerun (audit-05: 50 passed at the previous hash); probe08/probe08b runtime
  probes cover the identity/guard/plateau behaviors above beyond the committed assertions.

## Blocking-defect assessment

**None.** At the current revision the three mechanisms implement the amended freeze contract:
orthonormal seeded init with step-0 identity (to fp32 round-trip), fail-closed relative
σ guards at 1e-6 (diag, redundant) / 1e-3 (SVD, binding), the exact half-mean plateau rule,
and best-inner-val snapshot restore verified bitwise in both tiers. The actionable items are
F08-1 (disclose the 1-point first-half / tier-asymmetry consequence of v1.6 in reporting, or
pin `eval_every_steps` explicitly in `_fit_das`), F08-2 (reject or special-case `tol=0`),
and F08-4's retained suggestion to log the already-computed σ-ratio.
