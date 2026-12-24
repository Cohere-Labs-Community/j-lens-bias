# Final audit lens 11 — `_evaluate_pairs` ratio-of-means fraction (F19), both paths + Tier-1 variant

**Scope:** boundedness, zero-gap handling, batched == per-item, for `_evaluate_pairs`
(Tier-2, per-item and batched) and `_evaluate_tier1_items` (Tier-1). Read-only audit.
**Code:** `src/bbq_jpp/das_train.py` @ `cb18abc` (F19) — `_ratio_of_means_fraction`
:1373-1407, `_evaluate_pairs` :1410-1531, `_batched_directed_margins` :1276-1339,
`_evaluate_tier1_items` :2284-2374. **Tests:** `tests/test_das_train.py` :1970-2033, :2048-2063
(7 passed, 2026-12-12) + executed probes reusing the test fixtures (queue downstreams,
`_tiny_gap_pairs`, Tier-1 toy model). Claims labelled VERIFIED / INFERRED / UNKNOWN.

## Verdict summary

| Question | Verdict |
|---|---|
| Run-10 ±25000 explosion fixed? | **VERIFIED for mixed-gap innerval sets** (tiny pair + normal pair → 1.49992, not ~5000). **Not fixed in general** — see F11-1. |
| Fraction bounded in [0, 1]? | **VERIFIED false.** No clamp exists anywhere in `das_train.py` (grep `clamp`: no matches); overshoot → >1, anti-transfer → <0 by construction. |
| Zero-gap handling correct? | **VERIFIED correct** in all three paths (exact-zero items skipped, pair excluded from both sums, loss still counted, all-zero → `None`). Caveat F11-2: threshold narrowed from 1e-12 to exact 0.0. |
| Batched == per-item? | **VERIFIED identical** for finite margins (fraction bit-exact, incl. `eval_chunk_pairs=1`; loss equal). **Diverges on non-finite margins** — F11-3. |
| Tier-1 variant equivalent? | **VERIFIED** shares `_ratio_of_means_fraction` (:2373); same zero-gap/denominator semantics via record filtering. Caveats F11-4/F11-5. |

## Findings

### F11-1 (MAJOR, conditional) — "cannot explode" is overbroad; fraction is unbounded
`_ratio_of_means_fraction` returns `fsum(Δ)/fsum(|gap|)` with no clamp (:1404-1407).
The docstring claim "a pair whose clean gap is tiny … cannot explode the fraction"
(:1390-1392) holds only when normal-gap pairs dominate the denominator. VERIFIED probes
(both paths, identical results):
- Tiny-only pair (gap 1e-4, margins move 1.0/direction): fraction = **9999.9999**
  (per-item loss 0.49990). Old mean-of-ratios would give the same ~10000 here — F19
  changes nothing when *all* gaps are tiny.
- Single pair, gap 1e-13, delta 1.0: fraction = **1.0e13**.
- Overshoot (gap 2.0, delta 3.0): fraction = **1.5** (the existing test itself expects
  3/2.0001 ≈ 1.4999 > 1, `test_das_train.py`:1979 — so [0,1]-boundedness was never
  the tested contract, despite the "values in [0, 1]" hypothetical at :2037).
- Anti-transfer: fraction = **−0.5** (helper-direct probe).

Whether this bites in production depends on the real innerval gap distribution
(**UNKNOWN** — no captured innerval set inspected in this lens). INFERRED risk:
best-snapshot selection takes the *maximum* fraction (:1737 Tier-2, :2600 Tier-1),
so an unbounded-above metric preferentially selects overshooting iterates; plateau
logic is relative-change based (:1252-1254) and tolerates any scale/sign. Recommend:
correct the docstring to the conditional claim, and either clamp/document-as-unbounded
or add a denominator-share/small-gap guard (see F11-2).

### F11-2 (MODERATE) — zero-gap threshold silently narrowed: 1e-12 → exact `== 0.0`
Pre-F19 code (git `cb18abc` diff) excluded items with `abs(gap) > 1e-12` failing;
F19 checks `gap == 0.0` only (batched :1479, per-item :1501/:1517, Tier-1 :2324).
VERIFIED probe: gap = 1e-13 is now *included* (fraction 1e13 sole-pair). For true
`CapturedPair`s both directed gaps are exact negations (`gap_rev = −gap`, IEEE-exact
for finite margins, validated finite at :552-555), so zero-ness is symmetric;
Tier-1 items are independent per item and asymmetric zero-gap is handled (probe:
one direction zeroed → pair excluded → `(loss 0.75, None)`). Practical floor on
nonzero gaps from float32 logprob margins is ~1e-7 (INFERRED), which still permits
~1e7 fractions for an all-minimal-gap innerval. Recommend restoring a tolerance
(e.g. 1e-12) or documenting the exact-zero choice as deliberate.

### F11-3 (MODERATE) — batched/per-item identity holds, but validation asymmetry
VERIFIED identical (queue-stub probes, fraction exactly equal, loss equal to <1e-6)
across: tiny+normal, chunked (`eval_chunk_pairs=1`) vs unchunked vs per-item,
overshoot, reverse-sign perfect transfer (=1.0), all-zero-gap, zero-gap+normal.
Structural basis: shared `_ratio_of_means_fraction` (:1486, :1530), same directed
order neg-base then nonneg-base (batched builder :1308-1318 ≡ per-item :1493/:1509),
chunk concatenation preserves input order (:1455-1484).
**Divergence (VERIFIED):** batched margins are fail-closed validated (shape/dtype/
finite, :1324-1338 — probe: inf raises `ValueError`); per-item path validates only
tensor+scalar (`_downstream_margin` :1269-1273 — probe: inf → `(inf, inf)`,
nan → `(nan, nan)`). Tier-1 likewise only tensor+scalar (:2275-2279). Downstream,
best-snapshot guards `isfinite` (:1736, :2599) so frame selection survives, but the
history record stores inf/nan and `is_plateau_converged` then *raises* via
`_check_finite_float` (:1236, :176-177) — a crash at plateau-check time instead of
fail-closed at eval time. The docstring identity claim (:1438-1440) should be scoped
to finite margins, conditional on the batched downstream returning the same margins
as the per-item loop (real padded batched kernels may differ numerically — INFERRED,
outside this function's contract).

### F11-4 (LOW) — `n_skipped_zero_gap` is dead code; "counted" docstrings are unobservable
Incremented at :1480, :1502, :1518 (Tier-2) and :2325 (Tier-1), never read, returned,
or logged (grep-verified). Docstrings at :1379-1380, :1427-1428, :2298 say zero-gap
items are "skipped and counted" — counted into a local that vanishes. Behaviour is
unaffected (exclusion itself is correct), but the claimed observability does not exist.

### F11-5 (LOW/INFO) — Tier-1 grouping silently drops surplus; loss/fraction denominators differ by design
`_evaluate_tier1_items` pairs records by `pair_id` + direction occurrence (:2346-2371):
surplus occurrences beyond `min(counts)` are dropped without error — deliberately
"tolerant" vs the fail-closed training grouping `_tier1_pair_units` (:2428-2434),
documented at :2301-2305. Mixed marker groups (some items directionless) yield no
pair (:2369); legacy no-`pair_id` lists are chunked consecutively, dropping an odd
trailing item (:2370-2371). Missing `base_margin` → record `None` → pair excluded
(probe: tiny pair dropped, normal perfect → 1.0). All VERIFIED correct under the
both-directions-required contract, but silent dropping means a malformed innerval
item set degrades the fraction's denominator with no signal (compounds F11-4).

## Verified-correct behaviours (no action)
- Perfect transfer → 1.0 exactly; zero transfer → 0.0 (tests :1996-2016, probes).
- Sign algebra correct for negative-gap pairs (probe: perfect reverse-sign pair → 1.0 both paths).
- Zero-gap items still contribute to `loss_mean` (plain mean over all directed items,
  :1429-1430) while excluded from fraction — probe all-zero-gap: `(0.5, None)` both paths.
- Denominator guard: `fsum(ideals) == 0.0 → None` (:1404-1406) is reached iff no complete
  pair (complete ⇒ ideals > 0); empty input → `(None, None)` (:1443-1444, :2310-2311, probes).
  `None` fraction is consumed safely downstream (best-snapshot skip :1736/:2599,
  plateau skip :1234-1235) — consistent with m50-15.
- Existing regression suite: 7 tests passed (`-k "evaluate_pairs or tier1_evaluate or
  plateau_converges_on_realistic"`, 2026-12-12).

## Evidence
- Probes executed 2026-12-12 against `cb18abc` working tree (script: session temp
  `probe11.py`, reusing `tests/test_das_train.py` fixtures `_queue_downstreams`,
  `_tiny_gap_pairs`, `_Tier1ToyModel`): tiny+normal both paths 1.4999249996015365
  (exact match, chunk=1 too); tiny-only 9999.999917030334; gap-1e-13 sole pair
  10000000000000.5; overshoot 1.5; Tier-1 tiny+normal 1.4999249996015365, tiny-only
  9999.999917030334, zero-gap `(0.5, None)`, asym-zero `(0.75, None)`, empty `(None, None)`.
- `git show cb18abc` — F19 diff confirming 1e-12 → exact-zero change and shared-helper design.
