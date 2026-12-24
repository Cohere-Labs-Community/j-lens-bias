# M50 Lens 12 — Overlap §9.14 audit (`overlap.py` + runner `build_overlap_frames`)

Check date: 2026-12-09. Lens: NNLS exactness, shared null, gain-aware, `r_eff`,
mate-equality, raw atoms. Read-only audit; independent probes executed locally
(NumPy/SciPy, stub adapters). No subagents.

## Snapshot / concurrency note (F7)

`overlap.py` was **stable** throughout: 45,404 B, mtime 2026-12-09T20:30:42,
sha256 `bef0646897cc…`, 1081 lines (identical at audit start and close).

`exp6_runner.py` was **edited concurrently by F7 during the audit**: initial
snapshot 131,134 B / mtime 20:31:06 / sha256 `bca7be8f…`; later 131,947 B /
20:39:13 / `3103fa78…`; at last check 131,999 B / 20:56:22 / `c1649a6e…`.
`build_overlap_frames` itself is semantically unchanged across these snapshots
(verified by re-reading the current function, now at
`exp6_runner.py:1464-1585`; only its line offset moved, +6). Findings below
cite the current (post-shift) line numbers, confirmed by grep at close.
`scripts/overlap_analysis.py` and `tests/test_exp6_runner.py` were also edited
during the audit — re-verify their hashes before relying on finding F12-08.

## Verdict

Core §9.14 quantities are **correct**: exact 2-atom NNLS (≤1, re-solved active
sets), shared-draw Haar null for mean recall, gain-aware frames saved fp32
alongside official, raw atoms preserved separately from the QR span frame,
`r_eff` persisted per lens. Remaining issues are contract/validation gaps
(F12-01…04, 06) that are unreachable with the production `QwenLensAdapter`,
plus one currently-red test whose fallback expectation needs adjudication
(F12-08). No blocker found in the headline (raw-atom) cone path.

## Findings

### F12-01 — MODERATE (adapter-contract): `r_eff=0` frames counted as framed; empty Qv crashes downstream re-orthonormalization
**VERIFIED.** `build_overlap_frames` never checks `r_eff` (`exp6_runner.py:1534-1541`):
a stub adapter returning zero atoms yields entry `J`/`JPP`/`*_gainaware` of
shape `[d,0]` with `r_eff=0`, and the pair is counted in `pairs_with_frames`
(probe: total=1, with_frames=1, skipped_unrep=0). Downstream,
`overlap_analysis` re-orthonormalizes the saved frame; library
`orthonormalize_atoms` requires ≥1 column (`overlap.py:232-233`) and raises
`ValueError` on `[d,0]` (probe), outside the loader's try/except — whole
analysis would crash. **Unreachable in production**: `official_unit_atoms`
and `unit_atoms` raise `LensError` on zero/non-finite atoms
(`lenses.py:372-373, 396-397`). Same probe family: duplicate `pair_id` in
`heldout_pairs` silently overwrites (`len(frames)=1` while `pairs_total=2`).
*Fix:* exclude/record `r_eff==0` per lens (reason e.g. `degenerate_r0`) in the
runner, mirroring the analysis-side `degenerate_r0` exclusion; assert unique
pair ids or count overwrites.

### F12-02 — MINOR (wording): mate-equality is necessarily global, not per-lens
**VERIFIED.** The check (`exp6_runner.py:1519-1527`) compares the
lens-independent token tuple, so a mismatch always excludes **both** lenses
(and their gain-aware frames); per-lens counts are identical by construction.
The docstring's "for each lens separately" (1479-1483) overstates; the inline
comment (1519-1522) is accurate. Behaviour is correct: atoms are a
deterministic function of (tokens, lens), adapters are only ever called with
`neg_tokens` (1534, 1546), and the nonneg member's atoms are never computed —
probe with mismatching mates shows zero adapter calls, pair absent from
`frames`, `mate_atom_mismatch={J:1,JPP:1}`, union=1. Precedence: an empty
mate token list is counted `unrepresentable` (1515-1517) before the mate
check ever runs. Exclusion accounting itself is complete: total /
with-frames / unrepresentable+ids / per-lens mate counts+ids / union /
`exclusions_by_reason` (1558-1584).

### F12-03 — MINOR: raw atoms are fp32-rounded and shape-unvalidated in the runner
**VERIFIED.** "Exactly as returned" (1490-1491) is modulo the fp32 cast
(1539-1541, 1550-1552): fp64 adapter atoms lose ~1e-7 relative precision
(consistent with the §9.14 "frames saved fp32" rule; compute re-upcasts to
float64 in `overlap.py:73-89`). `.clone()` does protect against adapter-buffer
aliasing (probe: mutating the adapter's buffer after the call does not change
saved atoms). But the runner validates neither column count nor unit norm:
a 3-column stub is saved verbatim (`J_atoms [d,3]`, `r_eff=3`, probe).
Downstream this is handled safely — cone uses raw atoms only when
`shape[1]==2`, else the pair is skip-counted (`n_skipped_frame_cols_ne2`),
and the headline cone aggregates raw-atom pairs only
(`overlap_analysis.py:943-951, 1007-1033`). Optional hardening: assert
`atoms.shape[1]==len(tokens)` in the runner.

### F12-04 — MINOR: gain-aware availability is duck-typed pre-flight only
**VERIFIED.** `gainaware_kinds` is decided once by
`callable(getattr(adapter,"unit_atoms",None))` (1506-1510). Absent/non-callable
→ recorded in `gainaware_kinds_unavailable`, sensitivity skipped downstream
with a warning (correct §9.14 labelled-sensitivity handling). Present but
raising at call time (1546) propagates with **no** partial exclusions record
(probe: `RuntimeError` escapes). Production adapter supplies both methods
(`lenses.py:352` official no-gain `J^T u_t`; `:377` gain-aware
`J^T (g⊙u_t)`, each unit-normalized without sign flips) — so the frozen
convention and the sign-aware cone rays are correct upstream. Gain-aware
`r_eff` and raw gain atoms are persisted separately (1548-1552) and never
mixed into the official keys.

### F12-05 — PASS with note: NNLS exactness (`cone_capture_2atom`, `overlap.py:947-1080`)
**VERIFIED by probe.** Active-set enumeration `{}, {1}, {2}, {1,2}` with the
surviving coordinate re-solved (not clipped pinv): against SciPy `nnls` /
independent brute-force enumeration over 300 cases (random, near-parallel
cos≈0.999999, opposite atoms, duplicate atoms, zero atom, disparate scales,
zero U columns), max |diff| = 2.2e-16. r3-c5 counterexample: exact capture
0.0 vs clipped-pinv 3.95 — the historical >1 pathology is closed; return is
clipped to [0,1] per column (1076) and bounded by construction. Singular-Gram
fallback (`lstsq`, 1060-1061) did not break exactness in probes (singletons
still enumerate the rays). Feasibility tolerance 1e-12 relative with clipped
residuals (1045-1050, 1062-1074) introduces only machine-epsilon error.
*Note:* zero U columns are silently excluded from the mean unless
`return_zero_count=True` (1022-1031); the analysis caller passes the default,
so a degenerate learned frame would shrink the cone denominator unreported.
Unreachable for orthonormal Stiefel learned frames. Sign-aware as frozen
(flipped basis → ~0, inside-cone → 1).

### F12-06 — PASS, with caller-contract caveats (`shared_haar_null`, `overlap.py:425-596`)
**VERIFIED by probe.** One Haar draw per replicate applied to every frame;
exact-duplicate grouping with `sqrt(count/(N·r_g))` block weights is
algebraically identical to the naive per-pair mean (max diff 8e-17 vs a manual
same-seed loop), chunk-size invariant (diff 0.0), B=9999 default. Variance
trap behaves as frozen: 10 identical frames → Var(mean)/single-frame theory
≈1.02 (averaging buys nothing); 4 distinct frames → ≈0.24. Clipping draws to
[0,1] (572) is valid since mean recall ≤1. Caveats in `aggregate_overlap`
(677-851): (a) a caller-supplied `shared_null` dict is embedded and its
p-value computed **without validating** that its population/B match the
records (probe: n=1 null embedded against n=2 records, p returned) — the
docstring states the like-with-like requirement but nothing enforces it;
(b) `shared_null=False` combined with `pairs_Qv=…` raises `TypeError`
instead of disabling (minor API trap, probe). Neither affects the library
path used by `overlap_analysis`, which recomputes the null per (k, group)
over the actual frames.
Also **noted (documented precondition, not enforced):** `subspace_overlap`
(269-320) and `shared_haar_null` do not check orthonormality of inputs;
singular values are clipped to [0,1] (302), which masks gross scaling.
Mitigated downstream: the analysis re-orthonormalizes saved frames before
use. `orthonormalize_atoms` itself (178-261) is greedy twice-reorthogonalized:
zero first/middle columns do not hide later directions, duplicates and
anti-parallel atoms give `r_eff=1`, cos=0.999 atoms are *kept* as `r_eff=2`
(per freeze: primary includes rank-2; near-parallel is a labelled
sensitivity). The runner persists only the integer `r_eff` — no atom-cosine /
degeneracy flag — but cosine is exactly recomputable downstream from the
preserved raw atoms (probe: saved cos 0.99900001).

### F12-07 — PASS: frame/dtype plumbing
Runner saves span frames and raw atoms as contiguous fp32 clones
(1535-1541, 1548-1552); library casts to float64 internally for all compute
(`overlap.py:38-41, 73-89`) and accepts fp16/fp32 storage warning-free.
`Qv` (QR span basis) and `*_atoms` (cone rays) are distinct keys end-to-end;
the analysis headline cone reads only `*_atoms` (F12-03), with Qv-cone kept
as a separately-labelled diagnostic — the RV3-F4 blocker stays closed.

### F12-08 — CURRENT-TEST FAILURE (adjudicate; UNKNOWN side): Qv-fallback cone expectation
**VERIFIED (run 2026-12-09).** `tests/test_overlap.py -k "cone or shared or
orthonormalize"`: 29 passed. `tests/test_exp6_runner.py -k overlap`: 3 passed,
1 failed — `test_overlap_frames_raw_atoms_drive_cone_end_to_end` fails at
`test_exp6_runner.py:1008`: obtained fallback `cone_capture=0.5`, expected
0.0. The raw-atom headline assertions in the same test pass
(`cone_rays_source="raw_atoms"`, capture 0.5).
For this fixture the Qv-fallback value 0.5 is mathematically correct (first
learned column is parallel to the first Qv column), so the test expectation
looks stale — **but** `overlap_analysis.py` was edited concurrently during
this audit, so it is UNKNOWN whether the fallback definition changed under
F7 or the test was written against an older analysis. The frozen quantity
(headline raw-atom cone) is unaffected either way; the fallback is
diagnostic-only and flagged `qv_fallback` / `no_raw_atoms_qv_fallback_only`.
*Action:* F7/orchestrator adjudicates which side is intended before merge;
do not let the suite stay red.

## Dimension summary

| Dimension | Status | Basis |
|---|---|---|
| NNLS exactness ≤1 | PASS (probe-verified) | F12-05; scipy/brute maxdiff 2.2e-16; tests 29 passed |
| Shared-draw null | PASS | F12-06; manual-loop equivalence, variance-trap ratios |
| Gain-aware (labelled sens.) | PASS w/ minor | F12-04; duck-type preflight, raise-path unrecorded |
| `r_eff` persistence | PASS w/ moderate edge | F12-01, F12-06; `r_eff=0` unexcluded (contract-only) |
| Mate-equality (G6) | PASS (wording minor) | F12-02; global exclusion, complete accounting |
| Raw atoms preserved | PASS w/ minor | F12-03, F12-07; fp32+clone, no shape assert |

Labels: claims above marked VERIFIED are backed by executed probes/tests on
the stated snapshots; F12-08's intended-value question is UNKNOWN pending F7.
