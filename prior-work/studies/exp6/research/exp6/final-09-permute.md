# FINAL AUDIT lens 09 — `permute_targets` soft-twin matching (F18)

Check date: 2026-12-12. Code revision: `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`
(`src/bbq_jpp/das_train.py`, `exp6_runner.py`, `tests/test_das_train.py` unmodified
in the working tree at audit time). Read-only audit; this file is the only write.
No subagents, no model/Kaggle runs.

Scope: hard constraints, phase-1/phase-2 optimality, manipulation stats
(`donor_direction_fraction`, `donor_twin_fraction`), and
`apply_margin_permutation` consistency for the F18 soft-twin fix (run-9:
Gender innerval pool 112 directed slots, 100 in one twin group, made hard
twin-exclusion infeasible by pigeonhole).

Labels: **VERIFIED** = read in code and/or reproduced this session;
**INFERRED** = derivation/judgement; **UNKNOWN** = not established here.

## 0. Verdict

- **`permute_targets` core (as used by the runner): PASS — no blocking defect.**
  Hard own-pair/`pair_id` exclusion always holds; the two-phase matching
  minimised same-twin assignments in every completed independent check
  (exhaustive small pools, randomised pools, run-9-shaped dominant pools —
  all against a scipy Hungarian optimum computed independently of the SUT).
  Fail-closed behaviour (no hard perfect matching ⇒ `ValueError` with
  diagnostics) matched an independent feasibility oracle in every case,
  including false-raise checks.
- **`apply_margin_permutation` consistency: MINOR latent inconsistencies
  (F09-A/B), one by-design laxity (F09-C), one trivial laxity (F09-D).**
  None is reachable on the realised runner path (the runner consumes the
  permuted pairs returned by `permute_targets` directly,
  `exp6_runner.py:2897-2900`; `apply_margin_permutation` is re-entered only
  inside `permute_targets` itself, `das_train.py:1115`, on the same list).
  They matter for any future direct caller treating `apply_*` as a validator.
- **Stats: formulas VERIFIED exact** against independent recomputation from
  the returned indices in every harness case. `donor_direction_fraction ≈ 0.5`
  is a large-pool/seeds-average property (empirically tight at realised pool
  sizes), **not** a per-seed guarantee — at n=2 pairs it ranges over
  {0, 0.5, 1}. `donor_twin_fraction` equals (global optimum twin count)/(2N)
  by construction of the optimum, **VERIFIED**; it is global over categories,
  so a forced-twin category can be masked by twin-free categories (F09-E).

## 1. Hard constraints — VERIFIED

Permutation is per category over *all* directed slots `(i,"neg"),(i,"nonneg")`
(`das_train.py:1077-1086`); categories iterated in sorted order on one seeded
`torch.Generator` (`:1068-1069`) ⇒ deterministic given pair order and seed.
The matching's hard graph (`_soft_twin_matching_derangement`, adjacency at
`:767-775`) admits donor `j` for recipient `i` iff `j != i` and
`not _hard_donor_forbidden(...)`, where hard-forbidden means slot equality or
**`pair_id` equality** (`:598-625`), with pair-index fallback only when a
`pair_id` map entry is missing. Category compliance is structural (slots are
per-category), not checked inside the matching.

- Singleton category (1 pair ⇒ both donors are its own pair) ⇒ no hard
  perfect matching ⇒ `ValueError` with `pool_size` / largest-twin-group
  diagnostics (`:781-789`, `:742-749`). VERIFIED in harness (all-same-`pair_id`
  pool of 3 pairs: Hungarian oracle infeasible, SUT raised `ValueError`
  carrying `pool_size=6 largest_twin_group_count=4 …`).
- Defensive post-match verification before returning: bijection over the pool
  plus no hard-forbidden edge, else `RuntimeError` fail-closed (`:935-942`).
  VERIFIED by reading; never triggered in harness runs.
- Only the two margin fields move (`replace(...)` at `:1180-1186` via
  `permute_targets:1115`); pair ids, categories, activations untouched.
  VERIFIED in harness (returned margins equal donor-slot values verbatim).

## 2. Phase-1 / phase-2 optimality — VERIFIED (completed checks), theory sound

**Phase 1** (`:791-833`): BFS augmenting-path (Kuhn/Berge) search per recipient
in seeded-shuffled order over twin-different edges only (twin groups differ or
either is `None`; `_is_same_twin`, `:628-642`, `:755-757`). A failed root is
left unmatched for phase 2 (`:820-824`) rather than failing closed. This is
the standard sequential augmenting-path construction of a *maximum*
twin-different matching. VERIFIED behaviourally: on the run-9 shape the
phase-1 cardinality is exactly the twin-free maximum (24 of 112; test
`test_das_train.py:1814-1826` and harness §5 agree).

**Phase 2** (`:844-930`): for each remaining free recipient (seeded order),
SPFA computes a shortest (minimum twin-loss delta) augmenting path in the
residual graph of the hard graph — forward unmatched edges cost 1 if
same-twin else 0, backward matched edges carry the negated cost
(`:866-905`) — then flips along the path (`:914-930`). Tie-breaking is
deterministic given the seeded adjacency shuffles (`:911`).

INFERRED (theory): the docstring's optimality claim (`:720-724`) is the
standard successive-shortest-augmenting-path invariant. Phase 1 yields a
cost-0 (hence minimum-cost) matching of its cardinality; augmenting a
prescribed free recipient along a shortest residual path yields a
minimum-cost matching matching the enlarged recipient set (any competitor
differs by alternating cycles/paths of non-negative delta, by no-negative-
cycle optimality of the incumbent). Inducting over all free recipients gives
a minimum-same-twin perfect matching. Costs are small integers held in
floats (exact at these magnitudes), and SPFA (not Dijkstra) is the correct
choice given −1 residual edges. The `relaxations > 2m` cap (`:878,897`)
fails closed with `RuntimeError` if a negative cycle ever appeared; no
trigger was observed (F09-F).

**Independent reproduction (this audit, scratch harness, SUT vs scipy
`linear_sum_assignment` Hungarian oracle on the same hard/twin cost matrix):**

| Pool family | Cases | Result |
|---|---:|---|
| Exhaustive {None,A,B} twin assignments, n=2–4 pairs, 2 seeds | 234 | twin count = oracle optimum in all; 0 raises (all feasible) |
| Randomised n=5–12, mixed None/A/B/C, occasional duplicate `pair_id`, 1–2 categories | 120 | twin count = oracle optimum in all feasible; 16 raises, each oracle-infeasible (no false raise, no infeasible return) |
| Dominant-group: 50A+3B+3None pairs (100/112 slots) | 4 seeds | 88 same-twin = pigeonhole/Hungarian optimum (fraction 0.7857) |
| Dominant variants (45A…, 30A…, 90A…, all-A 56p) | 4 seeds each | 68 / 52 / 160 / 112 — oracle optimum every time |
| Large timing: 56p/112 slots 89% A; 192p 2-category mixed | 1 seed each | 2.22 s, twin 88 = optimum; 4.78 s, twin 48 = optimum |

Targeted existing tests: `24 passed` (`-k "permute or soft_twin or
apply_margin or cyclic_derangement or matching"`).

UNKNOWN / incomplete: a second, larger seed×pattern hunt (7 fixed patterns ×
60 seeds + 250 randomised trials) was aborted twice by harness server
restarts before producing output; its result is **not** claimed. The
completed checks above (354 small/medium cases + 21 dominant/large cases,
zero suboptimal, zero false raise/return) are the optimality evidence.

## 3. Stats — VERIFIED exact; two interpretation caveats

Computed at `das_train.py:1097-1114` from the final `donor_of` map:
`donor_direction_fraction` = same-direction donors / `n_pool`;
`donor_twin_fraction` = `_is_same_twin` count / `n_pool`;
`n_twin_unmatched = n_pool − n_twin_matched`;
`mean_abs_target_shift` = mean |donor − original| over directed slots;
`n_pool = 2·len(pairs)`. Independent recomputation from `perm_indices` in
the harness matched all six fields exactly in every case (shift via
`math.fsum`). `None` groups never twin-match (`:639-642`), matching the
test-side recount (`test_das_train.py:1722-1733`).

- **Direction fraction.** ±0.15 band held in 0/50 violations at n=60 pairs
  (mean 0.506, sd 0.048) and at the dominant-56 pool (mean 0.511, sd 0.044),
  but at n=2 it took values {0, 0.5, 1} (sd 0.339, 23/50 outside the band).
  INFERRED: E[fraction]=0.5 over seeds by neg↔nonneg relabelling symmetry of
  the algorithm's seeded shuffles, but any single seed/pool is a draw — the
  manipulation check is meaningful only at realised pool sizes (hundreds of
  pairs), where it is tight. Run-11 reported train fractions
  {0.500, 0.589, 0.531, 0.469, 0.505} (`reports/06-…:161-163`), consistent.
- **Twin fraction.** Equals optimum/(2N) globally (VERIFIED §2). Docstring
  example "~0.786 for 100/112" (`:1056-1057`) is exact: optimum 88/112 =
  0.7857. Run-11 train pool reported 0.0 for all 5 replicates
  (`reports/06-…:71-72,153`) ⇒ a twin-free hard perfect matching existed on
  the train pool and the matcher found one. This session did not recompute
  run-11's realised pools from Kaggle artifacts (UNKNOWN here, not needed
  for the code claim).
- **Naming/global-masking caveats (F09-E, MINOR):** stats are global over
  categories — a category with forced twins can hide inside a twin-free
  remainder (e.g. run-9's Gender innerval). `n_twin_unmatched` counts
  *non-twin-matched* recipients, not unmatched recipients (the matching is
  perfect; every recipient is matched). Both are documented
  (`:1043-1057`), but consumers gating on the fraction should know it is a
  pooled, not per-category, quantity. Runner records train-pool stats
  per replicate and per fit (`exp6_runner.py:2897-2910,2939-2941,3039,3544`)
  but **discards** innerval-permutation stats and indices
  (`exp6_runner.py:1931-1934`) — the very pool where forced twins actually
  occurred in run-9 is the one with no recorded manipulation check
  (recomputable from the frozen derived seed + pool, but not receipted).

## 4. `apply_margin_permutation` consistency — mostly VERIFIED, laxities F09-A–D

Enforced fail-closed (`:1141-1186`): both keys present, `_check_int` per entry
(bools rejected, `:159-162` — VERIFIED by probe), lengths = n, range
[0, 2n), joint bijection over `range(2n)` (`:1155-1159`), donor category ==
recipient category (`:1169-1170`), donor **index** != recipient index
(`:1171-1175`; identity/self assignment rejected — VERIFIED by probe).
Re-applying `permute_targets` indices to an identical fresh list reproduces
the permuted margins verbatim, including forced-twin indices (VERIFIED;
tests `:403-422,1916-1930`).

- **F09-A [MINOR, latent] `pair_id` vs index mismatch.** `permute_targets`
  hard-excludes donors by **`pair_id`** equality (`:607-620`), so two rows
  sharing a `pair_id` can never donate to each other. `apply_*` checks only
  donor **index** (`:1171`). Probe VERIFIED: on rows
  `[dup, dup, u2, u3]`, a hand-built bijection giving recipient 0 both
  targets of row 1 (same `pair_id` "dup") is **accepted** by `apply_*`,
  while `permute_targets` on the same pool produces zero such assignments.
  The docstring claim "hard pair-exclusion holds (no recipient may receive
  either directed target of its own pair)" (`:1128-1130`) is therefore true
  only under the index reading. Unreachable in production (F18 pools have
  unique `pair_id`s; runner never calls `apply_*` externally). One-line fix
  if the API is hardened: compare `pair_id` in `apply_*`.
- **F09-B [MINOR, latent] Order-blindness.** `apply_*` validates indices
  against the supplied list's categories/positions only. Probe VERIFIED:
  indices from `permute_targets(ps, seed=7)` applied to `reversed(ps)` are
  accepted, with 6/6 neg-donor identities differing from the original
  semantics. The reuse contract ("reuse verbatim across k", `:1039-1041`)
  implicitly assumes the identical ordered list; this is not stated as a
  precondition in `apply_*`'s docstring. Same-list production use (§0) ⇒
  no realised effect.
- **F09-C [INFO, by design] `apply_*` does not enforce twin minimisation.**
  Same-twin donors are accepted (`:1131-1134,1176-1179`) — necessary so
  forced-twin indices re-apply across k. Probe VERIFIED: the test's own
  all-same-twin bijection (`test_das_train.py:1053-1059`) is accepted with
  twin count 8 where the optimum is 0. Consequence: the F18 guarantee
  ("same-twin only where forced") is a property of `permute_targets`
  output, **not** checkable from `apply_*` acceptance. Documented in code;
  flagged so no future caller mistakes `apply_*` for an optimality check.
- **F09-D [INFO] Extra `perm_indices` keys ignored.** Probe VERIFIED: an
  added `"bogus"` key is silently accepted (`:1143` iterates only the two
  required keys). Trivial.

## 5. Residual risks / unknowns

- **F09-F [UNKNOWN, low] SPFA relaxation cap.** `relaxations > 2m` raising
  `RuntimeError` (`:878-883,897-902`) is a fail-closed guard, not a proven
  bound for every graph; no trigger in any completed case (incl. 200-slot
  dominant and 384-slot two-category pools). If it ever fired it would
  crash loudly rather than silently misassign — acceptable failure mode.
- **F09-G [UNKNOWN] Extra optimality hunt incomplete** (§2): the aborted
  670-case seed×pattern sweep. Completed evidence (375 cases vs an
  independent oracle) already covers the claim's shapes; parent may rerun
  the sweep if a stronger receipt is wanted.
- Distribution of `perm_indices` under the matching (vs uniform over hard
  perfect matchings) is not specified or claimed anywhere — INFERRED
  non-uniform (greedy augmenting-path construction). The frozen design
  requires a seeded derangement with manipulation stats, not uniformity;
  direction-fraction behaviour is empirically centred (§3). No finding.

## 6. Bottom line for the parent

Accept F18's `permute_targets` as correct for the realised experiment:
hard constraints exact, twin count provably-and-empirically minimal,
infeasibility exactly detected, stats exact. The only actionable items are
API-hardening/minor provenance, in priority order: (1) optionally make
`apply_margin_permutation` check `pair_id` (F09-A) and state the
same-order precondition (F09-B) before any external reuse; (2) record
innerval-permutation manipulation stats in the runner (F09-E). Neither
affects run-11's verdict path (train-pool twin fraction 0.0, direction
fractions ≈0.5, shuffled fits consumed `permute_targets` output directly).
