# Audit lens 21 — `permute_targets` derangement proof-check

- **Date:** 2026-12-09
- **Scope:** `src/bbq_jpp/das_train.py` pooled cross-direction permutation: pair-exclusion
  in both directions, singleton/odd/small pools, cyclic fallback guarantee, and
  manipulation-stat correctness (`donor_direction_fraction ≈ 0.5`). Read-only audit;
  the only file written is this report. No subagents were used.
- **Disposition:** **PASS for the canonical `permute_targets` path — no blocking defect.**
  Any permutation the code returns is pair-excluding in both directions (soundness is
  by explicit verification, not by sampling luck). Two non-blocking qualifications:
  the cyclic fallback is *sound but not complete* per shuffle (its "guaranteed"
  wording overclaims completeness; failure mode is a fail-closed `ValueError`, never a
  bad permutation), and `donor_direction_fraction ≈ 0.5` is an *exact-mean but
  high-variance* statement that is routinely extreme for small categories.
- **Revisions inspected:**
  - `src/bbq_jpp/das_train.py` SHA-256 `aaeab906a0b43c536c2a4384cf23b6000db2c380a1694679721d3e4617b71cb1`
  - `tests/test_das_train.py` SHA-256 `cdb25a8120d210705672ce3e5064f4c25da07da978a1afed414405179a49d2e8`

## 1. Setup and spec

`permute_targets(pairs, seed)` (`das_train.py:603-674`) pools, per category, all
directed slots `(pair_index, "neg")` and `(pair_index, "nonneg")` (`:644-651`), i.e. a
category with `n` pairs gives a pool of `m = 2n` directed slots in blocks of exactly 2
per pair. Donors are assigned by `_pooled_derangement` (`:575-600`): rejection-sample
uniform permutations (≤1000 tries) under the predicate `donor_pair != recipient_pair`
for every recipient, else fall back to `_cyclic_derangement` (`:543-572`). The returned
`perm_indices` encode donors as `2*donor_pair + code` (`:653-660`), and
`apply_margin_permutation` (`:677-738`) independently re-validates joint bijection,
same-category, and pair-exclusion before assigning any margin. This matches freeze
item 11 (`research/exp6/SYNTHESIS-FREEZE.md:72`: pooled cross-direction within
category, pair-exclusion both directions, manipulation stats recorded) and refines
`w1-13-shuffled-control.md` §5.2/§5.5. (The w1-13 `category × condition` strata wording
is superseded by freeze item 11's "within category"; `CapturedPair` carries no
condition field, `das_train.py:447-456`. Recorded here as context, not a finding.)

## 2. Pair-exclusion both directions — VERIFIED (proof + brute force)

**Claim.** No directed recipient ever receives either target of its own pair; in
particular no self-donation and no twin-donation, in the `neg` or the `nonneg`
direction.

**Proof by inspection.** All three code paths enforce the identical predicate
`donor[0] != recipient[0]` over *every directed recipient*:

- rejection sampling: `das_train.py:598`
  (`all(donor[0] != recipient[0] for recipient, donor in zip(slots, donors))`);
- cyclic fallback: `das_train.py:564-567` (pair inequality *and* slot inequality);
- application: `das_train.py:726-730` (`donor_pair_index == i` ⇒ raise), after the
  joint-bijection check `:709-714` and category check `:724-725`.

Because each pair contributes exactly two recipients, `(p,"neg")` and `(p,"nonneg")`,
quantifying over all directed recipients covers both directions: recipient
`(p,"neg")` cannot receive `(p,"neg")` *or* `(p,"nonneg")`, and likewise for
`(p,"nonneg")`. Self-donation (`donor == recipient`) and twin-donation
(`donor` = the other slot of `p`) both have `donor[0] == recipient[0]`, so the pair
predicate is strictly stronger than a plain fixed-point derangement — exactly the
w1-13 §5.2 requirement that plain `π(e) != e` is insufficient. The two donor lists are
a bijection because donors are drawn as `[slots[j] for j in randperm(m)]` (`:596-597`)
or as a rotation of a shuffled copy of `slots` (`:561-563`); per-category bijections
over disjoint slot sets compose to the global bijection over `range(2N)` asserted and
verified at `:709-714`.

**Brute-force confirmation (this audit, actual `permute_targets`).** Every returned
permutation was independently decoded and checked for bijection, pair-exclusion in
both directions, same-category, margin-value fidelity, and within-category multiset
preservation:

| configuration | trials | result |
|---|---|---|
| 1 cat × 2, 3, 4, 5, 8 pairs | 2000/2000/1000/1000/500 | all invariants hold, every seed |
| cats [2,2], [3,5] | 1000 each | all invariants hold |
| 1 cat × 20; cats [20,20]; 1 cat × 80 | 500/300/200 | all invariants hold |
| interleaved categories (non-contiguous groups, 7 pairs) | 20 seeds | all invariants hold |

Determinism/reuse also re-verified: same seed ⇒ identical `perm_indices` and stats;
`apply_margin_permutation(pairs, perm)` reproduces the returned margins (cf.
`tests/test_das_train.py:400-419`).

## 3. Existence, singleton categories, odd counts

**Canonical pools (the only pools `permute_targets` builds).**

- `n = 1` (singleton category, `m = 2`): **no** pair-exclusion derangement exists —
  both donors belong to the sole pair. The code raises
  (`das_train.py:590-594`, gate `m < 4 or len(distinct_pairs) < 2`), and therefore a
  single singleton category anywhere makes the whole `permute_targets` call fail
  closed (`:644-651`). Verified directly: `[1 pair]`, and `[1 Gender + 2 Race]`, both
  raise `ValueError: cannot derange pooled targets pooled['G']: pool of 2 directed
  slots over 1 pair(s) has no pair-exclusion derangement...`; `[]` raises at
  `:638-639`. This is the intended fail-loud behaviour
  (`tests/test_das_train.py:422-428`); the runner gets no partial shuffled arm rather
  than a silently pooled-across-category one. **VERIFIED.**
- `n >= 2`: a derangement always exists (e.g. rotate donor *pairs* by one pair:
  recipients of pair `p` receive slots of pair `p+1 mod n`). Exact enumeration
  (bitmask DP over all assignments, cross-checked by `itertools.permutations` for
  `n <= 4`) counts the valid permutations and the rejection acceptance probability
  `p_acc = valid / m!`:

  | n | m | valid | p_acc | P(reach fallback after 1000 tries) |
  |---|---|---|---|---|
  | 1 | 2 | 0 | 0 | — (raises at gate) |
  | 2 | 4 | 4 | 0.1667 | ≈ 10^-79.2 |
  | 3 | 6 | 80 | 0.1111 | ≈ 10^-51.2 |
  | 4 | 8 | 4,752 | 0.1179 | ≈ 10^-54.5 |
  | 5 | 10 | 440,192 | 0.1213 | ≈ 10^-56.2 |
  | 6 | 12 | 59,245,120 | 0.1237 | ≈ 10^-57.3 |

  Empirical `p_acc` at `n = 8, 20, 40, 80` (20k samples each): 0.130, 0.132, 0.135,
  0.139 — the fallback is effectively unreachable in the main path; reaching it has
  probability below ~10^-51 for every canonical `n >= 2`. Odd `n` (3, 5) is not
  special: `m = 2n` is always even, derangements exist, and the code handles
  odd pair counts identically (verified above, 2000 seeds at `n = 3`).

**Generic helper pools (private `_pooled_derangement`/`_cyclic_derangement` called
directly — unreachable via `permute_targets`, which always builds blocks of 2).**
For arbitrary block sizes `b_i` summing to `m`, a pair-exclusion permutation exists
iff `max b_i <= m - max b_i` (pigeonhole necessity; constructive sufficiency by
cyclic arrangement). §5 records two helper-only quirks; neither can corrupt a
canonical pool and both fail closed. **Severity: INFO (helper-only).**

## 4. Manipulation stats — arithmetically VERIFIED; "≈0.5" is exact-mean, high-variance

`stats = {donor_direction_fraction, n_pool, mean_abs_target_shift}` is computed at
`das_train.py:662-673` over `donor_of` (recipient slot → donor slot, all categories).
This audit recomputed both statistics independently from the decoded `perm_indices`
for every Monte-Carlo trial in §2: `donor_direction_fraction` matched to `<1e-15`
and `mean_abs_target_shift` (via `math.fsum`, `:672`) to `<1e-12`, in all trials.
Definitions:

- `donor_direction_fraction = #{recipients: donor direction == recipient direction} / (2N)`
  — correctly **same**-direction (docstring `:624-628`); the old direction-stratified
  scheme would read exactly 1.0, pooling targets 0.5.
- `n_pool = 2·len(pairs)` (global, `:668`).
- `mean_abs_target_shift` = mean over directed recipients of
  `|donor margin − recipient margin|` (`:667`).

### 4.1 Exact mean 0.5 — proof

For one category pool of `m = 2n` slots, let `S` = same-direction donor count.
The involution "swap the direction label of every donor slot,
`(p,dir) → (p,other)`" maps valid permutations bijectively to valid permutations
(donor *pairs* and bijectivity are unchanged) and sends `S → m − S`. Hence the
distribution of `S` under the uniform-over-valid law (which rejection sampling
realises) is symmetric about `m/2`, so **E[fraction] = 0.5 exactly for every
`n >= 2`** — not merely asymptotically. The same involution also preserves the cyclic
fallback's output law (shuffles are invariant under relabelling, and the set of good
shifts is unchanged, so the first-good-shift choice is equivariant), so the fallback
too has exact mean 0.5 despite not being uniform over valid permutations (§5).

### 4.2 Quantisation and variance — the "≈0.5" caveat is load-bearing for small pools

Two exact structural facts, both confirmed by enumeration:

1. **`S` is always even.** Counting neg-direction donors: if `a` neg recipients get
   neg donors, then `n − a` nonneg recipients get neg donors, so `a` nonneg recipients
   get nonneg donors, giving `S = 2a`. The fraction therefore lives on the lattice
   `{0, 1/n, …, 1}` with step `1/n`. For `n = 3` the only possible fractions are
   `{0, 1/3, 2/3, 1}` — **every** outcome is more than 0.15 from 0.5, so a
   "within ±0.15 of 0.5" check is *impossible* to pass for a single-category
   `n = 3` pool.
2. **Variance stays large at small `n`.** Exact distribution of `S` (counts):

   | n | dist(S) | E | sd(fraction) | P(fraction ∈ {0,1}) | P(\|f−.5\|>.15) |
   |---|---|---|---|---|---|
   | 2 | {0:1, 2:2, 4:1} | 2 | 0.354 | **0.500** | 0.500 |
   | 3 | {0:4, 2:36, 4:36, 6:4} | 3 | 0.224 | 0.100 | **1.000** |
   | 4 | {0:81, 2:1092, 4:2406, 6:1092, 8:81} | 4 | 0.193 | 0.034 | 0.494 |
   | 5 | {0:1936, 2:44960, 4:173200, 6:173200, 8:44960, 10:1936} | 5 | 0.169 | 0.0088 | 0.213 |
   | 6 | {0:70225, 2:2387430, 4:14453055, 6:25423700, …sym} | 6 | 0.152 | 0.0024 | 0.571 |

   (Monte-Carlo on the real function agrees: `n=2` mean 0.497, sd 0.359,
   P(extreme)=0.515 over 2000 seeds; `n=20` sd 0.079; `[20,20]` sd 0.058; `n=80`
   sd 0.040, range [0.400, 0.613] over 200 seeds.) So a realised fraction of exactly
   1.0 — indistinguishable from the old direction-stratified scheme — occurs with
   probability 1/4 per `n=2` category and 5% per side at `n=3`. This matches the
   earlier finding in `rv1-f1-rereview.md:117`; it is a property of the *statistic*,
   not a computation error.

3. **Global pooling can mask per-category extremes.** The recorded fraction is the
   size-weighted average over categories (only the global value is recorded,
   `:669-673`; the runner logs exactly this global dict,
   `exp6_runner.py:2153-2159`). Analytically, for two `n=2` categories,
   P(global = 0.5) = 0.375, of which joint probability 0.125 has one category at 0.0
   and the other at 1.0 — a perfectly misleading global 0.5. At realistic category
   sizes (tens of pairs) this masking is negligible; at small sizes the per-category
   fractions should be inspected. **Severity: LOW** (diagnostic limitation).

### 4.3 Enforcement and interpretation caveats

- **No gate enforces ≈0.5.** The runner records the stats per replicate
  (`exp6_runner.py:2146-2159`, copied into each shuffled fit at `:2174-2176`) but
  never asserts, retries, or clips on them (repo-wide search: the only
  `donor_direction_fraction` consumers are recording and tests). A replicate whose
  realised fraction is 1.0 would train and be logged without complaint. For large
  pools this is a ~10^-4-or-smaller tail event (`n=80`: sd 0.040); for small pools it
  is common (§4.2). The statistic is a manipulation *diagnostic*, correctly
  computed, whose realised per-replicate values must be checked in run receipts.
  **Severity: LOW** for the expected pool sizes; the realised values for any actual
  run are **UNKNOWN** to this audit (run artifacts not inspected).
- `mean_abs_target_shift` is arithmetically correct but only a secondary proxy: with
  all margins equal it is exactly 0.0 despite a valid derangement (probe: 4 pairs,
  seed 3 ⇒ `{'donor_direction_fraction': 0.5, 'n_pool': 8,
  'mean_abs_target_shift': 0.0}`), and with direction-separated margins it collapses
  when the realised fraction is 1.0 (observed minimum shift 1.0 at `n=2` vs >50 at
  `n>=8` on the separated fixture). It evidences *scale* of mixing, never the
  derangement itself; the pair-exclusion guarantee rests on construction +
  `apply_margin_permutation` validation.
- `corr(t_perm, t_true) ≈ 0` (w1-13 §5.5 item 1) and the same-template rate (§5.5
  item 3) are **not** computed — only the three freeze-item-11 stats. Since freeze
  item 11 names only the donor-direction fraction, this is a coverage gap versus
  w1-13, not a freeze violation. **Severity: INFO.**

## 5. Cyclic fallback — sound (VERIFIED), not complete (LOW, wording overclaims)

`_cyclic_derangement` (`das_train.py:543-572`) shuffles the pool, then tries donor
rotations by shifts `1..m−1`, returning the first rotation that passes the pair/self
check for *every* recipient; otherwise it reshuffles (≤20 attempts) and finally
raises. Two distinct properties must be separated:

- **Soundness — VERIFIED.** A returned list has passed the explicit
  `all(donor[0] != recipient[0] and donor != recipient …)` check (`:564-567`) and is a
  rotation of a permutation of `slots`, hence a bijection. The fallback therefore
  *cannot* emit a pair-violating permutation; worst case it raises. Exhaustive
  enumeration over all shuffles for `n = 2,3,4` confirms every returned rotation
  satisfies pair-exclusion and bijectivity, and 300 direct calls each at
  `n = 2,3,4,5,8,20` (plus 200 each at `n = 2..8` with adversarial recipient order
  "all neg slots first") all returned valid permutations.
- **Completeness — NOT guaranteed per shuffle (counterexamples exist).** A shuffled
  pool may admit *no* good rotation. Exhaustively, the fraction of shuffles with at
  least one good shift is only 12/24 (`n=2`), 312/720 (`n=3`), 23776/40320 (`n=4`).
  Explicit bad shuffle for `n=2` (recipients `(0,neg),(0,nonneg),(1,neg),(1,nonneg)`):
  shuffled donor order `((0,neg),(1,neg),(0,nonneg),(1,nonneg))` — shifts 1, 2, 3
  give respectively a self-match at recipient 2, a same-pair match at recipient 1,
  and a same-pair match at recipient 2; no shift works, although valid derangements
  of this pool exist. With 20 independent reshuffles the failure probability is
  `(1 − p_good)^20`: **9.5e-7 (`n=2`), 1.2e-5 (`n=3`), 1.8e-8 (`n=4`)** per
  fallback invocation — and the fallback itself is reached with probability
  ≤ ~10^-51 via the main path (§3). The docstring's first line ("Guaranteed
  cyclic-derangement fallback", `:546`) and freeze item 13's "guaranteed cyclic
  derangement or fail-closed" are therefore accurate only under the reading
  "verified-correct *or* fail-closed", not "always finds a derangement when one
  exists". A complete constructive fallback exists for canonical pools (rotate donor
  pairs by one; order the two donor slots within each donor pair randomly — this
  also keeps E[fraction] = 0.5, unlike a plain slot rotation by 2, which forces
  fraction 1.0), but that is not what the code does. **Severity: LOW** — the failure
  mode is a loud `ValueError`, the trigger probability is negligible on the canonical
  path, and no corrupt permutation can result. Suggested wording fix: "verified
  cyclic-derangement fallback (≤20 reshuffles, else fail closed)".
- **Non-uniformity — VERIFIED, negligible in situ.** Conditional on success, a
  single cyclic shuffle's `S`-distribution differs slightly from uniform-over-valid
  (exact enumeration: `n=3` probs {0: .0288, 2: .4712, 4: .4712, 6: .0288} vs uniform
  {.05, .45, .45, .05}; `n=4` differs by ≤0.003 per cell; `n=2` identical). It is
  still symmetric about `m/2` (§4.1), hence unbiased for
  `donor_direction_fraction`. Given the ≤10^-51 reach probability, this bias is
  practically inert.

**Helper-only gate quirks (INFO, unreachable canonically).** (i) `_pooled_derangement`
raises at `m < 4` even when a derangement exists — blocks `1+1+1` (`m=3`, two valid
derangements) raises with the (there false) message "has no pair-exclusion
derangement" (`das_train.py:590-594`); via `permute_targets`, `m < 4 ⟺ n < 2 ⟺`
infeasible, so the message is true on every reachable path. (ii) Infeasible generic
blocks that pass the gate (e.g. `3+1`, `4+2`, majority > `m/2`) burn all
1000 + 20×(shifts) trials before raising from the fallback — correct fail-closed
outcome, wasted work. Feasible generic cases tried (`2+1+1`, `3+3`, odd `m=5`
`2+2+1`, six singletons) all returned valid permutations.

## 6. Findings summary

| # | finding | label | severity |
|---|---|---|---|
| 1 | Pair-exclusion in both directions (incl. self/twin) enforced in rejection, fallback, and application; bijection + category re-validated on application | VERIFIED | pass |
| 2 | Singleton category / empty pool fails closed for the whole call; `n>=2` always feasible; odd counts unproblematic | VERIFIED | pass |
| 3 | Cyclic fallback is sound (verified-or-raise) but incomplete per shuffle; "guaranteed" overclaims completeness; per-invocation failure ≤ ~1.2e-5, main-path reach ≤ ~10^-51; failure mode is `ValueError` | VERIFIED | LOW |
| 4 | `donor_direction_fraction` computation exact; E = 0.5 exactly (involution symmetry), but `S` is even-quantised with large small-pool variance (P(extreme)=0.5 at n=2; ±0.15 band impossible at n=3); global stat can mask per-category extremes | VERIFIED | LOW (small pools) |
| 5 | Fraction ≈0.5 is logged, never gated, by the runner; realised run values | UNKNOWN (not inspected) | LOW for large pools |
| 6 | `mean_abs_target_shift` arithmetic exact; interpretive proxy only (0.0 possible under a valid derangement); `corr(t_perm,t_true)` not recorded (w1-13 §5.5 vs freeze item 11) | VERIFIED / gap noted | INFO |
| 7 | Generic-helper `m<4` gate spuriously rejects feasible `1+1+1`; unreachable via `permute_targets` | VERIFIED | INFO |

**Recommended (non-blocking) actions:** (a) soften the "guaranteed" wording at
`das_train.py:546` to state verified-or-fail-closed; (b) record/assert the realised
`donor_direction_fraction` per replicate in run receipts (and per category when any
category has < ~10 pairs), rather than relying on the asymptotic ≈0.5 expectation;
(c) optionally replace the shuffled-rotation fallback with the complete
pair-rotation-plus-random-within-pair-order construction, retaining the verification
check. No change to the derangement logic itself is required for correctness on the
canonical path.

## 7. Methods / reproducibility

All numbers above were produced by executing Python against the inspected revision:
(1) bitmask-DP exact enumeration of valid permutations and `S`-distributions for
`n = 1..6`, cross-checked against `itertools.permutations` for `n <= 4`;
(2) exhaustive enumeration of all shuffles × shifts for the cyclic fallback at
`n = 2,3,4`, including the first-good-shift output distribution;
(3) Monte-Carlo audits of the real `permute_targets`/`_cyclic_derangement`/
`_pooled_derangement` with independent invariant re-checks in §2/§4 (trial counts
and seeds as tabulated; fixtures built as `CapturedPair` with direction-separated
margins `-100+i / +100+i` unless stated); (4) adversarial generic block pools and
recipient orderings in §5. Existing tests corroborate but do not cover the
small-pool statistics: the ≈0.5 assertion is a single fixed seed at 20 pairs/category
(`tests/test_das_train.py:361-377`, tolerance ±0.15, which §4.2 shows is unattainable
at `n=3`), the cyclic test is one seed each at `n = 2,3,5` (`:380-397`), and the
general derangement test checks stats only by range (`:355-358`).
