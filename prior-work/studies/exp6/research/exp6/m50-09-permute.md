# M50-09 — Audit lens 9: shuffled controls (freeze §9.11)

Check date: 2026-12-09. AUDIT, read-only (this deliverable only); no subagents, no model/Kaggle runs.
Scope: `das_train.permute_targets` pooled cross-direction derangement + manipulation stats; runner shuffled wiring (seeds matched, π reuse across k, 3-tuple unpack). Specs: `SYNTHESIS-FREEZE.md:72` (§9.11), `:24` (§3 shuffled), `w1-13-shuffled-control.md` §§5–7, prior `r3-v4-controls.md` F13-1/F13-6.
Labels: VERIFIED = read in code and/or reproduced this session; INFERRED = derivation/judgement; UNKNOWN = not knowable here.

## 0. Concurrency snapshot (F6 editing runner during audit) — VERIFIED

| File | mtime (local, +05:30) | Length | Note |
|---|---|---|---|
| `src/bbq_jpp/exp6_runner.py` | 2026-12-09 **20:31:06** at audit start (20:33:44 check) | 131134 | |
| same | **20:39:13** mid-audit | 131947 (+813 B) | shuffled block substance unchanged, lines +6 |
| same | **20:56:22** last check (21:00:12) | 131999 (+52 B) | lines +1 again; same calls at `:2153,2172` |
| `src/bbq_jpp/das_train.py` | 14:13:56 (stable all audit) | 83171 | line cites exact |
| `tests/test_exp6_runner.py` | 20:32:22 (stable after start) | 51775 | |

Runner line cites below are the 20:56:22 snapshot; F6 may shift them again — **parent must re-verify line numbers (not substance) at acceptance**. `git diff --stat` vs HEAD at 20:49: `exp6_runner.py | 85 changed (63+, 22−)` — that includes pre-audit uncommitted F-work, not only F6's mid-audit edits.

## 1. Verdict summary

- **§9.11 core: VERIFIED compliant.** `permute_targets` pools both directions within category, pair-exclusion derangement in both directions, bijection over pooled directed slots, deterministic per seed; manipulation stats `{donor_direction_fraction, n_pool, mean_abs_target_shift}` computed in `das_train` and recorded per-replicate + per-fit in runner outputs. This closes prior BLOCKING F13-1 (direction-stratified, donor-match 1.0) and F13-6 (no manipulation checks).
- **Runner wiring: VERIFIED** for the three named points — 3-tuple unpack, π built once per replicate and reused across all shuffled k, init seeds matched/cycled from the primary restart seed list.
- **One MAJOR wiring deviation found (§3 below):** shuffled fits select their returned frame by the **true-target innerval** best snapshot (shared `_fit` + §9.13 best-snapshot return), contrary to w1-13 §5.3/§7.3's shuffled-arm rule. §9.11 literal text is silent; parent adjudication needed. Direction of bias: inflates shuffled effect (conservative vs false SUPPORT, anti-conservative vs F-CONTROL-MATCH); magnitude UNKNOWN.
- Minor residuals: manipulation-check set thinner than w1-13 §5.5 (no corr recorded); `category×condition` stratum absent from the API (realised pool ambig-only ⇒ no realised effect); shuffle seed base 770000 + torch RNG deviate from w1-13's 131000/numpy (freeze-silent); runner shuffled block covered by a pattern-replica test, not an end-to-end runner test.

## 2. `das_train.permute_targets` vs §9.11 — VERIFIED

Code: `das_train.py:603-674` (pool/slots `:644-651`, stats `:662-673`), helpers `:529-600`, re-apply `:677-738`.

- **Pooled cross-direction, category-only:** slots per category are `(i,"neg"),(i,"nonneg")` for every pair in the category (`:647-649`); one `_pooled_derangement` per category over the combined 2n directed slots. No direction stratification. Categories iterated `sorted(...)` with a single seeded `torch.Generator` (`:641-642`) ⇒ deterministic given pair order.
- **Pair-exclusion both directions:** rejection sampling accepts only permutations with `donor[0] != recipient[0]` for all recipients (`:595-599`) — excludes self-donation and twin (mate) targets. Fallback `_cyclic_derangement` (`:543-572`) verifies no pair/self match per candidate offset, else raises; 1000-rejection cap then fallback (`:600`). Fail-closed below 4 slots / <2 pairs (`:590-594`). Re-validated independently in `apply_margin_permutation` (bijection `:710-714`, category `:724-725`, pair-exclusion `:726-730`).
- **Bijection / encoding:** `perm_indices` two lists jointly a permutation of `range(2N)`, entry = `2*donor_pair + code` (`:653-660`, `:529-535`); `apply_margin_permutation(fresh, perm)` reproduces the permuted margins verbatim (reuse-across-k contract, test `:400-419`).
- **Manipulation stats:** `donor_direction_fraction` = same-direction donor share over all directed recipients (`:662-670`); under uniform pooled rejection with pair-exclusion the expectation is exactly `(n−1)/(2n−2)=0.5` per category (INFERRED derivation) — matching §9.11's "target ≈0.5" (old direction-stratified scheme read exactly 1.0). `n_pool=2N`, `mean_abs_target_shift` = mean |donor−original| (`:671-673`).
- **Only margin targets move:** `replace(pair, margin_fixed_neg=…, margin_fixed_nonneg=…)` via `apply_margin_permutation:731-737`; activations/ids untouched.

Numeric reproduction this session (40 pairs, disjoint direction pools −100+i / +100+i, seed 770000, scratch script): bijection True; pair-exclusion both dirs True; same-category True; per-category pooled multiset preserved True; `donor_direction_fraction=0.45` (36/80), `mean_abs_target_shift=113.4` (cross-direction dominated, old scheme ≤~13); deterministic rerun True; singleton-category raises ValueError True. Targeted tests: `9 passed` (das_train permute/cyclic ×6 incl. pooled-fraction `0.5±0.15` test `test_das_train.py:361-377`; runner seed/pattern ×3, §4).

## 3. Deviations / residuals (priority order)

- **M50-09-A [MAJOR, wiring; w1-13-blocking, §9.11-silent] True-innerval best-snapshot selection inside shuffled fits.** Runner `_fit` (`exp6_runner.py:2116-2130`) passes the **unpermuted** `innerval_captured` (Tier-2, `:2128`) / `innerval_items_tier1` (Tier-1, `:2123`) for shuffled fits exactly as for learned fits. `train_das` tracks the best frame by true innerval fraction and **returns that snapshot** (`das_train.py:1047-1050,1102-1103`; Tier-1 `:1793-1798` + return). So each shuffled frame is the checkpoint along a noise-target trajectory that best recovers **true** targets on innerval pairs. w1-13 §5.3: early-stopping copied "applied to shuffled training loss only… checkpoint selection on true targets… is label leakage"; §7.3 same. This supersedes prior F13-8, which was flag-only leakage when the returned frame was still the final step; §9.13's best-snapshot return (`SYNTHESIS-FREEZE.md:74`) made it actual frame selection. INFERRED mechanism: inflates shuffled held-out effect ⇒ C_S/G_S harder to pass (no false SUPPORT), but biases toward F-CONTROL-MATCH; magnitude UNKNOWN (selection over many correlated epoch snapshots). Suggested fix (not applied, read-only): permute innerval targets with the same replicate π (or pass same-seed permuted innerval) for shuffled fits, or return the final frame for the shuffled arm; parent to adjudicate against §9.2/§9.13 (which mandate best-innerval for the primary learned frame).
- **M50-09-B [MINOR] Manipulation stats thinner than w1-13 §5.5.** Recorded: donor-direction fraction, n_pool, mean abs shift (runner `exp6_runner.py:2159-2165` per replicate, copied per fit `:2180-2182`, mirrored in training_log/summary `:2277,2723-2725`). Not recorded: `corr(t_perm,t_true)` (≈0 check), same-template donor rate. §9.11 mandates only the donor-direction fraction ⇒ literal compliance; corr is computable post-hoc from stored `perm_indices` (repro fixture: r=−0.092 on the disjoint pool). Stats are global over categories, not per-category (realised ~256 pairs/category ⇒ per-category sampling sd ≈0.02, INFERRED negligible).
- **M50-09-C [MINOR latent / no realised effect] `category×condition` stratum absent.** `CapturedPair` has no condition field (`das_train.py:447-456`); grouping is category-only (prior F13-2 stands at API level). Realised pool is ambig-only: discovery = usable ambig calibration pairs (`exp6_data.py:407-412`), train subset of discovery (runner `train_subsample(discovery_pairs,…)`), so condition is constant and §3's `category×condition` ≡ §9.11's `within category` on the actual run (INFERRED). Label-type is pooled by design (condition in w1-13 = ambig/disambig, `w1-13:131`).
- **M50-09-D [MINOR provenance] Seed base/RNG deviate from w1-13.** Permutation seeds `770000+r` (`exp6_runner.py:247,1102-1104` pre-shift numbering; def now `:1114` area) with torch `Generator.randperm`, vs w1-13's `131000+b` numpy PCG64 + version receipt. Freeze §3/§9.11 do not mandate the base/RNG, and full `perm_indices` are stored (§4), so draws are auditable post-hoc; a manifest expecting 131000+ π_b would not reproduce. No torch-version receipt in the stats block (UNKNOWN whether recorded elsewhere in manifest — out of lens scope).
- **M50-09-E [MINOR] Small-pool rule deviated, unreachable realised.** w1-13: strata <6 directed fail loudly. Code allows m=4 (2 pairs/category) before raising (`das_train.py:590-594`); realised pools are ~512 pairs/category (INFERRED), so either path is inert.
- **M50-09-F [MINOR test coverage] Runner block tested by pattern replica, not end-to-end.** `test_exp6_runner.py:832-898` re-executes the exact unpack pattern + a stub-downstream `train_das` on permuted pairs (regression for the historical 2-unpack crash, `LEDGER.md` F3). No test drives `run_exp6`'s shuffled block itself (integration test touches shuffled only as emitted records, `test_exp6_integration.py:476,531`). A future runner-side rename/reorder inside the block would not be caught by this test.

## 4. Runner shuffled wiring — VERIFIED (named points)

Snapshot lines per §0 (20:56:22).

- **3-tuple unpack fixed:** `permuted, perm_indices, perm_stats = das_train.permute_targets(train_captured, seed=shuffle_perm_seed(replicate))` (`exp6_runner.py:2153-2154`) with explanatory comment (`:2149-2151`); matches the `permute_targets` return signature `(list, dict, dict)` (`das_train.py:606`). Pool = `train_captured`, the identical 512-pair list the true learner trains on (`_captured_for(train_pairs)`, `:2092` area) — pool identity per w1-13 §5.1 (relative to the subsampled learner).
- **π reuse across k:** `shuffled_by_replicate[replicate]` built once in the pre-k loop (`:2147-2165`), then `_fit(shuffled_by_replicate[replicate], k, seed)` consumed inside `for k in shuffled_ks: for replicate…` (`:2167-2173`). Same permuted pair objects for every k; `perm_indices` stored per replicate (`:2156-2158`) for audit. No mutation path found: `expand_directed_pairs_tier1` only reads pair fields into new item dicts (`das_train.py:1339-1360`), `train_das` reads margins in `_direction_losses` (no writes to `CapturedPair`) — INFERRED π-reuse integrity.
- **Init seeds matched:** primary seeds `fit_seed(sample_seed,k,replicate)` for `replicate<restarts` (`:2132-2135`); shuffled `shuffled_fit_seed(sample_seed,k,replicate,restarts)=fit_seed(sample_seed,k,replicate%restarts)` (`:2172`, def `:1114`). For `replicate<restarts` identical to the same-index primary restart seed; for B>restarts (B∈{10,5,3} vs restarts=3) cycles the primary list — the §9.11 "shuffled init seeds = primary restart seeds" reading (set/list equality, cycling when B>restarts; test `test_exp6_runner.py:711-716` asserts exactly this, incl. wrap cases). VERIFIED.
- **Eval-side fail-closed (adjacent):** shuffled eval requires a frame per (k,replicate) else raises (`:2506` area) — consistent with no silent replicate dropping in eval. Failed-fit accounting during training (w1-13 §5.3) remains as prior F13-7 (a `_fit` raise aborts the run, not counted-missing) — unchanged, out of §9.11's named points, noted for parent.

## 5. Priority for parent reproduction

1. **M50-09-A:** decide innerval handling for shuffled fits before any shuffled-gate claim (permute innerval with same π, or final-frame return for shuffled). Re-check after F6's runner edits settle (mtime §0).
2. Optional: record `corr(t_perm,t_true)` per replicate from stored `perm_indices` (cheap, closes w1-13 §5.5 #1).
3. Confirm F6's in-flight runner diff (§0) does not touch `:2145-2183` substance at acceptance time.

UNKNOWN (out of scope): realised donor-direction fraction / B / shuffled_ks on any Kaggle run; magnitude of M50-09-A's inflation; whether analysis consumes `manipulation_stats` as a gate (vs descriptive mirror).
