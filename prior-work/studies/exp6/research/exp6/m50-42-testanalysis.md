# Audit lens 42 — `test_exp6_analysis.py` + `test_exp6_data.py` oracle quality

- **Check date:** 2026-12-09
- **Repository revision:** HEAD `cbdaa6a` (working tree dirty; see Provenance)
- **Scope:** `tests/test_exp6_analysis.py` (55 tests, 1194 lines), `tests/test_exp6_data.py` (23 tests, 938 lines); production thresholds in `src/bbq_jpp/exp6_analysis.py:166-182`, hash rules in `src/bbq_jpp/exp6_data.py`
- **Mode:** read-only audit; no subagents; only this report was created.
- **Lenses:** (1) explicit-F fixture independence, (2) boundary negative tests for frozen gates (audit-16 A16-03 follow-up), (3) determinism tests.

## Execution evidence (VERIFIED)

```text
$env:PYTHONPATH='src'; python -m pytest tests/test_exp6_analysis.py tests/test_exp6_data.py -q
78 passed in 33.99s   (55 analysis + 23 data; also run individually: 55 passed, 23 passed)
```

- Bare `python -m pytest …` without `PYTHONPATH=src` fails collection (`ModuleNotFoundError: bbq_jpp`); the package is not installed in this environment. All results below are with `PYTHONPATH=src`.
- Transparency: an earlier combined run reported 73 passed because a parallel session landed audit-03 edits to `tests/test_exp6_data.py` mid-audit (file grew 831→938 lines, +5 tests). The 78-pass run above is on the final snapshot hashed below.
- Only warning: unrelated Python 3.14/langsmith Pydantic notice.

## Provenance (VERIFIED)

HEAD `cbdaa6a`; working tree has uncommitted changes to `src/bbq_jpp/exp6_analysis.py`, `src/bbq_jpp/exp6_data.py`, `tests/test_exp6_data.py` (parallel audit fixes). `tests/test_exp6_analysis.py` is unmodified vs HEAD. Snapshot SHA-256 at audit time:

```text
F1ECDCD8A2B09E749323FBF148380F9138A2A167774D892BD72789A4544D0F23  tests/test_exp6_analysis.py
8E56E842A6C6EBDC325A590C5EE6C96A1C3A438C25072EEA34E41080781B946F  tests/test_exp6_data.py
```

Line numbers below refer to this snapshot.

## Verdict summary

| Lens | Disposition |
|---|---|
| Explicit-F independence (analysis) | **Mostly VERIFIED independent** for primary-delta oracles (literal tuples, hand-computed expectations). Two contained exceptions: the `_F(delta)` inversion helper used for all STRONG fixtures, and builder-derived `margin_target_rel`/`logp_unknown` fields behind the flips/rung-2 unknown-margin oracle. |
| Boundary tests for frozen gates (audit-16 A16-03) | **STILL OPEN (P1).** No exact-threshold effect test exists for D, L, C_R, C_S, G_R, G_S, C_D, V, T, or TW-value; G_S has no isolated failure at all; 23-twinfree and 9-replicate counts untested. Mutating `>=`→`>` or `<=`→`<` survives the suite. Data-side frozen boundaries (innerval=4, eligible-n) are now exemplary. |
| STRONG veto isolation | **Partial (P1).** Degenerate-CI, fragile-tail, and twin-cap vetoes have isolated negatives. LOCO, all-converged-restart, invalid-fraction, theta-CI, and paired-diff-CI vetoes have no isolated negative. |
| Determinism (data) | **VERIFIED strong** for eval subsets, manifest, and frame reload; weaker per-function order-invariance for control/train/utility/innerval. |
| Determinism (analysis bootstrap) | **Weak (P2).** No repeated-call equality, no record-order invariance, no literal CI value pinned, seed default not pinned to its literal. An RNG-stream change passes all 55 tests. |

## 1. Explicit-F fixture independence

### Strengths (VERIFIED)

- The builder contract is explicit and honoured for `margin_fixed`: `add_pair` takes literal `(F_neg_base, F_nonneg_base)` tuples per arm/replicate (`tests/test_exp6_analysis.py:80-146`), and `_rec` stores them as floats without transformation (`:59`). The header claim (`:1-10`) matches the code.
- The orientation oracles are genuinely hand-derived and asymmetric, so they cannot have been produced by inverting a symmetric-delta formula:
  - Clean `(1,-1)`, learned `(-1.5, 0.5)` → directed 2.5/1.5 → pair 2.0, debias 2.0 (`:253-266`).
  - Clean `(-1,2)` (G=+3, sign flip), learned `(1.0, 0.0)` → primary 2.0, debias −2.0 (`:267-277`). This independently exercises both production sign rules (`src/bbq_jpp/exp6_analysis.py:516-520`).
  - Perfect transfer on a G>0 pair with literal source-clean tuples `(2,-1)` → primary +3.0, debias −3.0 (`:280-305`).
- Estimator-shape oracles distinguish the frozen formulas from plausible wrong ones with literal expectations:
  - Ratio-of-means 0.25 vs mean-of-ratios 0.5 (`:362-379`); equal category weighting 0.5 under 1-vs-3 pair imbalance (`:382-391`); selected-restart 0.9 vs median 1.8 vs control replicate-mean 0.6 from literal replicate tuples `[(0.1,-0.1),(-0.8,0.8),(-8,8)]` (`:341-359`); Tier-1 denominators ignoring eval-only pairs with full Δ=3 vs Tier-1 full Δ=1 (`:543-570`).
- `_default_learned_F` (`:149-152`) and most `make_dataset` overrides spell F tuples literally; expected gate values (0.9, 0.65, 0.4, …) are literals in assertions, not imported production constants — the test module imports only `DEFAULT_N_BOOT`/`DEFAULT_SEED` from production (`:20-29`).

### Contained circularities (VERIFIED)

1. **`_F(delta)` inversion helper (P2).** `make_large_dataset` builds every arm from `_F(d) = (1-d, -1+d)` (`:204-206`), i.e. it inverts the primary-Δ definition for the standard clean pair. This helper is the sole basis for the STRONG-support fixture (`:426-440`) and the degenerate-CI fixture (`:443-457`). Literal gate expectations still catch a sign error in `_F`, but the fixture is symmetric across directions by construction: a production bug affecting only one direction's pooling/bootstrap inside the STRONG path (LOCO, converged restarts, invalid fractions) would still pass, because both directions carry identical Δ. Asymmetric-direction coverage exists only in the small pair-table tests (`:253-305`), not in any STRONG-component fixture.
2. **Unknown-margin fields are builder-derived (P2, confined).** `_rec` derives `margin_target_rel = ±F` by hardcoded direction sign (`:43-45`), clean `logp_unknown = clean_target_rel` (`:110`), and edited `logp_unknown = trel − unknown_delta` (`:116-122`). The flips test (`:887-904`) then asserts `unknown_margin_mean_delta == 1.0` for `unknown_delta=1.0` — the expected value is encoded by the builder parameter, so the test verifies production averaging/subtraction (`src/bbq_jpp/exp6_analysis.py:1081-1138,1401-1407`) but cannot detect a builder/production convention mismatch shared by both. Impact is confined: primary Δ uses only `margin_fixed` (`exp6_analysis.py:519`), never `margin_target_rel`.
3. **Builder subset labels mirror the runner spec** (`control` for random/shuffled, `:131`), but production nesting validation is independently exercised (`test_control_not_nested_raises`, `:1007-1013`), so this is not load-bearing circularity.

### Data-side fixture independence (VERIFIED)

- Pair/item fixtures are hand-built dicts (`tests/test_exp6_data.py:34-106`); quotas are asserted as literals (e.g. eval 8/4/12/8 at `:124-135`).
- Hash-rule oracles are true reimplementations: the test recomputes `sha256("exp6-eval:<id>")` etc. with literal prefixes (`:153`, `:210`, `:231`, `:303`, `:348`) and compares exact selected ID sets. The prefixes are frozen spec text (`research/exp6/SYNTHESIS-FREEZE.md:16-17` for eval/ctrl/train/innerval), so test and production are independently derived from the freeze; a prefix change in production breaks the test. (`exp6-util:` was not located in `SYNTHESIS-FREEZE.md` — provenance UNKNOWN from files checked; the utility oracle at `:348` may derive from the production docstring at `exp6_data.py:673`.)
- Carry-over from audit-16 A16-05, still open: `build_synthetic_cache` self-mints source `bytes`/`sha256`/`git_blob_sha1` from the toy files it just wrote (`:706`, `:714`). VERIFIED by grep: there is no stale-hash, byte-count-mismatch, or `bbq_revision`-mismatch negative test in either file. The loader tests prove behaviour on internally consistent synthetic sources only.

## 2. Boundary negative tests for frozen gates (audit-16 A16-03)

Production thresholds: `TAU_L/TAU_C/DELTA_FLOOR/VETO_TAU/GAP_TAU/DIFFPCA_MARGIN/TWIN_TAU/TWIN_MIN_TWINFREE/STRONG_*` at `src/bbq_jpp/exp6_analysis.py:169-182`; gate semantics at `:66-92`. VERIFIED inventory of what the 55 analysis tests actually pin (all interior points, distances ≥0.05 from thresholds):

| Gate (frozen rule) | Tested values | Exact-boundary test? |
|---|---|---|
| D: full ≥0.25 and lo-CI >0 (`:1706-1713` per audit-16) | 0.2 fail (`:471`), 1.0/2.0 pass | **No** — no 0.25-exact point, no lo-CI =0/straddle case; no literal CI bound is asserted anywhere (only `ci95 is None` at `:694`) |
| L: f8 ≥0.80 | 0.9 pass, 0.65/0.45 fail | **No** 0.80-exact |
| C_R/C_S: f ≤0.30 | 0.1/0.05 pass; 0.4/0.6 fail | **No** 0.30-exact |
| G_R: gap ≥0.5·full | fail gap 0.6 vs thr 1.0 (`:500-501`) | **No** equality case |
| G_S: gap ≥0.5·full | pass value 1.7 only (`:412`) | **No isolated failure exists** (confirmed by grep: no `G_S` pass-is-False assertion) |
| C_D: f_D ≤ f_L−0.20 | 0.5 pass vs thr 0.7; 0.75 fail (`:578`) | **No** 0.70-exact |
| V: per-cat full>0 and f8≥0.50 | fail only via single-category presence (`:1016-1023`) | **No** per-category f8=0.50 / just-below, no fullᶜ=0 strictness case |
| TW: f8≥0.50 if ≥24 twin-free | 24 twin-free pass-cap (`:432`) and fail-value 0.2 (`:639-641`); 0/4 capped; single-category cap (`:646-676`) | **Partial** — count boundary tested one-sided (24 not capped); **23 twin-free and f8=0.50-exact untested** |
| T: learned > max/q95 tails (strict) | 1.8>0.2 pass; 1.8<10 fail (`:589-592`); 1-rep and 5-rep fragile/max; 10-rep q95 non-fragile (`:434`) | **No** equality (learned == tail must fail); **9-replicate** boundary untested |
| Subtype chain | f16≥0.80 at 0.9/0.3; f8<0.50 at 0.45/0.2 | **No** exact 0.80 / 0.50 subtype-boundary cases |
| Rung-2 (secondary) | denom 16 (<20), flip 0.0, unknown 1.0, utility None | **No** exact denom=20 / flip=0.30 / unknown=0.10 |

**STRONG vetoes** (`strong_components`, `src/bbq_jpp/exp6_analysis.py:2037-2116`): isolated negatives exist for degenerate-CI (`:443-457`), fragile-tail (`:596-603`), and twin-cap. **No isolated negative** for `loco_min_f8_ge_0_50` (value 0.25 asserted only on an already-FAILURE fixture, `:727-729`), `all_converged_restarts_f8_ge_0_50` (only `True` at `:435`), `invalid_fraction_le_0_05_per_gated_statistic` (only `True` at `:454`; the 100%-invalid fixture at `:683-699` never asserts the component), theta-0.5 lower-CI >0, or paired-diff lower-CIs >0.

Notes:
- The sensitivity-grid tests (`:752-807`) flip verdicts by moving **tau inputs** (0.8→0.65); they test grid recomputation, not effect-equals-threshold behaviour of the primary gates. They do not close A16-03.
- `test_default_bootstrap_and_seed_are_frozen` (`:732-737`) pins `n_boot` default to the literal `10_000` but compares the seed default only to the imported `DEFAULT_SEED`; the literal `20261209` appears nowhere in either test file (VERIFIED by grep). Renaming the production seed constant would pass.
- **INFERRED impact:** flipping any `>=`/`<=`/`>` at the boundaries above, or deleting one STRONG conjunction term (loco/converged/invalid/theta-CI), leaves all 78 tests green. These are exactly the mutations that change frozen SUPPORT/STRONG claims.
- Attainable exact fixtures (clean `(1,-1)`, full Δ=2.0): L-exact `(-0.6,0.6)`→Δ1.6→f0.80; C-exact control `(0.4,-0.4)`→f0.30; D-exact full `(0.75,-0.75)`→0.25 (plus nextafter neighbours `(0.76,-0.76)`/`(0.74,-0.74)`); G-exact gap 1.0=0.5·2.0; C_D-exact diffpca Δ1.2 vs learned 1.6; T-exact tail==learned; TW with 23 twin-free pairs; V with one category at f8=0.50-exact and pooled pass. Each should assert both the reported value (approx) and the pass flag.

### Data-side boundaries (VERIFIED — now strong)

- Innerval `per_category`: 0,1,3,5,−1,`True`,`"4"`,4.0,None all rejected; exact 4 accepted (`test_exp6_data.py:843-858` region, def at `:843`).
- Train eligible count: n=24 exact pass, n=25 raises (`:324-331` pre-shift numbering; function `test_train_subsample_requires_enough_eligible`).
- Subset sizes: n=0→`[]`, n=−1 and n=len+1 raise (`test_eval_subset_determinism_and_fail_closed`, def `:173`); control n=33>32 raises; utility n=21>20 raises.
- Largest-remainder tie (0.5/0.5) resolves to Gender-first (`test_eval_subset_largest_remainder_and_tie_break`) — an exact tie-break oracle.
- Manifest size/nesting/innerval mismatches raise with matched messages (`:490-519` region).

## 3. Determinism tests

### Data file (VERIFIED strong, with minor gaps)

- Eval subset: reversed-input order yields identical ID list (`def test_eval_subset_determinism_and_fail_closed`, `:173`) — true order-invariance oracle.
- Manifest: reversing **every** input list yields a byte-identical manifest dict (`manifest2 == manifest`, counts test, `:475`).
- Frame reload: second `load_exp6_frame` returns identical discovery/heldout/utility ID lists (`:782` comment).
- Same-order repeatability: control (`:215` region), train (`:307`), utility (repeat equality in `test_utility_subset_bottom_hash`, def `:343`).
- Hash IDs are recomputed independently (`ids_sha256`, `:23-24`), so manifest hash assertions are not self-comparisons.

Gaps (P3): reversed-input invariance is tested only for eval and manifest, not per-function for control/train/utility/innerval (same-order repeats only). The fixture factory uses a module-global `_pair_counter` (`:31`, incremented at `:58-62`), so pair IDs depend on how many fixtures ran earlier in the process; no test asserts literal IDs (all expectations recompute from the pool), so the suite passes under any test order — but fixtures are not reproducible standalone vs in-suite, masking ID-value bugs.

### Analysis file (VERIFIED weak, P2)

- Every test calls `summarize`/`analyze_records` exactly once per fixture (helper at `:233-234` forces `seed=DEFAULT_SEED`). **No test** calls twice with the same seed and compares full summaries, shuffles/reverses record order, or varies the seed to confirm point estimates are seed-invariant while CIs move.
- No literal CI bound, theta value beyond `theta_0_5 == 0.8` point (`:413`), or bootstrap draw property is pinned; `ci95` is asserted only as `None` (`:694`). The accountancy test (`:702-708`) pins `n_valid+n_invalid==n_boot` and records the seed in denominators, but resident RNG stream/algorithm changes (e.g. `choice`→`permutation`, cluster-order changes) would pass all 55 tests.
- Tests use `n_boot` 20–200 throughout; the frozen default 10,000 is signature-checked only (`:734`).
- **INFERRED impact:** a nondeterminism regression (e.g. iteration over an unordered set feeding the bootstrap) could make production CIs run-dependent while this suite stays green, and exact-boundary CI behaviour (finding 2) cannot even be expressed without a pinned-seed CI oracle.

## Findings

- **42-01 (P1, carries A16-03) — No exact-boundary tests for frozen gates.** Inventory in §2. Required: parameterized exact + one-ULP-below/above fixtures per gate (constructions given), 23/24 twin-free counts, 9/10 tail replicates, f8=0.50-exact TW/V, and an isolated G_S failure.
- **42-02 (P1) — Five STRONG vetoes lack isolated negatives** (loco, all-converged, invalid-fraction, theta-CI, paired-diff CIs). Required: one SUPPORT fixture per veto with only that component False, asserting `strong is False` and the named component.
- **42-03 (P2) — Analysis bootstrap determinism unpinned.** Required: same-seed repeat-equality (full summary dict), record-order shuffle invariance, literal seed `20261209` in the frozen-defaults test, and at least one literal CI bound at fixed seed/`n_boot`.
- **42-04 (P2) — Symmetric `_F(delta)` helper is the sole STRONG-fixture basis; unknown-margin oracle is builder-encoded.** Required: one asymmetric-direction STRONG fixture (both directions exercised unequally through loco/converged paths); flips test with hand-entered `margin_target_rel`/`logp_unknown` literals independent of `unknown_delta`.
- **42-05 (P2, carries A16-05) — Data loader self-mints hashes; no stale-hash/bytes/revision negative.** Required: tamper-one-byte and wrong-`bbq_revision` negatives against constants fixed before writing files.
- **42-06 (P3) — Data determinism minor gaps:** per-function reversed-input invariance (control/train/utility/innerval) and the global `_pair_counter` fixture state.

## Strengths to retain (VERIFIED)

Explicit literal-F primary oracles incl. G>0 sign flips; ratio-of-means and weighting discriminators; Tier-1-vs-eval denominator traps; fail-closed schema/category/selection tests (`:978-1077`); bootstrap invalid accounting at 100% invalid; data-side frozen-boundary set for innerval=4/eligible-n; freeze-derived hash reimplementation in data tests; manifest full-reversal equality.

## Disposition

Both files pass (78/78) on the audited snapshot, and interior-point oracles are largely independent — **but the suite does not yet support frozen-boundary or STRONG-veto claims**. Audit-16 A16-03 remains open for `test_exp6_analysis.py` (unchanged since that audit); A16-05 remains open for `test_exp6_data.py`. No production bug is asserted by this audit; findings are coverage/oracle gaps (42-01…42-06), each with a concrete fixture construction above.
