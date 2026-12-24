# RV6-F2b — Re-review: F2b fixes vs rv2-f2-rereview residuals

Check date: 2026-12-09. Reviewer: F2b re-review lens (read-only; no subagents; no source/test edits).
Repository HEAD: `7caa069da26d17dde109444a8823dc4e66fb9faf` (source/tests untracked, as in rv2).
Files reviewed: `src/bbq_jpp/exp6_analysis.py` (2884 lines), `tests/test_exp6_analysis.py` (1194 lines),
`research/exp6/rv2-f2-rereview.md` (the residual baseline).

Evidence: **VERIFIED** = inspected at file:line and/or executed (tests/probes below);
**INFERRED** = consequence of cited code; **UNKNOWN** = not assessed here.
Scope is the five F2b parts only: category validation, degenerate STRONG block,
TW both-categories, Holm-conservative rank-4, sensitivity subtype helper.

## Test run (VERIFIED)

```
$env:PYTHONPATH='src'; python -m pytest tests/test_exp6_analysis.py -q -p no:cacheprovider
→ 55 passed in 7.66s (one third-party Pydantic/Python 3.14 warning; exit 0 on rerun)
```

(rv2 baseline was 50 passed; +5 tests cover the F2b items below.)

Own probes (VERIFIED, `analyze_records`/`validate_records` on synthetic records reusing the
test builder's explicit-F fixtures; probe script retained outside the repo):
CatA/CatB remap → raise; lowercase/short aliases → raise; homogeneous constant-effect
large fixture (n_boot=100) → SUPPORT with `strong=False`; heterogeneous large fixture
→ SUPPORT-STRONG (contrast); 24 Gender-only twin-free + all-Race-twin → `twin_capped`;
rank-4 pooled-pass/Race-fail fixture → claim `False`; large-k fixture → all 27 sensitivity
cells carry the primary subtype.

## Per-item verdicts

| # | F2b item (rv2 residual) | Verdict |
|---|---|---|
| 1 | Category validation (rv2 §9.4 generic leniency, P14) | **CLOSED** |
| 2 | Degenerate STRONG block (rv2 §9.8/§9.9 sub-item, P9; r3-r6 B1 sub-item) | **CLOSED (as amended: STRONG-only)** |
| 3 | TW both-categories (rv2 §9.7 residual, P12) | **CLOSED** |
| 4 | Holm-conservative rank-4 (rv2 Tier-2 PARTIAL) | **PARTIAL** (intersection CLOSED-as-amended; literal Holm OPEN-by-design; T4-fragile OPEN minor) |
| 5 | Sensitivity subtype helper (rv2 r3-c2 m1 OPEN; m5 coverage PARTIAL) | **CLOSED** |

### 1. Category validation — CLOSED

- `_REQUIRED_CATS = ("Gender_identity", "Race_ethnicity")` (`exp6_analysis.py:183`);
  `_validate_one` raises `Exp6AnalysisError` on any other category (`:252-255`, exact string
  match — no case-folding or stripping). This runs on every entry point:
  `validate_records` (`:314`), `load_records` (`:379-380`), `build_pair_table` (`:693`),
  `summarize_records` via validation first (`:1618`).
- `_both_categories_present` is now also strict: both official names must be present
  (`:725-732`); rv2's "any two distinct strings" leniency (`rv2:59-61`) is gone. Docstring
  states the restriction (`:62-66`, `:301-304`).
- Probes: CatA/CatB remap → `Exp6AnalysisError: field 'category' must be one of
  ('Gender_identity', 'Race_ethnicity'), got 'CatA'` (both `validate_records` and
  `analyze_records`). Aliases `gender_identity`, `Gender`, `race_ethnicity`, `Race`,
  `␣gender_identity`, `GENDER_IDENTITY` → all raise. Test `tests:1026-1043`
  (`test_generic_categories_raise_at_validation`, incl. the `Gender` short alias).
- Distinction preserved correctly: a *single official* category still validates at schema
  level but fails closed at the gates (`test_single_category_fails_closed_untestable`,
  `tests:1016-1023`; rv2 P1). Generic pairs can no longer reach pooling at all. **VERIFIED.**

### 2. Degenerate STRONG block — CLOSED (as amended: STRONG-only)

- Degeneracy is defined at bootstrap construction (`high == low`, `:922`) and now *gates*:
  `no_degenerate_gated_ci` requires `n_boot > 0` and every one of the 9 gated entries
  (full, f_L8, θ₀.₈, θ₀.₅, f_R8, f_S8, f_D8, diff_LR, diff_LS — `:2033-2036`) to be
  non-degenerate (`:2048-2052`); it is a conjunct of `strong_components["all"]`
  (`:2104-2116`, key at `:2109`) alongside the pre-existing invalid-fraction ≤5% check.
  Degenerate statistics are named in `degenerate_gated_statistics` (`:2053-2064,2092`).
  Docstring amended to state a degenerate gated CI "caps the verdict at SUPPORT" (`:79-84`).
- Probe (constant-effect fixture, `make_large_dataset(homogeneous=True)`, n_boot=100):
  D CI **[2.0, 2.0] degenerate=True → verdict SUPPORT, detail `SUPPORT (point-gate,
  preliminary)`, `strong=False`**, all 9 gated statistics listed degenerate, while
  invalid-fraction, no-fragile-tail, twin-not-capped, LOCO (0.9) and θ₀.₅ components are
  all True — the degenerate block is the sole STRONG blocker. Contrast heterogeneous
  large fixture → `SUPPORT-STRONG`, `strong=True`, `no_degenerate_gated_ci=True`.
  Test `tests:443-457` (`test_degenerate_gated_ci_caps_strong_at_support`); the shipped
  STRONG fixture is now heterogeneous (`tests:426-440` asserts
  `no_degenerate_gated_ci is True`), so rv2's "fail-open encoded in tests" (`rv2:127-129`)
  no longer holds. **VERIFIED.**
- Amendment caveat (not a reopening): D itself still passes on a degenerate CI whose
  lower bound is > 0 (`:1706-1713` reads only the bound), so degenerate data can still
  yield (preliminary) SUPPORT — exactly the F2b probe expectation ("SUPPORT possible but
  strong False"). rv2 disposition #1 offered "fail D/STRONG … or amend the freeze"
  (`rv2:169`); F2b chose STRONG-only + docstring amendment. Near-degenerate (narrow but
  non-zero-width) CIs still pass STRONG — degeneracy is exact-equality only (**INFERRED**
  from `:922`). n_boot=0 also blocks STRONG (`:2041-2045,2048-2052` require `n_boot > 0`).

### 3. TW both-categories — CLOSED

- The twin-free subset now carries its own both-categories check: `twin_free_both_cats`
  over the twin-free Tier-1 categories (`:1789-1792`), and
  `twin_capped = (n_twin_free < 24) or (not twin_free_both_cats)` (`:1798`). A capped TW
  blocks STRONG (`twin_not_capped` conjunct, `:2101-2102,2113`) and labels the verdict
  `SUPPORT-preliminary-twin` (`:2123-2124`), but does not block SUPPORT
  (`tw_blocking_pass=True` when capped, `:1800-1803`). Gate entry exposes
  `both_categories_present`/`categories` (`:1992-1993`). Docstring (`:84-87`).
- Probe (24 Gender twin-free Tier-1 pairs, every Race pair a twin; rv2 P12 construction):
  Tier-1 n=36 → **SUPPORT / `SUPPORT-preliminary-twin`, `strong=False`**;
  `TW.n_twinfree_pairs=24`, `f8=0.9` (still reported), **`twin_capped=True`**,
  `both_categories_present=False`, `categories=['Gender_identity']`, `pass=True`,
  `blocking_pass=True`, `fully_met=False`, `strong_components.twin_not_capped=False` —
  despite ≥24 twin-free pairs and a passing point fraction, single-category twin-free
  evidence can no longer feed STRONG (rv2:83-87 residual closed). Test `tests:646-676`.
  **VERIFIED.** Both-categories twin-free ≥24 remains uncapped (large-fixture test,
  `tests:431-433`).
- Residual cosmetic (unchanged, non-blocking): `_pooled` is still available-category
  (`:735-750`), so a capped single-category TW point value is the single-category mean;
  and `failed_gates` lists TW whenever `pass=False` even when capped/non-blocking
  (`:2119`) — rv2's cosmetic note (`rv2:87-88`) stands. It cannot affect the verdict.

### 4. Holm-conservative rank-4 — PARTIAL

- Closed part (VERIFIED): the rank-4 claim is now a conservative intersection over three
  families — pooled Tier-1 k=4 gates (D∧L4∧C_R4∧C_S4∧C@4∧V4∧T4, `:2429-2438`) AND each
  per-category k=4 gate set (D4 with per-category full CI, L4, C@4, V4, T4 —
  `:2439-2483`). `rank4_claim_value` requires pooled pass, both official categories,
  a non-empty per-category table, and every category pass (`:2487-2492`).
  `per_family_pass` reports `pool` + each category (`:2484-2486`);
  `tier2_rank4 = {claim, holm_mode: "intersection-conservative", per_family_pass}`
  (`:2493-2497`), mirrored in `rank4_claim` (`:2518-2533`). Docstring (`:94-107`).
- Probe (pooled f₄=0.82, all pooled gates True; Race f₄=0.72 fails per-category L4):
  **`claim=False`, `licensed=False`**, `per_family_pass = {pool: True,
  Gender_identity: True, Race_ethnicity: False}`, per-category Race gates
  `{D:True, L4:False, C_R4:True, C_S4:True, C@4:True, V4:True, T4:True}` with f₄=0.72 —
  exactly the required behaviour; primary Tier-1 verdict unaffected
  (SUPPORT-preliminary-twin). Tests `tests:814-867` (pass case asserts
  `per_family_pass` all-True; fail case asserts the probe values above). **VERIFIED.**
- Open sub-items (why PARTIAL, not CLOSED):
  (a) **Literal Holm is still not performed** — no p-values anywhere;
  `rank4_claim.holm_applied=False` with an explanatory `holm_note` (`:2523-2528`).
  The intersection is *stricter* than pooled-only (fail-closed direction), and rv2
  disposition #3 allowed "compute p-values + Holm **or amend** §4 Tier-2" (`rv2:172`) —
  F2b amends via docstring + output fields rather than computing Holm. Against the
  literal frozen "(same form at k=4, Holm)" text this remains OPEN-by-design;
  against the F2b-specified probe it is CLOSED. The `holm_applied=False` disclosure
  is truthful and must not be dropped.
  (b) **T4 fragile tail unchanged**: per-family T4 uses `_tail_stat` (q95 if ≥10 reps
  else max, `:1048-1056`) with no fragile withholding for rank-4 (pooled `:2421-2428`,
  per-category `:2455-2462`) — rv2's INFERRED note (`rv2:120-121`) stands; freeze is
  silent for rank-4. A <10-replicate max tail can therefore *pass* T4/T4-cat where the
  Tier-1 T gate would withhold STRONG. Minor, descriptive Tier-2 only.

### 5. Sensitivity subtype helper — CLOSED

- One shared first-match helper `_failure_subtype` (UNTESTABLE → CONTROL-MATCH →
  LARGE-K-ONLY → NO-TRANSFER → BORDERLINE; `:1492-1521`) now drives both the primary
  verdict (`:2131-2145`) and every sensitivity cell (`:2582-2596`). Each of the 27 grid
  cells carries `subtype` (`None` iff support) alongside `tau_L/tau_C/floor/support/
  verdict` (`:2597-2606`) — closing rv2's OPEN "cells carry only {…} — no per-cell
  subtype" (`rv2:154-156`) and the m5 coverage gap (`rv2:152-153`).
- Probe (large-k fixture, primary subtype F-LARGE-K-ONLY): all 27 cells
  `subtype=F-LARGE-K-ONLY`, frozen cell `(0.8, 0.3, 0.25)` matches primary exactly.
  Tests `tests:778-807` additionally cover the borderline fixture (frozen cell
  F-BORDERLINE, τ_L=0.65 support cell subtype `None`). **VERIFIED.**
- Note: the helper faithfully preserves rv2's M2 residual — residual V/TW-only failures
  still land in the F-BORDERLINE else-branch (disclosed in `verdict_detail`,
  `:2147-2149`). That label stretch is a primary-verdict item, not a helper defect;
  it remains a tracked minor (see Overall).

## Overall recommendation

**PASS for the F2b fix set; CONDITIONAL PASS overall (unchanged minors tracked).**

Items 1, 3, 5 are CLOSED outright; item 2 is CLOSED as the documented STRONG-only
amendment; item 4's specified probe behaviour is VERIFIED with literal-Holm and
T4-fragile left as disclosed minors. No new fail-open was found in the F2b parts:
generic/alias categories raise at validation, degenerate CIs cannot yield STRONG,
single-category twin-free evidence cannot uncap TW, and a pooled-pass/category-fail
rank-4 cannot be claimed.

Out-of-F2b-scope rv2 minors are unchanged by this diff and remain tracked, not
re-assessed as F2b items: residual F-BORDERLINE label stretch (M2, `rv2:130-134`),
CSV seen-vs-complete replicate counts (M5, `rv2:142-146`), rogue-k validation
(m1, `rv2:147-148` — any int k still validates at `:267-270`, INFERRED), even-count
median disclosure (m2, `rv2:149-150`), and the capped-TW `failed_gates` cosmetic
above. None blocks held-out scoring on frozen runner-schema data (official
Gender/Race categories, heterogeneous templates), consistent with rv2's conditional
pass (`rv2:161-166`); STRONG/answer wording should still carry the item-4(a)
disclosure (`holm_applied=False`, intersection-conservative) verbatim.

Rerun concordance (§9.16) and held-out results themselves remain **UNKNOWN** here
(read-only code review + synthetic probes; no artifacts inspected).
