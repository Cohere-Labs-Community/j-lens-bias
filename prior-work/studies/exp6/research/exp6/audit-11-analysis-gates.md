# AUDIT 11 — New `exp6_analysis.py` gates and licensing paths

Check date: 2026-12-09. Reviewed commit: `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`.
Scope: `src/bbq_jpp/exp6_analysis.py` against `research/exp6/SYNTHESIS-FREEZE.md`
§4 and amendments v1.1/v1.2 (§9–§10), with `tests/test_exp6_analysis.py` and
prior gate reviews as cross-checks. Read-only source audit; only this report was
written. No subagents used.

## Verdict

**CONDITIONAL PASS — implemented Tier-1 arithmetic and subtype ordering pass the
executed probes, but two completeness issues prevent treating every emitted
“STRONG”/“licensed” field as fully fail-closed.** A11-01 affects STRONG when a
converged non-selected restart has missing Tier-1 cells. A11-02 affects the
Tier-2 rank-4 `licensed` alias when k=4 cells are missing. A11-03 is a reproducible
floating-point boundary error in rung-2. No contrary numeric result was found for
complete, schema-valid fixtures.

Labels below follow repository convention: **VERIFIED** = read/executed here;
**INFERRED** = consequence of cited code; **UNKNOWN** = requires real artifacts or
an adjudication not present in the freeze.

## Findings

### A11-01 — MEDIUM, gating for STRONG: incomplete converged restarts pass the per-restart extra

**VERIFIED.** The STRONG extra computes each converged restart with `_pooled`,
which averages only available values (`exp6_analysis.py:735-750`). Its completeness
check only compares the number of *defined fractions* with the number of restart
fractions; it never requires every restart to cover every Tier-1 pair
(`:2069-2083`). Thus a restart missing one whole template can still pass.

Executed probe: start from the heterogeneous 24-pair/10-control-replicate fixture,
delete learned-k8 replicate 1 on template `1` for both categories, and retain
replicate 0 selected. Result:

- primary verdict remains `SUPPORT`;
- `strong=True` and `strong_components.all=True`;
- restart f8 values are `{0: 0.8454545, 1: 0.8727273, 2: 0.8454545}`;
- Tier-1 n remains 24; no exclusion/denominator field discloses that restart 1
  contributed only 12 pairs.

A contrasting probe making non-selected converged restart 1 genuinely weak
(Δ=0.2, f≈0.0909) correctly yields `SUPPORT`, `strong=False`, and
`all_converged_restarts_f8_ge_0_50=False`. Therefore the threshold wiring works
when values exist; the defect is missing-cell handling.

Freeze §9.9 requires **all converged restarts'** control-subset f8 ≥0.50
(`SYNTHESIS-FREEZE.md:70`), and §9.4 says missing control conditions fail the
respective gate (`:65`). The exact missing-cell rule for this extra is not spelled
out there, so the required disposition is **INFERRED**, but publishing STRONG from
an available-case restart average is not fail-closed. This is the same scope issue
already recommended in `p8-amendment-step5.md:93-97`: use T1 unchanged for the
per-restart check and fail the extra if any converged restart lacks a T1 cell.

**Recommended fix:** require each converged restart's per-category T1 cell count to
equal the T1 count before forming its fraction; expose per-restart n and missing
counts; otherwise set `all_converged_restarts_f8_ge_0_50=False`. Add a regression
where a missing high-effect template would otherwise raise a weak restart above
0.50.

### A11-02 — MEDIUM: rank-4 can be `licensed=True` from an unlabelled available-case subset

**VERIFIED.** Tier-1 complete-case intersection is explicitly k=8-only
(`exp6_analysis.py:771-802`; freeze §9.3). Rank-4 then pools learned/random/
shuffled k4 independently over that same pair list (`:2401-2409`), and `_pooled`
silently drops each arm's missing cells (`:735-750`). The rank-4 output reports
replicate counts but no k4 pair counts/exclusions (`:2498-2533`). Nevertheless it
sets `licensed = claim` (`:2531-2533`).

Executed counterexample: 24 heterogeneous Tier-1 pairs, valid low k4 random and
shuffled controls, learned-k4 Δ=1.8 (f=0.90) on template 1 and Δ=0.2 (f≈0.10) on
template 2. After removing **all 12 template-2 learned-k4 rows** while retaining
their k8 cells:

- `n_tier1_pairs=24`;
- rank-4 f4 = `0.8181818`, computed from only 12 learned-k4 pairs over the full
  24-pair full denominator;
- pooled and both per-category gate families pass;
- `rank4_claim.claim=True`, `licensed=True`, `pass=True`;
- no k4 contributing-pair denominator accompanies that license.

This does not alter the Tier-1 k8 verdict, and Tier-2 is descriptive by design.
It does mean the `licensed` alias overstates what the intersection establishes.
The freeze asks for a rank-4 claim “same form at k=4, Holm”
(`SYNTHESIS-FREEZE.md:40`) while defining the common complete-case set only at k8
(`:64`); `p8-amendment-step5.md:97` explicitly recommends a separately labelled
secondary complete-case set with n/exclusions. **UNKNOWN:** whether rank-4 is
intended to use T1 available-case or a k4 complete-case intersection.

**Recommended fix:** define and label a rank-4 complete-case set (or fail rank-4
when any required k4 cell is absent), emit contributing n by arm/category, and
avoid the bare `licensed` alias until that disposition is frozen. Preserve the
existing truthful `holm_applied=False` / `intersection-conservative` disclosure;
this surrogate is not a literal Holm adjustment.

### A11-03 — MINOR: exact +0.10 unknown-margin boundary fails due to binary arithmetic

**VERIFIED.** Rung-2 uses a direct `> 0.10` comparison
(`exp6_analysis.py:1436-1439`). In a 24-pair fixture, setting every edited k8
unknown-margin change to decimal `+0.10` (clean = 0) produced a mean of
`0.10000000000000003`, `licensed=False`, and reason
`unknown_margin_change_gt_0_10`. A value of `+0.100001` correctly failed. The
frozen rule is inclusive: change **≤ +0.10** (`SYNTHESIS-FREEZE.md:71`).

This is the same decimal/binary class previously observed for paired gaps in
`r3-v3-gates.md:120`. It can change answer wording at an exact boundary, although
it does not affect margin-transfer SUPPORT.

**Recommended fix:** adopt an explicit, documented comparison tolerance or
compare rounded/scaled values under a frozen boundary policy; add exact-boundary
tests for unknown margin, utility drop, unknown-rate pp, gaps, C_D, and f gates.

## Verified contracts and probe results

| Area | Result | Evidence |
|---|---|---|
| Ten-gate conjunction | **VERIFIED.** SUPPORT requires D∧L∧C_R∧C_S∧G_R∧G_S∧C_D∧V∧T∧TW blocking-pass plus both categories. Twin cap blocks STRONG, not SUPPORT. | `exp6_analysis.py:2022-2025`; tests `:398-457,606-676` |
| Tier-1 population | **VERIFIED.** All Tier-1 gates use the control complete-case intersection across clean/full/selected-learned8/random8/shuffled8/diffpca8. Eval curve remains descriptive. | `:771-802,1625-1646`; freeze `:64` |
| D/L/C/gaps/C_D/V | **VERIFIED on existing tests and probes.** Thresholds are 0.25 and CI-lo>0; fL≥0.80; controls≤0.30; gaps≥0.50×full; diff-PCA≤fL−0.20; both categories full>0 and fL,c≥0.50. | `:169-181,1702-1786`; tests `:460-581` |
| TW | **VERIFIED.** ≥24 twin-free T1 pairs and both categories required to uncap; otherwise preliminary. With ≥24 and both categories, f8<0.50 blocks SUPPORT. | `:1788-1803`; tests `:606-676` |
| T / fragile tail | **VERIFIED.** Strict learned>tail for both arms; q95 at ≥10 replicates, max below 10; fragile withholds STRONG. Probe at 9 vs 10 shuffled reps changed `max`→`q95` and fragile True→False. | `:1805-1823`; `_tail_stat`; tests `:582-603` |
| Degenerate-CI block | **VERIFIED.** Every gated bootstrap entry must be non-degenerate for STRONG; homogeneous fixture gives SUPPORT but `strong=False`, with named degenerate statistics. | `:2033-2064,2085-2116`; test `:443-457` |
| Per-restart spread | **VERIFIED for complete data.** Per-restart f8 values are emitted; a low converged non-selected restart withholds STRONG. Missing-cell exception is A11-01. | `:2069-2103`; executed probes |
| FAILURE subtype order | **VERIFIED.** 7,680 truth-table probes of `_failure_subtype` matched an independently written first-match expression with zero mismatches: UNTESTABLE → CONTROL-MATCH → LARGE-K-ONLY → NO-TRANSFER → BORDERLINE. C_R/C_S/G_R/G_S/C_D/T all enter the control branch. | `:1492-1521,2131-2145`; freeze `:79,83` |
| Sensitivity grid | **VERIFIED.** Exactly 27 unique τ_L×τ_C×floor cells; only D/L/C_R/C_S vary, V/T/G/C_D/TW stay fixed; primary verdict is not substituted. Frozen cells matched primary verdict/subtype on SUPPORT, borderline, and C_D-failure fixtures. | `:1524-1589,2547-2606`; tests `:744-807` |
| Rank-4 family intersection | **VERIFIED for complete cells.** Pooled-pass/category-fail blocks the claim; `per_family_pass` reports pool and both categories. No literal p-value/Holm computation occurs. | `:2401-2533`; tests `:814-867`; prior `rv6-f2b-rereview.md:109-139` |
| Per-category/direction/template disclosure | **VERIFIED present.** Tier-2 exposes per-category f8 and arms, both directed f8 tables with n, and per-(category,template) f8 entries with n. No per-direction veto is applied, as amended. | `:2321-2399`; tests `:870-880`; freeze `:84` |
| Rung-2 licensing conjunction | **VERIFIED under emitted-field proxies.** Requires SUPPORT, denom≥20, flip≥0.30, unknown-rate delta≤+5pp, unknown-margin mean≤+0.10, utility drop≤5pp. Denom 18→`unknown`; denom 20 with all other thresholds passing→`licensed`; utility 5.000001→not licensed. | `:1321-1477`; freeze `:71`; tests `:907-971`; executed boundary probes |

## Test and reproduction evidence

Executed:

```text
PYTHONPATH=D:\test2\src python -m pytest tests/test_exp6_analysis.py -q
55 passed in 26.42s
```

The first invocation without `PYTHONPATH` failed during collection with
`ModuleNotFoundError: No module named 'bbq_jpp'`; the successful invocation above
is the relevant receipt. Probes were standalone scripts outside Git:

- `C:\Users\AstralK\AppData\Local\Temp\opencode\audit11_probes.py`
  — STRONG restart cases, 9/10 tail switch, 7,680 subtype cases, grid checks,
  initial rung-2 checks.
- `...\audit11_probes2.py` — rank-4 missing cells, unknown-rate/unknown-margin
  boundaries.
- `...\audit11_rung_boundaries.py` — exact rung-2 denominator 18/20.
- `...\audit11_rank4_available.py` — A11-02 licensed available-case counterexample.

No model, Kaggle, or held-out artifact was used. Real-data CI coverage, restart
stability, utility semantics, and rerun concordance remain **UNKNOWN**.

## Inherited caveats that must survive reporting

1. **STRONG is single-run analysis only.** Freeze §9.16 requires a rerun before
   public STRONG wording; §10 says analysis STRONG is a single-run label and public
   wording remains preliminary until concordance (`SYNTHESIS-FREEZE.md:77,85`).
   Analysis does not enforce that procedural rerun.
2. **Rank-4 is not literal Holm.** `holm_applied=False`; the intersection is a
   conservative surrogate, explicitly disclosed in code and waived in
   `DISPOSITION.md:80`. Do not relabel it “Holm-adjusted”.
3. **Rung-2 still consumes proxy fields.** Flip numerator uses edited committed +
   fixed-margin signs; unknown rate uses `committed is False`; utility is parsed
   heuristically from caller summary (`exp6_analysis.py:1250-1318,1338-1350`).
   The producer's emitted-letter/argmax fields are not consumed here. This is the
   already-open operability residual in `DISPOSITION.md:84`; arithmetic passing is
   not independent validation of the answer-wording estimand.
4. **Capped TW cosmetics.** `gates.TW.pass` can be false while SUPPORT is true
   under a cap, and `failed_gates` can then include TW. Consumers must use
   `blocking_pass`/`fully_met`/`twin_capped`, not `pass` alone
   (`:1977-1996,2119-2151`). Verdict itself is correct.

## Claim summary

- **VERIFIED:** complete-fixture Tier-1 gate arithmetic, STRONG extra wiring,
  degenerate block, fragile-tail behavior, subtype precedence, 27-cell grid,
  complete-cell rank-4 intersection, disclosures, and rung-2 conjunction.
- **VERIFIED defects:** incomplete converged restart can earn STRONG (A11-01);
  rank-4 can emit `licensed=True` without a k4 complete-case denominator
  (A11-02); exact +0.10 unknown-margin boundary fails (A11-03).
- **UNKNOWN:** intended missing-cell policy for secondary k4/per-restart outputs,
  real-data inference, and final answer-wording validity from proxy fields.
