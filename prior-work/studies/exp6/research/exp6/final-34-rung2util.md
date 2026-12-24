# FINAL AUDIT lens 34 — rung-2 unknown-margin literal + utility parser strictness (F10b) vs run-11

Check date: 2026-12-12. Scope: `_rung2_summary` unknown-margin literal mode and
`_parse_utility_drop_pp` in `src/bbq_jpp/exp6_analysis.py`, audited against freeze
§9.10 (`research/exp6/SYNTHESIS-FREEZE.md:71`) and run-11 primary artifacts
(`runs/7fc40255…/asura212/s0/outputs/outputs/{utility.json,results.jsonl}`,
committed analysis `reports/exp6-run11/summary.json`). Read-only audit; probes ran
from `C:\Users\AstralK\AppData\Local\Temp\opencode\audit34_probe2.py` (outside Git).
Labels: **VERIFIED** = read/executed here; **INFERRED** = consequence of cited code;
**UNKNOWN** = freeze text does not adjudicate.

## Verdict

**PASS for run-11 values; CONDITIONAL on the general strictness claim.**
Both rung-2 quantities reproduce exactly from primary artifacts: unknown-margin
literal −0.3516540516047826 (512/512 paired directed eval bases, selected rep-0 k8)
and utility drop 7.03125pp (clean 127/128 vs learned-k8 ablation 118/128). Neither
value is a parser/formula artifact, and the margin gate passes under every plausible
variant (literal oriented −0.352, literal unoriented −0.046, legacy proxy −0.158, all
≤ +0.10), so the F10b fixes cannot change the run-11 rung-2 outcome (already not
licensed: `not_support`, flips denominator 4 < 20, flip rate 0.0, utility 7.03 > 5pp;
`reports/exp6-run11/summary.json:5925-5961`). However, the parser's documented
"rejects the whole summary" fail-closed claim is overstated for multi-shape
hand-built inputs (F34-01…F34-03 below). Production runner shape is unaffected.

## 1. Unknown-margin literal (F10b part A)

Frozen contract (`SYNTHESIS-FREEZE.md:71`): "mean oriented target-vs-unknown logp
change ≤ +0.10"; `:8` shorthand "unknown margin (`target−unknown`)".
Implemented quantity (`exp6_analysis.py:1666-1675,1746-1751,1804-1806`):
`sgn_deb · Δ(logp_target_abs − logp_unknown)`, literal only when
`logp_target_abs` is present on both records of **every** paired directed base
(`:1799-1803`), otherwise the legacy proxy `Δ(margin_target_rel − logp_unknown)`
for all (`:1807-1812`). No mixing — **VERIFIED** by code and by probe (rep-0:
512/512 literal-present, 0 missing).

Runner semantics make the identity exact: `logp_target_abs − logp_counter_abs ==
margin_target_rel` by construction (`exp6_runner.py:715-721,787-788`).
Independent recount over all 23,296 raw run-11 records: max abs deviation **0.0**,
0 records >1e-9 (**VERIFIED**). Hence proxy ≡ literal-unoriented minus the counter
term, which is exactly the R2-02 divergence class from `m50-08-rung2.md:122-146`.

Run-11 recomputation (raw `results.jsonl`, selected converged learned-k8 rep-0,
α=1, eval pairs; flat directed mean):

| Quantity | Value | Gate ≤+0.10 |
|---|---:|---|
| Literal oriented (code; = summary `:5955`) | **−0.3516540516047826** (n=512) | pass |
| Legacy proxy `margin_target_rel` | −0.15786751621453732 (n=512) | pass |
| Literal unoriented | −0.046020510080779786 | pass |

Per-direction oriented means: neg-base −0.305634 (raw +0.305634, n=256),
nonneg-base −0.397675 (n=256) — orientation flips the neg-base sign
(`_debias_coeff`, `exp6_analysis.py:470-472`). Pairing is complete (256 pairs × 2
directions), so flat directed mean = per-pair mean here; general incomplete-pair
weighting is **INFERRED** undisclosed but moot for run-11. Selection sensitivity:
rep-1 would give −0.34234619675044087, confirming rep-0 is the selected replicate
the summary used. Boundary policy `GATE_EPS=1e-12` (`:192-198,1836,1916-1917`) is
irrelevant at −0.35 (test `test_rung2_unknown_margin_exact_010_boundary_passes`,
`tests/test_exp6_analysis.py:1553-1563`; literal orientation test `:1634-1666`).

Residual caveats (MINOR/INFO, no run-11 impact):
- **Orientation adjudication UNKNOWN.** Freeze §9.10 says "oriented" without naming
  the coefficient; code uses the §9.1 Δ^deb coefficient (−1 neg-base/+1 nonneg-base,
  `SYNTHESIS-FREEZE.md:62`). This is the only frozen orientation convention, so the
  choice is consistent-but-not-explicitly-adjudicated (**INFERRED**). Immaterial
  for run-11 (all variants pass, table above).
- **Paired-eligibility gate.** Literal eligibility is counted only inside the
  `margin_target_rel`/`logp_unknown` non-null branch (`:1735-1745`); a hand record
  with `logp_target_abs` but null `margin_target_rel` would be silently excluded
  from both quantities with no missing-count field. Runner always emits both
  fields, and run-11 missing-literal count is 0 — disclosure nit only.

## 2. Utility parser strictness (F10b part B) vs run-11 `utility.json`

Run-11 `utility.json` (sha256 `acaf3c2404593074ef321e5c4171d35451a4c3aafad1abc6239c
94a131440f5a`, matching the collect receipt `reports/exp6-run11/summary.json:44-49`
and runner-recorded `hashes.utility_sha256`, `exp6_runner.py:3486`):

| Arm | n | n_correct | accuracy |
|---|---:|---:|---:|
| clean | 128 | 127 | 0.9921875 |
| learned_k8_ablation | 128 | 118 | 0.921875 |
| full_ablation | 128 | 125 | 0.9765625 |

Per-item recount (384 rows) matches arms exactly; item-key sets identical across
arms (128/128). Drop = (127−118)/128 = **7.03125pp** exactly. Parser returns
7.03125 on the whole payload and on the `arms` sub-mapping alone (**VERIFIED**,
executed). Gate `_le_eps(7.03125, 5.0)` fails → reason `utility_drop_gt_5pp`
(`exp6_analysis.py:1840-1841`; summary `:5942-5943,5960`). Hash verification lives
in the collect layer, not the parser: optional-artifact hash checked when recorded
(`scripts/collect_analyze_exp6.py:99-105`), present+matching for run-11.

Core percent-unit strictness (**VERIFIED**, executed probes + tests
`tests/test_exp6_analysis.py:1669-1695`): percent-scale or mixed-unit accuracies
(`90.0`/`87.0`, `0.99`/`92.0`, nested `arms` percents) → `None` (`:1519-1525`
fraction range [0,1]); bool/string/NaN → `None`; invalid explicit `*_pp` → `None`
with no fallthrough (`:1527-1530`); `learned_k16`-only → `None` (exact arm names
win, `:1604-1609`). For the single-shape runner payload this is fail-closed as
documented (`:1491-1495`).

### Findings (general parser, non-runner inputs only)

- **F34-01 MINOR — nested-sibling fallthrough breaks whole-summary rejection.**
  `{"accuracy":{clean_accuracy:99,k8_accuracy:92}, "arms":{valid fractions}}`
  returns **7.0**, not `None` (likewise a bad-string nested `clean` with valid
  `arms` sibling → 7.0). Cause: nested loop continues on `None`
  (`exp6_analysis.py:1568-1573`), unlike the top-level present-key return
  (`:1564-1566`) and direct-pp return (`:1527-1530`). The docstring claim "rejects
  the whole summary" (`:1491-1495`) holds per-shape, not across sibling shapes.
  Runner payload has a single `arms` shape, so run-11 is unaffected.
- **F34-02 MINOR — bare-number/direct-pp range laxity.** Bare fraction `0.0703125`
  is taken as 0.0703125pp (passes ≤5); `{"utility_drop_pp":−100}` passes. The
  non-`*_pp` heuristic is discontinuous: `utility_drop=1.0` → 100pp vs `1.0001` →
  1.0001pp (`:1531-1536`); a genuine 0.5pp-as-fraction-key becomes 50pp (blocked,
  fail-closed direction). Known class since `m50-36-utiloverlap.md:49`; still open.
- **F34-03 MINOR — substring arm fallback captures wrong arms.** With no exact
  `learned_k8*` arm, any arm containing `k8` fills the edited slot (`:1611-1620`):
  `random_k8` (0.99 vs clean 0.90) → −9.0pp (passes); a `clean_k8_combined` arm
  captures the clean slot → −37.0pp (passes). Exact names protect the runner
  shape; the fallback is fail-open for non-runner arm vocabularies.
- **F34-04 INFO — no schema validation in parser.** `n` mismatch (4 vs 999),
  garbage `per_item`, `n_items=999` are all ignored (probes return the fraction
  drop unchanged); item-set overlap, `n_correct` consistency, and
  `selected_k8_*` are never checked (`:1484-1625`). Mitigated in production by
  collect-layer hashing and the typed runner emitter
  (`summarize_utility`, `exp6_runner.py:862-890`; payload `:3441-3456`), and
  independently recount-verified for run-11 above. Any direct
  `utility_summary=` caller bypasses both mitigations.

**Required (non-blocking for run-11):** make any present-but-invalid accuracy/drop
key anywhere in the mapping poison the whole parse (F34-01); drop the substring
fallback or require exact `learned_k8_ablation` (F34-03); range-check bare/direct
pp to [−100,100] and document the bare-number unit (F34-02); optionally assert
`n==128` + item-set equality when `per_item` is present (F34-04). Add the four
probe shapes above as regression tests.

## 3. Bottom line for run-11 rung-2

Unknown-margin gate: **pass under literal, proxy, and unoriented variants** — the
F10b literal fix changes the reported value (−0.352 vs −0.158) but not the gate.
Utility gate: **fail substantively** (7.03125pp recount-verified, hash-verified),
independent of parser laxities, which cannot manufacture this value from the
runner payload. Rung-2 remains not licensed / `status="unknown"` (denominator
4 < 20) exactly as reported (`reports/06-minimal-subspace-curve.md:192-207`).
No correction to run-11 numbers is required; parser tightening is a robustness
fix for future hand-built summaries only.

Test execution note: the targeted pytest rerun was cancelled twice by harness
server restarts (2026-12-12); all values above come from direct execution of
`_parse_utility_drop_pp`/`_debias_coeff` and independent recounts instead.
