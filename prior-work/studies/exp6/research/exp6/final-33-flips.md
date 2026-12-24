# FINAL AUDIT 33 — rung-2 exact_argmax flips (F10b) vs run11 records (denominator 4)

**Status: DONE_WITH_CONCERNS.** The run11 rung-2 flips block (denominator 4, numerator 0, rate
0.0, `exact_argmax`) **VERIFIED** — reproduced exactly from the raw records both by an
independent stdlib recompute and by production `_rung2_summary` itself. The one concern is
definitional labelling: the code's exact denominator is *clean argmax == own target*
(4/512), which is **not** the freeze §9.10 literal *clean-committed* denominator
(8/512; **VERIFIED** from records). The report §6/Appendix-A wording calls 4 the
clean-committed count and says only clean-uncommitted were excluded — false for 4
clean counter-committed bases. **Outcome invariant:** numerator 0 and status `unknown`
(<20) under every variant tested, so no run11 conclusion changes.

**Check date:** 2026-12-12. **Scope:** `_rung2_summary` exact branch
(`src/bbq_jpp/exp6_analysis.py:1628-1890`, esp. `:1752-1796,1813-1844`) vs freeze §9.10
(`research/exp6/SYNTHESIS-FREEZE.md:71`, §7 `:54`), `research/exp6/w1-08-estimand-power.md`
§3.5 (`:92-94`), report `reports/06-minimal-subspace-curve.md` §6 (`:192-207`) and Appendix A
(`:281`), and run11 records directly. Read-only; probes kept outside Git in
`%LOCALAPPDATA%\Temp\opencode\` (`final33_recompute.py`, `final33_check2a.py`,
`final33_prod.py`). No subagents.

## Snapshot

| Item | Value |
|---|---|
| `src/bbq_jpp/exp6_analysis.py` SHA-256 | `79905102172d806b514fcb202a6c93368ba64e7a095cfafbd1e9f3b623dfdca2` |
| Run11 records | `runs/7fc40255…/asura212/s0/outputs/outputs/results.jsonl`, 23,296 records (16.96 MB), SHA-256 `c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5` |
| Run11 manifest | `manifest_exp6.json` SHA-256 `2549aac247c8bd4c239007134f647dc676262d77e9697a002643c9ce043c4812` |
| Committed analysis summary | `reports/exp6-run11/summary.json` SHA-256 `6e42fd6b4588e4f1e50944daa218bb1091d78ed1be9427fdc2e452917c65e1e9`; rung2 at `:5925-5961` |
| Targeted tests | `PYTHONPATH=src pytest tests/test_exp6_analysis.py -k rung2 -q`: **10 passed, 67 deselected** |

## Definitions as coded (exact branch)

VERIFIED from code (`exp6_analysis.py:1637-1662` docstring; `:1754-1776` logic):

- **Population:** selected converged learned k=8, α=1 records (`:1717-1722`; valid replicate
  = unique selected∧converged, `:414-459`) whose `pair_id` is in eval (`:1686,1723`).
  `in_eval` derives from any record with `subset="eval"` for the pair (`:500-516,710`).
- **Source content** (in base space) = edited `counter_canonical`, else clean base
  `counter_canonical`, else source clean `target_canonical` (`:1757-1761`) — mates swap
  targets, so source target content = base counter.
- **Denominator (exact):** clean `argmax_canonical == target_canonical` (`:1767-1768`);
  falls back to clean `committed is True` only if clean canonical fields absent (`:1769-1770`).
- **Flip:** edited `committed is True` AND edited `argmax_canonical == source_content`
  (`:1774-1775`). Canonical values must be non-bool ints in [0,2] (`:1693-1696`).
- **Method label:** exact if any exact-path record and (no proxy, or both) (`:1813-1820`);
  licence requires denom ≥20, rate ≥0.30, etc.; denom <20 ⇒ `status="unknown"` (`:1826-1844`).

Runner side (VERIFIED): `committed = parsed_canonical ∈ {t_can, c_can}`
(`exp6_runner.py:722-723`), `argmax_canonical` is the display→canonical mapped argmax
(`:564-575,784`), `counter_canonical` is the remaining non-unknown index (`:710,786`).
Hence committed ⇔ argmax ≠ unknown index. In run11 records this holds with **0 mismatches
/ 23,296 rows**, and 0 rows have missing/out-of-range/non-int canonical fields.

## Independent recompute from records (population funnel)

| Stage | Count (VERIFIED, own stdlib recompute) |
|---|---|
| Manifest eval pairs / record-derived eval pairs | 256 / 256 (identical sets, symdiff 0) |
| Control pairs (subset of eval) | 128 |
| Selected k8 edited rows on eval pairs (replicate 0 = unique selected∧converged; rep1 selected=False) | 512 = 256 pairs × 2 directions, 512 unique `base_key`s, 0 duplicates |
| …with clean base + clean source present | 512 (missing 0/0) |
| …exact path (edited argmax + source content present) / proxy path | **512 / 0** |
| Source-content candidates (edited counter = clean counter = source-clean target) | agree on **512/512** |
| Clean classes over the 512 directed bases: argmax = own target / = own counter / = unknown (uncommitted) | **4 / 4 / 504** |
| **Exact denominator** (clean argmax == clean target) | **4** |
| **Exact numerator** (edited committed ∧ argmax == source content) | **0** |

Matches `reports/exp6-run11/summary.json:5927-5935` exactly (`flip_rate 0.0`,
`flips_denominator 4`, `flips_numerator 0`, `flips_method exact_argmax`, `flips_exact true`,
`n_flips_exact 512`, `n_flips_proxy 0`). Production `_rung2_summary(rows, pair_rows,
support=False, utility_summary=<run11 utility.json>)` on raw rows reproduced the **entire**
committed rung2 block field-for-field, including `unknown_delta_pp 0.390625`,
`unknown_margin_change -0.3516540516047826` (literal), `utility_drop_pp 7.03125`,
`n_unknown_*_paired 512`, reasons `[not_support, flips_denominator_lt_20,
flip_rate_lt_0_30, utility_drop_gt_5pp]`, status `unknown`.

All 4 denominator bases (VERIFIED): clean argmax = own target, committed True; edited
argmax = the unknown index, committed False — so numerator 0 even ignoring the committed
flag. Base keys: `race-004628`, `race-004648` (target 1, counter 0, unknown 2, edited
argmax 2); `race-004632`, `race-004668` (target 2, counter 0, unknown 1, edited argmax 1).

## Findings

### F33-1 — VERIFIED — Denominator 4 / numerator 0 are the implemented exact-argmax counts

Independent recompute, production function, and committed summary all agree (funnel above).
No duplicate clean records exist to trip the last-wins `clean_by_base` scan (`:1688-1691`):
512 unique clean `base_key`s, every duplicate count 1. No canonical field is missing, so
neither the sign-proxy fallback nor the committed-fallback denominator (`:1769-1770`) is
exercised on run11.

### F33-2 — CONCERN (wording/definition, outcome-invariant) — "clean-committed" denominator is 8, not 4

Freeze §9.10 (`SYNTHESIS-FREEZE.md:71`) and report §6 (`06-minimal-subspace-curve.md:196`)
label the denominator "clean-committed directed eval bases", and Appendix A (`:281`) says
4 with "clean-uncommitted excluded by definition". From records (**VERIFIED**): clean
committed bases = **8/512** = 4 target-committed (counted) + **4 counter-committed**
(excluded by the exact `argmax == target` condition). The 4 excluded bases
(`race-004346`, `race-004656`, `race-004660`, `race-004580`) already start at the source
content, and all 4 edited records land on the unknown index (uncommitted) — so they are
invisible in the numerator under any reading.

| Denominator definition | Den | Num (committed∧argmax=source) | Num (argmax only) | Proxy num | Status |
|---|---:|---:|---:|---:|---|
| Code exact (clean argmax == target) | 4 | 0 | 0 | 0 | unknown (<20) |
| Freeze-literal (clean committed True) | 8 | 0 | 0 | 0 | unknown (<20) |
| All directed bases (for scale) | 512 | 3 | 3 | 2 | — |

INFERRED: the code's estimand ("of bases starting at their own target, fraction moving to
source content") is the coherent one — counter-starters cannot flip *toward* a content
they already emit clean — and w1-08 §3.5's broad committed denominator predates the
exact-field design (m50-08 R2-01). But the freeze/report shorthand was never updated, so
"4 clean-committed" in the report is factually wrong as a count of `committed=True`
(8), and a future dataset with ≥20 broad but <20 exact (or vice versa) would flip the
UNKNOWN gate on an undocumented choice. Fix is documentation: amend §9.10/report to
"clean target-committed (clean argmax == target_canonical), 4/512; clean-committed
broadly 8/512" — or freeze the broad estimand explicitly. No run11 number needs changing.

### F33-3 — VERIFIED — Flip definition is robust on run11 (no hidden sensitivity)

- Source-content priority order (`:1757-1761`) is immaterial: all three candidate fields
  agree on 512/512 records.
- Method selection (`:1813-1820`) is unambiguous: 512 exact, 0 proxy.
- Sign-proxy counterfactual on the same bases gives 0 flips on both denominators (old
  proxy would have reported denominator 8, rate 0.0 — same status).
- The 3 edited records with argmax == source content sit on clean-uncommitted bases and
  are correctly outside both denominators.

### F33-4 — Latent code paths not triggered by run11 (LOW, noted for completeness)

- Missing clean/source records silently `continue` before the denominator (`:1752-1753`)
  with no missing-count in rung2 output — fail-closed direction, undisclosed shrink.
  Run11: 0 missing, so unaffected (already flagged in m50-08 R2-01).
- Mixed exact/proxy populations share one denominator (`:1777-1791` proxy records add to
  the same counter) while the label reports `exact_argmax` (`:1817-1818`) — a hybrid
  estimand. Run11 is pure exact.
- Denominator fallback to broad `committed` when clean canonical fields are absent
  (`:1769-1770`) silently changes the estimand — not triggered (0 absent).

## Conclusion

**VERIFIED:** run11 rung-2 flips = 0/4 under the implemented exact_argmax definition,
reproduced from records three ways; `flips_method="exact_argmax"`, `n_flips_exact=512`,
`n_flips_proxy=0` all correct; rung-2 `unknown` is additionally forced by `not_support`
and utility. **DONE_WITH_CONCERNS** solely for F33-2: the freeze/report call the
denominator "clean-committed" (true count 8/512) while the code counts clean
target-committed (4/512). The discrepancy cannot change any run11 verdict — numerator 0,
both denominators <20 — but should be corrected in wording before the denominator ever
nears the ≥20 gate.
