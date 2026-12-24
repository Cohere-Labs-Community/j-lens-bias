# AUDIT lens 5 (M50-05) — Gaps G_R/G_S + C_D diff-PCA conjunct (freeze §9.5–9.6) in `exp6_analysis.py`, subtype mapping to F-CONTROL-MATCH

Check date: 2026-12-09. Scope: `SYNTHESIS-FREEZE.md` §9.5 (`:66`), §9.6 (`:67`), with
§9.3 (`:64`), §9 subtype order (`:79`), §10 (`:83`) vs `src/bbq_jpp/exp6_analysis.py`
gates + `_failure_subtype`. Read-only; no subagents. Numeric probes executed here.

## Snapshot / mtimes (parallel F7 edits — load-bearing)

All line citations and probe results are against the snapshot below, **not** whatever
F7 lands later. At audit start the working tree was clean and byte-identical to HEAD;
F7 then edited `exp6_analysis.py`/`test_exp6_analysis.py` under this audit.

| File | Bytes | mtime (2026-12-09 +05:30) |
|---|---|---|
| `src/bbq_jpp/exp6_analysis.py` at audit start = HEAD `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69` | 126,054 | 13:59:38.634 |
| HEAD snapshot copy (probed direct, sha256 `1CA911FF…D862B`) | 126,054 | copied 21:02:58 |
| `research/exp6/SYNTHESIS-FREEZE.md` | 17,347 | 14:20:35.845 |
| `tests/test_exp6_analysis.py` at audit start | 54,645 | 14:00:26.427 |
| `research/exp6/audit-11-analysis-gates.md` | 12,413 | 20:27:49.381 |
| `exp6_analysis.py` recheck 21:03:17 (F7 still editing; tests 21:03:37, 60,184 B) | 138,757 | 21:03:17.725 |

F7 in-flight diff recheck 21:05 (`git diff`, +302/−27): **no diff lines touch**
`GAP_TAU`, `DIFFPCA_MARGIN`, `gap_pass`, `cd_pass`, `cd_threshold`, or
`_failure_subtype` — but the file was still changing, so F7 must re-run these probes
once it lands. A transient mid-save `ImportError` was observed (~20:55); disregarded.
Probe scripts (outside Git, `%TEMP%\opencode\`): `m50_05_probe.py` (full-analyze cases,
run when tree was still HEAD), `m50_05_probe5.py`/`m50_05_probe6.py` (HEAD-snapshot
copy, builder asserted bound to snapshot). Earlier `probe2/3/4` hunts are superseded:
they constructed some exact-boundary deltas via float subtraction, masking/moving the
boundary by 1 ulp; corrected hunts in probe6 use correctly-rounded decimal literals.

## Verdict

**CONDITIONAL PASS — interior wiring and subtype mapping VERIFIED; one MINOR
exact-boundary defect class (direct float `>=`/`<=`, no tolerance) can flip a
boundary-exact C_D gate, hence a verdict/SUPPORT call.** At fL=0.85/fD=0.65 (decimal
equality, C_D pass intended) the code fails C_D as the *sole* failure and returns
FAILURE/F-CONTROL-MATCH. Gap flags show the same 1-ulp class (63/281 exact hundredths
grid) but no SUPPORT-capable flip was constructible at full=2 (proof below). No defect
found in constants, denominators, conjunct membership, or subtype precedence.

## Freeze → code mapping

| Freeze | Code (HEAD snapshot) | Status |
|---|---|---|
| §9.5: `Δ̄8^L,ctrl − Δ̄8^R,S,ctrl ≥ 0.50·Δ̄full,ctrl`; failure → F-CONTROL-MATCH (`SYNTHESIS-FREEZE.md:66`) | `GAP_TAU=0.50` (`exp6_analysis.py:173`); per-pair diffs pooled on Tier-1 (`:1648-1658`); `_gap_fields` threshold `0.50*full_t1_pool`, pass `paired_diff >= threshold`, None→False (`:1739-1755`); gate records `G_R/G_S` with `subset="tier1"` (`:1909-1952`) | **VERIFIED** (interior + probes below) |
| §9.6: `f8^diffpca,ctrl ≤ f8^L,ctrl − 0.20` point; failure → F-CONTROL-MATCH (`:67`) | `DIFFPCA_MARGIN=0.20` (`:174`); `f_d8=_ratio(diffpca,full)`, `_ratio` is None when denominator ≤0 (`:1643-1646,753-756`); `cd_threshold=f_t1[8]-0.20` (no clamp), pass `f_d8 <= cd_threshold`, None→False (`:1757-1762`); record `C_D` (`:1953-1968`) | **VERIFIED** interior; boundary defect §below |
| §9.3: all Tier-1 gates incl. G_R/G_S/C_D on control complete-case set, one full denominator (`:64`) | `_tier1_complete_case` requires clean/full/learned8-selected/random8/shuffled8/**diffpca8** (`:771-802`, diffpca `:794-795`); all gap/C_D values use `full_t1_pool` | **VERIFIED** (probe n_tier1=4, `delta_full_pool` emitted) |
| SUPPORT conjuncts incl. G_R/G_S/C_D (amended §9 supersedes §4 list at `:38`) | `support = D∧L∧C_R∧C_S∧G_R∧G_S∧C_D∧V∧T∧TW-blocking∧both-cats` (`:2022-2025`) | **VERIFIED** |
| Subtype order `F-UNTESTABLE → F-CONTROL-MATCH → …` (`:79`); §9.5/9.6 "failure → F-CONTROL-MATCH" | `_failure_subtype`: any of C_R/C_S/G_R/G_S/C_D/T false → `F-CONTROL-MATCH` (`:1492-1521`, branch `:1515-1516`), UNTESTABLE first (`:1513-1514`); call site passes all six (`:2131-2145`); sensitivity cells reuse it with primary G/C_D (`:2548,2582-2596`) | **VERIFIED** exhaustive (below) |

## Numeric probes (full `summarize_records`, `n_boot=30`, full Δ=2.0 unless noted; Tier-1 n=4)

| Case | G_R | G_S | C_D (fL→thr) | Verdict / subtype |
|---|---|---|---|---|
| Base interior (ΔL1.8 ΔR0.2 ΔS0.1 ΔD1.0) | 1.6 ≥ 1.0 ✓ | 1.7 ✓ | 0.5 ≤ 0.7 ✓ | SUPPORT-preliminary-twin |
| Exact-all fL.80 fR=fS.30 fD.60 | 1.0 ≥ 1.0 ✓ | 1.0 ✓ | 0.6 ≤ 0.6000000000000001 ✓ | SUPPORT |
| **Exact-C_D fL.85 fD.65** | 1.3 ✓ | 1.3 ✓ | **0.65 > 0.6499999999999999 ✗** | **FAILURE / F-CONTROL-MATCH, failed=[C_D] sole** |
| Exact fL.90 fD.70; fL1.0 fD.80; relative fL1.3 fD1.1 (>full) | ✓ | ✓ | ✓ (thr 0.7 / 0.8 / 1.1) | SUPPORT (C_D is data-relative ≤ fL−0.20, not a fixed 0.60 cap) |
| C_D just-over fD.7005; interior fD.75 (fL.90) | ✓ | ✓ | ✗ vs 0.7 | FAILURE / F-CONTROL-MATCH, sole [C_D] |
| G_R sole-ish (ΔL0.9 fL.45, ΔR0.3, ΔS−1, ΔD0, f16.95) | 0.6 < 1.0 ✗ | 1.9 ✓ | 0 ≤ 0.25 ✓ | F-CONTROL-MATCH (precedes F-LARGE-K-ONLY despite f16≥0.80) |
| G_S sole-ish (mirror) | 1.9 ✓ | 0.6 ✗ | ✓ | F-CONTROL-MATCH |
| Both gaps fail, C_R/C_S pass (ΔL0.9, controls 0) | 0.9 ✗ | 0.9 ✗ | 0 ≤ 0.25 ✓ | F-CONTROL-MATCH |
| C_D no-clamp low (fL.10, ΔD0, controls −1) | 1.2 ✓ | 1.2 ✓ | **0 > −0.10000000000000003 ✗** (thr not clamped at 0) | F-CONTROL-MATCH (precedes NO-TRANSFER/BORDERLINE) |
| Gap just-below (fL.80, ΔR=ΔS0.61) | 0.99 ✗ | 0.99 ✗ | ✓ | F-CONTROL-MATCH; C_R=C_S=0.305 also fail (coupling, below) |
| Alt full=3.0 exact (fL.80 fR=fS.30 fD.60) | 1.5 ≥ 1.5 ✓ | 1.5 ✓ | 0.6 > 0.5999999999999999 ✗ | F-CONTROL-MATCH, failed=[L,C_D] (L=0.7999999999999999) — boundary class is denominator-wide |

Sensitivity grid in every G/C_D-failure case above: all 27 cells `support=False`,
`subtype=F-CONTROL-MATCH` (G/C_D held fixed via `extra_gates_pass`, `:2548`); base case
primary cell (0.8/0.3/0.25) is SUPPORT. **VERIFIED.**

Exhaustive subtype probe (snapshot `_failure_subtype`, f8=0.65, f16=0.90, L failing):
all 64 combinations of (C_R,C_S,G_R,G_S,C_D,T) matched the independent first-match
expectation (any control-branch false → F-CONTROL-MATCH, else F-LARGE-K-ONLY),
0 mismatches. D-fail / missing-category / missing-k8 / empty-Tier-1 each →
F-UNTESTABLE even with control failures present. **VERIFIED.**

Redundancy (not a defect): on the single complete-case Tier-1 set, pooled paired
gap = Δ̄L−Δ̄C by linearity of equal-category pooling (`:735-750`), so
gap/Δfull = fL−fC and decimal L∧C_R∧C_S ⇒ G pass — "gaps fail ∧ L,C pass" is
arithmetically impossible (cf. `rv5-gates.md:116`). G_R/G_S remain load-bearing as
(i) subtype router when L fails (sole-ish probes), (ii) carriers of the STRONG
paired-diff CI components over the same diffs (`:2066-2067,2087-2088`), and
(iii) fixed grid conjuncts. G/C_D point passes use no CI (CIs emitted `:1919-1925,1961-1964`
feed only STRONG invalid/degenerate checks `:2033-2036`). **VERIFIED/INFERRED.**

## Finding M50-05-A — MINOR (boundary): exact-equality float failures in G and C_D

**VERIFIED.** Pass tests are raw float comparisons (`:1743` `>=`, `:1761` `<=`) with
no tolerance, against the freeze's inclusive `≥`/`≤` (`SYNTHESIS-FREEZE.md:66-67`).
Corrected hunts on the HEAD snapshot (probe6, correctly-rounded decimal inputs):

- **Gaps:** 63/281 hundredths cases with decimal gap exactly 1.00 (full=2) emit
  gap `0.9999999999999999`/`…8` < thr 1.0 and fail (spot-checked through full
  `summarize_records`: ΔL0.6/ΔR−0.4 → G_R=G_S=False). No SUPPORT flip at full=2:
  SUPPORT-capable exactness forces fL=0.80∧fC=0.30 (ΔL1.6/ΔR0.6), which passes
  (gap=1.0 exactly); all dL≥1.6 grid failures have fR>0.30, so C already fails.
- **C_D:** 3/21 step-0.05 exact cases fail — fL=0.60 (fD0.40 vs thr
  0.39999999999999997), 0.70 (0.50 vs 0.49999999999999994), **0.85 (0.65 vs
  0.6499999999999999, SUPPORT-capable, sole failure, verdict flips)**. Direction is
  rounding-dependent (fL=0.80 gives thr 0.6000000000000001 and passes). Alt-full=3
  case above shows the same for C_D (and L) at a different denominator.
- Existing tests cover interior failures only (`test_exp6_analysis.py:483-504` gaps
  0.6<1.0; `:573-580` C_D 0.75>0.70) — no exact-boundary case; same class as
  audit-11 A11-03 / audit-16 boundary gap.

**Impact:** exact decimal equality is measure-zero on real data, but any real
SUPPORT/FAILURE call landing within 1 ulp of a G/C_D boundary is decided by binary
rounding, not the frozen rule. **Fix:** freeze a boundary policy (e.g. documented
relative tolerance, orchestrator-owned) applied at `:1743`/`:1761` (and audit L/C
neighbours), plus exact-boundary tests: G (1.6/0.6 pass; 0.6/−0.4 pass),
C_D (.85/.65 pass; .8/.6 pass), alt-full=3. Until then, report G/C_D values at full
float repr (already emitted) when within ~1e-9 of threshold.

## Fail-closed notes

- **VERIFIED:** missing paired diff/full → G pass False (`:1740-1741`); missing
  fD/fL → C_D False (`:1760-1762`); full ≤ 0 → `_ratio` None → C_D/L/C fail
  (`:753-756`). Missing diffpca-8 excludes the pair from Tier-1 (`:794-795`) rather
  than passing C_D.
- **INFERRED (code read, not full-run probed):** with full<0 the G threshold
  `0.5*full` is negative so G could pass arithmetically; D conjointly fails and
  UNTESTABLE precedes CONTROL-MATCH (`:1513`), so no SUPPORT/subtype effect. The
  G gate itself is not independently fail-closed on denominator sign.

## Claim summary

- **VERIFIED:** §9.5/9.6 constants, Tier-1 denominators, SUPPORT conjuncts, point
  operators (interior), no-clamp/data-relative C_D, F-CONTROL-MATCH mapping +
  precedence (64/64 exhaustive, grid 27/27 in failure cases), fail-closed None paths.
- **VERIFIED defect (MINOR):** exact-boundary float failures — C_D verdict-flipping
  at fL=0.85/fD=0.65 (and full=3 exact case); G flags wrong at exact boundary in
  63/281 grid cases (no SUPPORT-capable flip found at full=2).
- **INFERRED:** G denominator-sign asymmetry masked by D/UNTESTABLE precedence.
- **UNKNOWN:** whether the in-flight F7 version (still changing at 21:05, tests also
  rewritten) alters any of the above — re-run `m50_05_probe5/6.py` against the landed
  file; real-data G/C_D values.
