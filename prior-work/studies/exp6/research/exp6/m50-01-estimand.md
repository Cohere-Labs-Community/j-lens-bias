# M50-01 — Estimand audit: primary absolute-transfer vs secondary debias (§9.1)

Check date: 2026-12-09. Auditor: subagent (read-only; no source edits).
Scope: `research/exp6/SYNTHESIS-FREEZE.md` §9.1 (line 62) vs oriented-effect code in
`src/bbq_jpp/exp6_analysis.py`; cross-checks in `research/exp6/w1-08-estimand-power.md` §3.3,
`tests/test_exp6_analysis.py:253-334`, and runner clean-record semantics
`src/bbq_jpp/exp6_runner.py:2412-2436`.

## Concurrent-edit record (F7 warning)

- At first read (~2026-12-09T15:02Z) and at every re-check through close
  (last: 2026-12-09T15:19Z): `exp6_analysis.py` length 126054,
  mtime **2026-12-09T08:29:38.6340467Z**, SHA256
  `1CA911FF1909079A82D405763A2AD7BD8545504AA7A44E81EDD445096B6D862B` — **unchanged
  during the audit window** (VERIFIED). Line citations below are against that hash.
- `SYNTHESIS-FREEZE.md`: length 17347, mtime 2026-12-09T08:50:35.8457155Z (VERIFIED).

## Verdict

**CONDITIONAL PASS.** 0 BLOCKING, 1 MAJOR, 4 MINOR.
The **primary** absolute-transfer estimand, its sgn=0 exclusion, and both-direction
per-pair averaging are implemented faithfully and the Tier-1 gate path is protected
by complete-case selection. The **secondary debias** per-pair formula is also correct
where defined, but (MAJOR-1) its population is silently coupled to the primary's
sgn=0 exclusion, contrary to the literal §9.1 secondary definition. Remaining
findings affect only the reported secondary/Tier-2 curves, never gates.

## VERIFIED correct

- **V1 PRIMARY formula** (`exp6_analysis.py:496-511`): `base_clean`/`source_clean`
  looked up by `base_key`/`source_key` in the clean map (`:457-460`),
  `sgn = +1 if source_clean-base_clean > 0 else -1` after an exact-zero check
  (`:504-510`), `delta_dir = sgn*(margin_fixed-base_clean)` (`:511`). Exactly
  freeze §9.1 line 62 / docstring `:25-36`. Perfect transfer ⇒ per-pair
  Δ_full = |G_p| (probe P1).
- **V2 SECONDARY debias coefficients** (`:449-451`, `:512`): −1 for
  `neg_to_nonneg` (neg base), +1 for `nonneg_to_neg` (nonneg base), applied to the
  same F-change — freeze §9.1 / w1-08 §3.3 (w1-08:71). Identity (probe P1):
  per pair with G≠0 and both directions present, Δ^deb = −sign(G)·Δ^primary;
  perfect transfer gives Δ^deb_full = −G_p (w1-08:73).
- **V3 Per-pair averaging** (`:530-538`): directions averaged **within replicate**
  first; a replicate missing either direction is excluded and counted
  (`incomplete_direction_replicates`, `:533-534`). Replicate collapse happens
  after (`:608-636`: selected rep for learned α=1, mean otherwise) — correct order.
- **V4 G_p** (`:560-570`, reported `:649-650`): `F_clean(nonneg) − F_clean(neg)`,
  matching w1-08:73 and §9.1 "Per-pair clean gap G_p reported".
- **V5 Debias never gates**: `_delta_deb` is consumed only by `curve_debias`
  (`:2216-2259`); all gates use primary `_delta` (`:1634-1646`). Signed ratio
  `_ratio_signed` (`:759-762`, None only at denominator 0) is the right choice
  here — primary `_ratio` (`:753-756`, denominator ≤0 ⇒ None) would wrongly void
  the debias curve whenever mean G>0.
- **V6 Tier-1 protection**: complete-case intersection (`:771-802`, esp.
  `:781-795` incl. zero/missing clean gap) guarantees identical pair sets for
  numerator/denominator of every Tier-1 k=8 fraction, primary and debias alike.

## Numeric probes (executed, explicit-F fixtures via test builder)

- **P1 sweep** (t=0.37 toward source): (F_neg,F_nonneg) =(1,−1),(−1,2),(2,−1),
  (−2,−1),(0.3,0.4) ⇒ primary = t·|G| and debias = −t·G in all cases, to 6dp;
  full-transfer rows give primary |G|, debias −G.
- **P2 sgn=0**: cleans (0.5,0.5), edited (0,1): hand debias = (−1·−0.5 + 1·0.5)/2
  = **+0.5**, but code returns debias `None` (primary `None` correct) with
  `zero_orientation_records=4`. → MAJOR-1.
- **P3 mixed-G pooling**: pair A (G=+3, learned t=0) + pair B (G=−3, t=1),
  both perfect full: pooled primary full=3.0, k8=1.5, f=0.5 (sane); pooled
  debias full=**0.0**, k8=1.5, f_deb=`None`. → MINOR-1.
- **P4 missing direction**: learned8 nonneg record removed ⇒ pair Δ=`None`,
  `incomplete_direction_replicates=1` (correct), **but** `directed_deltas`
  still carries neg=2.5. → MINOR-3.
- **P5 incomplete replicate asymmetry**: random rep0 complete (Δ0), rep1
  neg-only (directed +2): pair random8=0.0 (rep0 only, correct), but
  `directed_deltas` neg=**1.0** (rep1 pollutes), nonneg=0.0. → MINOR-3.
- Existing tests: 4 passed (`-k "orientation or perfect_transfer or
  zero_orientation or missing_direction"`, PYTHONPATH=src). Note
  `test_zero_orientation_excluded_and_counted` (`tests/...:308-317`) asserts
  debias `None` at G=0 — it enshrines MAJOR-1 rather than testing §9.1 literally.

## Findings

### BLOCKING — none
No defect found that changes the primary Tier-1 gate estimand on
runner-generated records (runner direction semantics VERIFIED consistent:
`exp6_runner.py:2419-2421` direction from base polarity, clean emitted per
member `:2431-2436`).

### MAJOR-1 — sgn=0 exclusion (and missing-source gate) silently applied to debias
Freeze §9.1 (line 62) attaches "sgn=0 excluded+counted" to the **primary**
definition; the secondary sentence defines Δ^deb solely by direction-fixed
coefficients on F-changes, with no sgn condition (w1-08 §3.3/§3.6 inclusion has
no G≠0 requirement). Code computes Δ^deb only **after** both the
missing-source `continue` (`exp6_analysis.py:500-503`) and the gap==0
`continue` (`:504-507`); `delta_deb` first appears at `:512`. Probe P2 shows a
pair whose debias is arithmetically well-defined (+0.5) returning `None`.
Impact: mandatory secondary curve's population differs from the literal frozen
definition. Numerically likely negligible today (exact float ties are rare;
runner stores full-precision floats, `exp6_runner.py:711`), and the
missing-source coupling is pair-level harmless (the mate direction needs the
same item as base, so the pair fails anyway) — but the sgn=0 coupling is
structural and test-enshrined. Fix: compute the debias bucket from base_clean
alone before the sgn/source gates (keep primary gating), **or** amend §9.1 to
state debias inherits the exclusion; update `tests/...:316` either way.

### MINOR-1 — Signed pooled debias ratio has no near-zero guard
`_ratio_signed` (`:759-762`) + `curve_debias` (`:2235-2238`, `:2252-2256`):
when −G_p signs mix across pairs (w1-08 §3.4/§5.5 anticipates ~47% opposite
signs), Δ^deb_full can cancel to ≈0 and f_deb becomes arbitrarily large;
exact 0 safely yields `None` (P3), near-0 does not. Denominator Δ^deb_full is
printed alongside, and the curve never gates, hence MINOR. Recommend a
small-denominator flag/suppression (cf. w1-08 §7 θ_full floor) in reporting.

### MINOR-2 — Pooled curves use arm-specific pair/category sets; no n on debias curve
`_pooled` (`:742-749`) filters `None` per getter and silently drops a category
with no values for that arm (pooled = mean of remaining category means).
`curve_debias` (`:2222-2225`) pools full and learned independently over
eval/Tier-1 sets, so f_deb at k≠8 (Tier-1) or on eval can mix pair sets and
category weights; entries (`:2239-2259`) carry no `n_pairs`. Tier-1 k=8 is
protected by V6. Recommend per-arm n (num/den, per category) and same-set
restriction for the ratio.

### MINOR-3 — `directed_deltas` bypasses both-direction completeness (Tier-2 per-direction)
`_collapse_directed` (`:541-554`) collects any replicate containing the
direction, with no completeness filter (contrast `:533-534`); per-direction
f8 (`:2343-2374`) pools these with per-arm availability, and its
`n_pairs_tier1` counts only learned8 presence (`:2360-2363`) while
full/random/shuffled denominators use their own sets. Probes P4/P5: values
survive pair exclusion and incomplete replicates pollute one direction only.
Mandatory Tier-2 disclosure (§10) can therefore differ from pair-consistent
directed means; never gates. (Related: learned α≠1 directed collapse takes
per-direction medians `:552-553`, which need not average to the pair median.)
Recommend collapsing directed values only from complete replicates, or
labelling them record-level with per-arm×direction n.

### MINOR-4 — G_p provenance differs from sgn provenance; zero-count units differ
G_p (`:563-570`) is derived from clean records' **direction labels** (last
match wins), independent of the base/source keys that drive sgn
(`:457-460`, `:496-510`); validation does not tie direction↔base polarity
(`:261-263` enum only; clean conflicts checked per base_key `:348-355`).
Runner data is consistent (above), so generated-data impact is nil, but the
analysis alone cannot detect a direction/key mismatch — G_p could report the
wrong sign (or Tier-1 `zero_clean_gap`, `:784-785`) while primary sgn is right.
Separately, `zero_orientation_records` counts directed records across all
arms×replicates (P2: 4 for one pair) whereas Tier-1 `zero_clean_gap` counts
control pairs; eval-only G=0 pairs get no pair-level count in
`denominators.exclusions` (`:2666-2674`). Recommend deriving G_p from
`clean_map` via the pair's member keys (or asserting consistency) and emitting
an explicit `n_pairs_G0`.

## Residual notes (faithful to freeze, not code deviations)
- Exact-equality zero check (`gap == 0.0`, `:505`) with `sign` otherwise
  (`:510`) is a faithful `sign()`; near-zero gaps flip sgn by design. Any
  tolerance band would be a freeze amendment, not a bugfix.
- Global `base_key` keying of `clean_map` (`:457-460`) assumes globally unique
  item keys; conflicting margins per key fail closed in validation
  (`:348-355`). Assumption holds for runner records.
