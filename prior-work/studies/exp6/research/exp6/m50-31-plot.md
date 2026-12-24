# Lens 31 — `scripts/plot_exp6.py` subset labelling (audit-12 M2 / F8)

Check date: 2026-12-09. Read-only audit; no source modified, no subagents.
Scope: tier1-vs-eval curve fields, threshold annotation honesty, null rendering.

## Snapshot (F8 in flight — file changed during audit)

- **VERIFIED.** First read: `plot_exp6.py` mtime 2026-12-09 20:32:49 local
  (15:02:49 UTC), 30,491 bytes. It changed mid-audit (F8 edits landing):
  final snapshot mtime **2026-12-09 20:36:04 local (15:06:04 UTC)**, 30,728 bytes,
  SHA256 `C194353178933A4B35BBF1B90FC11E492A31A38490949AE9536C0D3FD236D795`,
  698 lines. HEAD `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`; working-tree diff
  vs HEAD +136/−24 (uncommitted). All line refs below are the final snapshot.
- **VERIFIED (fixed during audit, present in final snapshot):** legend threshold
  handles now carry "Tier-1 gate" prefixes (`plot_exp6.py:586-587`); main title is
  subset-specific incl. "thresholds Tier-1 gates" (`:572-581`); ylabel carries
  `{primary_subset}` (`:570`); per-category series labelled eval
  (`:608,616,617`); Panel-3 bar labels/title/ylabel carry `{primary_subset}` and
  D-floor text "Tier-1 gate D floor 0.25" (`:629,632,645,651,652`).
  Findings below are residuals **after** those fixes.

## Verdict

**M2 substantially fixed on the canonical path; NOT fully closed** — 1 MAJOR
residual (unlabelled Tier-1 gate lines on the eval per-category panel),
per-field/per-row subset mixing on non-canonical rows, a suptitle contradiction
in the eval-fallback case, and null-rendering gaps (dead `not_estimable_ks`,
lines bridging null k, silent denominator truncation hiding Tier-1 n).
No fabricated CI found; tier1-null is correctly not masked by eval.

## What is sound (canonical path) — VERIFIED

- Writer contract matches: `exp6_analysis.summarize_records` builds eval curve
  rows from `eval_pairs` and Tier-1 entries from `tier1_pairs`
  (`src/bbq_jpp/exp6_analysis.py:2201-2202`), then enriches **every** eval row
  with `f_pool_tier1/delta_pool_tier1/delta_full_pool_tier1/ci95_tier1/
  f_pool_eval/delta_pool_eval` (`:2203-2213`; keys always set, values may be null).
  Controls are computed from `tier1_pairs` (`:2295-2297`).
- `_row_from` selects Tier-1 as primary when the field is *present*, even when
  null (`plot_exp6.py:304-305`); executed probe B: `f_pool_tier1=None` +
  `f_pool_eval=0.9` → primary `f=None` (eval does not mask a non-estimable
  Tier-1 value). Probe D: Tier-1 f present, Tier-1 CI absent → `ci=None`
  (eval CI not substituted). Both match the docstring contract (`:265-275`).
- Secondary eval series is labelled descriptive (`:466`); eval-fallback primary
  is labelled "descriptive ONLY" in legend/title/textbox (`:431,454,562,577-578`);
  controls labelled Tier-1/control (`:492-494`), with explicit `subset=="eval"`
  override (`:516-519`) — canonical entries carry no `subset` key, so the
  Tier-1/control default is correct for canonical summaries.
- Null primitives: `_num` rejects bool/None/non-finite (`:53-60`); incomplete or
  reversed CI → `None` (`:81-83`); CI band/whiskers conditional on finite point +
  valid CI (`:469-477`); "not estimable" texts for missing curve/CI/per-category/
  Δ (`:540-548,610,648-649`); missing-control notes (`:502,524`); `_fmt` →
  "not estimable" (`:399-400`). Consistent with audit-12's null verdict
  (`audit-12-scripts.md:73`).

## Findings

### 31-A — MAJOR (residual M2): Tier-1 gate lines drawn unlabelled on eval per-category panel

**VERIFIED.** Panel 2 plots `per_category` from the legacy curve rows, which the
writer builds from the **eval** set (`exp6_analysis.py:2171-2183,2201`; plot
comment admits this, `plot_exp6.py:606`). The series is now labelled eval
(`:608,616,617`), but the panel still draws `TAU_L`/`TAU_C` hlines (`:612-613`)
with **no text, no legend entry** (executed `build_figure` probe: per-cat axes
texts `[]`, legend only `['Gender (eval)']`), in the same colours/styles as the
labelled Tier-1 gates in Panel 1. Neither line is a per-category gate: L is
pooled Tier-1 `f8 ≥ 0.80` only (`exp6_analysis.py:1729`; freeze §4,
`SYNTHESIS-FREEZE.md:32-34`), C_R/C_S are Tier-1 control means at k=8
(`exp6_analysis.py:1736-1737`), and the actual per-category (V) gate is Tier-1
`f8 ≥ 0.50` (`:1771`; raised threshold `SYNTHESIS-FREEZE.md:65`) — which is not
drawn. **INFERRED impact:** a reader can read eval per-category crossings of
0.80/0.30 as gate passes — the exact misreading M2 was filed for.
**Fix:** remove both hlines from Panel 2, or label them explicitly as pooled
Tier-1 gates not applicable to the displayed eval series (and preferably draw
the tier1 top-level `curve_tier1` per-category series with the V=0.50 line).

### 31-B — MINOR: suptitle contradicts "descriptive ONLY" in eval-fallback case

**VERIFIED (executed).** Suptitle is `"(learned, pooled, {primary_subset}
primary)"` (`plot_exp6.py:439-443`); with no Tier-1 fields it renders
"…(learned, pooled, eval primary)", while the panel title, legend and textbox
say "eval descriptive ONLY" (`:431,454,562,577`). The docstring itself promises
eval is "descriptive ONLY" when no Tier-1 fields are present (`:14-15`).
**Fix:** suptitle should reuse `primary_label` wording, e.g. "eval descriptive
only (no Tier-1 curve fields)".

### 31-C — MINOR canonical / MAJOR contract: per-field and per-row subset mixing

**VERIFIED (executed probes + code).** `_row_from` selects subsets independently
per field (`plot_exp6.py:304-307`):

- Probe A (CI-only Tier-1): `f_pool=0.5, ci95_tier1=[0.8,0.9]` (no
  `f_pool_tier1`) → point `f=0.5` (**eval**), whiskers `(0.8,0.9)` (**Tier-1**),
  `subset_primary="eval"`, yet `has_tier1=True` (`:321-322`). One plotted point
  mixes subsets under a single label.
- Probe C (Δ mix): `delta_pool_tier1` present, `delta_full_pool_tier1` absent →
  `delta=1.53` (Tier-1) with `delta_full=1.8` (**eval** fallback), both labelled
  "Tier-1" in Panel 3 (`:629,632`) whenever any row has Tier-1 f.
- Heterogeneous rows: `primary_is_tier1 = any(...)` (`:426`) labels the whole
  primary line Tier-1 (`:452,457-459`) although rows lacking `f_pool_tier1` fall
  back to eval on the same line; per-row `subset_primary` (`:322`) is never used
  per point. `_full_delta` likewise takes the first row's selected `delta_full`
  (`:374-380`).

Canonical summaries set all Tier-1 keys on all rows (`exp6_analysis.py:2205-2212`),
so canonical impact is low; but the docstring claim "Every series is labelled by
subset" (`plot_exp6.py:15-16`) is false for partial/non-canonical rows.
**Fix:** choose one subset per row coherently (Tier-1 f present ⇒ Tier-1 for
f/CI/Δ/Δfull, missing ⇒ null, no per-field eval fallback); label the figure
Tier-1 only if *all* rows are Tier-1, otherwise split or mark fallback points.

### 31-D — MINOR: null-rendering gaps

- **VERIFIED dead collector:** `not_estimable_ks` is appended (`:533,538,543`)
  and never read/displayed. Null k's appear only as rotated per-point text
  (`:540-541`) which does not say *which* subset/quantity (Tier-1 f) is null;
  when Tier-1 f is null but eval f exists, the grey secondary eval point/line is
  the only visible point at that k (`:460-467`) — **INFERRED** misread risk.
- **VERIFIED line bridging:** primary line plots only finite points concatenated
  (`:450,457`), connecting across null k, while the CI band correctly breaks
  between adjacent-only pairs (`:469-472`). (Same defect previously noted at
  `research/exp6/r3-r6-analysis.md:151`.)
- **VERIFIED control scatter/q95 labelling:** replicate scatter and the "v" q95
  marker have no legend handle and no subset label (`:510-529`); if the control
  mean `f` is null, scatter/tail are still plotted with no legend entry (only a
  mean-null note, `:524`). The " q95" annotation does not disclose n or method;
  analysis uses max instead of q95 below 10 replicates
  (`exp6_analysis.py:1048-1056`) — **INFERRED** minor mismatch.
- **VERIFIED (executed) denominator truncation:** `_denominators_text` hard-cuts
  at 180 chars with no marker (`plot_exp6.py:388-396`). On a canonical-shaped
  denominators dict (`exp6_analysis.py:2616-2645`) the output ends mid-key
  (`…n_clust`) and **hides `n_pairs_tier1` and `n_pairs_eval`** — the exact
  subset denominators (both keys shown: `False`/`False` in probe).

### 31-E — MINOR: threshold scope annotations incomplete

**VERIFIED fixes:** Panel-1 line texts (`:485-488`) and legend (`:586-587`) now
say "Tier-1 gate …"; Panel-3 D-floor text likewise (`:645`).
Residuals: (i) gates apply at k=8 only (L `exp6_analysis.py:1729`; C `:1736-1737`;
D = Tier-1 pooled Δfull ≥0.25 **and** lower CI >0, `:1828-1831`,
`SYNTHESIS-FREEZE.md:32`), but lines span all k and the k=8 vline (`:483`) is
unlabelled; D-floor text omits the CI conjunct and pooled-Δfull scope, and in
eval-fallback it sits in a panel titled "(eval)" (`:651`) — **INFERRED**
adjacent-contradiction risk. (ii) Tier-1 gate lines remain drawn across the
descriptive eval curve in fallback mode; titles disclose this (`:578`), so this
meets audit-12's labelling alternative (`audit-12-scripts.md:54`) but a
"not applicable to displayed series" qualifier is absent.

### 31-F — MINOR: no regression test guards the F8 subset fix

**VERIFIED.** `tests/test_plot_exp6.py` fixtures carry no Tier-1 fields
(`:18-55,58-83`) and all five tests are render/smoke only (`:95-134`); no test
asserts primary-field selection, eval-secondary labelling, threshold text, or
tier1-null-not-masked. Audit-12's required regression ("eval and Tier-1 values
differ; assert selected fields/labels", `audit-12-scripts.md:54`) is still absent
in this snapshot.

## UNKNOWN / defensive edges

- **UNKNOWN:** `_curve_rows` reads only `summary["curve"]` (`plot_exp6.py:353-354`);
  the canonical summary also carries top-level `curve_tier1`/`curve_eval`
  (`exp6_analysis.py:2706-2708`), which the plot ignores. No loss for canonical
  (enriched) summaries; whether any producer emits curve_tier1-only summaries
  was not established (`research/exp6/p7-report-notes.md:29` lists `curve_tier1`
  as expected input). **INFERRED** minor defensive gap.
- **INFERRED:** if `f_pool_eval` is absent, `f_eval` falls back to `f_pool`
  (`plot_exp6.py:287`); on a Tier-1-shaped row (where `f_pool` *is* Tier-1) the
  "eval secondary" line would silently duplicate Tier-1 values. Canonical eval
  rows always carry `f_pool_eval`, so canonical impact nil.
- **UNKNOWN:** whether F8 edits continued after the 15:06:04 UTC snapshot above;
  re-audit required if the file's mtime/hash moves again before commit.
