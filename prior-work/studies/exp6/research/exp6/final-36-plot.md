# Lens 36 (FINAL AUDIT) — `scripts/plot_exp6.py` subset labelling post-F8 vs run11 plot files

Check date: 2026-12-12. Read-only audit; no source modified, no subagents.
Scope: Tier-1 primary-field selection, eval-secondary/per-category labelling,
per-category panel gate lines (residual from `m50-31-plot.md` 31-A), and whether
the committed run11 figures are faithful current-code renders of the run11
summary. Prior lens: `research/exp6/m50-31-plot.md` (audit-12 M2 / F8).

## Snapshot — VERIFIED

| File | Size | mtime (UTC) | SHA256 (first 16) |
|---|---|---|---|
| `scripts/plot_exp6.py` | 30,728 | 2026-12-09T15:06:04Z | `c194353178933a4b` |
| `tests/test_plot_exp6.py` | 8,614 | 2026-12-09T15:09:29Z | `bcb64165edf247e6` |
| `reports/exp6-run11/summary.json` | 351,916 | 2026-12-12T01:13:47Z | `6e42fd6b4588e4f1` |
| `reports/exp6-run11/curve.png` | 304,199 | 2026-12-12T01:15:28Z | `d2fbece6f683e3b0` |
| `reports/exp6-run11/curve.pdf` | 28,502 | 2026-12-12T01:15:30Z | `e85483cc76257ea4` |
| `reports/figures/exp6_curve.png` | 304,199 | — | `d2fbece6f683e3b0` (identical) |
| `reports/figures/exp6_curve.pdf` | — | — | `e85483cc76257ea4` (identical) |

- **VERIFIED.** `plot_exp6.py` hash/size/mtime are byte-identical to the final
  M50-31 snapshot (`m50-31-plot.md:10-13`: 30,728 bytes, 2026-12-09T15:06:04Z,
  `C1943531…`). No plot-code change has landed since M50-31; every M50-31
  residual therefore either persists verbatim or must be re-shown fixed by the
  run11 evidence, not assumed fixed.
- **VERIFIED.** Committed run11 PNG/PDF (and their `reports/figures/exp6_curve.*`
  copies embedded at `reports/06-minimal-subspace-curve.md:130`) are current-code
  renders of `reports/exp6-run11/summary.json`: re-rendering that summary with
  the snapshot code reproduced the PDF text exactly (1,458 extracted chars,
  identical strings, incl. the truncated denominators line) and the PNG to
  99.94% identical pixels (2,243 / 3,847,662 pixels differ by >30; mean abs
  diff 0.029 — antialiasing-edge scale). The 47-byte PNG size delta is
  metadata-scale. **INFERRED:** residual pixel delta is cross-environment
  rendering (fonts/antialiasing), not a different code path.
- **VERIFIED.** Working tree clean for all audited paths; plot code committed
  in `f0b591e` (F6–F10 fixes), run11 artefacts in `1faf9d3`.

## Verdict

**Tier-1 primary labelling is sound on the canonical run11 path; the M50-31
MAJOR residual (31-A) is still open and is manifested in the committed run11
figure.** The docstring contract (`plot_exp6.py:10-16`) holds for canonical
summaries — Tier-1 is primary, eval is labelled secondary descriptive,
thresholds are labelled Tier-1 gates in Panel 1/3 — but Panel 2 still draws
the pooled Tier-1 gate lines (0.80/0.30) unlabelled across an eval per-category
series, inviting exactly the gate misreading M2 was filed for. Remaining
M50-31 items (31-B…31-E) are unchanged in code; on run11, 31-B/31-C are latent
(canonical rows are homogeneous Tier-1), 31-D is partly manifested (line
bridging over null k=4, denominator truncation). 31-F is partially fixed:
M2 regression tests now exist and pass on targeted rerun (see 36-F).
**INFERRED:** none of this alters the run11 verdict numbers — report text
(`06-minimal-subspace-curve.md:132-134,150-154`) matches summary Tier-1 gates
exactly; the defects are figure-presentation/labelling, not verdict-changing.
But the figure must not be cited standalone as per-category gate evidence
until 36-A is fixed.

## What is sound (canonical path, run11) — VERIFIED

Executed against `reports/exp6-run11/summary.json` with snapshot code:

- **Writer contract.** `summarize_records` builds eval curve entries from
  `eval_pairs` and Tier-1 entries from `tier1_pairs`
  (`src/bbq_jpp/exp6_analysis.py:2712-2713`), enriches every legacy `curve`
  (eval) row with `f_pool_tier1`/`delta_pool_tier1`/`delta_full_pool_tier1`/
  `ci95_tier1`/`f_pool_eval`/`delta_pool_eval` — keys always set, values may be
  null (`:2718-2723`; `curve = curve_eval_entries`, `:2724`). Top-level
  `curve_tier1`/`curve_eval` also emitted (`:3325`); the plot ignores them
  (`plot_exp6.py:353-354` reads only `summary["curve"]`) with no loss here.
- **Tier-1 primary selection.** `_row_from` selects Tier-1 when its field is
  present even if null (`plot_exp6.py:304-307`); probe B re-executed today:
  `f_pool_tier1=None` + `f_pool_eval=0.9` → primary `f=None` (eval does not
  mask). Run11 rows (all 5 carry every Tier-1 key):

  | k | Tier-1 `f_pool_tier1` (primary) | eval `f_pool_eval` (secondary) | Tier-1 CI |
  |---|---|---|---|
  | 1 | null | null | null |
  | 2 | 1.0247 | 1.0840 | [0.8354, 1.1752] |
  | 4 | null | null | null |
  | 8 | 1.1561 | 1.2400 | [1.0236, 1.2755] |
  | 16 | null | null | null |

  Figure Panel 1 plots exactly these Tier-1 points/whiskers as primary and the
  eval points as the labelled grey dashed secondary (`:451-467`); Panel 3 bars
  are Tier-1 Δ₈=0.601 vs Δfull=0.520 labelled "(pool, Tier-1)" (`:629-652`).
  Matches report `06-minimal-subspace-curve.md:132-134` (Tier-1 f₂=1.025,
  f₈=1.156, n=128; eval f₂=1.084, f₈=1.240).
- **Labels.** Suptitle/panel title/ylabel/legend all carry Tier-1 primary +
  eval secondary descriptive + Tier-1/control + Tier-1 gates
  (`:428-432,439-443,451-466,486-488,570-590`); controls in run11 carry
  `subset='tier1'` and default Tier-1/control labels are correct — random
  f=0.00535, shuffled f=0.55415, diffPCA f=0.71861 (report §4 table agrees).
  Verdict textbox: FAILURE / F-CONTROL-MATCH / not STRONG, Δfull,pool 0.52,
  D gate PASS — consistent with summary gates.
- **Null primitives.** `_num` rejects bool/None/non-finite (`:53-60`);
  incomplete/reversed CI → None (`:81-83`); "not estimable" texts at k=1/4/16
  in the run11 PNG. At those k both subsets are null, so no masking is visible
  in run11 (probe B covers the divergent case).

## Findings

### 36-A — MAJOR (31-A residual, manifested in run11): unlabelled Tier-1 gate lines on eval per-category panel

**VERIFIED (code + executed figure probe + committed PNG inspection).**
Panel 2 plots `per_category` from the legacy curve rows — the **eval** series
(writer builds them per pair-set, `exp6_analysis.py:2707,2712`; plot comment
admits eval, `plot_exp6.py:606`). Series labelling is fixed
(`Gender_identity (eval)`, `Race_ethnicity (eval)`, `:608,616,617`), but the
panel still draws `TAU_L`/`TAU_C` hlines (`:612-613`) with **no text and no
legend entry** (executed probe on run11 summary: Panel-2 texts `[]`, legend
only the two eval categories; lines at y=0.8/0.3 present), in the same
green/red dashed styles as Panel 1's labelled Tier-1 gates. Neither line is a
per-category gate: L is pooled Tier-1 f₈≥0.80 (`SYNTHESIS-FREEZE.md:33`), C_R/C_S
are Tier-1 control means at k=8 (`:34`), and the actual per-category V gate is
Tier-1 f₈≥0.50 + Δfull_c>0 (`:65`, superseding `:36`). The V=0.50 line is not
drawn; the Tier-1 per-category series that could legitimately be gated
(`curve_tier1` k=8: Gender 1.3437 n=57, Race 1.0489 n=71) is in the summary but
ignored by the plot. In the committed run11 PNG both eval series sit above
0.80 at k=2 and k=8 (Gender 1.122→1.355, Race 1.056→1.157), so a reader
inevitably reads spurious "passes" of the pooled Tier-1 SUPPORT line across
all k on the wrong subset. **Fix (unchanged from M50-31):** remove both hlines
from Panel 2, or label them explicitly as pooled Tier-1 gates not applicable
to the displayed eval series — preferably plot the Tier-1 `curve_tier1`
per-category series with the V=0.50 line and demote eval to secondary.

### 36-B — MINOR (31-B, latent on run11): suptitle contradicts "descriptive ONLY" in eval-fallback

**VERIFIED (executed today).** Suptitle is `"(learned, pooled, {primary_subset}
primary)"` (`:439-443`); eval-fallback renders "…(learned, pooled, eval
primary)" while title/legend/textbox say "eval descriptive ONLY"
(`:431,454,562,577-578`), contradicting the docstring (`:14-15`). Not
manifested in run11 (Tier-1 present; suptitle correctly reads Tier-1 primary).
**Fix:** suptitle reuses `primary_label` wording.

### 36-C — MINOR canonical / MAJOR contract (31-C, latent on run11): per-field & per-row subset mixing

**VERIFIED (executed probes today, identical to M50-31).** `_row_from` selects
subsets independently per field (`:304-307`):

- Probe A: `f_pool=0.5` + `ci95_tier1=[0.8,0.9]` (no `f_pool_tier1`) → point
  f=0.5 (eval) with Tier-1 whiskers (0.8,0.9), `subset_primary="eval"` yet
  `has_tier1=True` (`:321-322`). One point mixes subsets under one label.
- Probe C: `delta_pool_tier1` present, `delta_full_pool_tier1` absent →
  Tier-1 Δ=1.53 paired with eval Δfull=1.8, both labelled Tier-1 in Panel 3.
- Heterogeneous rows: `primary_is_tier1 = any(...)` (`:426`) labels the whole
  primary line Tier-1; executed probe (k=2 Tier-1 0.3, k=8 eval-fallback 0.88)
  draws both points on the single "learned Tier-1 (pooled) f_k — primary" line.

Canonical summaries set all Tier-1 keys on all rows (`exp6_analysis.py:2718-2723`),
and run11 does too, so canonical impact is nil; the docstring claim "Every
series is labelled by subset" (`:15-16`) remains false for partial rows.
**Fix:** one coherent subset per row (Tier-1 f present ⇒ Tier-1 for
f/CI/Δ/Δfull, missing ⇒ null); figure-level Tier-1 label only if all rows Tier-1.

### 36-D — MINOR (31-D, partly manifested in run11): null-rendering gaps

- **VERIFIED in run11 figure:** primary, eval-secondary and per-category lines
  connect the only finite points (k=2→k=8) straight across null k=4
  (`:450,457`; executed line ydata `[1.0247, 1.1561]`). The CI band correctly
  breaks (adjacent pairs only, `:469-472` — hence no band in run11), so the
  line visually asserts interpolation the band refuses. Same bridging in
  Panel 2. Fix: break lines at null k (NaN segments).
- **VERIFIED dead collector:** `not_estimable_ks` appended (`:533,538,543`),
  never displayed; null-k texts (`:540-541`) do not name subset/quantity.
  In run11 both subsets are null at k=1/4/16, limiting misread risk.
- **VERIFIED denominator truncation (executed + PNG):** `_denominators_text`
  hard-cuts at 180 chars (`:388-396`); on run11 it ends `…n_clusters_control=1`
  and hides `n_pairs_tier1=128`, `n_pairs_eval=256`, `n_pairs_control=128` —
  the exact subset denominators. The textbox also visually overflows the axes
  in the committed PNG (PDF text remains extractable).
- **VERIFIED (code):** control scatter/q95 markers have no legend handle or
  subset label (`:510-529`); " q95" annotation omits n/method (analysis uses
  max below 10 replicates, freeze `:69`).

### 36-E — MINOR (31-E, manifested in run11): threshold scope annotations

Panel-1 texts/legend and Panel-3 D-floor text now say "Tier-1 gate"
(`:485-488,586-587,645`) — verified in run11 PDF text. Residuals: gates apply
at k=8 only (freeze `:32-34`) but lines span all k; the k=8 vline (`:483`) is
unlabelled; D-floor text omits the CI>0 conjunct and pooled-Δfull scope
(freeze `:32`). **VERIFIED (PNG inspection):** in the run11 PNG the right-side
"Tier-1 gate SUPPORT tau_L = 0.80" text is partly obscured behind the legend
box, and the k=16 "not estimable" text strikes through the control-cap label —
cosmetic but gate-text legibility is the point of the label.

### 36-F — 31-F partially fixed: M2 regression tests exist; one flaky first-run failure

**VERIFIED.** `tests/test_plot_exp6.py:137-231` (mtime 3.4 min after the
M50-31 snapshot) adds `_tier1_differing_summary` (eval≠Tier-1 values) plus
`test_row_from_uses_tier1_fields_when_present`,
`test_tier1_primary_curve_labelled_and_eval_secondary`,
`test_eval_fallback_curve_labelled_descriptive_only` — the audit-12 required
regression shape. Execution 2026-12-12: full-file run 7 passed / 1 failed
(`test_support_case_renders_png_and_pdf`: CLI returned 2, `Errno 2 …/figs/curve.png`);
targeted rerun of that test + the 3 M2 tests: **4 passed** (58.6s). Every test
has now passed at least once; no deterministic failure reproduced.
**UNKNOWN:** root cause of the single first-run `Errno 2` (render does
`mkdir(parents=True, exist_ok=True)` before save, `:661-668`; **INFERRED**
transient environment/parallelism flake). Coverage gaps remain: no test
asserts Panel-2 gate-line labelling (36-A), suptitle fallback wording (36-B),
heterogeneous-row labelling (36-C), denominator truncation (36-D), or
line-breaking at null k.

### 36-G — MINOR adjacent (not `plot_exp6.py`): run11 `curve.csv` is unlabelled eval data

**VERIFIED.** `render()` writes only `curve.png/pdf` (`:658-674`). The
companion `reports/exp6-run11/curve.csv` is written by
`exp6_analysis.py:3450-3471` from legacy `f_pool`/`ci95`/`delta_pool`/
`delta_full_pool` — i.e. the **eval** entries (`:2724`) — under generic headers
with no subset column. Run11 `curve.csv` k=8 `f_pool=1.2400`,
`delta_full_pool=0.5813` are eval values, while the same-directory figure's
primary is Tier-1 (1.1561 / 0.5199). Joining CSV to figure by k silently mixes
subsets. Fix: add `subset` column or emit Tier-1/eval columns in `curve.csv`.

## UNKNOWN / defensive edges

- **UNKNOWN:** whether any producer emits `curve_tier1`-only summaries
  (plot reads only `summary["curve"]`, `:353-354`); no loss canonical/run11.
- **INFERRED:** if `f_pool_eval` were absent on a Tier-1-shaped row, `f_eval`
  falls back to `f_pool` (`:287`) and the "eval secondary" would duplicate
  Tier-1; canonical/run11 rows always carry `f_pool_eval`.
- **UNKNOWN:** cause of the one-off pytest `Errno 2` (36-F); recommend a clean
  full-file rerun in CI before citing the plot tests as green.

## Bottom line

Post-F8 Tier-1 primary-field labelling is **VERIFIED correct and faithfully
rendered in the committed run11 PNG/PDF** (and identical report copies). The
panel-2 unlabelled pooled-Tier-1 gate lines on the eval per-category series
(36-A, ex-31-A) remain **open and visible in the run11 figure** and should be
fixed (remove/relabel, ideally Tier-1 per-category + V=0.50) before the figure
is used as standalone gate evidence; 36-B…36-G are latent/minor or adjacent
and do not change the run11 verdict numbers.
