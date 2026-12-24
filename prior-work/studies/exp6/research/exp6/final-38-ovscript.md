# Final audit lens 38 — `overlap_analysis.py`: `selected_by_k` precedence + cone raw preference vs run11

Date checked: 2026-12-12. Scope: `scripts/overlap_analysis.py` selection/cone logic
against `reports/exp6-run11/overlap_summary.json` (anchor: k8 J recall 0.00701,
cone, gainaware). Read-only audit; run11 raw inputs (`subspaces.pt`,
`overlap_frames.pt`, `results.jsonl`) are not in this repo (`meta.run_dir` points
at the Kaggle outputs path), so full numerical re-execution is UNKNOWN — checks
below are static + internal-consistency of the published summary (executed).

Verdict: **PASS for run11 numbers, with latent precedence findings (non-blocking).**
The script's demotion of `subspaces.pt:selected_by_k` to tier 3 did not affect
run11 (tier 1 resolved every k), and cone headline is raw-atoms-only as frozen.

## 1. Selected-replicate precedence

Script chain (`scripts/overlap_analysis.py:16-25` docstring; `_resolve_selected`
`:510-707`):

| Tier | Source | Lines | Behaviour |
|---|---|---|---|
| 1 | `results.jsonl:selected` (unique `selected=True` per k, rep present) | 524-546 | wins; `converged` recorded, not gated |
| 2 | `training_log.json` recomputed best-converged-innerval (mirrors `select_restart`) | 549-572 | only for ks untouched by tier 1 |
| 3 | `subspaces.pt:selected_by_k` / `selected` mappings, then unique per-frame `selected=True` wrapper | 578-700 | malformed/missing explicit selection **fails closed** (`ValueError`) |
| 4 | smallest replicate, flagged `fallback_smallest_replicate…` | 702-706 | never silent (meta + warning `:1159-1162`) |

Why the tiers normally agree (VERIFIED): the runner computes selection once —
`selected_by_k[k] = select_restart(learned_fits_k)` (`src/bbq_jpp/exp6_runner.py:2952`,
def `:1264-1308`: converged pool else all, max `(best_innerval_fraction, -replicate)`)
— then derives `fit["selected"]` from it (`:2955-2958`), writes that dict into
`subspaces.pt:selected_by_k` (`:2199-2208`, payload `:2974-2978`) and
`training_log.json:selected_by_k` (`:2982-3035`). Tier-2 recomputation mirrors
this (`_best_innerval_fraction` `:491-507` vs runner `:1219-1240`: explicit best >
history max > final; pool/score `:561-568` vs `:1282-1291`). So in a complete run
all three sources name the same replicate and precedence is immaterial.

Run11 observed (VERIFIED from `overlap_summary.json:1153-1194`): every k resolved
at tier 1, `selection_source="results.jsonl:selected"` — k1 rep0 (not converged),
k2 rep1 (converged), k4 rep1 (not), k8 rep0 (converged), k16 rep1 (not). Tier 3
(`selected_by_k`) was therefore neither consulted nor validated in run11 (gated by
`remaining` at `:578`). Whether `selected_by_k` agreed in that run is UNKNOWN
(inputs absent); given the single-source derivation above, agreement is INFERRED
for a complete (non-crashed) run.

Findings (latent, none triggered by run11):

- **F38-A (low-medium) Tier-1 ambiguity fails soft, unlike tier 3.** If
  `results.jsonl` has 0 or ≥2 `selected=True` reps for a k, or the unique rep is
  absent from `subspaces.pt`, tier 1 silently falls through to tier 2/3/4
  (`:543-546`) with no warning. `exp6_analysis` instead marks such ks invalid
  (`none_selected`/`multiple_selected`, `exp6_analysis.py:436-443`). A truncated
  Phase-6 `results.jsonl` could thus be papered over by recomputation. Recommend:
  warn (or fail closed) when `results.jsonl` exists but is ambiguous for a k.
- **F38-B (low) No cross-tier conflict check.** When tier 1/2 wins, a disagreeing
  `selected_by_k` is never compared or reported; `meta` records only the winner
  (`selection_source`). A stale incremental `subspaces.pt` checkpoint (runner
  `:2212-2242`) disagreeing with final `results.jsonl` would pass silently.
  Recommend recording/checking loser disagreement in `meta.warnings`.
- **F38-C (low, by-design divergence) Non-converged selected frames are analysed.**
  Tier 1 accepts `selected` regardless of `converged` (flag preserved), whereas
  `exp6_analysis._learned_selection_info` requires converged for validity
  (`:417-443`). For overlap (descriptive over the selected frame) this is
  defensible and run11 correctly keeps k1/k4/k16 with `selected_converged=false`;
  just do not equate "selected" here with exp6_analysis "valid".
- **F38-D (info) `_best_innerval_fraction` is a near-mirror, not bit-exact.**
  Script requires finite non-bool numerics (`:493-507`); runner does
  `float(explicit)` for any non-`None` (`:1228-1230`). Identical on well-formed
  logs; differs only on malformed (NaN/str/bool) fractions.

## 2. Cone raw preference

Script: raw `*_atoms` (2 cols, valid d) → headline `raw_atoms`; raw absent/unusable
+ saved `Qv` 2 cols → diagnostic `qv_fallback` only; raw present with ≠2 cols →
skipped for cone, counted (`:899-916`, `:944-960`). Headline per (k, group) is
computed **only** over raw pairs; with none, `cone=null`,
`cone_reason="no_raw_atoms_qv_fallback_only"` (`:1009-1035`). Capture uses the raw
learned frame `q_raw` (`:931`, `:946`) via library `cone_capture_2atom`
(`src/bbq_jpp/overlap.py:947-1026`, exact NNLS) with local enumeration fallback
(`:128-161`, `:205-216`). This matches the frozen S3 raw-atom estimand; Qv-cone is
correctly quarantined (QR rotation changes the positive cone).

Run11 (VERIFIED, executed internal-consistency): all 20 (k × group) cone cells
have `cone_rays_source="raw_atoms"`, `cone_reason=null`, `n_raw_atoms=434`,
`n_qv_fallback=0`, `cone_qv_fallback=null`; `meta.cone_rays_source="raw_atoms"`,
counts `{raw_atoms: 8680, qv_fallback: 0}` (8680 = 5k × 4 groups × 434);
recomputed per-pair mean equals every headline `cone` to <1e-12.

## 3. Numeric anchors (run11)

- k8 J recall (VERIFIED): `by_k["8"]["J"].mean_recall = 0.007012903676851725`
  (rounds to 0.00701) = `mean_S 0.01402580735370345 / r_eff 2`, n=434, distinct=304
  (`overlap_summary.json:251-265`); per-pair mean reproduces it exactly;
  `max|recall − S/r_eff| = 0` over all 8680 per-pair records. k8 JPP recall
  0.0042065; k8 J_gainaware 0.0071917 (sensitivity only, see §4).
- k8 J cone (VERIFIED): 0.0011159306798038029 over 434 raw pairs (`:841-854`).
- Gainaware (VERIFIED): span aggregates present for `J_gainaware`/`JPP_gainaware`
  at every k, but all 10 gainaware null entries are
  `null_p=null, null_note="descriptive_only_not_computed"` (script `:1064-1078`,
  `:1216-1232`); gainaware cone headline is still raw-atom based (§2) — only the
  shared-null is suppressed, and `combined_primary` excludes gainaware (`:1079-1090`).

## Bottom line

`selected_by_k` is intentionally—and safely for run11—subordinate to
`results.jsonl`: all sources derive from one `select_restart` call, run11 used
tier 1 exclusively, and the k8 J 0.00701 recall / raw cone / gainaware-descriptive
pattern is exactly what the current script produces. Fix F38-A/B opportunistically
(warn on ambiguous `results.jsonl`, cross-check `selected_by_k` disagreements);
no re-run or number change is warranted for run11.
