# AUDIT lens 7 (M50-07) — Tail gate T + STRONG extras in `exp6_analysis.py`

Check date: 2026-12-09. Scope: freeze `SYNTHESIS-FREEZE.md` §9.8–9.9 (lines 69–70)
(+ §4 STRONG line 38, §9.4 line 65) vs `src/bbq_jpp/exp6_analysis.py`, re-probing
`audit-11-analysis-gates.md` A11-01 and the degenerate block. Read-only; no subagents.

## Snapshot / mtimes (F7 in flight — load-bearing)

All line citations and probe results below are against the snapshot below, **not**
whatever F7 lands later. The file changed under this audit (see last row).

| File | Bytes | mtime (2026-12-09 +05:30) |
|---|---|---|
| `src/bbq_jpp/exp6_analysis.py` at audit start (~20:33–20:49) | 126,054 | 13:59:38.634 |
| `research/exp6/SYNTHESIS-FREEZE.md` | 17,347 | 14:20:35.845 |
| `research/exp6/audit-11-analysis-gates.md` | 12,413 | 20:27:49.381 |
| `tests/test_exp6_analysis.py` | 54,645 | 14:00:26.427 |
| `exp6_analysis.py` recheck 20:54:14 (F7 actively editing) | 126,800 | **20:54:02.660** |

At 20:54 `_build_pair_table` was mid-rename to `_build_pair_table_impl`
(`exp6_analysis.py:454`, callers `:1631,:2789`, no wrapper yet), so a targeted
pytest run at that moment failed 5/5 selected tests with `NameError`. That is a
transient in-flight state, **not** a finding against the settled snapshot; F7
must be re-audited (or at least re-run) once it lands. Probe scripts (outside Git):
`%TEMP%\opencode\m50_07_probes.py`, `m50_07_probes2.py`, run with
`PYTHONPATH=D:\test2\src` against the 13:59:38 snapshot.

## Verdict

**CONDITIONAL PASS for complete-data wiring; two completeness defects remain open.**
Tail-gate arithmetic, fragile-flag STRONG withholding, degenerate block, and
`_strong_keys` coverage are VERIFIED on complete fixtures. A11-01 is CONFIRMED
and strengthened (causal flip), and the same available-case flaw exists in the
tail gate's per-replicate pooling (new, M50-07-B). STRONG from this snapshot
must not be published unless every counted replicate is Tier-1-complete (or the
missing-cell disposition is frozen and implemented).

## Findings

### A. MEDIUM, gates STRONG — A11-01 confirmed causally (per-restart completeness)

Freeze §9.9: "all converged restarts' k=8 f (control subset) ≥ 0.50 point"
(`SYNTHESIS-FREEZE.md:70`). Code pools each converged restart over Tier-1 pairs
via `_pooled` (`exp6_analysis.py:2069-2077`), which averages *available* values
per category and pools over *available* categories (`:735-750`). The only
completeness check is "every restart's fraction is not None" (`:2078-2083`) —
no per-restart pair/category count is required or emitted.

Executed probes (24-pair heterogeneous STRONG base, `make_large_dataset`):

- **P-S1a (complete weak restart blocks):** set converged non-selected rep1
  Δ=0.2 on template-1 pairs (Δ=1.92 template-2, unchanged). Result:
  `SUPPORT (point-gate, preliminary)`, `strong=False`,
  `all_converged_restarts_f8_ge_0_50=False`, rep1 f8 = **0.4818** (<0.50);
  all other STRONG components True — the extra is the sole blocker. Threshold
  wiring itself works.
- **P-S1b (deleting the weak cells unblocks STRONG):** same records minus rep1
  template-1 rows (12/24 Tier-1 pairs gone for rep1). Result:
  **`SUPPORT-STRONG`, `strong=True`**, rep1 f8 = **0.8727** (template-2 only),
  Tier-1 n still 24, selected-rep primary unchanged. Deleting evidence flips
  the verdict — the exact fail-open A11-01 described, now causal.
- **PX1 (single-category restart passes):** rep1 Gender Δ=0.0 / Race Δ=1.8
  complete → f=0.4091, STRONG withheld. Delete rep1 Gender rows → pooled over
  Race alone, f=0.8182, **`strong=True`**. `_pooled`'s available-category
  pooling (`:747-750`) means a restart evidenced in one category only can
  satisfy an extra the freeze phrases over the control subset.
- **P-S1c (zero-cell contrast fails closed):** add a converged rep3 present
  only on eval-only pairs → `converged_restarts_f8_k8["3"]=None` →
  `all_converged_ge=False`, STRONG withheld. So the check catches *absent*
  restarts but not *partial* restarts — completeness is enforced only at the
  ratio-None level.

Output disclosure: `strong_components` keys contain no per-restart n/missing
count (keys enumerated in probe output). **Recommended fix** (unchanged from
A11-01, still not implemented in this snapshot): require each converged
restart's per-category Tier-1 count to equal the Tier-1 count, emit
per-restart n, else `all_converged_restarts_f8_ge_0_50=False`; add the
P-S1b/PX1 regressions. Disposition of the exact missing-cell rule is INFERRED
from §9.9 + §9.4 ("missing control conditions → respective gate fails",
freeze:65) — that inference is the fail-closed reading; the current
available-case reading is not defensible for a STRONG suffix.

### B. MEDIUM-LOW, gates T/STRONG confidence — incomplete control replicates count toward ≥10

Same available-case pattern in the tail gate (not in audit-11). `_replicate_pooled`
(`:1025-1045`) builds each replicate's pooled mean via `_pooled` over Tier-1
rows where that replicate happens to be present; `fragile_tail` counts
replicates with a defined pooled value (`:1810-1812`), with no completeness
requirement and no per-replicate n in the T gate output (keys enumerated).

- **P-T3a:** STRONG base; shuffled rep9 Δ=3.0 on template-1, original 0.24 on
  template-2 (complete). Rep9 pooled = 1.62, tail (q95 of 10) = **0.9675**,
  `n_replicates_shuffled=10`, fragile=False, STRONG.
- **P-T3b:** delete rep9's template-1 rows (12/24 Tier-1 pairs remain for rep9).
  Rep9 pooled = 0.24, tail = **0.2085**, still `n=10`, fragile=False, Tier-1
  n still 24, STRONG. Deleting half a replicate's cells moved the tail 4.6×
  and it still counted as a full replicate toward the ≥10 threshold.
  (Direction is symmetric: deleting a replicate's *low* cells inflates its
  pooled value and can manufacture a spurious T failure.)

Context: Tier-1 pair completeness (`_tier1_complete_case`, `:771-802`) checks
the replicate-*mean* control delta (`_delta` = mean over available reps,
`:633-636`), so a pair is Tier-1-complete even while a given replicate is
missing on it. Freeze §9.8 says "<10 replicates → max, FRAGILE-TAIL" without
defining replicate completeness; requiring counted replicates to be
Tier-1-complete (else fragile) is the fail-closed reading consistent with
§9.4. **Recommended fix:** per-replicate per-category counts in the T output;
count toward 10 (and admit to q95/max) only Tier-1-complete replicates, or
set `fragile_tail=True` if any counted replicate is incomplete.

### C. Minor disclosures (non-blocking)

1. **q95 masked under max:** `_tail_stat` computes q95 always (`:1053`), but the
   T gate exposes `q95_random/q95_shuffled` only when the method is `q95`
   (`:2003-2004`); `max_*` is always exposed (`:2007-2008`). P-T1 9-rep case:
   exposed q95 = `null` although the internal q95 was 2.16. Harmless to the
   gate, lossy for reporting.
2. **Degenerate list empty when n_boot=0:** P-D2 — `no_degenerate_gated_ci=False`
   but `degenerate_gated_statistics=[]` (fallback entries are degenerate=False,
   `:819`). Consumers keying on the list alone would misread; the boolean and
   `invalid_fraction` components are correct.
3. **Near-degenerate passes:** degeneracy is exact `high==low` (`:922`). P-D3
   (private bootstrap): identical clusters → `[2.0,2.0]` degenerate=True;
   template-2 offset +1e-12 → `[2.0, 2.000000000001]` degenerate=False. A
   near-constant fixture can therefore earn STRONG — known, accepted in
   rv6-f2b (`rv6:78-84`), recorded here as INFERRED limitation, not a defect.

## Verified passes

| Item | Evidence |
|---|---|
| `_tail_stat` switch | Unit probes: n=0→`(None,None,None)`; n=1→max; n=9 `[0..8]`→tail 8.0=`max`, q95 7.6 returned; n=10→tail=q95=8.55 (`:1048-1056`, `TAIL_MIN_REPLICATES=10` `:181`). np.percentile linear interpolation. |
| T discriminating case | P-T1 learned Δ=2.4: 9 shuffled reps `[0×8, 2.7]` → tail=max=2.7, T fails (`F-CONTROL-MATCH; twin_capped`), although q95 would be 2.16 < 2.4; adding a 10th zero rep → tail=q95=1.485, T passes, fragile False. Strict `>` vs both arms (`:1814-1820`). |
| Fragile withholding (§9.8) | P-T2 on STRONG base: shuffled9 **or** random9 → `SUPPORT (point-gate, preliminary)`, `strong=False`, `no_fragile_tail` sole False component, per-arm methods `max`/`q95` correctly split. OR-semantics (`:1810-1812`) verified both directions. |
| STRONG keys cover freeze extras | `_strong_keys` (`:2104-2114`) = θ₀.₅ CI-lo>0, both paired-diff CI-los>0, invalid≤5%, no-degenerate, LOCO≥0.50, all-converged≥0.50, no-fragile-tail, twin-not-capped; base probe P-S0: all True → `SUPPORT-STRONG`. §4 (freeze:38) + §9.9 items all present. `strong` also requires `support` (`:2115`). |
| `twin_fully_met` not in keys — equivalent | Recorded (`:2102`) but `_strong_keys` uses `twin_not_capped`. Given `strong ⇒ support` and uncapped ⇒ `tw_blocking_pass=tw_pass` (`:1800-1801`), twin_not_capped ∧ support ⇒ fully_met; capped ⇒ blocked by twin_not_capped. P-S2 all-twin: capped, `twin_fully_met=False`, `twin_not_capped=False`, SUPPORT-preliminary-twin. No live divergence (INFERRED from `:1800-1803,2115`, probed at both ends). |
| Degenerate block | P-D1 homogeneous: SUPPORT, `strong=False`, `no_degenerate_gated_ci` sole False component, `degenerate_gated_statistics` = all 9 gated names exactly (`:2033-2064`). P-S0 heterogeneous: list `[]`, STRONG. n_boot=0: blocked (also D fails → F-UNTESTABLE). Missing-entry fallback degenerate=False (`:819`) is backstopped by invalid-fraction=1.0 via `invalid_ok` (`:2041-2045`) — combined fail-closed. Provenance: degenerate block is code/docstring (`:79-84`, F2b), stricter than freeze text (freeze §9.8–9.9 silent on degeneracy) — fail-closed direction. |
| Converged/selected flag consistency | Validator raises on inconsistent per-restart flags (`:339-347`). Probe PX2 (flip last rep1 record to converged=False) → `Exp6AnalysisError: inconsistent converged/selected flags` at validation, before any STRONG computation. The "last-row-wins" hypothesis for `_learned_selection_info` (`:400-406`) is therefore unreachable on validated input. **Hypothesis closed.** |

## Test evidence

- Own probes (above) executed against the 13:59:38 snapshot: all results
  reproduced as stated; P-S0 base = `SUPPORT-STRONG` with all 9 components True
  (sanity anchor for every mutation probe).
- Existing tests `test_support_strong_large_fixture`, `test_degenerate_gated_ci_caps_strong_at_support`,
  `test_tail_gate_uses_max_below_10_replicates_and_is_fragile`,
  `test_one_replicate_tail_is_fragile_and_withholds_strong` (tests:426-457,582-603)
  cover the complete-data paths; none covers incomplete-replicate completeness
  for T or the STRONG per-restart extra (consistent with audit-16-tests).
- Targeted pytest re-runs at 20:54 and 20:57 hit F7 mid-edit (first the
  `_build_pair_table` rename `NameError`, 5 failed; then, with a wrapper
  present at `:709` but the file still growing between runs — 130,628 →
  131,505 bytes, mtime 20:57:34 — 3/3 selected tests assertion-failed).
  Transient in-flight state, see snapshot table. **UNKNOWN:** post-F7 test
  status; re-run required after F7 lands, and Findings A/B must be
  re-confirmed against the landed code if F7 touches the snapshot's
  `:1025-1056` or `:2069-2116` regions.

## Claim summary

- **VERIFIED:** tail max/q95 switch at exactly 10 (unit + discriminating
  integration), fragile OR-semantics withholding STRONG on either arm,
  degenerate block (9-statistic naming, sole-blocker isolation, exact-equality
  boundary), `_strong_keys` completeness vs freeze §4+§9.9, twin-component
  equivalence, converged-flag consistency validation.
- **VERIFIED defects:** A11-01 (incomplete/single-category converged restart
  earns STRONG; causal flip P-S1a→P-S1b, PX1a→PX1b); incomplete control
  replicates count toward the ≥10 tail threshold with available-case pooling
  (P-T3a→P-T3b). Both are the same root cause: `_pooled` available-case
  averaging (`:735-750`) with no per-replicate completeness gate or disclosure.
- **INFERRED:** required dispositions (Tier-1-complete replicates or fragile/
  STRONG-withheld) from freeze §9.4+§9.8+§9.9; near-degenerate STRONG pass.
- **UNKNOWN:** whether F7 (in flight at 20:54) changes any cited line or fixes
  A/B; real-data impact (depends on runner replicate completeness — runner
  emits complete replicate grids on the happy path, INFERRED, not probed here).
