# Audit lens 27 — `scripts/overlap_analysis.py` after F8 fixes (in flight)

Check date: 2026-12-09. Scope (read-only, no subagents): the four F8 areas —
`selected_by_k` parsing (audit-12 M1), duplicate frame-identity handling
(audit-12 m1), cone raw-atom preference, CLI error handling (audit-12 m2).
Cross-checked against `src/bbq_jpp/exp6_runner.py:2224-2232` (writer) and
`research/exp6/audit-12-scripts.md`. No source files were modified; probes ran
from the approved temp dir with `PYTHONDONTWRITEBYTECODE=1`.

Labels: **VERIFIED** = read or executed in this audit; **INFERRED** =
consequence of cited code; **UNKNOWN** = not established.

## Snapshot (F8 in flight — file drifted during audit)

- **VERIFIED.** Initial snapshot: `scripts/overlap_analysis.py` mtime
  `2026-12-09T15:00:12Z` (20:30:12 local), 61,256 B, git blob `8c7f4441…`.
  Final snapshot (re-checked 15:36:42Z, stable): mtime `2026-12-09T15:25:51Z`
  (20:55:51 local), 61,341 B, blob `a17747bb…`; diff vs HEAD `cbdaa6a`:
  +206/−21. The mid-audit delta is only `import pickle`/`zipfile` (L79, L83)
  and two extra types in the CLI `except` tuple (L1341-1342); the
  selected_by_k / duplicate / cone hunks are byte-identical between snapshots
  (diff-verified), and CLI probes were re-run on the final snapshot.
- **VERIFIED.** `tests/test_overlap_analysis.py` also landed mid-audit
  (mtime `2026-12-09T15:08:33Z`, blob `81bb4901…`, +108 lines, 7 new tests).
  This audit is against the final blobs above; any later F8 edit invalidates
  line citations, not the probe logic.

## Verdict

**F8 core fixes VERIFIED — audit-12 M1/m1/m2 addressed; 0 MAJOR, 3 MINOR
remaining (no wrong-frame path found on canonical shapes).**

Canonical runner `selected_by_k` now selects the correct replicate with no
sidecars (audit-12 M1 probe reproduced as fixed); duplicate learned identities
fail closed on conflict; CLI returns exit 2 with no traceback for all probed
ordinary failures. Residuals are a conditional fail-closed gate, defensive-path
duplicate edge cases, and a pre-existing cone provenance label.

## Verification performed

- **VERIFIED.** `python -m pytest tests/test_overlap_analysis.py -q
  -p no:cacheprovider` → **20 passed** (13 pre-existing + 7 new F8 regressions).
  Re-run on final snapshot: `-k cli` → 3 passed.
- **VERIFIED.** ~40 synthetic probes (temp dir): duplicate-identity matrix,
  `_resolve_selected` matrix, end-to-end `compute_overlap_summary` cone cases,
  and subprocess CLI cases (exit codes/stderr/traceback presence).

## 1. `selected_by_k` parsing (audit-12 M1) — FIXED, one MINOR

**VERIFIED.** Runner writes `subspaces["selected_by_k"][k] =
{"replicate", "converged", "selected_converged", "best_innerval_fraction"}`
with int keys (`exp6_runner.py:2224-2232`). New stage-3 parser
(`overlap_analysis.py:608-647`) accepts exactly this shape: probe with no
`results.jsonl`/`training_log.json` selected replicate 1
(`selection_source="subspaces.pt:selected_by_k"`, `selected_converged=True`),
and end-to-end compute gave recall 1.0 where the audit-12 fallback picked the
orthogonal replicate 0. String keys, bare-int entries `{k: replicate}`, and
mapping-shaped replicates (`{"index": 1}`) also parse (`:593-602,634-647`).
Legacy `selected`/`selectedreplicates` mappings get the same strict treatment
(`:648-671`). Precedence over per-frame `selected=True` wrappers is tested
(`test_selected_by_k_precedence_over_per_frame_selected`); `results.jsonl`
still wins over `selected_by_k` (`test_results_jsonl_precedence_over_selected_by_k`).

**VERIFIED fail-closed:** non-mapping `selected_by_k`, non-integer k,
missing `replicate`, bool replicate, `"1.0"` string, replicate not in learned
frames, k with no learned frames, and conflicting `selected_by_k` vs `selected`
all raise `ValueError` (4 of these are the new
`test_selected_by_k_malformed_fails_closed` cases). Identical duplicates across
the two mappings dedupe (`:580-591`).

### MINOR-1 — fail-closed gate is conditional and inconsistent

**VERIFIED.** Stage 3 runs only if some k remains after stages 1–2
(`:579`). Probe: `results.jsonl` selecting the only k + malformed
`selected_by_k` (rep 9) → no raise, results wins silently. But if another k
remains, the validation loop (`:673-690`) validates *every* explicit entry,
including superseded ks → same malformed entry raises. The docstring claim
"malformed explicit selection fails closed" (`:21-23`) is therefore
conditional. Numeric impact: none — whenever stage 3 is skipped, a higher
precedence source already selected correctly. Fix: either validate explicit
metadata unconditionally, or scope the docstring/validation to remaining ks.

**INFO.** (a) An entry using only `selected_replicate` (the alias
`select_restart` returns, `exp6_runner.py:1182-1188`) is rejected — missing
`replicate` — but the canonical writer never emits that shape. (b) Recorded
`selected_converged` prefers `converged` over `selected_converged` (`:631-633`);
probe `{converged: True, selected_converged: False}` records True. Equivalent
on canonical artifacts (writer sets both from the same fit), label-only.
(c) Explicit metadata naming a k with no frames at all hard-fails (`:676-682`)
rather than being ignored — strict, but consistent with the stated intent.

## 2. Duplicate identity handling (audit-12 m1) — FIXED on main paths, MINOR residuals

**VERIFIED.** `extract_learned_frames.add` (`:391-404`) dedupes
value-identical duplicates and raises on conflicts via `_values_identical`
(`:336-374`). Probes: flat `"2:0"` vs nested `2→0` identical float32/float64
values dedupe; conflicting values raise
`ValueError: duplicate learned frame identity (k=2, replicate=0)…`;
`None`-replicate vs `0` conflict raises; torch `requires_grad` duplicates
dedupe (detach path handles it). New test
`test_duplicate_frame_identity_identical_dedupes_conflicting_raises` covers
the numpy flat/nested pair.

### MINOR-2 — three duplicate routes still bypass or false-conflict

**VERIFIED** (probes; canonical nested runner output unaffected):

1. **Wrapper-vs-raw false conflict.** Same tensor reached as raw vs
   `{"frame": …, "selected": True}` wrapper (or `(tensor, meta)` tuple)
   raises "conflicting values" even when frames are identical, because
   `_values_identical` never unwraps `_frame_and_meta` forms (`:336-356` vs
   `:281-306`). Fail-closed direction (crash, not wrong frame), but breaks
   the advertised defensive wrapper forms when duplicated across routes.
2. **Tuple-key route silently ignored.** `{("learned",2,0): B, "learned":
   {2:{0: A}}}` returns A with no diagnostic: tuple keys are only walked when
   no top-level `"learned"` key exists (`:439-450`). Duplicate detection never
   sees the tuple entry.
3. **Overlap-frames group duplicates first-wins silently (adjacent, not
   F8-touched).** `{"J": A}` vs `{"J_frame": B}` both map to group J; whichever
   key iterates first is analyzed (`:868-872`, same for atoms). Probe with
   orthogonal `J_frame` first silently used the orthogonal frame. Canonical
   runner emits one key per group.

Also **INFO**: NaN-vs-NaN-clone duplicates raise ( `np.array_equal` NaN
semantics) — acceptable fail-closed, since nonfinite frames are excluded
downstream anyway.

## 3. Cone raw preference — VERIFIED sound (no F8 change), one pre-existing MINOR label

**VERIFIED.** Raw `*_atoms` (2-col) are the headline rays; Qv-fallback values
are diagnostic-only and headline is null with
`cone_reason="no_raw_atoms_qv_fallback_only"` when no raw pair exists
(`:940-958,1009-1035`). Probes reproduced: raw-only → headline 1.0,
reason null; no-atoms and nonfinite-atoms → headline null, values under
`cone_qv_fallback`; mixed fixtures covered by existing
`test_cone_headline_raw_atoms_only_mixed_fixture`.

**MINOR-3 (pre-existing at HEAD, not F8-introduced) — global meta label.**
When every pair is cone-skipped (0 raw, 0 qv values), per-cell
`cone_rays_source` is correctly `None` but top-level
`meta.cone_rays_source` falls through to `"qv_fallback"` (`:1167-1177`).
Probe (3-col atoms): counts `{raw_atoms: 0, qv_fallback: 0}` yet
`meta_src=qv_fallback`. Misleading provenance for consumers reading meta only.
Related **INFO**: present-but-wrong-width atoms (3 cols) skip cone entirely
with no Qv fallback (`:945-953`, documented `:56-57`), while nonfinite atoms
fall back to Qv — asymmetric treatment of "unusable raw rays"; and a zero
2-col atoms array counts as a genuine raw pair with cone 0.0.

## 4. CLI error handling (audit-12 m2) — FIXED

**VERIFIED (subprocess, final snapshot).** `--null-b 0` and `--chunk-size 0`
→ exit 2, `error: --null-b must be >= 1, got 0`, no traceback
(pre-validation `:1324-1329`). Missing run dir, corrupt
`overlap_frames.pt`/`subspaces.pt` (torch.load `RuntimeError`), malformed
`selected_by_k`, and `--out` under a regular file (`mkdir` OSError) → exit 2,
concise `error: …`, no traceback (try/except `:1333-1346`, incl. final
`pickle.UnpicklingError`/`zipfile.BadZipFile`). Argparse errors (`abc`,
missing `--run-dir`) exit 2 via argparse. Happy path exits 0, writes JSON,
prints table (`:1347-1349`); a sentinel pre-existing output file is preserved
when compute fails (write happens only after compute succeeds). New tests
`test_cli_invalid_args_return_2` and `test_cli_missing_run_dir_and_corrupt_load_return_2`
cover `main()` in-process; subprocess wiring probed here.

**INFERRED residuals (not probed):** `format_table` runs outside the try
(`:1347`) — safe for internally-produced summaries, but a formatting fault
would traceback with exit 1; output write is non-atomic (mid-write IO failure
can leave a partial file, exit 2); the broad `RuntimeError` catch can mask
genuine runtime bugs as exit 2 (acknowledged in-code tradeoff, `:1343-1345`).

## Residuals / UNKNOWN

- **UNKNOWN:** behavior on a real collected Exp-6 run (all probes/tests
  synthetic, tiny-d). Canonical complete runs route selection through
  `results.jsonl` stage 1, so MINOR-1's gate has no numeric effect there.
- F8 was still in flight at audit end (source edited twice during audit);
  re-verify blob hash before merging the F8 commit. The plot-subset half of
  F8 (audit-12 M2) is outside this lens.
- No test covers: wrapper-vs-raw duplicates, tuple-key duplicates,
  `overlap_frames` group-key duplicates, superseded-k malformed
  `selected_by_k`, or all-skipped cone meta label (MINOR-1/2/3).
