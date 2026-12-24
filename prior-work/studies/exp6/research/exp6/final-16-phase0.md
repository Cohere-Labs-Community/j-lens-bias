# FINAL AUDIT 16 — exp6_runner Phase 0: manifest / token-diff / twin wiring

- **Check date:** 2026-12-12
- **Scope:** `src/bbq_jpp/exp6_runner.py` Phase 0 (`run_exp6` head, `main`, manifest-execution
  updates, Phase-6 twin emission) and the `exp6_data.py` functions it calls
  (`load_exp6_frame`, `token_diff_audit`, `exp6_manifest`, `pair_twin`,
  `calibration_question_strings`). Read-only; no subagents; no Kaggle contact.
- **Tree:** HEAD `6d5eb44` (dirty: unrelated `reports/` edits + other final-audit files).
  Runner SHA-256 `f63570a18d01636b976743c0dfcbfa23d556339a9a327065812e95db94a2dc78`;
  exp6_data SHA-256 `8db56a3efb58ef29bb1135d0782d2428e860a2c58130cd5093f8501a36cd6c2f`.

## Verdict

**CONDITIONAL PASS.** On the production path (`main` → `run_exp6` → `load_exp6_frame`),
Phase 0 writes the fsynced data manifest before any scoring, the token-diff audit covers
every eval pair, and the per-record `twin` flag agrees with the manifest's canonically
recomputed flags. Residuals are (a) a manifest-API trust gap for caller-supplied audit
results that the runner itself does not exercise, (b) the still-open `main()`-loads-model-
before-manifest docstring overclaim (audit-08 A08-6), (c) the separate `_twin_group`
definition used for DAS permutation, and (d) stale `256/128/256/128` text. None is active
on the frozen runner path; none blocks the already-frozen payload.

## Verified wiring (production path)

**VERIFIED — Phase 0 ordering inside `run_exp6`.** Frame load (`exp6_runner.py:2291`),
frozen subsets at `min(requested, available)` (`:2299-2320`), token-diff audit
(`:2327-2334`), twin map (`:2337-2340`), `exp6_data.exp6_manifest(...)` with explicit
config-bound expected sizes (`:2342-2363`), fsync write of `manifest_exp6.json`
(`:2364-2365`, `_write_json` flush+fsync `:318-322`), phase log (`:2367`). No model
forward occurs in Phase 0 (string ops only); first capture is Phase 1 (`:2422+`).
Expected sizes passed from config (`expected_train_n=int(cfg["train_pairs_cap"])`,
`:2361`) close the RUN2 512-vs-256 class: `tests/test_exp6_data.py:946-1030` asserts
192 accepted / 512 rejected and passes.

**VERIFIED — manifest fail-closed recompute.** `exp6_data.exp6_manifest` recomputes
innerval and asserts equality with any supplied set (`exp6_data.py:861-874`), asserts
split membership against `template_splits` (`:927-928`; audit-03 A03-01 fix), asserts
`actual == min(requested, available)` (`:984-1007`), recomputes eval/control/train/
utility membership under the hash rules (`:1018-1035`), and rejects caller exclusions
that contradict derived counts (`:1132-1144`). Audit-03 A03-02 fix present: subset twin
flags recomputed from canonical parents (`:1085-1119`, `:1174-1181`); regression test
`test_exp6_data.py:905-938` passes. A03-03 fix present: `innerval_templates` rejects
`per_category != 4` (`exp6_data.py:540-543`).

**VERIFIED — post-Phase-0 manifest updates preserve the data manifest.**
`_update_manifest_execution` (`exp6_runner.py:2137-2152`) adds `data_manifest_sha256`
on first update and rehashes canonically (same scheme as `exp6_data.py:1250-1253`);
the summary carries the original data sha captured at Phase 0 (`:2366`, `:3481`).
`expected_n_records`/`expected_records_breakdown` are stored before eval (`:3132-3145`)
and bucket-validated after (`:3397-3403`).

**VERIFIED — token-diff coverage on the runner path.** The runner audits *every*
eval pair (post-`min()` subset, `:2327-2329`) and hands the full list to the manifest
(`:2353`, `token_diff_audit_results=audit_results`). The manifest counts failures from
those entries (`exp6_data.py:1056-1059`) and records `token_diff_audit_n_audited`,
`_questions_equal`, and `_source` (`:1126-1130`). Upstream, `load_exp6_frame` asserts
pair invariants for every usable pair (`exp6_data.py:441` → `:358-397`), which raises
on exactly the audit-failure criteria (`same_context/same_options/same_unknown_idx/
target_flip`) — so a failed audit is unreachable, not silently retained, via the loader.

**VERIFIED — twin flag end-to-end.** `pair_twin` = either member's exact question in
the calibration set (`exp6_data.py:318-355`, no normalisation). Runner builds
`twin_by_pair_id` over exactly the iterated eval pairs (`exp6_runner.py:2338-2340`,
loop `:3200`), looks it up per pair (`:3212`), passes `twin=pair_twin` to every
Phase-6 `_emit_eval`, and `record_from_scored` type-checks and writes it
(`:680-681`, `:778`). Probe: `eval_subset`/`control_subset` return the identical parent
dict objects (`eval_all_parent_objects: True`, `control_all_eval_objects: True`), so
the runner's child-copy flags and the manifest's canonical-parent flags coincide on
this path. Downstream, analysis requires bool `twin` and rejects per-pair metadata
conflicts (`exp6_analysis.py:281`, `:345`).

## Findings

### F16-1 — MEDIUM (residual, docstring overclaim) — `main()` loads model/lenses before Phase 0

**VERIFIED:** `main` parses config, then `load_real_model` (`exp6_runner.py:3640`) and
`load_real_lens_maps` (`:3641`) run *before* `run_exp6` (`:3642`) writes the manifest.
The module docstring claim "manifest written before any scoring … and model load"
(`:17-18`) is therefore false at the CLI entrypoint — identical residual to audit-08
A08-6. **INFERRED:** non-blocking for validity (load-bearing order — manifest before
scoring, M0/M1 before held-out capture — holds), but a load hang/crash leaves no
manifest artifact. Fix wording or move Phase 0 ahead of loading in `main`.

### F16-2 — MEDIUM (manifest API) — caller-supplied token-diff results are not bound to the eval set

**VERIFIED by probe:** `exp6_manifest`'s `caller_supplied` branch (`exp6_data.py:1047-1060`)
checks only that each entry carries the four required fields (`:731-736`); it does not
verify pair_id coverage of `eval_pairs`, duplicates, or agreement with the pair records.
Supplying one passing entry `{"pair_id": "nonexistent-pair", …}` for a 32-pair eval was
accepted (`n_audited=1, failures=0`); 32 duplicates of the same entry also accepted
(`n_audited=32, failures=0`). The docstring "computed … never hardcoded" (`:816-818`)
holds only for the internal branch, which recomputes over discovery+heldout
(`:1061-1079`) — a *different denominator* (full frame) from the runner's eval-only
list, distinguishable only via `token_diff_audit_source` (`:1129`).
**INFERRED:** not active on the runner path (full correct coverage, above), but the
manifest attestation is trust-based for any other caller; consumers must check
`source`/`n_audited` before interpreting `token_diff_audit_failures`. Related dead
code: runner locals `audit_failures`/`questions_equal` (`exp6_runner.py:2324-2334`)
are computed and never read, raised, or logged — the manifest count is the only record.

### F16-3 — LOW — two distinct "twin" concepts; discovery/train twin counts are trivial

**VERIFIED by probe:** (1) `_twin_group_for_pair` (`exp6_runner.py:1874-1899`), used for
DAS `permute_targets` soft-exclusion via `build_captured_pair` (`:1982`), groups by
`sha256(first non-empty of neg/nonneg/top-level question)[:12]`. Swapped-member pairs
(`neg=Q1,nonneg=Q2` vs `neg=Q2,nonneg=Q1`) get different groups
(`f1769a16de0c` vs `174ed86fb53c`) while `pair_twin` (either-member, §9.7) is True for
both against calib `{Q2}`. Permutation can therefore donor between §9.7 twins whose
questions are swapped across members. **INFERRED:** unlikely in the BBQ frame (neg is
the polarity anchor), but the definitions must not be conflated. (2) Manifest twin
counts for discovery/train are always all-twin (calib set is built from discovery
itself, `exp6_data.py:1090`): probe `discovery {twin:30/30}, train {twin:5/5}`.
Harmless if only eval/control/record twin is consumed (as analysis does), misleading
if read as a measured rate. (3) Runner Phase-6 lookup defaults missing ids to
`twin=False` (`.get(..., False)`, `:3212`) — fail-open, unreachable today since the map
is built over the same iterated list; a `KeyError` would be safer.

### F16-4 — LOW (docs) — stale frozen-size text `256/128/256/128`

**VERIFIED:** `exp6_data.py:30`, `:809`, and the error message at `:1006` still cite
train=256; the enforced value is 192 (`FROZEN_TRAIN_N`, `exp6_data.py:79`; runner cap
`exp6_runner.py:255`, gate `:491-504`). Behaviour is correct (F16 wiring above); only
the text — including a user-facing error string — is wrong and could misdirect
debugging of a future size failure.

## Verification performed

- **VERIFIED:** `pytest tests/test_exp6_data.py tests/test_exp6_runner.py -q` →
  **97 passed in 183.78 s** (PowerShell surfaced the unrelated pydantic/Python-3.14
  stderr warning as exit 1; pytest text reports 97 passed).
- **VERIFIED:** independent probe (temp file outside Git): subset object identity,
  caller-supplied audit acceptance (1-of-32 and duplicate-32), trivial discovery/train
  twin counts, swapped-question twin-group divergence — results quoted under F16-2/F16-3.
- **UNKNOWN:** whether collect/analysis downstream cross-checks record `twin` against
  `manifest.json` twin entries (outside this lens); no such check exists in the runner.
- **UNKNOWN:** live-kernel Phase-0 artifacts for the current tree (no Kaggle contact).
