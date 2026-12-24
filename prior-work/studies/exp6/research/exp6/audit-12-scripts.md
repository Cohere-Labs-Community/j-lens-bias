# Audit 12 — Exp-6 scripts and tests

Check date: 2026-12-09. Scope (read-only): `scripts/plot_exp6.py`, `scripts/collect_analyze_exp6.py`, `scripts/overlap_analysis.py`, and their tests. Cross-checked against `src/bbq_jpp/exp6_runner.py`, `src/bbq_jpp/exp6_analysis.py`, and `research/exp6/SYNTHESIS-FREEZE.md`. Repository HEAD at inspection: `cbdaa6a`. No source or test files were modified.

Labels: **VERIFIED** = read or executed in this audit; **INFERRED** = consequence of cited code; **UNKNOWN** = not established.

## Verdict

**NOT READY for unqualified publication — 2 MAJOR, 2 MINOR; no blocking defect found on the canonical hash-verification path.**

The targeted suite passes (**80 passed**), hash verification fails closed on the exercised missing-hash, alias-mismatch, outer-manifest-mismatch, and inner-canonical-mismatch cases, and null plotting does not create CI artists. The principal risks are (1) ignored current-runner selected-restart metadata in `overlap_analysis.py`, which can select the wrong frame when optional sidecars are absent, and (2) a plot that combines an eval-subset learned curve with Tier-1 controls/gate thresholds without disclosing the subset difference. Defensive key parsing can also silently overwrite conflicting frame identities, and the overlap CLI exposes raw tracebacks for ordinary invalid arguments.

## Verification performed

### Tests — VERIFIED

```text
python -m pytest tests/test_plot_exp6.py tests/test_collect_analyze_exp6.py tests/test_overlap_analysis.py tests/test_overlap.py -q
80 passed in 238.58s (0:03:58)
```

One earlier invocation was cancelled by a server restart; the completed invocation above is the reported result.

### Focused probes — VERIFIED

Executed synthetic probes outside the repository (approved temp directory):

- Null summary figure: main axes had **0 errorbar containers and 0 collections**; support fixture had **5 errorbar containers and 16 collections**. Thus the null case does not synthesize CI bands/whiskers (`plot_exp6.py:374-383,431-445`).
- Removed `hashes.manifest_exp6_sha256`: `CollectAnalyzeError: missing expected sha256 for manifest ...; failing closed`.
- Appended one newline to `units.jsonl` only: `CollectAnalyzeError: sha256 mismatch for alias units.jsonl ...; failing closed`.
- Tampered manifest and refreshed its outer recorded hash: `CollectAnalyzeError: manifest canonical sha256 mismatch ...; failing closed` (inner canonical check reached).
- Actual runner-shaped `subspaces.pt` containing `selected_by_k[2].replicate=1`, with no `results.jsonl` or `training_log.json`: selected **replicate 0** via `fallback_smallest_replicate_no_selection_metadata`.
- Mixed flat/nested keys representing the same `(k=8, replicate=0)`: parser returned one replicate 0 entry, silently taking the later value and emitting no collision diagnostic.
- `python scripts/overlap_analysis.py --run-dir does-not-exist --null-b 0`: uncaught `ValueError: B must be >= 1, got 0`, exit code **1** with traceback.

## Findings

### M1 — MAJOR: current runner `selected_by_k` metadata is ignored, allowing a wrong-frame fallback

**VERIFIED.** The runner writes explicit selection provenance as `subspaces["selected_by_k"][k] = {"replicate": ..., "converged": ..., "selected_converged": ..., "best_innerval_fraction": ...}` (`src/bbq_jpp/exp6_runner.py:2200-2209`). The overlap resolver recognizes only `selected`, `selectedreplicates`, and `selectedreplicate` mappings (`scripts/overlap_analysis.py:511-525`), plus per-frame `selected=True` wrappers. It never recognizes `selected_by_k`.

When `results.jsonl` and `training_log.json` are absent, the resolver therefore falls through to the smallest replicate (`scripts/overlap_analysis.py:532-536`) even though the correct selection is present in the loaded artifact. The probe selected replicate 0 although `selected_by_k` explicitly named replicate 1.

**INFERRED impact:** overlap metrics describe the wrong learned frame for that run. The fallback is flagged, so this is not silent in the final warning list, but it is avoidable and conflicts with the script's own documented precedence: “else explicit `selected` metadata in `subspaces.pt`” (`scripts/overlap_analysis.py:16-23`). Normal complete runs with `results.jsonl` are not affected because source 1 wins.

**Required fix:** parse `selected_by_k` mapping values (including the runner's mapping-shaped `replicate` field), validate that the replicate exists, and add a no-sidecars regression test. Prefer failing closed if explicit selection metadata is malformed rather than treating it as absent.

### M2 — MAJOR: main plot mixes eval learned values with Tier-1 controls and frozen gate thresholds without subset labels

**VERIFIED.** `exp6_analysis.summarize_records` defines legacy `curve` from `eval_pairs` (`src/bbq_jpp/exp6_analysis.py:2201-2213`) while controls are computed from `tier1_pairs` (`src/bbq_jpp/exp6_analysis.py:2295-2308`). The plot reads only `f_pool`/`delta_pool` from curve rows (`scripts/plot_exp6.py:243-255`) and places those learned points beside the Tier-1 controls (`scripts/plot_exp6.py:396-429`) under SUPPORT/control-cap threshold lines (`:385-394`). Neither axes nor title disclose that the learned curve is eval-subset while controls and verdict gates are Tier-1/control-subset. The denominator text is generic (`:319-327,458-466`).

**INFERRED impact:** a reader can interpret the visible learned-vs-control separation as the frozen gate comparison even when eval and Tier-1 estimates differ. This is a reporting/subset-contract defect, not fabricated numeric data.

**Required fix:** either plot `f_pool_tier1`/`ci95_tier1` as the primary gate-aligned curve and label eval as secondary, or explicitly label each series' subset and state that the displayed curve is descriptive. Add a regression test where eval and Tier-1 values differ and assert the selected fields/labels.

### m1 — MINOR: defensive subspace parsing silently overwrites duplicate `(k, replicate)` identities

**VERIFIED.** `extract_learned_frames.add` assigns `learned[k][rep] = value` unconditionally (`scripts/overlap_analysis.py:336-341`), while the walker accepts nested, flat, tuple, list, and wrapper forms (`:343-370,375-389`). A payload containing both `"8:0"` and nested `8 -> 0` silently retained only the later value; the probe returned one entry with no warning or error.

**INFERRED impact:** malformed or migrated artifacts can change the analyzed frame without an audit signal. Canonical runner output uses one form, so production impact is limited to the advertised defensive paths.

**Recommended fix:** detect duplicate identities; accept only byte/value-identical duplicates or raise a descriptive `ValueError`. Add mixed-form and conflicting-duplicate tests.

### m2 — MINOR: overlap CLI lacks graceful error handling for ordinary invalid inputs

**VERIFIED.** `main` calls computation and writes output without an exception boundary (`scripts/overlap_analysis.py:1154-1165`). Invalid `--null-b 0` produced a traceback and exit 1, unlike the plot and collect drivers' explicit `error: ...` / return-2 handling (`plot_exp6.py:575-580`; `collect_analyze_exp6.py:639-645`). Similarly, subprocess fallback timeout is not converted to `CollectAnalyzeError` (`collect_analyze_exp6.py:475-482`), so the collect CLI can traceback after summary/CSV writes.

**Recommended fix:** validate overlap CLI arguments before computation and return 2 with a concise stderr message for expected `OSError`/`ValueError`/`torch` load failures; wrap subprocess timeout/launch errors in `CollectAnalyzeError`. Preserve unexpected tracebacks for genuine bugs.

## Areas verified as sound

- **Hash fail-closed ordering — VERIFIED.** Verification and pure analysis/schema checks precede `out_dir.mkdir` and writes (`collect_analyze_exp6.py:583-600`). Missing expected hashes raise (`:187-220`); canonical/alias mismatches raise (`:241-276`); the manifest's internal canonical hash is recomputed (`:278-293`); recorded optional artifact hashes are checked (`:295-327`).
- **Null rendering / no fabricated CI — VERIFIED.** `_num` rejects booleans, nulls, non-numeric and non-finite values (`plot_exp6.py:45-52`); incomplete/reversed CIs return `None` (`:55-75`); CI artists are conditional on finite point plus valid CI (`:374-383`), with explicit “CI not estimable” annotations (`:442-445`). Probe artist counts corroborate the null test.
- **Cone raw-atom preference — VERIFIED.** Raw `*_atoms` are used when usable and two-column (`overlap_analysis.py:726-738,772-780`). Headline cone aggregates include raw-atom pairs only; Qv-fallback values are isolated diagnostically and headline is null when no raw pairs exist (`:822-865`). Tests cover all-Qv, mixed, and all-raw fixtures (`tests/test_overlap_analysis.py:285-327`).
- **CLI happy paths — VERIFIED.** Tests exercise plot PNG/PDF/format contracts, collect valid/hash-failure/`outputs/` layout/`--no-plot`, and overlap output/table contracts. No network access is used by these tests.

## Residuals / UNKNOWN

- **UNKNOWN:** behavior against a real collected Exp-6 run was not tested here; all execution used synthetic fixtures.
- Optional artifacts without recorded hashes are intentionally skipped (`collect_analyze_exp6.py:295-314`). This matches the driver's documented contract but means “hash-verified run” should not be read as every optional file being authenticated.
- The overlap tests do not cover the current runner's `selected_by_k` artifact shape, duplicate parsed identities, subset-mismatched plot labels, or expected-error CLI exit codes.
