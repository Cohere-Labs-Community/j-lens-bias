# Final audit 24 — runner `summary_run` generation, aliases, hash completeness (run11)

- **Check date:** 2026-12-12. Read-only audit (sha256 recomputation only).
- **Scope:** `src/bbq_jpp/exp6_runner.py` Phase 9 vs collected run11 outputs in
  `runs/7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07/asura212/s0/outputs/outputs/`
  (payload hash `7fc40255…`, slug `qj-7fc40255a01c-s0`, account `asura212`, shard 0;
  `state.json:10,16` / `verified.json:225,241`, verified_at 2026-12-12T01:11:47Z).
- **Code identity (VERIFIED):** current `src/bbq_jpp/exp6_runner.py` sha256
  `f63570a18d01636b976743c0dfcbfa23d556339a9a327065812e95db94a2dc78` (172340 B) is
  identical to the collected payload copy — the code audited is the code that ran.

## Verdict

**PASS with one minor completeness inconsistency.** Every hash recorded in the final
`summary_run.json` recomputes exactly on the downloaded files (10/10 file hashes +
canonical `data_manifest_sha256`); both collect aliases are byte-identical to their
sources. The only defect is inside `manifest_exp6.json`: its embedded
`execution.hashes` still carries `manifest_json_sha256=null` /
`units_jsonl_sha256=null` (a stale pre-alias snapshot) — non-blocking because the
summary and `verified.json` carry the final hashes. No UNKNOWN items in scope.

## 1. Generation sequence (VERIFIED, `exp6_runner.py`)

Helpers: `_sha256_file` streams 1 MiB chunks (`:295-300`); `_write_json` is
`json.dumps(indent=2, sort_keys=True, ensure_ascii=True)+"\n"` + flush/fsync
(`:318-322`); `_copy_file_fsync` = `shutil.copyfile` + fsync (`:325-330`);
`_canonical_json_sha256` = sha256 of compact sorted-keys JSON (`:368-371`).

Phase 9 (`:3478-3624`) runs after every artifact write it hashes — `cache_h24.pt`
(`:2670`), final `subspaces.pt` (`:2978`, overwriting the `:2235` checkpoint),
`training_log.json` (`:3057`), `utility.json` (`:3456`), `overlap_frames.pt` /
`j24_spectrum.json` (`:3470-3472`), `results.jsonl` (Phase 6). Sequence:

1. `hashes` dict built (`:3480-3498`): file hashes via `_sha256_file`;
   `data_manifest_sha256` from the in-memory manifest value (`:2366`, `:3481`);
   `overlap_frames`/`j24_spectrum` hashed only if the file exists, else `None`
   (`:3488-3495`); alias hashes initialised `None` (`:3496-3497`).
2. Summary written (`:3583`), then `_update_manifest_execution` (`:3584-3597`,
   def `:2137-2152`) merges `execution` into the manifest — excluding
   `manifest_exp6_sha256` (a file cannot hash itself, comment `:3590-3591`) but
   including the still-`None` alias entries — and recomputes the manifest's
   canonical `manifest_sha256` (`:2150-2151`).
3. Manifest file hash refreshed in the summary (`:3599`) and summary rewritten
   (`:3600`) — this is why the final `manifest_exp6_sha256` is the post-update file.
4. Aliases copied (`:3603-3604`), re-hashed from the alias files (`:3605-3606`),
   plain-`assert`ed equal to source hashes (`:3607-3608`), recorded in
   `summary["hashes"]` and `summary["aliases"]` (`:3609-3618`), summary rewritten
   (`:3619`).
5. `phase9_summary` timing folded in (`:3620-3622`) and summary written a final
   time (`:3623`). Run11 `phase_timings_sec` sums exactly to
   `total_elapsed_sec_measured_phases` = 20043.238847999 (VERIFIED).

Residual risks (INFERRED, not triggered in run11): a crash between writes 1–4
would leave a summary with stale manifest hash / `null` alias hashes / empty
`aliases`; the `:3607-3608` asserts vanish under `python -O` (harmless here since
alias hashes are recomputed from the alias files themselves, so the recorded
value stays truthful even then).

## 2. Recomputed sha256 vs summary (VERIFIED, this audit)

All 11 top-level files in `outputs/outputs/` recomputed 2026-12-12:

| file | size (B) | recomputed sha256 | in `summary.hashes` | match |
|---|---|---|---|---|
| `cache_h24.pt` | 589837003 | `d6c01372…cdf595` | `cache_h24_sha256` | ✓ |
| `j24_spectrum.json` | 62118 | `2ac73c96…73d7` | `j24_spectrum_sha256` | ✓ |
| `manifest_exp6.json` | 680998 | `2549aac2…4812` | `manifest_exp6_sha256` | ✓ |
| `manifest.json` (alias) | 680998 | `2549aac2…4812` | `manifest_json_sha256` | ✓ |
| `overlap_frames.pt` | 72190049 | `2e0fb14e…455b` | `overlap_frames_sha256` | ✓ |
| `results.jsonl` | 16958304 | `c12134b2…4e5` | `results_jsonl_sha256` | ✓ |
| `subspaces.pt` | 1574678 | `589e34f9…e8a` | `subspaces_pt_sha256` | ✓ |
| `training_log.json` | 64463 | `d9566233…4449a` | `training_log_sha256` | ✓ |
| `units.jsonl` (alias) | 16958304 | `c12134b2…4e5` | `units_jsonl_sha256` | ✓ |
| `utility.json` | 75981 | `acaf3c24…440f5a` | `utility_sha256` | ✓ |
| `summary_run.json` | 21764 | `93ad1e71…df5aa` | — (self-hash impossible) | n/a |

(Full 64-hex values in `summary_run.json:91-103`; table abbreviations elided for
width — every prefix/suffix above was compared in full by script.)

Additionally VERIFIED by recomputation:

- **Aliases byte-identical:** chunked byte comparison `manifest_exp6.json` ==
  `manifest.json` and `results.jsonl` == `units.jsonl` (equal sizes, equal bytes),
  matching `summary["aliases"]` (`summary_run.json:2-11`) and the docstring contract
  (`exp6_runner.py:42-46`).
- **`data_manifest_sha256` = `5fee968e…b6683b681`:** not a file hash; VERIFIED by
  reconstruction — canonical sha256 of the manifest payload with `execution`,
  `data_manifest_sha256`, and `manifest_sha256` stripped reproduces it exactly,
  consistent with the preservation logic at `:2145-2146`.
- **Manifest canonical self-hash:** `manifest_sha256` field `df288716…bd6d15`
  reproduces exactly as canonical sha256 of the payload minus that field
  (per `:2150-2151`).
- **`verified.json` cross-check:** every `outputs/…` entry (19 files incl.
  `lenses/`) matches recomputed sha256 + size; zero mismatches. Its
  `summary_run.json` entry `93ad1e71…df5aa` matches recomputation above — the
  external collector hash closes the self-hash gap.
- **Status/counts context:** summary `status=COMPLETE`, `execution_failure=false`
  (`summary_run.json:720,73`); required artifacts list equals
  `REQUIRED_ARTIFACTS` (`exp6_runner.py:232-234`), `state.json:3-8`, and
  `verified.json:226-238` (`required_ok=true`).

## 3. Hash completeness inventory

`summary.hashes` has 11 keys = 10 file hashes + 1 canonical. Coverage of the
19 files under `outputs/outputs/` (11 top-level + 8 under `lenses/`):

- **Top-level runner outputs: 10/11 covered by summary** — all except
  `summary_run.json` itself (impossible self-reference; covered by
  `verified.json`, §2).
- **Lens files in summary by pin, not by `hashes` key (VERIFIED):**
  `lenses/qwen3.5-4b/jlens/…/Qwen3.5-4B_jacobian_lens.pt` (406333179 B) recomputes
  to `c2e20eb4…67b154` and `…/jpp/…/Qwen3.5-4B_jpp_lens.pt` (406334257 B) to
  `cf0168a2…7d7d7`, exactly the frozen pins in `summary.config_exp6.lens_sha256`
  (`summary_run.json:30-33`) and `verified.json:40-47`. (INFERRED: they sit under
  `out/lenses` because `main()` downloads into the output dir, `:3641`.)
- **HF cache detritus, verified-only:** `lenses/.cache/huggingface/…`
  (`.gitignore` 1 B, `CACHEDIR.TAG` 191 B, 2× `.lock` 0 B, 2× `.metadata` 125 B) —
  not in summary; hashed in `verified.json:16-39`. Harmless collect sweep.
- **Outside the runner out-dir** (`config.json`, `payload/…`): not summary scope;
  covered by `verified.json`.

## 4. Findings

- **F1 (minor, non-blocking): stale alias hashes inside the manifest.**
  `manifest_exp6.json → execution.hashes` shows `manifest_json_sha256: null` and
  `units_jsonl_sha256: null`, because `_update_manifest_execution` runs before the
  aliases exist (`:3592-3593` excludes only `manifest_exp6_sha256` from the copied
  hashes). All 8 non-null embedded hashes match the final files. A consumer
  reading only the manifest cannot verify `manifest.json` (its hash is the
  excluded self-hash); the summary/`verified.json` are authoritative. Fix option:
  exclude both alias keys from the manifest copy, or leave as documented
  placeholder — no run11 evidence is affected.
- **F2 (note): conditional nulls.** `overlap_frames_sha256`/`j24_spectrum_sha256`
  become `null` if those files are absent (`:3488-3495`); run11 has both present
  (`overlap_exclusions.status="complete"`, `summary_run.json:393`), so the null
  path is untested by this run. INFERRED only.
- **F3 (note): plain asserts** at `:3607-3608` (see §1). No impact on run11 bytes.
