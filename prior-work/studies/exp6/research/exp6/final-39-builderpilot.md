# Lens 39 (FINAL) — `build_kaggle` pilot-path regression audit (7caa069..HEAD)

- Scope: `git diff 7caa069..HEAD` restricted to pilot (default-entrypoint) hunks of
  `scripts/build_kaggle.py`: default hash formula, papermill kernelspec, secret scan, size cap.
  Exp6-only hunks excluded except where they affect the pilot payload via the shared harness.
- Base `7caa069` → HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`. Supersedes lens 38
  (`research/exp6/m50-38-builderpilot.md`, at `cbdaa6a`) for the current HEAD.
- Method: diff/AST comparison of base vs HEAD builder source + temp pilot builds
  (notebook + script, default config, shard 0) under `%TEMP%\opencode\final39-{nb,scr}`,
  verified with `verify_build`, + focused pytest. No repo code changed; pre-existing dirty
  working-tree files untouched. Labels: VERIFIED = observed by probe/test; INFERRED = from cited code.

## Verdict

**No regression** on the four pilot items at HEAD: default hash formula, kernelspec gate,
secret patterns/body, and 950KB cap are unchanged in effect and enforced at build and verify.
Since lens 38 (`cbdaa6a..HEAD`), the only `build_kaggle.py` hunks are in the exp6 validator
(`scripts/build_kaggle.py:322-411`); no pilot-branch line changed (VERIFIED by diff grep:
no `pilot/KERNELSPEC/SECRET/MAX_NOTEBOOK/compute_payload/DEFAULT_ENTRYPOINT/scan_for_secrets`
± lines in that range). Two qualifications carry over: pilot slug churn from the expanded
shared harness, and a pre-existing verify-time secret-scan blind spot (both unchanged in kind).

## Findings

### F1 — Default hash formula: preserved (VERIFIED)

- `compute_payload_hash` (`scripts/build_kaggle.py:745-759`): `entrypoint\0…` term appended
  only when `entrypoint != DEFAULT_ENTRYPOINT` (`bbq_jpp.runner`, `:53`). Base 3-arg formula
  (AST-unparsed) is otherwise byte-identical: `sha256(b"bbq-jpp-payload-v1\0")`, name+len+digest
  for `run.ipynb`/`config.json`, then sorted `pkg\0name\0digest` terms; `config_kind`
  (`:1085`) is recorded in `build.json` but is not a hash input.
- Probe on the HEAD temp build: replicated base formula on HEAD notebook/config/harness ==
  HEAD payload `da5233672929452b140cd8e3e3e2d81b4d1496c8f5b6b1cc20a13152151c1c48` (slug
  `qj-da5233672929-s0`); explicit-default entrypoint identical; non-default
  (`bbq_jpp.exp6_runner`) differs. Normalized pilot `config.json` unchanged
  (1,332 B, sha256 `121a1c352e43…`, same value recorded in lens 38).
- Qualification (VERIFIED): end-to-end pilot slug still differs from base because the shared
  harness now bundles 20 files incl. the 9 exp6 modules (`_iter_package_sources` rglob,
  `:578-587`); pilot runtime sources are untouched (`git diff 7caa069..HEAD` over
  runner/config/analysis/data/editing/lenses/prompts/visualize/`__init__`, `notebooks/`,
  pyproject, requirements is empty). Formula preserved ≠ slug preserved across revisions.

### F2 — Kernelspec (papermill): unchanged and intact (VERIFIED)

- `KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}`
  (`:60`) identical at base and HEAD (AST literal equality). Render embeds it (`:677`);
  verify requires exact dict equality (`:962-963`). Temp notebook build carries exactly
  this kernelspec, nbformat 4.5.
- Test `test_verify_rejects_tampered_metadata_and_kernelspec` passed (see Tests).

### F3 — Secret scan: patterns/body unchanged; pre-existing verify blind spot (VERIFIED/INFERRED)

- `SECRET_PATTERNS` (`:77-86`, 8 patterns) and `scan_for_secrets` body (`:278-293`) are
  AST-identical base→HEAD. Probe: `hf_…`/`sk-…` literals and a supplied secret value raise
  `SecretLiteralError`; clean text passes. Build scans harvested sources (`:1073-1074`),
  config (`:1092`), rendered code (`:1105`) and metadata (`:1112`).
- Pre-existing gap, unchanged: verify scans on-disk file bytes only (`:946-951`, `:848-853`);
  the harness is base64 inside the notebook, so a token inside a tar member is not
  pattern-matched (probe: base64 of an `hf_…` literal passes the scan). Build-time gate
  catches plaintext harvested sources on the normal path; verify alone is not a
  secret-content proof. CLI verify also passes no supplied secrets (`:1211`).

### F4 — Size cap: unchanged, headroom further consumed (VERIFIED)

- `MAX_NOTEBOOK_BYTES = 950_000` (`:52`) identical at both revisions. Enforced at build for
  both kernel types (`:1103-1104`) and at verify (notebook `:954-955`; script `:855-856`,
  also size-vs-record).
- Temp HEAD pilot builds: notebook 428,882 B (45.1% of cap), script 386,498 B (40.7%);
  both `verify_build`-clean. Notebook grew from 363,147 B at lens-38 HEAD (`cbdaa6a`)
  purely via exp6 harness modules (F1 qualification). No breach; failure stays fail-closed.

### F5 — Pilot verify tightening (context, VERIFIED in tests)

- Carried from lens 38, unchanged at HEAD: entrypoint presence + AST `__main__` guard,
  embedded-entrypoint equality and embedded-config pin revalidation on the pilot verify
  path (`:983-1016`, `:424-529`); `load_config` pilot branch (`:549-559`) wraps
  `ValueError`/`OSError` as `BuildError`. No `cbdaa6a..HEAD` pilot hunk touches these.

## Tests run

| Batch | Result |
|---|---|
| Focused `-k "default_harness or default_build_config_kind_pilot or default_build_unchanged or kernelspec or secret or token_literal or notebook_and_metadata or scan_for_secrets or refuses_package"`, `tests/test_build.py` | **8 passed**, 93 deselected in 27.76 s (PowerShell reported exit 1 from a stderr `UserWarning` surfacing as `NativeCommandError` despite passed output) |
| `cmd /c` rerun, kernelspec-filtered | **1 passed** in 9.20 s, clean exit |
| Temp pilot builds (`final39-nb`, `final39-scr`) + `verify_build` | notebook `da5233672929…`/428,882 B and script `1844e2331ec5…`/386,498 B built and verified |

UNKNOWN: full-suite status at HEAD (not run in this lens).

## Severity summary

| # | Item | Class | Severity |
|---|---|---|---|
| F1 | Default hash formula preserved; slug churn via shared exp6 harness | No regression / material change, safe | Info |
| F2 | Kernelspec gate | Intact | — |
| F3 | Secret patterns unchanged; verify blind to in-tar (b64) secrets | **Pre-existing**, unchanged | Low |
| F4 | 950KB cap intact; pilot notebook now 45.1% of cap | No regression | Info |
| F5 | Pilot verify tightening | Intentional, unchanged since lens 38 | Info |
