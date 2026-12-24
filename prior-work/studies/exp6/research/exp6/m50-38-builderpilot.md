# Lens 38 — `build_kaggle` PILOT-path regression audit (7caa069..HEAD)

- Scope: `git diff 7caa069..HEAD` restricted to the pilot (default-entrypoint) path of
  `scripts/build_kaggle.py`: default-entrypoint hash formula, papermill kernelspec gate,
  secret scan, 950KB cap, reuse path. Read-only audit; no code changed.
- Revisions: base `7caa069da26d17dde109444a8823dc4e66fb9faf` → HEAD
  `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69` ("docs(exp6): token found, unpinned re-push…").
- Method: diff inspection + pristine `git archive` extracts of both revisions under
  `%TEMP%\opencode\m38-{base,head}` (build/verify/cross-version/reuse/secret probes run there,
  not on the dirty working tree) + focused pytest batches on the working tree.
- Label key: VERIFIED = directly observed by probe/test; INFERRED = follows from cited code;
  UNKNOWN = not established.

## Verdict

No regression in the pilot hash formula, kernelspec gate, secret patterns, or size cap
(all byte-identical constants/formulas; verify-time gating for pilot was *strengthened*).
Two material qualifications: (1) the end-to-end pilot payload hash/slug **did** change,
solely because the harvested harness now includes 9 exp6 modules — "hash preserved" holds
formula-for-formula on identical inputs, not across these revisions; (2) two pre-existing
reuse-path gaps and one pre-existing verify-time secret-scan gap are unchanged by this diff.

## Findings

### F1 — Default-entrypoint hash formula: unchanged (VERIFIED, no regression)

- `compute_payload_hash` (`scripts/build_kaggle.py:722-736`): the `entrypoint\0…` term is
  appended **only** when `entrypoint != DEFAULT_ENTRYPOINT` (`:734-735`), with the stated
  rationale that the default is already hashed via the code bytes (`:731-733`).
- Probe (HEAD extract, real HEAD render): replicated base formula (sha256-bounded
  `bbq-jpp-payload-v1\0`, name+len+digest for `run.ipynb`/`config.json`, then sorted
  `pkg\0name\0digest` terms — identical code at base) == new default == new explicit-default
  == `dbecd9f72df32210d89a703e7072a4c365b27cea0e7b484fae5b61f27aee95f5`; non-default
  (`bbq_jpp.exp6_runner`) differs. `config_kind` is recorded in `build.json` (`:1123`) but is
  **not** a hash input (`:1059-1061`).
- Tests passed: `test_default_harness_path_and_hash_formula_unchanged`,
  `test_default_build_config_kind_pilot_hash_unchanged`
  (`tests/test_build.py:1410-1423`, legacy 3-arg recomputation still matches),
  `test_default_build_unchanged_deterministic`, `test_custom_entrypoint_notebook_and_script`.

### F2 — End-to-end pilot slug churn from harness expansion (VERIFIED, material change)

- `_iter_package_sources` (`:555-572`) harvests **all** `src/bbq_jpp/**/*.py` (`rglob`, `:560`)
  for every entrypoint. HEAD adds 9 modules vs base: `controls, das_train, diffpca,
  downstream, exp6_analysis, exp6_data, exp6_runner, frame_interchange, overlap`.
- Measured (pristine extracts, default config, shard 0):
  base harness 11 files / 354,668 B raw / tar.gz 81,881 B / notebook **137,462 B** /
  payload `a0e0125cb555b8aee906c3e93e6c80d86551cc6d9704ec7001bb07c3f2168aec`;
  HEAD harness 20 files / 928,032 B raw / tar.gz 223,483 B / notebook **363,147 B** /
  payload `dbecd9f72df3…` (above). Normalized pilot `config.json` bytes are identical
  across revisions (sha256 `121a1c352e43…`, 1,332 B, both) — the churn is harness-only.
- All pilot runtime sources are untouched by the diff (`git diff --stat 7caa069..HEAD` over
  `runner.py, config.py, analysis/data/editing/lenses/prompts/visualize/__init__.py,
  notebooks/, pyproject.toml, requirements.txt` is empty), and `runner.py:21-25` imports
  only baseline modules — the exp6 files are dead weight in the pilot tar, not pilot code.
- Consequence (INFERRED from `:1092-1112`): a pre-existing pilot build dir will hash-mismatch
  and be refused without `--force`. Safe direction, but any claim that the pilot slug/build
  identity is preserved *across this diff* is false; only the formula is preserved.

### F3 — Papermill kernelspec gate: unchanged and intact (VERIFIED)

- `KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}`
  (`:60`) is identical at base and HEAD (probe compared both extracts).
- Render embeds it exactly (`:654`); verify enforces exact dict equality
  (`:939-940`, "kernelspec must be exactly python3") — extra/missing keys or
  `name="python"` all fail. `nbformat 4.5` + `language_info.name == "python"` also gated
  (`:937-942`).
- Test `test_verify_rejects_tampered_metadata_and_kernelspec` (re-signed `name="python"`)
  passed in the focused batch. Script kernels have no kernelspec (papermill n/a) — unchanged.

### F4 — Secret scan: patterns/body unchanged; one pre-existing verify gap (VERIFIED)

- `SECRET_PATTERNS` (`:77-86`) and the `scan_for_secrets` body (`:278-293`) have **no**
  +/- lines in `7caa069..HEAD` (pattern lists probed equal in both extracts).
- Build-time coverage (plaintext): every harvested source (`:1050-1051`), config (`:1069`),
  rendered code (`:1082`), metadata (`:1089`); HEAD harness scans clean in probe.
  `test_build_refuses_package_with_embedded_token` passed. Ops-level verify passes supplied
  secrets (`ops/kaggle_ops.py:619`); the builder CLI verify passes none (`:1188`), so the
  supplied-value variant check is API/ops-only there (pattern scan still active).
- **Pre-existing gap (not introduced here):** verify scans on-disk file bytes only
  (`:923-928`); the harness lives b64-encoded inside the notebook, so a token-shaped literal
  inside a tar member is not pattern-matched. Probe: appended an `hf_…` literal to
  `prompts.py`, fully re-signed tar/hashes/payload/metadata — build-scan caught the file,
  but `verify_build` **passed** (`verified=True`, hash `1b08ab726e3a…`). Normal path is safe
  (build gate catches harvested sources); verify-alone is not a secret-content proof.

### F5 — 950KB cap: unchanged, headroom consumed (VERIFIED)

- `MAX_NOTEBOOK_BYTES = 950_000` (`:52`) identical at both revisions. Enforced at build for
  both kernel types (`:1080-1081`) and at verify (notebook `:931-932`; script `:832-833`,
  also size-vs-record).
- HEAD committed pilot: notebook 363,147 B (38.2% of cap), script 326,846 B; base pilot
  notebook was 137,462 B (14.5%). The diff alone consumed +225,685 B (+164%) of pilot
  notebook budget via F2. No breach; failure direction remains fail-closed.
  `test_build_notebook_and_metadata_contract` (asserts ≤ cap on the real/root build) passed.

### F6 — Reuse path: core condition unchanged; legacy synthesis works; 2 pre-existing gaps (VERIFIED)

- Diff adds only return-shape synthesis on reuse (`:1098-1107`: `entrypoint` /
  `entrypoint_harness_path` / `config_kind` defaulted from the *existing* record). The reuse
  condition — `payload_hash` + `account` match (`:1096`) — is byte-equivalent to base.
- Probes on the HEAD extract (default pilot, shard 0):
  - **Shard silently ignored (pre-existing):** re-`build` same dir with `shard=1` or
    `shard=None` returned `reused=True` with the old record (`shard=0`,
    slug `qj-dbecd9f72df3-s0`). Shard is not a hash input and not compared. Risk: a caller
    consuming the returned slug believes a different shard. No test covers this
    (`test_build_is_idempotent_and_refuses_overwrite` covers same-shard reuse +
    changed-config refusal, and passed).
  - **Tampered-on-disk reuse without verify (pre-existing):** after appending a byte to
    `run.ipynb`, re-`build` still returned `reused=True` (no `verify_build` call on the
    reuse branch). Mitigated only if the caller/ops re-verifies before push.
  - Safe directions confirmed: `kernel_type="script"` mismatch → refuse;
    `entrypoint="bbq_jpp.exp6_runner"` mismatch → refuse (extra hash term + different code
    bytes); different account → refuse. All via the `:1108-1109` overwrite refusal.
  - Legacy compatibility: a record with the three new fields stripped reused correctly
    (synthesized `bbq_jpp.runner` / `src/bbq_jpp/runner.py` / `pilot`).

### F7 — Verify-time tightening on the pilot path (VERIFIED, intentional, backward-compatible)

- New pilot verify gates in this diff: entrypoint presence + AST top-level `__main__` guard
  (`:960-964` via `:134-202`; shipped `runner.py:608` has the guard and the file is unchanged),
  embedded-entrypoint equality (`:965-971`, incl. legacy records defaulting to
  `bbq_jpp.runner` at `:960`), and embedded-config revalidation with canonical pin equality
  (`:992-993` → `:452-506`). A base-buildable pilot with shape-valid but non-canonical
  lens/tokenizer pins — accepted by base verify, which checked only `output_dir` — now
  fails verify (`test_verify_rejects_resigned_pilot_wrong_lens_pin` passed; cf.
  `tests/test_build.py:1560`).
- **Backward compatibility confirmed by probe:** a pilot built with the *base* builder
  (137,462 B, no `entrypoint` field in `build.json`) verifies **OK** under the HEAD builder
  (`entrypoint=bbq_jpp.runner, config_kind=pilot, verified=True`).
- `load_config` pilot branch (`:526-536`) now wraps `ValueError`/`OSError` as `BuildError`
  (clean CLI receipt, exit 3) instead of propagating — behavior change in the fail-closed
  direction only.

## Tests run (focused, working tree)

| Batch | Result |
|---|---|
| `-k kernelspec/secret/token_literal/idempotent/notebook_and_metadata/embeds_package/script_payload/embedded_config/scan_for_secrets/refuses_package_with_embedded_token` | **9 passed**, 87 deselected (31.66 s) |
| Default-hash tests: `test_default_harness_path_and_hash_formula_unchanged`, `test_default_build_config_kind_pilot_hash_unchanged`, `test_default_build_unchanged_deterministic`, `test_custom_entrypoint_notebook_and_script` | **4 passed** (6.57 s) |
| `test_verify_rejects_resigned_pilot_wrong_lens_pin`, `test_main_guard_helper_is_ast_top_level_eq_only`, `test_default_harness_path_and_hash_formula_unchanged` (via `cmd /c`, exit 0) | **3 passed** (5.89 s) |

Caveats: (a) the working tree at audit time carried concurrent, exp6-only uncommitted edits
to `scripts/build_kaggle.py` (`_validate_exp6_config_pins` ks/count freezes, hunks
`@@323-372` only — no pilot-branch lines) and `tests/test_build.py`; HEAD-committed behavior
above was probed on pristine extracts, so these results are not contaminated by them.
(b) Two PowerShell runs reported shell exit 1 from a stderr `UserWarning` surfacing as
`NativeCommandError` despite "passed" output; the `cmd /c` rerun gave a clean exit 0.
UNKNOWN: full-suite status and any post-audit working-tree changes to pilot lines.

## Severity summary

| # | Item | Class | Severity |
|---|---|---|---|
| F1 | Default hash formula preserved | No regression | — |
| F2 | Pilot slug churn (harness now bundles exp6) | Material change, safe (refuse-overwrite) | Info |
| F3 | Kernelspec gate | Intact | — |
| F4 | Verify secret-scan blind to in-tar secrets | **Pre-existing**, unchanged | Low |
| F5 | 950KB cap intact, headroom 38.2% used | No regression | Info |
| F6a | Reuse ignores requested shard | **Pre-existing**, unchanged | Low–Med |
| F6b | Reuse returns without verifying on-disk build | **Pre-existing**, unchanged | Low |
| F7 | Pilot verify tightening (guard/pins/embedded entrypoint) | Intentional, legacy-canonical OK | Info |
