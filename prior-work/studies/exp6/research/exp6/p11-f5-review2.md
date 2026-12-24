# P11-F5 Review 2 — build_kaggle entrypoint plumbing + ops collect contract (angle 2)

Check date: 2026-12-09. Reviewer scope: `scripts/build_kaggle.py` end-to-end
(entrypoint validate/render notebook+script/verify both paths/reuse), notebooks
templates, `ops/kaggle_ops.py` CLI output plumbing (build dispatch receipt,
collect `--required` parser/plumbing), `research/exp6/r3-c4-kaggle.md` collect
section (B1), `SYNTHESIS-FREEZE.md` §9.12. Temp builds only under
`C:\Users\AstralK\AppData\Local\Temp\opencode\`; **no Kaggle push, no credential
read, no subagents**. Labels: **VERIFIED** = directly observed in cited code or
local command output; **INFERRED** = consequence; **UNKNOWN** = not established.

## Verdict

**Entry-point build/verify plumbing: PASS** for both notebook and script
variants (receipts below). **Collect default-alias plan: BLOCKED as written** —
§9.12's `manifest.json`/`units.jsonl` aliases are documented in the runner but
never written, and ops collect never selects the Exp-6 set from the build
record; only the explicit `--required` set works. **Dedicated `config.exp6.json`
path: BROKEN** — the file now exists but the builder rejects it via the pilot
validator (fail-closed, no payload). Fix B1 + C1 before launch; the payload
build itself is sound.

## Plumbing trace (VERIFIED by code read)

- Validate: `validate_entrypoint` dotted-identifier + non-keyword
  (`scripts/build_kaggle.py:99-105`); harness path `src/<dotted>.py`
  (`:108-116`); presence-only membership gate ` _require_entrypoint_in_harness`
  (`:119-136`, frozen design SYNTHESIS-FREEZE §9.15 `:76`).
- Notebook render: `_apply_entrypoint_to_run_source` (`:177-195`) rewrites the
  `"-m","bbq_jpp.runner"` literal and the first `(PAYLOAD / ...)` existence
  check in `notebooks/run_cell.py:16,22`; `render_notebook` (`:307-344`) embeds
  tar b64 + files map + config, rejects `"""` in config (`:319-320`).
- Script render: `render_script` (`:347-386`) interpolates the validated
  entrypoint into `python -m <entrypoint> --config <abs path>` (`:381`).
- Hash: `compute_payload_hash` (`:406-420`) hashes code+config+harness; a
  non-default entrypoint is an extra hash input, default omitted (legacy pilot
  hash preserved). Slug/title from payload hash (`:735-736`, metadata `:389-403`).
- Verify notebook (`verify_build`, `:578-691`) and script
  (`verify_script_build`, `:504-575`): both re-derive tar/member/config/payload
  hashes, require recorded entrypoint == embedded `-m --config` target
  (`_embedded_entrypoint` `:152-174`, pip skipped), harness presence +
  recorded-path cross-check, private/GPU/internet, empty source lists, size cap
  950,000 (`:50`). `build()` calls `verify_build` before returning (`:791`).
- Ops CLI: `dispatch` build forwards `entrypoint` (`ops/kaggle_ops.py:1081-1089`);
  collect parser `--required` (`:1139-1141`) → `collect()` re-parses via
  `parse_required_artifacts` (`:855-861`, `:313-353`) → `resolve_required`
  (`:299-310`) against `name`/`outputs/name`. `collect()` never reads
  `build.json.entrypoint` (record used only for slug/verify/state, `:862-867`).

## Test attack — temp builds, account `astralks` (VERIFIED)

Final stable pair (identical harness tar for both variants; stamps stable
13:44:52 local through END; `exp6_runner.py` was being edited concurrently
during the review — 13:44:28→13:44:52 — an earlier first pair differs only in
that file's harness hash and is superseded by these receipts):

| variant | slug | payload_hash | bytes (<950,000) | code_file sha256 |
| --- | --- | --- | --- | --- |
| notebook | `qj-d57e526c9dbd` | `d57e526c9dbde96ca56eefe57c8f88d4e9d5d13ef826752728e8c7e1675b16f5` | 341,154 | `290aeeca38118392da34e28fa8188170670d465ef3b616081976e3939aa02872` |
| script | `qj-bc81f87046fe` | `bc81f87046fe7264a4bd922ca381260121b04c90826170353da1bb5adc7f755f` | 306,883 | `25a58720a38586a6f27713aa293dffc72bfa9a203afe7b4b200f43da4c8bd655` |

Shared: `harness_tar_sha256=cde12d2fb8c08e814c8da235d7ef858970500ccbd544a50020ee9c8c0b569895`,
20 harness files incl. `src/bbq_jpp/exp6_runner.py`
(sha `f05d56ff241aad2c386ba97e4252f164dfe009a43b8713fd8f2694a41e2d0614`),
`entrypoint=bbq_jpp.exp6_runner`, `entrypoint_harness_path=src/bbq_jpp/exp6_runner.py`,
metadata `astralks/<slug>`, private+GPU+internet. Internal `verify_build` and
CLI `verify` both rc=0 with the recorded entrypoint for both variants.
Notebook cell 1 contains `(PAYLOAD / "src" / "bbq_jpp" / "exp6_runner.py")` and
`"-m", "bbq_jpp.exp6_runner", "--config", "config.json"`; script contains the
same `-m` target with an absolute config path.

**Embedded config — which file (VERIFIED): `config.example.json`, NOT
`config.exp6.json`.** `config.exp6.json` appeared during this review
(untracked, mtime 2026-12-09T13:42:45 local, sha256
`24e60b2969f4cd295b7af8d6e0fc2c845769284461ac5a0f51b0c5474b9109bf`; absent at
review start). Successful builds used explicit `--config config.example.json`;
embedded + `config.json` sha256 `121a1c352e43ed3c7696bb21ff409ef89e0dcf83804c4b9521c9ed2dc3948706`
(1,332 bytes, normalized sorted JSON with Kaggle output/cache dirs forced,
`build_kaggle.py:716-718`). A no-`--config` build embeds byte-identical
normalized config (builder `DEFAULT_CONFIG`, `config.py:25-46`, equals parsed
example). Building with `--config config.exp6.json` **fails** (see C1).
Effective-config equivalence: `parse_exp6_config(example)` vs
`parse_exp6_config(config.exp6.json)` agree on ks/restarts/counts/ladders/
epochs/steps/layer/pins/dirs; sole differing key `innerval_per_category`
(None vs 4), which the runner never reads (hardcoded default via
`exp6_data.innerval_templates(...)` at `exp6_runner.py:1452`, default 4 at
`exp6_data.py:602`) — behaviourally inert today, silently ignored if edited.

## Findings

### B1 — BLOCKING (default-collect plan) — §9.12 aliases documented but never written; collect ignores entrypoint

- Freeze §9.12 requires "manifest.json/units.jsonl aliases written (collect
  default contract) + `--required manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt`
  documented" (`SYNTHESIS-FREEZE.md:73`); runner docstring repeats it as fact
  (`exp6_runner.py:32-39`).
- VERIFIED: no alias is ever written. `_copy_file_fsync` (`exp6_runner.py:246-251`)
  is defined and never called (single grep hit); no `manifest.json`/`units.jsonl`
  write exists in the runner; summary hashes (`:1941-1953`) carry no alias hashes.
- VERIFIED: ops default stays the pilot pair (`ops/kaggle_ops.py:50`,
  parser help `:1139-1141`); `collect()` does not select required artifacts from
  `build.json.entrypoint` (`:855-861`). Pure-parser attack: resolving the
  default set against a complete Exp-6 output set
  (`outputs/{manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt}`)
  returns `{}` (missing both), while the explicit §9.12 set resolves all four.
  The explicit set exactly equals runner `REQUIRED_ARTIFACTS`
  (`exp6_runner.py:197-199`) — parser accepts it verbatim (VERIFIED).
- INFERRED: this is r3-c4 B1 (`r3-c4-kaggle.md:15-27`) still open under the
  §9.12 fix plan — default collect of a successful Exp-6 kernel fails; the
  workaround (explicit `--required …`) is documented only in freeze/runner
  docstring, not in ops `--help`. Fix: actually write byte-identical aliases
  (wire `_copy_file_fsync`, record alias hashes) **or** make collect select the
  Exp-6 set from the verified build record's entrypoint; add a default-collect
  integration test. Parent must reproduce before accepting any fix claim.

### C1 — MAJOR — builder rejects the dedicated Exp-6 config; CLI leaks a raw traceback

- VERIFIED: `build --config config.exp6.json --entrypoint bbq_jpp.exp6_runner`
  exits 1 with uncaught `ValueError: missing config keys: ['alpha',
  'category_items', 'head_chunk_rows', 'readout_layers']`
  (`config.py:57` via `build_kaggle.py:233,716`); builder `main` catches only
  `BuildError` (`:818-820`), so no JSON receipt is emitted.
- INFERRED: fail-closed (no payload written), but the documented "embed
  `config.exp6.json`" path is unusable; operators must embed the pilot example
  and rely on `parse_exp6_config` defaults (`exp6_runner.py:353-372`) — currently
  equivalent (see above) but by accident of defaults, not by contract, and the
  dedicated file's `innerval_per_category` is dead config. Fix: entrypoint-aware
  config loading in the builder (validate Exp-6 knobs/pins for
  `bbq_jpp.exp6_runner` instead of pilot `validate_config`) or explicitly freeze
  "embed `config.example.json`" in the runbook; wrap config `ValueError` as
  `BuildError` for a clean receipt either way.

### m1 — MINOR — ops build receipt drops script fields

`dispatch` build returns `notebook_bytes` only (`ops/kaggle_ops.py:1085-1089`);
for a script build that is `null` and `script_bytes`/`kernel_type` are absent,
unlike the builder CLI which prints both (`build_kaggle.py:821-828`). Receipt
consumers must read `build.json` for script size. (VERIFIED by code read.)

### m2 — MINOR — asymmetries worth noting (VERIFIED by code read)

- Reuse path (`build_kaggle.py:740-758`): matching payload_hash+account returns
  the existing record without `--force` even if `--shard` differs (shard is not
  a hash input); the requested shard is silently ignored.
- `render_script` lacks the notebook's `"""`-in-config guard (`:319-320` vs
  `:347-386`); a bad config fails later at build-time verify (still fail-closed).
- `verify_script_build` checks only the transformers pin (`:533-534`), while
  notebook verify also requires numpy/pandas/scipy/scikit-learn (`:645-647`);
  build-time `runtime_requirements` filtering is shared, so risk is low.
- Presence-only entrypoint check accepts a present-but-non-runnable module
  (e.g. `bbq_jpp.config`) — frozen §9.15 design, recorded here not as a defect.

## Verified passes

- Both variants build+verify (above), bytes 341,154 / 306,883 ≪ 950,000 cap.
- Embedded entrypoint == recorded entrypoint == `bbq_jpp.exp6_runner` on both
  paths; metadata/kernelspec/privacy/GPU/internet contract holds (re-derived
  by verify at build). Existing tamper/rejection tests cited, not re-run:
  `tests/test_build.py:896-995` (custom entrypoint nb+script, tampered record),
  `:1024-1044` (ops CLI parsing), `:1106-1237` (missing-module rejection,
  presence-only config case).
- Explicit collect contract parses and resolves exactly (§9.12 set ==
  `REQUIRED_ARTIFACTS` == parser output); invalid sets rejected by parser
  (`tests/test_build.py:1014-1022`, code-read).

## Bottom line

F5 entrypoint plumbing (build/render/verify, both kernel types): **PASS**.
§9.12 collect plan as implemented: **BLOCKED** (B1 aliases unwritten, collect
entrypoint-blind) and dedicated-config path **MAJOR-broken** (C1). Ship only
via the explicit `--required manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt`
with the example-embedded config, or fix B1/C1 first. Concurrent-edit caveat:
receipts are pinned to harness tar `cde12d2f…`; re-verify after the tree settles.
