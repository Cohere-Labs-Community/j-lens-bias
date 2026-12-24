# AUDIT 15 — Config interplay

- **Date checked:** 2026-12-09
- **Scope:** `config.exp6.json` (new); pre-existing `config.example.json` and `src/bbq_jpp/config.py:validate_config`; `src/bbq_jpp/exp6_runner.py:parse_exp6_config`; `scripts/build_kaggle.py` exp6 branch; embedded config in `build/kaggle/qj-exp6/` and `build/kaggle/qj-exp6-astral/`.
- **Method:** read-only source/artifact inspection, direct pure-function probes, and focused existing pytest coverage. No source changes, no network, no Kaggle operations, no subagents.
- **Overall verdict:** **FAIL — two blocking config-contract defects.** Canonical pins and the currently embedded payload are correct, but the builder does not enforce all exp6 freezes, and the exp6 parser accepts the pilot schema. The current `config.exp6.json` itself is frozen-consistent.

## Summary of requested checks

| Check | Verdict | Evidence |
|---|---|---|
| `config.exp6.json` pins equal canonical constants | **VERIFIED PASS** | All 7 pin objects/scalars plus `primary_layer=24` and four frozen subset requests match `src/bbq_jpp/config.py:9-23,37-38` and `src/bbq_jpp/exp6_data.py:74-77`. |
| Pilot files pre-existing/unchanged | **VERIFIED PASS** | `git status --short` shows no modification to `src/bbq_jpp/config.py` or `config.example.json`; `git diff -- src/bbq_jpp/config.py config.example.json` is empty. Last commit touching both: `bb3d65a` (`fix: use repository-relative lens paths in Kaggle config`). |
| Freeze counts enforced at every layer | **VERIFIED FAIL** | Runner parser and manifest enforce the four subset sizes; builder omits `utility_items` and has no exact enforcement of other frozen knobs. See A15-01. |
| No pilot-validator/exp6-parser cross-acceptance | **VERIFIED FAIL (one direction)** | Pilot validator rejects exp6, but exp6 parser accepts the pilot schema. See A15-02. |
| Kernel-embedded config equals `config.exp6.json` content | **VERIFIED PASS** | Both exp6 builds: parsed embedded JSON equals source JSON; embedded bytes equal sibling `config.json`; SHA-256 `ecfc465f72831b5d89a33c34e725cfdd322f5befa6035d221843a39d2588a16f`; both `verify_build()` calls return `verified=True`. Raw source file bytes differ only because the builder applies canonical sorted/indent-2 JSON normalization. |

## Findings

### A15-01 — BLOCKING: builder exp6 branch is not an equivalent freeze validator

**Evidence**

1. `scripts/build_kaggle.py:322-326` defines only three frozen counts: `eval_pairs=256`, `control_pairs=128`, `train_pairs_cap=512`. The canonical fourth count, `utility_items=128` (`src/bbq_jpp/exp6_data.py:77`), is absent from the builder freeze table.
2. `scripts/build_kaggle.py:370-375` checks only those three keys when present. Absent keys fall back at runtime; present wrong values fail. There is no `utility_items` check.
3. `scripts/build_kaggle.py:376-388` accepts any nonempty-or-empty **subset** of allowed ks values, including `ks=[]`; it does not enforce the runner's exact `[1,2,4,8,16]` order/content freeze (`src/bbq_jpp/exp6_runner.py:378-388`).
4. The builder has no exact freeze checks for `epochs=50` or `restarts=3`, both enforced by the runner (`src/bbq_jpp/exp6_runner.py:390-405`).
5. Builder revalidation uses this same weaker helper at `scripts/build_kaggle.py:498-506` and is invoked by both verify paths (`:860-864`, `:989-993`), so a fully re-signed invalid exp6 payload can pass builder verification.

**Reproduction (direct builder helper vs runner parser)**

| Mutation to valid `config.exp6.json` | Builder `_validate_exp6_config_pins` | Runner `parse_exp6_config` |
|---|---|---|
| `ks=[1]` | ACCEPT | REJECT |
| `utility_items=1` | ACCEPT | REJECT |
| `epochs=30` | ACCEPT | REJECT |
| `restarts=1` | ACCEPT | REJECT |

Thus “freeze counts enforced at every layer” is false. In particular, a builder-produced exp6 config with `utility_items=1` passes build and verify but fails when the embedded runner starts. This is a late-failure / packaging-contract defect, not evidence that the current valid payload has wrong counts.

**Required disposition:** make the builder exp6 helper enforce the same exact canonical contract as the runner (at minimum all four frozen subset counts, exact ks/epochs/restarts and typed values), or share one validator. Add builder-and-verify negative tests for every mismatch, including a re-signed wrong-count payload. Existing tests cover only wrong `eval_pairs` (`tests/test_build.py:1570-1581`) and wrong lens pins (`:1583-1600`), so they do not close this gap.

### A15-02 — BLOCKING against the stated isolation requirement: exp6 parser accepts pilot config

**Evidence**

- `parse_exp6_config` merges into `DEFAULT_CONFIG` (`src/bbq_jpp/exp6_runner.py:375-376`), supplies exp6 defaults, and deliberately never calls pilot `validate_config`. It therefore accepts `config.example.json`, filling absent exp6 fields with defaults.
- Direct probe: `parse_exp6_config(load_config("config.example.json"))` **succeeds**.
- The builder deliberately permits this same direction (`scripts/build_kaggle.py:517-552`) and an existing test requires it: `tests/test_build.py:1336-1363`, `test_pilot_config_with_exp6_entrypoint_builds_runner_defaults`, explicitly asserts that both `config.example.json` and no config build under the exp6 entrypoint.
- The reverse direction is correctly closed: `validate_config(config.exp6.json)` raises `ValueError: missing config keys: ['alpha', 'category_items', 'head_chunk_rows', 'readout_layers']`; builder default-entrypoint test at `tests/test_build.py:1389-1397` requires rejection.

**Impact:** the requested “no path for pilot validator to silently accept exp6 config **or vice versa**” is only half satisfied. A pilot-shaped payload can be labelled `config_kind="exp6"` and built/verified; the runner then silently substitutes defaults. This may be an intentional compatibility choice, but it contradicts this audit's explicit schema-isolation criterion and should either be rejected or explicitly accepted as a documented waiver before release.

**Required disposition:** add an exp6-schema discriminator (or reject pilot-only shape / require exp6 knobs), and update the currently opposite test expectation; alternatively record an explicit decision waiving schema isolation. Do not describe the current implementation as mutually isolated.

## Additional observations

### O15-01 — `innerval_per_category` is accepted but operationally ignored (LOW)

`config.exp6.json:21` says `innerval_per_category: 4`, and both builder and runner parser accept a tampered value such as `99`. Runtime never reads this config key: `run_exp6` calls `exp6_data.innerval_templates(template_splits)` with its default 4 (`src/bbq_jpp/exp6_runner.py:1656`), and `train_subsample`/`exp6_manifest` likewise recompute the frozen default independently (`src/bbq_jpp/exp6_data.py:602-614,845-859`). Consequently execution remains at the frozen bottom-4 set, but the config presents an ineffective knob. Either reject non-4 values in both validators or remove the key and document the hardcoded freeze. **No execution-count impact reproduced.**

### O15-02 — Ladder values are configurable, not exact-value frozen (INFORMATIONAL)

The runner validates positive integer ladders and canonicalizes order/duplicates (`src/bbq_jpp/exp6_runner.py:410-414`); the builder does not validate them at all. The source config values are the documented defaults `[10,5,3]` and `[20,10,5]`. Because M1 deliberately selects ladder arms (`project_plan`), this audit does **not** classify configurable ladder requests as a freeze violation; it is recorded to avoid conflating them with the exact-count failures above.

### O15-03 — Current payload hash verification is clean (VERIFIED)

For both `build/kaggle/qj-exp6` and `build/kaggle/qj-exp6-astral`:

- `config.json` SHA-256: `ecfc465f72831b5d89a33c34e725cfdd322f5befa6035d221843a39d2588a16f`
- extracted embedded config SHA-256: same
- embedded bytes == sibling `config.json` bytes: true
- parsed embedded object == parsed `config.exp6.json`: true
- recorded `embedded_config_sha256` matches: true
- `build_kaggle.verify_build(...)[verified]`: true

The raw `config.exp6.json` file SHA-256 is `24e60b2969f4cd295b7af8d6e0fc2c845769284461ac5a0f51b0c5474b9109bf`; its sorted/indent-2/newline normalization has the embedded hash above. This is the builder's documented normalization (`scripts/build_kaggle.py:1068`; `tests/test_build.py:1326-1334`), not a content mismatch.

## Verification commands/results

- Direct canonical equality probes: model ID/revision, tokenizer SHA, lens-repo revision, BBQ revision, both lens paths, both lens SHAs, layer 24, and subset counts 256/128/512/128 — **all true**.
- Direct pilot/exp6 cross-validation probes — results in A15-02.
- Direct builder/runner mutation matrix — results in A15-01.
- `python -m pytest tests/test_exp6_runner.py tests/test_build.py -q -k "config or main_guard or exp6_config or pilot_config_with_exp6 or exp6_eval_pairs or resigned_exp6"` — **25 passed, 107 deselected in 107.96s**. Passing tests do not negate the findings: the suite explicitly expects pilot→exp6 acceptance and does not cover the missing builder freeze cases.

## Release recommendation

**Do not treat config interplay as fully audited/closed.** Preserve the current valid embedded payload and its hashes, but resolve A15-01 before any further exp6 build is considered freeze-equivalent. Resolve or explicitly waive A15-02 because it fails the requested validator-isolation property. O15-01 is non-blocking for execution but should be cleaned up to avoid misleading configuration provenance.
