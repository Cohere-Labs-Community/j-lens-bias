# AUDIT 13 — `scripts/build_kaggle.py` pilot/exp6 separation

**Check date:** 2026-12-09  
**Status:** PASS with one **non-blocking, LOW** reuse-path finding. The pilot payload hash formula and generated default payload bytes are unchanged.  
**Diff audited:** `7caa069..HEAD` (`HEAD = cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`) for `scripts/build_kaggle.py`.  
**Method:** read-only source audit plus offline temporary builds. No Kaggle/API/network contact. No subagents.

## VERIFIED — new exp6 features are branch-scoped

1. **Entrypoint support.** `--entrypoint` defaults to `bbq_jpp.runner`; the name is validated as a dotted, non-keyword Python module path (`scripts/build_kaggle.py:53-56`, `:101-118`, `:1161-1163`). The default renderer path is an identity transformation for the notebook (`_apply_entrypoint_to_run_source`); the script substitution renders the same literal as before (`:694-697`). New record fields `entrypoint`, `entrypoint_harness_path`, and `config_kind` are outside the default hash input (`:1113-1126`).
2. **Config branch.** The default entrypoint retains the original pilot `_load`/`validate_config` flow and forced Kaggle directories (`:509-536`). Only a non-default entrypoint takes the new JSON-loading/exp6-pin-validation branch (`:538-552`). The new exp6 checks are in `_validate_exp6_config_pins` (`:326-393`), not `src/bbq_jpp/config.py`.
3. **AST guard.** `_entrypoint_has_main_guard` parses harvested source and requires a top-level `ast.If` with one `__name__ == "__main__"` equality comparison, in either operand order (`:133-166`). It rejects comments, strings, nested guards, non-equality tests, empty input, and unparseable source. Build and both verify paths use the shared presence-plus-guard helper (`:181-207`, `:838-845`, `:960-967`). This also applies to the default pilot runner: a pilot harness without a genuine guard is now rejected earlier. This is an intentional hardening change, not a silent payload change.
4. **Verify revalidation.** Both verify paths revalidate the embedded config, dispatching to pilot or exp6 validation from the recorded entrypoint (`:498-506`, `:860-864`, `:989-993`). Pilot validation first calls the repository validator and additionally compares any supplied tokenizer/lens/BBQ pins to canonical values (`:424-496`). Thus a fully re-signed pilot config with a wrong lens pin or `primary_layer=99` is now rejected. This intentionally makes pilot verification stricter than `7caa069`, while ordinary valid and legacy pilot records still pass.
5. **Pilot config error type.** Pilot `ValueError` and `OSError` are now wrapped in `BuildError` (`:533-536`). This changes the Python API exception type for invalid/unreadable pilot configs; the code documents it as deliberate clean-CLI-receipt behavior. CLI exit code 3 is preserved.

## VERIFIED — default pilot payload hash and bytes are unchanged

The original digest construction remains verbatim at `scripts/build_kaggle.py:722-736`:

```text
SHA256(b"bbq-jpp-payload-v1\0")
  || name || NUL || uint64_be(len(data)) || SHA256(data)   # run.ipynb/run.py
  || name || NUL || uint64_be(len(data)) || SHA256(data)   # config.json
  || for each sorted harness name:
       b"pkg\0" || name || NUL || bytes.fromhex(sha256)
```

For `bbq_jpp.runner`, no `entrypoint\0` suffix is appended. The three-argument `compute_payload_hash(code, config, harness)` call therefore remains valid for the pilot.

I loaded the exact `7caa069` builder from a temporary file and built both kernel types against the same current repository root, then built with HEAD using the default entrypoint. Results:

| Kernel | Baseline payload hash | HEAD default payload hash | Code bytes | Config bytes | Harness map | Metadata bytes | Baseline record under HEAD verify |
|---|---|---|---|---|---|---|---|
| Notebook | `dbecd9f72df32210d89a703e7072a4c365b27cea0e7b484fae5b61f27aee95f5` | identical | identical | identical | identical | identical | passes |
| Script | `a84968c4dfaa91dbd6643d6900a8185389cf4f713e6f1b8a73e82b9e1d598d15` | identical | identical | identical | identical | identical | passes |

**INFERRED:** Because all hashed artifacts and the hash algorithm match, pilot payload identity and slug are preserved for an unchanged pilot repository state. The comparison does not claim that today's full harness equals the historical repository's harness; it isolates builder behavior by holding the root constant.

## VERIFIED — focused tests

Command (offline; temporary pytest outputs only):

```text
python -m pytest tests/test_build.py -q -k "build or verify or config or payload_hash or entrypoint"
```

Result: **84 passed in 247.28 s (0:04:07)**. Coverage exercised included default notebook/script build and verify, legacy three-argument hash recomputation, idempotent reuse, custom entrypoint builds, missing/non-runnable entrypoint rejection, AST-guard positives/negatives, pilot/exp6 config validation, and fully re-signed wrong-pin/frozen-value rejection. The run emitted only a Python 3.14/Pydantic V1 compatibility warning from the installed `langsmith` package.

## LOW — reuse path trusts stale record entrypoint metadata

At `scripts/build_kaggle.py:1095-1107`, reuse is selected by `payload_hash` plus `account`, but the returned `entrypoint` and `config_kind` come from the existing record rather than being checked against the requested/default entrypoint.

Reproduced offline: build a valid default pilot, change only stored `entrypoint` to `bbq_jpp.exp6_runner` and `config_kind` to `exp6`, then call `build(..., entrypoint` omitted). The call returns `reused: true`, `entrypoint: bbq_jpp.exp6_runner`, `config_kind: exp6`; the subsequent `verify_build` rejects the record.

**Impact:** no pilot payload bytes or hash change, and a normal subsequent verify fails closed. However, the build API/CLI can return success with incorrect entrypoint metadata for a stale/tampered record. Suggested fix: require `existing.get("entrypoint", DEFAULT_ENTRYPOINT) == entrypoint` (and derived `config_kind` equality) before reuse, or return the requested values only after validating the existing record. This is **not blocking** for the audited pilot default path.

## Verdict and limits

- **VERIFIED:** No regression in the default pilot payload hash formula, generated notebook/script bytes, normalized config bytes, harness map, or kernel metadata under a fixed root.
- **VERIFIED:** New entrypoint/config/AST/revalidation machinery is separated from normal pilot build behavior, with the explicitly noted stricter verify/error-type/guard changes.
- **UNKNOWN:** No remote Kaggle state or execution was inspected; this audit makes no claim about remote payloads.
