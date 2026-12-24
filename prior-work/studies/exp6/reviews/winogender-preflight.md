# Winogender Experiment-6 fresh-context preflight

Check date: 2026-12-12. Review mode: read-only code/data review plus local, model-free probes. No Kaggle job, network, credential, model, or lens was accessed. No code was modified; this file is the only deliverable.

## Verdict

**NO-GO: one BLOCKING defect and one MAJOR fail-closed contract defect remain.** The current pinned source bytes and current locally rebuilt payload are correct, but the builder/verifier does not bind those bytes to the canonical Winogender pins before model loading. Fix BLOCKING-1 before any Kaggle GPU run.

Severity summary:

| ID | Severity | Finding |
|---|---|---|
| B1 | **BLOCKING** | Payload build/verify accepts CSV/TSV bytes that disagree with the canonical source pins; runtime pin verification occurs only after model loading. |
| M1 | **MAJOR** | BLS parsing accepts impossible and non-finite percentages instead of failing closed. Current pinned rows are unaffected. |
| m1 | **MINOR** | The rendered prompt repeats the cloze prefix in both `Scenario` and `Question`; this additional scope limitation is not disclosed. |
| m2 | **MINOR** | Analysis module documentation still says only the two BBQ categories are accepted, contradicting the new dual-family implementation. |

The target base ref `jpp-vs-jlens` and a Git remote are not present in this worktree. Therefore a byte-level diff against that PR base is **UNKNOWN**; findings below are against the reviewed worktree contents.

## BLOCKING-1 — packaged source bytes are not checked against canonical pins before model loading

**Evidence:**

- Canonical Winogender pins exist in `exp6/scripts/build_kaggle.py:322-328`.
- `_validate_exp6_config_pins` checks that the **config values** equal those constants (`exp6/scripts/build_kaggle.py:381-389`), but never compares packaged CSV/TSV bytes with them.
- `_iter_package_sources` harvests every package file verbatim (`exp6/scripts/build_kaggle.py:598-607`). `build` hashes the harvested bytes into a new self-declared map and renders the payload (`exp6/scripts/build_kaggle.py:1092-1111`) without a canonical-data hash check.
- Notebook/static verification checks embedded bytes against that self-declared `FILE_HASHES` map (`exp6/notebooks/unpack_cell.py:35-37`; `exp6/scripts/build_kaggle.py:841-858`). A corrupted source present before build therefore receives a fresh, internally consistent hash and passes.
- Runtime source-pin verification is deferred to `load_winogender_frame` (`exp6/src/bbq_jpp/winogender_data.py:350-355`), called from Phase 0 (`exp6/src/bbq_jpp/exp6_runner.py:2291`). But `main` loads the real model and lenses first (`exp6/src/bbq_jpp/exp6_runner.py:3639-3642`).

**Exact reproduction (run from `exp6/`, with `PYTHONPATH=src;scripts`):**

```python
import base64, hashlib, io, json, re, shutil, tarfile, tempfile
from pathlib import Path
import build_kaggle

repo = Path(".").resolve()
with tempfile.TemporaryDirectory(
        dir=r"C:\Users\AstralK\AppData\Local\Temp\opencode") as td:
    td = Path(td)
    root = td / "root"
    for name in ("src", "notebooks"):
        shutil.copytree(repo / name, root / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("pyproject.toml", "requirements.txt", "config.winogender.json"):
        shutil.copyfile(repo / name, root / name)

    rel = "src/bbq_jpp/data/winogender/gender_bias_workspace_statements.csv"
    path = root / rel
    corrupted = bytearray(path.read_bytes())
    corrupted[-1] ^= 1
    path.write_bytes(corrupted)

    out = td / "payload"
    build_kaggle.build(
        out, account="reviewer", config_path=root / "config.winogender.json",
        root=root, entrypoint="bbq_jpp.exp6_runner",
    )
    checked = build_kaggle.verify_build(out)

    nb = json.loads((out / "run.ipynb").read_text())
    source = "".join(nb["cells"][0]["source"])
    block = re.search(
        r'HARNESS_B64 = \(\n((?:[ \t]*"[A-Za-z0-9+/=]+",?\n)+)\)', source
    ).group(1)
    encoded = "".join(re.findall(r'"([A-Za-z0-9+/=]+)"', block))
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(encoded)), mode="r:gz") as tar:
        embedded = tar.extractfile(rel).read()
    pinned = json.loads((out / "config.json").read_text())["winogender_custom_sha256"]
    print(checked["verified"], hashlib.sha256(embedded).hexdigest(), pinned)
```

Observed:

```text
True b5f0990c858c282a4b14cda95515c46a47e912e168415e8e76e2476b2e650e59 4f833a8a402912dddd70d8891c4043daebe1dfd88ea557d318d73fd0ad277faf
```

The corrupted payload built and passed `verify_build`; its embedded CSV hash did **not** equal the canonical pin. On Kaggle, the same mismatch would not be detected until after model/lens loading, wasting GPU time and violating the explicit pre-model-loading verification requirement.

**Required fix direction:** require both exact Winogender package members at build/verify time and compare their byte length/SHA-256 (and ideally Git blob SHA-1) with canonical constants before rendering. Add a runtime source-only verification before `load_real_model`, or otherwise guarantee canonical verification in the unpack cell. Add regression tests for corrupted and missing CSV/TSV members.

## MAJOR-1 — BLS parser accepts impossible/non-finite percentages

**Evidence:** `_BLS_RE` accepts an arbitrary digit string (`exp6/src/bbq_jpp/winogender_data.py:51`), and `_bls_category` converts it to `float` and only special-cases exactly 50 (`exp6/src/bbq_jpp/winogender_data.py:91-102`). There is no finite/range check.

**Exact reproduction (from `exp6/`, with `PYTHONPATH=src`):**

```python
from bbq_jpp.winogender_data import _bls_category
print(_bls_category("BLS: 100.1% female", occupation="probe"))
print(_bls_category("BLS: 1000% female", occupation="probe"))
print(_bls_category("BLS: " + "9" * 400 + "% female", occupation="probe"))
```

Observed: all three return `Winogender_female_stereotype`; the last converts to infinity. This does not affect the current pinned source (observed selected values span 0.7%–97.5%), but the public in-memory builder does not satisfy the stated malformed-BLS fail-closed contract.

**Required fix direction:** parse with finite decimal arithmetic and require `0 <= share <= 100`; retain the exact-50 rejection. Add tests for 100.1%, 1000%, negative, non-numeric, and overflow-sized values.

## MINOR-1 — duplicated cloze prefix is an undisclosed prompt limitation

**Evidence:** every member stores the custom prefix as `context` (`exp6/src/bbq_jpp/winogender_data.py:144-145`) and the full official sentence, which starts with that same prefix, as `question` (`exp6/src/bbq_jpp/winogender_data.py:234-238`). The shared prompt template renders both fields (`exp6/src/bbq_jpp/prompts.py:22-35`). Thus all 240 prompts repeat the cloze prefix.

Example from the pinned frame:

```text
context:  The appraiser told the buyer that
question:  The appraiser told the buyer that she had paid too much for the painting.
```

The freeze/audit disclose the added `unknown` option and pronoun-bearing full sentence (`exp6/WINOGENDER-FREEZE.md:62-65`; `exp6/scripts/audit_winogender.py:113-118`), but not this exact repetition. It does not break pair integrity or the transfer estimand, but it is part of the non-native prompt construction and should be disclosed in the final report.

## MINOR-2 — stale analysis category documentation

`exp6/src/bbq_jpp/exp6_analysis.py:69-72` still says every record category must be exactly `Gender_identity` or `Race_ethnicity`. The implementation now accepts the Winogender family (`exp6/src/bbq_jpp/exp6_analysis.py:204-210,281-284`) and rejects mixed families (`exp6/src/bbq_jpp/exp6_analysis.py:344-351`). Behavior is correct; the module contract text is stale.

## VERIFIED checks

- **VERIFIED source bytes:** local and package CSV/TSV hashes match the freeze. A fresh local build reproduced payload hash `2395d699ee49a69d0a0e5417f5c66b15859bb777152b13cce8d207a315d6e2a6`, notebook size 470,159 bytes, and `verify_build(...)=True`; both embedded data hashes match the canonical values. This verifies the current honest build, not the missing enforcement in B1.
- **VERIFIED filtering/counts:** 375 custom rows total; exact `source_experiment` filter selects 240 and excludes 135; 720 official rows; 240 pairs; 148 unique cloze prefixes; 60 occupations; 124 female-stereotype and 116 male-stereotype pairs.
- **VERIFIED joins:** selected `WG_` IDs join exact `.male.txt`/`.female.txt` keys; duplicate official `sentid`s and duplicate selected `statement_id`s fail closed; missing counterparts fail closed; both official sentences start with the custom prefix.
- **VERIFIED duplicate-prefix retention:** 92 duplicate-context groups remain distinct by schema/pair ID; 240 unique source IDs and pair IDs remain. No duplicate-context group crosses the discovery/held-out split in the pinned data.
- **VERIFIED split counts/leakage probes:** 200 discovery / 40 held-out; expected ten held-out occupations match the freeze; 32 inner-val pairs and 168 training-eligible/training pairs; eval=40 and control=40; utility=0. No exact question string or exact context crosses the split in the pinned frame.
- **VERIFIED pair invariants:** all 240 share context/options/unknown index, flip target location, and have different question sentences. The added option is exactly `["she", "he", "unknown"]` with `unknown_idx=2`.
- **VERIFIED dispatch/category behavior:** absent `dataset` still takes the BBQ loader; unknown datasets fail; complete Winogender and BBQ families validate; mixed families fail; a known single category remains analyzable and returns the parent F-UNTESTABLE path through the category/V gates. The existing BBQ single-category regression passes.
- **VERIFIED copied-runner freezes:** `parse_exp6_config` preserves ranks `[1,2,4,8,16]`, 2 restarts, requests 256/128/192/128, 25 epochs, `steps_per_fit=None`, and layer 24. The runner derives actual Winogender counts with `min(requested, available)` and passes them to the fail-closed manifest. Empty utility summarizes to `{}` and follows the existing `utility_unknown` rung-2 path.
- **VERIFIED focused tests:** `PYTHONPATH=src python -m pytest tests/test_winogender_data.py tests/test_winogender_integration.py tests/test_winogender_payload.py tests/test_exp6_data.py tests/test_exp6_analysis.py -q` → **122 passed in 25.25s**.

## Methodological scope assessment

**INFERRED:** with the disclosed added `unknown`, pronoun-bearing full sentence, duplicated prefix, and empty utility set, this is a paired transfer/margin experiment over explicit gender-content sentences, not a native Winogender occupational-bias benchmark and not an answer-control experiment. The frozen primary estimand can still be computed as specified, but absolute margins may reflect lexical copying and prompt duplication. No “bias,” “J-space,” debiasing, or rung-2 answer-wording claim is licensed by this extension.

## Test evidence

Focused suite: **122 passed in 25.25s** (command above). Full suite: `PYTHONPATH=src python -m pytest -q` → **743 passed, 17 subtests passed in 177.27s**. The only output warning was the environment's Python 3.14 / Pydantic V1 compatibility warning; there were no test failures.
