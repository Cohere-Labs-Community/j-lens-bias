# Audit 19 — Security/secrets in Exp6 diff

- **Date checked:** 2026-12-09
- **Base:** `7caa069da26d17dde109444a8823dc4e66fb9faf`
- **HEAD:** `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`
- **Scope:** committed added lines in `git diff 7caa069..HEAD`; supplemental current-file scan of `config.exp6.json`, `research/exp6/kaggle-evidence/*`, and `research/exp6/hunt-token-*.md`.
- **Handling:** candidate values were never printed. Results below contain only file:line, length, pattern class, and disposition.

## Verdict

**VERIFIED — PASS under the stated detectors.** No credential value was found in the 37,979 committed added lines across 97 changed files. The supplemental scan covered 8 current target files / 353 lines and found no credential-shaped literals. Exact and Base64 comparisons against 2 distinct locally resolved Kaggle credentials found 0 matches in either the committed added lines or the current target files.

**UNKNOWN / residual:** static scanning cannot exclude every possible custom encoding or credential format. No live authentication or credential-validity test was performed.

## Added-line scan

Detectors: `KGAT_`, `ghp_`, `sk-`, Bearer literals, supplemental `hf_`/`sk_`, and 32–44-character high-entropy assignments whose nearby name contains token/key/secret/password/credential/authorization/auth. Entropy threshold: 3.5 bits/character with both letters and digits.

- **VERIFIED:** 0 `KGAT_` matches.
- **VERIFIED:** 0 `ghp_` matches.
- **VERIFIED:** 0 `hf_`/`sk_` matches.
- **VERIFIED:** 0 high-entropy 32–44-character credential-name assignments.
- **VERIFIED:** 4 lexical pattern matches; all are ordinary prose rather than credentials:

| File:line | Length | Pattern class | Disposition |
|---|---:|---|---|
| `research/exp6/r3-c4-kaggle.md:95` | 16 | Bearer-shaped prose | English prose following the authentication keyword; not a token. |
| `research/exp6/rv5-gates.md:116` | 14 | `sk-`-shaped prose | Hyphenated English compound; not a credential. |
| `research/exp6/w1-01-das-method.md:114` | 11 | `sk-`-shaped prose | Hyphenated English compound; not a credential. |
| `research/exp6/w1-07-kaggle-audit.md:110` | 15 | Bearer-shaped prose | English prose following the authentication keyword; not a token. |

## Config, receipts, and hunt reports

**VERIFIED:** `config.exp6.json` contains no credential-bearing key or value. The only key-name match is `tokenizer_sha256`, a 64-character integrity digest, not a token.

**VERIFIED:** all 3 committed JSON receipts, the committed state JSON, the committed queued-status text file, and the current supplemental error-log text file contain no requested credential-pattern matches. Current receipt/evidence files contain no token/key/password/credential/authorization API-key fields with credential-shaped values.

**VERIFIED:** `research/exp6/hunt-token-opencode.md` contains no credential values. It reports paths, lengths, booleans, identities, and outcomes only, consistent with its stated method at lines 3–6 and 169.

**VERIFIED:** exact stripped-value, standard-Base64, and URL-safe-Base64 comparisons against 2 distinct locally resolved Kaggle credentials produced 0 matches in the committed added lines and 0 matches in the 8 current target files. Credential material was read and compared in-process only.

## Runner / resolution-order code review

### Experiment runner

- **VERIFIED:** `src/bbq_jpp/exp6_runner.py:1563-1567` delegates model/tokenizer loading to `src/bbq_jpp/runner.py`; `:1570-1575` similarly delegates lens downloads. Its CLI at `:2760-2771` parses config, loads model/lenses, and runs the experiment without resolving or printing credentials.
- **VERIFIED:** `src/bbq_jpp/runner.py:84-104` and `:132-137` call Hugging Face loading/download APIs without a token argument and without printing token values. Any Hugging Face credential resolution is implicit in the library/environment, not application logging.
- **VERIFIED:** the runner's `env.json` writer uses an explicit allowlist of runtime versions, device/dtype, loading diagnostics, revisions, and hashes (`src/bbq_jpp/runner.py:458-471`, `:570-576`); it does not dump environment variables or credentials.

### Kaggle control plane

- **VERIFIED resolution order:** account-scoped `KAGGLE_TOKEN_<ACCOUNT>` first; if absent, `KAGGLE_TOKEN_FILE_<ACCOUNT>` or the account default file; generic `KAGGLE_API_TOKEN` is refused when no scoped token is present (`ops/kaggle_ops.py:184-209`). Values are stripped, JSON `key`/`token` fields are supported, and malformed-token errors omit the value.
- **VERIFIED:** the token is injected only into the child environment after ambient Kaggle credential variables are stripped; a temporary credential home is removed in `finally` (`ops/kaggle_ops.py:387-418`). CLI stdout/stderr are captured rather than printed directly.
- **VERIFIED:** receipts sanitize exact/Base64 token variants, Bearer literals, known token prefixes, and credential environment assignments, then assert sanitization before writing (`ops/kaggle_ops.py:149-181`, `:574-614`).
- **VERIFIED:** download authorization is stripped on host changes and restricted to allowlisted Kaggle API hosts (`ops/kaggle_ops.py:248-256`, `:934-969`). API requests place the bearer only in the Authorization header (`ops/kaggle_ops.py:997-1010`).
- **VERIFIED:** the payload builder rejects several credential-shaped literals and any explicitly supplied secret/Base64 variant before build/verification (`scripts/build_kaggle.py:77-86`, `:278-293`).

## Scope notes

- The committed-diff scan excludes unrelated dirty/untracked working-tree files. The supplemental current-file scan did include the newly present untracked `research/exp6/kaggle-evidence/asura-run1-error-log.txt`; it had 0 matches.
- Raw outputs outside Git and other local OpenCode stores were not scanned. The hunt report's own limitations remain applicable.
- No credential was printed, copied into this report, or transmitted to another agent.
