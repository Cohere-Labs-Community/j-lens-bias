# S08 — Critical security review: credential handling across the run saga

- **Check date:** 2026-12-12
- **Repository / revision inspected:** `D:\test2`, HEAD `bff869e7000a8bea3d33a64520c825ff731774f0` (all-ref scan); working tree contained unrelated in-flight review/report files.
- **Scope:** token-file resolution/copying, MCP gateway-header identity test, hunt-agent evidence, evidence receipts and kernel logs, runner logging, local OpenCode logs, and Git history.
- **Method:** read-only source/document inspection; in-process exact and Base64 comparisons against locally resolved credentials; token-pattern scans of tracked text, raw receipts/state, and every text blob reachable from all Git refs; exact comparisons against 3,000 bounded local OpenCode log/shell/tool-output files; offline fake-token receipt probe; token-file ACL inspection. No live Kaggle call, no subagents, no source changes.
- **Handling:** candidate credential values were read only inside local comparison code and never printed, copied into this report, committed, or sent to another agent. Findings contain counts, lengths, paths, and classifications only.

## Verdict

**PASS for the question “was any credential value printed, committed, or logged in the inspected saga artifacts?” — VERIFIED, with the coverage limits below.** No credential value was found in the 21 committed evidence files, the 67 raw run receipts / 20 raw state files, tracked text, or the 414 text blobs reachable from all Git refs. Exact/Base64 comparisons against the two distinct locally resolved Kaggle credentials found zero matches. Five `Bearer`-shaped scanner hits were lowercase prose, not credentials.

**Two non-blocking hardening findings remain:**

1. **S08-01 — MEDIUM:** the recovery copy of the `asura212` token in Temp inherits a broader ACL than its source, including additional sandbox/capability principals. This is local plaintext exposure, not an observed print/commit/log leak.
2. **S08-02 — LOW:** receipt `extra` fields bypass `sanitize_text`; a foreign credential in an environment-assignment shape can be written intact. The current run token still fails closed. No inspected receipt exhibits this condition.

**UNKNOWN:** credential copies in the OpenCode SQLite database/session storage, two local log files over the 5 MiB scan cap, and custom encodings were not covered. The prior hunt explicitly leaves the database and some local stores unscanned (`research/exp6/hunt-token-opencode.md:171-176`).

## 1. Token files and hunt-agent record

- **VERIFIED:** `load_token` resolves an account-scoped environment value first, then the account-specific file/default path; it rejects a generic `KAGGLE_API_TOKEN` when no scoped value exists (`ops/kaggle_ops.py:184-209`). Surrounding whitespace is stripped, and malformed-token errors contain account/path only, never the value.
- **VERIFIED:** the hunt record reports only paths, byte/stripped lengths, return codes, identity lines, and booleans. It records two 37-byte Kaggle token files and MCP Authorization-header lengths of 36/37 characters (bare lengths 29/30), with no values (`research/exp6/hunt-token-opencode.md:10-22,145-169`).
- **VERIFIED:** the hunt tested nine JSON candidates plus two token files (11 occurrences, 10 distinct values), plus bare variants of the two MCP headers; all candidate values stayed in-process (`research/exp6/hunt-token-opencode.md:145-169`).
- **VERIFIED:** the ledger states that the recovered value was copied locally and never printed (`research/exp6/LEDGER.md:105-106`). No contrary value appears in the committed ledger or hunt document.
- **INFERRED:** testing an MCP gateway header through Kaggle CLI establishes only that it is not interchangeable with a Kaggle CLI token. It does **not** establish whether the header is valid for its MCP endpoint; the hunt correctly labels that UNKNOWN (`research/exp6/hunt-token-opencode.md:16-21,176`).

### S08-01 — recovery token copy has broader local ACL (MEDIUM)

- **VERIFIED by `icacls`:** the source token files under the user profile have three inherited access entries (current user, Administrators, SYSTEM). The Temp recovery copy has seven explicit/inherited entries: those three plus two sandbox-group SIDs and one capability SID. The additional principals include modify/delete or full-control rights.
- **Impact:** another process running under one of those additional local principals could read, alter, or delete the recovery credential. No remote disclosure or repository/log leakage was observed.
- **Recommendation:** avoid the redundant plaintext copy and point `KAGGLE_TOKEN_FILE_ASURA212` directly at the user-profile source; otherwise restrict the Temp copy's ACL to the intended user/SYSTEM/Administrators before further use. Rotation is **not** indicated by this review alone because no credential disclosure was found.

## 2. MCP/CLI isolation and bearer handling

- **VERIFIED:** CLI subprocesses receive a fresh temporary credential home, with generic Kaggle variables and all `KAGGLE_TOKEN*` variables stripped before the selected token is injected (`ops/kaggle_ops.py:387-401`). The temporary home is removed in `finally` (`:417-418`). CLI stdout/stderr are captured (`:403-414`), not printed directly.
- **VERIFIED:** `assert_identity` requires the CLI-reported username to match the selected account before gated operations (`ops/kaggle_ops.py:420-431`); preflight/push also compare build account to requested account (`:625-626,652-653`).
- **VERIFIED:** API download authorization is restricted to Kaggle API hosts and stripped on host changes (`ops/kaggle_ops.py:248-256,934-969,997-1010`). No authorization header is persisted in receipts or state.
- **VERIFIED:** ambient non-Kaggle secrets such as `HF_TOKEN` are not stripped from the trusted CLI child environment. No inspected CLI error/result path dumps that environment; this is defense-in-depth only, not an observed leak.

## 3. Evidence receipts and kernel logs

### Inventory and scan results

| Surface | Files / blobs scanned | Credential-pattern result | Exact current-Kaggle-token result |
|---|---:|---|---|
| Committed `research/exp6/kaggle-evidence/` | 21 files: 16 JSON, 5 text | 0 credential values | 0 matches |
| Raw `runs/` + `runs-recovery/` receipts/state | 67 receipts + 20 state files | 0 credential values | 0 matches |
| Current tracked text plus the above raw receipt/state set | 356 unique files (377 scan passes before deduplication) | 5 Bearer-shaped prose hits; 0 credential values | 0 matches |
| Git history, unique blobs reachable from all refs | 600 blobs: 414 text, 186 binary | 5 same prose hits; 0 credential values | 0 matches |
| Local OpenCode `log/`, `shell/`, `tool-output/` | 3,000 files (smallest-first, each ≤5 MiB) | Exact-value comparison only | 0 matches against Kaggle file tokens and MCP raw/bare headers |

- **VERIFIED:** the five Bearer-shaped matches are prose at `research/exp6/audit-19-secrets.md:17,54`, `research/exp6/r3-c4-kaggle.md:95`, `research/exp6/w1-07-kaggle-audit.md:110`, and `reviews/10-kaggle-collection-review.md:125`. Matched token-field lengths are 8, 8, 9, 8, and 8 characters respectively; every value is a lowercase alphabetic English word. Values are intentionally not reproduced.
- **VERIFIED:** zero matches for Kaggle `KGAT_`, Hugging Face `hf_`, OpenAI `sk-`, GitHub `gh*_`, AWS `AKIA`, JWT, and credential environment-assignment patterns in the inspected repository/history surfaces.
- **VERIFIED:** the committed MCP queued-status text contains only a CLI-version warning and kernel status (`research/exp6/kaggle-evidence/asura-mcp-queued-status.txt:1-2`). The inspected queue-timeout receipt contains a CLI warning, status, timestamps, and hashes, with `redactions: 0` and no credential field (`research/exp6/kaggle-evidence/1796808366944-watch-f68b48.json:1-20`).
- **VERIFIED:** the run-1 kernel log's only token-shaped text is the variable name in an unauthenticated-HF warning, not a value (`research/exp6/m50-50-run1log.md:15-17,76,118`).

### Receipt sanitizer

- **VERIFIED:** `sanitize_text` removes ANSI, exact/Base64/URL-safe-Base64 forms of supplied secrets, Bearer literals, known token prefixes, and selected credential environment assignments (`ops/kaggle_ops.py:149-172`). `write_receipt` sanitizes stdout/stderr, serializes the receipt, and runs `assert_sanitized` before writing; violation produces only a minimal failure skeleton (`:574-614`).
- **VERIFIED:** the builder separately rejects credential-shaped payload literals and supplied secret variants (`scripts/build_kaggle.py:77-86,278-293`).

### S08-02 — receipt `extra` bypasses text sanitization (LOW)

- **VERIFIED by code:** `extra` is merged after stdout/stderr sanitization (`ops/kaggle_ops.py:598`), and `assert_sanitized` checks exact/Base64 current secrets and selected token prefixes but not environment-assignment syntax (`:175-181`). `extra` strings are also not subject to `RECEIPT_LIMIT`.
- **VERIFIED by offline probe with invented tokens:** a foreign `KAGGLE_API_TOKEN=<fake-value>` string inside `extra` was written intact; the same probe with the current fake run token raised `ControlError` and wrote only the failure skeleton. No real credential was used or emitted.
- **Impact:** low under current callers, which supply operational metadata, missing filenames, required-artifact names, and paths (`ops/kaggle_ops.py:883-905`). It becomes a logging risk if a future caller places foreign credential text in `extra`.
- **Recommendation:** recursively sanitize all `extra` string values and cap the final serialized receipt size. No observed historical receipt requires remediation.

## 4. Runner and model-loading logs

- **VERIFIED:** model/tokenizer and lens loading delegate to Hugging Face APIs without an explicit token argument or token print (`src/bbq_jpp/runner.py:84-104,132-137`; Exp6 delegation at `src/bbq_jpp/exp6_runner.py:1563-1575`). The preserved run-1 log confirms unauthenticated Hub access, not a leaked Hub token.
- **VERIFIED:** pilot `env.json` uses an explicit allowlist of versions, device/dtype, revisions, hashes, counts, and timings (`src/bbq_jpp/runner.py:458-471,570-576`); it does not dump environment variables.
- **VERIFIED:** current Exp6 forensic prints contain phase names/timings, tier/gate measurements, and projection parameters only (`src/bbq_jpp/exp6_runner.py:2274-2287,2659-2668,2709-2719`). No credential source is interpolated. The older “zero print calls” statement in `m50-50-run1log.md:35` describes the earlier payload and is stale for the current tree, but does not change the security conclusion.

## 5. Git history and ignore controls

- **VERIFIED:** all 600 unique blobs reachable from all refs were inspected; all 414 non-NUL/text blobs were pattern-scanned and exact-compared. No credential value was found. This covers historical versions, not only the current tree.
- **VERIFIED:** `.gitignore:1-21` excludes environment files, `*.token`, `*token*.txt`, `.kaggle/`, logs, raw runs, outputs, model weights, and caches. No credential file is tracked.
- **VERIFIED:** the reference tree `D:\AI-sp` was not scanned or modified; its historical token incident is outside this repository's history and this review's claim.

## 6. Coverage limits / residual UNKNOWN

- Static pattern and exact-value scans cannot exclude every custom encoding, partial fragment, or credential unknown to the comparison set.
- The OpenCode SQLite database/WAL and session storage were not content-scanned; the hunt report already identifies the database gap (`research/exp6/hunt-token-opencode.md:173`). Two local log files over 5 MiB were skipped; the 3,000-file scan selected smallest-first.
- Binary Git blobs (186, including generated images/artifacts) were excluded from text-pattern scanning.
- No live credential-validity or MCP-endpoint authentication test was performed in S08. Prior identity results are historical evidence, not a fresh validity assertion.
- Raw remote Kaggle outputs beyond the retained local receipt/state/log surfaces were not available for exhaustive inspection.

## Disposition

**No credential rotation or history rewrite is justified by the inspected evidence.** Address S08-01 before further use of the Temp recovery copy, and schedule S08-02 as low-priority hardening. Preserve the existing negative scan results and the explicit UNKNOWN coverage limits.
