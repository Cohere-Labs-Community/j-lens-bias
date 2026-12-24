# Final audit lens 41 — `ops/kaggle_ops.py` (current tree)

- **Check date:** 2026-12-12
- **Scope:** `ops/kaggle_ops.py` at HEAD `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`; worktree clean for the file (`git status --porcelain` empty); last change `5a93f76`. Five assigned gates: identity isolation, one-live, queue latch, collect bounds/required, receipt sanitization.
- **Method:** full source read (1162 lines) + independent offline probes (token resolution, child-env construction, `write_receipt` with hostile `extra`, required-parser, CLI parser) + focused pytest. No Kaggle/network contact, no subagents, no code changes.
- **Labels:** VERIFIED = observed in cited code/probe/test output; INFERRED = consequence of code; UNKNOWN = not inspected / live runtime.
- **Verdict:** **CONDITIONAL PASS — no silent weakening of any gate in the current tree.** All five gates are enforced in code. Three explicit/non-silent relaxations or hardening gaps remain, none triggered by the default/documented invocation: (1) collect `--required` has no floor (waived, `DECISIONS.md:73` G4); (2) receipt `extra` values bypass `sanitize_text`/`RECEIPT_LIMIT` (current run token still fails closed); (3) CLI `--queue-timeout` is unbounded. Items (2)–(3) plus minor notes are non-blocking hardening, not pilot-gate regressions.

## 1. Identity isolation — VERIFIED enforced

- **Token resolution:** `load_token` (`:184-209`) rejects a generic `KAGGLE_API_TOKEN` when no account-scoped `KAGGLE_TOKEN_<ACCOUNT>` is set (probe: `AuthError: generic KAGGLE_API_TOKEN would cross accounts`); per-account file fallback via `KAGGLE_TOKEN_FILE_<ACCOUNT>`/`DEFAULT_TOKEN_FILE` (`:59-63`); whitespace stripped (`:190, 198, 204`); length/whitespace sanity (`:207-208`); error messages carry account/path only, never the value.
- **Child environment:** `_child_env` (`:387-401`) strips `CRED_STRIP` keys and all `KAGGLE_TOKEN*`, points `HOME`/`USERPROFILE`/`KAGGLE_CONFIG_DIR` at a fresh throwaway dir (removed in `run_cli` finally, `:417-418`), and injects only the resolved token as `KAGGLE_API_TOKEN` (probe-confirmed key set). Non-blocking note: unrelated parent secrets (e.g. `HF_TOKEN`) pass through to the CLI child env — probe-verified; no receipt/console path prints the env, so impact is limited to the trusted local CLI process.
- **Assertion:** `assert_identity` (`:420-431`) requires `config view` username == expected account (case-insensitive) before any gated operation; `preflight`/`push` also require build-record account == `--account` (`:625-626`, `:652-653`). `watch` (`:787`) and `collect` (`:868`) assert identity for the passed account but do **not** compare `record["account"]` — pre-existing (noted in m50-39); INFERRED fail-closed in practice because the API query is account-scoped (`:1004`), but an explicit equality check would be cleaner hardening.
- **Bearer scoping:** `headers_for_host` sends `Authorization` only to Kaggle API hosts (`:248-252`); manual redirect handling strips it on host change and allowlists every hop (`:934-969`).

## 2. One-live per account — VERIFIED enforced

`remote_inventory` (`:458-495`) paginates `--mine` (repeat-token and `MAX_LIST_PAGES=50` caps fail closed, `:479-484`), rejects foreign-owner refs (`:473-474`), then queries **every** kernel's status individually, raising `inventory_status_failed` on any lookup failure (`:488-494`) — the gate rests on evidence, not a fabricated list field. `other_live` (`:529-532`, probe-verified) blocks on any QUEUED/RUNNING ref other than the own ref; both `preflight` (`:646-647`) and `push` (`:687-690`) refuse before acting. INFERRED residual (inherent, not a code defect): inventory→push is not server-locked, so a race between check and push cannot be excluded locally.

## 3. Queue latch — VERIFIED enforced, one CLI caveat

Entire `watch` (`:774-853`): requires accepted version proof and a watchable state (`:780-783`), measures the budget from the persisted push origin (`push_accepted_at`/`push_intent_at`, `:784-786`), and on `QUEUE_TIMEOUT_S=300` expiry while QUEUED persists `RECOVERY_REQUIRED(queue_timeout)` with origin/latched_at **before** raising (`:804-820`); no automatic retry or re-push path exists anywhere in the file. `poll_deadline_exceeded` is likewise latched via receipt + `RecoveryRequired` (`:851-853`), and 3 consecutive unparseable statuses raise rather than guess (`:794-799`). Caveat (VERIFIED by probe): `--queue-timeout` (`:1133`) and `--poll` (`:1134`) accept any int — `999999`/`-5` parse cleanly — so the 5-minute budget is operator-overridable via CLI; the default (300 s) matches the AGENTS.md limit. Recommend bounding `--queue-timeout` to ≤300 in a future hardening pass.

## 4. Collect bounds / required — bounds VERIFIED; required floor waived explicitly

- **Download bounds unchanged and enforced:** `Limits(files=500, per_file=2 GiB, per_run=8 GiB)` (`:139-142`, probe-confirmed), `MAX_OUTPUT_PAGES=50` (`:47`, `:1003-1035`), EVERY member name + ancestor containment validated in a planning pass **before** any mkdir/write (`:1041-1053`, matching the module contract `:14-16`), URL/host/redirect allowlisting (`:233-245`, `:934-969`), streaming byte caps with temp-file staging and atomic `os.replace` (`:971-995`, `:1058-1075`), file-count cap (`:1036-1037`). `api_output` is called without `only=`, so `required` changes only the verdict, never the download set.
- **Required contract:** default `("manifest.json", "units.jsonl")` (`:50`); `parse_required_artifacts(None)` returns it (probe); CLI default `None` → default preserved when omitted (`:1139-1141`). Parser rejects empty/duplicate/traversal/absolute/ADS/backslash/trailing-slash names (`:313-353`; probe-confirmed incl. `../`, `/abs`, `a:b`, `C:\`). Probe edges (fail-closed in effect): case-variant duplicates and 600-name lists are accepted (no count cap) — required names are lookup keys only (`resolve_required` `:299-310`), never filesystem paths, so no containment impact; size inflation is the only consequence.
- **Explicit replacement (the one real relaxation):** an explicit `--required` set **replaces** the default pair — no floor, ops is record-blind (probe: single-name `results.jsonl` collect resolves `required_ok` while `manifest.json` is absent). Adjudicated by the G4 waiver (`DECISIONS.md:73`: explicit `--required` contract, ops record-blindness waived, local hash-verify authoritative). Missing items still fail closed: one bounded refetch (`:878-882`), then `verified_partial`, exit 6, `DownloadError` (`:900-907`); effective set is persisted to state/`verified.json`/receipts (`:872-873`, `:893-905`). Note `verified.json` is written even on partial (`required_ok: false`) — consumers must check the flag.

## 5. Receipt sanitization — stdout/stderr VERIFIED; `extra` gap VERIFIED (non-blocking)

- `sanitize_text` (`:159-172`) strips ANSI, exact + base64 token variants (`_secret_variants` `:149-156`), `Bearer …`, `hf|sk|gh*_…` shapes, and `KAGGLE_API_TOKEN=`/`HF_TOKEN=` assignments; tails are capped at `RECEIPT_LIMIT=16 KiB` (`:594-595`). `write_receipt` then runs `assert_sanitized` over the **entire serialized receipt** (`:604-612`): exact/b64 secret variants or known token shapes trigger a minimal fallback receipt + `ControlError`. Probe-verified: current-run token embedded via `extra` → `receipt_sanitization_failed` (fails closed).
- **Gap (probe-verified):** `extra` values are merged unsanitized (`:598`) and neither pattern-sanitized nor length-capped — a probe receipt carrying `KAGGLE_API_TOKEN=…` text and a 50 KB `extra` string was written intact (50,542 bytes) because `assert_sanitized` lacks the assignment-pattern checks that exist only in `sanitize_text` (`:167-168`). Residual risk is low (operator/server would have to embed a foreign credential; the run token is caught), and `collect` passes only server-controlled missing/path names plus the operator's required list. Recommend running `extra` strings through `sanitize_text` and capping serialized receipt size.
- Minor: `main()` prints exception `detail` unsanitized (`:1154-1155`); ops error messages are fixed codes + account/slug/host/member names by construction, so no token path exists today — noted for completeness, UNKNOWN whether builder-side exceptions (relayed at `:620-621`) are equally clean (builder lens owns that).

## Verification run (this audit, offline)

```text
python -m pytest tests/test_build.py -q -k "identity_mismatch or other_live_kernel or live_gate or watch_stops_at_five or collect_requires_version or collect_verifies_hashes or collect_accepts_outputs or collect_reports_missing or collect_size_cap or required_parser or ops_cli_required or collect_custom_required or token_rejected or sanitiz"
```

**VERIFIED result:** `17 passed, 84 deselected in 191.35s` (PowerShell wraps a langsmith `UserWarning` as `NativeCommandError`, exit-code artifact only; pytest summary is 17 passed). Coverage: identity mismatch, one-live blocking, five-minute queue latch, collect version/completion preconditions, bounded API-only collect incl. size cap and missing-required, required-parser safety/defaults, token/sanitizer units. Plus the independent probes cited above. UNKNOWN: live Kaggle runtime behavior (not contacted, per read-only scope).

## Recommendations (all non-blocking)

1. Sanitize receipt `extra` string values and apply `RECEIPT_LIMIT` to the serialized receipt.
2. Bound `--queue-timeout` (≤300 s) and validate `--poll` > 0 at parse time.
3. Cap `--required` count at `Limits.files` (500).
4. Add record-account equality checks to `watch`/`collect`, matching `preflight`/`push`; consider stripping non-Kaggle secret env vars (e.g. `HF_TOKEN`) from the child env.
5. (Waived, G4) Derive the collect required set from the verified build record to remove reliance on operator memory — remains the cleanest long-term fix for the no-floor relaxation.
