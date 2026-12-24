# Audit 14 — `ops/kaggle_ops.py` modified pilot control plane

- **Check date:** 2026-12-09
- **Scope:** `git diff 7caa069..HEAD -- ops/kaggle_ops.py`; base `7caa069`, HEAD `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`.
- **Method:** read-only source/diff review plus focused offline pytest; no Kaggle/network contact, no subagents, no repository code changes.
- **Labels:** VERIFIED = observed in cited code or test output; INFERRED = consequence of code; UNKNOWN = runtime state not inspected.
- **Verdict:** **PASS — no BLOCKING pilot-gate weakening found.**

## Gate-by-gate findings

| Gate | Result | Evidence |
|---|---|---|
| Identity isolation | **VERIFIED unchanged** | Token resolution (`load_token`), scoped-token rejection, throwaway child credential home, `config view` username check, and pre-push build/account comparison are untouched by this diff. `collect` still calls `verify`, requires accepted version proof and state `complete`, then calls `assert_identity(account)` before any API request (`ops/kaggle_ops.py:855-875`). The new pure required-name parse (`:313-353`) precedes these checks but performs no credential or network I/O. |
| One live job per account | **VERIFIED unchanged** | `remote_inventory` pagination/status evidence and `other_live` (`:458-532`), plus both busy refusals in `preflight`/`push` (`:646-647`, `:687-690`), are byte-for-byte outside the diff. New build/collect options do not bypass push gates. |
| Queue latch / recovery | **VERIFIED unchanged** | The entire `watch` implementation (`:774-853`) is untouched: 300 s default budget from persisted push origin, `RECOVERY_REQUIRED(queue_timeout)` persisted before raising, no automatic retry, and existing total poll cap. |
| Collect bounds | **VERIFIED unchanged for network/download bounds** | `Limits`, `MAX_OUTPUT_PAGES`, URL/host/redirect checks, member/ancestor validation, streaming byte caps, file-count cap, atomic staging and one bounded refetch are untouched (`:43-48`, `:910-1075`, `:874-882`). `api_output` is still called without `only=`, so changing `required` changes only verdict requirements, not which listed files are downloaded (`:875`, `:880`). |
| Pilot default required set | **VERIFIED preserved** | `DEFAULT_REQUIRED_ARTIFACTS` is exactly `("manifest.json", "units.jsonl")` (`:50`); `None` returns it (`:321-322`); CLI default remains `None` (`:1139-1141`); `collect` applies it after its existing proof/completion gates (`:855-876`). Omitted `--required` therefore preserves prior pilot behavior. |
| Harness-path recording | **VERIFIED compatible** | Ops build dispatch passes `builder.DEFAULT_ENTRYPOINT` when the attribute is absent and forwards an explicitly supplied entrypoint (`:1081-1089`). `entrypoint_harness_path` is returned from the builder's already-verified record, not independently trusted as a gate bypass. Ops preflight/push/watch/collect still call `verify` before using record identity. |

## New required-artifact contract

- **VERIFIED:** parser accepts a comma-separated string or iterable, trims surrounding whitespace, rejects empty/duplicate/backslash/trailing-slash/absolute/traversal/ADS-shaped names, and wraps validation failures as `ValueError` (`:313-353`). Argparse uses this function as its type (`:1139`), so malformed CLI input is rejected during parsing. `collect` wraps parser failures as `ControlError("invalid_required:...")` (`:858-861`).
- **VERIFIED:** an explicit set **replaces**, rather than unions with, the pilot default (`:872`, `:876-877`). This is the intended Exp-6 extension and is documented in `research/exp6/x1-collect-contract.md:65-88`. An operator can deliberately select a weaker set, but this is explicit user intent, not a silent regression; omission retains the pilot set.
- **VERIFIED:** the effective set is persisted in `state["collect_required"]`, `verified.json`, and success/partial/auth/download receipts (`:872-873`, `:884-905`). Missing artifacts still produce `verified_partial`, exit 6, and `DownloadError` after at most one refetch (`:878-907`).
- **INFERRED:** for an Exp-6 run, omitting `--required` would normally fail closed on absent pilot aliases; it cannot make a missing Exp-6 canonical artifact pass. The documented explicit set remains necessary for successful Exp-6 collection.

## Non-blocking observations

1. **Metadata size is not receipt-capped.** `extra={"required": ...}` is merged into receipts without `sanitize_text`/`RECEIPT_LIMIT` treatment (`:574-598`, `:884-905`). A very large programmatic required list can create a large state/verified/receipt record even though ordinary CLI arguments are OS-bounded. This does not weaken download byte/file/page caps or remote gates; consider an explicit required-list length cap in future hardening.
2. **`collect_required` records intent, not success.** It is saved before download (`:872-875`) and describes the latest attempt. Historical per-attempt outcomes remain in receipts and `verified.json`; consumers must not interpret this state field alone as successful collection.
3. **Full-suite attempt was interrupted, not failed.** An initial `python -m pytest tests/test_build.py -q` was cancelled by the harness server restart. It is not counted as verification. The focused rerun below completed successfully.

## Focused verification

Command (offline; fake Kaggle CLI/HTTP only):

```text
python -m pytest tests/test_build.py -q -k "identity_mismatch or other_live_kernel or live_gate or watch_stops_at_five or collect_requires_version or collect_verifies_hashes or collect_accepts_outputs or collect_reports_missing or collect_size_cap or required_parser or ops_cli_required or collect_custom_required or tampered_entrypoint_harness_path or default_harness_path"
```

**VERIFIED result:** `17 passed, 67 deselected in 76.54s`.

Coverage included identity mismatch before push, one-live blocking and per-kernel status lookup, five-minute queue latching, version/completion preconditions, API-only bounded collect, output-prefix resolution, missing-required/refetch behavior, byte caps, parser safety/defaults, custom-contract recording, and harness-path tamper rejection/default-path behavior. No live job or credential was used.
