# Hunt: Kaggle `asura212` credential in OpenCode local stores

- Date checked: 2026-12-09
- Scope: `C:\Users\AstralK\.local\share\opencode\`, `C:\Users\AstralK\.config\opencode\`, `C:\Users\AstralK\AppData\Local\Temp\opencode\mcp-firecrawl.json`
- Security: no token values were printed. All reporting is paths, lengths, booleans, and identity (username) lines only. Candidate values were read and tested in-process only.
- Identity method: subprocess `kaggle config view` with `KAGGLE_API_TOKEN=<candidate>` set in-process (other Kaggle env vars removed); only the username line was retained.

## Verdict

- **VERIFIED — asura212 credential present:** `C:\Users\AstralK\.config\opencode\kaggle-asura-token.txt`
  - File size 37 bytes; stripped length 37.
  - `kaggle config view` with its content as `KAGGLE_API_TOKEN` exited 0 and reported username line: `- username: asura212`.
- **VERIFIED — astral credential also present (not the target):** `C:\Users\AstralK\.config\opencode\kaggle-astral-token.txt`
  - File size 37 bytes; stripped length 37.
  - Identity check exited 0 with username line: `- username: astralks`.
- **VERIFIED (negative under prescribed method) — `opencode.json` MCP header tokens are not valid Kaggle CLI tokens:**
  - `mcp.servers.kaggle_asura.headers.Authorization` (len 36, `Bearer ` prefix, bare len 29) → rc=1, no username line.
  - `mcp.servers.kaggle_astral.headers.Authorization` (len 37, `Bearer ` prefix, bare len 30) → rc=1, no username line.
  - Both behave identically to a bogus control token (rc=1, CLI auth-help text, no username line).
  - In-process equality checks: header bare value != corresponding txt file value (both accounts); raw header value != txt value (both accounts).
  - **UNKNOWN:** whether the header tokens are valid for their MCP endpoint. The CLI identity method cannot test that; they are not interchangeable with the txt-file Kaggle API tokens.
- No Kaggle/asura credential was found in `auth.json`, `account.json`, any `opencode.json` backup, `cli.json`, `service.json`, `package.json`, `package-lock.json`, or `mcp-firecrawl.json` (see denominators below).

## File inventories (filenames + sizes only)

### `C:\Users\AstralK\.local\share\opencode\` (top level)

| Entry | Bytes |
|---|---|
| `account.json` | 1702 |
| `account.json.before-cloudflare-removal.bak` | 660 |
| `auth.json` | 308 |
| `auth.json.before-cloudflare-removal.bak` | 398 |
| `opencode.db` | 1099907072 |
| `opencode.db-shm` | 32768 |
| `opencode.db-wal` | 22771272 |
| dirs: `log/`, `repos/`, `shell/`, `snapshot/`, `storage/`, `tool-output/` | — |

Deeper `*.json` check (excluding `shell/`, `snapshot/`, `tool-output/`, `log/`, `repos/` contents):
44 files under `storage\session_diff\` (43 files of 2 bytes; one file of 529876 bytes).
Raw case-insensitive mention scan for `kaggle|asura` across all 44 files: **0 mentions** (VERIFIED).

### `C:\Users\AstralK\.config\opencode\` (all top-level files)

| File | Bytes |
|---|---|
| `.gitignore` | 132 |
| `cli.json` | 233 |
| `firecrawl-api-key.txt` | 35 |
| `kaggle-astral-token.txt` | 37 |
| `kaggle-asura-token.txt` | 37 |
| `opencode.json` | 37628 |
| `opencode.json.before-cloudflare-removal.bak` | 28428 |
| `opencode.json.before-openai-removal.bak` | 1455 |
| `opencode.json.before-stepfun-20261130-180232.bak` | 34538 |
| `package-lock.json` | 3857 |
| `package.json` | 62 |
| `service.json` | 115 |
| `node_modules/` | 785 files total (dependency tree; excluded from key-walk, see Limitations) |

### `C:\Users\AstralK\AppData\Local\Temp\opencode\mcp-firecrawl.json`

- Exists: yes. Size: **0 bytes** (empty file; no JSON structure).

## JSON stores walked (12 files)

Strict parse succeeded for 8 files. 4 files carry a UTF-8 BOM and failed strict parse; they were re-read with `utf-8-sig` and parsed successfully (mention results identical either way; raw mention scan = 0 in all 4).

| File | Bytes | Top-level keys | Kaggle/asura mention paths | Candidates ≥20 near mention |
|---|---|---|---|---|
| `.local\share\opencode\auth.json` | 308 | `nvidia`, `opencode-go` | none | 0 |
| `.local\share\opencode\auth.json.before-cloudflare-removal.bak` | 398 | `cloudflare-workers-ai`, `nvidia`, `opencode-go` | none | 0 |
| `.local\share\opencode\account.json` | 1702 | `version`, `accounts`, `active` | none | 0 |
| `.local\share\opencode\account.json.before-cloudflare-removal.bak` | 660 | `accounts`, `active`, `version` | none | 0 |
| `.config\opencode\opencode.json` | 37628 | `$schema`, `provider`, `model`, `experimental`, `providers`, `mcp` | `mcp.servers.kaggle_astral`, `mcp.servers.kaggle_asura` subtrees | 9 occurrences (see below) |
| `.config\opencode\opencode.json.before-cloudflare-removal.bak` | 28428 | `$schema`, `provider`, `model`, `providers` | none | 0 |
| `.config\opencode\opencode.json.before-openai-removal.bak` | 1455 | `$schema`, `model`, `provider` | none | 0 |
| `.config\opencode\opencode.json.before-stepfun-20261130-180232.bak` | 34538 | `$schema`, `provider`, `model`, `experimental`, `providers` | none | 0 |
| `.config\opencode\cli.json` | 233 | `$schema`, `animations`, `diffs`, `session` | none | 0 |
| `.config\opencode\service.json` | 115 | `password`, `remote` | none | 0 |
| `.config\opencode\package.json` | 62 | `dependencies` | none | 0 |
| `.config\opencode\package-lock.json` | 3857 | `name`, `lockfileVersion`, `requires`, `packages` | none | 0 |

Candidate collection note: proximity was evaluated at the parent-dict level, so the shared `mcp.servers` dict (which contains the two `kaggle_*` keys) flagged sibling-server strings as candidates. All 9 were identity-tested; denominators below are exact.

## Redacted structures (key path | type | length; values never shown)

### `auth.json` (live, 308 bytes)

```
nvidia | dict | 2
nvidia.type | str | 3
nvidia.key | str | 70
opencode-go | dict | 2
opencode-go.type | str | 3
opencode-go.key | str | 2
```

### `account.json` (live, 1702 bytes) — account IDs shown as key names only

```
version | int | 2
accounts | dict | 2
accounts.<id-A> | dict | 4
accounts.<id-A>.id | str | 26
accounts.<id-A>.serviceID | str | 6
accounts.<id-A>.description | str | 7
accounts.<id-A>.credential | dict | 2
accounts.<id-A>.credential.type | str | 3
accounts.<id-A>.credential.key | str | 70
accounts.<id-B> | dict | 4
accounts.<id-B>.id | str | 26
accounts.<id-B>.serviceID | str | 11
accounts.<id-B>.description | str | 7
accounts.<id-B>.credential | dict | 2
accounts.<id-B>.credential.type | str | 3
accounts.<id-B>.credential.key | str | 2
active | dict | 2
active.nvidia | str | 26
active.opencode-go | str | 26
```

### `opencode.json` — `mcp.servers` subtree (the only kaggle-mentioning structure)

MCP server names: `baseten`, `baseten_docs`, `firecrawl`, `huggingface`, `kaggle_astral`, `kaggle_asura`.

| Server | Keys | Notable lengths |
|---|---|---|
| `baseten` | `type`, `url` | `type` str len 6; `url` str len 26 |
| `baseten_docs` | `type`, `url` | `type` str len 6; `url` str len 27 |
| `firecrawl` | `headers`, `oauth`, `type`, `url` | `headers.Authorization` str len 35; `oauth` bool False; `type` len 6; `url` len 32 |
| `huggingface` | `type`, `url` | `type` str len 6; `url` str len 32 |
| `kaggle_astral` | `headers`, `oauth`, `type`, `url` | `headers.Authorization` str len 37; `oauth` bool False; `type` len 6; `url` len 26 |
| `kaggle_asura` | `headers`, `oauth`, `type`, `url` | `headers.Authorization` str len 36; `oauth` bool False; `type` len 6; `url` len 26 |

No `oauth` credential blocks exist under the kaggle servers (`oauth` is boolean `False`).

### Small stores (one-line skeletons)

- `cli.json`: `$schema` str 31; `animations` bool; `diffs.wrap` str 4; `session.permissions` str 10; `session.scrollbar` bool; `session.sidebar` str 4; `session.thinking` str 4.
- `service.json`: `password` str 43; `remote.route` str 16.
- `package.json`: `dependencies.@opencode-ai/plugin` str 5.
- `package-lock.json`: lockfile metadata only (10 package entries); no kaggle/asura paths.

## Candidate identity results

Occurrences tested: 9 JSON candidates + 2 txt files = 11 occurrences → 10 distinct values (in-process dedupe). The 2 kaggle header values were additionally retested with the `Bearer ` prefix stripped in-process.

| Source | Key path | Len | Raw → `kaggle config view` | Bare (prefix-stripped) → result |
|---|---|---|---|---|
| `opencode.json` | `mcp.servers.baseten.url` | 26 | rc=1, no username line | n/a |
| `opencode.json` | `mcp.servers.baseten_docs.url` | 27 | rc=1, no username line | n/a |
| `opencode.json` | `mcp.servers.firecrawl.headers.Authorization` | 35 | rc=1, no username line | n/a |
| `opencode.json` | `mcp.servers.firecrawl.url` | 32 | rc=1, no username line | n/a |
| `opencode.json` | `mcp.servers.huggingface.url` | 32 | rc=1, no username line | n/a |
| `opencode.json` | `mcp.servers.kaggle_astral.headers.Authorization` | 37 | rc=1, no username line | rc=1, no username line (bare len 30) |
| `opencode.json` | `mcp.servers.kaggle_astral.url` | 26 | rc=1, no username line | n/a |
| `opencode.json` | `mcp.servers.kaggle_asura.headers.Authorization` | 36 | rc=1, no username line | rc=1, no username line (bare len 29) |
| `opencode.json` | `mcp.servers.kaggle_asura.url` | 26 | rc=1, no username line | n/a |
| `kaggle-astral-token.txt` | `<file-content>` | 37 | **rc=0 — `username: astralks`** | same value |
| `kaggle-asura-token.txt` | `<file-content>` | 37 | **rc=0 — `username: asura212`** | same value |

Bogus control (invented invalid token): rc=1, no username line — identical failure mode to the 9 JSON candidates, confirming they are not Kaggle CLI credentials under this method.

## Method notes / corrections

- First-pass username parser looked for lines *starting* with `username`; the CLI actually emits `- username: <name>` inside a bulleted config list. Pass 1 therefore reported "no username line" for the txt files despite rc=0. Pass 2 corrected the parser and produced the verified usernames above. The rc values were unaffected.
- 4 JSON files have a UTF-8 BOM; handled via `utf-8-sig` read. No result changed (0 kaggle/asura mentions in all 4 by both raw scan and key-walk).
- Tokens were stripped of surrounding whitespace in-process before use. No candidate value was written to this report, stdout, or any file.

## Limitations

- `opencode.db` (SQLite, ~1.1 GB + WAL) was **not** walked — outside the JSON-store scope of this task. **UNKNOWN** whether any credential copy exists there.
- `node_modules/` (785 files) filenames counted only; JSON key-walk excluded dependency manifests.
- Contents of `log/`, `shell/`, `snapshot/`, `tool-output/` under `.local\share\opencode\` were not content-scanned (filenames/sizes only at top level). **UNKNOWN** whether any token string appears in those caches.
- MCP-endpoint validity of the two `opencode.json` header tokens: **UNKNOWN** (CLI method only, per task prescription).
