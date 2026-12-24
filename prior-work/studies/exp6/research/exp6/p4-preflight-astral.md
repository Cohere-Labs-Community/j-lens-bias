# P4 preflight — Kaggle account astralks (read-only)

- Account: `astralks` (via `kaggle_astral` MCP)
- Mode: read-only. No pushes, saves, cancels, or other Kaggle writes were made.
- Check date: `2026-12-09` (local clock `2026-12-09T13:42:35+05:30` at write time; search/status calls immediately before).
- Cross-namespace note: this preflight queried only `astralks`-owned slugs. The earlier orchestrator probe result `'kernels.get denied'` for an asura212-owned slug queried on the astralks namespace was **not** re-tested here (per task instruction); whether that cross-namespace denial still occurs is UNKNOWN from this preflight.

## 1. Search call and recent refs (VERIFIED)

Call (via `execute`, tool discovered by `search` in namespace `kaggle_astral`):

```js
tools.kaggle_astral.search_notebooks({request:{
  user:"astralks", hasUser:true, userNullable:"astralks",
  sortBy:"DateRun", page:1, hasPage:true, pageSize:20, hasPageSize:true,
  pageNullable:1, pageSizeNullable:20, group:"Profile"
}})
```

First page (size 20, `sortBy:"DateRun"`) returned 20 entries: 17 with a `ref`, 3 with no `ref` (titled `[Private Notebook]`, `last_run_time` `2010-04-01T00:00:00Z`, at positions 6, 12, 19). Recent named refs in returned order:

| # (page-1 position) | ref | last_run_time |
|---|---|---|
| 1 | `astralks/qj-ad7324e6e954-s0` | `2026-12-01T19:21:40.253Z` |
| 2 | `astralks/qj-b3a11dd6ad2e-s0` | `2026-12-01T19:13:53.947Z` |
| 3 | `astralks/t4-payload-jpp-a1-001` | `2026-11-25T14:48:16.487Z` |
| 4 | `astralks/w14-longprompt-probe` | `2026-11-24T05:38:55.720Z` |
| 5 | `astralks/w14-mount-probe` | `2026-11-23T22:18:32.337Z` |
| 6 | `[Private Notebook]` (no ref) | `2010-04-01T00:00:00Z` |
| 7 | `astralks/aya-gate2-1764ab5322ee` | `2026-11-21T10:10:48.627Z` |
| 8 | `astralks/aya-3b-native-parity-9dd73a277f71` | `2026-11-16T06:32:34.253Z` |
| 9 | `astralks/aya-3b-pilot-72934f9ab61d` | `2026-11-16T03:50:59.193Z` |
| 10 | `astralks/aya-identity-probe` | `2026-11-15T15:50:51.293Z` |
| 11 | `astralks/aya-abstention-cpu-control` | `2026-11-15T15:32:55.553Z` |
| 12 | `[Private Notebook]` (no ref) | `2010-04-01T00:00:00Z` |
| 13 | `astralks/aya-v2-8b-nonexistentrefusal-003-68527ae2` | `2026-11-12T19:15:04.877Z` |
| 14 | `astralks/aya-v2-8b-nonexistentrefusal-002-91635628` | `2026-11-12T19:13:10.453Z` |
| 15 | `astralks/aya-v2-8b-nonexistentrefusal-001-d39f5a5e` | `2026-11-12T04:37:08.623Z` |
| 16 | `astralks/aya-v2-compute-selfaware-5426dad9c4a4` | `2026-11-12T04:14:56.717Z` |
| 17 | `astralks/aya-v2-probe-other-name-here` | `2026-11-12T04:13:06.847Z` |
| 18 | `astralks/aya-v2-probe-size-check` | `2026-11-12T04:06:09.250Z` |
| 19 | `[Private Notebook]` (no ref) | `2010-04-01T00:00:00Z` |
| 20 | `astralks/aya-v2-tiny-factscore-bios-000-7d9aaa42` | `2026-11-12T03:24:25.083Z` |

### Search denominator (VERIFIED by exhaustive pagination, not by an API total field)

The search payload contained only a `kernels` key (no total-count field). Denominator was derived by paginating to exhaustion:

- `pageSize:100, page:1` → 100 entries (97 with `ref` + the 3 `[Private Notebook]` entries above); last: `astralks/real-vs-fake-image-classifier-inception-v3`, `2026-01-16T11:40:49.203Z`.
- `pageSize:100, page:2` → 29 entries, all with `ref`; last: `astralks/notebookf8ec41bce4`, `2025-06-10T05:07:07.347Z`.
- `pageSize:100, page:3` → `{}` (empty).
- Cross-check `pageSize:20`: pages 1–6 = 20 each, page 7 = 9, page 8 = `{}` — consistent.

**Total (VERIFIED): 129 search entries = 126 with a `ref` slug + 3 redacted `[Private Notebook]` entries with no slug.** Caveat: this is the denominator of what this `user=astralks, sortBy=DateRun, group=Profile` search returns; it is not a claim about notebooks excluded by that search's filters/grouping.

## 2. Session-status calls and results (VERIFIED)

Checked the top 10 identifiable (named) refs from page 1 — i.e. page-1 positions 1–5 and 7–11 (position 6 is redacted, no slug to query). Call per kernel:

```js
tools.kaggle_astral.get_notebook_session_status({request:{userName:"astralks", kernelSlug:"<slug>"}})
```

| # | ref | result |
|---|---|---|
| 1 | `astralks/qj-ad7324e6e954-s0` | `{"status":"ERROR"}` |
| 2 | `astralks/qj-b3a11dd6ad2e-s0` | `{"status":"ERROR"}` |
| 3 | `astralks/t4-payload-jpp-a1-001` | `{"status":"COMPLETE"}` |
| 4 | `astralks/w14-longprompt-probe` | `{"status":"ERROR"}` |
| 5 | `astralks/w14-mount-probe` | `{"status":"COMPLETE"}` |
| 6 (page-1 #7) | `astralks/aya-gate2-1764ab5322ee` | `{"status":"COMPLETE"}` |
| 7 (page-1 #8) | `astralks/aya-3b-native-parity-9dd73a277f71` | `{"status":"COMPLETE"}` |
| 8 (page-1 #9) | `astralks/aya-3b-pilot-72934f9ab61d` | `{"status":"COMPLETE"}` |
| 9 (page-1 #10) | `astralks/aya-identity-probe` | `{"status":"COMPLETE"}` |
| 10 (page-1 #11) | `astralks/aya-abstention-cpu-control` | `{"status":"COMPLETE"}` |

All 10 calls fulfilled without exception. **Permission errors: none occurred, so there are no verbatim error strings to quote.** No `'kernels.get denied'` (or any other error) was returned for these astralks-owned slugs.

## 3. Live-job risk vs one-live-per-account rule

- VERIFIED: none of the 10 checked kernels was `QUEUED` or `RUNNING` at check time (7 `COMPLETE`, 3 `ERROR`). Status coverage is 10/126 identifiable refs (10/129 search entries).
- UNKNOWN: whether any live (`QUEUED`/`RUNNING`) job exists account-wide. Unchecked: the remaining 116 identifiable refs (older by `DateRun`), and the 3 redacted `[Private Notebook]` entries (no slug available to query; status UNKNOWN).
- INFERRED (not verified): because `sortBy:"DateRun"` orders most-recent runs first and none of the top 10 identifiable refs is live, an older unchecked kernel being live is less likely — but this is inference only and does not by itself clear the one-live-per-account rule.
