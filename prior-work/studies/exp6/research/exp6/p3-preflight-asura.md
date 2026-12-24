# P3 preflight — Kaggle account asura212 (read-only)

- Account: `asura212` (via `kaggle_asura` MCP)
- Mode: read-only. No pushes, saves, cancels, or other Kaggle writes were made.
- Search-check timestamp (captured immediately before the search call): `2026-12-09T08:11:35.245Z`
- Session-status check window: `2026-12-09T08:11:44.758Z` to `2026-12-09T08:11:45.343Z`

## 1. Exact search call and result (VERIFIED)

Call (via `execute`):

```js
tools.kaggle_asura.search_notebooks({request:{
  user:"asura212", hasUser:true, userNullable:"asura212",
  sortBy:"DateRun", page:1, hasPage:true, pageSize:20, hasPageSize:true
}})
```

Result returned (verbatim fields):

```json
{"kernels":[
 {"ref":"asura212/qj-e7b65808d717-s0","title":"qj-e7b65808d717-s0","author":"Asura212","last_run_time":"2026-12-01T20:18:37.460Z"},
 {"ref":"asura212/qj-a5b68de4276f-s0","title":"qj-a5b68de4276f-s0","author":"Asura212","last_run_time":"2026-12-01T20:03:26.187Z"},
 {"ref":"asura212/aya-jpp-eng-01d67be9a377","title":"aya-jpp-eng-01d67be9a377","author":"Asura212","last_run_time":"2026-11-21T21:08:25.710Z"},
 {"ref":"asura212/aya-gate2-answer-c6c9e9f2963d","title":"aya-gate2-answer-c6c9e9f2963d","author":"Asura212","last_run_time":"2026-11-21T19:02:41.533Z"},
 {"ref":"asura212/aya-layermix-gate1-c72885ddc39d","title":"aya-layermix-gate1-c72885ddc39d","author":"Asura212","last_run_time":"2026-11-21T17:39:29.737Z"},
 {"ref":"asura212/aya-layermix-gate1-77cce8889ec6","title":"aya-layermix-gate1-77cce8889ec6","author":"Asura212","last_run_time":"2026-11-21T12:08:54.907Z"},
 {"ref":"asura212/aya-gate2-f165ee7e9531","title":"aya-gate2-f165ee7e9531","author":"Asura212","last_run_time":"2026-11-21T10:10:26.480Z"},
 {"title":"[Private Notebook]","last_run_time":"2010-04-01T00:00:00Z"},
 {"ref":"asura212/aya-3b-native-parity-f0d52fa73079","title":"aya-3b-native-parity-f0d52fa73079","author":"Asura212","last_run_time":"2026-11-16T06:13:32.940Z"},
 {"ref":"asura212/aya-3b-native-parity-b5f9014836f4","title":"aya-3b-native-parity-b5f9014836f4","author":"Asura212","last_run_time":"2026-11-16T05:02:20.003Z"},
 {"ref":"asura212/aya-3b-pilot-0334892af2b1","title":"aya-3b-pilot-0334892af2b1","author":"Asura212","last_run_time":"2026-11-15T21:07:58.547Z"},
 {"ref":"asura212/aya-abstention-smoke20-af7059a1-no-measure","title":"aya-abstention-smoke20-af7059a1-no-measure","author":"Asura212","last_run_time":"2026-11-15T18:46:31.833Z"},
 {"ref":"asura212/aya-abstention-smoke20-af7059a1-no-serial","title":"aya-abstention-smoke20-af7059a1-no-serial","author":"Asura212","last_run_time":"2026-11-15T18:41:36Z"},
 {"ref":"asura212/aya-abstention-smoke20-7d317bd3-noshape","title":"aya-abstention-smoke20-7d317bd3-noshape","author":"Asura212","last_run_time":"2026-11-15T16:54:02.163Z"},
 {"title":"[Private Notebook]","last_run_time":"2010-04-01T00:00:00Z"},
 {"title":"[Private Notebook]","last_run_time":"2010-04-01T00:00:00Z"}
]}
```

Denominator (VERIFIED from the returned payload): first page only, 16 entries =
13 entries with a `ref` slug + 3 entries titled `[Private Notebook]` with no
`ref`/`author` and `last_run_time` `2010-04-01T00:00:00Z`.

Denominator limit (honest): pagination beyond page 1 was not fetched, so any
notebooks beyond this first page are UNKNOWN. The 3 unnamed private entries
carried no slug, so `get_notebook_session_status` could not be called for them;
their status is UNKNOWN.

## 2. Session-status calls and results (VERIFIED)

Pilot `qj-e7b65808d717-s0` is entry #1 above, so the checked set is the pilot
plus the top 5 recent named refs. To cover both readings of "pilot + top 5",
6 distinct most-recent named kernels were checked (top 6). Call per kernel:

```js
tools.kaggle_asura.get_notebook_session_status({request:{userName:"asura212", kernelSlug:"<slug>"}})
```

| # | ref | get_notebook_session_status result |
|---|---|---|
| 1 (pilot) | `asura212/qj-e7b65808d717-s0` | `{"status":"COMPLETE"}` |
| 2 | `asura212/qj-a5b68de4276f-s0` | `{"status":"ERROR"}` |
| 3 | `asura212/aya-jpp-eng-01d67be9a377` | `{"status":"COMPLETE"}` |
| 4 | `asura212/aya-gate2-answer-c6c9e9f2963d` | `{"status":"COMPLETE"}` |
| 5 | `asura212/aya-layermix-gate1-c72885ddc39d` | `{"status":"COMPLETE"}` |
| 6 | `asura212/aya-layermix-gate1-77cce8889ec6` | `{"status":"COMPLETE"}` |

Checked `2026-12-09T08:11:44.758Z`–`2026-12-09T08:11:45.343Z`; all 6 calls fulfilled.

## 3. Live-job risk vs one-live-per-account rule

- VERIFIED: none of the 6 checked kernels was `QUEUED` or `RUNNING` at check
  time (5 `COMPLETE`, 1 `ERROR`). The pilot `qj-e7b65808d717-s0` is `COMPLETE`.
- UNKNOWN: whether any live (`QUEUED`/`RUNNING`) job exists account-wide.
  Unchecked: the remaining 7 named refs on page 1 below the top 6, the 3
  unnamed `[Private Notebook]` page-1 entries (no slug to query), and
  everything beyond page 1.
- INFERRED (not verified): because `sortBy:"DateRun"` puts the most recent
  runs first and none of the top 6 is live, an older unchecked kernel being
  live is less likely — but this is inference only and does not clear the
  one-live-per-account rule by itself.
