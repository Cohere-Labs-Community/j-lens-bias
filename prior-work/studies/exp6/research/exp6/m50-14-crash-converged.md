# M50-14 — Crash forensic: `converged must be a bool`

Lens: AUDIT 14 (crash forensic, read-only). Date checked: 2026-12-09.
Scope: every `converged` / `selected_converged` / `selected` / `twin` value flow
from producers (training results, `select_restart`, fit-info dicts) through
`_emit_eval` → `evaluate_and_record` → `record_from_scored`, in the **current
working-tree file with F6 in flight** (uncommitted diff vs HEAD `5a93f76`).

## Snapshot identity (load-bearing — file mutated during audit)

| Item | Value |
|---|---|
| File | `src/bbq_jpp/exp6_runner.py` |
| Audited snapshot | mtime **2026-12-09 15:26:22 UTC**, 131,999 bytes, 2,817 lines |
| SHA256 | `C1649A6EDC77D70CFC88DE9F00653417D96759FD7CBB6AF6FC35B27B2740712B` |
| Git state | ` M` (F6 uncommitted); HEAD `5a93f76a1f3449d23e314eaae320362f6206aae9` |
| Drift observed | At 15:01:06Z hash was `BCA7BE8F…`, at 15:09:13Z `3103FA78…`, at 15:26:22Z `C1649A6E…`. The 3103→C164 delta is only the wrapper defaults `converged: bool\|None = None` → `= False` plus docstring lines in `evaluate_and_record`/`_emit_eval` (coercion unchanged). Snapshot re-taken at C164; live file re-checked identical at write time. All line numbers below are **C164 snapshot** lines unless labelled HEAD/payload. Frozen copy kept outside Git at `%TEMP%\opencode\m50-14-exp6_runner-snapshot.py`. |

Labels: **VERIFIED** = read in snapshot and/or executed today; **INFERRED** =
reasoned from verified code, not executed end-to-end (no Kaggle rerun).

## Verdict

- **VERIFIED (internal path): the run1 crash cannot recur through
  `run_exp6` today by omission or `None`.** All 13 `_emit_eval` call sites pass
  an explicit bool for `converged` (AST-enumerated, §3), both wrappers default
  `converged=False` **and** coerce explicit `None → False`
  (`exp6_runner.py:776` in `evaluate_and_record`, `:2399` in `_emit_eval`), and
  every producer on the learned path is `bool()`-wrapped before it can reach a
  record (§2).
- **VERIFIED (residual, by-design fail-closed):** paths that still *raise*
  `TypeError` today if fed bad types — §4 R1–R4. None is reachable from any
  in-tree internal call site; all require an explicit non-bool from a direct or
  future caller. `record_from_scored(converged=None)` still raises on purpose
  (asserted by test, §5).
- One semantic (non-crash) residual: truthy non-bool `fit["converged"]` handed
  to `select_restart` is silently coerced `True` (even `"False"`), §4 R5.

## 1. Crash reconstruction (HEAD / run1 payload)

- Payload traceback: `research/exp6/kaggle-evidence/asura-run1-error-log.txt:234-248`
  — `run_exp6` first emit (payload line 2396, condition `clean`) →
  `_emit_eval` (payload 2364) → `evaluate_and_record` (payload 760) →
  `record_from_scored` raise at payload line 603, t≈2125 s. Corroborated by
  `research/exp6/LEDGER.md:107` ("line 2360→603 … at first eval emit").
- HEAD mechanism (AST on `git show HEAD:src/bbq_jpp/exp6_runner.py`):
  `_emit_eval@2343` had `converged: bool | None = None`; it forwarded that
  `None` explicitly into `evaluate_and_record@713`, whose own `converged=False`
  default was thereby overridden; `record_from_scored@556`'s
  `isinstance(converged, bool)` guard raises `TypeError`.
- HEAD had **6 omitted-`converged` call sites**, all on this path and all
  would have crashed had execution reached them: `clean@2396`, `full@2402`,
  `diffpca@2430`, `random@2447`, `random@2458`, `necessity_random@2526`.
  HEAD sites that were type-safe: learned main (bool-wrapped fit flag),
  `shuffled` (bool-wrapped), and `complement_full`/`random_in_complement`/
  `same_polarity`/`necessity`/dose (passed `learned8_selected_converged`,
  a `bool()`) — the complement-family ones were semantically wrong
  (`selected=True`, converged carried onto non-learned conditions); F6 fixes
  the semantics as well as the type (diff, §3 notes).

## 2. Producer trace (every flow into a record)

Sink guards, snapshot (`record_from_scored`, `:579`): defaults
`selected=False, converged=False, selected_converged=None, twin=False`
(`:597-600`); guards `selected` `:623-624`, `converged` `:625-626`,
`selected_converged` (None allowed) `:627-628`, `twin` `:629-630`;
`selected_converged is None → bool(selected and converged)` `:631-632`;
stored as `"converged": converged` verbatim `:720`,
`"selected_converged": bool(...)` `:721`, `"selected": bool(...)` `:719`,
`"twin": bool(...)` `:722`. Note `:720` stores `converged` unwrapped — safe
only because the `:625` guard already proved `isinstance(..., bool)`.

Wrappers (both forward verbatim except the `converged` None-coercion):
`evaluate_and_record` (`:736`, defaults all `False`/`None`, coercion `:776`,
forward `:795`); nested `_emit_eval` (`:2375`, same defaults, coercion
`:2399`, forward `:2407-2408`, comment `:2396-2398` explicitly notes
selected/twin have "no None path at call sites" — true today, §3).

Producers, in flow order — every step is `bool()`-wrapped or a literal:

1. **Training results.** `_fit` dispatches to `das_train.train_das` /
   `train_das_tier1`, which return `"converged": bool(converged)`
   (`src/bbq_jpp/das_train.py:1114` and `:1868`), where `converged =
   is_plateau_converged(...)` returns strict bools (`das_train.py:746-805`:
   literal `False`/`mean_last == 0.0`/comparison). Runner re-wraps:
   `"converged": bool(result["converged"])` for learned (`:2140`) and
   shuffled (`:2177`) — a missing key raises `KeyError`, never flows `None`.
2. **`select_restart`** (`:1145-1189`): pool by truthiness
   `fit.get("converged")` (`:1163` — see R5), then
   `is_converged = bool(selected_fit.get("converged"))` (`:1179`),
   out `"converged": is_converged` (`:1184`),
   `"selected_converged": bool(is_converged and bool(converged_pool))`
   (`:1185`). Missing/None in a fit dict → `False`, no crash.
3. **Fit annotation.** `selected_by_k[k] = select_restart(learned_fits_k, k)`
   (`:2194`, only when the per-k fit list is non-empty); then per learned fit
   `fit["selected"] = bool(...)`, `fit["selected_converged"] = bool(...)`
   (`:2199-2200`).
4. **Logs (not record sinks).** `subspaces["selected_by_k"]`
   `bool(sel["converged"])`/`bool(sel["selected_converged"])` (`:2234-2235`)
   and `selected_by_k_log` (`:2255-2256`) use `[]` indexing — `KeyError` if
   the `select_restart` contract broke, but they never feed records.
5. **Fit lookup.** `fit_lookup` built solely from `training_fits` (`:2301-2304`);
   learned site reads `fit_info = fit_lookup.get(("learned",k,r), {})` (`:2454`),
   `sel_info = selected_by_k.get(k, {})` (`:2455`). Missing fit → `{}` →
   `bool(None) = False` at the call site (§3). Safe.
6. **`learned8_selected_converged` derivation** (`:2288-2296`):
   `selected8_info = selected_by_k.get(8)` (`:2288`, `None` if k=8 absent /
   no learned fits / execution-failure path never populated it);
   `bool(selected8_info.get("selected_converged"))` if present else literal
   `False` (`:2294-2295`). Missing/`None` → `False`; any truthy non-bool →
   coerced `True`; never `None`, never non-bool out. (HEAD used
   `selected8_info["selected_converged"]` — `KeyError` risk if hand-built;
   F6's `.get()` removes it.) Dose consistency: dose sets
   `converged = selected_converged = learned8_selected_converged` (§3),
   while the main learned k=8 record sets `converged` from the fit flag.
   These agree **iff** `select_restart`'s invariant holds
   (`selected_converged == converged` on its output — proof: if the selected
   fit converged, the converged pool was non-empty so `selected_converged`
   is `True`; if it did not, the pool — which would have been preferred —
   was empty, so `selected_converged` is `False`). **INFERRED** fragility:
   a hand-injected `selected_by_k[8]` with divergent flags would make dose
   `converged` ≠ main-record `converged` for the same (k, replicate) —
   an analysis-consistency failure, not a `TypeError`. No such injection
   path exists in-tree (sole writer is `:2194`).
   Out-of-record-scope: `utility.json` `"selected_k8_converged"` (`:2641`)
   is `bool(...) if learned8_selected is not None else None` — a JSON
   payload `None`, never fed to a record builder. Safe.
7. **`twin`.** `twin_by_pair_id` from `exp6_data.pair_twin`
   (`src/bbq_jpp/exp6_data.py:346-352`, returns `any(...)` → strict bool);
   per-pair `pair_twin = bool(twin_by_pair_id.get(..., False))` (`:2425`).
   Every call site passes `twin=pair_twin`. Safe internally.

## 3. Caller table — all 13 `_emit_eval` sites (snapshot C164, AST-verified)

`sel`/`conv`/`scv` = `selected`/`converged`/`selected_converged` argument.
All sites also pass `twin=pair_twin` (bool, §2.7).

| # | Line | Condition | sel | conv | scv | Type verdict |
|---|---|---|---|---|---|---|
| 1 | 2432 | clean | `False` | `False` | `False` | bool literals — safe |
| 2 | 2439 | full | `False` | `False` | `False` | safe |
| 3 | 2457 | learned (all k, all replicates) | `bool(is_selected)` | `bool(fit_info.get("converged")) if fit_info else False` | `bool(is_selected and sel_info.get("selected_converged"))` | safe: every branch `bool()`/literal, even if fit/sel dicts empty or values `None`/missing |
| 4 | 2468 | diffpca | `False` | `False` | `False` | safe |
| 5 | 2486 | random (k=8 ladder) | `False` | `False` | `False` | safe |
| 6 | 2498 | random (all-k sensitivity) | `False` | `False` | `False` | safe |
| 7 | 2512 | shuffled | `False` | `False` | `False` | safe (semantic change vs HEAD: HEAD passed the shuffled fit's converged bool; F6 forces `False`) |
| 8 | 2520 | complement_full | `False` | `False` | `False` | safe (HEAD: `True`/`learned8_selected_converged`) |
| 9 | 2530 | random_in_complement | `False` | `False` | `False` | safe (HEAD as #8) |
| 10 | 2544 | same_polarity | `False` | `False` | `False` | safe (HEAD as #8) |
| 11 | 2555 | necessity | `False` | `False` | `False` | safe (HEAD as #8) |
| 12 | 2563 | necessity_random | `False` | `False` | `False` | safe |
| 13 | 2577 | learned dose α∈{0.5,2} (guarded `learned8_selected is not None`, `:2538`) | `True` | `learned8_selected_converged` | `learned8_selected_converged` | safe: derivation §2.6 always bool |

Downstream hops (only one each, in-tree): `_emit_eval` → `evaluate_and_record`
(`:2400-2408`, `converged=converged_bool`); `evaluate_and_record` →
`record_from_scored` (`:790-796`, `converged=converged_bool :795`).
`scripts/` has **no** calls to either public builder (grep, VERIFIED).
Execution-failure path: learned frames missing → `continue` (no emit), dose
guarded by `learned8_selected is not None` — no record is emitted on the
None-derived values (**INFERRED** from `:2446-2452`-equivalent snapshot
logic + the `:2538` guard; the AST table above is the emitted-site proof).

## 4. Every path that can still pass `None`/non-bool TODAY

Verdict per path: **reachable internally?** = from `run_exp6`'s 13 sites /
producers in §2–§3. **Type** = what the sink guard does.

| ID | Path | Internal? | Sink behaviour |
|---|---|---|---|
| R1 | `record_from_scored(converged=None\|1\|"yes"\|np.bool_(True))` direct, bypassing wrappers | No (only in-tree caller is `evaluate_and_record`, which coerces `None` but passes other non-bools through) | `TypeError: converged must be a bool` (`:625-626`) — fail-closed by design |
| R2 | `converged=<non-bool, non-None>` via `_emit_eval`/`evaluate_and_record` (e.g. `1`, `"yes"`, `np.bool_`; `isinstance(np.bool_(True), bool)` is `False`) | No producer emits this (all `bool()`/literal) | Coercion `False if converged is None else converged` (`:776`,`:2399`) passes it through → `TypeError` at `:626`. `None`/omitted are safe; other junk still crashes, loudly |
| R3 | `selected=None\|1\|"x"` at any of the three layers | No (sites: literals / `bool(is_selected)`) | No wrapper coercion for `selected` → `TypeError: selected must be a bool` (`:623-624`) |
| R4 | `twin=None\|1\|"x"` at any layer; `selected_converged=<non-bool, non-None>` (e.g. `1`) | No (`pair_twin` bool; sites bool/literal) | `TypeError` at `:629-630` / `:627-628`. Exception: `selected_converged=None` (or omitted) is **legal** — derived `bool(selected and converged)` (`:631-632`) |
| R5 | Hand-built fit dict with truthy non-bool `converged` (`1`, `"yes"`, even `"False"`) into `select_restart` | No (internal fits pre-coerced at `:2140`/`:2177`) | No crash — silently treated converged (`:1163` truthiness, `:1179` `bool()`); wrong-flag risk only |
| R6 | Dose `converged` sourced from `selected_converged` (§2.6) | Internal, but always bool | No `TypeError` path; consistency rests on the `select_restart` invariant — divergence would fail analysis consistency, not typing |

No other producer of these four fields exists in `src/` (grep for
`converged`/`selected_converged`/`twin` across `src/bbq_jpp/`: writers are
exactly §2's list plus the analysis-side readers in `exp6_analysis.py`,
which validate on read and are downstream of the records, not sinks here).

## 5. Empirical verification (executed 2026-12-09, live file = snapshot C164 code)

Direct probes (stub pair/scored, clean condition — no model):

- `record_from_scored`: omitted flags → all `False` bools OK;
  `converged=None` → `TypeError`; `converged=1` → `TypeError`;
  `converged=np.bool_(True)` → `TypeError`; `selected=None` → `TypeError`;
  `twin=None` → `TypeError`; `selected_converged=1` → `TypeError`;
  `selected_converged=None` with `selected=converged=True` → derived `True`. OK
- `evaluate_and_record` (clean, no forward): `converged=None` → coerced
  `False` OK; omitted → `False` OK; `converged=1` / `"yes"` → `TypeError`;
  `selected=None`, `twin=None`, `selected_converged=1` → `TypeError`. OK
- `select_restart` with `converged=None`/missing fits → `converged=False`,
  `selected_converged=False` (bools); with `converged="yes"` → both `True`
  (R5 confirmed). OK
- Regression tests: `tests/test_exp6_runner.py::test_evaluate_and_record_all_conditions_emit_bool_flags`
  (omits `converged` on clean/full; asserts direct `converged=None` still
  raises at `test_exp6_runner.py:560-567`) and
  `tests/test_exp6_integration.py::test_all_conditions_emit_bool_flags_via_real_path`
  (passes `converged=None` explicitly to `evaluate_and_record` for the
  non-learned arms, `test_exp6_integration.py:518-542`) — **2 passed**
  (443.59 s; run against the in-flight tree during audit).

## 6. Bottom line for the rerun

**VERIFIED:** with snapshot C164, the first-record `clean` emit and every
subsequent internal emit receive strict bools for
`selected`/`converged`/`selected_converged`/`twin` — the exact run1
`None`-default path is closed twice (explicit `False` at 11/13 sites +
wrapper coercion). Remaining `TypeError` paths (R1–R4) all require a caller
to explicitly hand a non-bool (other than `converged=None`) to a public
builder; none exists in-tree. Recommendation (no code changed, read-only
lens): keep `record_from_scored` strict as-is; any future caller must go
through `evaluate_and_record`/`_emit_eval` or `bool()`-wrap fit flags —
a future direct `record_from_scored(converged=maybe_none_fit_flag)` would
resurrect the crash verbatim. Re-verify hash before building the next
payload: F6 was still mutating this file during the audit (§Snapshot).
