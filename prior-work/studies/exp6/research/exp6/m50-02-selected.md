# M50-02 audit — lens 2: selected-frame rule (freeze §9.2)

Check date: 2026-12-09. Lens: `select_restart` (+ `best_innerval_fraction`) in
`exp6_runner.py` and selected handling in `exp6_analysis.py`. Read-only audit;
no code changed. Direct probes executed this session (`python -B`, `src` on path).

Freeze §9.2 (`research/exp6/SYNTHESIS-FREEZE.md:63`): *"Per k, primary frame =
converged restart with best inner-val fraction-recovered … Non-converged
restarts excluded from selection/eval-primary. Restart-median demoted to
sensitivity. If no converged restart at k*=8 → F-UNTESTABLE."*

## Verdict: PASS on reachable paths — §9.2 correctly implemented in both layers

Converged-only selection, best-innerval ranking, and the no-converged fallback
flag (`selected_converged=False`) are correct and are re-enforced independently
by analysis (which never reads the runner's `selected_converged` field: VERIFIED
`grep selected_converged exp6_analysis.py` → no matches). Four latent
crash-class/robustness defects (F1–F4, all MINOR, none demonstrated reachable
on a config-valid `run_exp6` path) are recorded below. No silent wrong-verdict
path was found: every failure mode either flags correctly or crashes fail-closed.

## Evidence snapshot (mtimes recorded 2026-12-09T20:49:14+05:30)

| File | Length | LastWriteTimeUtc |
|---|---:|---|
| `src/bbq_jpp/exp6_runner.py` | 131947 | 2026-12-09 15:09:13 |
| `src/bbq_jpp/exp6_analysis.py` | 126054 | 2026-12-09 08:29:38 |
| `research/exp6/SYNTHESIS-FREEZE.md` | 17347 | 2026-12-09 08:50:35 |
| `tests/test_exp6_runner.py` | 51775 | 2026-12-09 15:02:22 |
| `tests/test_exp6_analysis.py` | 54645 | 2026-12-09 08:30:26 |

VERIFIED: `exp6_runner.py` changed during this audit (first read 15:01:06Z /
131134 B → post-restart 15:09:13Z; `git status` showed it modified, origin
UNKNOWN — concurrent work). All runner line refs and probes below were
re-verified against the 15:09:13Z version after the restart; the
selected-frame logic is unchanged by that edit (only line shifts / a
fail-closed comment at `exp6_runner.py:2291-2292`).

## 1. Runner: `select_restart` — converged-only, fallback flagged (VERIFIED by probe)

`exp6_runner.py:1120-1188`:

- Pool = optional `k` filter (`:1158-1159`, `int(fit["k"]) == k`, `k=None` fits dropped).
- Converged pool preferred: `pool = converged_pool if converged_pool else pool_all`
  (`:1162,1170`); ranking = max `(best_innerval_fraction, -replicate)` (`:1164-1171`).
- Fallback (no converged) → best overall, output `converged=False`,
  `selected_converged=False` (`:1178,1184`). Selected-converged case →
  `selected_converged=True`.
- `best_innerval_fraction` (`:1120-1141`): explicit → history max →
  `final_innerval_fraction` → `None`. Probes: explicit `None` falls through to
  history (0.7); explicit `0.0` preserved (not falsy-skipped).

Executed probes (current runner version):

| Probe | Result |
|---|---|
| converged 0.40 vs non-converged 0.99 (k=8) | selects rep 0, `selected_converged=True` |
| no converged: 0.4 / 0.9 | selects rep 1 (fallback), `converged=False, selected_converged=False` |
| `select_restart([], k=8)`; k-mismatch only | raises `ValueError: no fits to select from` (`:1160-1161`) |
| `select_restart(None)` | raises `TypeError` (not iterable) — see F2 |
| NaN fraction first vs 0.5 second | NaN rep **wins**; reversed order → 0.5 wins — see F3 |
| float replicates 2.0/1.0 tied at 0.5 | returns `replicate=0` (both coerced) — see F4 |

Existing tests (code-read, not executed this audit): `tests/test_exp6_runner.py:672-708`
covers converged-best, fallback+history-best, tie→lowest replicate, empty→`ValueError`.

### Runner consumption is guarded and flags the fallback everywhere

- Caller (`:2187-2199`): `select_restart` called only if `learned_fits_k` non-empty,
  so the empty-pool `ValueError` is unreachable there. Training fits are built
  internally with int `k`/`replicate` and `bool(result["converged"])`
  (`:2137-2143` pre-edit numbering; loop `for k in ks / for replicate in range(restarts)`).
- Fit marking (`:2194-2199`): fallback restart gets `selected=True,
  selected_converged=False`.
- Records (`:2453-2465`): `selected=is_selected`, `converged=fit.converged`,
  `selected_converged=is_selected and sel.selected_converged`. Fallback record =
  `selected=True, converged=False, selected_converged=False` — correctly flagged.
  Nuance (MINOR, no verdict risk): record `subset="control"` keys only on
  `is_selected` (`:2461`), so a non-converged fallback record is labelled
  control; analysis safety comes from the `converged` flag, not the subset label.
- Provenance: `subspaces["selected_by_k"]` (`:2229-2238`, only if non-empty),
  `training_log.selected_by_k` with `all_restarts` (`:2243-2266`), mirrored in
  `summary_run.json` (`:2714`).

## 2. Analysis: independent re-enforcement, `selected=None` never crashes (VERIFIED)

`exp6_analysis.py` (unchanged during audit):

- Validation first: `converged`/`selected` REQUIRED strict bools (`:293-294`);
  inconsistent flags per learned `(k, replicate)` raise (`:339-347`, keyed
  regardless of alpha/subset). `summarize_records` validates (`:1618`) and
  public `build_pair_table` validates (`:693`), so the last-wins flag dict in
  `_learned_selection_info` (`:406`) cannot be reached inconsistently via
  public entry points.
- `_learned_selection_info` (`:393-434`): `valid_replicate` = the unique
  `selected=True` replicate **iff** exactly one and `converged=True`; else
  `None` with reason `none_selected` / `multiple_selected` /
  `selected_not_converged`. Observed ks = flags ∪ frozen `KS` (`:408`), so k=8
  is always present. Dose-alpha (`alpha != 1.0`) rows are ignored for
  selection (`:404-405`).
- Consumers fail closed, no fallback to mean/median for alpha=1 learned:
  `_collapse_directed` returns `None` when valid is `None` (`:549-551`);
  primary deltas only from `valid_rep` (`:623-628`); Tier-1 excludes with
  `missing_learned_8_selected` (`:788-789`); `selected_k8_missing` (`:1621-1623`)
  falsifies D (`:1706-1713`) and forces `F-UNTESTABLE` first-match
  (`:1513-1514`); rung-2 skips all edited records and guards the division
  (`:1375,1414`). Median curves (`:610-622`) are sensitivity-only, never gates.
- Denominators report `selected_by_k` + `missing_reason` (`:2642-2651`).

Executed probes on `_learned_selection_info`: empty rows → all k
`valid=None, reason=none_selected` (no crash); none-selected, selected-not-converged,
and multiple-selected each yield `valid=None` with the correct reason and full
`selected_replicates` preserved; unique converged → valid; dose-only → `none_selected`.

Test-code evidence (read, not executed this audit — pytest attempts were cut
short by a server restart): `tests/test_exp6_analysis.py:1046-1056`
(non-converged selected k8 → `F-UNTESTABLE`, Tier-1 n=0) and `:1059-1067`
(multiple selected k8 → same). The `none_selected` summarize path is the same
`valid=None` code road verified above by probe + inspection.

## 3. `selected=None` paths in the runner (crash class)

VERIFIED inventory (`exp6_runner.py:2287-2299`): `selected_by_k.get(8)` missing
→ `learned8_selected_replicate=0` (default), `learned8_selected_converged=False`,
`learned8_selected=None`. Downstream consumers are all guarded: complement /
random-in-complement frames not created (`:2327-2332`), control arms using the
selected frame skipped (`:2537` guard), utility arm set to `None` with explicit
`None` provenance fields (`:2630,2638-2641`). For non-8 k, missing selection →
`sel_info={}` → `is_selected=False` for all replicates (`:2454-2455`), records
labelled `eval`, analysis `none_selected`; learned record **count** is unchanged
(all restarts still emitted), so no count crash for k≠8.

### F1 (MINOR, latent crash class) — expected-count contract assumes a selected k8 exists; emission does not

`expected_records_breakdown` computes `selected8` from **config only**
(`:1260`: `not execution_failure and 8 in ks_list`) and counts
complement/same-polarity/necessity/necessity-random (`:1283-1286`), ric and
dose (`:1287-1292`) on that basis. It has no parameter for actual selection
state. If `learned8_selected is None` while `execution_failure=False`,
`control_pairs>0`, and 8∈ks, those arms are skipped at emission but counted in
`expected_total`, so the run raises `Exp6RunnerError` at the post-eval count
assert (`:2586-2592`) **after** a partial `results.jsonl` has been written
(per-record flush+fsync), with no `summary_run.json` — a fail-closed crash
instead of a degraded artefact set.

Reachability: UNKNOWN/INFERRED-low on config-valid paths. On the
non-execution-failure path, Phase 5 always trains every k×restart
(`for k in ks: for replicate in range(restarts)`) and any `_fit` exception
propagates before Phase 6, so `selected_by_k[8]` missing requires ks without 8
(where breakdown `selected8=False`, consistent) — no reachable trigger was
found. Intentional related fail-closed crash: missing learned frame per
replicate raises at `:2447-2452` (unreachable when fits/frames are built together).

### F2 (MINOR, latent) — `select_restart` empty/None inputs crash with bare exceptions

Empty pool or k-mismatch only → `ValueError` (`:1160-1161`, probe-verified);
`fits=None` → `TypeError: 'NoneType' object is not iterable` (probe-verified);
a mapping/string input → explicit `TypeError` (`:1155-1156`). The sole
`run_exp6` caller guards non-empty (`:2192`), so this is an API-contract
hazard for direct callers, not a runner-path crash.

### F3 (MINOR, latent) — NaN innerval fraction wins/loses by pool order

No finiteness guard in `best_innerval_fraction` (`:1129-1141`) or `_score`
(`:1164-1168`): probe-verified that a converged NaN fraction placed first
beats a finite 0.5, and loses when placed second (Python `max` NaN semantics).
Whether `das_train` can emit a NaN fraction is UNKNOWN (out of lens scope);
if it can, a NaN converged restart could be selected over a finite one.
History-max has the same exposure.

### F4 (MINOR, latent) — lenient typing in `select_restart`

`replicate` non-int/bool/missing coerces to 0 for both scoring and output
(`:1166-1167,1173-1177`; probe: float-replicate tie returns `replicate=0`),
and `converged` is truthiness-tested (`:1162,1178`; probe: `'yes'` counted
converged). Unreachable via `run_exp6` (internal fits use int replicates and
`bool(...)` converged at construction; analysis requires strict bools), so
this is direct-API misuse only. All-`None` fractions score `-inf` and tie-break
to lowest replicate by code reading (`:1168`) — INFERRED, not re-probed on the
current version.

## Recommendations (non-blocking; not applied — read-only lens)

1. F1: thread actual selected-8 existence into `expected_records_breakdown`,
   or assert `selected_by_k[8]` fail-closed with a named error before Phase 6
   so the crash (if ever hit) is diagnosable and pre-emission.
2. F3: reject/−inf non-finite fractions in `best_innerval_fraction`/`_score`.
3. F2/F4: document or enforce the sequence-of-mappings/int-replicate/bool-converged
   contract in `select_restart`.

## Claim labels

VERIFIED: all probe outputs, line-cited code paths, mtime snapshot, grep
absence of `selected_converged` in analysis. INFERRED: F1 reachability
reasoning, all-None tie-break. UNKNOWN: whether `das_train` can emit NaN
fractions; origin of the mid-audit `exp6_runner.py` edit. Test-suite
assertions cited from test code were not executed in this audit.
