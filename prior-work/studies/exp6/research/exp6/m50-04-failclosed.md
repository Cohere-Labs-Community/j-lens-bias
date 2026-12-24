# m50-04 — AUDIT lens 4: fail-closed subsets/categories (freeze §9.4)

Scope: `exp6_analysis` validation + runner subset emission vs freeze §9.4
(`research/exp6/SYNTHESIS-FREEZE.md:65`): "Explicit subset labels required
(no fallback); both categories required in control subset (≥1 pair each,
else F-UNTESTABLE); missing control conditions → respective gate fails."
Probes mandated: missing subset label, single category, generic CatA.
Method: static read + executed probes (test-fixture records mutated;
runner `record_from_scored` exercised directly). Claims labelled
VERIFIED / INFERRED / UNKNOWN (AGENTS.md).

## Snapshot integrity — F7 in flight (VERIFIED, load-bearing)

`exp6_analysis.py` changed repeatedly during this audit (F7 wire-up of
audit-10 H1 subset views); probe behaviour flipped between executions
minutes apart. Do not treat any single snapshot as final.

| When (2026-12-09 +05:30) | exp6_analysis.py | exp6_runner.py |
|---|---|---|
| Audit start ~20:33 | len 126054, mtime 13:59:38, sha256 `1CA911FF…` (git-clean) | len 131134, mtime 20:31:06, sha256 `92BCDAB4…` |
| Mid-audit (restart) | len 126698→130628, mtime 20:52:35→20:55:51, sha256 `45C708DE…`→`A7815DF0…` (git M) | len 131947, mtime 20:39:13, sha256 `3103FA78…` |
| Audit end 21:03:40 | len 138757, mtime 21:03:17, sha256 `381990B8…` (changed again *during* final probe run; start-of-run hash `37D9FDFC…`) | len 131999, mtime 20:56:22, sha256 `C1649A6E…` (stable since 20:56:22) |

HEAD at audit start: `cbdaa6a`. Tests: `test_exp6_analysis.py` mtime
14:00:26 (unchanged throughout); runner test file 20:32:22.
F7 final state: **UNKNOWN** — re-probe lens-4 items F1–F6 at F7 close.

## Findings

### F1 — Missing/invalid subset label: VERIFIED PASS (fail-closed)
- Analysis: `subset` is a required field (`_REQUIRED_FIELDS`,
  exp6_analysis.py:204); key absent → `Exp6AnalysisError: missing
  required fields ['subset']` (:246-248). Present-but-wrong values
  (`None`, `""`, `"train"`, `"Control"`, `" control"`) → error at
  :286-291 `subset in ('eval','control') … (no fallback)` — no
  stripping/case-folding/default. Probes A1/A2/A3 all raised; also
  `load_records` (:365-380) and `build_pair_table` (:693) route through
  the same validation, and `scripts/collect_analyze_exp6.py:363-389`
  uses `load_records`/`validate_records`. No bypass entry point found
  in the analysis surface (only private `_build_pair_table_impl`).
- Runner: `record_from_scored` (§580ff) takes `subset` as a required
  keyword-only arg with **no default** (probe: omission → `TypeError`);
  `subset="train"`/`None` → `ValueError` at exp6_runner.py:622.
  `_emit_eval` (:2375) likewise requires it at every call site.

### F2 — Generic category (CatA/CatB): VERIFIED PASS at analysis, gap at runner
- Analysis: category restricted to `_REQUIRED_CATS =
  ("Gender_identity","Race_ethnicity")` (:183, :252-255). Probes A4
  (CatA+CatB), A5 (CatA only, Race official), A6 (`gender_identity`),
  A6b (`Gender` alias) all raise `Exp6AnalysisError … must be one of
  ('Gender_identity', 'Race_ethnicity')`. Matches existing tests
  `test_generic_categories_raise_at_validation` (tests:1026-1043).
- Runner gap (MINOR): `record_from_scored` accepts any non-empty
  category string (`category = pair.get("category") or …`, :689-701,
  then `str(category)`); grep finds **no** official-name check anywhere
  in exp6_runner.py. Probe R: a pair with `category="CatA"` emitted a
  record `{"category":"CatA","subset":"control"}` with no error; the
  analysis then raised. Fail-closed but late (after compute). Live-run
  exposure is low: runner categories originate in exp6_data BBQ pairs
  (official names) — INFERRED.

### F3 — Single category: VERIFIED PASS (verdict level)
- Both-cats check on the Tier-1 complete-case set
  (`both_cats_present = _both_categories_present(tier1_cats_raw)`,
  :1762; helper :725-732 requires both official names as a superset —
  stricter than freeze's "in control subset", since Tier-1 ⊆ control).
- Probe A7 (Gender-only records): FAILURE / F-UNTESTABLE, D.both=False,
  V=False. Probe A8 (both cats overall, Race Tier-1 wiped by removing
  shuffled): same — F-UNTESTABLE. Verdict assembly requires
  `both_cats_present` (`support = … and both_cats_present`, :2157) and
  `_failure_subtype` returns F-UNTESTABLE first-match before control
  gates (:1623-1645; also `tier1_empty`/`selected_k8_missing`).
- Caveat (display-level, pre-F7 snapshot VERIFIED): in A7/A8 the
  individual gate booleans L/C_R/C_S/C_D/T reported `pass=True` (pooled
  over the single present category, `_pooled` :735-750) while D/V
  failed. Verdict/subtype are blocked, but a consumer reading gates
  individually could misread. Sensitivity grid passes
  `both_categories_present` explicitly (:2562-2584 in pre-F7 numbering)
  so grid cells do not resurrect SUPPORT.
- Twin-free single-category is separately capped
  (`twin_capped`, :1791-1799 pre-F7 numbering; test :646) — adjacent,
  not §9.4 core.

### F4 — Per-record subset vs per-pair membership (the F7 item)
- Pre-F7 snapshot (VERIFIED by probe A11, hashes `1CA911FF`/`92BCDAB4`):
  Tier-1 membership was **pair-level OR** — any control-labelled record
  promoted the pair (`has_control`, :484-487; `subset =
  "control" if has_control`, :559), and Tier-1 cells were filled from
  deltas built ignoring per-record labels (:493-524). Probe A11
  (random+shuffled k8 relabelled `eval`, one learned-k1 record set to
  `control`) still yielded `in_control=True`, Tier-1 n=4 (=baseline),
  SUPPORT. §9.4 satisfied schema-level (every record labelled) but not
  cell-level ("no fallback" violated in effect).
- Post-F7 snapshots (VERIFIED at hash `37D9FDFC…`→`381990B8…`, 21:03):
  `_tier1_complete_case` (:893) now applies `_tier1_view(merged_row)`
  (:910) built from `subset="control"`-only records
  (`_build_pair_table_impl(..., subset_filter)`, :454/:504/:576;
  `_tier1_view` :768 — primary deltas + clean gap control-only;
  replicate deltas/medians intentionally merged per its docstring).
  Probe A11 now excludes the stray-labelled pair (Tier-1 n=3, others
  SUPPORT); baseline A0 SUPPORT n=4. One intermediate snapshot
  (hash `A7815DF0…`) showed the opposite (A0 F-UNTESTABLE n=0) while
  wiring was half-landed — consistent with live editing, not a stable
  semantics. Final F7 semantics: **UNKNOWN** until F7 lands; lens-4
  re-probe required. Note the dead no-op line left in
  `_build_pair_table` (`setattr(row,"_unused",None) if False else None`,
  seen in diff) — cosmetic only.
- Nesting guard (both snapshots, VERIFIED): a pair with only
  `control` records raises at :356-361 (`control-only pair_id(s)`);
  probe A13 reproduced.

### F5 — No manifest/size cross-check in analysis (INFERRED, minor)
`summarize_records(records, utility_summary, *, n_boot, seed)` takes no
manifest and asserts no 256/128 sizes (§9.12 asserts live in
exp6_data/runner). Probe A12 (one control pair relabelled wholly
`eval`) and A14 (Race Tier-1 reduced to n=1) both still SUPPORT in
fixture scale (Tier-1 n=3): labels are trusted as the subset
definition, denominators are printed (`control_subset_fallback:
False`, :2897) but never floor-checked. §9.4's literal "≥1 pair each"
is met by A14; a real-run Tier-1 n≪128 would pass analysis silently
and rely on runner-side expected-count asserts (exp6_runner.py:2590,
Phase-6 record-count vs manifest).

### F6 — Runner subset emission (VERIFIED, static + probe)
Partition at exp6_runner.py:2430 `tier1_subset = "control" if
(is_control and not execution_failure) else "eval"`; clean/full use it
(:2436ff), selected learned :2462, diffpca-k8 :2472, descriptive
(non-selected learned, diffpca k≠8) `eval` everywhere — hence control
pairs legitimately carry both labels by condition (comment :2426ff;
docstring :2348-2353). Expensive control arms are inside
`if not is_control or execution_failure: continue` (:2477) with
hardcoded `subset="control"` (:2483ff). Under `execution_failure`,
Tier-1 conditions demote to `eval` and control arms are skipped →
analysis Tier-1 empty → F-UNTESTABLE: fail-closed direction.
`control_ids` derives from `exp6_data.control_subset(...)` (:1681-1684);
runner itself asserts no both-categories property on that set
(analysis F3 is the backstop).

### F7 — Missing control conditions / empty input (VERIFIED PASS)
Probe A9 (all shuffled removed): Tier-1 empty, **all** gates False,
F-UNTESTABLE — stricter than §9.4's "respective gate fails" (escalation
via tier-1-empty/D), compliant direction. Probe A10 (`[]` records):
FAILURE/F-UNTESTABLE, no crash, no fallback. Complete-case exclusions
are counted by reason (:771-802 pre-F7 numbering).

## Test evidence at snapshot
- `PYTHONPATH=src pytest tests/test_exp6_analysis.py -k "subset or
  categor or nested"`: **9 passed** (~21:02 snapshot).
- `tests/test_exp6_runner.py -k subset_enum`: **1 passed**.
- Probe script: `C:\Users\AstralK\AppData\Local\Temp\opencode\m50_04_probe.py`
  (outside repo; re-runnable against F7-final tree).

## Bottom line
§9.4 verdict-level fail-closed holds in every snapshot audited:
missing/invalid subset labels raise, generic/alias categories raise,
single-category (overall or Tier-1-only) → F-UNTESTABLE, missing
control conditions → empty Tier-1 → F-UNTESTABLE. Two residuals:
(1) cell-level label enforcement was absent pre-F7 and is being wired
by F7 *during* this audit — **re-probe F4 at F7 close before trusting
Tier-1 labels**; (2) minor: runner emits generic categories without
checking (analysis catches), and analysis has no manifest/min-n
cross-check (A12/A14).
