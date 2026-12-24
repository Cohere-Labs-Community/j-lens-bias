# SYN2 crosswalk — SYNTHESIS-FREEZE §9 (amendment v1.1, items 1–16) vs current code

Check date: 2026-12-09. Verifier, read-only (no code edited, no subagents, no execution of training).

**Scope per dispatch:** `src/bbq_jpp/exp6_analysis.py` (items 1–10), `src/bbq_jpp/exp6_data.py`
(items 7, 12), `src/bbq_jpp/exp6_runner.py` phases/orders/records (item 12; training call
sites noted only), `src/bbq_jpp/overlap.py` (item 14), `scripts/build_kaggle.py` (item 15),
`scripts/collect_analyze_exp6.py` + `scripts/overlap_analysis.py`.

**Excluded / in flight:** `das_train` and `downstream` training internals (F1b in flight).
Subparts that live only there are marked **UNVERIFIED-INFLIGHT**, not verified and not
declared missing globally. Freeze text: `research/exp6/SYNTHESIS-FREEZE.md:62-77` (§9.1–9.16),
subtype order `:79`.

Legend: **PRESENT** = implementation found in scoped code (VERIFIED by read/grep, file:line).
**PARTIAL** = scoped glue present but a frozen subpart is external/in-flight or note-only.
**UNVERIFIED-INFLIGHT** = codehome is in the excluded das_train/downstream scope.
**MISSING** = no operational codehome found in scoped code (repo-wide `*.py` grep for §9.16:
only the collect note below).

Counts: PRESENT 11 (items 1,3,4,5,6,7,8,9,10,14,15) · PARTIAL 3 (2,11,12) ·
UNVERIFIED-INFLIGHT 1 (13, pure) · MISSING 1 (16).

## Flags (no-codehome / load-bearing)

- **§9.16 (item 16) — NO operational codehome in scope.** Only a printed note exists
  (`scripts/collect_analyze_exp6.py:549-553`). No `+777` seed plumbing, rerun trigger, or
  concordance recomputation (D∧L∧C_R∧C_S) was found in any scoped file; a repo-wide
  `*.py` grep for `777`/`concordance` returns only that note (plus unrelated test/build
  hits). Consequence: `exp6_analysis` can emit `SUPPORT-STRONG`
  (`src/bbq_jpp/exp6_analysis.py:2125-2126`) from a single run, with no rerun gate —
  §9.16's "preliminary until rerun" is **not enforced by code**; it is disclosure-only.
- **§9.13 (item 13) — no codehome in scoped files, by design-exclusion.** All seven DAS
  fixes are das_train internals; the runner only calls `das_train.train_das_tier1` /
  `das_train.train_das` (`src/bbq_jpp/exp6_runner.py:1907-1916`). Marked
  UNVERIFIED-INFLIGHT below; must be re-verified when F1b lands. Not counted MISSING.
- **Item 11 subpart** `permute_targets` pooled cross-direction logic: call site + stats
  logging in runner (`exp6_runner.py:1938-1951`), logic itself in excluded das_train →
  UNVERIFIED-INFLIGHT subpart.
- **Item 12 subpart** causal mask in the Tier-2 shim + `equivalence_check` internals:
  downstream scope → UNVERIFIED-INFLIGHT subpart (runner glue present, see item 12).

## Item-by-item table

| §9 item | Status | Codehome (file:line) | Notes / gaps |
|---|---|---|---|
| 1. Estimand: absolute source-following primary, debias secondary, per-pair clean gap G_p | **PRESENT** | `exp6_analysis.py:25-44` (doc), `:449-451` debias coeff, `:504-512` `sgn`/`delta_dir`/`delta_deb`, `:533-538` both-directions mean, `:560-570,649-650` `G_p`; curve `:2215-2259` (`curve_debias`, `f_deb`, `delta_full_deb`) | sgn=0 / missing clean excluded+counted `:497-507,669-677`. Primary never uses target-relative margin. |
| 2. Selected frame: converged restart, best inner-val fraction; non-converged excluded; median=sensitivity; no converged k=8 → F-UNTESTABLE | **PARTIAL** | Analysis consumption: `exp6_analysis.py:393-434` (`_learned_selection_info`: unique selected+converged else missing), `:623-628` selected-only primary deltas, `:1622-1623,1706-1713` k8-missing ⇒ D fails, `:1513` F-UNTESTABLE, `:2261-2281` median sensitivity curve. Runner selection: `exp6_runner.py:1058-1126` (`best_innerval_fraction`, `select_restart`), `:1971-1985` per-k selection, `:2228-2230` record flags | **UNVERIFIED-INFLIGHT subpart:** `converged` / `best_innerval_fraction` / history are produced by das_train fits consumed at `exp6_runner.py:1923-1929`. `select_restart` fallback (no converged → best overall, `selected_converged=False`, `:1108,1122`) is safely neutralised by analysis. |
| 3. Tier-1 denominators unified: all gates on 128 control complete-case set; eval-256 = Tier-2 descriptive; exclusions by reason | **PRESENT** | `exp6_analysis.py:771-802` `_tier1_complete_case` (clean-gap/full/learned-sel-8/random-8/shuffled-8/diffpca-8, reasons counted), `:1634-1646` Tier-1 point estimates, `:1660-1666,2201-2213` eval descriptive curve | Stricter than freeze list: also requires non-zero clean gap (`:781-785`). Runner emits Tier-1 records labelled `control` (`exp6_runner.py:2196,2226,2236`). |
| 4. Fail-closed: explicit subsets, both categories required, missing control ⇒ gate fails, V ≥ 0.50 | **PRESENT** | `exp6_analysis.py:185-207` required fields, `:286-294` subset ∈ {eval,control} no fallback, `:252-255` official categories only, `:725-732` both-categories, `:1630-1631,1706-1713` D/support require both, `:1513` subtype; V: `:172` `VETO_TAU=0.50`, `:1764-1782` per-cat `Δfull>0 ∧ f8≥0.50`; missing-cell gates fail: `:786-795` (exclusion), `:1484-1489` None→False, `:1739-1741,1760-1762` | Missing control conditions act via complete-case exclusion → empty/shrunken Tier-1 → F-UNTESTABLE/gate-fail, rather than a per-gate patch. |
| 5. Gaps gate G_R/G_S ≥ 0.50·Δfull,ctrl; failure → F-CONTROL-MATCH | **PRESENT** | `exp6_analysis.py:1648-1658` paired diffs, `:173` `GAP_TAU=0.50`, `:1739-1755` gap pass, `:1909-1952` G_R/G_S gate records, `:1515-1516` subtype includes G_R/G_S | — |
| 6. Diff-PCA conjunct C_D: `f8^diffpca ≤ f8^L − 0.20`; failure → F-CONTROL-MATCH | **PRESENT** | `exp6_analysis.py:174` `DIFFPCA_MARGIN=0.20`, `:794-795` in complete-case, `:1643-1646` `f_d8_t1`, `:1757-1762` `cd_pass`, `:1953-1968` C_D record, `:1515` subtype | — |
| 7. Twin conjunct TW (≥0.50 if ≥24 twin-free, else preliminary cap); twin computed in exp6_data, recorded per pair | **PRESENT** | Analysis: `exp6_analysis.py:175-176` taus, `:1788-1803` twin-free Tier-1 + cap logic, `:1977-1997` TW record, `:2123-2124` `SUPPORT-preliminary-twin`. Data: `exp6_data.py:333-352` (`calibration_question_strings`, `pair_twin` either-member exact question), `:1016-1035,1121-1136` manifest per-pair twin + counts. Runner: `exp6_runner.py:1534-1538` twin map, `:2191` per-record twin | Code is stricter than freeze literal: twin-free subset lacking either category also caps (`:1792-1798`), documented `:84-87`. When capped, `tw_blocking_pass=True` (`:1800-1803`) — SUPPORT allowed, STRONG withheld. |
| 8. Tail gate: <10 replicates ⇒ max not q95, FRAGILE-TAIL flag, STRONG withheld | **PRESENT** | `exp6_analysis.py:181` `TAIL_MIN_REPLICATES=10`, `:1048-1056` `_tail_stat` (q95 if ≥10 else max), `:1805-1820` T gate + `fragile_tail`, `:2099,2112` STRONG requires no fragile tail | Per-arm method recorded (`tail_method_random/shuffled`, `:2009-2010`). |
| 9. STRONG extras: all converged restarts k=8 f_ctrl ≥ 0.50; TW fully met; tail not fragile (+ legacy extras) | **PRESENT** | `exp6_analysis.py:2069-2083` per-converged-replicate Tier-1 f8, `:2085-2116` `strong_components`/`_strong_keys` (incl. `all_converged_restarts_f8_ge_0_50 :2095`, `no_fragile_tail :2099`, `twin_not_capped :2101`) | `twin_fully_met` is recorded (`:2102`) but `_strong_keys` uses `twin_not_capped :2113`; conjunction with SUPPORT (which requires `tw_blocking_pass`) implies TW pass when uncapped — functionally equivalent, worth noting. |
| 10. Rung-2 numeric gates (flips ≥30% of ≥20 denom, unknown-rate ≤+5pp, unknown-margin ≤+0.10, utility drop ≤5pp; denom<20 ⇒ UNKNOWN) | **PRESENT** | `exp6_analysis.py:1321-1477` `_rung2_summary` (doc `:1328-1355`, thresholds `:1425-1446,1460-1466`, denom<20 ⇒ `status="unknown"` `:1446`); utility parser `:1208-1318`; runner utility arms `exp6_runner.py:741-769,2372-2405`; collect passes utility `scripts/collect_analyze_exp6.py:343-353,589-590` | Definitions are the documented in-schema ones: flip = committed ∧ sign-proxy switch (`:1338-1343,1405-1412`); unknown-margin = `margin_target_rel − logp_unknown` paired delta (`:1387-1396`). Unknown utility ⇒ not licensed (`utility_unknown :1440-1441`). |
| 11. Controls fixes: pooled cross-direction permute, manipulation stats, shuffled seeds = primary seeds, rho + rho_energy | **PARTIAL** | Runner: seeds `exp6_runner.py:1051-1055` (`shuffled_fit_seed` cycles `fit_seed`), used `:1955-1958`; manipulation stats recorded `:1934-1951,1966-1968,2050,2476-2483`; rho `:487-520` (`rho_energy=rho²`), records `:615-625,659-661` | **UNVERIFIED-INFLIGHT subpart:** `das_train.permute_targets` pooled cross-direction/pair-exclusion logic itself (call site `:1938-1940` only). `rho` amplitude comes from `controls.projection_energy_ratio` (`:517`, out of dispatch scope). |
| 12. Data/runner fixes (innerval internal, manifest asserts+hash recompute, pins, frozen counts, M0/M1 order, G-EQ, fsync+row validation, aliases+`--required`) | **PARTIAL** | See subpart table below. Scoped glue PRESENT throughout; causal-mask/equivalence internals UNVERIFIED-INFLIGHT | Detail below. |
| 13. DAS fixes (orthonormal init, collapse guard, plateau rule, snapshot restore, grad-flow assert, cosine LR, guaranteed derangement) | **UNVERIFIED-INFLIGHT** | No scoped codehome (grep for cosine/plateau/collapse/grad-flow/derangement/snapshot in `exp6_runner.py`: no matches). Call sites only: `exp6_runner.py:1907-1916` | Excluded per dispatch (F1b editing das_train/downstream). Re-verify after F1b; do not treat as present. |
| 14. Overlap fixes: exact 2-atom NNLS ≤1, shared-draw Haar null for mean recall, gain-aware frames saved by runner, frames fp32 | **PRESENT** | `overlap.py:923-1056` `cone_capture_2atom` (active-set `{},{1},{2},{1,2}`, clipped [0,1]); `:401-572` `shared_haar_null` (one draw/replicate applied to all, `:411-418`; B=9999 default `:405`). Runner: `exp6_runner.py:1331-1405` `build_overlap_frames` — gain-aware conditional on adapter `unit_atoms` (`:1364-1368,1388-1395`, unavailable kinds recorded `:1402-1403`), fp32 storage `:1382,1385-1387,1392-1395`, raw atoms preserved `:1383-1387`. Offline: `scripts/overlap_analysis.py:86-91,197-246` prefers library, local mirrors `:120-173` | Caveat: `overlap_analysis` falls back to Qv columns for cone when raw atoms absent, flagged `cone_rays_source="qv_fallback"` (`:45-51`) — explicitly not the frozen S3 quantity. `overlap.py` computes in float64 (`:38-41`); fp32 is the runner storage dtype. |
| 15. Kaggle fix: build/verify assert entrypoint ∈ harvested harness | **PRESENT** | `scripts/build_kaggle.py:175-202` `_require_entrypoint_in_harness` (+ `__main__`-guard AST check `:134-172`, `:116-118` harness path); build call `:1053-1056`; verify-script `:838-842`; verify-notebook `:960-964` | Stronger than freeze: presence **and** runnable `python -m` guard, on build + both verify paths. |
| 16. Rerun concordance: SUPPORT ⇒ one rerun (seeds +777) before STRONG; concordance = D∧L∧C_R∧C_S again | **MISSING** | Note only: `scripts/collect_analyze_exp6.py:549-553` (printed when verdict SUPPORT) | **No operational codehome:** no seed offset, rerun trigger, concordance check, or STRONG precondition found in scoped files (repo-wide `*.py` grep). Analysis emits `SUPPORT-STRONG` single-run (`exp6_analysis.py:2115-2126`). STRONG wording is therefore not code-gated on a rerun. |

## Item 12 subparts (scoped evidence)

| §9.12 subpart | Status | Evidence |
|---|---|---|
| Innerval recomputed internally from `template_splits`, no caller set | PRESENT | `exp6_data.py:597-619` `train_subsample` recomputes via `innerval_templates` (`:528-561`), no innerval parameter; runner passes only splits `exp6_runner.py:1514-1515`; manifest recomputes + asserts supplied equality `exp6_data.py:845-859` |
| Manifest asserts sizes 256/128/512/128 + recomputes hash rules | PRESENT | `exp6_data.py:71-77` frozen defaults, `:913-938` size asserts `min(requested, available)`, `:940-966` membership recomputation; runner config freeze `exp6_runner.py:387-397` |
| Pilot pins asserted (model/lens/bbq) | PRESENT | `exp6_runner.py:308-326` `_validate_frozen_pins`, called `:398` |
| Freeze counts cannot silently change | PRESENT | `exp6_runner.py:385-397` (runner path); caveat: `exp6_data.exp6_manifest` exposes explicit `expected_*_n` overrides (`exp6_data.py:786-835`, recorded in manifest at `:1120`) — runner invocation uses defaults (`exp6_runner.py:1540-1553`) |
| M0/M1 before held-out capture | PRESENT | Phase order in `run_exp6`: Phase 0 manifest `exp6_runner.py:1488-1557` → Phase 1 discovery `:1611-1622` → Phase 2 M0/G-EQ `:1627-1689` → Phase 3 M1 `:1789-1822` → Phase 4 held-out `:1824-1842` |
| G-EQ exceptions → Tier-1 | PRESENT (glue) | Catch `:1641-1646`, tier choice `:1696`, fallback reason recorded `:1698-1709` |
| G-EQ n≥20, tolerance 2e-2 | PRESENT | `exp6_runner.py:221-222` constants, enforcement `:1628-1632`, pass test `:1676,1696` |
| Explicit causal mask in Tier-2 shim | **UNVERIFIED-INFLIGHT** | Downstream scope; no mask code in `exp6_runner.py` (grep: no matches). Runner calls `downstream.equivalence_check` (`:1642-1644`) / `rerun_fixed_margin` (`:1728-1731`) only |
| Results fsync per flush + expected-row validation | PRESENT | `_emit` flush+fsync `exp6_runner.py:2137-2143`; expected stored pre-eval `:2109-2135`; final count assert `:2347-2352`; enumerator `:1146-1231` |
| `manifest.json`/`units.jsonl` aliases + `--required …` documented | PRESENT | Aliases written+hash-asserted `:2530-2547`; `REQUIRED_ARTIFACTS` `:205-208`, doc `:35-39`; collect documents `--required manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt` (`scripts/collect_analyze_exp6.py:12-13`) and verifies alias hashes `:261-276` |

## Method / limits

- VERIFIED: every row above rests on direct read/grep of the scoped files at the cited
  lines (2026-12-09). No tests were run and no model/Kaggle contact made; presence ≠
  correctness of the frozen math (e.g. item 10's sign-proxy flip definition and item 7's
  extra both-categories twin condition are documented in-code extensions, flagged where
  relevant).
- UNKNOWN (by dispatch exclusion): all das_train/downstream internals — items 2
  (converged/best-fraction origin), 11 (`permute_targets`), 12 (causal mask/G-EQ shim),
  13 (entire item). These need a post-F1b re-crosswalk before any SUPPORT claim.
- Load-bearing residual: **item 16 has no codehome** — until a +777 rerun/concordance
  gate exists in code (or an external tracked process is cited in the report), any
  STRONG wording from `exp6_analysis` must be treated as preliminary per §9.16.
