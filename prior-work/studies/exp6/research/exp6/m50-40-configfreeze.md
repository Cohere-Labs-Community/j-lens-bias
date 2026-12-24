# AUDIT 40 (m50-40) — Config freeze enforcement across layers

- **Check date:** 2026-12-09 (local times below)
- **Scope:** three enforcement layers for the frozen Exp-6 knobs — (B) builder exp6 branch `_validate_exp6_config_pins` (`scripts/build_kaggle.py:322-419`, invoked by `load_config` `:552`, `build` `:1068`, and both verify paths via `_revalidate_embedded_config` `:506`); (R) runner `parse_exp6_config` after F6 (`src/bbq_jpp/exp6_runner.py:351-458`, constants `:231-235`, count constants imported from `src/bbq_jpp/exp6_data.py:74-77`); (P) pilot `validate_config` (`src/bbq_jpp/config.py:49-77`).
- **Method:** read-only source inspection + direct pure-function probes (temp script `m40-probe.py`, mutations of verbatim `config.exp6.json` / pilot `DEFAULT_CONFIG`). No Kaggle contact, no source edits, no subagents. Labels: VERIFIED = observed in cited code/probe output; INFERRED = consequence; UNKNOWN = not established.
- **Concurrency note (VERIFIED):** the working tree changed during this audit — the builder F6 edits landed at 20:42:33 while probing (first probe pass showed the old subset-`ks`/3-count builder; superseded and discarded). All results below are the **rerun probe on the snapshot hashed in the mtime table**. `scripts/build_kaggle.py` and `src/bbq_jpp/exp6_runner.py` are uncommitted modifications (`git status: M`); everything else listed is clean.

## Snapshot (mtimes, local)

| File | mtime | size | sha256[:12] |
|---|---|---|---|
| `scripts/build_kaggle.py` | 2026-12-09 20:42:33 | 57589 | `66D532F4F668` |
| `src/bbq_jpp/exp6_runner.py` | 2026-12-09 20:39:13 | 131947 | `3103FA7808DF` |
| `src/bbq_jpp/exp6_data.py` | 2026-12-09 20:36:36 | 57743 | `268CB6C88C1E` |
| `src/bbq_jpp/config.py` | 2026-12-02 00:55:29 | 3538 | `CB34EE37AB1D` |
| `config.exp6.json` | 2026-12-09 13:42:45 | 1102 | `24E60B2969F4` |
| `config.example.json` | 2026-12-02 00:55:06 | 1168 | `98EF44386A01` |
| `tests/test_exp6_runner.py` | 2026-12-09 20:32:22 | 51775 | `F0249013AB2C` |
| `tests/test_build.py` | 2026-12-09 20:44:16 | 82081 | `1470D0F59BFF` |
| `tests/test_config.py` | 2026-12-02 00:55:41 | 1220 | `DA86BA02AA97` |

## Matrix — layer × knob (enforced-or-not)

Legend: **●** exact-value enforced (present-wrong rejected; absent handled as noted) · **◐** partial · **○** not enforced · **—** layer rejects the exp6 schema wholesale for unrelated reasons (not knob enforcement).
Common absent-key semantics: "if-present" = absent key accepted by that layer and filled with the frozen runner default at Kaggle (R `:381-437` defaults); values are therefore still frozen end-to-end (G).

| Knob (frozen value) | B: builder exp6 | R: runner parse (post-F6) | P: pilot validate_config |
|---|---|---|---|
| `eval_pairs=256` | ● if-present, type-strict (`:374-383`) | ● post-fill (`:403,443-453` vs `FROZEN_EVAL_N`) | ○ ignored (probe: pilot+`eval_pairs=1` ACCEPT); exp6 cfg — (missing pilot keys) |
| `control_pairs=128` | ● if-present, type-strict | ● post-fill (`FROZEN_CONTROL_N`) | ○ / — |
| `train_pairs_cap=512` | ● if-present, type-strict | ● post-fill (`FROZEN_TRAIN_N`) | ○ / — |
| `utility_items=128` | ● if-present, type-strict (`:326` — added by F6 builder edit) | ● post-fill (`FROZEN_UTILITY_N`) | ○ / — |
| `ks=[1,2,4,8,16]` exact | ● if-present exact list, type-strict entries (`:384-393`; subset/dupe/reorder/empty/superset/float all REJECT in probe) | ● exact (`:388-394`; same mutations REJECT) | ○ / — |
| `epochs=50` | ● if-present (`:394-403`) | ● (`:406-411`; 30 rejected as initial value) | ○ / — |
| `restarts=3` | ● if-present (`:394-403`) | ● (`:396-401`) | ○ / — |
| `steps_per_fit=null` | ● if-present must be `None` (`:404-409`) | ● `None` only (`:416-423`) | ○ / — |
| `shuffled_ladder=[10,5,3]` | **○ not checked** (probe: `[3,10,5]` ACCEPT) | ● exact (`:427-437`) | ○ / — |
| `random_ladder=[20,10,5]` | **○ not checked** (probe: `[20,10]` ACCEPT) | ● exact | ○ / — |
| pins: `model_id`, `model_revision` | ● value + top-level presence required (`:360-368`) | ● value post-fill (`_validate_frozen_pins :330-348`); absent ACCEPT (filled canonical) | ● values only (`config.py:58-59`) |
| pins: `tokenizer_sha256`, `lens_repo_revision`, `bbq_revision` | ● value + presence (`:360-368`) | ● value post-fill; absent ACCEPT (filled) | ○ values unchecked (probe: wrong/absent tokenizer, wrong lens_repo/bbq all ACCEPT); lens_repo/bbq presence-only (`:51-57`) |
| pins: `lens_paths`, `lens_sha256` values | ● exact dicts (`:313-321,363-368`) | ● exact post-fill | ◐ keys exactly `{J,JPP}` + relative-POSIX path shape only (`:71-76`); values unchecked (probe ACCEPT wrong-but-relative) |
| `primary_layer=24` | ◐ if-present value (`:369-373`); **float `24.0` ACCEPT** (no type check) | ● type-strict + pin (`:439`, `_validate_frozen_pins`; `24.0`→TypeError) | ● value (`:60-61`; `24.0==24` would also pass — unprobed, INFERRED) |

Probe anchors (rerun, VERIFIED): verbatim `config.exp6.json` ACCEPT at B and R; every ● cell above rejected its mutation at that layer; the only B-ACCEPT mutations were absent keys (safe defaults), bad ladders, and `primary_layer=24.0`; the only R-ACCEPT mutations were absent keys.

## Findings

- **F-1 (MINOR, late-fail): builder exp6 branch does not enforce either ladder.** `_validate_exp6_config_pins` (`:332-419`) contains no `shuffled_ladder`/`random_ladder` check (grep: no `ladder` in `scripts/build_kaggle.py`), while the runner post-F6 requires exact `[10,5,3]`/`[20,10,5]` (`exp6_runner.py:234-235,427-437`). A build/verify-valid payload with a mutated ladder therefore fails only at Kaggle startup. No silent wrong science (runner backstops), but the builder/verify receipt overstates "frozen". Fix: mirror the runner's exact-list checks in `_validate_exp6_config_pins` (shared by build `:1068` and both verify paths `:506`), plus a re-signed-payload verify test. Note the pre-existing internal M1 ladder *selection* in `project_plan` (`exp6_runner.py:832+`) is a designed runtime decision below the config layer, not this gap (G).
- **F-2 (MINOR, late-fail): builder `primary_layer` is value-only.** `24.0` passes builder (`:369`, `!=` only) but raises `TypeError` in the runner (`_check_int :439`). Same class as F-1; fix is a type-strict check alongside the other F6 type-strict counts (`:375-378` pattern). All other builder checks are now type-strict (probe: `eval_pairs=256.0`, `ks` float entries REJECT at B).
- **F-3 (pilot layer, by-design weakness — mitigated outside `validate_config`):** `validate_config` alone does not compare `tokenizer_sha256`/`lens_repo_revision`/`bbq_revision` values nor lens path/sha values (probe ACCEPTs all; `config.py:49-77`). The builder's pilot lane compensates at verify via `_check_pilot_pin_equality` (`build_kaggle.py:472-489` region, probe REJECT) and the replicated fallback, but `config.load_config` (`config.py:80-83`) returns `validate_config` output directly — pilot pin values are unenforced on that path (VERIFIED by probe on `validate_config`; downstream use INFERRED, out of briefed scope).
- **F-4 (asymmetry, safe direction):** builder requires all 7 pins present **top-level** (`:360-362`, `exp6`-submapping-only pin INFERRED rejected) whereas the runner default-fills absent pins from canonical `DEFAULT_CONFIG` (probe ACCEPT). Stricter-at-build only; no freeze weakening. Absent counts/`ks`/`epochs`/`restarts`/steps/ladders are accepted at both B and R and filled with the frozen defaults — enforced end-to-end (G), verified by probe ACCEPT-with-defaults.
- **Out-of-matrix note:** `innerval_per_category` in `config.exp6.json:21` is enforced by **neither** B nor R (no occurrence in `exp6_runner.py`/`build_kaggle.py`; execution hardcodes bottom-4 in `exp6_data.innerval_templates`). Config-provenance wart only (carries over audit-15 O15-01), no execution-count impact.

## Bottom line

Post-F6, the runner enforces every briefed knob exactly (counts 256/128/512/128, exact `ks`, `epochs=50`, `restarts=3`, `steps_per_fit=null`, both ladders, all pins + layer 24 — type-strict, fail-closed). The builder exp6 branch now matches on counts (incl. `utility_items`), exact `ks`, `epochs`/`restarts`, steps-null, and pin values/presence, with two residual late-fail gaps: **ladders unchecked (F-1)** and **`primary_layer` float accepted (F-2)** — both backstopped at Kaggle by the runner. Pilot `validate_config` enforces none of the exp6 knobs and only a subset of pin values; it rejects the exp6 schema wholesale (missing pilot keys), which is isolation, not enforcement.
