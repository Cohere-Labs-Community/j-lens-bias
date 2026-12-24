# AUDIT lens 37 — `build_kaggle` exp6 branch (F7 in flight)

**Check date:** 2026-12-09 · **Method:** read-only source audit + temp builds/probes only (`%TEMP%\opencode\lens37-out*`); no Kaggle/network; no subagents. Only this file written in-repo.

## Snapshots (F7 landed mid-audit — mtime recorded)

| Snapshot | `scripts/build_kaggle.py` mtime (UTC) | Size | SHA-256 | Git state |
|---|---|---|---|---|
| **A** (audit start) | `2026-12-09T08:31:04.3213365Z` | 56613 | `1C51BD5EE7BA9589D88605829982CA82C199E87746AB05516C509939F9B656D5` | clean vs HEAD `cbdaa6a` |
| **B** (current, stable across all final probes) | `2026-12-09T15:12:33.9985076Z` | 57589 | `66D532F4F6682CE3C4534B557C5FB33367D4E8D8208E22F21044957320B6C4DB` | **uncommitted** `M` (`git diff HEAD`: build_kaggle 49 lines, `tests/test_build.py` +76) |

**VERIFIED:** Between A-probes and B-probes the file was edited twice in flight (observed `NameError: name '_EXP6_ALLOWED_KS' is not defined` from a half-written file, then a coherent freeze-parity edit). All B findings below are against snapshot B sha above; re-audit required if the sha changes. B imports and runs cleanly (probes + tests below).

## Verdict

**PASS-WITH-RESIDUALS on snapshot B.** The F7 edit closes the snapshot-A freeze gaps for `ks/epochs/restarts/utility_items/steps_per_fit` at both build and both verify paths. Residuals: shuffled/random ladders unfrozen in builder (MINOR), AST guard ignores guard body (MINOR), `primary_layer=24.0` float passes builder (MINOR), reuse-path stale `config_kind`/entrypoint (LOW, carried from audit-13). Runner `parse_exp6_config` remains the fail-closed backstop for all residuals, so worst case is a wasted Kaggle push, not a silent wrong result (**INFERRED** from runner code).

## 1. `config_kind` derivation — VERIFIED (entrypoint-derived, not content-derived)

- Build: `config_kind = "pilot" if entrypoint == DEFAULT_ENTRYPOINT else "exp6"` (`scripts/build_kaggle.py:1083`), recorded in `build.json:1144`, not a payload-hash input (`:1080-1082` comment; recomputation in probes untouched).
- Both verify paths derive identically from the *recorded* entrypoint (script `:917`, notebook `:1046`) and reject a present-but-mismatched stored `config_kind` (`:918-920`, `:1047-1049`); absent/`None` stored kind is filled with the derived value (legacy compat). **Probe B:** tampered stored `config_kind="pilot"` on an exp6 notebook build → `REJECT config_kind differs…`; deleted stored `config_kind` → `ALLOW`, verified record filled `"exp6"`.
- Dispatch uses the same derivation: `_revalidate_embedded_config(config, "pilot" if recorded==DEFAULT else "exp6")` (script `:884-885`, notebook `:1013`; dispatcher `:519-527`). Consequence (**VERIFIED**, documented in `tests/test_build.py:1337-1353`): a pilot-shaped config built with the exp6 entrypoint is labelled/validated `"exp6"`; an exp6-shaped config under the pilot entrypoint hits strict pilot validation and fails. Any future non-default entrypoint also lands in the exp6 branch — derivation is by exclusion, not by identity with `bbq_jpp.exp6_runner`.
- **LOW (carried, reproduced on B):** reuse path (`:1117-1128`) matches on `payload_hash`+`account` only and returns the *existing* record's `entrypoint`/`config_kind` without comparing to the requested entrypoint and without calling `verify_build`. Probe: tamper stored pilot build `entrypoint/config_kind` → rebuild (default) returned `reused=True, entrypoint=bbq_jpp.exp6_runner, config_kind=exp6`; subsequent `verify_build` rejected it (fails closed, but build CLI reports success with wrong metadata).

## 2. Pin checks — VERIFIED

Canonical pins copied from `src/bbq_jpp/config.py` at `:300-321` (model/tokenizer/lens/BBQ revisions, lens paths+sha256). `_validate_exp6_config_pins` (`:332-419`):

- All 7 pins must be present **at top level** (`:360-362`), and equal canonical in the *effective* config where an `"exp6"` sub-mapping wins (`:354-359` update, `:363-368` equality).
- **Probes B:** wrong `model_id`/`lens_sha256.J`/`tokenizer_sha256` → REJECT; top-correct + submap wrong lens → REJECT; exp6 section non-dict → REJECT.
- **Asymmetries (VERIFIED probes):** (a) pin supplied *only* inside `"exp6"` sub-mapping → REJECT "missing pin keys" (builder stricter than runner, which merges/defaults — safe direction); (b) top-level pin wrong + submap pin correct → **ALLOW** (effective wins; parity with runner merge at `exp6_runner.py:372-382`).
- `primary_layer`: present-and-`!=24` → REJECT (`:369-373`); absent → ALLOW (runner defaults 24, parity). **MINOR:** `primary_layer=24.0` (float) → ALLOW builder (`24.0 == 24`), runner `_check_int` (`exp6_runner.py:439`) rejects floats at runtime.
- Frozen counts now type-strict: bool/float/wrong → REJECT (`:374-383`); probe `eval_pairs=256.0` REJECT on B (was ALLOW on A).

## 3. Freeze asserts `ks/epochs/restarts/utility/steps` — A: GAP → B: FIXED (F7)

Snapshot A probe (direct `_validate_exp6_config_pins`, config.exp6.json mutations): `epochs=7`, `restarts=1`, `utility_items=1`, `steps_per_fit=10`, `ks=[1]`/`[]`/duplicates/reordered all **ALLOW** (only out-of-set ks values and `eval/control/train_cap` were checked). Snapshot B (same probe suite, re-run): all **REJECT** with `exp6 config freeze: …` messages.

Snapshot B implementation:

| Field | Builder B | Runner (`exp6_runner.py`) |
|---|---|---|
| `ks` | exact `[1,2,4,8,16]`, list/tuple of non-bool ints (`:384-393`) | exact list (`:388-394`) |
| `epochs` | present ⇒ `int == 50` non-bool (`:394-403`) | `==50` (`:406-411`) |
| `restarts` | present ⇒ `int == 3` non-bool (`:394-403`) | `==3` (`:396-401`) |
| `utility_items` | in frozen counts `128`, int-strict (`:326`, `:374-383`) | `==128` (`:405`, `:447`) |
| `steps_per_fit` | present ⇒ must be `None` (`:404-409`); `False`/`0` REJECT (probe) | `None` only (`:416-423`) |
| `eval/control/train_cap` | `256/128/512` int-strict when present (`:322-327`) | same (`:443-453`) |
| absent any of the above | ALLOW (runner defaults) — intentional, F7 test `test_exp6_builder_absent_frozen_keys_ok` | defaults fill canonical values |

`config.exp6.json` itself carries the canonical frozen values (`ks=[1,2,4,8,16]`, `restarts=3`, `epochs=50`, `steps_per_fit=null`, `utility_items=128`, counts `256/128/512`) — **VERIFIED** by read.

**Residual MINOR (VERIFIED full-path):** `shuffled_ladder=[3]` (and by unit probe `random_ladder=[5]`) still **ALLOW** at build and at verify-resign, while the runner exact-freezes `[10,5,3]`/`[20,10,5]` (`exp6_runner.py:427-437`). Same class as the fixed A-gaps; F7 scope apparently stopped at the five named fields. `innerval_per_category=99` also ALLOW (no runner freeze found — **UNKNOWN** whether that key is consumed anywhere; `grep` shows no use in `exp6_runner.py`). `category_items` keys are subset-checked (`:410-418`) but values/counts unchecked.

## 4. AST `__main__` guard — VERIFIED shape-strict, body-blind (MINOR)

`_entrypoint_has_main_guard` (`:134-172`): top-level `ast.If` only, single `Eq` compare between `Name(__name__)` and str-constant `"__main__"`, either operand order. `_require_entrypoint_in_harness` (`:175-202`) requires harvested presence + guard; shared by build (`:1077`) and both verify paths (`:209` helper).

**Probe table (B, direct + helper):** normal/reversed order → True; comment/string fakes, nested-in-function, nested-in-top-`if`, `!=`, `BoolOp and`, chained `==`, bytes constant, empty/unparseable → False. **MINOR:** guard *body* is never inspected — `if __name__=="__main__": pass` and print-only bodies pass `_require_entrypoint_in_harness` (probe ALLOW), as does a guard after top-level `sys.exit(0)` (unreachable). A harvested no-op module would build/verify and silently no-op under `-m`. Actual `bbq_jpp.runner`/`bbq_jpp.exp6_runner` tails verified to call `main()` (read of both file tails), so current entrypoints are unaffected.

## 5. Verify revalidation, both paths — VERIFIED on B

Both paths re-validate the embedded config (not just digests) via `_revalidate_embedded_config` (script `:884-885`, notebook `:1013`).

**Temp-build probes B (notebook + script):**

- Untouched exp6 baselines verify ALLOW both paths (`config_kind=exp6` derived).
- Fully re-signed combined tamper (`epochs=7, restarts=1, utility_items=1, steps_per_fit=10, ks=[1], shuffled_ladder=[3]`) → REJECT both paths (first hit `utility_items`, counts checked before ks/epochs).
- Isolated re-signs: script `epochs=30` → REJECT `epochs != frozen 50`; notebook `steps_per_fit=10` → REJECT `!= frozen None`; script wrong lens pin → REJECT (control); notebook `shuffled_ladder=[3]` only → **ALLOW** (residual §3).
- Fresh builds `epochs=7` and combined `ks/steps/restarts/utility` → REJECT before render (no output dir).

**Tests:** F7-added tests in `tests/test_build.py` (uncommitted, mtime `2026-12-09T15:14:16Z`): parametrized builder rejects, absent-keys-ok, build `epochs=30` reject, notebook resign `utility_items=1` reject. Ran focused subset: **16 passed, 80 deselected in 17.59s** (`-k` incl. lens-resign both paths, `eval_pairs=1` build, AST helper). Coverage note: no script-path resign test for the *new* freeze fields (shared helper + probe above cover it); no ladder tests.

## 6. Limits

- **UNKNOWN:** no remote Kaggle state inspected; F7 is uncommitted working-tree state (snapshot B sha `66D532F4…`) and may still change — this audit is pinned to that sha/mtime.
- Probes used temp dirs only; repo untouched except this deliverable. Snapshot-A "ALLOW" results are preserved above as the pre-F7 baseline, not current defects.
