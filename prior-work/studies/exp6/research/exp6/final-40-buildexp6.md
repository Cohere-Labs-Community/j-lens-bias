# FINAL AUDIT lens 40 — `build_kaggle` exp6 branch (current tree)

**Check date:** 2026-12-12 · **Method:** read-only source audit + temp-dir probes only (`%TEMP%\opencode\lens40-out*`, `%TEMP%\opencode\lens40_probe*.py`); no Kaggle/network; no subagents. Only this file written in-repo.

## Snapshot pinned

| Item | Value |
|---|---|
| HEAD | `6d5eb44 docs(exp6): run10 analysis + kernel evidence archives` |
| `scripts/build_kaggle.py` | 57702 bytes, mtime `2026-12-10T12:41:14.8134251Z`, SHA-256 `04A8F8F6BAB9DCEA5BA50B7C8B68161980F7D1B703B856D90C94A80106C588D3`; clean vs HEAD |
| Supersedes | lens-37 snapshot B (`66D532F4…`, epochs 50/restarts 3/train 512 era, `m50-37-buildexp6.md`) — v1.5 §13 values (epochs 25, restarts 2, train cap 192) are now in builder, runner, and `config.exp6.json` alike |

## Verdict

**PASS-WITH-RESIDUALS.** `config_kind` derivation, pin/freeze asserts (including the v1.5 values), and embedded-config revalidation at both verify paths work as claimed and are probe-verified. Three residuals carry over from lens 37, all confirmed live on this snapshot:

1. **MINOR — ladders gap:** `shuffled_ladder`/`random_ladder` are not frozen in the builder at all (build and both verify paths ALLOW `[3]`/`[5]`, reordered, subset, duplicated), although the runner exact-freezes `[10,5,3]`/`[20,10,5]`. The builder test header claims "same exact contract as `exp6_runner.parse_exp6_config`" (`tests/test_build.py:1603-1609`) — inaccurate for ladders.
2. **MINOR — AST guard body-blindness:** `_entrypoint_has_main_guard` accepts `pass`/print-only/`raise SystemExit` bodies, a guard made unreachable by a preceding top-level `sys.exit(0)`, and a guard whose `main()` sits only in the `else:` branch.
3. **MINOR — `primary_layer=24.0` passes** builder and both verify paths (float equality), rejected only at runner runtime.

Worst case for (1)–(3) is a wasted Kaggle push, not a silent wrong result: the runner's `parse_exp6_config` runs before model loading (`src/bbq_jpp/exp6_runner.py:3639-3640`) and rejects all three fail-closed (**VERIFIED** by probe, §3/§4).

## 1. `config_kind` derivation — VERIFIED

- Build derives it from the entrypoint only: `"pilot" if entrypoint == DEFAULT_ENTRYPOINT else "exp6"` (`scripts/build_kaggle.py:1085`), recorded in `build.json` (`:1146`); explicitly **not** a payload-hash input (`:1082-1084`; `compute_payload_hash:745-759` adds only the non-default entrypoint string, preserving the pilot slug).
- Both verify paths derive identically from the *recorded* entrypoint (script `:919-925`, notebook `:1048-1054`) and reject a present-but-mismatched stored kind. **Probe (both paths):** tampered stored `config_kind="pilot"` on an exp6 build → `REJECT config_kind differs from build record entrypoint`; deleted stored kind → `ALLOW`, verified record filled `"exp6"` (legacy compat, by design).
- The same derivation dispatches revalidation: `_revalidate_embedded_config(config, "pilot" if recorded==DEFAULT else "exp6")` (script `:886-887`, notebook `:1015-1016`; dispatcher `:521-529`, unknown kind → `BuildError`). **Probe:** exp6-shaped config under `kind="pilot"` → `REJECT missing config keys…`; under `"exp6"` → ALLOW; under `"other"` → REJECT.
- Consequence (**VERIFIED** by code + `tests/test_build.py:1337-1353`): any non-default entrypoint lands in the exp6 branch by exclusion, not by identity with `bbq_jpp.exp6_runner`. A pilot-shaped config built with the exp6 entrypoint is labelled/validated `"exp6"` (documented in the test).
- **LOW (carried from lens 37, code-verified on this snapshot):** the reuse path (`:1119-1130`) matches on `payload_hash`+`account` only and returns the existing record's `entrypoint`/`config_kind` without comparing to the requested entrypoint and without calling `verify_build`. Probe3 on this snapshot: a pilot build dir with stored entrypoint/kind tampered to exp6 → `verify_build` REJECTs it (`entrypoint_harness_path differs…`), so it fails closed at verify, but a `build()` reuse call would report success carrying the stale metadata (**INFERRED** from `:1119-1130` read; direct reuse-return probe was lost to a harness pty timeout/restart, not re-run).

## 2. Pin asserts — VERIFIED

Canonical pins copied from `src/bbq_jpp/config.py` at `:300-321`; `_validate_exp6_config_pins` (`:333-421`):

- All 7 pins must be present **at top level** (`:362-364`) and equal canonical in the *effective* config where an `"exp6"` sub-mapping wins (`:356-361` merge, `:365-370` equality). Runner parity: merge at `exp6_runner.py:420-430`, pins at `:378-396`.
- **Probes (direct helper):** wrong `model_id`/`lens_sha256.J` → REJECT (also full-path resigns, §5); pin supplied *only* inside the `"exp6"` sub-mapping → REJECT "missing pin keys" (builder stricter than runner — safe direction); top-level pin wrong + sub-mapping pin correct → **ALLOW** (effective wins, parity with runner merge); `revision` alias alone → REJECT missing `model_revision` (runner accepts the alias at `exp6_runner.py:426-427`; builder stricter, safe direction); non-dict `"exp6"` section → REJECT (`:359-360`).
- `primary_layer`: present-and-`!=24` → REJECT (`:371-375`); absent → ALLOW (runner defaults 24 via `_check_int(config.get(...,24))`, `exp6_runner.py:487`). **MINOR:** `24.0` → ALLOW builder and both verify resigns (`24.0 == 24`; no bool/int type guard here, unlike the count checks), runner `_check_int` rejects floats (`exp6_runner.py:333-336`, probe: `TypeError: primary_layer must be an int, got 24.0`). `primary_layer=True` → REJECT (only because `True != 24`).

## 3. Freeze asserts — VERIFIED except ladders

Builder (`:322-329`, `:376-411`) vs runner (`exp6_runner.py:253-263`, `:436-505`) vs `config.exp6.json:15-26` — all c
...[truncated 7374 chars]