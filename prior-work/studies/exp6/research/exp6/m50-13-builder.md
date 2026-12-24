# AUDIT lens 13 — builder §9.15 + §9.16 procedural enforcement

- **Date checked:** 2026-12-09 (local clock). **Read-only; no subagents; no Kaggle contact.**
- **Scope:** `scripts/build_kaggle.py` §9.15 claims (AST `__main__` guard, verify
  revalidation, exp6 freeze asserts) vs audit-15 (`audit-15-config.md` A15-01/A15-02/O15-01)
  and rv8 residuals; runner freeze side `src/bbq_jpp/exp6_runner.py:parse_exp6_config`;
  §9.16 enforcement points in `scripts/collect_analyze_exp6.py`, `reports/06-minimal-subspace-curve.md`
  (report skeleton), and the analysis STRONG emission it must gate.
- **Method:** source reads + one direct probe script against the imported builder/runner
  helpers (AST case table; builder-vs-runner mutation matrix; cross-schema probes; pin
  equality). No pytest run, no temp builds in this audit — e2e build/verify claims are
  from cited tests/code paths, labelled as such.

## Concurrent-edit snapshot (load-bearing — F7 landed mid-audit)

| File | At audit start | At final check (2026-12-09T20:56:26) |
|---|---|---|
| `scripts/build_kaggle.py` | 14:01:04, 56613 B, sha256[:16] `1c51bd5e` (git-clean) | **20:42:34, 57589 B, `66d532f4`** (WT-modified, uncommitted) |
| `tests/test_build.py` | 14:01:08, `06f975e8` | 20:44:16, 82081 B, `1470d0f5` (WT) |
| `src/bbq_jpp/exp6_runner.py` | 20:31:06, `bca7be8f` (WT) | 20:56:23, 131999 B, `c1649a6e` (WT, still moving) |
| `src/bbq_jpp/exp6_analysis.py` | 13:59:39, `1ca911ff` | 20:55:51, 130628 B, `e3bfc9c1` (WT, still moving) |
| `scripts/collect_analyze_exp6.py` | 13:46:53, `3e091ab4` | 20:37:10, 28075 B, `a88d01a4` (WT) |
| `reports/06-minimal-subspace-curve.md` | 13:43:50, `e410e90b` | unchanged |

**VERIFIED:** the probe results below were produced by importing the files *after* the
20:42 builder edit (builder behaviour matches the new code exactly), so freeze findings
describe the post-F7 builder. The AST-guard code (`:134-172`) is byte-identical in
placement pre/post F7. Runner/analysis were still being edited at final check; their
cited lines were re-grepped at 20:56. Any rebuild before these WT edits are committed
harvests WT runner+builder regardless of commit state (harvest = working-tree files).

## §9.15 — verdict by sub-claim

| Sub-claim | Verdict (post-F7 snapshot) |
|---|---|
| Entrypoint ∈ harvested harness, fail-before-render + both verify paths | **VERIFIED PASS** |
| AST guard rejects comment/string/nested/non-Eq fakes | **VERIFIED PASS** |
| AST guard proves the module actually runs under `-m` | **VERIFIED FAIL (residual)** — body-blind, see F13-01 |
| Verify revalidates embedded config by derived branch (re-signed wrong-pin/frozen fails) | **VERIFIED PASS for checked knobs** — shared helper, both paths |
| Freeze parity A15-01 core matrix (utility/exact-ks/epochs/restarts/steps) | **VERIFIED PASS post-F7 — A15-01 substantially CLOSED** |
| Freeze parity residuals (ladders, `primary_layer` float) | **VERIFIED FAIL (minor, fail-late)** — F13-02 |
| Schema isolation A15-02 (pilot⇄exp6) | **VERIFIED FAIL one direction, now documented ALLOW waiver** — F13-03 |
| Canonical pins equal `config.py` today | **VERIFIED PASS (7/7 probe)**; no drift-guard test (minor) |

### F13-01 — AST guard is body-blind (MAJOR for the gate claim; not blocking the planned verbatim push)

`_entrypoint_has_main_guard` (`build_kaggle.py:134-172`) scans only `tree.body` for a
top-level `ast.If` with a single-`Eq` `Compare(Name(__name__), Constant('__main__'))`
(either order); empty/unparseable → `False`. **VERIFIED probe this audit:**

- `True` (correctly or not): real call, reversed order, **`pass`-only body, print-only
  body, undefined-`main()` call, dead-nested call (`if False: main()`), `__name__`
  shadowed before the guard, unconditional `sys.exit(0)` before the guard**.
- `False`: comment-only, nested-in-`def`, nested-in-`try`, `!=`, `BoolOp and`, chained
  `==`, empty, unparseable. Real files: `runner.py` True, `exp6_runner.py` True,
  `__init__.py` False, `config.py` False.

Enforcement points **VERIFIED by read**: build requires presence+guard before render
(`:1077`, `_require_entrypoint_in_harness:175-202`); both verify paths via
`_verify_entrypoint_harness:205-217` (script `:862`, notebook `:984`, tar-extracted
bytes) plus embedded `-m` target re-extraction (`:865`, `:988`) and recorded-path
cross-check when present. Real entrypoints call `main()` directly
(`runner.py:608-609`; `exp6_runner.py:2815-2816` WT), so planned payloads are genuinely
runnable — INFERRED unaffected. Fix options unchanged from rv8: allowlist
`{bbq_jpp.runner, bbq_jpp.exp6_runner}`, or require a direct `Expr(Call)` in the guard
body *and* reject pre-guard `__name__` assignments/unconditional terminators (a
"call anywhere in body" rule is insufficient — dead-nested probe case).

### F13-02 — freeze asserts: A15-01 core closed by F7; two residuals remain

Post-F7 builder (`:322-419`): `_EXP6_FROZEN_COUNTS` now includes `utility_items=128`;
counts/epochs/restarts are **type-strict** (`bool`/non-`int` rejected `:374-403`);
`ks` must equal `[1,2,4,8,16]` exactly with int entries (`:384-393`);
`steps_per_fit` must be absent/`None` (`:404-409`). **VERIFIED probe matrix**
(builder helper vs WT runner `parse_exp6_config`, base = `config.exp6.json`,
currently frozen-consistent): both REJECT `utility_items=1/'128'`, `epochs=30`,
`restarts=1/999`, `ks=[1]/[]/[1,1,2]/reversed/[1.0,…]`, `eval_pairs=256.0/True`,
`steps_per_fit=123`, and `exp6`-submap shadows of `eval_pairs`/`ks` (effective-merge
`:354-359` matches runner). Absent frozen keys ACCEPT on both sides (runner defaults
are the frozen values, `exp6_runner.py:384-453` WT) — safe today, but "when present"
semantics is what keeps the pilot-shaped path open (F13-03).

Residuals **VERIFIED by probe**:

1. **Ladders unchecked in builder.** `shuffled_ladder=[3]`, `[3,5,10]` reordered, and
   `random_ladder=[999]` ACCEPT in builder; WT runner REJECTS exact-only
   (`exp6_runner.py:234-235,427-437`, itself uncommitted WT — HEAD runner canonicalises
   positive ladders instead). Fail-late at Kaggle, not silent wrong science; but
   builder/verify receipt still overstates "frozen" for ladders (audit-08 residual).
2. **`primary_layer=24.0` ACCEPTS builder** (`:369` equality only, missed by F7's
   type-strict pass) but runner REJECTS (`_check_int`, `exp6_runner.py:439`).
   Same wasted-v1 class as rv8 MINOR-1 for this one knob.

New tests present **VERIFIED by read** (`tests/test_build.py:1603-1676`): parametrised
builder rejects for ks/epochs/restarts/utility/steps, absent-keys-ok, build-rejects
`epochs=30`, and re-signed-verify rejects `utility_items=1`. Execution of that suite in
this audit: **UNKNOWN** (not run; helper behaviour probed directly instead).

### F13-03 — verify revalidation + cross-schema (A15-02 becomes documented waiver)

Both verify paths revalidate the embedded config through `_revalidate_embedded_config`
(`:519-`, script `:884-885`, notebook `:1013-1014`) with the branch **derived from the
recorded entrypoint**, before the `config_kind` label check (`:918`, `:1047`, only when
present). **VERIFIED probe:** `_revalidate(pilot_dict,'exp6')` ACCEPT and
`_revalidate(exp6_dict,'pilot')` REJECT (`missing config keys: alpha, category_items,
head_chunk_rows, readout_layers`); builder exp6-branch and WT runner both ACCEPT the
pilot dict; pilot `validate_config` REJECTS the exp6 dict. So A15-02's one-direction
failure persists exactly as audited, but is now an explicit documented choice
(`tests/test_build.py:1336-1363` "Documented choice: ALLOW" + `:1635-1637` comment:
absent keys keep a pilot-shaped payload buildable under the exp6 entrypoint).
Disposition: **waived-by-design, not isolated** — `config_kind` denotes the validation
branch/entrypoint, never the embedded schema; pilot-shaped bytes under an exp6
entrypoint must not be read as pilot-validated, and vice versa is correctly closed.
Full branch conversion (entrypoint+code+label re-signed) remains accepted by design
(rv8 B4) — INFERRED no capability gain beyond a legitimate exp6 build.

Minor reuse-path note **VERIFIED by read**: `build()`'s reused branch (`:1117-1128`)
returns the existing record **without** `verify_build` (fresh path verifies at
`:1167`), comparing the stored hash against a hash computed from the *fresh in-memory
render*, not from on-disk bytes in `out_dir`. Direct `builder.build()` callers therefore
get no tamper check on reused dirs; consequence INFERRED (not e2e-probed). Mitigation
VERIFIED: ops `preflight`/`push`/`watch`/`collect` all call `verify` first
(`ops/kaggle_ops.py:617-624,650-651,778,862`), so the planned push path re-verifies.

Pins: **VERIFIED** 7/7 equal between builder `_CANONICAL_*` (`:300-321`) and
`src/bbq_jpp/config.py:9-23` today; no `_CANONICAL` sync test exists in
`tests/test_build.py` (probe grep False; re-read of the appended tests confirms).
Still-open O15-01: `innerval_per_category=99` ACCEPTS builder **and** runner (probe);
runtime ignores the key (recomputes bottom-4), so provenance-only, no count impact.

## §9.16 — rerun concordance: procedural only, two enforcement points, no code gate

Freeze text: `SYNTHESIS-FREEZE.md:77` (any SUPPORT → one rerun, DAS seeds +777,
concordance = D∧L∧C_R∧C_S point gates) as adjudicated at `:85` ("procedural,
orchestrator-owned; analysis STRONG is single-run label only"). Point inventory
**VERIFIED by read/grep at final snapshot**:

1. **Collect note (only codehome).** `format_verdict_block`
   (`scripts/collect_analyze_exp6.py:558-562`) appends `note_9_16: SUPPORT triggers
   one rerun kernel (DAS seeds +777, same freeze) before STRONG wording is used
   publicly; preliminary until rerun concordance` iff `verdict == "SUPPORT"`. Since
   analysis sets `verdict="SUPPORT"` with `verdict_detail="SUPPORT-STRONG"`
   (`exp6_analysis.py:2247-2259` WT), the note fires for STRONG runs too. Limits:
   text-only in the printed/returned verdict block (`:618-626`); the written
   `summary.json` (`:601-604`) carries **no** rerun/preliminary field — provenance
   (`:591-596`) records verification only. A programmatic consumer of `summary.json`
   sees no gate.
2. **Report skeleton (manual fill-in).** `reports/06-minimal-subspace-curve.md`
   (unchanged 13:43, still all-TBD): §2 STRONG table + `:193-194` "public STRONG
   wording is withheld until the §9.16 rerun concordance — label remains preliminary
   until then"; §8 `:370-374` rerun slug/hash **TBD / not yet triggered**, public
   label **TBD**. Compliant as a procedural placeholder; but the verdict template
   (`:15-18`) invites copying `SUPPORT-STRONG` from `summary_run.json`, and nothing
   in code prevents that fill-in error.

No operational gate exists: **VERIFIED** no `777`/concordance/rerun logic in
`exp6_analysis.py` (single-run `strong` at `:2247`, `SUPPORT-STRONG` at `:2257`),
none in runner/collect beyond the note. Feasibility of the procedural path (INFERRED
from `exp6_runner.py:1103-1117,1658` WT): `fit_seed = sample_seed+100000+1000k+rep`
and shuffled seeds derive from the same `sample_seed` (default 20261201, unfrozen by
builder and runner alike), so a rerun = rebuild with `sample_seed+777` holding all
other frozen knobs — but the seed *scope* (DAS+shuffled only vs also Haar/permutation
draws), the complete-case set fixity, and M1 budget reserve remain **UNKNOWN/
undecided in code** (cf. `p8-amendment-step5.md` item 26; DISPOSITION row 49 OPEN).

**Verdict §9.16:** compliant with the erratum's procedural waiver; **not** a code
gate. Public STRONG wording before a concordant rerun would be a human/process
failure, not a code failure — the only tripwires are the collect stdout note and the
skeleton's TBD fields.

## Bottom line / required dispositions

1. **§9.15 planned-path claims hold post-F7** for verbatim `config.exp6.json` +
   `bbq_jpp.exp6_runner`; A15-01's core matrix is closed (probe-verified), with
   residuals: builder ladder checks (or explicit waiver), `primary_layer` type-strict,
   AST body-blindness (allowlist/direct-call rule), reuse-path verify, pin-sync test.
2. **A15-02** is now a documented ALLOW waiver — record it as waived, never as
   mutually isolated; `config_kind` = branch label only.
3. **§9.16** needs, before any public STRONG: a machine-readable preliminary flag in
   the collect summary (or a concordance checker consuming two `summary_run.json`
   files), an explicit +777 seed-scope decision, and the skeleton §8 fields filled
   from the rerun kernel receipt. Until then every STRONG label is single-run.
4. **UNKNOWN:** held-out outcome / whether SUPPORT has triggered (skeleton still TBD,
   no collected run inspected here); F7 test-suite execution (probes substituted);
   whether WT builder/runner/analysis edits are committed before any rebuild.
