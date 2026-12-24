# RV8 — F5c re-review vs rv4-f5b MAJORs: AST guard, verify revalidation, exp6 freeze asserts

Check date: 2026-12-09. Scope: current `scripts/build_kaggle.py` only —
AST `__main__` guard (`:134-202`), verify-time embedded-config revalidation
(`:331-506`, notebook `:992-993`, script `:863-864`), exp6 freeze asserts
(`:322-398`), and copied canonical pins (`:296-321`) diffed against
`src/bbq_jpp/config.py:9-23`. Ops-collect MAJOR-3 of `rv4-f5b-rereview.md` is
outside the briefed attacks and is not re-adjudicated (`UNKNOWN` here).
Method: read-only repo; probes in
`C:\Users\AstralK\AppData\Local\Temp\opencode\rv8-f5c-probe\`
(`probe.py`, `probe2.py`, `probe3.py`, builds under `...\work\`); temp builds
only; no Kaggle contact, no credential read, no subagents. Labels:
VERIFIED = observed in cited code/probe output this review; INFERRED =
consequence; UNKNOWN = not established offline.

## Verdict

CONDITIONAL PASS for the narrow planned path — verbatim `config.exp6.json` +
`bbq_jpp.exp6_runner` (probe legit builds verify: pilot notebook
`qj-ced1892aa3f0-s0`, pilot script `qj-e7405ba2c305-s0`, exp6 notebook
`qj-f40b238d6f08-s0`). Against rv4: **MAJOR-2's stated attacks are closed** —
a re-signed `config_kind` flip pilot→exp6 alone does not change the
validation branch (derived from the embedded/recorded entrypoint, not the
record label), and re-signed wrong-pin/`ks`-superset/`eval_pairs='256'`
configs are rejected at verify. **MAJOR-1 is narrowed, not closed**: the AST
check correctly rejects comment/string mentions and nested-only guards, but
it is body-blind — `if __name__ == "__main__": pass`, a print-only body, a
`__name__`-shadowed guard, and an early `sys.exit(0)` before the guard all
BUILD and VERIFY (notebook+script) and exit 0 silently under `-m`. The two
real runners are unaffected (direct `main()` calls, `runner.py:608-609`,
`exp6_runner.py:2573-2574`), so this is a gate-strength residual for future
stub/placeholder modules and tamper+resign, not a blocker for the planned
verbatim push. Pin constants are currently exact copies (7/7 EQUAL); the
copy is unguarded against future drift (MINOR-3).

## Verified passes

- **AST top-level `Eq` shape (rv4 MAJOR-1 literal class closed).**
  `_entrypoint_has_main_guard` (`:159-172`) scans only `tree.body` for a
  single-`Eq` `Compare` between `Name(__name__)` and `Constant('__main__')`
  (either order); unparseable/empty bytes return `False` fail-closed.
  VERIFIED (probe unit + `tests/test_build.py:1508-1522`): real call and
  reversed-order call → `True`; comment-only, string marker, `if False:
  print('__main__')` → `False`. Nested-only guards → `False` and REJECT
  end-to-end at build with no output dir written (probe fake-root
  `nestedguard` notebook+script: `BuildError: entrypoint module has no
  __main__ guard`, `out_exists=False`) — for nested-in-`def`, nested-in-`try`
  (top-level), and nested-in-`if True:` alike. Non-`Eq` forms (`!=`,
  chained `==`, `BoolOp and`, walrus) also fail closed (`False`); legit but
  exotic guard spellings are rejected, never falsely accepted.
- **Verify revalidates the embedded config by derived branch (rv4 MAJOR-2a
  closed).** Both verify paths call `_revalidate_embedded_config` on the
  embedded config bytes with the branch derived from the recorded
  entrypoint — notebook `:992-993`, script `:863-864` — *before* the
  `config_kind`-vs-derived check (`:1025-1028` / `:896-899`). Pilot branch =
  live `bbq_jpp.config.validate_config` when importable plus copied-pin
  equality (`:481-495`, `:452-468`), else the replicated fallback
  (`:401-449`); exp6 branch = `_validate_exp6_config_pins` (`:504-505`).
  VERIFIED probes (full re-sign: embedded+sibling config, all digests,
  payload hash, slug/title recomputed): pilot `alpha=9.0` +
  `readout_layers=[1]` + evil category counts → REJECT
  (`readout_layers must be 0..30`) in **both** notebook and script;
  exp6 `ks=[1,2,4,8,16,32]` → REJECT (`ks entry 32 not in frozen subset`),
  exp6 `eval_pairs='256'` → REJECT (`eval_pairs='256' != frozen 256`);
  existing tests add re-signed pilot `primary_layer=99`, pilot/exp6
  wrong `lens_sha256` (`tests/test_build.py:1544-1600`). `build()` also
  re-verifies before returning (`:1146`), so the builder cannot emit a
  payload its own verify would reject.
- **`config_kind` flip pilot→exp6 alone is not a bypass (briefed attack).**
  VERIFIED: (B1) legit pilot config with only `config_kind` flipped in
  `build.json` → REJECT (`config_kind differs from build record
  entrypoint`); (B2/B2s) flip **plus** pilot-only violations
  (alpha/readout/category counts, pins canonical) fully re-signed → REJECT
  by the *pilot* validator in notebook and script — proof the record label
  never selects the branch (the pilot error fires at `:992-993`, ahead of
  the label check at `:1025-1028`); (B3) flipping the record `entrypoint`
  to `bbq_jpp.exp6_runner` alone → REJECT (`embedded entrypoint differs`);
  (B5) deleting `config_kind` + evil pilot config re-signed → REJECT
  (pilot branch still applied); (B7) `config_kind='bogus'` → REJECT.
  (B6) deleting `config_kind` on a legit build → ACCEPT, with verify
  rewriting it to the derived `pilot` — hygiene only (MINOR-2).
- **Exp6 freeze asserts (builder, briefed attacks).** VERIFIED unit +
  end-to-end build (no output on reject) + re-signed verify:
  `ks` superset (`32`, `999`) REJECT; `ks` float `[1.0]`, bool `[True]`,
  and string forms REJECT (`:382-388` — bool excluded despite `True == 1`,
  float excluded despite `1.0 == 1`); `eval_pairs='256'` and `True` REJECT
  (`'256' != 256`); `primary_layer='24'` REJECT. The `exp6` sub-mapping is
  merged effective-first (`:350-355`), matching the runner's merge
  (`exp6_runner.py:350-355`): shadow string `eval_pairs` and shadow
  superset `ks` REJECT, and canonical-under-`exp6` over an evil top-level
  value ACCEPTS consistently on both sides (effective value is what's
  validated and what's executed). All 7 canonical pins must be present
  top-level and equal (`:356-364`); extra lens keys REJECT.
- **Pin constants copied correctly.** VERIFIED diff (probe imports both
  modules): `MODEL_ID`, `MODEL_REVISION`, `TOKENIZER_SHA256`,
  `LENS_REPO_REVISION`, `BBQ_REVISION`, `LENS_FILES`→`lens_paths`,
  `LENS_SHA256` — **7/7 EQUAL** between `src/bbq_jpp/config.py:9-23` and
  the `_CANONICAL_*` literals at `scripts/build_kaggle.py:300-312`
  (assembled into `_CANONICAL_EXP6_PINS` `:313-321`). No drift today.
- **Focused tests green.** This review: `python -m pytest
  tests/test_build.py -k "Entrypoint or Exp6Config or MainGuard or Rv4"`
  → **35 passed** (49 deselected) in 13.98 s.

## Findings

### MAJOR-1 (residual, narrowed): AST guard is body-blind — `pass`/print/shadow/early-exit guards build, verify, and exit 0

`_entrypoint_has_main_guard` (`:159-172`) returns `True` on the `If` test
alone; the body is never inspected, and nothing checks statements before
the guard. VERIFIED unit (`probe.py`/`probe2.py`): `pass`-only body,
print-only body, comment-then-`pass`, undefined-`main()` call, guard
preceded by `__name__ = "not_main"`, by `globals()["__name__"]="x"`, or by
unconditional `sys.exit(0)`/`raise SystemExit(0)`, and bodies whose only
call is dead-nested (`if False: main()`, `while False: main()`) all →
`guard=True`. VERIFIED end-to-end (fake-root temp builds, both kernels):
`passguard` ACCEPTS build+verify (slugs `qj-982c115a6a56-s0` /
`qj-009d629e65dc-s0`) and `python -m bbq_jpp.fake_runner` exits **0 with
empty stdout/stderr**; `shadowguard` ACCEPTS (`qj-07724a1d5d7e-s0` /
`qj-0505654c3cc4-s0`) and exits 0 (its `raise RuntimeError` body never
runs because the assignment shadows the test); `printguard` ACCEPTS and
prints `hi-noop`, exit 0. This is the same silent wasted-version-1 no-op
rv4 MAJOR-1 cited, now requiring a syntactic guard shell instead of a mere
mention. Severity: **MAJOR for the gate claim, not blocking for the planned
push** — (i) both real entrypoints call `main()` directly, so the verbatim
exp6/pilot payloads are genuinely runnable; (ii) reaching the hole needs
authoring a stub module in `src/bbq_jpp/` (harvested automatically) or
tamper+full-resign of the harness (hash-as-identity, no signature — the
class verify exists to catch for pins but not bodies). A naive fix
("require a `Call` somewhere in the body") is insufficient: dead-nested
calls pass (probe2). Fix: allowlist `{bbq_jpp.runner, bbq_jpp.exp6_runner}`
(the census is exactly these two), or require a *direct* `Expr(Call)`
statement in the guard body **and** reject top-level `__name__`
assignments / unconditional terminators before the guard.

### MINOR-1: exp6 freeze asserts are equality/subset-if-present — float counts, empty/shrunk ks, and utility_items defer to the Kaggle runner

VERIFIED (probe unit + e2e build/verify + `probe3.py` runner backstop):
`eval_pairs=256.0` and `primary_layer=24.0` ACCEPT builder+verify
(`256.0 == 256`, `:365-375` has no type check) but the runner rejects them
at Kaggle (`TypeError: must be an int`, `exp6_runner.py:263-266,369,383`) —
a wasted v1, fail-late. `ks=[]` ACCEPTS builder+verify (vacuous subset,
`:376-388`) but the runner rejects non-empty (`exp6_runner.py:362-364`).
Present-but-shrunk grids (`ks=[1,1,2]` → runner-deduped `[1,2]`) ACCEPT on
both sides: the assert is *subset*, not the frozen grid
`{1,2,4,8,16}` (absent `ks` is safe — runner defaults the full grid,
`:362`). `utility_items` is absent from `_EXP6_FROZEN_COUNTS`
(`:322-326`): builder ACCEPTS `999`/`'128'`, runner rejects
(`exp6_runner.py:387-397`, frozen 128; cf. freeze §9.12
`SYNTHESIS-FREEZE.md:73` "256/128/512/128") — builder/runner freeze sets
differ. `category_items` *values* remain unchecked at build (allowed keys
with `"evil-string"` value ACCEPTS e2e) and are inert at the runner
(`probe3` ACCEPT; `parse_exp6_config` never reads them, `:362-398`);
`restarts=999` ACCEPTS on both sides (positive-int only). None of these is
silent wrong science today — the runner backstops type/emptiness/
utility, and category values are unused — but the builder/verify receipt
overstates "frozen" for these knobs. Fix: type-strict int checks
(`type(x) is int`) for counts/`primary_layer`, require non-empty `ks`
(and decide subset-vs-exact-grid explicitly), add `utility_items: 128`
to `_EXP6_FROZEN_COUNTS`.

### MINOR-2: full branch conversion (entrypoint+code+label) is accepted by design; absent `config_kind` tolerated

VERIFIED (B4): a pilot notebook fully converted — embedded `-m` target
and payload-guard path switched to `exp6_runner`, record
`entrypoint`/`config_kind`/`entrypoint_harness_path` flipped, payload
hash (which for non-default entrypoints includes the entrypoint,
`:734-735`), slug/title/digests recomputed — with a pilot-only-violating
config (`alpha=9`, `readout_layers=[1]`, evil category counts; pins and
`primary_layer=24` canonical) → **ACCEPT** (`qj-6c2d187dded1-s0`,
`config_kind='exp6'`, `verified=True`). This is **not** a bypass of pilot
science: the payload genuinely runs `exp6_runner`, whose parser ignores
pilot `alpha`/`readout_layers`/category counts
(`exp6_runner.py:362-398`), and the builder itself permits the same
conversion legitimately (`load_config` branches on entrypoint,
`:517-552`) — resigning adds no capability beyond building an exp6
payload. The residual risk is purely interpretive (rv4 MINOR-3 stands):
`config_kind` is a validation-branch label, so pilot-shaped bytes under
an exp6 entrypoint must never be read as pilot-validated. Related
hygiene: a missing `config_kind` is tolerated and silently rewritten to
the derived value at verify (B6, `:897,1026` `is not None` guards).

### MINOR-3: canonical pins are hand-copied literals with no drift guard

VERIFIED: the constants are correct today (7/7 EQUAL, above), but they
are duplicated literals (`:296-312`, comment says "copied verbatim")
with no import-time comparison to `bbq_jpp.config` and no sync test
found (`grep _CANONICAL tests/test_build.py` → no matches). The copy
exists so verify stays standalone (`:298-299`), but if `config.py` pins
ever change, the exp6 branch and pilot `_check_pilot_pin_equality`
(`:461-467`) keep the stale values — rejecting legit new pins and
accepting old ones — while the importable pilot path uses live
`validate_config` for its subset (`:485-489`), splitting the two
authorities silently. Fix: a test importing both modules and asserting
the 7 equalities (cheap; turns drift into a red test instead of a
wrong Kaggle run).

## Bottom line

F5c closes rv4 MAJOR-2 for every briefed attack: config_kind flips are
inert (branch derives from entrypoint in both verify paths), re-signed
wrong-pin/`ks`-superset/`eval_pairs='256'` payloads are rejected at
verify, the exp6 builder freeze rejects superset/string forms before
render, and the copied pins match `config.py` exactly (7/7). MAJOR-1
survives in narrowed form: the AST guard proves a top-level
`__name__ == "__main__"` shell exists but not that anything runs —
`pass`/print/shadow/early-exit guards build and verify and no-op with
exit 0 (both kernels, VERIFIED). The planned verbatim exp6 push is
unaffected (real guards call `main()` directly; `config.exp6.json` has
the full int grid). Before trusting builder/verify as a *runnability*
gate for any future module, close the body-blindness (allowlist or
direct-call + no-shadow/terminator rule) and the MINOR freeze/pin-sync
items; ops-collect MAJOR-3 was out of scope here. No Kaggle contact was
made.
