# P10 — F5 review: entrypoint harness-presence fix

Check date: 2026-12-09. Scope: `git diff HEAD -- scripts/build_kaggle.py ops/kaggle_ops.py`,
`tests/test_build.py::TestEntrypointHarnessPresence` (lines 1105-1274), and the
MAJOR in `research/exp6/r3-r8-kaggle.md:108-125` (MAJOR-1: entrypoint never checked
against harvested harness). Method: read-only repo; independent probes in
`C:\Users\AstralK\AppData\Local\Temp\opencode\p10-f5-probe\` (`probe.py`, `probe2.py`,
builds under `...\work\`); focused tests executed by this reviewer; no Kaggle contact,
no subagents.

## Verdict

CONDITIONAL PASS for the planned push (`bbq_jpp.runner` / `bbq_jpp.exp6_runner`):
no BLOCKING finding. The missing-module defect in r3-MAJOR-1 is fixed in both
`build()` and both verify paths, for notebook and script, including a
fully re-signed script. One MAJOR residual remains against the *intent* behind
r3-MAJOR-1: the check is presence-only, so any harvested non-runnable module
(including `bbq_jpp.__init__` and `bbq_jpp.config`) builds, verifies, and would
no-op on Kaggle. That is compliant with the literal freeze text
(`SYNTHESIS-FREEZE.md:76`, §9.15: "assert entrypoint module ∈ harvested harness")
and is documented as deliberate in code/tests, but the parent must explicitly
waive it (or add a `__main__` requirement) before treating the typo class as closed.

Focused tests (this reviewer): `TestEntrypointHarnessPresence` +
`TestExp6EntrypointAndCollectRequired` — **18 passed in 14.91 s**.

## Verified

### Missing-module gate (the r3 MAJOR-1 fix itself)

- VERIFIED: `build()` calls `_require_entrypoint_in_harness` before rendering or
  writing anything (`scripts/build_kaggle.py:711-713`); both verify paths call
  `_verify_entrypoint_harness(record, recorded_entrypoint, files_map)` against the
  embedded/tar-checked harness map (notebook `:631-632`, script `:522-523`), and
  cross-check a present `entrypoint_harness_path` (`:139-149`).
- VERIFIED (probe + tests): `bbq_jpp.nope_missing`, `os`,
  `bbq_jpp.exp6_runner_missing` are rejected at build (both kernel types, no output
  dir created — `tests/test_build.py:1106-1117`) and at verify when `build.json`
  is tampered to a missing module (`:1165-1188`), including the strong case where
  embedded `-m` target, digests, slug, title and metadata are all re-signed to
  agree with the missing module — only the presence gate rejects
  (`:1190-1228`, independently re-checked by reading; probe reproduced the
  notebook/script tamper rejects).
- VERIFIED: tampering only `entrypoint_harness_path` to a wrong-but-present path
  is rejected (`:1230-1238`; probe `dflt-ehp-wrong-present` REJECT).
- VERIFIED: intended modules are present and recorded:
  `bbq_jpp.exp6_runner -> src/bbq_jpp/exp6_runner.py` (build + stored + verify,
  `:1133-1145`), default `-> src/bbq_jpp/runner.py` (`:1147-1163`); both have
  `__main__` guards (`src/bbq_jpp/exp6_runner.py:2285`, `src/bbq_jpp/runner.py:608`).

### Attack strings named in the brief

All VERIFIED by independent probe (`_entrypoint_source_rel` / `build` in temp):

| Candidate | Result |
| --- | --- |
| `bbq_jpp.exp6_runner.` (trailing dot), `.bbq_jpp.exp6_runner`, `bbq_jpp..exp6_runner`, `.`, `..` | REJECT `validate_entrypoint` (`:52`, `:99-105`); build leaves no output dir |
| Case: `BBQ_JPP.EXP6_RUNNER`, `bbq_jpp.Exp6_runner`, tampered `BBQ_JPP.RUNNER` | Validate OK (regex allows upper) but build/verify REJECT — exact dict membership, `src/BBQ_JPP/EXP6_RUNNER.py` not in harness map (probe) |
| Path traversal: `bbq_jpp/exp6_runner`, `bbq_jpp\exp6_runner`, `../bbq_jpp.exp6_runner`, `bbq_jpp..__init__` | REJECT by regex (no `/`, `\`, empty segment); no `..` segment is constructible from identifier parts (`:108-111`) |
| `bbq_jpp.__main__`, `__main__`, `bbq_jpp.runner.__main__`, `bbq_jpp.exp6_runner.__main__` | Map to missing `.../__main__.py`; build REJECT (probe). No bypass to a package `__main__` |
| `bbq_jpp.__init__` (dotted traversal analogue) | **BUILD OK** — `src/bbq_jpp/__init__.py` is harvested (18 `bbq_jpp/*.py` files). See MAJOR-1 |
| `bbq_jpp` (bare package) | REJECT at build (`src/bbq_jpp.py` missing; package-dir→`__init__` mapping does not exist). False-negative only, not a bypass |
| Keywords/space/newline/unicode/non-str: `bbq_jpp.class`, leading/trailing space, `\n`, `runnér`, `None`, `123`, bytes | REJECT (`:99-105`); no stripping/normalization anywhere |
| Soft keyword `bbq_jpp.match` | Validate OK → `src/bbq_jpp/match.py` missing → presence REJECT at build |

### Legacy-record normalization (missing `entrypoint_harness_path`) — can a tampered legacy record pass?

VERIFIED (probe matrix, notebook + script):

- Default build, delete `entrypoint_harness_path` only → PASS, returned record
  normalized to `bbq_jpp.runner` / `src/bbq_jpp/runner.py` (write-backs at
  `:572-573` script, `:688-689` notebook — this closes r3 MINOR-1 in-memory;
  the on-disk `build.json` is not rewritten). Delete both fields → PASS-same.
  This is the intended pre-F5 back-compat.
- Exp6 build, delete `entrypoint_harness_path` only → PASS normalized to the
  exp6 path. Benign: the path is re-derived from the validated recorded/embedded
  entrypoint, presence-checked, and does not redirect execution.
- Tampered legacy **cannot redirect to a missing/different module**: exp6 with
  both fields deleted → REJECT (`embedded entrypoint differs … exp6 != runner`);
  exp6 with only `entrypoint` deleted → REJECT (recorded harness path ≠ derived
  default); default with `entrypoint=bbq_jpp.nope_missing` and path deleted →
  REJECT (presence); default with upper-case entrypoint and path deleted →
  REJECT (presence); `entrypoint=null` → REJECT (`validate_entrypoint`).
- Inconsistency (MINOR-1 below): explicit `entrypoint_harness_path: null` is
  treated as legacy-missing (PASS, `is not None` guard at `:144`), while `""`
  is REJECT. No execution effect — the returned value is always re-derived.

### Hash-inputs-unchanged claim

- VERIFIED by code + independent recomputation: `compute_payload_hash`
  (`:406-420`) adds the `entrypoint\0` digest update **only** for non-default;
  `validate_entrypoint` has no digest side effect. Over a fresh default build in
  temp, a manual re-implementation of the HEAD (pre-diff) 3-argument formula
  over the new notebook/config/files-map equals the recorded `payload_hash`,
  the new default-argument call, and the explicit-default call
  (`2fd4b3c5…` for that temp tree). Notebook render is identity for the default
  (`:180-181`), so code bytes are unchanged too.
- VERIFIED: `entrypoint_harness_path` is never a hash input — deliberate and
  sound, since it is deterministically derived from the validated entrypoint
  (which *is* hashed for non-default, and embedded in code bytes for default);
  a wrong present value is caught by the verify cross-check, not the hash.
- Caveat (MINOR-3): the test at `:1147-1163` compares two fresh builds and the
  current function's own default — self-consistent, pins no historical value
  (r3 MINOR-2 unchanged). The claim "formula unchanged for default" is true;
  "pilot hash/slug preserved" would not be (harvest grew) — do not reuse that wording.

### ops threading

- VERIFIED: `ops/kaggle_ops.py:1122-1123` (parser default
  `builder.DEFAULT_ENTRYPOINT`), `:1082-1089` dispatch passes `entrypoint` into
  `builder.build` and echoes both fields; `getattr(args, "entrypoint", DEFAULT)`
  keeps old programmatic namespaces safe. This is pass-through only — all gating
  is in `build_kaggle.py`, and ops `push`/`preflight` re-verify
  (`ops/kaggle_ops.py:617-624,650-651`), which mitigates MINOR-2.

## Findings

### BLOCKING

None. The planned `exp6_runner` (and default) payloads build and verify; the
r3-MAJOR-1 missing-module class (typo'd/absent module, tampered or fully
re-signed) is closed in build and both verify paths.

### MAJOR-1 (residual vs intent; compliant with literal §9.15): presence-only — any harvested non-runnable module passes, incl. `bbq_jpp.__init__`

`_require_entrypoint_in_harness` (`:119-136`) is membership-only by its own
docstring: "It does NOT inspect for `__main__`/callables". Of the 18 harvested
`src/bbq_jpp/*.py` modules only `runner.py` and `exp6_runner.py` have `__main__`
guards, so 16 modules pass build+verify as entrypoints. Independently verified:
`bbq_jpp.__init__` BUILD OK (probe slug `qj-a1f487e688d6-s0`;
`src/bbq_jpp/__init__.py:1-3` is a docstring + `__version__`), `bbq_jpp.config`
BUILD OK (also asserted as intended at `tests/test_build.py:1119-1131`), and
locally `python -m bbq_jpp.__init__ --config config.json` and
`python -m bbq_jpp.config --config config.json` both exit 0 silently — on Kaggle
this is a wasted version-1 push that "succeeds" with no outputs, exactly the
harm r3-MAJOR-1 cited (r3 reproduced `bbq_jpp.config` as part of the defect,
`r3-r8-kaggle.md:114-118`). It does not affect the planned push if the operator
pins `bbq_jpp.exp6_runner`. Fix if the parent wants the intent closed: require a
`__name__ == "__main__"` guard in the entrypoint member's tar bytes at build and
verify (files-map membership alone cannot see content), or allowlist
`{bbq_jpp.runner, bbq_jpp.exp6_runner}`. Otherwise record an explicit waiver;
either way §9.15's literal text is satisfied today.

### MINOR-1: legacy normalization is untested in the new class; `null` vs `""` asymmetry

`TestEntrypointHarnessPresence` has no stripped-fields case (grep: no
legacy/pop cases). Probe shows stripped/`null` `entrypoint_harness_path`
normalizes and passes while `""` rejects (`:143-148`). No redirect is possible
(see matrix above), so this is a test/design-consistency gap, not a bypass.
Add a legacy test (both-fields-deleted default passes normalized; both-deleted
exp6 rejects; null treated explicitly one way or the other).

### MINOR-2: reused-build fast path returns F5 fields without presence/cross-check (pre-existing r3 MINOR-3, extended by F5)

Independently verified: tamper an existing default `build.json` to
`entrypoint="bbq_jpp.nope_missing"` + matching path (or `entrypoint="os"` with
no path, or wrong-but-present path), then `build()` on the same dir returns
`reused: True` with the tampered fields (`scripts/build_kaggle.py:741-753`) —
the derived path `_entrypoint_source_rel(existing_entrypoint)` is computed
without any harness-membership or recorded-path cross-check, and a truthy
tampered `entrypoint_harness_path` is echoed verbatim. Mitigations VERIFIED:
on-disk embedded payload is untouched (default runner), and `verify_build`
immediately rejects the same dir; ops `push`/`preflight` always re-verify
(`ops/kaggle_ops.py:617-619,650-651`), so no push bypass. Fix: run the same
`_verify_entrypoint_harness` (or full verify) on the reused path, or recompute
and cross-check both fields before returning.

### MINOR-3: notebook payload-guard path is rewritten at build but never asserted at verify (r3 optional fix not taken)

`_apply_entrypoint_to_run_source` rewrites both the guard
`(PAYLOAD / "src" / … / "<mod>.py")` and the `-m` target (`notebooks/run_cell.py:16,22`),
and probe confirms a fresh exp6 build's guard follows the entrypoint. But verify
only extracts the `-m` target (`:633-639`). Independently verified: a fully
re-signed notebook whose guard points at a nonexistent `nope_guard.py` (digests,
hash, slug, title all recomputed) **passes** `verify_build` and would only fail
at Kaggle runtime with `RuntimeError`. Build-time typos cannot produce this
(single source), so MINOR. Optional one-line assert: guard expression equals
`_entrypoint_source_rel(recorded_entrypoint)` parts.

### MINOR-4: hash-preservation test is self-referential (r3 MINOR-2 unchanged)

`tests/test_build.py:1154-1161` pins twice-determinism and the current
function's own 3-argument recomputation, not the HEAD formula or a fixed hash
value. My manual HEAD-formula recomputation matches (see Verified), so the
claim holds today, but a future default-render change would still pass this
test. Pin the HEAD algorithm inline or a recorded hash for a fixed tree if the
parent wants regression protection.

## Bottom line

F5 closes r3-MAJOR-1 as literally specified: missing-module entrypoints —
trailing-dot, case-flipped, traversal-shaped, `__main__`-suffixed, tampered,
legacy-stripped, or fully re-signed — cannot build or verify, and the default
payload hash formula is unchanged (independent recomputation). Remaining risk
is the documented presence-only residual (MAJOR-1: `__init__`/`config`-class
non-runnable modules still pass and no-op on Kaggle), plus the unchecked
reused-build return and the unverified notebook guard path (MINOR-2/3).
