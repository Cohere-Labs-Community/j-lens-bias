# RV4 — F5/F5b re-review: `__main__` guard, exp6 config branch, collect ops side

Check date: 2026-12-09. Scope: current `scripts/build_kaggle.py` (presence +
`__main__` check `:133-173`, exp6 config branch `:252-347`, `config_kind`
`:686-692,810-816,844-848`), `ops/kaggle_ops.py` collect (`:50,299-353,855-908,
1081-1089,1136-1141`), against `r3-r8-kaggle.md` MAJOR-1, `r3-c4-kaggle.md` B1
(collect parts only), `p10-f5-review.md` MAJOR-1/MINOR-2/3, `p11-f5-review2.md`
B1/C1/m1, freeze §9.12 (`SYNTHESIS-FREEZE.md:73`) and §9.15 (`:76`). Runner
alias writes are F3's scope (pending per brief) and are not adjudicated here;
only the ops side is judged. Method: read-only repo; independent probes in
`C:\Users\AstralK\AppData\Local\Temp\opencode\rv4-f5b-probe\` (`probe.py`,
`probe2.py`, builds under `...\work\`); `PYTHONDONTWRITEBYTECODE=1`; NO Kaggle
contact, NO credential read (collect identity/HTTP faked in-process), no
subagents. Labels: VERIFIED = observed in cited code/probe output this review;
INFERRED = consequence; UNKNOWN = not established offline.

## Verdict

CONDITIONAL PASS for the narrow planned path — verbatim `config.exp6.json` +
`bbq_jpp.exp6_runner`, collected with the explicit §9.12 `--required` set. No
BLOCKING finding on that path (probe legit exp6 script builds+verifies,
slug `qj-74d88ea06052-s0`; explicit-set collect OK). Three MAJOR residuals
against gate intent remain, each independently reproduced: (1) the `__main__`
check is a raw substring test, so comment/string/dead-code mentions pass and
no-op silently; (2) the exp6 builder branch is pin-lenient and neither verify
path ever re-checks pins, so a fully re-signed wrong-pin config passes
`verify_build` (and ops preflight/push, which only call verify); (3) ops
collect is still record-blind — default required set is the pilot pair, no
floor under explicit sets, no alias-identity check (p11 B1 stands on the ops
side; BLOCKING for the default-collect plan, PASS for the explicit set).
Default-entrypoint hash formula preservation: VERIFIED (mechanism + 27 focused
tests pass; caveat MINOR-4).

## Verified passes

- **F5 presence + p10 literal class closed.** `_require_entrypoint_in_harness`
  (`scripts/build_kaggle.py:133-158`) requires harvested membership AND
  `b"__main__" in data` at build (`:841`) and both verify paths against tar
  bytes (`:153`, via `:161-173`, called `:636-637,753-754`). Census of current
  tree (probe A0): of 18 `src/bbq_jpp/*.py`, exactly 2 contain the substring
  (`runner.py:608`, `exp6_runner.py:2490`) and both are true
  `if __name__ == "__main__":` guards (AST-checked). `bbq_jpp.config` /
  `bbq_jpp.__init__` entrypoints are rejected (`tests/test_build.py:1121-1135,
  1399-1408`, and probe A1 no-substring control REJECT).
- **p11 C1 narrowly fixed.** Non-default entrypoint loads config via the
  lenient branch (`:333-347`); required top-level pins must equal canonical
  `bbq_jpp.config` constants (`:261-288`, req list `:271-272`); wrong
  `model_revision` / missing required pin REJECT (probe B controls); tampered
  `lens_sha256`/`tokenizer_sha256` REJECT (`tests/test_build.py:1365-1387`);
  `config.exp6.json` builds both kernels/accounts with `config_kind="exp6"`
  recorded+verified (`:1299-1334`; probe legit script above). Pilot branch is
  unchanged: pilot validator still rejects the exp6 file under the default
  entrypoint (`:1389-1397`, probe code `:321-331`).
- **`config_kind` integrity (record-field class).** Derived solely from
  entrypoint at build (`:847`) and re-derived at verify (`:686,810`);
  tamper-only-`config_kind` → REJECT (probe B8 control). It is not a payload
  hash input (`:844-846`, hash `:526-531`), see hash item below.
- **No duplicate-key / case-variant shadowing bypass.** JSON duplicate keys:
  evil-first/canonical-last ACCEPTS but embeds canonical (last-wins +
  normalized `json.dumps` at `:849`; probe `B_dup_embedded_model_revision =
  851bf6e8…`); canonical-first/evil-last REJECTS (probe2). Case-variant extra
  keys (`Model_Revision`, `MODEL_ID`) embed harmlessly — builder checks exact
  keys and the runner reads exact keys (probe B accept is inert; runner
  `_validate_frozen_pins` uses exact names, `exp6_runner.py:302-317`).
- **Collect explicit contract (ops side).** Parser/dispatch/state/verified/
  receipt threading works for an explicit set, incl. `outputs/` prefix
  resolution (`ops/kaggle_ops.py:299-310,876-882`; probe C explicit §9.12 set
  OK, tests `:1046-1097,1244-1278`).
- **Default hash preservation.** Mechanism: render identity for default
  (`:204-205`), entrypoint omitted from hash input iff default (`:529-530`),
  `config_kind` outside hash (`:847`). Focused run this review:
  `TestExp6EntrypointAndCollectRequired + TestEntrypointHarnessPresence +
  TestExp6ConfigBranchAndMainGuard` — **27 passed in 11.90 s**, incl.
  twice-determinism + legacy 3-arg recomputation (`tests/test_build.py:
  935-949,1151-1167,1410-1423`). Caveat: still self-referential (r3 MINOR-2 /
  p10 MINOR-4 unchanged) — pins no historical hash value.
- **No new credential paths.** Diff adds no token read/print; collect probe
  used patched identity + fake `http_get`/`open_url` only.

## Findings

### MAJOR-1: `__main__` guard is substring-only — comment/string/dead code passes, silent no-op (p10 MAJOR-1 intent not closed)

Check is `data is None or b"__main__" not in data` (`:152-157`) at build and
verify. VERIFIED (probe A1 function-level + A2 end-to-end fake-root builds,
temp only): a harvested `fake_runner.py` whose only `__main__` is a comment
(`# NOTE: __main__ entry goes here`) and a `string_runner.py` with
`MARKER = "__main__"` both BUILD and VERIFY (notebook+script; slugs
`qj-517d79fa72ec-s0`, `qj-3673411efc0a-s0`, `qj-bf3e138db195-s0`,
`qj-e07d1d29682e-s0`), and `python -m <mod> --config config.json` exits 0
with empty stdout/stderr — the exact wasted-version-1 no-op p10 MAJOR-1
cited. Dead code (`if False: print('__main__')`) also ACCEPTS (A1). No
current-tree module is affected (census above: substring ⟺ true guard), so
the planned push is unaffected; the residual class is any future module that
merely mentions `__main__` in a docstring/comment/string. Tests only cover
no-substring modules (`config`/`__init__`), never comment/string cases.
Fix: AST/regex for an `if __name__ == "__main__"` (either comparison order)
in the entrypoint member's bytes at build+verify, or an allowlist
`{bbq_jpp.runner, bbq_jpp.exp6_runner}`. Fail-closed direction is safe
(dynamically built guard strings are rejected, never falsely accepted beyond
the substring).

### MAJOR-2: exp6 config branch + verify never re-check pins — re-signed wrong-pin config passes verify; builder defers freeze failures to Kaggle

(a) VERIFIED verify-side bypass (probe B8): legit exp6 script build
(`qj-74d88ea06052-s0`) tampered to `model_revision=0000…`,
`primary_layer=99`, `category_items="evil-string"`, plus
`exp6:{model_revision:evil2}`, then fully re-signed (embedded config,
`config.json`, script/metadata digests, payload hash, slug/title) →
`verify_build` ACCEPTS (`verified=True, config_kind=exp6`). Neither verify
path calls `_validate_exp6_config_pins`/`validate_config`/`parse_exp6_config`;
config checks stop at `output_dir` (`:652-656,776-779`). Ops preflight/push
only call verify (`ops/kaggle_ops.py:617-624,650-651`), so the pre-push gate
cannot catch a wrong-pin payload that was mis-built or tampered+resigned.
This is the same resigned-tamper class F5 closed for entrypoint presence
(`tests/test_build.py:1194-1232`); pins were not given the same treatment.
Hash-as-identity (no signing key) limits this to integrity/typo class, but
that is precisely the class verify exists to catch.

(b) VERIFIED builder fail-late (probe B + probe2 runner backstop): builder
ACCEPTS `primary_layer=99`, `eval_pairs=1`, missing `tokenizer_sha256`+
`lens_repo_revision` (checked only-if-present, `:289-300`), and `exp6`
sub-mapping shadowing (`exp6:{model_revision:evil}`, `{primary_layer:7}` —
builder sees only top level; runner sub-mapping wins,
`exp6_runner.py:341-346`). The runner backstops most of these only at Kaggle
runtime (`_validate_frozen_pins:299-317`, freeze counts `:378-388`, DEFAULT
overlay `:350-351` fills missing optionals canonically — probe2: all raised
or canonical-filled there). Consequence is a wasted v1 push + `terminal_error`
stranding, not silent wrong science — but the builder is the pre-push gate
p11 C1 asked for, and its receipt now claims pin validation it does not do
for these keys. `revision`-alias alone is runner-accepted
(`exp6_runner.py:347-348`) but builder-rejected (missing required
`model_revision`) — fail-closed asymmetry, MINOR.

(c) VERIFIED silent-accept knobs (builder AND runner): `ks=[999]`,
`exp6:{ks:[7]}` shadow, `restarts/epochs/steps_per_fit` arbitrary — runner
accepts any positive ints (`exp6_runner.py:353-372`; probe2 ACCEPT). A
non-frozen k-grid therefore executes on Kaggle with only the config-hash
receipt as evidence (r3-c4 M2 runner-knob residue, codified leniently by
F5b). `category_items` malicious values (string, evil dict, probe B) pass
builder and are carried unused by the runner (no `category_items` read in
`exp6_runner.py`; full frame comes from `exp6_data`) — scientifically inert
today, but the embedded `config.json` then misstates the pilot counts the
pilot validator freezes (`config.py:66-70`). Split: (c-ks) MAJOR-gate-gap,
(c-category_items) MINOR hygiene. Fix for (a)+(b): re-run pin validation in
both verify paths from the embedded config bytes (branch by derived
`config_kind`); require `tokenizer_sha256`/`lens_repo_revision`/
`primary_layer` in the builder required set; reject or flatten an `exp6`
sub-mapping at build time; pin or explicitly waive ks/ladders.

### MAJOR-3 (ops side; BLOCKING for default-collect plan): collect never selects the required set from the build record

`collect()` re-parses `required` (default pilot pair,
`ops/kaggle_ops.py:50,313-353,858-861`) and never reads
`entrypoint`/`config_kind` from the verified record (`:862-867`); help text
documents only the pilot default (`:1139-1141`). VERIFIED (probe C, fake
network, exp6 script build): default collect against a complete exp6 output
set `{manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt}` →
`DownloadError missing_required:['manifest.json','units.jsonl']`,
`verified.json required_ok=False` (receipted `verified_partial` path,
`:893-907`); explicit §9.12 set → OK. Conversely explicit
`--required results.jsonl` alone → `required_ok=True` (probe C): ops imposes
no floor, the r3-c4 B1 converse still open. Per brief, runner alias writes
(F3) are not adjudicated; ops-side gaps hold regardless of F3 state:
(1) default correctness depends entirely on F3 landing byte-identical
`manifest.json`/`units.jsonl` aliases — ops cannot select the exp6 set
itself if they do not; (2) ops checks alias presence by name only
(`resolve_required:299-310`), never alias≡`manifest_exp6.json` sha identity;
(3) `verified.json` records required/paths but not
`entrypoint`/`config_kind` (`:893-897`), weakening provenance. Fix: select
the §9.12 set from the verified record when `config_kind=="exp6"` (or
require explicit `--required` for exp6 builds), enforce a minimum exp6 set,
and echo entrypoint/config_kind into `verified.json`/state.

### MINOR-1: reused-build fast path still echoes tampered record fields (p10 MINOR-2, unchanged)

VERIFIED (probe D): tamper existing default `build.json` to
`entrypoint=bbq_jpp.nope_missing` + matching path + `config_kind=bogus`
(payload hash untouched) → `build()` returns `reused=True` echoing all three
(`:877-888`); `verify_build` on the same dir REJECTS. Mitigated VERIFIED:
ops push/preflight always re-verify, on-disk payload untouched. Fix: run
`_verify_entrypoint_harness`/full verify on the reuse return.

### MINOR-2: notebook payload-guard path rewritten at build, never asserted at verify (p10 MINOR-3, unchanged)

VERIFIED (probe E): fully re-signed notebook with guard
`(PAYLOAD / … / "nope_guard.py")` (digests/hash/slug/title recomputed) →
`verify_build` ACCEPTS; runtime would fail only on Kaggle. Verify extracts
only the `-m` target (`:755-761`). Build-time single-source makes typos
impossible from the builder; tamper class only.

### MINOR-3: `config_kind` is a branch label, dropped by ops receipt (p11 m1/m2 residue)

Any non-default entrypoint gets `config_kind="exp6"` incl. pilot-shaped
embedded configs (documented ALLOW, `tests/test_build.py:1336-1363`) — label
tracks validation branch, not config content; consumers must not read it as
"embedded bytes are exp6-shaped". Ops build dispatch drops `config_kind`
and `script_bytes` (`ops/kaggle_ops.py:1085-1089`) unlike the builder CLI
(`scripts/build_kaggle.py:957-965`). Also still open by code read (not
probed): invalid `--required` raises before any receipt
(`ops/kaggle_ops.py:858-861`, r3 MINOR-5).

## Bottom line

F5b closes p10's literal class (`config`/`__init__` rejected; census clean)
and p11 C1 narrowly (`config.exp6.json` builds; top-level required pins +
present-optional pins enforced at build), with default hash formula
preserved (27/27 focused tests). Remaining risk is gate-strength, not the
planned verbatim path: substring-only `__main__` (MAJOR-1), pins checked at
build but never at verify and freeze failures deferred to Kaggle (MAJOR-2),
and a record-blind collect whose default contract rests entirely on the
pending F3 aliases (MAJOR-3/BLOCKING-for-default-plan). Ship the planned
push only with the explicit `--required manifest_exp6.json,results.jsonl,
summary_run.json,subspaces.pt`; fix or explicitly waive MAJOR-1/2 before
trusting builder/verify as freeze gates. No Kaggle contact was made.
