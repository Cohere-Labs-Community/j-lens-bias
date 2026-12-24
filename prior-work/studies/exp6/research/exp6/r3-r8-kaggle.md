# Review H — Kaggle packaging (entrypoint + collect --required)

Check date: 2026-12-09. Scope: `research/exp6/w1-07-kaggle-audit.md` (§3.2/§3.4
recommendations), `scripts/build_kaggle.py` `--entrypoint` diff,
`ops/kaggle_ops.py` collect `--required` diff, `tests/test_build.py`
`TestExp6EntrypointAndCollectRequired` (lines 895-1097).
Method: read-only repo; all builds to
`C:\Users\AstralK\AppData\Local\Temp\opencode\r3-r8-review\builds`;
`PYTHONDONTWRITEBYTECODE=1`; NO Kaggle contact (no push/preflight/network).
Independent probe script re-ran builds/tampers in temp and compared hashes.

## Verdict

CONDITIONAL PASS — no BLOCKING findings. One MAJOR pre-push gate gap
(entrypoint is never checked against the harvested harness) must be fixed, or
explicitly waived with a manual membership check, before the Exp-6 push. The
intended entrypoint `bbq_jpp.exp6_runner` itself exists, has `__main__`
(`src/bbq_jpp/exp6_runner.py:1882,1896`), and is harvested, so the planned
build is unaffected. Focused tests: `TestExp6EntrypointAndCollectRequired` —
10 passed in 8.25 s (`pytest tests/test_build.py::TestExp6EntrypointAndCollectRequired -q`).

## Verified (independent evidence)

### Pilot hash: formula preserved, slug NOT the historical pilot slug
- VERIFIED: default build twice in temp → identical `payload_hash`
  `b883456e91475dd89b25ebe9b2e16dc2cedd711e0f751432931a9cd60cfc4cf8`, identical
  slug `qj-b883456e9147-s0`, byte-identical notebooks (289,819 B).
- VERIFIED: recomputing the pre-change 3-argument hash (HEAD
  `compute_payload_hash` algorithm, entrypoint omitted) over the new default
  build equals the recorded hash. Mechanism: render identity for default
  (`scripts/build_kaggle.py:142-143`) and entrypoint omitted from hash input
  for default (`build_kaggle.py:377-381`).
- NOT the historical pilot slug `qj-e7b65808d717-s0` (`w1-07-kaggle-audit.md:134`):
  harvest now includes 9 new `src/bbq_jpp/*.py` modules (380,641 B), so a new
  payload hash is expected and correct. LEDGER.md:39 "pilot payload hash
  preserved" is accurate only in the narrow formula sense (see MINOR-2).
- VERIFIED (HEAD control): building the pre-change HEAD code (`git archive HEAD`
  to temp, default build, account asura212) gives slug `qj-a0e0125cb555-s0`
  (notebook 137,462 B) — also not the historical pilot slug. The entrypoint diff
  is therefore not what breaks historical-slug reproducibility; the HEAD tree
  itself had already diverged from the pilot-run tree.

### Entrypoint threading + tamper detection
- VERIFIED: CLI builder (`build_kaggle.py:754-755,763-765,774`), ops builder
  (`ops/kaggle_ops.py:1121-1122,1082-1088`), `build()` validation/record
  (`build_kaggle.py:654,686-687,716`), notebook render via run-template
  substitution (`build_kaggle.py:139-157,269-274`), script render
  (`build_kaggle.py:309-343`), payload hash includes non-default entrypoint
  (`build_kaggle.py:380-381`).
- VERIFIED tamper: flipping `build.json` entrypoint custom→default is rejected
  in both notebook (`build_kaggle.py:590-597`) and script (`build_kaggle.py:484-490`)
  paths — independently reproduced (`BuildError: embedded entrypoint differs`),
  and covered by `tests/test_build.py:961-984`. Flipping the embedded notebook
  entrypoint without re-signing is also rejected (size/digest/entrypoint gates,
  `build_kaggle.py:561-564,593-597,617-623`); independently reproduced.
  Stripping `entrypoint` from a custom record fails (recorded defaults to
  `bbq_jpp.runner` ≠ embedded exp6); stripping it from a default record still
  verifies (legacy back-compat, `build_kaggle.py:590,484`).
- VERIFIED invalid entrypoints rejected before any output dir is created
  (dotted-identifier + keyword check, `build_kaggle.py:99-105`;
  `tests/test_build.py:951-959`).

### Secret scan coverage + 950 KB cap with new modules
- VERIFIED harvest is `src/bbq_jpp/**/*.py` rglob (`build_kaggle.py:201-218`);
  all 9 new modules are in the harness map of a default build. Every harvested
  file is scanned at build (`build_kaggle.py:663-665`), plus config/code/metadata
  (`build_kaggle.py:671,684,691`) and every build-dir file at verify
  (`build_kaggle.py:471-476,553-558`).
- VERIFIED sizes (temp builds): all `src/` harvested = 734,599 B; new modules =
  380,641 B (controls 19,825; das_train 59,901; diffpca 19,376; downstream 38,798;
  exp6_analysis 61,938; exp6_data 35,493; exp6_runner 86,278; frame_interchange
  34,755; overlap 24,277); tar.gz = 177,265 B.
  Default notebook 289,819 B (margin 660,181 to the 950,000 cap,
  `build_kaggle.py:50`); custom notebook 289,829 B (+10 B);
  default script 260,294 B; custom script 260,299 B (margins ~690 k).
  Cap enforced at build (`build_kaggle.py:682-683`) and verify
  (`build_kaggle.py:478-479,561-562`). No cap risk at current sizes (~3.3× headroom).
- VERIFIED: `scan_for_secrets` is clean on all 9 new modules in memory; grep of
  `src/bbq_jpp/` finds no `hf_[A-Za-z0-9]{20,}` / `kaggle_*` token literals.

### Collect --required threading + receipts
- VERIFIED end-to-end: parser type (`ops/kaggle_ops.py:1138-1140`) → dispatch
  (`ops/kaggle_ops.py:1096-1098`) → `Ops.collect` re-parse with default
  `(manifest.json, units.jsonl)` (`ops/kaggle_ops.py:50,313-353,855-861`) →
  state `collect_required` persisted before download (`ops/kaggle_ops.py:872-873`) →
  `resolve_required` incl. `outputs/` prefix (`ops/kaggle_ops.py:299-310,876-882`) →
  `verified.json` with `required`/`required_paths`/`required_ok`
  (`ops/kaggle_ops.py:893-899`) → receipts on success/missing and on
  auth/download errors (`ops/kaggle_ops.py:883-905`).
  Parser rejects empty/duplicate/traversal/backslash/ADS names
  (`ops/kaggle_ops.py:336-353`); tests `tests/test_build.py:999-1044,1046-1097`
  assert verified.json + state + receipt contract (subset read to line 1097).

### No new credential paths
- VERIFIED: the diff adds no token read/print/env handling in either file
  (only the "Pure: no credentials or I/O" docstring, `ops/kaggle_ops.py:314`;
  builder header principle unchanged, `scripts/build_kaggle.py:11-13`).
  Entrypoint values echoed in CLI output are validated dotted identifiers
  (`build_kaggle.py:99-105`); an `hf_…`-shaped entrypoint would trip the
  code-bytes secret scan (`build_kaggle.py:76,684`). Receipts still pass through
  sanitize+assert (`ops/kaggle_ops.py:159-181,594-612`).

## Findings

### BLOCKING
None.

### MAJOR-1: entrypoint never checked against harness contents (build or verify)
`scripts/build_kaggle.py:99-111` validates syntax and can map a module to a
source path, but neither `build()` (`build_kaggle.py:650-687`) nor either verify
path (`build_kaggle.py:484-490,590-597`) asserts that
`_entrypoint_source_rel(entrypoint)` is in the harness map — contrary to the
audit specification (`w1-07-kaggle-audit.md:193-194`).
Independently reproduced in temp: `--entrypoint bbq_jpp.nope_missing`,
`--entrypoint os`, and `--entrypoint bbq_jpp.config` (imports only, no
`__main__`) all BUILD and self-verify (slugs `qj-ec6ec6761810-s0`,
`qj-a58a528e0117-s0`, `qj-47239e517870-s0`). A typo would only surface on Kaggle
after consuming a version-1 push. Related: the pre-existing gate
`any(name.endswith("runner.py"))` (`build_kaggle.py:215-217`) is now also
satisfied by `exp6_runner.py`; and verify does not check that the notebook
payload-guard path (`notebooks/run_cell.py:16`, rewritten at build by
`build_kaggle.py:148-154`) matches the recorded entrypoint.
Fix: require `_entrypoint_source_rel(entrypoint) in files_map` in `build()`
and in both verify paths (against `record["harness"]`); optionally assert the
guard path string in the notebook run cell.

### MINOR-1: verify does not normalize legacy records' entrypoint field
`scripts/build_kaggle.py:590,646` and `:484,533` read
`record.get("entrypoint", DEFAULT_ENTRYPOINT)` but never write it back, so a
stripped-default legacy record verifies and returns `entrypoint=None`
(independently reproduced). Current consumers use `.get(..., DEFAULT)`
(`ops/kaggle_ops.py:1087`), so impact is low; set
`record["entrypoint"] = recorded_entrypoint` before return.

### MINOR-2: "pilot payload hash preserved" is unpinned and over-broad
`tests/test_build.py:935-949` builds the default twice and compares the new
hash to a legacy 3-argument recomputation — self-consistent, but pins no
historical value, so a future default-render change would still pass.
`research/exp6/LEDGER.md:39` should read "default-entrypoint hash formula
preserved"; the payload/slug necessarily changed with the harvested modules.
The HEAD control above (pre-change code on HEAD tree → `qj-a0e0125cb555-s0`,
not `qj-e7b65808d717-s0`) confirms no historical slug is reproducible from
current sources regardless of this diff.

### MINOR-3: reused-build fast path skips on-disk verification (pre-existing)
`scripts/build_kaggle.py:694-707` returns `reused=True` from `build.json`
alone without `verify_build` (new code only injects the entrypoint field,
`:700-702`). Mitigated because ops push/preflight always re-verify
(`ops/kaggle_ops.py:617-621,624,651`). Note only.

### MINOR-4: secret-pattern list unchanged — no `kaggle_` token pattern (pre-existing)
`scripts/build_kaggle.py:75-84` patterns do not include a bare `kaggle_…`
literal; the builder CLI `--entrypoint`/build path runs with no supplied
`secrets`, so a pasted Kaggle token in a new module would rely on the
exact/b64 supplied-secret scan only when invoked via ops with `secrets`
(`build_kaggle.py:172-187`). No such literal exists in the current tree
(grep + scan clean). Hardening suggestion, not introduced by this diff.

### MINOR-5: collect invalid-required raises before any receipt
`ops/kaggle_ops.py:858-861` raises `ControlError(invalid_required:…)` before
verify/state/receipt handling, unlike later collect failures which write
receipts (`ops/kaggle_ops.py:883-892`). Via CLI this path is an argparse exit-2
(`ops/kaggle_ops.py:1138`). Error messages echo the operator-supplied bad item
(`ops/kaggle_ops.py:331,338-349`) — self-supplied only, no credential source.

## Bottom line
Formula-level pilot-hash preservation, entrypoint tamper detection, secret-scan
coverage of all exp6 modules, cap headroom, and collect required-set threading
with state/verified/receipts are all VERIFIED. Fix MAJOR-1 (one membership
assertion in build + both verify paths) before any Kaggle push; MINOR-1/2 are
one-line cleanups. No Kaggle contact was made during this review.
