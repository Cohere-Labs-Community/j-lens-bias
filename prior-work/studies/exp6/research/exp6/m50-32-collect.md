# Audit lens 32 — `scripts/collect_analyze_exp6.py` hash chain

- Check date: 2026-12-09. Scope (read-only except this deliverable): hash chain only —
  fail-closed ordering, alias identity, canonical manifest hash, optional-artifact skip
  policy, subprocess timeout wrap (F8). Cross-checked: `src/bbq_jpp/exp6_runner.py`,
  `src/bbq_jpp/exp6_data.py`, `ops/kaggle_ops.py`, `tests/test_collect_analyze_exp6.py`.
- Base: HEAD `cbdaa6a`. Audited file is the **working-tree** version (uncommitted F8 diff,
  `+14/−5` vs HEAD; SHA-256 `A88D01A4…5B85`). At HEAD the subprocess timeout was unwrapped
  (prior `audit-12-scripts.md` m2); the wrap below is WT-only and must be committed before
  it can be relied on. Labels: VERIFIED = read/executed here; INFERRED = consequence of cited code.

## Verdict

**Required-file chain is sound for runner-shaped runs; “hash-verified” must not be read as
every consumed/present artifact authenticated — 1 MAJOR (conditional), 5 MINOR.**
Fail-closed ordering, alias byte-identity, and the canonical manifest hash all behave as
documented on the exercised paths. The gaps are in the *skip* policy (optional artifacts
fail open when their recorded hash is absent, and `utility.json` is then still consumed),
a dead `verified.json` fallback, and late-stage partial outputs.

## Verification performed (VERIFIED)

Probes (synthetic run dirs in temp, `verify_hashes` / `_render_plot`):

| Case | Result |
|---|---|
| Baseline (canonical+aliases, utility+subspaces hashed) | PASS; checks = manifest, results, both aliases, utility, subspaces; canonical `True` |
| `utility.json` tampered, hash present | FAIL `sha256 mismatch for utility.json` |
| `utility.json` tampered, **`utility_sha256` removed** | **PASS**; receipt has no `utility` check (Finding 32-1) |
| `subspaces.pt` missing, hash present | **PASS**; no `subspaces` check (32-3) |
| `subspaces.pt` present, hash absent | PASS; no `subspaces` check |
| Manifest without `manifest_sha256` | PASS; `manifest_canonical_sha256_verified=None` (32-4) |
| Manifest body tampered, `manifest_sha256` stale, outer hash refreshed in `summary_run.json` | FAIL `manifest canonical sha256 mismatch` |
| Alias-only layout (only `manifest.json`+`units.jsonl`) | PASS; checks = manifest, results; canonical `True` |
| `verified.json` fallback, real ops shape `{"files":{"outputs/…":{"sha256":…,"size":…}}}` | FAIL `expected sha256 … must be a non-empty string, got {'sha256':…}` (32-2) |
| `verified.json` fallback, flat string shape | PASS |
| F8: subprocess raises `TimeoutExpired` | `CollectAnalyzeError: … timed out after 600s` ✓ |
| F8: subprocess raises `OSError` | `CollectAnalyzeError: … failed to launch` ✓ |
| Import-primary `render()` raises `RuntimeError` | **Raw traceback escapes** (32-5) |

Existing tests: `pytest tests/test_collect_analyze_exp6.py -k "hash_mismatch or missing_summary"` → **3 passed**.

## Findings

### 32-1 — MAJOR (conditional): unverified `utility.json` is consumed when its hash is absent

**VERIFIED.** Optional check (`collect_analyze_exp6.py:295-327`): file present + recorded hash
present → verified; either absent → `continue` (:298-299, :313-314), silently, with no receipt
entry or warning. The driver then loads that same file as `utility_summary` (:598,
`load_utility_summary` :343-353) feeding rung-2 utility gates. Required artifacts fail closed
on a missing expected hash (`_expected_hash` :217-220); optional utility **fails open** on the
identical event — deleting `hashes.utility_sha256` from `summary_run.json` converts tamper-evidence
into silent acceptance (probe row 3). Malformed (present but non-hex) hashes do fail closed via
`_norm_hash` (:178-184, :315), so the asymmetry is specifically *absent* vs *malformed*.

**Impact bounds (INFERRED):** a real runner always records `utility_sha256`
(`exp6_runner.py:2662`), so reachability needs a non-runner-shaped or edited `summary_run.json`
(which is itself the unhashed trust root — see Residuals). Tampering `utility.json` alone is caught.
Fix: if `utility.json` is present, require a recorded hash (fail closed), or pass
`utility_summary=None` unless verified and record `utility_verified: bool` in the receipt/provenance.

### 32-2 — MINOR: `verified.json` fallback is dead for the real ops shape (fails closed)

**VERIFIED.** `_expected_hash` verified branch (:207-216) passes `files[…]` values to `_norm_hash`,
which demands a string. Ops writes `files[rel] = {"sha256": …, "size": …}`
(`ops/kaggle_ops.py:1069-1070`, receipt :893-898), so the fallback always raises
`expected sha256 … non-empty string, got {…}` (probe). Flat-string shape (no producer in-tree)
passes. Effect is fail-closed (safe) but the documented “fallback source only” (:21-22) does not
work on a real collect dest; if `summary_run` hashes were ever missing, every such run errors
confusingly instead of verifying. Unreachable when `summary_run.hashes` is complete (runner:
`exp6_runner.py:2656-2673`). Fix: unwrap `value["sha256"]` when mapping, else treat as string;
add a regression test with the ops dict shape.

### 32-3 — MINOR: `subspaces.pt` presence is never required; skip is silent in receipt

**VERIFIED.** Ops/runner contract lists `subspaces.pt` required
(`exp6_runner.py:213-215`; driver header :13), but `resolve_artifacts` (:131-163) requires only
`summary_run.json`, manifest, results. Missing file with recorded hash → PASS (probe). Driver
does not consume `subspaces.pt`/`training_log.json`, so analysis impact is nil; the risk is
claim-level: a receipt/`summary.json` provenance with no `subspaces` check can be misread as a
complete §9.12 collect. Same silent-skip applies to `training_log.json`.
Fix: record `skipped_optional: [{file, reason}]` in the receipt, or require `subspaces.pt`.

### 32-4 — MINOR: canonical manifest hash is optional (`None` passes, ungated)

**VERIFIED.** If `manifest_sha256` absent from the manifest payload, check is skipped and
`canonical_ok=None` is written to the receipt (:280-293, :334); `collect_and_analyze` never gates
on it (:593). Runner always sets it (`exp6_data.py:1242-1245`; refreshed by
`_update_manifest_execution`, pop-then-recompute `exp6_runner.py:1618-1619`), and the recomputation
matches byte-for-byte: `json.dumps(sort_keys=True, separators=(",",":"), ensure_ascii=True)` in both
(driver :285-287; runner `_canonical_json_sha256` :320-323) — VERIFIED parity, and stale-canonical
tamper with refreshed outer hash is caught (probe). Recommend: require present for Exp-6-schema
manifests, or surface `canonical=None` in the verdict block. Note `hashes.data_manifest_sha256`
in `summary_run` is likewise never cross-checked against the manifest copy.

### 32-5 — MINOR: F8 wrap present (WT) for subprocess; import-primary render still unwrapped; late failures leave partial outputs

**VERIFIED.** WT `_render_plot` (:475-488) wraps `TimeoutExpired` and `OSError` into
`CollectAnalyzeError` → `main` rc 2 (:652-654); probe-confirmed. Residuals: (a) the primary
import path calls `render(...)` unwrapped (:466-470) — a raising renderer escapes as a raw
traceback (probe) instead of rc 2 or subprocess fallback; (b) ordering: `summary.json` is written
(:610-613) *before* `write_csvs` (:616) and plot (:624), so any late failure (rc 2 or traceback)
leaves partial/stale outputs on disk — “fail closed before anything is written” (:22-23, :109)
holds only for the verify/analyze phase, not atomically. (c) Subprocess success returns assumed
`curve.png/pdf` paths without existence check (:492). Recommend wrapping the render call in
`CollectAnalyzeError` and staging outputs (write to temp/staging dir, rename on full success) or
documenting partial-output semantics.

### 32-6 — MINOR/INFO: hashed-but-unchecked runner artifacts and shadowed duplicates

**VERIFIED by inventory.** Runner records hashes for `cache_h24.pt`, `overlap_frames.pt`,
`j24_spectrum.json`, `data_manifest_sha256` (`exp6_runner.py:2657,2663-2671`); driver checks none
of them even when present (only manifest/results/aliases + 3 optionals, :99-105). Also
`_resolve_one` (:124-128) resolves root-then-`outputs/` **first match only**: a second copy of the
same name in the shadowed location is never hashed (chosen copy is verified, so analysis inputs are
bound; “all copies identical” is not claimed by the receipt, but readers may over-read alias checks).
Alias identity itself is correct: distinct alias files must hash-equal the canonical expected hash
(:261-276), alias-only layouts verify (probe), and byte-equality (not inode/path equality) is the
test — correct semantics.

## Areas verified sound

- **Fail-closed ordering (verify phase)** — n_boot validated (:590), `_verify_artifacts` + record
  load + analysis all complete before `out_dir.mkdir` (:608); missing required file/hash and
  manifest/results/alias mismatches raise `CollectAnalyzeError` with nothing written
  (tests: mismatch/missing-summary cases pass, `out_dir` not created).
- **Required-hash lookup** — `summary_run.hashes` → top-level → (broken, 32-2) verified fallback;
  malformed recorded hash raises immediately without falling through (:200-206, :178-184).
  The last-resort `manifest_sha256` key (:83-91) is a fail-closed trap, not a bypass: it holds the
  *canonical content* hash, which a pretty-printed file hash will not equal.
- **Canonical parity** — driver recomputation ≡ runner `_canonical_json_sha256` (see 32-4).
- **F8 (subprocess leg)** — timeout=600 retained, `TimeoutExpired`/`OSError` wrapped (WT; commit pending).

## Residuals / UNKNOWN

- **Trust root (INFERRED):** `summary_run.json` itself is unhashed (its SHA is recorded in the
  receipt :331 but compared against nothing). The chain detects partial/accidental tamper; a
  coordinated rewrite of `summary_run.json` + manifest (+ fresh canonical) + results passes.
  Authenticity rests on the trusted collect channel, not this chain.
- **TOCTOU (INFERRED, low):** files are hashed, then re-read for analysis (:597-598); a local-dir
  swap between hash and load is not prevented. Acceptable under trusted-local-dir model; UNKNOWN
  if any other writer shares the run dir.
- **UNKNOWN:** behavior on a real collected Exp-6 run (all evidence synthetic); whether HEAD→WT F8
  diff lands unchanged.
