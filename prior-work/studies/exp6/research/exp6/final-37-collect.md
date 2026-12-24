# FINAL AUDIT lens 37 — `scripts/collect_analyze_exp6.py` hash chain on run11

- Check date: 2026-12-12. Scope (read-only except this deliverable): hash chain only, on the
  real run11 collected dir. No analysis/plot rerun; no writes to run/report dirs.
- Collected dir (from committed receipt): `runs\7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07\asura212\s0\outputs`,
  artifacts under its `outputs\` subdir; `verified.json` at collect root.
- Code: `scripts/collect_analyze_exp6.py` at HEAD `6d5eb44` (last driver commit `f0b591e`
  2026-12-09; working tree clean for driver + `reports/exp6-run11/summary.json` — the F8
  subprocess wrap flagged WT-only in `m50-32-collect.md` is now committed).
- Labels: VERIFIED = executed/read here; INFERRED = consequence of cited code; UNKNOWN = not checked.

## Verdict

**PASS on run11 data — no blocking hash-chain finding.** The driver's hash-verify stage
re-runs clean on the real collected dir and reproduces the committed receipt byte-for-byte
(modulo the relative-vs-absolute path prefix used at invocation). Every hash the driver
checks matches, both byte aliases match their canonical files, the manifest canonical
hash verifies, and an independent cross-anchor (ops `verified.json`) agrees with
`summary_run.json` itself. The latent code gaps from lens 32 (optional-artifact fail-open,
dead `verified.json` fallback, driver-unchecked extras) are **none of them triggered on
run11**, because every required/optional file and every recorded hash is present.

## Verification performed (VERIFIED, executed 2026-12-12)

1. **Driver stage rerun (cheap, read-only):** `verify_hashes(run_dir)` only — no analysis,
   no plot, no writes. Elapsed 0.282 s (~37 MB hashed incl. aliases). Result: 7 checks, all
   `sha256 == expected_sha256`, `manifest_canonical_sha256_verified=true`, `run_status=COMPLETE`.
   Called with the committed receipt's relative path, the receipt is **exactly equal** to
   `reports/exp6-run11/summary.json:_collect_analyze.verification` (`receipt == committed` → True).
2. **Independent recompute** (plain `hashlib.sha256`, not the driver) of manifest/results vs
   `summary_run.json:hashes`, plus alias equality and manifest canonical recomputation —
   all match (table below; canonical = `json.dumps(sort_keys, separators=(",",":"))` excluding
   `manifest_sha256`, driver `:285-287`).
3. **Ops cross-anchor:** `verified.json` (`required=[manifest_exp6.json, results.jsonl,
   summary_run.json, subspaces.pt]`, `required_ok=true`) — its per-file `{sha256,size}` entries
   match independent recompute for all 11 top-level `outputs/*` files, including
   `summary_run.json` itself (`93ad1e71…`, 21764 B). This anchors the otherwise-unhashed
   trust root (see Residuals) for this run.
4. **Driver-unchecked extras, spot-checked anyway:** `cache_h24.pt`, `overlap_frames.pt`,
   `j24_spectrum.json` (hashes recorded in `summary_run.json`, not in driver's
   `_OPTIONAL_HASHED` :101-105) independently recompute to their recorded hashes on run11.
   `hashes.data_manifest_sha256` (`5fee968e…`) also equals the manifest's internal
   `/data_manifest_sha256` and `/execution/hashes/data_manifest_sha256` copies (driver does
   not cross-check this; they agree here).

| File (under collected `outputs/`) | Size (B) | SHA-256 (recomputed = expected) | Source |
|---|---|---|---|
| `manifest_exp6.json` | 680998 | `2549aac247c8bd4c239007134f647dc676262d77e9697a002643c9ce043c4812` | `summary_run.json:hashes.manifest_exp6_sha256` |
| `manifest.json` (alias) | 680998 | identical to above | alias-equality :262-276 |
| `results.jsonl` | 16958304 | `c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5` | `summary_run.json:hashes.results_jsonl_sha256` |
| `units.jsonl` (alias) | 16958304 | identical to above | alias-equality :262-276 |
| `subspaces.pt` | 1574678 | `589e34f9ca283e1cd810af9f2ebe4e8353c8830be81c6fc7488c7cbd25441e8a` | `summary_run.json:hashes.subspaces_pt_sha256` |
| `training_log.json` | 64463 | `d9566233dcbbee01fbf8d59589e0eafe76f5d2f7d4751a918d5f25ee78e4449a` | `summary_run.json:hashes.training_log_sha256` |
| `utility.json` | 75981 | `acaf3c2404593074ef321e5c4171d35451a4c3aafad1abc6239c94a131440f5a` | `summary_run.json:hashes.utility_sha256` |
| `summary_run.json` | 21764 | `93ad1e7113927cf7856139a2dd4221704ece3bc489e32dc384022f0f0d7df5aa` | receipt :331 + ops `verified.json` (driver compares against nothing) |
| manifest canonical (`manifest_sha256`) | — | `df288716c1a2a36ec3ca0137e934596e03d3fbe263c0b20a0fcba09d7abd6d15` recomputed = recorded | driver :282-293 |

No shadowed duplicates on run11 (VERIFIED by inventory): the collect root holds only
`config.json`, `verified.json`, `payload\`; no second copy of any hashed name outside
`outputs\`, so `_resolve_one` root-first shadowing (:124-128) does not bite this run.
Chosen copies are the `outputs\outputs\…` paths recorded in the committed receipt.

## Code-read findings (latent; none triggered on run11)

Carried from lens 32 (`m50-32-collect.md`), re-confirmed against current lines; severity
unchanged. Run11 impact in each case: **none**, for the present-and-hashed reason stated.

- **37-1 MINOR (conditional; was MAJOR-conditional in lens 32): optional fail-open.**
  Present file + absent recorded hash → silent skip, no receipt entry (`:298-299,313-314`);
  `utility.json` is then still consumed (:598). Malformed-but-present hashes fail closed via
  `_norm_hash` (:178-184). Run11: all three optionals present with hashes and verified.
- **37-2 MINOR: `verified.json` fallback dead for the real ops shape.** `_expected_hash`
  (:207-216) passes `files[…]` values — ops dicts `{"sha256":…,"size":…}` — to `_norm_hash`,
  which demands a string; fallback would raise instead of verifying. Fail-closed, and
  unreachable on run11 (complete `summary_run.hashes`; receipt sources prove it). Note the
  fallback being dead means the driver itself never uses the ops anchor in Verification 3 —
  that cross-check is auditor-side only.
- **37-3 MINOR: `subspaces.pt` presence not required by the driver** despite being in the
  collect contract (:13; `resolve_artifacts` :136-148 requires only summary/manifest/results);
  silent skip if missing. Run11: present and verified. Same for `training_log.json`.
- **37-4 MINOR: canonical manifest hash optional.** Absent `manifest_sha256` → `None` in
  receipt, never gated (:282-293,334). Run11: present, `true`.
- **37-5 INFO: driver-unchecked recorded artifacts** — `cache_h24/overlap_frames/
  j24_spectrum/data_manifest` hashes exist in `summary_run.json` but are outside
  `_OPTIONAL_HASHED` (:101-105). Run11: independently verified to match (Verification 4);
  the *guarantee* still does not extend to them, and `overlap_frames.pt` matters to
  `reports/exp6-run11/overlap_summary.json` provenance (outside this lens).
- **37-6 INFO (unchanged):** import-primary `render()` unwrapped (:466-470), late-stage
  partial outputs possible after `summary.json` write (:610-624) — plot/output semantics,
  not the hash chain; not exercised here.

## Residuals / UNKNOWN

- **Trust root (INFERRED, mitigated on run11):** `summary_run.json` is the root of the
  driver's comparisons and is itself compared against nothing by the driver (its SHA is
  only recorded, :331). A coordinated rewrite of summary+manifest(+fresh canonical)+results
  would pass the driver. On run11 the ops `verified.json` independently hashes
  `summary_run.json` (and everything else) and agrees, so the chain is cross-anchored for
  this run provided `verified.json` preservation is trusted (UNKNOWN: its own provenance
  outside the collected dir was not audited in this lens).
- **TOCTOU (INFERRED, low):** files hashed, then re-read for analysis (:593-598); no
  protection against a local swap in between. Not testable read-only here.
- **UNKNOWN:** whether analysis consumed exactly the hashed bytes on the original run11
  invocation (only the verify stage was rerun; the committed receipt's exact reproduction
  is strong but indirect evidence).

## Bottom line

Run11's committed `reports/exp6-run11/summary.json` provenance is reproducible: re-running
only the hash-verify stage on the collected dir yields the identical receipt, independent
hashlib recomputation agrees on all 7 driver checks plus the canonical manifest hash, and
ops `verified.json` cross-anchors `summary_run.json` itself. Accept the run11 hash chain as
VERIFIED; treat findings 37-1…37-4 as latent code hardening, not run11 defects.
