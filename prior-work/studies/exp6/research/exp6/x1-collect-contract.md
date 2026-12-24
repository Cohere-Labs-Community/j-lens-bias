# X1 — Exp-6 collect contract cross-check (kernel `astralks/qj-2bcb1fa28948-s0`)

- **Check date:** 2026-12-09. **Scope:** read-only cross-check of runner output-writing
  (`src/bbq_jpp/exp6_runner.py`), ops collect (`ops/kaggle_ops.py`), and analyzer
  expectations (`scripts/collect_analyze_exp6.py`). No Kaggle contact, no subagents.
- **Labels:** VERIFIED = read in code / pilot `verified.json` on disk; INFERRED =
  arithmetic from code constants; UNKNOWN = decided at runtime on Kaggle.

## 1. Recommended exact collect invocation (VERIFIED components)

```powershell
python ops/kaggle_ops.py collect --build-dir build/kaggle/qj-exp6-astral --account astralks --required manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt
```

- `--build-dir build/kaggle/qj-exp6-astral`: its `kernel-metadata.json` id is
  `astralks/qj-2bcb1fa28948-s0` (payload `2bcb1fa28948…ea`, slug `qj-2bcb1fa28948-s0`,
  shard 0). The sibling `build/kaggle/qj-exp6/` has identical payload but metadata id
  `asura212/…` — `collect` verifies `record.account == --account` (`kaggle_ops.py:862-867`
  via `verify`), so the astral dir is the correct one for `--account astralks`.
- `--run-root` omitted → default `runs` (`kaggle_ops.py:1113`); `--dest` omitted →
  default `run_root/<payload_hash>/<account>/s<shard>/outputs` (`kaggle_ops.py:535-538,870`),
  i.e. `runs/2bcb1fa28948b786e5fc7f6038f2d4e8920a256737076c89477abfca79a7e0ea/astralks/s0/outputs`.
- **Precondition (VERIFIED):** ops state must be `complete` with an accepted version proof,
  else `collect` raises `state_not_complete` / `version_unverified` (`kaggle_ops.py:864-867`).
  `watch` must have finished first; do not collect while QUEUED/RUNNING.
- After collect, run the analyzer against the **dest dir itself** (not `dest/outputs`):
  `python scripts/collect_analyze_exp6.py --run-dir runs/2bcb1fa28948…/astralks/s0/outputs --out-dir reports/exp6`
  (see §6 for why both nestings happen to work, and the canonical choice).

## 2. Every file the runner produces in `--out-dir` (VERIFIED inventory)

All paths are `out / <name>` where `out = Path(cfg["output_dir"])`
(`exp6_runner.py:1623-1624`); the Kaggle build forces
`output_dir = /kaggle/working/outputs` (`scripts/build_kaggle.py:550`, enforced again at
`:858,:987`). `d_model = 2560` (Qwen3.5-4B geometry assertion, `runner.py:94`; complement
frame `[d, d-8]` = 2552 cols referenced at `exp6_runner.py:83-86`).

| # | File (in `out/`) | Written where / when | Approx size | In explicit `--required`? | In default required? |
|---|---|---|---|---|---|
| 1 | `manifest_exp6.json` | `exp6_runner.py:1706-1707` (Phase 0, before scoring/model load), then rewritten in place by `_update_manifest_execution` (`:1597`) at M0/M1/pre-eval/final | INFERRED ~5–15 MB (full pair records for discovery 2544 + heldout 590 + subsets; `exp6_data.py:1090` `_entry(..., pair_records=…)`) | **Yes** | No |
| 2 | `cache_h24.pt` | `torch.save(h24_cache, …)` `:1965` after Phase-1 capture | INFERRED ~0.3–1.3 GiB typical, tail >2 GiB possible — see §4 | No | No |
| 3 | `subspaces.pt` | `torch.save(subspaces, …)` `:2210` (always, incl. execution-failure → diffpca only) | INFERRED 0.32 MB (exec-fail) to ~4.4 MB (max ladder) — §4 | **Yes** | No |
| 4 | `training_log.json` | `_write_json` `:2251` | INFERRED <2 MB (≤65 fits × ~26 history rows, `das_train.py:1021`; perm indices ≤10×512 ints) | No | No |
| 5 | `results.jsonl` | streamed `:2335-2341` (flush+fsync/record), count asserted `:2546-2550` | INFERRED ~11–18 MB (22,528–36,096 records × ~500 B — §4) | **Yes** | No |
| 6 | `utility.json` | `:2603` | INFERRED <0.1 MB (128 items × ≤3 arms) | No | No |
| 7 | `overlap_frames.pt` | `:2617` **only if `lens_maps is not None`** (production `main()` always passes them, `:2770`; direct `run_exp6(lens_maps=None)` skips it, `:2621-2622`) | INFERRED ≤~97 MB (92 MiB) — §4 | No | No |
| 8 | `j24_spectrum.json` | `:2619`, same condition as #7 | INFERRED <0.1 MB | No | No |
| 9 | `summary_run.json` | first written `:2712`, rewritten `:2729,:2748,:2752` (hash refresh after manifest update + alias hashes) | INFERRED <0.2 MB | **Yes** | No |
| 10 | `manifest.json` | byte-copy alias of #1, `:2732` (`_copy_file_fsync`, sha asserted `:2736`) | = #1 exactly | No (alias only) | **Yes** |
| 11 | `units.jsonl` | byte-copy alias of #5, `:2733` (sha asserted `:2737`) | = #5 exactly | No (alias only) | **Yes** |

Plus, produced *inside* `out/` by `main()` before `run_exp6` (VERIFIED):
`out/lenses/qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt` (406,333,179 B)
and `…/jpp/Salesforce-wikitext/Qwen3.5-4B_jpp_lens.pt` (406,334,257 B)
(`exp6_runner.py:2770` → `runner.py:125-138` `download_lenses(..., lens_dir=out/"lenses")`
with `hf_hub_download(local_dir=lens_dir)` preserving repo subpaths; sizes VERIFIED from the
pilot collect, `research/exp6/w1-04-exp1-inventory.md:42-43`). HF sidecars
(`lenses/.cache/huggingface/…/.gitignore`, `CACHEDIR.TAG`, 2×`.lock`, 2×`.metadata`, ~0 B)
also appear (pilot `verified.json`, §5).

**Hashes recorded in `summary_run.json`** (`:2627-2645`): data-manifest, manifest_exp6,
subspaces, results, training_log, utility, cache_h24, overlap_frames (or `None`), j24_spectrum
(or `None`), and post-copy alias hashes `manifest_json_sha256`/`units_jsonl_sha256` (`:2738-2739`).

## 3. Required-set contract: default vs explicit (VERIFIED)

- **Default set** = `("manifest.json", "units.jsonl")` only (`kaggle_ops.py:50`;
  `parse_required_artifacts(None)` returns it, `:321-322`; CLI `--required` default `None`,
  `:1139-1141`). Passing **no** `--required` therefore requires only the two aliases.
- **Explicit set** = runner's `REQUIRED_ARTIFACTS` (`exp6_runner.py:210-212`) =
  `manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt` — exactly the invocation
  in §1, and exactly what `collect_analyze_exp6.py:12-13` documents upstream.
- **Required ≠ downloaded (load-bearing):** `collect` downloads *every* file the Kaggle API
  lists (`api_output` called without the `only=` filter, `kaggle_ops.py:875`; the filter
  exists at `:998,1043` but no CLI flag exposes it). `--required` only gates the verdict:
  missing → `verified_partial` receipt + exit 6 after download (`:876-908`). So aliases,
  `cache_h24.pt`, lenses, payload tree, etc. are downloaded regardless of the required set.
- **Why explicit is necessary:** under the default set, a run missing `summary_run.json` or
  `subspaces.pt` would still verify OK — but the analyzer then fails closed
  (`collect_analyze_exp6.py:136-138` requires `summary_run.json`; `:139-148` requires
  manifest/results under canonical *or* alias names). Conversely the aliases (#10/#11) are
  copied only in Phase 9 (`:2732-2733`): a crash after Phase 6 but before Phase 9 leaves
  canonical files present and aliases absent — the default set would falsely fail such a run,
  the explicit set correctly passes it. **Use the explicit set.**
- Parsing (VERIFIED): comma-separated string or sequence; empty/duplicate/backslash/
  trailing-slash/unsafe names raise `ValueError` → `invalid_required` (`:313-353,:858-861`).
  Do **not** prefix names with `outputs/` — resolution tries `name` then `outputs/<name>`
  (`resolve_required`, `:299-310`; refetch-once on miss, `:879-882`).

## 4. Size estimates (INFERRED arithmetic; caps VERIFIED)

Caps (`Limits`, `kaggle_ops.py:138-142`): **500 files, 2 GiB per file, 8 GiB per run**,
enforced while streaming (`:1036-1037`, `:1062-1066`). Download is **atomic**: all files are
staged to `.part-*` temps and only `os.replace`d after *every* file succeeds (`:1055-1074`) —
one oversize file aborts the whole collect with nothing delivered.

- **`subspaces.pt`:** fp32 frames `[2560, k]`, ks=[1,2,4,8,16] (Σk=31). Learned: 3 restarts ×
  31 = 93 cols; diffpca: 31 cols; shuffled: B×Σ(shuffled_ks) cols (`:2184-2199`).
  Bytes = 2560×cols×4 → B=3/all-k: 2.22 MB; B=5/all-k: 2.86 MB; B=10/{4,8}: 2.50 MB;
  B=10/all-k (ladder max, `shuffled_ladder=[10,5,3]`): **4.44 MB**. Execution-failure:
  diffpca only = 0.32 MB. Tensor count ≤ 15 learned + 5 diffpca + 50 shuffled = 70.
- **`overlap_frames.pt`:** per held-out pair (≤590 pairs; 590 VERIFIED frame count,
  `project_plan` defaults `exp6_runner.py:899`, LEDGER Δ0 2544/590) up to 8 fp32 tensors —
  `J`,`JPP` span frames `[2560, r_eff≤2]` + raw `J_atoms`,`JPP_atoms` `[2560,2]`, plus
  gain-aware equivalents when the adapter exposes `unit_atoms` (production
  `QwenLensAdapter` does, `lenses.py:377`; `exp6_runner.py:1513-1523`):
  ≤ 8 × 2560×2×4 B = 160 KiB/pair → **≤ ~97 MB (92 MiB)** with gain-aware, ~48 MB without;
  less any exclusions (runtime `pairs_with_frames`, UNKNOWN until Phase 8).
- **`results.jsonl`:** exact counts via the runner's own `expected_records_breakdown`
  (reproduced locally): min ladder (S=5,B=3,no SHOULD arms) 22,528 records; max ladder
  (S=20,B=10,all-k, both SHOULD arms) **36,096 records** → ~11–18 MB at ~500 B/record;
  `units.jsonl` alias doubles the download.
- **`cache_h24.pt` (the risk):** `torch.save` of `{pair_id: {neg,nonneg: fp16 [T,2560]}}
  for train (512) + innerval pairs}` (`:1751-1773`,`:1965`; fp16 `[T,d]` per
  `downstream.py:279,324`). Bytes = 2×(512+innerval)×T×2560×2. Innerval count is runtime
  (4 templates/category bottom-hash, `exp6_data.py:528-561`; counts recorded in the manifest,
  UNKNOWN pre-run) and T (prompt tokens) is UNKNOWN (~60–120 plausible). Scenarios:
  innerval=300,T=90 → 0.70 GiB; innerval=600,T=90 → 0.95 GiB; innerval=600,T=120 → 1.27 GiB;
  innerval=900,T=120 → 1.62 GiB; **innerval=1500,T=120 → 2.30 GiB > 2 GiB per-file cap**.
  `cache_h24.pt` is in *neither* required set and the analyzer never reads it — but collect
  downloads it anyway (§3), so a >2 GiB cache would fail the *entire* collect atomically
  even though every required file is tiny. **Flagged risk (INFERRED tail, UNKNOWN actual).**
  Mitigation if it materialises: none available via current CLI (no `--only`/exclude flag);
  would need an ops change (e.g. pass `only=required∪aliases`) or a runner change — decide
  only on evidence (e.g. API listing sizes) if collect fails with `size_cap_exceeded`.
- **Notable other sizes:** two lens files 812,667,436 B total = **0.757 GiB** (0.38 GiB each,
  each < 2 GiB cap); manifest+alias ~10–30 MB; everything else <2 MB each.
- **Totals (INFERRED):** typical ≈ 0.76 GiB (lenses) + 0.5–1.3 GiB (cache) + ~0.1 GiB
  (overlap) + ~0.05 GiB (results/manifest ×2 copies) + payload/config ~5 MB ≈
  **1.4–2.3 GiB ≪ 8 GiB** run cap. File count: runner 11 + lenses 2 + HF sidecars ~6 +
  `payload/` tree (18 `src/bbq_jpp/*.py` + ≤18 `__pycache__/*.pyc` + pyproject +
  requirements) + `config.json` + Kaggle `env.json` ≈ **55–65 files ≪ 500** (pilot collect
  had 54 members incl. the same payload/lens sidecars — VERIFIED pattern).

## 5. Dest layout: root vs `outputs/` (VERIFIED)

- On Kaggle the build forces `output_dir=/kaggle/working/outputs`; Kaggle exposes the whole
  working tree, so API member names are `outputs/<runner file>`,
  `outputs/lenses/…`, `payload/…`, `config.json` (pilot `verified.json` member list on disk
  confirms exactly this shape, incl. `outputs/env.json`).
- Collect writes each member verbatim under dest (`:1045` `target = root / rel`, parents
  created, containment asserted `:1051-1053`): default dest `…/s0/outputs/` therefore gains
  `…/s0/outputs/outputs/manifest_exp6.json` (double `outputs/` — same as pilot),
  `…/s0/outputs/payload/…`, `…/s0/outputs/config.json`, plus collect's own
  `…/s0/outputs/verified.json` (`:898-899`, written after download, not counted in caps).
- `resolve_required` accepts member `name` **or** `outputs/name` (`:306`), so the required
  check passes under either Kaggle prefixing behaviour. Member-name validation rejects
  absolute/`..`/ADS names but allows nested paths (`.cache` segments fine, `:212-226`).
- **Analyzer side:** `_resolve_one` tries `run_dir/<name>` then `run_dir/outputs/<name>`
  (`collect_analyze_exp6.py:124-128`; manifest/results also accept alias names `:81-82,
  139-148`). With `--run-dir` = collect dest, files resolve via the `outputs/` branch.
  (Passing `dest/outputs` also works via the root branch — canonical is the dest dir.)

## 6. Analyzer expectations cross-checked (VERIFIED)

`collect_analyze_exp6.py` fail-closed ordering: hash verification *before* any writes
(`:583-590`). It requires: `summary_run.json` (strict, `:136-138`); manifest
(`manifest_exp6.json` or alias `manifest.json`); results (`results.jsonl` or alias
`units.jsonl`) — sha256 vs `summary_run.json:hashes` (`manifest_exp6_sha256`,
`results_jsonl_sha256`); any present alias must hash byte-identically to canonical
(`:261-276`); manifest internal canonical `manifest_sha256` recomputed (`:280-293`).
Optional-but-checked-if-present: `utility.json`, `training_log.json`, `subspaces.pt`
(`:101-105,295-327`). `overlap_frames.pt`, `cache_h24.pt`, `j24_spectrum.json` are
**not** read by the analyzer (their hashes exist in `summary_run.json` `:2634-2642` but are
unchecked) — they are pure download cost for collect. `utility.json` presence also feeds
`utility_summary` into analysis (`:343-353,589`). All of this is consistent with the §1
command + `--run-dir <dest>`; no analyzer change needed.

## 7. Flags — outputs outside `outputs/` or root surprises

1. **No runner artifact escapes `out/`** (VERIFIED by exhaustive `torch.save`/`_write_json`/
   copy/`open("w")` scan of `exp6_runner.py`): every write is `out/<name>` or the Phase-9
   aliases in `out/`. Rewrites of `manifest_exp6.json`/`summary_run.json` are in-place.
2. **`out/lenses/` nesting (inside outputs, FLAG for cost):** lens downloads land at
   `outputs/lenses/qwen3.5-4b/{jlens,jpp}/…` (0.757 GiB) + HF `.cache` sidecars. Collect
   downloads them all (pilot-verified); harmless to caps at current sizes but pure waste —
   the analyzer recomputes atoms from `subspaces.pt`/records, not from lens files.
3. **Working-tree root members (FLAG, benign):** harness-written `config.json` and
   `payload/` (incl. `__pycache__/*.pyc` created on Kaggle) are exposed by the API and
   downloaded; ~40 files, ~5 MB. They do not collide with required names.
4. **`cache_h24.pt` tail risk (FLAG, load-bearing if realised):** see §4 — the only file
   that can plausibly breach the 2 GiB per-file cap, and because staging is atomic it
   would block delivery of *required* files too. Actual size UNKNOWN until the run ends
   (`summary_run.json:hashes.cache_h24_sha256` is recorded but size is not; Kaggle API
   listing or the failed collect's receipt would evidence it).
5. **Inputs correctly outside outputs:** BBQ frame + model/tokenizer cache go to
   `cache_dir=/kaggle/temp/cache` (`build_kaggle.py:551`; `runner.py:86`; `exp6_data`
   frame load) — not in the working tree, never collected (pilot member list confirms).
6. **Partial-run behaviour:** a crash before Phase 8/9 leaves `overlap_frames.pt`/
   `j24_spectrum.json`/aliases/`summary_run.json` absent while earlier files exist;
   explicit-required collect then reports `verified_partial` (exit 6) with everything
   downloaded — the correct fail-closed signal, not a silent pass.
7. **Execution-failure runs still satisfy the contract:** `subspaces.pt` (diffpca-only),
   `results.jsonl` (clean/full/diffpca), `training_log.json`, `utility.json`,
   `summary_run.json` are all written on the M1 execution-failure path
   (`:2044,2210,2251,2603,2712`), so §1 collect succeeds and the failure surfaces via
   `summary_run.status == "EXECUTION_FAILURE"` in analysis, as designed.

## 8. Bottom line

VERIFIED: the §1 invocation is the exact contract the runner (`REQUIRED_ARTIFACTS`,
`exp6_runner.py:210-212,2663`), ops (`parse_required_artifacts`/`resolve_required`), and
analyzer (`collect_analyze_exp6.py:12-13`) all agree on. Declared caps are comfortably met
on every file except the flagged `cache_h24.pt` tail scenario; dest layout (double
`outputs/`) and root-vs-`outputs/` resolution are handled on both sides. INFERRED/UNKNOWN:
exact M1 ladder (shuffled B/ks, random S), innerval pair count, prompt lengths, and
precise JSON sizes — all runtime-bound, none affecting the command choice.
