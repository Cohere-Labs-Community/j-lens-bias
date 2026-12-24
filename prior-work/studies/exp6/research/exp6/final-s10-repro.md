# S10 critical review — reproducibility

- **Check date:** 2026-12-12.
- **Scope:** run-11 payload identity versus committed source at push; run 3–7 determinism claim; report artifact hashes versus collected files and `summary_run.json`; bootstrap-seed disclosure.
- **Method:** read-only repository/run inspection plus an isolated Git-archive rebuild in `C:\Users\AstralK\AppData\Local\Temp\opencode\s10-run11-tree`. No subagents; no repository source edits.
- **Verdict:** **PASS WITH ONE MINOR CORRECTION.** Run-11 payload and all checked artifact hashes reproduce exactly. The report's blanket run 3/4/5/6/7 determinism statement overstates available evidence: run 6 has no collected `results.jsonl`, so only runs 3/4/5/7 can be confirmed byte-identical. This does not change the run-11 FAILURE verdict.

## 1. Run-11 payload hash versus committed tree — VERIFIED

Push receipt `runs/7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07/asura212/s0/receipts/1797016615264-push-816606.json:4-16` records:

- kernel `asura212/qj-7fc40255a01c-s0`, version 1;
- payload `7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07`;
- pushed at `2026-12-11T19:16:55.263692+00:00`.

I exported **commit `cb18abc829d200d0b355e7e81514a9ba48ce376c`** with `git archive` (inputs: `src/`, `pyproject.toml`, `requirements.txt`, `notebooks/`, `scripts/`, `config.exp6.json`) into the temp directory, then ran the archived builder:

```text
python scripts/build_kaggle.py build --account asura212 --shard 0 \
  --out <temp>/build --config <temp>/config.exp6.json \
  --entrypoint bbq_jpp.exp6_runner
```

**VERIFIED:** rebuilt payload hash equals the push receipt and report value exactly:
`7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07`.

| Rebuilt file | Bytes | SHA-256 | Byte-identical to `build/kaggle/qj-exp6-v11/` |
|---|---:|---|---|
| `run.ipynb` | 428,529 | `cc41e352db96cd603600ada0ecd1183b324b186becd863b6bda1219f8b064216` | Yes |
| `config.json` | 1,158 | `ff911d36044aa0a0694b40a7e01cb2c46bb274fa6e0488fb14f972fd8aa32629` | Yes |
| `kernel-metadata.json` | 328 | `1dd827bec58cb343277e319478417f91c56f1a07c928c55049c34d6a158f50be` | Yes |

`build.json` has **no differences except `created_at`**; harness map, harness tar hash, notebook/config/metadata hashes, entrypoint, account, slug, and payload hash all match. This independently substantiates the report's drift-checked rebuild claim (`reports/06-minimal-subspace-curve.md:256-257`).

**MINOR wording:** the same report line says “`cb18abc` (+ F19 src changes in-tree at build…)”. Because an archive containing only committed `cb18abc` bytes rebuilds exactly, no additional uncommitted harvested-source delta is needed to explain the pushed payload. Cleaner wording: “F19 is included in `cb18abc`; an isolated archive rebuild of `cb18abc` is byte-identical.”

## 2. Report artifact hashes versus collected files — VERIFIED

Collected root: `runs/7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07/asura212/s0/outputs/outputs/`.

I recomputed SHA-256 over the actual collected bytes, not over another summary. Declared values are from `summary_run.json:91-103`; the report lists the corresponding prefixes at `reports/06-minimal-subspace-curve.md:258-261`.

| Artifact | Bytes | Recomputed SHA-256 | Matches `summary_run.hashes` |
|---|---:|---|---|
| `manifest_exp6.json` | 680,998 | `2549aac247c8bd4c239007134f647dc676262d77e9697a002643c9ce043c4812` | Yes |
| `manifest.json` (alias) | 680,998 | `2549aac247c8bd4c239007134f647dc676262d77e9697a002643c9ce043c4812` | Yes |
| `results.jsonl` | 16,958,304 | `c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5` | Yes |
| `units.jsonl` (alias) | 16,958,304 | `c12134b277c04bed9a246c0b367f4b3ecadb2479568329ae3bee2892bb88c4e5` | Yes |
| `subspaces.pt` | 1,574,678 | `589e34f9ca283e1cd810af9f2ebe4e8353c8830be81c6fc7488c7cbd25441e8a` | Yes |
| `overlap_frames.pt` | 72,190,049 | `2e0fb14e7649c3768f1d869f259df2622e35b772f423da6ed5b69a1a3648455b` | Yes |

Additional declared artifacts also matched: `training_log.json` (`d9566233…4449a`), `utility.json` (`acaf3c24…440f5a`), `j24_spectrum.json` (`2ac73c96…73d7`), and `cache_h24.pt` (`d6c01372…cdf595`). Thus **all 10 file-hash entries plus both alias entries** in `summary_run.hashes` matched; the eleventh hash key is the canonical `data_manifest_sha256`, not a file digest.

`summary_run.json` cannot hash itself. Its actual collected-file SHA-256 is
`93ad1e7113927cf7856139a2dd4221704ece3bc489e32dc384022f0f0d7df5aa`, exactly the value recorded in committed `reports/exp6-run11/summary.json:54` under `_collect_analyze.verification.summary_run_sha256`. **VERIFIED:** the analysis summary closes the raw-summary provenance gap.

## 3. Run 3–7 determinism claim — PARTIAL; report correction required

The report states: “results.jsonl is byte-identical across runs 3/4/5/6/7 (same sha256)” (`reports/06-minimal-subspace-curve.md:299-301`). Recomputed evidence:

| Run | Payload directory | Collected `results.jsonl` | Bytes | SHA-256 |
|---:|---|---|---:|---|
| 3 | `380d9ab4…` | Present | 2,561,091 | `f4d2b19748438c6da99607836ac35c08e917034fb81fad9b160ce6094072734b` |
| 4 | `9341c5e1…` | Present | 2,561,091 | `f4d2b19748438c6da99607836ac35c08e917034fb81fad9b160ce6094072734b` |
| 5 | `0bcfc17e…` | Present | 2,561,091 | `f4d2b19748438c6da99607836ac35c08e917034fb81fad9b160ce6094072734b` |
| 6 | `33c05677…` | **Absent** | — | — |
| 7 | `625607e3…` | Present | 2,561,091 | `f4d2b19748438c6da99607836ac35c08e917034fb81fad9b160ce6094072734b` |

Run 6's directory contains only `state.json` and preflight/push/watch receipts; neither it nor `runs/run6-cli-output/` contains `results.jsonl`. Therefore run 6 is **UNKNOWN**, not a successful comparison. The safe claim is:

> **VERIFIED:** `results.jsonl` is byte-identical across runs 3/4/5/7 (SHA-256 `f4d2b197…2734b`). Run 6's result artifact is unavailable locally, so the five-run statement cannot be fully verified.

**INFERRED scope:** this supports record-level determinism of the shared capture/eval execution-failure prefix across four available runs. It does not establish bitwise determinism of completed DAS training or of run 11 (whose `results.jsonl` is a different, 16,958,304-byte artifact).

## 4. Bootstrap seed disclosure — VERIFIED

`reports/06-minimal-subspace-curve.md:264-266` explicitly discloses analysis B=9999 and **bootstrap seed 20261209**. Committed analysis output `reports/exp6-run11/summary.json:1519-1526` records:

```json
{"seed": 20261209, "n_boot": 10000,
 "tier1_seed": 5817243394850404759,
 "control_seed": 5817243394850404759,
 "eval_seed": 6093217522494164842}
```

Code path is consistent: `scripts/collect_analyze_exp6.py:385-394` passes `analysis.DEFAULT_SEED`; `src/bbq_jpp/exp6_analysis.py:177` defines it as `20261209`; `:2059-2060` derives separate Tier-1 and eval stratified streams, and `:3295-3297` emits the values above. Thus the disclosed master seed plus the committed derived seeds is sufficient to reproduce the bootstrap streams. No seed-disclosure blocker found.

## 5. Disposition

- **No blocking reproducibility finding.** Payload provenance and all requested collected-artifact hashes reproduce exactly.
- **One report correction (minor):** narrow the determinism sentence to runs **3/4/5/7** and mark run 6 unavailable; optionally clarify that F19 is already in `cb18abc`.
- Evidence scripts and the isolated rebuild remain outside Git under `C:\Users\AstralK\AppData\Local\Temp\opencode\` (`s10_rebuild.py`, `s10_artifacts.py`, `s10-run11-tree/`).
