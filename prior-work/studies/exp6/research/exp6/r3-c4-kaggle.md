# R3-C4 — Critical runtime / Kaggle-integrity review

Check date: 2026-12-09. Reviewer scope: `SYNTHESIS-FREEZE.md` §5, `w1-07-kaggle-audit.md`, `src/bbq_jpp/exp6_runner.py`, `scripts/build_kaggle.py --entrypoint`, and `ops/kaggle_ops.py collect --required`. Read-only review; no Kaggle contact and no subagents. Local builds were written only under the approved temp directory.

Labels: **VERIFIED** = directly observed in cited code or local command output; **INFERRED** = consequence of that evidence; **UNKNOWN** = not established offline.

## Verdict

**BLOCKED for the documented Kaggle launch/collect workflow.** The Exp-6 payload itself builds and verifies, and credential isolation is unchanged, but the implemented output names do not match the audit's proposed collect contract and ops has no entrypoint-aware Exp-6 default. A default collect of a successful Exp-6 kernel fails; an explicit but incomplete `--required` set can pass. Fix the collect contract before launch.

There are also two major integrity gaps: `results.jsonl` is not the crash-safe/hash-chained journal promised by the Kaggle audit, and the frozen M0/M1 protocol is not fully enforced (held-out clean scoring precedes M1, while config accepts non-frozen ladder/count/step knobs). Within one immutable payload, the implemented ladder choice is deterministic and is recorded before edited held-out evaluation; no code path selects it from held-out outcomes.

## Findings

### B1 — BLOCKING — Exp-6 output contract and ops collect are not bound together

**Evidence (VERIFIED).**

- The runner writes `manifest_exp6.json`, not `manifest.json`: `src/bbq_jpp/exp6_runner.py:1114-1116`.
- It writes `subspaces.pt`, `results.jsonl`, `training_log.json`, `utility.json`, and `summary_run.json`: `src/bbq_jpp/exp6_runner.py:1518-1529`, `:1532-1533`, `:1778`, `:1854`.
- The Wave-1 audit's proposed required set is `manifest.json`, `results.jsonl`, `subspaces.pt`: `research/exp6/w1-07-kaggle-audit.md:217-223`.
- Ops still defaults to the pilot pair `("manifest.json", "units.jsonl")`: `ops/kaggle_ops.py:50`, `:313-322`. `collect()` only checks whatever names the caller supplies: `ops/kaggle_ops.py:855-907`.
- The build record knows the entrypoint (`scripts/build_kaggle.py:713-735`), but `collect()` does not use it to select or validate an Exp-6 contract.

**Attack / consequence (INFERRED).** A complete Exp-6 run collected without `--required` fails on the two pilot filenames. The audit's literal proposed command also fails because `manifest.json` is absent. Conversely, `--required results.jsonl` can report `required_ok=true` without the manifest, frames, or run summary. Thus the mandatory collection gate does not enforce the experiment's evidence contract.

**Required fix.** Define one authoritative Exp-6 required set using the actual names (at minimum `manifest_exp6.json`, `results.jsonl`, `subspaces.pt`, `summary_run.json`), select it from `build.json.entrypoint` or require an explicit reviewed contract, and add a test that a default Exp-6 collect rejects a partial output set.

### M1 — MAJOR — `results.jsonl` is incremental but not crash-safe, hash-chained, or resumable

**Evidence (VERIFIED).**

- The audit explicitly requires per-row append with flush/fsync and cites the pilot hash-chain pattern: `research/exp6/w1-07-kaggle-audit.md:180-181`, `:146-152`.
- Exp-6 opens the file with `"w"` and each row gets only `write()` + `flush()`; there is no `os.fsync`, sequence number, previous-row hash, row hash, expected-row manifest, or resume logic: `src/bbq_jpp/exp6_runner.py:1571-1576`.
- The pilot implementation has exactly those protections: `src/bbq_jpp/runner.py:340-373`, `:406-414`.
- A kernel exception becomes `terminal_error` in watch: `ops/kaggle_ops.py:833-843`; collect then refuses anything except local state `complete`: `ops/kaggle_ops.py:863-867`.

**Attack / consequence (INFERRED).** A late eval crash can leave a partial final JSON line or rows that were flushed to the OS but not durably synced. There is no way to distinguish a complete prefix from tampering or to resume without rerunning the whole kernel. Because ops refuses ERROR-state collection, the surviving partial journal is normally stranded—the opposite of the audit's stated crash mitigation.

**Required fix.** Reuse the pilot's `seq`/`prev`/`record_sha256` append format, fsync each row, write an expected-key/row-count contract before eval, validate the chain on read, and provide a reviewed terminal-error harvest path that preserves status/source evidence.

### M2 — MAJOR — M0/M1 are deterministic and recorded, but the pre-held-out freeze is not fully enforced

**Evidence (VERIFIED).**

- M0 is persisted at `src/bbq_jpp/exp6_runner.py:1308`; M1 and its decision are persisted at `:1381-1393`, before phase-5 edited held-out evaluation at `:1604-1731`.
- However, the eval pairs' clean scores are captured at `:1341-1347`, before M1 at `:1361-1394`. The freeze labels these gates “pre-held-out-scoring”: `research/exp6/SYNTHESIS-FREEZE.md:42-44`; Wave-1 is stricter: “before any held-out scoring” (`research/exp6/w1-14-das-feasibility.md:237-243`).
- `parse_exp6_config()` accepts arbitrary `ks`, `restarts`, `train_pairs_cap`, `eval_pairs`, `control_pairs`, `utility_items`, `epochs`, `steps_per_fit`, and custom shuffled/random ladders: `src/bbq_jpp/exp6_runner.py:264-283`.
- An explicit `steps_per_fit` removes the 50→30 epochs fallback candidate entirely: `src/bbq_jpp/exp6_runner.py:776-778`, `:817-828`.

**Attack / consequence (INFERRED).** There is no post-hoc held-out-outcome branch in `project_plan()`: given the same config and measured rates, the ladder is deterministic. But an operator can pre-select non-frozen denominators/ladders/steps in a newly hashed payload, and the literal temporal gate is already crossed by clean held-out scoring. The implementation therefore does not fail closed on the frozen protocol even though the default config is sensible.

**Required fix.** Move held-out capture/scoring after M1, or explicitly amend the freeze to define “held-out scoring” as edited-arm scoring. Add an Exp-6 config validator that pins the frozen counts, k grid, restart count, ladders, and fallback semantics; reject explicit `steps_per_fit` for the confirmatory run unless separately pre-registered.

### M3 — MAJOR — Tier-1 fallback covers numerical G-EQ failure, not G-EQ runtime failure, and does not enforce the ≥20-pair minimum

**Evidence (VERIFIED).**

- The runner takes `discovery_pairs[:20]` but accepts any non-empty list: `src/bbq_jpp/exp6_runner.py:1158-1162`.
- It calls `equivalence_check()` directly and selects Tier-1 only when `geeq_max > 1e-3`: `:1183-1229`. There is no fallback around a Tier-2 shim/rotary/block-signature exception.
- The downstream shim deliberately raises on unsupported signatures or rotary failures: `src/bbq_jpp/downstream.py:566-576`, `:581-589`.
- The freeze requires ≥20 calibration pairs and Tier-1 fallback: `research/exp6/SYNTHESIS-FREEZE.md:43`.

**Attack / consequence (INFERRED).** On the pinned Kaggle stack, a Tier-2 incompatibility that manifests as an exception aborts the kernel instead of selecting the advertised Tier-1 fallback. A reduced frame with fewer than 20 discovery pairs can also pass the M0 guard and produce an under-powered equivalence decision. The normal full frame should have 2,544 discovery pairs, so the latter is a fail-closed defect rather than the expected production path.

**Required fix.** Require at least 20 G-EQ pairs (and record category/template coverage), and distinguish numerical inequivalence from “Tier-2 could not be evaluated.” The latter should either select Tier-1 with the exception class/message recorded, or fail explicitly under a reviewed rule—not silently bypass the fallback.

### m1 — MINOR — G-EQ tolerance is numerically strict, but its evidence base is narrow

**Evidence (VERIFIED).** The frozen tolerance is implemented exactly as max absolute fixed-margin difference ≤ `1e-3`: `src/bbq_jpp/exp6_runner.py:161`, `:1187-1214`; `src/bbq_jpp/downstream.py:720-849`. The comparisons are both directions on k∈{1,16}. The runner uses the first 20 sorted discovery pairs: `src/bbq_jpp/exp6_runner.py:1159`, `:1183`. Sorting is category→template→pair id: `src/bbq_jpp/exp6_data.py:377-381`.

**Assessment (INFERRED).** `1e-3` logp is stringent relative to the frozen D threshold `0.25` and is stricter than Wave-1's original `5e-3`; it is not a loose tolerance that could hide a material margin discrepancy. But the first 20 sorted pairs are a narrow, single-category and potentially single-template slice, and the check uses diff-PCA frames rather than learned frames. It establishes implementation equivalence on those edits, not uniform equivalence over every learned-frame edit norm. Record per-category maxima and edit norms; do not silently loosen the frozen tolerance.

### m2 — MINOR — M1 timing probes have no safety margin and M0 does not record the actual GPU

**Evidence (VERIFIED).**

- Tier-2 step timing is extrapolated from the first two pairs at k=8: `src/bbq_jpp/exp6_runner.py:1234-1265`. Tier-1 timing is one k=8 step on repeated items from the first pair: `:1267-1307`.
- The projection compares directly to 5.5 h with no uncertainty/safety factor: `src/bbq_jpp/exp6_runner.py:744-828`.
- M0 records throughput, QR time, G-EQ, and tier, but no device name, capability, or peak memory: `:1204-1215`.
- The shared loader requires CUDA and FP16 but does not assert T4: `src/bbq_jpp/runner.py:81-83`, `:114-117`.

**Assessment (INFERRED).** The decision rule is reproducible, but a transient rate measurement or unrepresentative prompt lengths can move a boundary case to a cheaper ladder. The 5.5 h value is a projection gate, not an enforced runtime deadline. Add device/memory receipts and a pre-registered safety factor or repeated timing probes; preserve the observed rates and chosen rung in the manifest as is done now.

### m3 — MINOR — execution-failure labeling is honest at summary level, but the failure path itself is not budgeted

**Evidence (VERIFIED).** On `plan["execution_failure"]`, the runner skips gradient training and expensive controls, emits clean/full/diff-PCA rows, and writes `status="EXECUTION_FAILURE"`: `src/bbq_jpp/exp6_runner.py:1381-1393`, `:1409`, `:1646-1650`, `:1815-1818`. There is no separate projection showing that this reduced S1/full/clean/utility/overlap path fits the remaining session.

**Assessment (INFERRED).** No silent promotion occurs; the run summary is truthful. However, if capture plus the failure-path eval exceeds the Kaggle session, the kernel may ERROR before the honest summary is written. Budget the failure path explicitly and consider writing its planned status immediately after M1 (already done) plus a terminal failure receipt.

## Verified passes

- **Exp-6 entrypoint build (VERIFIED).** Local notebook build and verify succeeded with `--entrypoint bbq_jpp.exp6_runner`: 289,829 bytes, payload `23a1ab626738a366804161d2b5ec902628c6b9c09b62d9e127acc886a9f94818`. Local script build and verify succeeded: 260,299 bytes, payload `882f639c9263677d5b6e035884cee8e4d19841f02b3857a23921c488ddf756cb`. Both are far below the 950,000-byte cap (`scripts/build_kaggle.py:50`, `:682-683`).
- **Exp-6 modules shipped (VERIFIED).** The notebook harness contains 20 files, including `exp6_runner.py`, `exp6_data.py`, and `exp6_analysis.py`; rendered cell 1 checks `src/bbq_jpp/exp6_runner.py` and invokes `python -m bbq_jpp.exp6_runner`. Static verify re-derives tar/member/config/entrypoint hashes (`scripts/build_kaggle.py:586-623`).
- **Credential isolation unchanged (VERIFIED by diff and code).** The only ops changes are required-artifact parsing/plumbing and entrypoint plumbing. Account-scoped token resolution, generic-token refusal, throwaway credential home, child-only token env, identity assertion, sanitized receipts, and redirect bearer stripping remain at `ops/kaggle_ops.py:184-209`, `:387-431`, `:574-614`, `:934-969`. No credential was read for this review.
- **Metadata / kernelspec (VERIFIED).** Private + GPU + internet, empty source lists, forbidden-key rejection, nbformat 4.5, exact `python3` kernelspec, and no execution state remain enforced at `scripts/build_kaggle.py:566-644`.
- **Offline regression tests (VERIFIED).** `python -m pytest -q tests/test_exp6_runner.py tests/test_build.py` → **88 passed in 125.34 s**. These tests cover the builder and pure runner helpers, but not a full `run_exp6()` Kaggle-output/collect integration.

## Bottom line

Build/security plumbing: **PASS**. Scientific runtime integrity: **NOT READY**. Resolve B1, M1, M2, and M3 before launching the confirmatory `asura212` kernel; the remaining minor items should be fixed or explicitly accepted in the run manifest.
