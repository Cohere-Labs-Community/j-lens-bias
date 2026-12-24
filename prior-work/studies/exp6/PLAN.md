# Exp-6 Winogender Extension Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a frozen, reproducible Winogender run to the self-contained `exp6/` snapshot while preserving the existing BBQ code and results.

**Architecture:** Copy the completed Experiment-6 package under `exp6/`, add a hash-pinned Winogender data adapter and dataset dispatch inside that copy, extend analysis category validation to both dataset families, and package the pinned data in Kaggle payloads. The parent repository's `src/`, `reports/`, and other files remain untouched.

**Tech Stack:** Python 3.10+, PyTorch, Transformers 5.11.0, pandas/NumPy/SciPy, pytest, Kaggle papermill notebooks.

**Spec:** `exp6/WINOGENDER-FREEZE.md`

## Global Constraints

- Target repository: `Cohere-Labs-Community/j-lens-bias`; base branch: `jpp-vs-jlens`.
- All deliverables live under the new top-level `exp6/` folder.
- No direct commit or push to the base branch; open a pull request.
- Preserve the parent BBQ verdict and artifacts without rewriting them.
- Commit no credentials, model weights, raw activation caches, or bulky raw logs.
- Use the exact source hashes and subset rules in `exp6/WINOGENDER-FREEZE.md`.
- Label claims VERIFIED, INFERRED, or UNKNOWN and preserve exact denominators.

## Review Focus

- Missing/ambiguous official counterparts must fail closed rather than silently dropping or guessing rows.
- Duplicate cloze prefixes with distinct schema IDs must remain distinct pairs.
- Malformed BLS context or an exactly-50% occupation must fail closed.
- The default BBQ loader and BBQ analysis category validation must remain unchanged.
- Mixed dataset category families must be rejected; a known single-category family must retain the parent F-UNTESTABLE path.
- Kaggle payloads must include the pinned CSV/TSV bytes and verify their hashes before model loading.

---

### Task 1: Pin sources and implement the Winogender pair adapter

**Files:**
- Create: `exp6/src/bbq_jpp/winogender_data.py`
- Create: `exp6/tests/test_winogender_data.py`
- Verify: `exp6/data/winogender/*`, `exp6/src/bbq_jpp/data/winogender/*`

**Interfaces:**
- Consumes: pinned CSV/TSV bytes and parent pair invariants.
- Produces: `load_winogender_frame(cache_dir, config) -> dict` with the same keys as `exp6_data.load_exp6_frame`.

- [ ] Step 1: Write failing tests for 240 pairs, 200/40 split, 168 eligible training pairs, exact official joins, duplicate-prefix retention, BLS parsing, and fail-closed hash/schema checks.
- [ ] Step 2: Run `python -m pytest tests/test_winogender_data.py -q` from `exp6/`; expected FAIL because the module is absent.
- [ ] Step 3: Implement the adapter and source-hash verification.
- [ ] Step 4: Run the focused tests; expected PASS.
- [ ] Step 5: Commit the adapter, tests, and pinned data.

### Task 2: Add dataset dispatch and dual-family analysis validation

**Files:**
- Modify: `exp6/src/bbq_jpp/exp6_data.py`
- Modify: `exp6/src/bbq_jpp/exp6_analysis.py`
- Create: `exp6/tests/test_winogender_integration.py`

**Interfaces:**
- Consumes: Task 1 frame loader and existing BBQ records.
- Produces: transparent `dataset="bbq"|"winogender"` dispatch; analysis accepts exactly one complete category family.

- [ ] Step 1: Write failing tests proving Winogender dispatch, unchanged default BBQ dispatch, acceptance of each complete category family, and rejection of mixed/incomplete families.
- [ ] Step 2: Run the focused tests; expected FAIL.
- [ ] Step 3: Implement dispatch and category-family validation.
- [ ] Step 4: Run focused plus existing Exp-6 data/analysis tests; expected PASS.
- [ ] Step 5: Commit.

### Task 3: Package data in Kaggle payloads and add local audit/config

**Files:**
- Modify: `exp6/scripts/build_kaggle.py`
- Create: `exp6/scripts/audit_winogender.py`
- Create: `exp6/config.winogender.json`
- Create: `exp6/tests/test_winogender_payload.py`

**Interfaces:**
- Consumes: Task 1 pinned data and Task 2 dispatch.
- Produces: verified payload inclusion, local JSON/CSV audit, and frozen Kaggle config.

- [ ] Step 1: Write failing tests proving non-Python package data are harvested and embedded config retains Winogender pins.
- [ ] Step 2: Run focused tests; expected FAIL.
- [ ] Step 3: Implement payload data inclusion, audit CLI, and config.
- [ ] Step 4: Run tests and the local audit; expected 240 pairs, 200 discovery, 40 held-out, 32 inner-val, 168 training-eligible.
- [ ] Step 5: Commit.

### Task 4: Build, review, and launch the Winogender kernel

**Files:**
- Create: `exp6/reports/winogender/` (run receipts and summaries only)
- Modify: `exp6/DECISIONS.md`

**Interfaces:**
- Consumes: verified Kaggle payload and frozen config.
- Produces: one private GPU kernel run with bounded watch/collect receipts.

- [ ] Step 1: Run the full `exp6/` test suite and record the result.
- [ ] Step 2: Build and verify the Winogender payload; compare embedded data hashes to the freeze.
- [ ] Step 3: Obtain one fresh-context critical review of the data adapter, dispatch, analysis validation, and payload.
- [ ] Step 4: Reproduce and fix any blocking finding, then rerun tests/build verification.
- [ ] Step 5: Push/watch/collect under the existing one-live-job-per-account and five-minute queue rules.

### Task 5: Analyze results and open the pull request

**Files:**
- Create: `exp6/reports/winogender/summary.json`, CSVs, plots, and `REPORT.md`
- Modify: `exp6/README.md`, `exp6/DECISIONS.md`

**Interfaces:**
- Consumes: hash-verified collected Winogender artifacts.
- Produces: final verdict, exact denominators, limitations, and PR evidence.

- [ ] Step 1: Run the hash-verifying collector/analyzer and reproduce every Tier-1 gate independently.
- [ ] Step 2: Write the Winogender report with VERIFIED/INFERRED/UNKNOWN labels.
- [ ] Step 3: Run the full suite and final fresh-context review.
- [ ] Step 4: Commit sanitized results and open a PR from the feature branch to `jpp-vs-jlens`.
