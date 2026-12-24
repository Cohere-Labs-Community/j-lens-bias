# AUDIT 01 — Freeze fidelity (§9 items 1–16)

Check date: 2026-12-09. Verdict: **PASS**.

Scope: current NEW Exp-6 implementation only, against `SYNTHESIS-FREEZE.md` §9 (including the authoritative v1.2 erratum) and `DISPOSITION.md` gates. Baseline `7caa069` pilot code was treated as context, not as Exp-6 implementation. Read-only source audit; no subagents.

## Mismatches

**None found** for §9 items 1–16.

## Verification evidence

- Source inspection covered `src/bbq_jpp/{exp6_data,exp6_runner,exp6_analysis,das_train,downstream,diffpca,controls,overlap}.py`, `scripts/{build_kaggle,collect_analyze_exp6,overlap_analysis}.py`, and the Exp-6 tests.
- `tests/test_exp6_analysis.py`: **55 passed** (36.35s).
- `tests/test_exp6_data.py tests/test_das_train.py tests/test_downstream.py tests/test_overlap.py tests/test_exp6_runner.py tests/test_collect_analyze_exp6.py tests/test_build.py tests/test_overlap_analysis.py`: **302 passed** (226.27s).
- Test command required `PYTHONPATH=src`; an initial invocation without it failed during collection with `ModuleNotFoundError: bbq_jpp` and was not treated as a product failure. No source changes were made for this audit.
- Held-out numerical results, pinned-stack Kaggle behaviour, and execution of the procedural rerun remain outside this source-fidelity verdict.
