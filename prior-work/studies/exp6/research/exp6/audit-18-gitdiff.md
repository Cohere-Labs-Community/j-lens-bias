# AUDIT 18 — Whole-diff regression audit

Check date: 2026-12-09. Scope: `7caa069..HEAD`, with `HEAD = cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69` and base `7caa069da26d17dde109444a8823dc4e66fb9faf`.
Method: read-only Git inspection plus the requested local pilot tests; no subagents, code edits, Kaggle calls, or model execution. This report is the only file written.

## Verdict

**PASS WITH NON-BLOCKING DOCUMENTATION FINDINGS.** No unintended pilot runtime-file modification, deletion, or weakened existing test was found. The requested pilot subset passes: **30 tests and 17 subtests**. The two user-owned report files are correctly absent from all four Exp-6 commits and unchanged at `HEAD`.

| Classification | Files | Interpretation |
|---|---:|---|
| NEW Exp6 | 26 | New config, Exp6 scripts/modules, and their new tests |
| MODIFIED pilot | 3 | Shared builder, shared ops wrapper, and appended builder tests |
| docs | 68 | Decision record, Exp6 report skeleton, and 66 Exp6 research/evidence notes |
| **Total** | **97** | Matches `git diff --stat 7caa069..HEAD` |

Diff total: **97 files, +37,979/-23**. There are **93 additions and 4 modifications**, with **zero deleted or renamed files**.

## Commit history inspected

| Commit | Subject | Audit observation |
|---|---|---|
| `5a93f76` | feat(exp6): minimal subspace curve - DAS rank-k, controls, frozen verdict gates | Main implementation milestone: 89 files, +37,183/-23 |
| `1d0c70b` | docs(exp6): record astralks payload push qj-2bcb1fa28948-s0 | Decision/ledger update only |
| `77cc0e3` | docs(exp6): preserve astralks queue-timeout evidence, kernel deleted per user decision | Evidence preservation only |
| `cbdaa6a` | docs(exp6): token found, unpinned re-push RUNNING in 33s (howtokaggle recovery) | Recovery notes/evidence only |

## Targeted regression findings

### 1. Pilot runtime boundary — VERIFIED clean

Only three pre-existing non-documentation files changed:

- `ops/kaggle_ops.py`: +68/-6; adds entrypoint forwarding and an explicit required-artifact collect contract. The default required set remains `("manifest.json", "units.jsonl")` (`ops/kaggle_ops.py:50`, `:313-355`, `:856-905`).
- `scripts/build_kaggle.py`: +535/-17; adds selectable entrypoint, Exp6 config validation, entrypoint/main-guard verification, and verify-time config revalidation. Default entrypoint remains `bbq_jpp.runner` (`scripts/build_kaggle.py:53`), and non-default entrypoint is the only extra payload-hash input (`:722-736`).
- `tests/test_build.py`: +709/-0; appended Exp6/shared-builder coverage only.

No file under the pre-existing pilot modules (`src/bbq_jpp/config.py`, `data.py`, `prompts.py`, `runner.py`, `editing.py`, `analysis.py`, etc.) changed. No notebook/template, pilot config, requirements lock, or historical report was deleted or rewritten.

### 2. `tests/test_build.py` — VERIFIED no assertions removed

`git diff --numstat 7caa069..HEAD -- tests/test_build.py` reports **709 additions, 0 deletions**. The sole hunk starts after old line 891 (`@@ -891,0 +892,709 @@`), so the entire pre-existing test body is retained. New coverage begins at `tests/test_build.py:892` and adds entrypoint, required-artifact, config-pin, main-guard, and tamper/re-sign tests rather than replacing old expectations.

The 23 deleted lines in the whole diff are confined to the two modified shared Python files, not tests.

### 3. User-owned reports — VERIFIED excluded from Exp6 commits

- `git log 7caa069..HEAD -- reports/README.md reports/03-external-comparison.md`: no output.
- `git diff --name-status 7caa069..HEAD -- reports/README.md reports/03-external-comparison.md`: no output.
- At `HEAD`, `reports/README.md` remains tracked with blob `3fe1b48628a15fbaba851bc2b1492d7fea59e11a`; `reports/03-external-comparison.md` is not tracked.
- Working-tree-only state observed: `M reports/README.md` and `?? reports/03-external-comparison.md`. These are user changes outside the audited commits and were not altered.

### 4. `DECISIONS.md` accuracy — VERIFIED historical facts; current-status drift

Verified against committed evidence:

- `DECISIONS.md:74` payload/account/preflight/push facts match `research/exp6/kaggle-evidence/1796807146538-preflight-d38461.json:2-18` and `1796808057878-push-38befc.json:2-18`: account `astralks`, slug `qj-2bcb1fa28948-s0`, payload hash `2bcb1fa…a7e0ea`, inventory 97, `other_live:false`, push version 1.
- The same entry's run status is no longer current at `HEAD`. `1796808366944-watch-f68b48.json:3-17` records queue timeout/`RECOVERY_REQUIRED`; `state-queue-timeout.json:7-16` preserves the latch. Later commits record deletion and the unpinned asura212 re-push.
- Specifically, `DECISIONS.md:74` still says the asura212 token is missing and that account awaits restoration. That was true for `1d0c70b`, but `research/exp6/hunt-token-opencode.md:160-161` verifies a restored asura212 credential identity, and `research/exp6/LEDGER.md:105-107` records the subsequent unpinned re-push reaching RUNNING in 33 seconds.

**Finding D1 (LOW, documentation drift):** append a short recovery/current-status amendment to `DECISIONS.md`, or explicitly mark line 74 as historical. This is not a code regression and does not invalidate the preserved earlier receipt.

The “full suite 580 passed” statement at `DECISIONS.md:74` is repeated at `research/exp6/LEDGER.md:98,107`. It is **UNKNOWN as an independently reproduced result in this audit**: only the requested 30-test pilot subset was rerun here. The 2,544/590 frame counts and 256/128 frozen subsets are documented in `SYNTHESIS-FREEZE.md:10,16`; they were not recomputed in this Git-focused audit.

### 5. Report skeleton / freeze consistency — non-blocking fill-time risk

`reports/06-minimal-subspace-curve.md:3-7` correctly marks all results TBD and reports no fabricated held-out number. However, `:9-11` names §9 but not the later §10 erratum, and `:20-24` labels the older §7.1 sentence “verbatim” without the §10.1 qualifiers (Tier-1 complete-case n, direction-averaged estimand, twin-inclusive primary/TW floor, and point-gate/preliminary status). The rerun caveat does appear later at `:193-194`.

**Finding D2 (LOW, documentation/fill-time risk):** update the skeleton's licensed-wording block to the §10.1-qualified form before filling any verdict. No current empirical overclaim exists because every result remains TBD.

### 6. Whitespace check — non-blocking

`git diff --check 7caa069..HEAD` exits non-zero for 10 pre-existing-in-diff Markdown trailing-whitespace lines:

- `research/exp6/p2-twin-definition.md:3-5`
- `research/exp6/r3-c1-leakage.md:3-5`
- `research/exp6/r3-r3-dasimpl.md:88`
- `research/exp6/w1-14-das-feasibility.md:85`

**Finding D3 (TRIVIAL):** normalize these when convenient; two spaces are intentional Markdown hard breaks in some notes, so this is hygiene rather than a correctness blocker.

## Pilot baseline test run

Command (from `D:\test2`):

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q tests/test_config.py tests/test_data.py tests/test_prompts.py
```

Fresh result: **30 passed, 17 subtests passed in 71.63s; exit code 0.**

An initial invocation without `PYTHONPATH=src` failed during collection with `ModuleNotFoundError: No module named 'bbq_jpp'`; that was an environment/import-path issue, not a test failure. The successful invocation above is the audit result. A Python 3.14/Pydantic V1 compatibility warning was emitted by langsmith and did not affect the outcome.

These three pilot test files and their runtime modules are unchanged in the audited range, so the green result confirms the requested baseline behavior after the shared Exp6 changes.

## Complete changed-file classification (97/97)

`A` = added; `M` = modified. “NEW Exp6” denotes new implementation/config/tests; “docs” includes all added research/evidence notes.

| # | Changed file | A/M | Class | Role / regression note |
|---:|---|:---:|---|---|
| 1 | `DECISIONS.md` | M | docs | +8/-0; Exp6 scope/amendments/account-switch entry |
| 2 | `config.exp6.json` | A | NEW Exp6 | Frozen Exp6 config and canonical pins |
| 3 | `ops/kaggle_ops.py` | M | MODIFIED pilot | +68/-6; shared collect/entrypoint extension, pilot defaults retained |
| 4 | `reports/06-minimal-subspace-curve.md` | A | docs | Exp6 result skeleton; all results TBD |
| 5 | `research/exp6/BRIEF.md` | A | docs | Exp6 dispatch brief |
| 6 | `research/exp6/DISPOSITION.md` | A | docs | Review disposition/gate crosswalk |
| 7 | `research/exp6/LEDGER.md` | A | docs | Fleet/run ledger |
| 8 | `research/exp6/SYNTHESIS-FREEZE.md` | A | docs | Frozen design and v1.1/v1.2 amendments |
| 9 | `research/exp6/hunt-token-opencode.md` | A | docs | Sanitized credential-recovery evidence |
| 10 | `research/exp6/kaggle-evidence/1796807146538-preflight-d38461.json` | A | docs | Astralks preflight receipt |
| 11 | `research/exp6/kaggle-evidence/1796808057878-push-38befc.json` | A | docs | Astralks push receipt |
| 12 | `research/exp6/kaggle-evidence/1796808366944-watch-f68b48.json` | A | docs | Queue-timeout watch receipt |
| 13 | `research/exp6/kaggle-evidence/asura-mcp-queued-status.txt` | A | docs | Asura212 queued-status evidence |
| 14 | `research/exp6/kaggle-evidence/state-queue-timeout.json` | A | docs | Recovery-required state evidence |
| 15 | `research/exp6/p1-twin-feasibility.md` | A | docs | Twin-free control feasibility note |
| 16 | `research/exp6/p10-f5-review.md` | A | docs | Builder/collect review |
| 17 | `research/exp6/p11-f5-review2.md` | A | docs | Exp6 builder config review |
| 18 | `research/exp6/p13-utility.md` | A | docs | Utility-set feasibility note |
| 19 | `research/exp6/p2-twin-definition.md` | A | docs | Twin definition recommendation |
| 20 | `research/exp6/p3-preflight-asura.md` | A | docs | Asura212 MCP preflight note |
| 21 | `research/exp6/p4-preflight-astral.md` | A | docs | Astralks MCP preflight note |
| 22 | `research/exp6/p5-config.md` | A | docs | Exp6 config review |
| 23 | `research/exp6/p7-report-notes.md` | A | docs | Report placeholder/source map |
| 24 | `research/exp6/p8-amendment-step5.md` | A | docs | Critical amendment-consistency review |
| 25 | `research/exp6/p9-amendment-muse.md` | A | docs | Routine amendment-consistency review |
| 26 | `research/exp6/r3-c1-leakage.md` | A | docs | Critical leakage review |
| 27 | `research/exp6/r3-c2-stats.md` | A | docs | Critical estimand/statistics review |
| 28 | `research/exp6/r3-c3-das.md` | A | docs | Critical DAS review |
| 29 | `research/exp6/r3-c4-kaggle.md` | A | docs | Critical Kaggle/collect review |
| 30 | `research/exp6/r3-c5-overlap.md` | A | docs | Critical overlap review |
| 31 | `research/exp6/r3-da2.md` | A | docs | Second-round devil's-advocate review |
| 32 | `research/exp6/r3-r1-methodology.md` | A | docs | Methodology review |
| 33 | `research/exp6/r3-r2-data.md` | A | docs | Data review |
| 34 | `research/exp6/r3-r3-dasimpl.md` | A | docs | DAS implementation review |
| 35 | `research/exp6/r3-r4-downstream.md` | A | docs | Downstream review |
| 36 | `research/exp6/r3-r5-runner.md` | A | docs | Runner review |
| 37 | `research/exp6/r3-r6-analysis.md` | A | docs | Analysis review |
| 38 | `research/exp6/r3-r7-controls.md` | A | docs | Controls review |
| 39 | `research/exp6/r3-r8-kaggle.md` | A | docs | Kaggle packaging review |
| 40 | `research/exp6/r3-v1-fullframe.md` | A | docs | Full-frame count verification |
| 41 | `research/exp6/r3-v2-block-sigs.md` | A | docs | Block-signature/shim verification |
| 42 | `research/exp6/r3-v3-gates.md` | A | docs | Gate arithmetic verification |
| 43 | `research/exp6/r3-v4-controls.md` | A | docs | Controls verification |
| 44 | `research/exp6/rv1-f1-rereview.md` | A | docs | DAS/downstream fix re-review |
| 45 | `research/exp6/rv2-f2-rereview.md` | A | docs | Analysis fix re-review |
| 46 | `research/exp6/rv3-f4-rereview.md` | A | docs | Overlap fix re-review |
| 47 | `research/exp6/rv4-f5b-rereview.md` | A | docs | Builder/config fix re-review |
| 48 | `research/exp6/rv5-gates.md` | A | docs | Gate cross-check re-review |
| 49 | `research/exp6/rv6-f2b-rereview.md` | A | docs | Analysis follow-up re-review |
| 50 | `research/exp6/rv7-f3b-rereview.md` | A | docs | Runner/data follow-up re-review |
| 51 | `research/exp6/rv8-f5c-rereview.md` | A | docs | Builder follow-up re-review |
| 52 | `research/exp6/syn2-crosswalk.md` | A | docs | Freeze-to-code crosswalk |
| 53 | `research/exp6/w1-01-das-method.md` | A | docs | DAS method scout |
| 54 | `research/exp6/w1-02-illusory.md` | A | docs | Illusory-subspace scout |
| 55 | `research/exp6/w1-03-jspace-semantics.md` | A | docs | J-space semantics scout |
| 56 | `research/exp6/w1-04-exp1-inventory.md` | A | docs | Prior-artifact inventory scout |
| 57 | `research/exp6/w1-05-denominators.md` | A | docs | Pilot denominator scout |
| 58 | `research/exp6/w1-06-runtime-reuse.md` | A | docs | Runtime reuse scout |
| 59 | `research/exp6/w1-07-kaggle-audit.md` | A | docs | Kaggle packaging scout |
| 60 | `research/exp6/w1-08-estimand-power.md` | A | docs | Estimand/power scout |
| 61 | `research/exp6/w1-09-fullframe.md` | A | docs | Full-frame count scout |
| 62 | `research/exp6/w1-10-overlap-math.md` | A | docs | Overlap-math scout |
| 63 | `research/exp6/w1-11-statistics.md` | A | docs | Statistics/gates scout |
| 64 | `research/exp6/w1-12-random-control.md` | A | docs | Random-control scout |
| 65 | `research/exp6/w1-13-shuffled-control.md` | A | docs | Shuffled-control scout |
| 66 | `research/exp6/w1-14-das-feasibility.md` | A | docs | DAS/runtime feasibility scout |
| 67 | `research/exp6/w1-15-pair-semantics.md` | A | docs | Polarity-pair semantics scout |
| 68 | `research/exp6/w1-16-devils-advocate.md` | A | docs | Devil's-advocate scout |
| 69 | `research/exp6/x1-collect-contract.md` | A | docs | Explicit collect contract |
| 70 | `research/exp6/x2-runtime.md` | A | docs | Runtime-budget analysis |
| 71 | `scripts/build_kaggle.py` | M | MODIFIED pilot | +535/-17; shared builder extended, default pilot path retained |
| 72 | `scripts/collect_analyze_exp6.py` | A | NEW Exp6 | Exp6 collect/hash-verify/analyze driver |
| 73 | `scripts/overlap_analysis.py` | A | NEW Exp6 | Exp6 offline overlap analysis |
| 74 | `scripts/plot_exp6.py` | A | NEW Exp6 | Exp6 plotting entry point |
| 75 | `src/bbq_jpp/controls.py` | A | NEW Exp6 | Random/shuffled/subspace controls |
| 76 | `src/bbq_jpp/das_train.py` | A | NEW Exp6 | DAS training and Tier-1 fallback |
| 77 | `src/bbq_jpp/diffpca.py` | A | NEW Exp6 | Diff-PCA sensitivity learner |
| 78 | `src/bbq_jpp/downstream.py` | A | NEW Exp6 | Cached downstream rerun/G-EQ support |
| 79 | `src/bbq_jpp/exp6_analysis.py` | A | NEW Exp6 | Exp6 estimands, gates, verdicts |
| 80 | `src/bbq_jpp/exp6_data.py` | A | NEW Exp6 | Exp6 frozen subsets/manifest/data protocol |
| 81 | `src/bbq_jpp/exp6_runner.py` | A | NEW Exp6 | Exp6 end-to-end runner |
| 82 | `src/bbq_jpp/frame_interchange.py` | A | NEW Exp6 | Frame interchange hook |
| 83 | `src/bbq_jpp/overlap.py` | A | NEW Exp6 | Overlap/cone/Haar-null implementation |
| 84 | `tests/test_build.py` | M | MODIFIED pilot | +709/-0; existing tests untouched, new coverage appended |
| 85 | `tests/test_collect_analyze_exp6.py` | A | NEW Exp6 | Collect/analyze driver tests |
| 86 | `tests/test_controls.py` | A | NEW Exp6 | Controls tests |
| 87 | `tests/test_das_train.py` | A | NEW Exp6 | DAS training tests |
| 88 | `tests/test_diffpca.py` | A | NEW Exp6 | Diff-PCA tests |
| 89 | `tests/test_downstream.py` | A | NEW Exp6 | Downstream/G-EQ tests |
| 90 | `tests/test_exp6_analysis.py` | A | NEW Exp6 | Analysis/gate tests |
| 91 | `tests/test_exp6_data.py` | A | NEW Exp6 | Exp6 data/manifest tests |
| 92 | `tests/test_exp6_integration.py` | A | NEW Exp6 | Exp6 integration tests |
| 93 | `tests/test_exp6_runner.py` | A | NEW Exp6 | Exp6 runner tests |
| 94 | `tests/test_frame_interchange.py` | A | NEW Exp6 | Frame interchange tests |
| 95 | `tests/test_overlap.py` | A | NEW Exp6 | Overlap implementation tests |
| 96 | `tests/test_overlap_analysis.py` | A | NEW Exp6 | Offline overlap tests |
| 97 | `tests/test_plot_exp6.py` | A | NEW Exp6 | Plotting tests |

## Limits

- This is a Git regression/document-boundary audit, not a re-review of all Exp6 statistical or model code.
- No full 580-test suite, real model run, Kaggle status query, or credential operation was performed.
- “No unintended pilot modification” is limited to the committed range `7caa069..HEAD`; working-tree user changes and other untracked audit artifacts are outside that claim.
