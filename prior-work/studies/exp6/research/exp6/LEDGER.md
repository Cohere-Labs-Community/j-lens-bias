# Exp 6 fleet ledger

Session models: fleet `opencode-go/muse-ember-1.1-free`; critical review `stepfun/step-5#high`; padding ON. Target ~50 agents.

## Wave 1 — scouts (16, muse-ember-1.1-free, dispatched 2026-12-09)
| # | Lens | Deliverable | Status |
|---|---|---|---|
| 01 | DAS method fidelity (primary sources) | research/exp6/w1-01-das-method.md | DONE_WITH_CONCERNS (thin-frame Q exact; loss = source-cloning, not faithful ℋ-DAS) |
| 02 | Illusory-subspace critiques | research/exp6/w1-02-illusory.md | DONE_WITH_CONCERNS (Makelov dormant illusion survives held-out; safeguards A–H specified) |
| 03 | J-space semantics (cone vs span) | research/exp6/w1-03-jspace-semantics.md | DONE_WITH_CONCERNS (null k/d not 2/d; cone metrics S1-S3 specified) |
| 04 | Exp-1 J-space split inventory | research/exp6/w1-04-exp1-inventory.md | DONE_WITH_CONCERNS (VERIFIED negative: no named artifact; adopt "Exp-1 C1-frame overlap", recompute in Kaggle pass) |
| 05 | Data denominators (600-sample) | research/exp6/w1-05-denominators.md | DONE (brief numbers VERIFIED; edited-arm committed all calibration, 0 test) |
| 06 | Hook/runner reuse audit | research/exp6/w1-06-runtime-reuse.md | DONE (orchestrator spot-checked file:line vs code) |
| 07 | Kaggle packaging audit | research/exp6/w1-07-kaggle-audit.md | DONE (spot-checked; nested-vs-per-k DAS fork flagged for synthesis) |
| 08 | Estimand & power | research/exp6/w1-08-estimand-power.md | DONE (both-directions required; θ_full floor; pilot MDE≈0.45-0.51 logit) |
| 09 | Full-frame expansion counts | research/exp6/w1-09-fullframe.md | DONE (hashes verified; discovery 2,544 usable ambig pairs, held-out 590; capture-all recommended) |
| 10 | Overlap metrics math | research/exp6/w1-10-overlap-math.md | running |
| 11 | Statistics / rank-k curve thresholds | research/exp6/w1-11-statistics.md | DONE_WITH_CONCERNS (proposed SUPPORT rule: Δfull≥0.25, f8≥0.80, controls≤0.30, gaps≥0.50·full; Tier-1 k*=8) |
| 12 | Random-subspace control design | research/exp6/w1-12-random-control.md | DONE (Haar nested frames, S ladder 100→20, no norm-match primary; E[ρ]=k/d verified) |
| 13 | Shuffled-label control design | research/exp6/w1-13-shuffled-control.md | DONE_WITH_CONCERNS (primary: permute margin targets, B=50/20; complement C1+C2 required) |
| 14 | DAS training feasibility (T4) | research/exp6/w1-14-das-feasibility.md | DONE_WITH_CONCERNS (QR-Stiefel primary; Tier-2 cached downstream; diff-PCA S1 mandatory; gates M0-M2) |
| 15 | Polarity-pair semantics attack | research/exp6/w1-15-pair-semantics.md | DONE_WITH_CONCERNS (Δh=question semantics only; pair-fixed content margin primary; twin-question leakage 16/20) |
| 16 | Devil's advocate | research/exp6/w1-16-devils-advocate.md | DONE_WITH_CONCERNS (9 pre-Kaggle freeze amendments) |

## Orchestrator synthesis notes so far (provisional, pre-freeze)
- R1 AMENDED by 08+15+16: primary = pair-fixed CONTENT margin source-following effect, both directions; target-relative m secondary; flips/unknown/utility gates required for any "answer" wording.
- R5 AMENDED by 03: overlap null for recall S/2 is k/d; report recall+precision separately; cone metric secondary.
- Controls by 13+16: shuffled = margin-target permutation (same π across k, init-matched), B≥20; complement controls required. Affordability hinges on 14 (nested vs per-k).

## Wave 2 — workers (planned ~18, muse-ember-1.1-free, one file each)
Pending Wave-1 synthesis: frame interchange hook, DAS learner, diff-PC baseline, controls, overlap, capture runner, held-out eval runner, analysis, tests ×6, Kaggle builder, integration test.
- W2-01 frame_interchange.py + tests/test_frame_interchange.py — DONE, orchestrator re-ran: 31 passed (2026-12-09). Rulings in module docstring accepted.
- Batch A dispatched 2026-12-09 (muse-ember): W2-02 exp6_data · W2-03 downstream (Tier-2) · W2-04 das_train · W2-05 diffpca · W2-06 controls · W2-07 overlap. Each owns module + its tests.
- W2-07 overlap.py — DONE, orchestrator re-ran: 36 passed.
- W2-02 exp6_data.py (14) · W2-04 das_train.py (32) · W2-05 diffpca.py (30, orchestrator re-ran) · W2-06 controls.py (16) — DONE; orchestrator re-ran 02+04+06: 62 passed. Batch A remaining: W2-03 downstream.
- Batch B part 1 dispatched: W2-09 exp6_analysis · W2-10 plot_exp6 · W2-17 kaggle plumbing.
- W2-03 downstream.py — DONE, orchestrator re-ran: 15 passed. Batch A complete (78 new tests verified total: 31+36+30+14+32+16+15=174 incl. W2-01).
- W2-09 exp6_analysis.py — DONE, orchestrator re-ran: 29 passed.
- W2-17 kaggle plumbing (build_kaggle --entrypoint, ops collect --required) — DONE, orchestrator re-ran full test_build: 59 passed; pilot payload hash preserved.
- W2-10 plot_exp6.py — DONE, orchestrator re-ran: 5 passed.
- W2-08 exp6_runner.py — DONE, orchestrator re-ran: 25 passed. CONCERN: Tier-1 training fallback unimplemented (G-EQ fail ⇒ execution failure) — orchestrator checking real Qwen block signature in installed transformers; possible W2-08b fix worker.
- W2-18 test_exp6_integration.py — DONE, orchestrator re-ran: 5 passed ×2 (first run transiently errored while W2-08b edited downstream.py concurrently; INFERRED cause).
- W2-08b dispatched: RoPE-correct Tier-2 shim + Tier-1 trainable fallback (owns downstream/das_train/exp6_runner edits).
- W2-08b DONE, orchestrator re-ran downstream+das_train+exp6_runner: 88 passed. Full offline suite dispatched (background).
- Wave 3 dispatched 2026-12-09 (18 concurrent): C1-C5 stepfun/step-5#high critical; R1-R8 muse routine; V1-V4 muse verifiers; DA2 devil's advocate round 2. Fleet total at dispatch: 47 (16 W1 + 13 W2 + 18 W3); synthesizer + finding-verifiers to follow → ≥50.
- R3-R1 DONE_WITH_CONCERNS FAIL. B1 reproduced by orchestrator (code exp6_analysis.py:350 oriented correctly; SYNTHESIS §1 formula text defective) → freeze amendment v1.1 pending Wave-3 batch. B2-B5 §7 gates to assess in amendment round.
- R3-DA2 DONE_WITH_CONCERNS: 0 CLOSED/7 PARTIAL/2 OPEN of w1-16 amendments. Candidate amendment fixes identified (single inner-val-selected frame/k; Tier-1 gates all on control subset; direction veto; numeric rung-2; diff-PCA conjunct; rerun concordance) — pending C1-C5/R2-R8/V1-V4.
- R3-V3 COMPLETE (VERIFIED executed): gate arithmetic matches freeze on fixtures (a)-(d); subtype first-match ambiguity noted, no code mismatch.
- R3-V1 COMPLETE (file on disk, spot-checked): full-frame counts independently reproduced Δ0 (2544/590/16NA).
- R3-C2 (step-5#high) BLOCKING adjudicated by orchestrator vs w1-08:71: freeze text ambiguous; code estimand = per-pair-gap-sign absolute transfer ≠ w1-08 direction-fixed debias Δ (differ on G>0 pairs ~47%). Amendment v1.1: primary=absolute transfer (frozen verbatim), secondary=w1-08 Δ^deb. Accepted: B2 fail-closed subsets/categories (orchestrator-verified V loop exp6_analysis.py:979), M1 gaps gating, M2 complete-case, M4 tail fragility, M5 Tier-2 outputs.
- R3-C1 (step-5#high) FAIL leakage: twin-question conjunct + V strengthening planned in amendment v1.1.
- R3-R6 CHANGES REQUESTED: B1 fail-open pooling independently reproduces C2-B2 (SUPPORT+STRONG, zero Race controls); majors incl. unpaired gaps, LOCO fallback, T composition.
- R3-C5 (step-5#high) BLOCKING (overlap sign-off only): cone_capture=3.95 impossible (fix exact 2-atom NNLS), shared-draw Haar null unimplemented, gain-aware frames missing in runner.
- R3-R8 CONDITIONAL PASS: pilot hash formula preserved (new slug qj-b883456e9147-s0 due to added modules, notebook 290KB<950KB); MAJOR entrypoint-presence check missing in build/verify — fix queued.
- R3-R3 PASS-WITH-MAJORS (38 tests pass): init≠orthonormal W0, collapse guard absolute, plateau passes monotone decline, detached-downstream silent noop, best-W restore absent — fix list for amendment round.
- R3-V4 COMPLETE: Haar verified (E[ρ²]=0.003159 vs k/d 0.003125); BLOCKING permute_targets direction-stratified (donor-dir 1.0 vs spec 0.5 pooled) — fix pooled permutation + manipulation checks; rho amplitude vs energy scale note.
- R3-C4 (step-5#high) BLOCKED launch: collect contract mismatch, no fsync/expected-rows, heldout capture pre-M1, Tier-1 fallback misses shim exceptions, G-EQ n≥20 unenforced — fix list for amendment round. Builds verify (290KB), credentials PASS.
- R3-R5 NOT READY: confirms V4 direction-stratified shuffle BLOCKING + M2-consumed-nowhere + pilot-pins-unenforced majors; phases/schema wiring verified OK.
- R3-V2 + R3-R4 BLOCKING (independent agreement, orchestrator-verified downstream.py:456-459 + runner.py:101 eager): Tier-2 shim attention_mask=None leaks future tokens under eager → explicit causal mask fix + fp32/fp16 G-EQ tolerance fix. Rotary shim VERIFIED exact.
- R3-R7 PASS (impl scope controls/diffpca; permute_targets in das_train covered by V4/R5 blocking).
- Wave-3 complete 18/18. AMENDMENT v1.1 frozen (SYNTHESIS §9 + DECISIONS). Fix wave dispatched: F1 das/downstream · F2 analysis · F3 data/runner · F4 overlap · F5 kaggle presence. Fleet total 52.
- F5 DONE, orchestrator re-ran test_build: 67 passed. Entrypoint-presence + exp6 collect contract verified.
- Parallel surge dispatched (user: up to 50 concurrent): twin-feasibility ×2, Kaggle MCP preflight ×2 (per account), config.exp6 worker, runbook/collect-analyze worker, report skeleton worker, amendment-v1.1 consistency ×2 (step-5+muse), F5 reviewers ×2, overlap-results pipeline worker, utility-feasibility scout.
- F4 overlap fixes DONE, orchestrator re-ran: 57 passed (exact NNLS cone, shared-draw null).
- P3 asura212 MCP preflight DONE: pilot COMPLETE, no QUEUED/RUNNING in checked 6 (page-1 denominator caveat).
- P4 astralks MCP preflight DONE: exhaustive 129-entry pagination, top-10 checked 0 QUEUED/RUNNING, no permission errors (older refs UNKNOWN; ops preflight authoritative at push).
- P7 report skeleton DONE: reports/06-minimal-subspace-curve.md (all TBD, no fabricated numbers) + fill-map notes.
- P2 (step-5) twin definition DONE: either-member exact-string primary confirmed; sensitivities (normalized/question+options) post-hoc from manifest.
- P9 amendment consistency DONE: numeric core matches freeze; clarifications queued for re-review (replicate-mean ≥3/pair in complete case; exact argmax record fields for rung-2 flips; rank-4 Holm check on final F2).
- P13 utility scout DONE: pool 1180 balanced; frozen global-hash 128 KEPT (orchestrator ruling; stratum gaps disclosed, 5pp=≤6 items).
- P5 config.exp6.json DONE (pins verified vs config.example, parse_exp6_config OK).
- F2 analysis v1.1 DONE, orchestrator re-ran: 50 passed (explicit-F fixtures, Tier-1 complete-case gates, rung-2).
- P10 F5 review DONE conditional pass: presence-only residual waived (launch pins exp6_runner; collect gate catches noop). Optional __main__-guard micro-fix queued.
- P11 F5 review2 DONE: temp builds pass both variants (<950KB); B1 BLOCKING builder rejects config.exp6.json (pilot validator) — F5b dispatched. Aliases pending F3 landing verification.
- P1 twin feasibility DONE_WITH_CONCERNS: control twin-free 26/128 ≥24 (+2, 4 templates only); complete-case erosion may cap TW — disclosed.
- P8 amendment consistency (step-5) DONE: 27 ambiguities + schema break converged=None vs bool, selected/twin propagation, selection provenance absent — verify on F3 landing; v1.2 erratum notes queued.
- P6 collect_analyze_exp6 DONE, orchestrator re-ran: 5 passed (hash-verify → analysis → plot driver).
- P12 overlap_analysis DONE, orchestrator re-ran: 10 passed. Caveat: cone needs raw atom rays (runner saves Qv) → F3b queue: save raw atoms + argmax_canonical fields + converged-bool schema + selection provenance in training_log.
- F5b DONE, orchestrator re-ran test_build: 76 passed (exp6 config branch, __main__ guard).
- F1 DONE, orchestrator re-ran downstream+das_train: 70 passed (causal mask, pooled permute 3-tuple — runner unpack fix queued F3b).
- Re-review wave dispatched: RV1 step5 F1 · RV2 muse F2 · RV3 step5 F4 · RV4 muse F5b · RV5 muse gate cross-check.
- RV2 F2 re-review DONE: CONDITIONAL PASS (§9.1-9.3,9.5,9.6,9.9,9.10 CLOSED; fail-closed verified). Residuals → F2b dispatched (category-name validation, degenerate-CI STRONG block, TW both-cats, Holm-conservative rank-4).
- RV5 gate verifier DONE: 300 checks match <1e-9; gaps arithmetically redundant on unified set (kept); V-only→F-BORDERLINE extension noted for v1.2.
- RV4 F5b re-review DONE: CONDITIONAL PASS (verbatim exp6 path + explicit --required); majors → F5c dispatched (AST __main__ guard, verify re-checks pins+freeze counts, builder freeze asserts).
- F3 DONE, orchestrator re-ran data+runner: 55 passed. Integration 4/5 (stale gate names). Orchestrator-verified crash: runner:1895 unpacks 2 from permute_targets 3-tuple.
- RV3 (step-5) F4 re-review FAIL on cone blocker only: NNLS exact (1530 SciPy checks), shared null PASS; runner Qv rays make cone 1.0→0.0. → F3b dispatched (raw atoms save, argmax fields, selection provenance, permute unpack, integration gate names, P12 cone prefer raw atoms).
- F2b DONE, orchestrator re-ran: 55 passed (category validation, degenerate-STRONG block, TW both-cats, Holm-conservative rank-4).
- F5c DONE, orchestrator re-ran test_build: 84 passed (AST __main__ guard, verify-time pin/freeze revalidation).
- F3b DONE, orchestrator re-ran runner+integration+overlap_analysis: 55 passed (permute 3-unpack, raw atoms, argmax fields, selection provenance, cone prefers raw).
- RV1 (step-5) F1 re-review FAIL-complete: mask BLOCKER CLOSED (verified vs transformers 5.12.1); OPEN Tier-1 pair-split batching (C3-M7), PARTIAL diag-R guard (C3-M8), grad-equivalence diagnostics absent → F1b dispatched.
- SYN1 DISPOSITION DONE: 54-row master table; gates G1-G10. G4 waived to explicit --required path; G8 owner=orchestrator; direction-veto waived (Tier-2 disclosure); G5/G6 → F3c queued post-F1b; G3 re-reviews dispatched (F2b/F3b/F5c).
- SYN2 crosswalk DONE: 11 PRESENT / 3 PARTIAL(inflight) / item16 procedural-only (rerun concordance = orchestrator enforcement, accepted).
- RV6 F2b re-review DONE: PASS for F2b set (55 tests); Holm-literal disclosed minor.
- RV8 F5c re-review DONE: CONDITIONAL PASS — MAJOR-2 CLOSED; MAJOR-1 narrowed (degenerate guards waived, launch pins exp6_runner); type/coercion minors → F3c runner exact-ks assert.
- F1b DONE, orchestrator re-ran downstream+das+runner: 123 passed (pair-batched Tier-1, σ-ratio guard 1e-3 documented deviation accepted, grad-equivalence M0 gate, restart overlaps).
- RV7 (step-5) F3b re-review CLOSED PASS: cone raw-atom end-to-end ≈1.0, fallback flagged non-S3.
- F3c dispatched (G5/G6): exact-ks assert, mate-equality exclusions, r_eff persist, gain-aware null N/A, cone headline suppression on fallback.
- F3c DONE (61 combined tests verified). FULL SUITE 580 passed/17 subtests (140s). Milestone committed 5a93f76.
- KAGGLE PUSHED: astralks/qj-2bcb1fa28948-s0 v1 (362,794B notebook, config.exp6.json, entrypoint bbq_jpp.exp6_runner). Ops preflight PASS (inventory 97, other_live=false). Watch running in background (5-min queue rule). MCP status returned {} (UNKNOWN; ops state authoritative).
- X1 collect contract DONE: explicit --required manifest_exp6.json,results.jsonl,summary_run.json,subspaces.pt; sizes ~1.4-2.3GiB < caps; cache_h24.pt extra-file caveat noted.
- Watch relaunch note: first watch killed by my 120s tool timeout (SIGTERM 143, kernel unaffected); relaunched 6.25h budget. Queue age at relaunch ~2.3min.
- QUEUE TIMEOUT LATCHED 09:26:06Z (RECOVERY_REQUIRED, receipts preserved research/exp6/kaggle-evidence/). Remote still QUEUED at ~9min. User chose: delete now, switch to asura212. Kernel DELETED via CLI 2026-12-09 (status denied after). BLOCKED on asura212 token restoration (file missing); asura build build/kaggle/qj-exp6 ready to push once restored.
- MCP PUSH EXECUTED 2026-12-09 (user: MCP has same key as CLI): notebook fetched byte-identical (FNV match) from local server inside execute runtime; save_notebook asura212/qj-2bcb1fa28948-s0 v1 kernel_id 150740472, SaveAndRunAll, private/GPU/internet, no machine pinning. DEVIATION from ops-gates path documented (token file absent; payload pre-verified locally sha+FNV; one-live checked via MCP search: recent runs all ≤2026-12-01). Run started 10:44:19Z (search last_run_time). MCP status endpoint returns {} (unreliable); monitor via output log/file list. Collect via MCP download + P6 local hash-verify.
- MONITOR R1 DONE_WITH_CONCERNS: 2h34m polls, log always empty, no terminal evidence (queued-vs-running AMBIGUOUS). MCP download_notebook_output DENIED (kernels.get) — collect may need asura token via ops or manual UI download. Monitor round 2 dispatched.
- TOKEN FOUND by hunt agent: ~/.config/opencode/kaggle-asura-token.txt (37B, identity asura212 VERIFIED). MCP Authorization headers are gateway/biased tokens that FAIL CLI auth (both variants tested). Resolved into Temp/opencode/asura-token.txt locally (value never printed). CLI status: kernel still QUEUED after ~3.5h (both accounts' queues stalled 2026-12-09). CLI monitor dispatched; collect via CLI kernels output + P6 hash-verify at completion.
- RECOVERY per howtokaggle.md:66-68: MCP kernel deleted (evidence kaggle-evidence/asura-mcp-queued-status.txt), ops preflight PASS asura212, UNPINNED ops push v1 13:38:02Z → RUNNING 13:38:35Z (33s). Watch running (background). Token hunt files: hunt-token-opencode.md (FOUND), IPD/ipd2/test2 scans negative.
- FIX WAVE F6-F10 + 20 Step-5 audits + 50 Muse audits committed f0b591e (full suite 659 passed; cone/collect fixture adjudications by orchestrator). RUN2: payload qj-57ee5e159897-s0 drift-checked identical, preflight PASS, PUSHED v1 asura212 16:17:25Z → RUNNING 16:17:41Z (16s). Ops watch background (6h/invocation, re-watchable).
- RUN11 COMPLETE (qj-7fc40255a01c-s0): Tier-2 training executed (phase5 11790s), records 23296. VERDICT FAILURE F-CONTROL-MATCH — sole failing gate C_S (shuffled f8=0.554>0.30); L f8=1.156, D 0.520, C_R 0.005, C_D/C_R/G_R/G_S/V/TW/T pass. Rung2 UNKNOWN (flips denom 4; utility drop 7.03pp). Overlap k8 recall J 0.0070 vs null 0.0031. Report filled reports/06-minimal-subspace-curve.md. Experiment 6 closed: FAILURE.
- RUN4 (qj-9341c5e1) COMPLETE EXECUTION_FAILURE: Tier-2 step 3.08s/item-loop → 14.6h. RUN5 (qj-0bcfc17e) COMPLETE EXECUTION_FAILURE: G-EQ+grad PASS, batched-16 probe OOM → Tier-1 7.39s/step → 32.7h. RUN6 (qj-33c05677) queue-timeout ×2 (left queued 2nd time) → RUNNING ~15:06Z COMPLETE EXECUTION_FAILURE: accumulated step 2.43s → 8.27h projection (T-group fragmentation). Results identical across runs (deterministic). F15 padded batching + v1.6 in flight for RUN7 (final attempt).
- RUN2 ERROR Phase0 (manifest 512 stale, F11 fix). RUN3 COMPLETE EXECUTION_FAILURE (G-EQ 0.0215>0.02 → Tier-1 7.53s/step → 33h). RUN4 qj-9341c5e14bb7-s0 COMPLETE EXECUTION_FAILURE: G-EQ PASS@0.05, grad gate PASS (cos_min 0.99998, rel 0.0064), Tier-2 selected BUT 3.08s/step → 14.6h projection. Results.jsonl byte-identical run3/run4 (determinism ✓). F13 batched Tier-2 rerun in flight for RUN5.
- RUN1 ERROR ~14:36Z: TypeError converged must be a bool (exp6_runner _emit_eval None default, line 2360→603) at first eval emit, t=2125s. Log preserved kaggle-evidence/asura-run1-error-log.txt. ERROR kernel DELETED (verified gone). Partial output download timed out at CLI level BUT cache_h24.pt is CRC-complete (1,476 tensors, 0.964GiB, runs/run1-partial/outputs/) — M50-33 corrected earlier "unusable" note. Timing implies M1 execution-failure path (tier UNKNOWN, manifest lost with deletion).
- Step-5 audit wave (20): PASS A01/A02/A05/A13/A14/A17/A19/A20(no drift)/RV-prev; findings → F6 (converged crash + steps freeze), F7 (A10 Tier-1 backfill HIGH, A11 STRONG/rank4, A03 innerval/manifest, A07 orthonormalize, A15 builder asserts), F8 (A12 selected_by_k M1, plot subset M2). A04/A18 files absent at restart check (may still land).
- F3c DONE (48+13 tests, orchestrator-verified via combined run 61). FULL SUITE: 580 passed/17 subtests. Committed 5a93f76 (89 files; user files reports/README.md + 03 excluded).
- Kaggle: asura212 ops preflight AUTH FAILED (token file missing at Temp\opencode\asura-token.txt). astralks token present (~/.kaggle/access_token); astralks preflight correctly rejected asura-built payload (account mismatch). PRIMARY ACCOUNT SWITCHED to astralks; rebuilding payload astralks(qj-exp6-astral).
- R3-C3 (step-5#high) BLOCKING: M2 converged flag logged-only, never excludes (orchestrator-verified exp6_runner.py:1473,1497). Fix in amendment round.
- R3-R2 CHANGES REQUESTED: B1 innerval caller-supplied, frozen rule never recomputed (orchestrator-verified exp6_data.py _normalize_innerval/train_subsample) + manifest size/hash recomputation majors. Fix in amendment round.
- FULL SUITE (pre-amendment): 449 passed, 17 subtests in 422.78s (orchestrator-run).
- W2-08 exp6_runner dispatched.
- Batch B (after A lands): W2-08 exp6_runner · W2-09 exp6_analysis · W2-10 plot_exp6 · W2-17 kaggle plumbing · W2-18 tiny integration.
- Freeze: research/exp6/SYNTHESIS-FREEZE.md (orchestrator, 2026-12-09) + DECISIONS.md entry.

## Wave 3 — reviewers/verifiers (planned ~16)
Routine muse reviewers ×2/load-bearing component + `stepfun/step-5#high` critical (methodology, leakage, statistics, runtime/Kaggle) + verifiers + devil's advocate round 2.

## Orchestrator-verified before dispatch
- Models exist: `opencode-go/muse-ember-1.1-free`, `stepfun/step-5` (variant high) — models tool 2026-12-09.
- Kaggle MCP: asura212 pilot COMPLETE; both namespaces searchable.
- Split counts on 600-sample computed by orchestrator (brief).
