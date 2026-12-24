# AUDIT 34 (M50-34) — Exp-6 runner training wiring + Run1 reconstruction

Check date: 2026-12-09. Base commit `cbdaa6a` plus uncommitted working-tree
fixes in `src/bbq_jpp/exp6_runner.py` (verified: `git diff -U0` hunks touch only
config freezes, the `converged=None` eval crash fix, and Phase-6 emit sites —
**no hunk touches the Phase-5 training block**, so the wiring below is identical
in the Run1 payload and HEAD/WT; line numbers cite WT unless marked HEAD).
Scope: DAS fits per k×restarts, shuffled π reuse + seed matching, innerval usage,
`select_restart` inputs, `subspaces.pt`, `training_log.json`, and Run1
(`research/exp6/kaggle-evidence/asura-run1-error-log.txt`) tier/steps inference.
Read-only; only this file written. No subagents.

## Verdict

**WIRING PASS with provenance findings. Run1 almost certainly executed ZERO
gradient-DAS steps (M1 execution-failure path); tier is UNKNOWN from the log.**
The Phase-5 loop, π reuse, seed cycling, innerval exclusion, selection, and both
artifact writers are internally consistent and fail-closed. The defects are
provenance gaps in `training_log.json` (T34-01), a freeze-conformant but
leaky shuffled donor rule (T34-02), and performance waste (T34-03). Run1 reached
Phase 6 only because the execution-failure guard makes Phase 5 vacuous — reaching
eval does **not** evidence that training ran (§Run1).

## Findings

### T34-01 — MAJOR (provenance): `training_log.json` omits tier and records *planned* steps as if executed

**VERIFIED.** `training_log` (`exp6_runner.py:2267-2279`) contains
`fits/execution_failure/epochs/steps_per_fit/restart_overlap_by_k/selected_by_k/
shuffled_ks/shuffled_B/shuffled_perm_indices/shuffled_manipulation_stats/
diffpca_ks` — no `tier`, no `sample_seed`, no measured rates. Tier exists only in
the manifest execution block (`:1992,2021-2032`) and `summary_run.json`
(`tier`/`m0`/`m1` at `:2688-2693`), neither of which survives a Phase-6 crash
(Run1: kernel deleted, only a timed-out partial `cache_h24.pt` download,
`LEDGER.md:107`). Worse, on the execution-failure path `epochs`/`steps_per_fit`
are the *fallback plan* values (30 / 1920, §Run1) while `fits=[]` — a reader of
the log alone can misread 1920 as steps actually taken. `selected_by_k`'s
`all_restarts[]` entries omit `replicate` (order-sorted, `:2258-2265`; seed is
present, so provenance is recoverable but fragile).

**Required fix:** add `tier`, `sample_seed`, `executed: bool` (or
`n_steps_executed` per fit from `history[-1].step`), and per-restart `replicate`
to `training_log.json`.

### T34-02 — MEDIUM: shuffled π excludes own pair but not its twin donor

**VERIFIED (code), INFERRED (impact).** `permute_targets` pools directed slots
by category and deranges with pair-exclusion only (`das_train.py:575-600,603-674`):
a recipient can receive the target of a *different pair with the same question
string* (twin). `CapturedPair` carries no question/twin field (`:447-456`), so the
runner cannot exclude twins. This matches freeze §9.11 text
(`SYNTHESIS-FREEZE.md:72`, pair-exclusion) but contradicts the w1-13 leakage trap
(twin target is mirror-correlated with the true target). Manipulation stats
(donor-direction fraction, mean shift, `:669-673`) cannot detect twin donation.
Impact is bounded (twin pairs are a minority of the train pool) but the shuffled
null is slightly contaminated toward the true targets.

### T34-03 — LOW (performance, not correctness): Tier-1 items re-expanded per fit

**VERIFIED.** `_fit` calls `expand_directed_pairs_tier1(captured_train, …)` on
every invocation (`exp6_runner.py:2117-2125`) — 15 learned + up to 50 shuffled
times — although the expansion depends only on `captured_train` (learned: once;
shuffled: once per replicate). At 512 pairs the cost is seconds-to-minutes of
CPU/tensor cloning; correctness unaffected (expansions are deterministic).

### T34-04 — LOW: `select_restart` can mark `selected_converged=True` with no innerval evidence

**VERIFIED.** Score is `(best_frac or -inf, -replicate)` (`:1164-1168`) and
`selected_converged = is_converged and bool(converged_pool)` (`:1184`). If innerval
were empty, every fraction is `None`, selection falls to lowest replicate among
converged fits, and `selected_converged=True` despite zero innerval evidence.
Not reachable under the frozen config (bottom-4×2 categories, manifest-asserted),
but the guard should be `best_innerval_fraction is not None`. Relatedly,
non-mapping fits are silently dropped from the pool (`:1157`) — fail-open for a
corrupt fit record; runner-constructed fits are always mappings, so latent only.

### T34-05 — LOW: `subspaces.pt` has no embedded provenance and no fsync

**VERIFIED.** Frames are detached fp32 contiguous copies (`:2213-2239`), but the
file carries no config/seed/tier metadata (provenance lives in
`training_log.json`/`summary_run.json`, hash-joined at collect,
`scripts/collect_analyze_exp6.py:103-104`), and `torch.save` is not fsynced
(unlike `_write_json`, `:270-274`, and per-record JSONL). On the
execution-failure path the file is `{"learned": {}, "diffpca": {k:{None:…}},
"shuffled": {}}` with **no `selected_by_k` key** — consumers must handle absence
(`scripts/overlap_analysis.py:842` raises "no usable learned frames", by design).

## Verified wiring (per lens item)

| Lens item | Result | Evidence |
|---|---|---|
| DAS fits per k×restarts | **VERIFIED.** `for k in ks: for replicate in range(restarts)` = 5×3=15 learned fits; `_fit` dispatches Tier-1/Tier-2 exclusively, never mixed (`:2115-2130`). Tier-1: `train_das_tier1(model, items, innerval_items, k, seed, steps=steps_cfg, epochs=plan_epochs, batch_pairs=8)`; Tier-2: `train_das(captured, innerval_captured, downstream_fn, …)`. Each fit appends `{condition,k,replicate,seed,converged,final/best_innerval_fraction,history}` (`:2137-2143`; shuffled adds `manipulation_stats`, `:2174-2183`). | `exp6_runner.py:2132-2143,2166-2183`; `config.exp6.json:15-26` |
| Steps/epochs actually passed | **VERIFIED.** `steps_cfg=int(plan["steps_per_fit"])`, `plan_epochs=int(plan["epochs"])` from M1 `project_plan` — never raw config (`:2096-2097`). Auto schedule: `epochs·ceil(512/8)` = 3200 @50ep, 1920 @30ep (`das_train.py:1018-1019`; `project_plan:963,1019-1021`). Config `steps_per_fit=null` (`config.exp6.json:25`). | `exp6_runner.py:963-969,2094-2097` |
| Shuffled π reuse | **VERIFIED.** One `permute_targets(train_captured, seed=770000+r)` per replicate r<B (`:2148-2165`, `SHUFFLE_PERM_SEED_BASE=770000` `:247`); the same permuted pair list is reused for every k in `shuffled_ks` (k-outer loop `:2166-2168`). π is a pooled cross-direction, within-category, pair-exclusion derangement at the directed level with guaranteed cyclic fallback, fail-closed (`das_train.py:543-600,603-674`). Permuted targets are built via `apply_margin_permutation` on copies — originals untouched. | `das_train.py:603-674` |
| Shuffled seed matching | **VERIFIED.** `shuffled_fit_seed(sample_seed,k,r,restarts)=fit_seed(sample_seed,k,r%restarts)` (`:1113-1117`): init seeds cycle the primary per-k restart list (B=10 → replicates 0,1,2,0,…). π seed depends only on r (not k, not sample_seed) — same π across k by design; note π is therefore invariant to `sample_seed` changes (INFO). | `exp6_runner.py:1103-1117` |
| Innerval split | **VERIFIED.** Runner recomputes innerval from `template_splits` (bottom-4/category by sha256, `exp6_data.py:528-561`); `train_subsample` recomputes internally with no caller-supplied set (`exp6_data.py:604-634`) — double enforcement, tamper-proof at API. `innerval_pairs_list` = discovery pairs on innerval templates (`:1685-1697`); exact N runtime-computed (bounds 48–400 pairs, `x2-runtime.md:29-36`), passed to `project_plan` (`:2013`). | `exp6_runner.py:1685-1697,2092-2093` |
| Innerval usage in fits | **VERIFIED eval-only.** Tier-2: `innerval_captured` → `_evaluate_pairs` under `no_grad` every 2 epochs + final step (`das_train.py:1044-1065,858-897`); fraction-recovered excludes |gap|≤1e-12 directed items from the mean. Tier-1: `innerval_items_tier1` built once (`:2110-2113`), evaluated no-grad (`das_train.py:1790-1817`). Never in training batches; never permuted for shuffled fits (true targets — correct contrast). M0 Tier-1 probe passes `innerval=[]` (`:1983-1986`, measurement only). Caveat: the same innerval drives best-snapshot, plateau/convergence, **and** restart selection — innerval fractions are selection-biased; held-out eval remains unbiased. | `das_train.py:1039-1100,1787-1851` |
| Returned frame = best snapshot | **VERIFIED both tiers.** Highest innerval-fraction snapshot (fp32 CPU clone) returned as `frame`; final iterate only if no fraction ever recorded (`das_train.py:1047-1050,1102-1106`; Tier-1 `:1793-1798,1856-1860`). `converged` = M2 plateau on final-10-epoch innerval-fraction window, tol 1%, decline ≠ converged (`:746-805,1107-1116`). | `das_train.py:746-805` |
| `select_restart` inputs | **VERIFIED.** Called per k with learned-only fits filtered from `training_fits` (`:2187-2193`); each fit's `best_innerval_fraction` precomputed by helper (explicit > max(history) > final, `:1120-1141`). Pool = converged fits if any, else all; argmax `(best_frac, -replicate)`; fallback marks `selected_converged=False` (`:1144-1188`). Annotation written back to `training_fits` (`selected`/`selected_converged`, `:2194-2199`); eval emission passes `bool(fit_info["converged"])`, `selected_converged` per selected replicate (`:2453-2466`). | `exp6_runner.py:1120-1188,2185-2199` |
| `subspaces.pt` contents | **VERIFIED.** Always written (`:2213-2239`): `learned{k:{r:fp32[d,k]}}`, `diffpca{k:{None:fp32}}`, `shuffled{k:{r:fp32}}`, plus `selected_by_k{k:{replicate,converged,selected_converged,best_innerval_fraction}}` iff any selection exists. Empty conditions omitted (`if reps`). Written **before** Phase 6 — Run1's crashed run had already produced it on Kaggle FS (never downloaded; kernel deleted). | `exp6_runner.py:2213-2239` |
| `training_log.json` contents | **VERIFIED (modulo T34-01).** Full per-fit `history` (step/epoch/train_loss/grad_norm/lr/innerval_loss+fraction every 2 epochs + final — `das_train.py:1051-1065`), π indices per replicate, manipulation stats, restart-overlap diagnostic (`pairwise_frame_overlap`, `:2204-2211`), selected table with seed + all-restart scores (`:2243-2266`). `_write_json` fsyncs (`:270-274`); sha256 in summary (`:2671-2673`). | `exp6_runner.py:2240-2281` |
| Execution-failure guard | **VERIFIED.** `if not execution_failure:` wraps the whole fit block (`:2073`); on failure `learned_frames={k:{}}`, `shuffled_frames={}`, `training_fits=[]`, `selected_by_k={}`, yet diff-PCA frames, `subspaces.pt`, and `training_log.json` are still written, and Phase 6 emits clean/full/diffpca only (`:2476-2480`). | `exp6_runner.py:2063-2073,2213-2281` |

Test evidence (2026-12-09, this audit): `python -m pytest
tests/test_exp6_runner.py tests/test_das_train.py tests/test_exp6_data.py -k
"select_restart or shuffled or permute or innerval or train_subsample" -q` →
**17 passed**, 106 deselected (94.5 s). Covers `test_select_restart_*`
(`test_exp6_runner.py:672,692`), shuffled seed matching (`:711`), shuffled
training path (`:832`), derangement/donor-fraction/reuse (`test_das_train.py:324,
361,400`), innerval recompute/tamper-impossibility (`test_exp6_data.py:224,276,
314,843,857`). Prior full-suite evidence at `cbdaa6a`:
`audit-09-runner-train.md:87-92` (53 passed).

## Run1 reconstruction — what tier/steps actually ran

Log parsed as 346 JSON stream chunks (184 stdout / 162 stderr) spanning
t=7.14 s→2136.58 s (`asura-run1-error-log.txt`). Content is stream-duplicated
(pip block ×2, transformers `[ERROR]` ×2, weight-loading ×3, identical traceback
×3), so chunk counts are not event counts.

| t (s) | Event (VERIFIED from chunks) |
|---|---|
| 9.8–22.7 | pip install `transformers==5.11.0`, `tokenizers==0.22.2` |
| 22.77 | `{"harness_files": 20, "bbq_jpp": "0.1.0"}` |
| 45.2–101.5 | HF unauthenticated warnings; model fetch (2 files, 48.35 s/it) then `Loading weights: 100% 426/426` |
| **101.7 → 2125.4** | **2023.8 s with zero stdout/stderr chunks** (minutes 2–34: no chunks; chunk/minute = {0:195, 1:17, 35:134}) |
| 2125.44 | `TypeError: converged must be a bool` ×3 — frames: `run_exp6:2396` (HEAD) → `_emit_eval:2364` (HEAD) → `evaluate_and_record:760` → `record_from_scored:603` |
| 2130.01 | `{"runner_returncode": 1}`; papermill `SystemExit: 1` |

**What the traceback proves (VERIFIED).** The crash is at the *first* Phase-6
emit (HEAD `_emit_eval` default `converged=None` forwarded to strict
`record_from_scored`; clean/full/diffpca/random callers omit it — the WT fix at
`:770-775,2395-2406,2435+` postdates Run1). Reaching `_emit_eval` proves Phases
0–5 **returned normally**, i.e. `subspaces.pt` and `training_log.json` were
written and Phase 6 was entered. It does **not** distinguish trained vs
execution-failure: both paths reach the same first clean emit (`:2423-2431`).

**What the 2023.8 s gap proves (INFERRED, by elimination).** Pre-eval work in the
gap is captures only in the execution-failure reading: Phase 1 discovery finals
2544×2 + train H24 512×2 + innerval 2N (N∈[48,400]) + Phase 4 eval/utility
512+128 + M0 G-EQ/probes ≈ 6,900–7,600 full forwards (`x2-runtime.md:50-75`).
2023.8 s / ~7,380 items ≈ **0.27 s/item** — squarely in the planning bracket
(pilot 0.597 s/unit; TFLOP bracket 0.10–0.34 s, `x2-runtime.md:136-142`), leaving
no room for gradient training:

- Minimum non-failure ladder (ep30, B=3, shuffled ks{4,8} → 21 fits × 1920 steps
  × 16 directed fwd+bwd) at the *most optimistic* Tier-2 rate in-repo
  (0.4 s/step, w1-14) = 16,128 s of training alone — 8× the entire gap. Even at
  capture=0.10 s/item (738 s), the residue allows 0.032 s/step = 2 ms per
  directed fwd+bwd through ≥24 blocks: implausible.
- The ep50/full ladders (3200 steps/fit, 35–65 fits) are excluded a fortiori.
- M1 consistency: at measured cap ≈0.27 s/item, the min-ladder gate needs
  step_rate ≲0.15 s/step (interpolating `x2-runtime.md:169-180` thresholds);
  Tier-2 ≥0.4 and Tier-1 ≥1.13 s/step both exceed it ⇒ `project_plan` returns
  `execution_failure=True` with fallback plan epochs=30, steps_per_fit=1920,
  shuffled_B=3, shuffled_ks=[4,8], random_S=5 (`exp6_runner.py:1061-1073`).

**Conclusion (INFERRED, strong): Run1 ran the M1 EXECUTION FAILURE path —
0 gradient-DAS optimizer steps, 0 learned/shuffled fits.** Diff-PCA frames were
computed (0 forwards) and written to `subspaces.pt` as `{k:{None:…}}` with
`learned={}`, `shuffled={}`, no `selected_by_k`; `training_log.json` would have
recorded `fits=[]`, `execution_failure=true`, and the *planned-but-unexecuted*
epochs=30/steps_per_fit=1920 (see T34-01 hazard).

**Tier: UNKNOWN.** The log prints no tier, phase, loss, or step lines (the runner
logs nothing between model load and the crash — itself a finding for Run2
observability). Tier-1 vs Tier-2 differs only in the ~seconds-long M0 probes and
the (skipped) training path, indistinguishable in aggregate timing. Tier is
recorded in the manifest M0 checkpoint (`:1992,2021-2032`) which died with the
deleted kernel; the partial download recovered only a truncated
`cache_h24.pt` (written pre-M1, tier-neutral). Recovery path if ever needed:
none from this log; Run2 must print `{tier, plan}` at M1 (WT already checkpoints
it to the manifest — externalize the stdout line).

**Exact innerval N, measured capture/step rates, G-EQ outcome: UNKNOWN** (same
reason). No `subspaces.pt`/`training_log.json`/`summary_run.json` exists locally
(glob `runs*/**` empty) or in evidence.

## Claims ledger

- **VERIFIED:** all wiring rows above (code-read at file:line, WT≡HEAD for
  Phase 5); 17 targeted tests pass; Run1 log chunk/timing/traceback facts;
  crash mechanism (HEAD `converged=None` → strict bool check at first clean emit).
- **INFERRED:** Run1 took execution-failure path with 0 executed DAS steps
  (timing elimination + M1 gate arithmetic); fallback plan values 30ep/1920/B3/
  {4,8}/S5 in its (lost) training_log; twin-donor contamination impact (T34-02).
- **UNKNOWN:** Run1 tier; exact innerval N; M0-measured rates; whether the
  triplicated log chunks reflect stream duplication or repeated cell execution.
