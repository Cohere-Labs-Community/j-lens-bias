# FINAL AUDIT 20 — runner training wiring vs run-11 `training_log.json`

Check date: 2026-12-12. Scope (read-only): learned + shuffled DAS fits, fit/permute
seeds, `select_restart`, the Phase-5 `subspaces.pt` checkpoint/final save, and the
honesty of `training_log.json` fields, in `src/bbq_jpp/exp6_runner.py` +
`src/bbq_jpp/das_train.py` against run-11 artifacts at
`runs/7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07/asura212/s0/outputs/outputs/`
(kernel `asura212/qj-7fc40255a01c-s0`; `DECISIONS.md:75`).
Labels per AGENTS.md: VERIFIED = recomputed/read in artifacts; INFERRED = derived from
stated code/design; UNKNOWN = not recorded.

**Verdict: PASS for run-11 — no blocking dishonesty in the wiring or the log.**
Every number in run-11 `training_log.json` that this lens recomputed matches the
runner's own definitions exactly (20/20 fits: seeds, steps, best/final fractions,
plateau `converged`; 5/5 per-k selections; 5/5-per-replicate permutation bijections;
hash binding in `summary_run.json`). The findings below are provenance gaps that
bite only on crash paths or on a careless reader, not on any run-11 number:
the log is written once, after all fits (F20-1); the returned frame is a
best-of-4-snapshots iterate whose snapshot step is inferable but not logged
(F20-2); shuffled innerval fractions are scored on permuted targets but carry no
explicit flag (F20-3).

**Code identity (VERIFIED):** all 18 `.py` files under the run-11
`outputs/payload/src/bbq_jpp/` are byte-identical to the current `src/bbq_jpp/`
working tree (byte comparison, incl. `exp6_runner.py` 172,340 B and
`das_train.py` 122,482 B). Line citations below therefore describe the code
that actually ran run-11, not merely today's tree.

## 1. Learned-fit wiring (VERIFIED)

- Freezes: `parse_exp6_config` rejects any `ks != [1,2,4,8,16]` (`:436-442`),
  any `restarts != 2` (`FROZEN_RESTARTS = 2`, `:257`, enforced `:444-449`),
  epochs ≠ 25 (`:454-458`, so 15 can only arise inside `project_plan`), and any
  explicit `steps_per_fit` (`:464-471`, must be `None` = auto). Run-11
  `outputs/config.json`: epochs 25, steps_per_fit null, restarts 2,
  ks [1,2,4,8,16], sample_seed 20261201, train_pairs_cap 192, layer 24 ✓.
- Plan: Phase 3 calls `project_plan(..., train_pairs=len(train_pairs), ...)`
  (`:2677-2695`, actuals not caps); run-11 manifest `execution.m1` records
  epochs 15, steps_per_fit 360, shuffled_B 5, shuffled_ks [4,8],
  should_arms.diffpca_shuffled = `disabled_by_m1`, execution_failure false.
  360 = 15 × ⌈192/8⌉ (steps/epoch 24 at `BATCH_PAIRS = 8`, `:279`) ✓ matches
  `training_log.json` planned fields.
- Loop: `for k in ks: for replicate in range(restarts)` (`:2861-2876`) →
  5 ks × 2 = 10 learned fits; each appends condition/k/replicate/seed/converged/
  final/best/history/steps_executed/steps_planned/tier. Train and innerval
  captured pairs are built once from the h24 cache (`:2795-2812`).
- Dispatch: the `_fit` closure (`:2834-2859`) delegates to `_fit_das`
  (`:1663-1735`). Tier-2 binds `downstream_fn=None` +
  `make_downstream_fn_batched(model, tier, layer=layer)` (`:2790-2793`) and
  calls `das_train.train_das(..., steps=360, epochs=15, batch_pairs=8,
  downstream_fn_batched=..., microbatch_pairs=MICROBATCH_PAIRS)`. Both
  `steps` and `epochs` are passed; `train_das` lets `steps` win
  (`total_steps = steps if steps is not None …`, `das_train.py:1700-1701`),
  consistent here because the plan derived steps from the same epochs.

## 2. Seeds (VERIFIED, 20/20 fits)

| Stream | Formula | Code |
|---|---|---|
| learned fit | `sample_seed + 100000 + 1000·k + replicate` | `exp6_runner.py:1202-1204` |
| shuffled fit init | `fit_seed(sample_seed, k, replicate % restarts)` (cycled) | `:1212-1216` |
| train-target permute | `770000 + replicate` | `:1207-1209`, `:280` |
| innerval permute (shuffled) | `770000 + 100000 + replicate` (= 870000+r) | `:1902-1912` |
| diffpca_shuffled | `880000 + r` (disabled in run-11) | `:1948-1951`, `:261` |

Recomputation against run-11 `training_log.json`: **0 seed mismatches in
20/20 fits** (learned exact; shuffled with `restarts=2` cycling:
replicates 0..4 → seeds rep 0,1,0,1,0 per k, e.g. k=8:
20369201/202 alternating). Ranges are disjoint (fit ≈ 20.36 M; perms
770k/870k/880k), and k-spacing 1000 with replicate < 1000 prevents cross-k
collision. The same seed drives both the QR init
(`das_train.py:300-301`) and the batch-order generator (`das_train.py:1712`),
so cycled shuffled replicates 0/2/4 (resp. 1/3) share init *and* batch order
with each other and with the corresponding learned restart — a matched-pair
design (§9.11, `:1213-1214`, `:2921-2922`), not an accident; but shuffled
"replicates" are therefore not independent draws in init/order, only in the
target permutation (F20-6, informational).

## 3. Shuffled-fit wiring (VERIFIED)

Permutations are built once per replicate before any shuffled fit
(`:2893-2917`): `permute_targets(train_captured, seed=770000+r)` for the
training targets and `shuffled_innerval_pairs(innerval, r)` (seed 870000+r,
`:1915-1934`) for innerval. Fits then run k-major over
`plan["shuffled_ks"] = [4,8]` × B=5 (`:2918-2942`), each with
`innerval_override=` its replicate's permuted innerval, so best-snapshot
selection inside `train_das` is scored against permuted targets
(`:2842-2848`). The same train permutation is reused for k=4 and k=8
(by-replicate dicts, `:2892-2917`).

Log audit: `shuffled_perm_indices` holds 5 replicates × (192 + 192) donor
slots; recomputed **bijection over range(384) holds 5/5, self-pair
violations 0/5**, matching `permute_targets`' contract
(`das_train.py:1032-1041`; `n_pool = 2·192` directed slots, `:1106`).
Manipulation stats are sane for pooled cross-direction permutation:
donor_direction_fraction 0.469–0.589 (≈0.5), donor_twin_fraction 0.0,
mean_abs_target_shift ≈1.64–1.73. The permuted **innerval indices are not
logged** — only the seeds (`shuffled_innerval_perm_seeds` 870000..870004,
and per-fit `innerval_perm_seed`, `:2938`); reconstruction would need the
innerval pool order, which the log does not carry (UNKNOWN from the log
alone, reproducible in principle from manifest + capture order).

## 4. `select_restart` (VERIFIED, 5/5 ks recomputed)

`select_restart` (`:1264-1308`): filters to rank k, prefers the converged
pool, else falls back to all restarts with `selected_converged=False`;
score = `best_innerval_fraction` (explicit field → max over history →
final, `:1219-1240`), ties → lowest replicate via `-replicate` in the max
key (`:1284-1291`). The runner applies it per k to learned fits only and
stamps `selected`/`selected_converged` on learned fit records only
(`:2946-2958`); shuffled fits carry neither key (verified in log key sets).

Independent recomputation from the logged histories reproduces every
selection, seed, fraction and converged flag:

| k | selected rep (log) | converged | selected_converged | best_innerval |
|---|---|---|---|---|
| 1 | 0 | false | **false** (fallback) | 0.4089 |
| 2 | 1 | true | true | 0.7136 |
| 4 | 1 | false | **false** (fallback) | 0.7612 |
| 8 | 0 | true | true | 0.7794 |
| 16 | 1 | false | **false** (fallback) | 0.8046 |

So 3 of 5 ks selected a non-converged restart (neither restart plateaued);
this is recorded honestly, not hidden. The primary k=8 selection *is*
converged, so gate-facing consumers of k=8 are unaffected by the fallback.
Minor robustness note (not triggered in run-11 — all fractions finite,
replicates int): a NaN `best_innerval_fraction` would make `max()` ordering
unspecified, and a non-int replicate silently defaults to 0 (`:1287`,
`:1293-1297`).

## 5. Checkpoint save (VERIFIED for final artifact; intermediate unobservable)

`_save_subspaces_checkpoint` (`:2212-2242`) is guarded on any learned frame
existing (`:2232-2233`, and again at the call site `:2884`) and writes via
the shared `_subspaces_payload` builder (`:2159-2209`: detached fp32
contiguous copies, int k/replicate keys, `selected_by_k`/
`diffpca_shuffled` keys omitted while absent). Call site: after the learned
loop, before the shuffled permute block (`:2878-2888` vs `:2893-2898`) —
exactly the run-9 failure point. The unconditional final save
(`:2972-2978`) overwrites the same path with the full payload.

Run-11 `subspaces.pt` (VERIFIED by load): keys
{diffpca, learned, selected_by_k, shuffled}; learned {1,2,4,8,16}×{0,1},
shuffled {4,8}×{0..4}, diffpca {1,2,4,8,16}×{None}; **all 25 tensors
fp32 with shape [2560, k]**; `diffpca_shuffled` absent (disabled ✓);
`selected_by_k` payload equals `training_log.json:selected_by_k` and
`summary_run.json:selected_by_k` exactly. Two caveats: (i) the incremental
checkpoint is overwritten by the final save at the same path, so its
transient existence/content in run-11 is **UNKNOWN from artifacts** (code +
`tests/test_exp6_runner.py:1894-1986` checkpoint tests cover the logic);
(ii) `torch.save` is direct, not atomic-via-temp+rename (`:2235-2241`,
`:2978`), and the checkpoint call discards the returned path with no log
line — a crash mid-save could leave torn bytes, and run-11's stdout plan/
phase prints never record that the checkpoint fired (F20-5, minor).

## 6. `training_log.json` honesty vs the runner (VERIFIED, denominators exact)

Written once at `:3057` via `_write_json` (flush + fsync, `:318-322`;
`json.dumps` defaults would emit bare `NaN`, but the run-11 log is
**all-finite, VERIFIED**). Recomputations from the file itself:

- Counts: 20 fits = 10 learned (5 ks × 2) + 10 shuffled (2 ks × 5);
  `n_fits_executed` 20 = len(fits); `executed=true`,
  `execution_failure=false`, tier `tier2` on all 20 fits and top-level ✓.
- Steps: per-fit `steps_executed` = `history[-1]["step"]`
  (`_executed_steps`, `:1243-1261`) = **360 for 20/20 fits**, equal to
  `steps_planned`; `steps_executed_total` 7200 = Σ fits ✓. On the
  execution-failure path the same code writes executed=false / total 0 with
  planned values carried separately (`:3021-3033`) — the honest design;
  run-11 simply never took that path.
- History is sparse by design: innerval eval every 4 epochs
  (`das_train.py:1702-1705`) + forced final (`:1831`) → records at steps
  96/192/288/360 (epochs 4/8/12/15) in all 20 fits. `best_innerval_fraction`
  = max over history and `final_innerval_fraction` = last record,
  **0 mismatches in 20/20**; `converged` recomputed from
  `is_plateau_converged` (10-epoch window, 1% tol, `das_train.py:1195-1254`)
  matches **20/20** (learned 3/10 true; shuffled 10/10 true — see F20-3).
- Returned frame = best innerval snapshot (`das_train.py:1641-1649`,
  strict-`>` update `:1736-1739`, returned `:1834-1838`). The log records
  no `best_step`; the argmax step is reconstructible from history
  (distribution over 20 fits: 96→2, 192→6, 288→5, 360→7), i.e. **13/20
  stored frames are mid-training snapshots, not final iterates** (F20-2).
- Binding: `summary_run.json:hashes.training_log_sha256` =
  `d9566233…f27d4751a918d5f25ee78e4449a` recomputes exactly from the file
  bytes; manifest M1 plan (15 epochs / 360 steps / B=5 / ks [4,8]) matches
  log planned + shuffled fields ✓.
- Legacy duplication: top-level `epochs`/`steps_per_fit` repeat the
  *planned* 15/360 alongside explicit `planned_*` and `config_epochs=25`
  (`:3027-3031`). Numerically harmless in run-11 (executed = planned), but
  a reader skimming the legacy keys could misread planned as executed on
  other paths (F20-4, low).

## 7. Findings

- **F20-1 (Moderate, crash-path only; no run-11 impact).** No incremental
  training log and no checkpoint until the *entire* learned loop finishes
  (`:2861-2888`; log at `:3057`, after the final save). A crash mid-learned
  loses frames and provenance; a crash in the shuffled block preserves
  learned frames in `subspaces.pt` but loses every fit record (seeds,
  histories, converged, selection — the checkpoint payload omits
  `selected_by_k` by construction, `:2199-2208`). Run-11 completed
  Phase 5, so its log is complete (VERIFIED).
- **F20-2 (Low–moderate, provenance).** No explicit best-snapshot step in
  the log; frame identity ("which iterate is this?") requires argmax over
  a 4-point history. Reconstructible in run-11, but unstated.
- **F20-3 (Low, labeling).** Shuffled `best_`/`final_innerval_fraction`
  and `converged` are scored on *permuted* innerval targets (≈0.48–0.51,
  all converged) vs learned on true innerval; the log distinguishes them
  only by condition name and the presence of `innerval_perm_seed`. Pooling
  the two fraction columns without that knowledge would be a category
  error the file does not itself prevent.
- **F20-4 (Low).** Legacy `epochs`/`steps_per_fit` duplicate planned, not
  executed, values (mitigated by `planned_*`/`config_epochs`/per-fit
  `steps_executed`).
- **F20-5 (Minor).** Non-atomic `torch.save` for both checkpoint and final
  `subspaces.pt`; checkpoint firing is not logged (return value discarded,
  `:2885-2888`) and is unobservable post-overwrite in run-11.
- **F20-6 (Informational, by design).** Shuffled seed cycling makes
  replicates share init + batch order pairwise (§2); replicates differ
  only by target permutation (and innerval permutation). Correct as a
  matched control, but "5 independent shuffled replicates" overstates the
  independence of the init stream.
- **F20-7 (Informational).** Theoretical `select_restart` edges (NaN
  score, non-int replicate defaulting to 0) — none triggered in run-11
  (VERIFIED finite/int throughout).

**Bottom line:** the learned+shuffled wiring, seed assignment,
`select_restart` application, checkpoint/final save, and every recomputed
field of run-11 `training_log.json` agree exactly with the code that ran
(byte-identical payload). Remaining risk is confined to Phase-5 crash
provenance (F20-1) and reader-facing labeling (F20-2/F20-3/F20-4).
