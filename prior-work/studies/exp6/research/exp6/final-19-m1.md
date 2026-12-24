# FINAL AUDIT 19 — `project_plan` M1 arithmetic vs run-11 actuals

Check date: 2026-12-12. Scope (read-only): run-11 M1 record and phase timings
(`runs/7fc40255…/asura212/s0/outputs/outputs/summary_run.json`, copied in
summary form to `reports/exp6-run11/summary.json` hashes), `training_log.json`
same dir, `project_plan` in `src/bbq_jpp/exp6_runner.py:897-1195`,
`reports/06-minimal-subspace-curve.md`, `research/exp6/SYNTHESIS-FREEZE.md` §15.
Labels per AGENTS.md: VERIFIED = recomputed/read in artifacts;
INFERRED = allocation estimate from stated rates; UNKNOWN = not recorded.

**Verdict: internal arithmetic CORRECT, pricing model materially wrong on
training. VERIFIED:** `project_plan`'s 8.927936 h reproduces exactly from its
formulas at the M0 rates, and the chosen ladder (epochs 15, shuffled ks {4,8},
B=5, S=20) is the deterministic first fit in the frozen decision order — all
31 earlier combos project >9.0 h. **But** actual measured phases total
5.567566 h: the projection overstates actual spend by 3.360 h (+60.4% over
actual), essentially all from training (projected 6.733 h vs actual phase-5
3.275 h, 2.06×). Capture, eval, and utility pricing are accurate to ≤2%.
Run-11 correctly did **not** take the execution-failure path; the two
disclosure gaps are minor (50 s with-SHOULD margin and 3.43 h actual headroom
not stated in `reports/06`).

## 1. Run-11 M1 record (VERIFIED, `summary_run.json:m1` + `m0`)

| Quantity | Value |
|---|---|
| Gate `max_hours` | 9.0 h (`exp6_runner.py:278`, v1.7) |
| `projected_hours_must` | **8.927935591258716 h** (margin 0.072064 h = **4.32 min**) |
| `projected_hours_total_with_should` | 8.986102337229962 h (margin **0.013898 h = 50 s**) |
| `capture_sec_per_item_discovery` | 0.2726566217402094 s |
| `train_sec_per_step` (M0 accumulated-step probe) | 2.068074703000093 s |
| Counts | discovery 2544, train 192, innerval 226, eval 256, control 128, heldout 590, utility 128 |
| Chosen | epochs 15 (config 25), steps/fit 360, ks [1,2,4,8,16], restarts 2, shuffled B=5 on ks {4,8}, random S=20, tier2 |
| SHOULD | random_in_complement ✓, dose_alpha ✓, diffpca_shuffled `disabled_by_m1` |
| `execution_failure` | false (summary, M1, and `training_log.json` agree) |

Breakdown sums exactly to MUST (VERIFIED recomputation):
capture 0.500173 + train_learned 3.366366 + train_shuffled 3.366366 +
eval_must 1.667447 + utility 0.019389 + overlap 0.008194 = 8.927936 h.
The learned/shuffled equality is not an error: 2 restarts×5 ks = 10 fits and
B=5×2 ks = 10 fits, at one per-fit price (`exp6_runner.py:1062-1064`).

## 2. Internal arithmetic — replication (VERIFIED)

Replicating `_totals` (`:1049-1093`) at the run-11 rates/counts:

- Capture items `2·2544+2·192+2·226+2·256+128+40 = 6,604` → 0.500173 h ✓
- Per fit: steps/epoch = ⌈192/8⌉ = 24; steps 360; innerval evals
  ⌈360/(2·24)⌉ = 8; per-fit sec = 360·2.068075 + 8·452·(2.068075/16)
  = 744.507 + 467.385 = 1,211.892 s → 20 fits = 6.732732 h ✓
- Eval MUST forwards: core 2·256·(1+10+5)=8,192 + control
  2·128·(40+10+4)=13,824 (unique-random 40 at S=20; shuffled 5·2=10)
  = 22,016 → 1.667447 h ✓
- Utility 2·128 fwd = 0.019389 h ✓; overlap 590·0.05 s = 29.5 s = 0.008194 h ✓

Ladder enumeration (all 36 combos, replicated): the chosen combo is the
**unique first fit** in frozen order epochs [25,15] → shuffled-ks [all5,{4,8}]
→ B [10,5,3] → S [20,10,5] (`:1120-1153`). Boundary evidence: every ep25
combo fails (minimum 10.717 h, ep25/{4,8}/B3/S5); every ep15/all-ks combo
fails (minimum 10.417 h); ep15/{4,8}/B10/S20 = 12.488 h; next fit after the
chosen one would be B5/S10 = 8.734 h. No earlier combo lies within 1.4 h of
the gate, so the choice is robustly deterministic given the formulas — not
cherry-picked, not held-out-driven. SHOULD greedy-add (`:1131-1139`):
RIC (+0.019389 h) and dose (+0.038778 h) fit under 9.0 h;
diffpca_shuffled would add 2·128·20 fwd = 0.387778 h → 9.374 h > 9.0 h,
so `disabled_by_m1` is the correct recorded outcome.

## 3. Breakdown accuracy vs phase timings (VERIFIED sums; allocations INFERRED)

Actual `phase_timings_sec` sum = 20,043.239 s = **5.567566 h** (matches
`total_elapsed_sec_measured_phases` exactly). Actual/projection = 0.6236.

| Component (proj. h) | Actual comparable (h) | Δ actual−proj | Accuracy |
|---|---:|---:|---|
| capture 0.500173 | phase1 0.448724 + phase4 0.048277 + G-EQ captures in phase2 ≈0.00303 (est.) = 0.50003 | ≈ −0.0001 | **exact** (phase1 0.272689 s/item vs rate 0.272657, +0.01%; phase4 −0.40%) |
| train learned+shuffled 6.732732 | phase5_train = 3.275003 (20 fits, 7,200 steps) | **−3.457729** | **2.06× overprojection — sole material error** |
| eval_must 1.667447 | phase6 1.757072 incl. SHOULD; MUST-only est. (remove 768 SHOULD fwd at actual mean rate) 1.69784 | +0.03039 (MUST) | +1.82% per forward (0.277627 vs 0.272657 s) |
| utility 0.019389 | phase7 = 0.019014 | −0.000375 | −1.9% ✓ |
| overlap 0.008194 | phase8 = 0.002985 | −0.005210 | proj 2.75× actual, but only 18.8 s absolute |
| (unpriced) | phase0 0.000607 + phase2 non-capture ≈0.00729 + phase3 0.005026 + phase9 0.000541 = 0.01346 | +0.01346 | negligible (0.24% of actual) |
| SHOULD (not in MUST) | est. 768 fwd in phase6 = 0.05923 | vs priced 0.05817 ✓ | +1.8%, same eval rate |

Waterfall: 8.927936 − 3.457729 (train) + 0.03039 (eval MUST) + 0.05923
(SHOULD actual) − 0.00014 (capture) − 0.000375 (utility) − 0.005210 (overlap)
+ 0.01346 (unpriced phases) = 5.567566 h ✓. Records check: phase-6 records
23,296 = expected (`summary_run.json:records`), = 512 clean (0 fwd) +
22,016 MUST fwd + 768 SHOULD fwd — the priced counts were realised exactly.

## 4. Why training is overpriced 2.06× (VERIFIED bounds; mechanism UNKNOWN)

Projected per fit 1,211.892 s vs actual phase-5 average 589.500 s/fit
(phase-5 also contains diff-PCA/perm setup, so per-fit training ≤589.5 s).

1. **Innerval cadence mismatch (VERIFIED).** `project_plan` prices
   `eval_every = 2·steps_per_epoch` = every 2 epochs → 8 evals/fit
   (`exp6_runner.py:1051-1054`). Tier-2 `train_das` defaults to every
   **4 epochs** (`das_train.py:1632-1635,1702-1705`, freeze v1.6), and all
   20 run-11 fits record exactly 4 history evals (steps 96/192/288/360).
   Halving the count at the projected rate alone removes 233.7 s/fit.
2. **Innerval priced at fwd+bwd rate (VERIFIED reading).** Priced at
   `step_rate/16` = 0.129255 s/directed call (`:1042,1054`); executed
   innerval is `no_grad` forward-only (`das_train.py:1632`). Exact actual
   innerval seconds: UNKNOWN (no per-eval timings in `training_log.json`).
3. **Probe step rate exceeds executed steps (VERIFIED bound).** Even with
   free innerval, pure steps at the probe rate cost 744.507 s/fit > the
   589.5 s actual total. Hence the effective executed step is ≤
   589.5/360 = 1.6375 s — the M0 probe (2.068075 s) overstates it by ≥20.8%.
   Why (probe warmup, sequence-length mix, caching): UNKNOWN from artifacts.

So the projection's formulas are internally consistent, but two pricing
assumptions (cadence, innerval rate) contradict the executed Tier-2 path,
and the probe rate is conservative vs executed steps. All three bias the
same way: toward smaller ladders.

## 5. Ladder choices — conservative, not dishonest (INFERRED counterfactuals)

Given the frozen formulas at M0 rates, the executed ladder is forced (§2).
Against *actual* unit costs, headroom existed: actual total 5.568 h leaves
3.432 h under the 9.0 h gate (INFERRED, constant-rate extrapolation:
B=10 instead of 5 at ep15/{4,8} adds ≈10 fits·589.5 s + 2,560 eval fwd
≈ +1.83 h → ≈7.40 h; ep25/{4,8}/B5 adds ≈ ×1.67 train steps → ≈7.8 h;
ep15/all-ks/B3 adds ≈ +0.92 h → ≈6.5 h — all would have fit actuals).
These are planning counterfactuals, not executed runs (INFERRED). The
conservatism is the price of the §4 mispricing; it did not fabricate a
failure, and `reports/06:85-92` discloses epochs 15/360 steps as executed.

## 6. Execution-failure honesty

- **Run-11 did not execute-fail, and says so correctly.** `status: COMPLETE`,
  `execution_failure: false` in summary/M1/training log; 20/20 fits,
  7,200/7,200 steps, 23,296/23,296 records. `reports/06:10-14,16-24` labels
  the outcome FAILURE subtype F-CONTROL-MATCH (a gate failure, C_S), explicitly
  "(not execution-failure)" — the two failure kinds are not conflated. ✓
- **MUST margin disclosure accurate but incomplete.** "Passed by ~4 minutes"
  (`reports/06:87-88,244-245`) matches the recomputed 4.32 min. Not disclosed:
  the binding with-SHOULD margin was 50 s, and retrospectively the run
  finished 3.36 h under projection / 3.43 h under the gate. Minor omission;
  all underlying numbers are in `summary_run.json:m1/phase_timings_sec`.
- **SHOULD bookkeeping honest.** `diffpca_shuffled` recorded as the string
  `disabled_by_m1` with `enabled: false` in summary and training log
  (never silently dropped, per `exp6_runner.py:1128,1166`), and `reports/06:80-83`
  lists each SHOULD arm's realised status (RIC ✓, dose ✓, diffpca_shuffled ✗).
- **Gate raise disclosed.** 5.5 h → 9.0 h (v1.7, pre-run-8,
  `SYNTHESIS-FREEZE.md` §15; `reports/06:237-240`). For scale: at run-11
  rates the old 5.5 h gate would have exec-failed at *every* ladder rung
  (minimum-ladder projection 7.213 h, §2 replication) — i.e. run-11's
  training execution depends on the disclosed amendment, not on any
  in-kernel discretion. Historical exec-failure runs 3–7, 10 are preserved
  with projections in `reports/06` Appendix B (report text VERIFIED;
  raw summaries not re-audited in this lens).

## 7. Claims ledger

- **VERIFIED:** breakdown sums to MUST; per-component replication (§2);
  ladder first-fit uniqueness (31 earlier combos >9 h, nearest nonchosen
  fit boundary 12.488 h); phase-timings sum 5.567566 h; per-component
  actuals table (§3, direct phases); 4-eval/fit cadence in all 20 fits;
  executed-step ≤1.6375 s bound; margins 4.32 min (MUST) / 50 s (with SHOULD);
  `execution_failure=false` with complete fits/steps/records;
  `disabled_by_m1` correctness under the greedy rule.
- **INFERRED:** G-EQ portion of phase-2 (≈40 items×rate), SHOULD portion of
  phase-6 (768 fwd at actual mean rate), unpriced-phase remainder;
  §5 constant-rate ladder counterfactuals (≈6.5–7.8 h).
- **UNKNOWN:** actual innerval-eval seconds and pure executed step seconds
  separately (no per-step/eval timings recorded); why the M0 probe exceeds
  the executed step rate; phase-3's 18.09 s composition (pure arithmetic
  plus manifest update).

**Bottom line:** M1's arithmetic is exact but its training price is wrong
by 2.06× (cadence 2-vs-4 epochs, fwd+bwd innerval pricing, conservative
probe rate), making the 4-minute projected margin an artefact — the run
actually used 5.57 h of a 9.0 h gate. The ladder actually executed is the
honest deterministic consequence of the frozen formulas at M0 rates, the
execution-failure path was correctly not taken or claimed, and the report's
disclosures are accurate with two minor gaps (50 s with-SHOULD margin;
actual-vs-projected total not stated in `reports/06`).
