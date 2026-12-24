# S03 critical review — shuffled-control validity (run 11)

Check date: 2026-12-12. Mode: read-only review; this file is the sole deliverable; no subagents or model/Kaggle runs used.
Labels: **VERIFIED** = directly read/recomputed from cited files; **INFERRED** = consequence of those facts; **UNKNOWN** = not identifiable from available evidence.

## Bottom line

**The run-11 C_S value is a real failure of the frozen operational control, not a demonstrated shuffle-implementation artifact.** VERIFIED: all five shuffled k=8 replicates exceed 0.30; pooled f8 = 0.55415 (95% CI [0.39178, 0.67440]); train-pool donor_twin_fraction = 0 for every replicate; and run 11 used independently permuted innerval targets, not true-target innerval selection.

The attribution is narrower than “the learned bias subspace is proved non-specific.” **INFERRED:** the pooled-margin shuffle retains a shared target level and can train a generic margin-moving direction; same-polarity transfer (reported f8 = 1.092) is consistent with that explanation. **UNKNOWN:** how much of the 0.554 is generic pooled-target geometry versus residual selection/design effects. A different, stricter conditional/residual shuffle or a final-frame rule could plausibly produce ≤0.30, but run 11 provides no evidence that it would, and changing the null after seeing C_S cannot replace the frozen verdict.

## Evidence snapshot

- HEAD at review: `6d5eb44e7fe4632cc971d5cfa6756facc06edeea`.
- `src/bbq_jpp/das_train.py` SHA-256: `b14efb2c1c82dbeb4691e8c3da9aaa96681dff553e1f1def2db67626aa6f767b`.
- `src/bbq_jpp/exp6_runner.py` SHA-256: `f63570a18d01636b976743c0dfcbfa23d556339a9a327065812e95db94a2dc78`.
- Run-11 `training_log.json` SHA-256: `d9566233dcbbee01fbf8d59589e0eafe76f5d2f7d4751a918d5f25ee78e4449a`, matching the hash receipt in `reports/exp6-run11/summary.json:38-42`.
- Raw run directory: `runs/7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07/asura212/s0/outputs/outputs/`.

## 1. What was actually shuffled — VERIFIED

`das_train.permute_targets` pools both directed slots of every pair within category, performs pair-excluding bijective assignment, soft-minimizes same-twin donors, moves only the fixed-margin targets, and returns permutation indices plus manipulation statistics (`src/bbq_jpp/das_train.py:1009-1115`). The runner builds one train permutation per replicate and reuses it across k (`src/bbq_jpp/exp6_runner.py:2890-2903`); init seeds cycle the primary restart list (`:2921-2926`, seed rule `:1212-1216`).

Independent recomputation from the five stored run-11 index maps verified, for **5/5 replicates**:

- joint bijection over all 384 directed slots;
- zero own-pair donations and zero self-slot donations;
- same-direction donor fractions exactly matching the log: 0.50000, 0.58854, 0.53125, 0.46875, 0.50521;
- train-pool `donor_twin_fraction = 0.0`, `n_twin_matched = 0`, `n_twin_unmatched = 384` for every replicate (`training_log.json:1272-1312`).

Therefore the historical direction-stratified shortcut and train-pool twin leakage are **not** explanations for run 11. The soft matching is not a uniform permutation sampler, but no realized statistic indicates a high-transfer-biased assignment.

## 2. Pooled margins: intentional design, but a residual generic-direction route

The frozen amendment explicitly requires pooled cross-direction targets within category (`research/exp6/SYNTHESIS-FREEZE.md:72`), superseding the earlier direction-stratified implementation. It also preserves the complete target multiset; this is not an off-distribution target-scale manipulation.

However, preserving the marginal does **not** make every fitted direction pair-specific. **INFERRED mechanism:** after destroying the recipient–donor correspondence, the learner can still reduce Huber loss by moving the margin toward the shared target level using whatever low-rank direction the activations make easy to learn. If polarity/base activations contain a reusable generic direction, that direction transfers even though the target correspondence was shuffled. The reported same-polarity f8 = 1.092 (`reports/06-minimal-subspace-curve.md:157`) supports the presence of generic margin transfer, although it is a different intervention and does not by itself prove the mechanism.

Thus C_S is valid for the frozen question, “does this margin-trained shuffled fit transfer at ≤30% of full?” It is **not** a clean identification experiment for “is there any pair-specific component beyond all generic polarity/margin structure?” That stronger interpretation remains UNKNOWN.

## 3. Innerval-permuted selection: fixed relative to the old leak, but not fully audited

Run 11 did **not** use true-target innerval selection. The runner constructs a separate deterministic innerval permutation per replicate (`src/bbq_jpp/exp6_runner.py:1902-1934,2911-2917`) and passes it into the shuffled fit (`:2924-2926`). The log records seeds 870000–870004 (`training_log.json:1261-1267`) and the same seed on each k (`:584,643,702,761,820,879,938,997,1056,1115`). This closes the specific true-target checkpoint-selection defect described in `research/exp6/m50-09-permute.md:40`.

For k=8, the permuted-innerval trajectories are very flat:

| Replicate | Best fraction | Final fraction | Best − final | Full range over 4 checkpoints | Best epoch |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.50410 | 0.50095 | 0.00315 | 0.01240 | 8 |
| 1 | 0.50513 | 0.49939 | 0.00574 | 0.00824 | 4 |
| 2 | 0.48783 | 0.48783 | 0.00000 | 0.00298 | 15 |
| 3 | 0.50072 | 0.49182 | 0.00890 | 0.00890 | 4 |
| 4 | 0.49806 | 0.49623 | 0.00183 | 0.00885 | 12 |

Source: `training_log.json:836-1129`; statistics recomputed directly from those histories. The largest best/final gap is 0.00890 and no trajectory spans more than 0.01240. **INFERRED:** a large inflation caused by choosing an exceptionally good checkpoint is unlikely. **UNKNOWN:** the held-out effect of the selected epoch versus the final epoch, because epoch frames were not retained.

One provenance gap remains: `shuffled_innerval_pairs` discards innerval permutation statistics (`src/bbq_jpp/exp6_runner.py:1931-1933`), and the log stores only the innerval seed. Therefore innerval-pool twin matching is UNKNOWN. This cannot leak held-out labels directly, but forced same-twin innerval donors could make selection correlate with true-target direction; its magnitude is unmeasured.

## 4. How far run 11 is from the cap

The shuffled pooled delta is 0.288097 against full 0.519890, hence f8 = 0.554150 (`reports/exp6-run11/summary.json`, `gates.C_S`). Per-replicate fractions recomputed from `gates.T.replicate_pooled_shuffled` divided by the same full denominator are approximately:

| Replicate | Shuffled f8 |
|---:|---:|
| 0 | 0.610 |
| 1 | 0.688 |
| 2 | 0.408 |
| 3 | 0.542 |
| 4 | 0.523 |

**VERIFIED:** 5/5 replicates exceed 0.30; the smallest is 0.408. The pooled point estimate is 0.254 above the cap, and the lower CI bound 0.392 is also above it. Increasing B alone would reduce Monte Carlo error, not remove a common mean shift; the current draws give no evidence that the mean is near 0.30.

## 5. Could a corrected/stricter shuffle plausibly reach ≤0.30?

**INFERRED: yes in principle, but it is not established by run 11.**

- Fixing train-pool twin donation would change nothing: it is already zero.
- Replacing permuted-innerval best-snapshot selection with final-frame selection could change the result, but the flat histories make a 0.254 reduction speculative; no retained frames quantify it.
- A conditional/residualized shuffle designed to test pair-specific correspondence beyond shared direction/template means could lower transfer. It would test a stronger/different null and must be pre-specified; it cannot retroactively convert this run to a pass.
- A larger frozen B could reveal a lower mean, but all five current replicates are above 0.30 and the observed mean is far above it.

Accordingly, the defensible status is: **VERIFIED frozen-gate failure; INFERRED generic pooled-margin contribution; UNKNOWN decomposition and counterfactual ≤0.30 performance.** The existing report’s statement that C_S “correctly refuses to credit this as a learned minimal subspace” is valid as a verdict statement, but its stronger generic-direction mechanism should remain explicitly inferential rather than proved.
