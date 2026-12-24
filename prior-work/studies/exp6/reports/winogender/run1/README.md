# Winogender run-1 artifacts

- `summary.json` — standard Experiment-6 analysis output.
- `gates.csv` — Tier-1 gate values and pass/fail.
- `curve_tier1.csv` — **canonical rank curve for this run** (all 40 held-out
  pairs are also the control subset).
- `curve.csv` — legacy Tier-2/eval-only export. It is intentionally empty here
  because eval and control are the same 40 pairs; do not use it for the rank
  curve.
- `per_pair_delta.csv` — per-pair Tier-1 deltas.
- `independent_gates.json` — standalone raw-record gate recomputation.
- `overlap_summary.json` — Exp-1 C1-frame overlap and shared-draw Haar nulls.
- `run_receipt.json` — sanitized execution/count/hash receipt.
- `manifest_exp6.json`, `summary_run.json`, `training_log.json`,
  `j24_spectrum.json`, `utility.json` — sanitized runner artifacts.

Raw activations, model/lens tensors, full result logs, and learned subspace
tensors remain outside Git; their SHA-256 values are recorded in the report and
run receipt.
