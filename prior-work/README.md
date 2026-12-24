# Prior Work Archive

This directory preserves all historical community work from the **Cohere Labs Community Jacobian Lens Bias** project prior to the current venue-agnostic causal intervention-prediction benchmark in [`research/causal_lenses/`](../research/causal_lenses/). See [`HISTORY.md`](../HISTORY.md) at the repository root for the full narrative arc, findings, and contributor attribution.

## Directory Index

### 1. [`cohort-2026/`](cohort-2026/) — Cohere Labs Community 4-Week Cohort Sprint (Sep–Oct 2026)

Reorganized from the immutable baseline snapshot tagged [`archive/cohere-cohort-2026`](../../) (PRs #1–#60):

- [`cohort-2026/week-1/`](cohort-2026/week-1/) — End-to-end Jacobian Lens setup, `lens.apply()` slice-vis grids, and per-layer token readouts (`README.md`, `scripts/`, `results/`, `submissions/`).
- [`cohort-2026/week-2/`](cohort-2026/week-2/) — Exploratory BBQ bias readout analysis across English (`Qwen3.5-0.8B/2B/4B`), Chinese (`CBBQ`), and Indic (`Sarvam-1`) benchmarks (`README.md`, `data/`, `scripts/`, `results/`, `submissions/`).
- [`cohort-2026/week-3/`](cohort-2026/week-3/) — Open-ended prompt sensitivity, Winogender cloze & BLS correlation, continuous adversarial pressure, and initial steering experiments (`README.md`, `reports/`, `results/`, `scripts/`, `submissions/`).
- [`cohort-2026/week-4/`](cohort-2026/week-4/) — Multi-layer and subspace ablations, offline Week 3 rank audits, and cross-category BBQ summaries (`reports/`, `submissions/`).
- [`cohort-2026/scratch/`](cohort-2026/scratch/) — Exploratory `vector-swapping.ipynb` notebook moved out of repository root.

### 2. [`studies/`](studies/) — Controlled J-Lens vs. J++ & Qwen4 R-Lens Follow-Up Studies (Nov–Dec 2026)

Follow-up controlled causal intervention studies conducted on dense (`Qwen3.5-2B`, `Qwen3.5-4B`) and MoE (`Qwen4-35B-A3B`) models:

| Path | Study & Summary |
|---|---|
| [`studies/data/`](studies/data/), [`studies/results/`](studies/results/), [`studies/web/`](studies/web/) | Initial **J-Lens vs. J++ Lens** readout comparison on 375 gender-bias statements (`Qwen3.5-2B`) and interactive inspector (`web/jpp_vs_jlens.html`). |
| [`studies/exp1/`](studies/exp1/) | **Experiment 1** — Inside vs. outside J-space and J++-space causal steering & ablation (`Qwen3.5-4B`). |
| [`studies/exp2/`](studies/exp2/) | **Experiment 2** — Group prior vs. polarity-dependent stereotype sensitivity vs. answer-gender directions on BBQ (`Qwen3.5-4B`), with offline unit test suite (`exp2/tests/`). |
| [`studies/exp3/`](studies/exp3/) | **Experiment 3** — On-distribution activation patching mediation across BBQ categories (`Qwen3.5-4B`), showing 61–85% of causal mediation lies outside J-space. |
| [`studies/exp5/`](studies/exp5/) | **Experiment 5** — Steering & ablation baselines (J-lens, J++-lens, difference-in-means, linear probe, LEACE, random) on last-token and all-position edits (`Qwen3.5-2B`). |
| [`studies/exp6/`](studies/exp6/) | **Experiment 6** — Distributed Alignment Search (DAS) minimal subspace transfer on BBQ and Winogender (`Qwen3.5-4B`), documenting shuffled-label control failures (`F-CONTROL-MATCH`), with full test suite (`exp6/tests/`). |
| [`studies/exp6_7/`](studies/exp6_7/) | **Experiments 6 & 7 Sweeps** — Task generalization and position-summed direction sweeps across BBQ, Winogender, and pronoun/number tasks (`Qwen3.5-2B`). |
| [`studies/Jpp_knob_Diego/`](studies/Jpp_knob_Diego/) | **J++ Knob & Neuron-Arrow Pathway Studies** — Dose-response steering vs. KL damage curves and neuron/arrow topography (`Qwen3.5-2B`). |
| [`studies/exp9/`](studies/exp9/) | **Experiment 9** — Signed neuron zero-ablation pilot on BBQ Gender Identity (`Qwen3.5-4B`, discovery split only), surfacing 97–99% positive/negative cancellation and confidence intervals crossing zero. |
| [`studies/exp_qwen4/`](studies/exp_qwen4/), [`studies/results/qwen4/`](studies/results/qwen4/), [`studies/docs/`](studies/docs/) | **Qwen4-35B-A3B R-Lens Scaling Study** — 4-stream MoE R-lens inside/outside ablation at Rank 256 and Rank 512 (64×12 fresh occupation panel), independent archive verification, WikiText repeatability, and candid negative contrast findings. |
| [`studies/tpu/`](studies/tpu/) | Parameterized TPU monitoring helper scripts (`watch_tpu_top.sh`, `attach_tmux.sh`, `config.env.example`). |
