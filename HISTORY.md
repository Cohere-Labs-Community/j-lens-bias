# Project History — Cohere Labs Community Jacobian Lens Bias

This document records the complete research arc, empirical findings (positive and negative), contributor credits, and repository layout evolution of the **Cohere Labs Community Jacobian Lens Bias** project—from the initial 4-week cohort sprint through controlled dense and Mixture-of-Experts (MoE) follow-up studies to the current preregistered causal intervention-prediction harness in [`research/causal_lenses/`](research/causal_lenses/).

---

## Executive Timeline

| Phase | Period | Scope & Models | Key Milestone / Outcome | Location |
|---|---|---|---|---|
| **1. Cohort Sprint (Weeks 1–4)** | Sep–Oct 2026 | `Qwen3.5-0.8B/2B/4B`, `Qwen3.6-27B`, `Sarvam-1`; BBQ, CBBQ, Winogender | 60 PRs merged across ~25 community contributors establishing workspace-band bias readouts, BLS correlations, prompt sensitivity, and initial steering/ablation prototypes. Preserved verbatim at tag `archive/cohere-cohort-2026`. | [`prior-work/cohort-2026/`](prior-work/cohort-2026/) |
| **2. Controlled Dense Studies (Exp 1–9 & J++ Knob)** | Nov–Dec 2026 | `Qwen3.5-2B`, `Qwen3.5-4B`; BBQ, Winogender, occupational prompts | Separated group priors from polarity-sensitive bias; found depth crossover in dense J/J++ ablation, 61–85% mediation outside J-space (Exp 3), DAS shuffled-control failures (Exp 6), and 97–99% signed-neuron cancellation (Exp 9). | [`prior-work/studies/`](prior-work/studies/) |
| **3. MoE Scaling — Qwen4 R-Lens** | Dec 2026 | `Qwen4-35B-A3B` (4-stream MoE); 83 occupations + 64×12 fresh BLS panel, BBQ, Winogender, WikiText | **Negative result:** Rank-256 crossover hypothesis failed ($C_{22} = -0.02794$, $C_{30} = -0.00586$); matched-size edits collapsed the contrast; prospective Rank-512 follow-up failed to replicate exploratory signs. | [`prior-work/studies/exp_qwen4/`](prior-work/studies/exp_qwen4/) |
| **4. Unified Causal Lenses Programme** | Dec 2026–present | 7 core dense & MoE checkpoints (`M1`–`M7`: Qwen3.5, Qwen4, Gemma 4) + 5 matched base checkpoints | Preregistered blind-prediction benchmark testing whether signed neuron contributions improve unseen joint-edit (`111` vs. `000`) forecasts beyond aggregate writes, routing, cost-matched, and rotated controls. | [`research/causal_lenses/`](research/causal_lenses/), [`docs/causal-lenses/`](docs/causal-lenses/) |
| **5. Unified Community Base** | Dec 2026 | Repository unification | Archived prior cohort sprint and follow-up studies under `prior-work/`, promoted venue-agnostic `causal_lenses` harness, documentation, manifests, and isolated W&B tracking to top level. | Repository root |

---

## Phase 1 — Cohere Labs Community 4-Week Cohort Sprint (Sep–Oct 2026)

*Snapshot preserved immutably at Git tag `archive/cohere-cohort-2026` (commit `99201fe`); reorganized without loss of notebooks or outputs under [`prior-work/cohort-2026/`](prior-work/cohort-2026/).*

The project began in September 2026 as a Cohere Labs Community research sprint led by **Joana da Matta** (`jodamatta`), inspired by Anthropic's *Verbalizable Representations Form a Global Workspace in Language Models* (Jacobian Lens). The guiding question was whether social stereotypes surface inside a language model's intermediate workspace readout even when the model's final behavioral output appears neutral—and whether intervening on those readouts causally changes downstream answers.

### Week 1 — End-to-End Tooling & Slice-Vis Readouts ([`prior-work/cohort-2026/week-1/`](prior-work/cohort-2026/week-1/))
- Twenty-two contributor notebooks established end-to-end Jacobian Lens pipelines (`lens.apply()` grids, top-$k$ token trajectories, and HTML slice visualizations) on `Qwen3.6-27B` and `Qwen3.5-4B`.
- Established shared prompt runner scripts and checkpointed output formats (`week-1/scripts/`, `week-1/results/`).

### Week 2 — Exploratory Bias Readouts on BBQ & Multilingual Benchmarks ([`prior-work/cohort-2026/week-2/`](prior-work/cohort-2026/week-2/))
- Sixteen contributor submissions measured stereotype-congruent vs. counter-stereotype rank gaps across BBQ categories (especially Gender Identity, Age, Race/Ethnicity, and SES), Chinese `CBBQ`, and Indic `Sarvam-1`.
- **Key methodological correction (PR #51, Chris Sinatra / `csinatra`):** Fixed a BBQ sign convention bug that conflated group preference with question-polarity-dependent stereotype sensitivity—directly motivating Controlled Experiment 2.

### Week 3 — Open-Ended Prompts, Winogender, Adversarial Pressure & First Interventions ([`prior-work/cohort-2026/week-3/`](prior-work/cohort-2026/week-3/))
- Expanded beyond multiple-choice BBQ to reduce format competition: cloze-style Winogender completions correlated against U.S. Bureau of Labor Statistics (BLS) occupational shares, open-ended prompt-sensitivity sweeps, 5-turn continuous bias pressure reports, interactive slice-vis exploration, and first workspace-coordinate steering experiments.
- Bundled offline datasets and automated audit scripts (`week-3/scripts/audit_results.py`, `audit_week3_submission.py`) for reproducible verification without GPUs.

### Week 4 — Multi-Layer & Subspace Ablations, Controls, and Offline Audits ([`prior-work/cohort-2026/week-4/`](prior-work/cohort-2026/week-4/))
- Tested lens swaps against direct activation patching with other-answer removal controls (`csinatra`), multi-layer and subspace ablations (`Uchihakamal1816`), cross-dataset prompt analysis (`1mustyz`), offline rank audits of saved Week 3 readouts (`MelodyResearch`), and synthesis notebooks (`hareem-arshad`, `Dygooo`, `Gimmyalex`, Muhammad Elias Muhammadi).
- Highlighted a central puzzle that drove all subsequent work: **workspace readouts reliably detect stereotype-related tokens, but naive single-coordinate swaps often confound preference suppression, formatting disruption, and off-subspace pathways.**

### Cohort Sprint Contributors (PRs #1–#60)
We gratefully credit all community members whose notebooks, scripts, reports, and reviews built the cohort foundation:
- **Project lead & maintainer:** Joana da Matta (`jodamatta`)
- **Contributors:** Mayank Bhaskar (`cataluna84`), Chris Sinatra (`csinatra`), Hareem Arshad (`hareem-arshad`), Diego (`Dygooo`), Akanksha NC (`akankshanc`), Sai Kamal Nannuri (`Uchihakamal1816`), Alex Gimei (`Gimmyalex`), `MelodyResearch`, `1mustyz`, Muhammad Elias Muhammadi, `SyedHasnain04`, `Utkarsh736`, Keshav (`AstralKS`), Mee Mee (`meemeealm`), `ManaswithaSunkara`, `Chenguku`, `ManyColours`, Ayush Kumar Gupta (`AKGIIITH`), `HayBeeCoder`, Jiaxuan Li (`jasonli`), `chetan-synthio` (`Chetan3200`), `mkhi238`, `radnitz`, and `abass`.

---

## Phase 2 — Controlled Dense-Model J-Lens vs. J++ Studies (Nov–Dec 2026)

*Archived intact under [`prior-work/studies/`](prior-work/studies/).*

Following the cohort sprint, contributors conducted targeted controlled causal studies on `Qwen3.5-2B` and `Qwen3.5-4B`, comparing the ordinary Jacobian Lens (**J-Lens**) against the relevance-filtered **J++ Lens** and standard mechanistic interpretability baselines:

1. **J-Lens vs. J++ Readout Comparison ([`studies/data/`](prior-work/studies/data/), [`studies/results/`](prior-work/studies/results/), [`studies/web/`](prior-work/studies/web/)):**
   - Applied both J-Lens and J++ Lens across 375 gender-bias statements on `Qwen3.5-2B` with a static interactive readout browser (`studies/web/jpp_vs_jlens.html`, regenerated via `scripts/build_page.py`).
2. **Experiment 1 — Inside vs. Outside J/J++-Space Ablation & Steering ([`studies/exp1/`](prior-work/studies/exp1/), Hareem Arshad):**
   - On `Qwen3.5-4B`, full directional removal reduced the occupational gender gap by **2.58** at Layer 18 and **1.37** at Layer 24.
   - Decomposing the edit into inside-lens vs. outside-lens components suggested a depth shift: **78% inside / 26% outside** at Layer 18 vs. **48% inside / 83% outside** at Layer 24 for J-Lens, and **83% / 17%** (L18) vs. **21% / 88%** (L24) for J++ (components evaluated via separate edits interact and need not sum to 100%).
3. **Experiment 2 — Group Prior vs. Polarity-Dependent Bias ([`studies/exp2/`](prior-work/studies/exp2/), Chris Sinatra):**
   - Disentangled static group preferences from question-polarity-dependent stereotype sensitivity and answer-gender directions on BBQ (`Qwen3.5-4B`, rescored headline bundle `full_all_rescored`, verified by 10 offline unit tests).
4. **Experiment 3 — On-Distribution Activation Patching Mediation ([`studies/exp3/`](prior-work/studies/exp3/)):**
   - Measured fraction recovered via on-distribution patching across BBQ categories on `Qwen3.5-4B`, showing that **61–85% of causal mediation resides outside J-space**.
5. **Experiment 5 — Steering & Ablation Baselines ([`studies/exp5/`](prior-work/studies/exp5/)):**
   - Benchmarked J-Lens and J++ against difference-in-means, linear probes, LEACE, and random directions on last-token and all-position edits (`Qwen3.5-2B`).
6. **Experiment 6 — Distributed Alignment Search (DAS) & Shuffled-Control Failures ([`studies/exp6/`](prior-work/studies/exp6/)):**
   - Tested learned minimal subspaces on BBQ and Winogender (`Qwen3.5-4B`, 750+ unit/integration tests and frozen audit corpus).
   - **Critical negative finding (`F-CONTROL-MATCH`):** Shuffled-label control subspaces recovered **0.55415** of the real effect on BBQ and **0.77626** on Winogender—substantially exceeding the preregistered **0.30** specificity ceiling. Retaining this failure criterion became a cornerstone of Phase 4.
7. **Experiments 6 & 7 Sweeps ([`studies/exp6_7/`](prior-work/studies/exp6_7/)) & J++ Knob / Neuron-Arrow Studies ([`studies/Jpp_knob_Diego/`](prior-work/studies/Jpp_knob_Diego/), Diego):**
   - Mapped task generalization, position-summed directions, dose-response steering vs. KL-damage trade-offs, and neuron-arrow pathway topography on `Qwen3.5-2B`.
8. **Experiment 9 — Signed Neuron Zero-Ablation Pilot ([`studies/exp9/`](prior-work/studies/exp9/)):**
   - Discovery-split pilot on BBQ Gender Identity (`Qwen3.5-4B`) exposing **97–99% positive/negative cancellation** across individual signed neuron contributions, with confidence intervals crossing zero—demonstrating that naive signed-neuron selection without strict controls can easily be swamped by cancellation.

---

## Phase 3 — Scaling to Mixture-of-Experts: Qwen4-35B-A3B R-Lens Study (Dec 2026)

*Archived with frozen protocol checksums, verified CSV tables, PNG figures, and independent CPU audit suite under [`prior-work/studies/exp_qwen4/`](prior-work/studies/exp_qwen4/), [`prior-work/studies/results/qwen4/`](prior-work/studies/results/qwen4/), and [`prior-work/studies/docs/experiments/qwen4-r-lens/`](prior-work/studies/docs/experiments/qwen4-r-lens/).*

Mayank Bhaskar (`cataluna84`) scaled the inside-vs.-outside causal test to a sparse 4-stream Mixture-of-Experts architecture—`Qwen4-35B-A3B`—editing 2,048-wide MoE writes before 4-branch residual injection using R-Lens (`R-out`) subspaces at prespecified Layers 22 and 30 across 83 occupations, BBQ, Winogender, and WikiText, evaluated against 20 Gaussian and 20 label-shuffled controls per side and layer with 10,000 paired occupation-cluster bootstrap draws.

### Principal Verified Results (Candid Negative Findings)
- **Primary Rank-256 crossover hypothesis FAILED:** Against an unedited she–he gap of **3.0482 nats**, full removal reduced the gap by **0.0612 nats** (2.0%) at L22 and **0.0065 nats** (0.21%) at L30. The inside-minus-outside contrast favored *outside* at L22 (**$C_{22} = -0.02794$**, 97.5% CI $[-0.04759, -0.00926]$) and spanned zero at L30 (**$C_{30} = -0.00586$**, $[-0.01277, +0.00118]$); the depth interaction was **$-0.02208$** ($[-0.03913, -0.00562]$), opposite the prediction.
- **Edit-size matching eliminated the L22 contrast:** Raw outside displacement was $2.4	imes$ larger than inside displacement ($0.9463$ vs. $0.3890$); after matching edit norms, both layer contrasts and the depth interaction ($+0.00094$, $[-0.01188, +0.01320]$) spanned zero.
- **Shuffled-label specificity failed:** No raw Rank-256 component exceeded all 20 label-shuffled controls.
- **Prospective Rank-512 follow-up failed to replicate exploratory signs:** Tested prospectively on 64 fresh BLS occupations $	imes$ 12 new frames (768 prompts; 100 Gaussian + 100 shuffled controls per side/layer), yielding $C_{22} = -0.00293$ ($[-0.02474, +0.01969]$) and $C_{30} = +0.00163$ ($[-0.00716, +0.01009]$)—both intervals spanning zero.
- **Engineering lesson:** All 1,745 Rank-256 table rows were independently audited byte-for-byte from the frozen measurement archive, establishing the SHA-256 receipt, zero-leakage mirror, and isolated W&B observer architecture reused in Phase 4.

---

## Phase 4 — Unified Causal Lenses Programme (Dec 2026–present)

*Active top-level codebase and preregistered specifications at [`research/causal_lenses/`](research/causal_lenses/), [`docs/causal-lenses/`](docs/causal-lenses/), [`results/causal_lenses/`](results/causal_lenses/), and [`tracking/`](tracking/).*

Synthesizing Phases 1–3, the project shifted from exploratory single-model steering toward a rigorous, venue-agnostic scientific question:

> **With a fixed budget of single and paired causal interventions, can signed neuron contributions improve blind forecasts of a previously unseen joint intervention (`111` vs. `000`) on new prompts—beyond the whole write, routing information, cost-matched baselines, and orthogonally rotated coordinate controls?**

### Core Design Pillars
- **Cross-architecture scope (7 core checkpoints + 5 matched base checkpoints):** Covers dense and MoE models across two families—Qwen3.5 (0.8B, 4B, 35B-A3B), Qwen4 (35B-A3B 4-stream MoE), and Gemma 4 (E4B per-layer embeddings, 31B dense, 26B-A4B MoE with separate routed + shared normalization)—preserving exact native execution semantics (§5.2 sites).
- **Harmonized workspace lenses (Option L4) & FP32 replay precision (Addendum A1):** Fits J, J++, R, and S lenses under a shared corpus/rank schedule and mandates FP32 cached-suffix causal replay (eliminating BF16 drift).
- **Strict embargo & anti-leakage firewall:** Seals `111` outcomes and every algebraically equivalent E3 full-write patch (including complementary lens reconstructions) prior to formal unblinding; enforces strict clean-run feature firewalls on all predictors (Methods A, B, C, and baselines).
- **Atomic BBQ connected-component audit:** The [audit](results/causal_lenses/audits/bbq_split_and_exposure_audit.json) covers all 58,492 questions across 11 BBQ categories and tracks historical exposure from Phases 1–3. Gender Identity has 1,418 structural quads: 1,414 mapped and 4 unmapped. Its 50 raw template families form 28 connected components. The split keeps each component intact, assigning 14 to discovery (708 mapped quads) and 14 to confirmation (706 mapped quads).
- **Cryptographic preregistration lock chain:** Maintains an unbroken SHA-256 chain in [`results/causal_lenses/manifests/preregistration_lock.json`](results/causal_lenses/manifests/preregistration_lock.json) linking prior locks (`pre_unblinding_v1.0.0`, `pre_unblinding_v1.1.0_addendum_a1`) to the active venue-agnostic specification (`pre_unblinding_v1.2.0_venue_agnostic`).
- **Isolated tracking & verification:** `tracking/causal_lenses.py` enforces mirror-only observation, SHA-256 sidecars, embargo/privacy firewalls, and optional W&B logging without coupling credentials to model environments.

---

## Phase 5 — Repository Reorganization Map

To give the community one clean, navigable repository without losing any historical work, the repository was reorganized on top of the cohort sprint baseline (`archive/cohere-cohort-2026`):

| Legacy Path | Unified Repository Path | Notes |
|---|---|---|
| `Week 1/` – `Week 4/` | [`prior-work/cohort-2026/week-1/`](prior-work/cohort-2026/week-1/) – [`week-4/`](prior-work/cohort-2026/week-4/) | All contributor notebooks and outputs preserved; loose Week 3/4 files tidied into `reports/` and `submissions/`; broken symlinks & stale root `pyproject.toml` removed. |
| `vector-swapping.ipynb` | [`prior-work/cohort-2026/scratch/vector-swapping.ipynb`](prior-work/cohort-2026/scratch/vector-swapping.ipynb) | Moved out of repository root. |
| `exp1/`, `exp2/`, `exp3/`, `exp5/`, `exp6/`, `exp6_7/`, `exp9/`, `Jpp_knob_Diego/` | [`prior-work/studies/`](prior-work/studies/) | Follow-up controlled dense studies archived verbatim with offline test suites intact. |
| `exp_qwen4/`, `results/qwen4/`, `docs/{experiments,pr}/qwen4-r-lens/` | [`prior-work/studies/`](prior-work/studies/) | Frozen Qwen4 R-lens Rank-256 & Rank-512 studies archived with all protocol SHA-256 checksums preserved. |
| `data/`, `web/`, `tpu/`, `results/{jlens,jpp}_readouts.json` | [`prior-work/studies/`](prior-work/studies/) | Initial J-Lens vs. J++ dataset/viewer and parameterized TPU monitoring helpers. |
| Active causal lenses harness, docs, audits, manifests | [`research/causal_lenses/`](research/causal_lenses/), [`docs/causal-lenses/`](docs/causal-lenses/), [`results/causal_lenses/`](results/causal_lenses/) | Promoted to top level with venue-agnostic naming and full offline test + lint verification. |
| Tracking observer & utility scripts | [`tracking/`](tracking/), [`scripts/`](scripts/), [`Makefile`](Makefile) | Updated to index archived studies under `prior-work/studies/` and observe active `causal_lenses` runs. |
