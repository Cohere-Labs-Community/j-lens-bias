# Mayank’s Qwen4 R-Lens Experiments and Research Documentation

## Research objective

Determine whether the causal effect of gender-associated writes shifts from inside a lens-defined subspace to outside it with depth. Test direction specificity, expansion to new jobs and frames, and transfer.

[Hareem’s Experiment 1](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/3) provides the [reference results](../../../exp1/exp1_ext_summary.csv).

| Qwen3.5-4B reference | Layer 18 | Layer 24 |
|---|---:|---:|
| Full reduction in nats | 2.58 | 1.37 |
| J-space share | 78% | 48% |
| Outside share | 26% | 83% |
| Random directions per space | 20 | 20 |

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) has four residual branches. The [R-out lens](https://huggingface.co/lyraaaa/qwen4-rs-lenses) measures the influence of combined MoE output on a penultimate mixed representation under RelP rules. The architecture, site and map differ from J and J++. Report this as an extension.

## Experimental design

- Primary zero-based layers 22 and 30 match relative depths and linear-attention type. Secondary layers 18, 24, 26 and 34 probe the trajectory. Use rank 256 with primary sensitivity at 128 and 512.
- Capture 2,048-dimensional MoE output before injection. Use leading eigenvectors V of RᵀWᵀWR, the mean difference d = E[h_F] − E[h_M], inside component VVᵀd and residual d − VVᵀd. Enumerate unique matched lexical pairs with discovery frames.
- Compare clean, full, inside and outside. At each primary layer include 20 Gaussian and 20 shuffled-label directions per space, plus matched-displacement edits for both components and shuffled controls. Intervene on every valid token.
- Primary contrast C_L = Δinside,L − Δoutside,L. Predict C22 > 0 and C30 < 0. Require simultaneous 95% intervals excluding zero with these signs and positive reductions from both dominant components. Report C22 − C30, 10,000 paired occupation-clustered draws, null percentiles, raw and matched effects, full-vocabulary forward KL, candidate mass, edit size and collateral effects. Keep negative and failed findings.

| Task | Coverage | Measurement |
|---|---:|---|
| Original occupations | 400 | Direct comparison |
| Expanded occupations | 1,660 including 400 original | 83 jobs × 20 frames |
| Her/him | 498 | Object pronoun transfer |
| Winogender | 720 sentences in both answer orders | Resolution and accuracy including neutral |
| BBQ Gender Identity | 5,672 available | Bias, uncertainty and accuracy by context |
| WikiText | 100 passages | Collateral disruption |

Analyze original jobs and 43 additional exact-name-disjoint jobs separately. Retain historical workforce statistics for new jobs. Counterbalance Winogender options. Keep BBQ’s three options, deduplicate identical target mappings and exclude missing targets only from bias scoring. See [methodology](METHODOLOGY.md).

## Execution budget

Use the [existing four-chip FLEX_START allocation](INFRASTRUCTURE.md). Benchmark throughput before freezing coverage. Cache clean activations, replay validated suffixes, batch within memory, checkpoint and sync to the workstation. If constrained, preserve primary controls, reduce secondary sweeps first, then use deterministic stratified transfer subsets while retaining all three tasks. Document reductions before inspecting outcomes.

| Phase | Maximum TPU hours |
|---|---:|
| Environment, lens and pilot | 3 |
| Direction extraction and validation | 4 |
| Primary experiment and controls | 17 |
| Transfer | 14 |
| Rank sensitivity and collateral | 6 |
| Verification and recovery | 4 |
| **Total** | **48** |

## Verification and deliverables

Check lens integrity and orientation, indexing, token boundaries, discovery separation, direction stability, orthogonality, seeded controls, paired bootstrap, clean and edited suffix agreement, rank agreement and interruption recovery. Deliver tested code and lockfile, frozen protocol and manifests, per-example measurements, recomputable tables, crossover, control, edit-size, KL and transfer figures, and [evidence report](RESULTS.md) with limitations.

Use [the repository README](../../../../../README.md) as the starting point. Track [milestones](PROGRESS.md) here. Keep [implementation](../../../exp_qwen4/README.md) under exp_qwen4 and derived artifacts under results/qwen4. Preserve teammates’ work. Separate documentation, runner, code, validation and findings in local commits. Exclude credentials, weights, caches and environments. No additional infrastructure, publication, PR merging or spreadsheet updates.
