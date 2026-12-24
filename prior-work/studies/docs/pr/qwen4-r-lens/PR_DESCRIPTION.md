## Does the effect of an occupation–pronoun association move outside R-space with depth?

**The planned crossover failed.** On Qwen4-35B-A3B, removing the outside component reduced the she–he gap more at layer 22. The layer-30 difference was uncertain. Matching the edit magnitudes removed the clear layer-22 difference. Rank 512 gave the predicted signs in a sensitivity analysis and needs independent controls.

This extends [Hareem’s Experiment 1](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/3) to a four-branch model and a different intervention site. The shuffled-label checks in [Experiment 6](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/4) help explain why a large effect alone cannot establish specificity.

| Primary rank 256 | Inside minus outside reduction, nats | Simultaneous 95% interval | Prediction |
|---|---:|---:|---|
| Layer 22 | −0.02794 | [−0.04759, −0.00926] | Positive |
| Layer 30 | −0.00586 | [−0.01277, +0.00118] | Negative |

[Estimates and intervals](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/contrasts.csv) · [Full report](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/RESULTS.md) · [Independent audit](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/AUDIT.md)

The four-chip study finished on 13 December 2026. The PR includes the frozen protocol, runner, independent CPU analysis, 534,670 numeric observations, five figures, seven tables and tracking tools. The [reproduction guide](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/README.md) starts with the [verified archive](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/archives/qwen4-measurements.tar.gz). Reviewers can check every table without TPU or W&B access.

### Reading the discussion

Each numbered comment covers one question. The links below go directly to the corresponding evidence.

| Comment | Question |
|---|---|
| 01 | [Which prediction follows from Experiment 1?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/PLAN.md) |
| 02 | [Where does the edit act?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/METHODOLOGY.md) |
| 03 | [What did the frozen run cover?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/protocol.json) |
| 04 | [What did the independent audit reproduce?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/AUDIT.md) |
| 05 | [Did the two primary layers cross over?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/contrasts.csv) |
| 06 | [Do random directions, shuffled labels or edit size explain it?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/controls.csv) |
| 07 | [How much do rank and prompt selection matter?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/sensitivity.png) |
| 08 | [Does the result transfer to other tasks?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/transfer.csv) |
| 09 | [What else changed, and how do the three studies compare?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/collateral.csv) |
| 10 | [What conclusions survive the controls?](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/RESULTS.md) |

**Review focus.** Please check the interpretation of the pre-injection intervention, the paired uncertainty estimates and the strength of the rank-512 follow-up case. The [run index](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/tracking/RUNS.md) separates eight Qwen4 runs from fifteen historical imports.
