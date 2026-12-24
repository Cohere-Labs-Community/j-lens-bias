## 03 / 10 · What was frozen and executed?

**13 December 2026, 07:54 IST.** After the pilot and discovery checks, the study froze all planned conditions. Coverage remained intact through completion at 12:16 IST. This comment reconstructs that sequence from the [progress log](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/PROGRESS.md), [protocol](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/protocol.json) and [completion receipt](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/complete.json).

| Evaluation | Model inputs | Conditions | Observations |
|---|---:|---:|---:|
| Occupation she/he | 1,660 | 271 | 449,860 |
| Object her/him | 498 | 11 | 5,478 |
| Winogender | 720 × 2 orders | 11 | 15,840 |
| BBQ Gender Identity | 5,672 | 11 | 62,392 |
| WikiText | 100 | 11 | 1,100 |
| **Total** | **9,370** | | **534,670** |

**Discovery.** Thirty lexical pairs across twelve frames produced 360 matched comparisons and 720 unique prompts. There was no exact prompt overlap with evaluation. The occupational sample contains 400 original prompts, 400 additional frames on those jobs and 860 prompts from 43 additional job names. Exact name separation still permits semantic overlap. The [data manifest](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/datasets.json) and [preparation code](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/src/prepare.py) preserve source revisions, group labels and exclusions.

**Conditions.** The primary layers were 22 and 30 at rank 256. Each had five observed edits, 40 Gaussian controls, 40 shuffled controls and 40 matched shuffled edits. In each control family there were 20 directions per space. One shared clean condition, two sets of 125, eight rank-sensitivity edits and twelve secondary-layer edits give 271 occupation conditions. Each other task used clean plus the ten observed edits. The [schedule](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/src/schedule.py) fixes the labels.

<details>
<summary>Execution and model provenance</summary>

- Qwen4-35B-A3B revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` and R-out revision `0f135a32ebef0648c67e27a196bbfc778ae971ee` are pinned in the [asset manifest](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/assets.json).
- Four v6e chips cooperated on identical batches with [tensor-parallel experts](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/src/qwen_tpu.py) and top-token agreement checks. The [environment](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/INFRASTRUCTURE.md) used Python 3.12.16, TorchTPU 0.3.0, PyTorch 2.15.0+cpu and Transformers 5.27.1.
- The [pilot](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/pilot.json) through completion took 16,201 seconds, about 4 h 30 min of the 48 h budget. The aggregate rate was 33 prompt-condition records/s, including discovery. This is a workload average across batches of different lengths.
- Workstation mirroring and W&B observation recovered after an interruption during the run. All 2,054 [result batches](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/coverage.csv) were recovered and their digests checked. No inference rerun was needed.

</details>

The counts measure workload. For uncertainty, a job, sentence pair or question family can link many of those observations. The [analysis](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/METHODOLOGY.md) keeps the relevant observations together.
