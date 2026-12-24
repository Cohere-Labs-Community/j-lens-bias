## 07 / 10 · The apparent crossover depends on rank and prompt selection

**Exploratory result.** At rank 512, the larger reduction was inside at layer 22 and outside at layer 30. At the prespecified rank of 256 the layer-22 ordering reversed. Changing the number of retained eigenvectors changes both components of the intervention.

| Rank | C22 | C30 | C22 − C30 | 95% interaction interval |
|---|---:|---:|---:|---:|
| 128 | −0.03203 | +0.00477 | −0.03680 | [−0.05389, −0.01976] |
| **256, primary** | −0.02794 | −0.00586 | −0.02208 | [−0.03913, −0.00562] |
| 512 | +0.01461 | −0.00680 | +0.02141 | [+0.00878, +0.03367] |

At rank 512 the simultaneous intervals were [+0.00137, +0.02744] for C22 and [−0.01316, −0.00073] for C30. The dominant reductions were positive at both layers, +0.03694 inside at 22 and +0.00603 outside at 30. These intervals account for the two layers within rank. They do not adjust for inspecting three ranks.

![Inside-minus-outside contrast and interaction for ranks 128, 256 and 512](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/sensitivity.png?raw=true)

*Figure 3. The estimated interaction changes sign as the subspace grows.* [Open figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/sensitivity.png)

### What changed with prompt expansion?

The 1,660 occupation prompts partition into three groups. All contrasts below are signed differences in gap reductions, in nats.

| Population | Prompts | Rank 256 C22 | Rank 256 C30 | Rank 512 C22 | Rank 512 C30 |
|---|---:|---:|---:|---:|---:|
| Original jobs and frames | 400 | −0.06969 | −0.00875 | +0.00375 | −0.01094 |
| New frames on original jobs | 400 | −0.00344 | −0.00594 | +0.03969 | −0.01531 |
| 43 additional jobs, all frames | 860 | −0.01970 | −0.00493 | +0.00730 | −0.00065 |

The rank-256 outside advantage at layer 22 is clearest on the original prompts. For rank 512, only the new frames on the original jobs have both intervals excluding zero in the predicted directions. On additional jobs the layer-30 outside edit actually **increased** the gap by 0.00341 nats. A favorable component ordering alone can obscure that distinction.

The sensitivity ranks had no dedicated shuffled-label or matched-size controls. The subsets also share directions and, in part, occupations. A new test should freeze rank 512, the control set and fresh jobs and frames before observing any outcomes.

[Rank and subset contrasts](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/contrasts.csv) · [Individual reductions](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/effects.csv) · [Condition schedule](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/src/schedule.py)
