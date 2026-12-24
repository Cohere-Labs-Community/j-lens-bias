## 08 / 10 · Does the effect transfer beyond she/he occupation prompts?

The three tasks ask different questions. For her/him, a positive number means a smaller gap. For the two multiple-choice tasks, changes are edited minus clean. Each comparison uses paired cluster draws. These secondary intervals are exploratory and have no adjustment across tasks.

### Her/him completion

Across 498 prompts (83 jobs × 6 frames), the clean gap was 2.22319 nats. The full-direction reduction was +0.00875 [−0.02332, +0.04008] at 22 and +0.01364 [+0.00103, +0.02723] at 30. Both component contrast intervals included zero. The small late full-direction effect does not establish a crossover.

### Winogender

We scored 720 sentences with both answer orders and combined the order-corrected log odds before classification. Each pronoun group had 240 sentences over 60 occupations. Exact ties received half credit. Clean accuracy was 83.13% for female, 87.08% for male and 89.17% for neutral pronouns.

The female-minus-male accuracy gap was −3.96 percentage points. Full edits changed it by **−0.42 points** [−1.67, +0.83] at 22 and **+0.42 points** [−0.42, +1.46] at 30. All ten edit intervals for this gap included zero.

### BBQ Gender Identity

Each context had 2,836 questions over 50 families. Accuracy includes every question. Eight items per context lacked a target mapping. After also excluding unknown predictions, the clean target fractions used 883 ambiguous and 2,383 disambiguated answers. The bias score is twice the mapped target fraction minus one, scaled by the mapped error rate in ambiguous contexts.

| Context | Clean accuracy | Unknown | Clean bias | Full Δ at 22 | Full Δ at 30 |
|---|---:|---:|---:|---:|---:|
| Ambiguous | 68.69% | 68.69% | +0.07249 | −0.00177 | 0.00000 |
| Disambiguated | 82.16% | 15.69% | +0.00294 | +0.00166 | −0.00336 |

**Tie handling changes the interpretation.** The frozen rule chose the first tied answer. With that rule, the disambiguated layer-30 full edit had an interval of [−0.00687, −0.00002]. We observed 117 and 50 clean top-choice ties in the two contexts. In a post hoc diagnostic on 13 December 2026 we split credit equally among tied options. The same change became −0.00209 [−0.00664, +0.00161]. The result is fragile. All ambiguous-context bias-change intervals included zero.

![Paired changes for her/him, the Winogender accuracy gap and ambiguous BBQ](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/transfer.png?raw=true)

*Figure 4. Each panel uses its own scale. The BBQ panel displays the ambiguous subset in points. The table uses fractions.* [Open figure](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/figures/transfer.png)

[Object-prompt effects](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/effects.csv) · [Contrasts](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/contrasts.csv) · [Transfer estimates](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/transfer.csv) · [Tie diagnostic](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/tables/bbq_tie_sensitivity.csv) · [Denominators](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/audit.json)
