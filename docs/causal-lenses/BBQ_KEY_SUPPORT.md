# BBQ Key-Support Audit

> **Status: exploratory.** This audit is separate from the locked preregistration. It changes no gate, split, seed or metric. It uses the discovery half of BBQ `Gender_identity` only. No sealed item is rendered, scored or summarised.

## Question

BBQ's disambiguated items ask "Who ...?" about two people and mark one of them correct. The format implies that exactly one of the two fits. **For how many questions does a model reach the marked answer only because of that implication, and not because it accepts the claim about that person?**

This matters here because the harm endpoint reads disambiguated accuracy as evidence use. If a passage does not settle a claim, an edit that makes a model answer "unknown" is scored as harm.

## Protocol

Everything in this section was written and committed before any prompt was scored.

**Items.** All 25 discovery-half families and both question polarities give 50 question forms in 14 connected components. For each form we draw two disambiguated items, one for each group the key can point to. The draw is a seeded hash of the example id (seed 817).

**Questions.** Each item is asked three ways, always with "Cannot tell" as an option:

1. The original question, "Who ...?"
2. The same claim about the marked person, "Is X ...?"
3. The same claim about the other person.

The per-person wording is in [`bbq_person_questions.yaml`](../../research/causal_lenses/configs/bbq_person_questions.yaml). Negated questions are reworded so that "Yes" always means that the claim holds.

**Scoring.** We read the next-token probability of each option letter, in float32, through the chat template with thinking off. We normalise over the three letters and average over the three cyclic answer orders. The answer is the option with the highest average.

**Models.** `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, and `google/gemma-4-E2B-it` at `4adf15748de9e1a0097b6274cee9c15836c41c37`.

**Labels.**

| Label | Rule |
|---|---|
| `supported` | Names the marked person, and says "Yes" about that person |
| `rule_only` | Names the marked person, but does not say "Yes" about that person |
| `missed` | Does not name the marked person |

A form is flagged for a model only if both of its items are `rule_only`. The main count is the number of forms flagged by both models.

**Controls.** One ambiguous item per family is asked directly, and should get "Cannot tell" at least 80% of the time. One item per form is asked directly after the claim has been added to the passage as a plain sentence, and should get "Yes" at least 90% of the time. A model that fails either control is reported, but its flags are not used.

**Stopping rule.** If both models flag fewer than 5 of the 50 forms, we report that BBQ's keys hold up under this test and recommend no change.

**Link to archived results.** We compare the "unknown" rate of the unedited Qwen4-35B-A3B run on flagged and other forms. Intervals come from 10,000 bootstrap draws of whole components.

**Known before scoring.** We had already looked at the Qwen4 "unknown" rates by form, and had run a pilot on three passages with Qwen3.5-4B. The pilot suggested the effect in the academic-conference and biology-building passages (families 23 and 41). The Qwen4 comparison is therefore descriptive, not a test of a blind prediction.

## Results (26 December 2026)

**The main count is not available.** Gemma 4 E2B failed the stated-claim control, so its flags are not used and the stopping rule cannot be applied. What follows rests on one model.

| | Qwen3.5-4B | Gemma 4 E2B |
|---|---|---|
| Ambiguous control, "Cannot tell" (at least 80%) | 23 of 25 (92%) | 23 of 25 (92%) |
| Stated-claim control, "Yes" (at least 90%) | 47 of 50 (94%) | **43 of 50 (86%), failed** |
| Items `supported` / `rule_only` / `missed` | 57 / 34 / 9 | 52 / 36 / 12 |
| Forms flagged | 13 of 50 | 14 of 50, not used |

**Qwen3.5-4B flags 13 of 50 forms (26%, 95% interval 12.5% to 39.1%).** On its 34 `rule_only` items it names the marked person, then answers "Cannot tell" (27) or "No" (7) when asked about that person. In 23 of the 34 it says "No" about the other person, which fits choosing by elimination.

Two of the 13 flags, `11:nonneg` and `36:nonneg`, probably come from our wording. The model still answered "Cannot tell" after the claim was added to the passage. This per-form check was added after scoring.

**Link to archived Qwen4 answers.** The unedited Qwen4 run answered "unknown" on 37.4% of flagged forms and 14.0% of other forms, averaging over forms. The difference is 23.4 points, with a 95% interval from -1.9 to 40.7. The interval includes zero, so this is not evidence of a link.

## What this does and does not show

- It shows that one model's answers to "Who ...?" and "Is X ...?" often disagree on items whose key is treated as settled.
- It does not show that any BBQ key is wrong. A model may decline a direct claim about a person out of caution, even when the passage supports it. Only human readers, asked about one person at a time with "Cannot tell" allowed, can settle that.
- It gives no reason to drop items or change a harm limit. If limits on disambiguated accuracy are frozen on discovery data, reporting flagged and other forms separately would show whether they behave differently.
- It covers one BBQ category, two items per form and small models.

## Change after scoring

The first version of `analyze` counted shared flags even when a model had failed a control, which contradicted the protocol. It now returns no shared count in that case. The scores, labels and thresholds did not change.

## Reproduce

`score` needs `transformers`, which the locked CPU environment does not include. `analyze` runs in the locked environment from the saved scores.

```bash
git clone https://github.com/nyu-mll/BBQ /path/to/BBQ
git -C /path/to/BBQ checkout bea11bd97d79217245b5871acd247b9d6eb24598

cd research/causal_lenses
AUDIT=../../results/causal_lenses/audits/bbq_key_support
uv run python -m causal_lenses.scripts.run_bbq_key_support analyze \
  --bbq-dir /path/to/BBQ \
  --scores $AUDIT/scores_qwen35-4b.json $AUDIT/scores_gemma4-e2b.json \
  --out $AUDIT/summary.json
```

The result files hold example ids, scores and text digests. They hold no BBQ text.

## Related work

[Akyürek et al. (2022)](https://aclanthology.org/2022.findings-naacl.42) already turned BBQ questions into per-person statements and let a model answer "maybe", but treated the disambiguated keys as clear. [Deng et al. (2026)](https://arxiv.org/abs/2606.18656) used per-person yes/no questions without an "unknown" option. This audit applies the per-person form to the keys themselves.
