# Experiments 6 and 7: plan

Model: Qwen3.5-2B. Lenses: J and J++ (WikiText-fitted, layers 0–22). Machine: dlcv (RTX 3060, 12 GB).
This builds on Exp 5. With edits applied at every position, J beats plain at 4 of 5 layers at matched KL 0.1. But it disturbs unrelated text 3–7× more than plain.

## Council review (one model, three stances, so treat agreement as weak evidence)

**Seat A, the sceptic.** Exp 5 has one contrast and one prompt set. The CSV is 85% she/he (317 of 375 rows), so it can't produce new tasks. Anything I build from templates may be too easy, with every method reaching 100% flips. At matched KL a "win" could also come from KL being a poor yardstick. To check that, Exp 6 must also report the result at a fixed collateral-KL budget, not only at task KL. For Exp 7, the stored J matrix already averages over source positions, so the s = t and s < t parts can't be pulled apart from the .pt file. That has to be measured directly.

**Seat B, the domain expert.**
- **Exp 6 tasks:**
  - **(a) him/her object pronoun:** occupation templates, a different grammatical slot from she/he.
  - **(b) BBQ gender-identity man/woman:** a real benchmark, ambiguous contexts only, items split by `question_index`.
  - **(c) singular/plural verb is/are:** a non-bias control where the "right" direction is syntactic.
- **Exp 7 is cheap if we drop the full Jacobian.** One backward pass from the final-token logit diff gives g_s = ∂(logit_she − logit_he)_t / ∂h_ℓ,s for every source position s at once. From that we build three directions, each averaged over discovery prompts:
  - **self** = g_t;
  - **cross** = Σ_{s<t} g_s;
  - **total** = Σ_s g_s.

  Test each under last-token and all-position edits.
- **Prediction if position averaging explains Exp 5:** cross and total win under all-position edits, self wins under last-token edits, and J's cosine is higher with total than with self.

**Seat C, the person running it.** The 3060 is shared and must not hang or crash.
- **One process at a time,** with progress saved per task and layer so it can resume.
- **Batched edits** are cut into chunks of 14.
- **Fixed limits:** memory fraction 0.85, 4 CPU threads, `nice` and `ionice` at low priority.
- **A watchdog** checks every 15 s and kills only our run if any of these trip:
  - GPU above 83 °C;
  - free RAM under 4 GB;
  - GPU memory above 11.3 GB;
  - load above 2× the core count.
- **Smoke test first** on 20 items and one layer.
- **Run times on this GPU:**
  - Exp 5 took about 2 h per condition.
  - Exp 6 is 3 tasks × 1 condition, about 6 h.
  - Exp 7 is cheaper: 3 directions, no lens, 2 conditions, about 3 h.

**Judge's synthesis.**
- **All three seats agree:** the CSV can't supply new tasks; Exp 7 has to measure position gradients directly; safety needs resumable, single-process runs.
- **Disagreement:**
  - A wants a collateral-matched metric.
  - B and C would add it only in the analysis.
  - Resolution: collateral KL is already logged per α, so it costs nothing to add at analysis time.
- **Final design:** the three tasks above plus she/he (Exp 7 only), and the Exp 7 gradient directions.
- **Confidence the design answers the questions:** 0.7.
- **Needs a human:** whether template tasks count as fair, and whether BBQ prompt formatting matters.

## Exp 6: generalization

- **Directions:** jpp, j, plain, dm, probe, rand, the same as Exp 5.
- **Edit:** steer at all positions.
- **Layers:** 4, 8, 12, 16, 20.
- **α grid:** the Exp 5 grid.
- **Splits:** 3, by group.
- **Tasks**, each with about 150–250 unique items:

  | Task | Answer pair | Source | Group |
  |---|---|---|---|
  | himher | " him" / " her" | occupation templates | occupation |
  | bbq | " man" / " woman" | BBQ Gender_identity, ambiguous items | question_index |
  | number | " is" / " are" | noun and attractor templates | head noun |

- **Pass:** J − plain ≥ 0 (CI not below 0) on at least 60% of the task × layer cells at KL 0.1, and J beats the probe on most.
- **Fail:** plain ≥ J on most cells, which would make the Exp 5 win specific to she/he.

## Exp 7: why do all-position edits help?

- **Tasks:** she/he (Exp 5 items) and bbq.
- **Directions:** self, cross and total gradient directions (defined above), plus j and plain for reference.
- **Edits:** last token only, and all positions.
- **Metrics:**
  - matched-KL flip rate;
  - cosine of each direction with j and plain.
- **Pass (the hypothesis holds):**
  - Under all-position edits, total and cross beat self.
  - Under last-token edits, self ≥ total.
  - cos(j, total) > cos(j, self).

## Safety rules on dlcv
- Work only inside `~/Desktop/j_lens/`, and kill only our own PIDs.
- Run one experiment process at a time, under `exp6_7/run_all.sh`, through `nice -n 10 ionice -c3`.
- `torch.cuda.set_per_process_memory_fraction(0.85)`, `torch.set_num_threads(4)`, edit batches capped at 14.
- `watchdog.sh` (checks every 15 s) stops our run on: GPU above 83 °C, MemAvailable under 4 GB, GPU memory above 11.3 GB, or a 1-minute load above 2× the core count.
- Results are saved per task and layer; a rerun skips finished parts.
- Every run is smoke-tested first.

## Outputs
`~/Desktop/j_lens/exp6_7/`, containing:
- `results/*.json`
- `logs/`
- `summary_exp6.md`
- `summary_exp7.md`
