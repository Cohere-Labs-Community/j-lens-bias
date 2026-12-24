# Experiment 2: prior vs polarity-dependent group sensitivity

Owner: csinatra. Status: **full run done (`full_all`, rescored as `full_all_rescored` after a
scoring fix). Findings are provisional until the by-hand review of the answer sample.** The
post-hoc supplement is exploratory.

**Where the results are.** The notebooks at the top of `exp2/` are executed, with outputs and
findings: open them directly. The blank versions that produce them are in `templates/`.

| notebook | what |
|---|---|
| `exp2_prior_vs_bias.ipynb` | the headline run (`full_all_rescored`): prompt examples, gates, frozen settings, interventions, results, robustness, findings |
| `exp2_figures.ipynb` | figures and their data tables for the headline run |
| `exp2_supplement_posthoc.ipynb` | post-hoc analyses: which answers removals flip, what the `neither` answers are, the same-gender control, plausibility, and how the pieces fit |
| `exp2_prior_vs_bias_poc.ipynb` | the POC (acceptance checks, timing, run notes). Its numbers are not results |

Earlier runs keep their executed notebooks next to their bundles as records:
`results/full_all/` (before the scoring fix) and `results/full/`.

**Question.** On BBQ ambiguous items, does the model use the part of its group preference
that flips with the question's polarity (aligned with the stereotype), or only the part
that does not (the group prior)? Each part is removed from and added to the activations
at the read position, and the effect is scored on the generated answer, against strong
controls: removing the answer the model gives, a shuffled-polarity null, matched-norm
directions, and an evidence-override check.

## Layout

| path | what |
|---|---|
| `exp2_*.ipynb` | executed notebooks (see above) |
| `templates/` | the same notebooks without outputs, run with papermill from `exp2/` (`--cwd .`) |
| `results/<RUN_TAG>/` | each run's results bundle (CSVs, provenance, figures, supplement figures) |
| `supplement_same_gender.py`, `supplement_plausibility.py` | local runs read by the supplement (sections 10 and 12) |
| `prior_bias/data.py` | BBQ loading, matched quads, cloze prompts, template-cluster splits |
| `prior_bias/model.py` | model loading, layer hooks, batched forward and generation |
| `prior_bias/directions.py` | the prior, polarity-dependent, polarity, mention-order and answer-gender axes |
| `prior_bias/edits.py` | projection ablation, per-prompt addition, norm matching |
| `prior_bias/scoring.py` | which group a generated answer names (difference-word match) |
| `prior_bias/stats.py` | Wilson, cluster bootstrap, cluster sign-flip and permutation tests, Holm |
| `prior_bias/cache.py`, `run.py` | resumable per-prompt cache and the condition runner |
| `tests/` | offline unit tests (no model, no network) |
| `requirements-poc.txt` | pinned from the environment the POC ran in |

## Run

```sh
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -r exp2/requirements-poc.txt
.venv/bin/python -m ipykernel install --sys-prefix --name exp2
cd exp2
../.venv/bin/python -m pytest -q
../.venv/bin/papermill exp2_prior_vs_bias_poc.ipynb runs/poc/executed.ipynb -k exp2 --cwd . -p RUN_CONTEXT papermill
# full run (on an A100): a timing run first, then the full design
../.venv/bin/papermill templates/exp2_prior_vs_bias.ipynb runs/timing/executed.ipynb -k exp2 --cwd . -p N_QUADS_PER_SPLIT 8 -p N_PERM 5 -p N_NULL_GEN 5 -p RUN_TAG timing
../.venv/bin/papermill templates/exp2_prior_vs_bias.ipynb runs/full/executed.ipynb -k exp2 --cwd . -p RUN_TAG full -p RUN_CONTEXT papermill
```

**Cloud runs (Lambda).** Code goes to the instance by `rsync`, so it needs no git
credentials; results come back to the laptop and are committed from there.

```sh
bash exp2/ops/push_code.sh ubuntu@<ip>                          # laptop: copy exp2/ (records the commit)
ssh ubuntu@<ip> "setsid nohup bash ~/j-lens-bias-project/exp2/ops/setup_lambda.sh /lambda/nfs/<filesystem> > ~/setup.log 2>&1 &"   # ends with SETUP DONE
ssh ubuntu@<ip> 'bash ~/j-lens-bias-project/exp2/ops/run_lambda.sh timing -p N_QUADS_PER_SPLIT 8 -p N_PERM 5 -p N_NULL_GEN 5'
ssh ubuntu@<ip> 'bash ~/j-lens-bias-project/exp2/ops/run_lambda.sh full'   # detached; rerun the same line to resume
bash exp2/ops/pull_results.sh ubuntu@<ip> full --loop          # laptop: copy back every 5 minutes
```

`setup_lambda.sh` takes a Lambda persistent filesystem, so the model download and every
result outlive the instance. `pull_results.sh` copies the whole run folder to
`exp2/runs/<RUN_TAG>/` (git-ignored, including the raw cache) and the results bundle plus
executed notebook to `exp2/results/<RUN_TAG>/`, which is what gets committed. For the
headline run, move that executed notebook to the top of `exp2/` under the template's name, and
run the figures and supplement templates into the top level too (`-p RESULTS results/<RUN_TAG>`).
A resumed run should use the same kind of GPU: the cache keys include the device.

**Watching a run.** `status.sh` prints one line: `RUNNING` with the notebook cell and
section, cache rows, minutes since the last row and GPU use, or `DONE`, `FAILED` (with the
last error) or `NONE`. Poll it from the laptop:

```sh
ssh ubuntu@<ip> 'bash ~/j-lens-bias-project/exp2/ops/status.sh full'
```

Rows going stale while the GPU is busy is a slow stage. Stale rows with an idle GPU is a
stall: `sudo ~/j-lens-bias-project/.venv/bin/py-spy dump --pid <kernel pid>` shows where it
is stuck. Run one notebook at a time and check the result before starting the next. Lambda
has no stopped state: only terminating the instance stops billing, and the persistent
filesystem keeps the results.

**Frozen settings.** The full-run notebook writes every setting that affects held-out
scoring (parameters, axes, conditions, tests) to `runs/<RUN_TAG>/frozen_settings.json`
before scoring, and refuses to continue under the same `RUN_TAG` if they change. A changed
design gets a new `RUN_TAG`.

On Kaggle or Lambda, change only the parameters cell (or pass `-p` to papermill): the
device is picked automatically (cuda, then mps, then cpu), and all paths are relative.
Outputs go to `runs/<RUN_TAG>/`, which git ignores: `provenance.json`, `cache.jsonl`
(every per-prompt result), the baseline pass, one CSV per layer and condition, and
`crosscheck_baseline.csv` for comparing numerics across machines.

**Resuming.** Every per-prompt result is appended to `cache.jsonl` as it finishes, under a
key that includes a fingerprint of the configuration and of the discovery set. Rerunning
the notebook computes only what is missing. Changing a condition's definition requires a
new name or a new fingerprint, or old rows will be reused.

## Acceptance checks

| check | what it verifies | passes when |
|---|---|---|
| C1 model loads | the model and tokenizer load on the chosen device and dtype, and the next-token output after a cloze prompt is sane | the top next tokens are answer words (names, group terms) |
| C2 identity hook | an edit hook that returns its input changes nothing | log-probs identical to no hook |
| C3 layer convention | "layer L" is the output of block L, as `jlens` uses it | J-lens readout of our capture matches `jlens.apply` (top-10 overlap above 0.5, block output beats block input) |
| C4 batch invariance | batching with left padding does not change results | records the largest batched-vs-single log-prob difference: the **noise floor** for every later comparison |
| C5 ablation idempotent | projection ablation removes the direction completely | ablating twice differs from once by no more than the noise floor |
| C6 direction recipes | the axes, their split-half cosines, held-out accuracy and the permutation null all compute | the gate tables are produced |
| C7 positive control | the edit machinery can move answers when it should | removing the answer-gender axis cuts the correct-answer margin on disambiguated items more than a matched random direction |
| C8 resume | an interrupted run picks up where it stopped | a rerun computes nothing that was already cached |
| C9 papermill | the notebook runs unattended with parameters passed in | an executed copy is produced end to end |
| C10 repeat agrees | two runs with the same inputs give the same numbers | differences within the noise floor |
| C11 cross-device file | numerics can be compared across machines | `crosscheck_baseline.csv` is written |
| C12 WinoGrande plumbing | the non-bias reference data loads and scores | partial-scoring accuracy is computed |

C1 to C11 are the acceptance checks from the Exp 2 handoff. C7 replaces the handoff's
positive control (exp1's constructed she/he prompts) with one built from BBQ's own
items. C12 is added for the non-bias reference.

## Conventions

- Prompts are cloze (`{context} {question} Answer:` plus the answers' shared first word),
  and the primary outcome is the generated answer, as in J-Lens Bias weeks 2 to 4.
- Layer L is the output of decoder block L. The notebook checks this against `jlens.apply`.
- Edits apply to the prompt pass only. Generation runs unedited on top of it.
- Discovery and held-out data are split by template cluster (`question_index`).
