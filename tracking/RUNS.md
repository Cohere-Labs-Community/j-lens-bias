# Verified Experiment Run Registry

[Tracking instructions](README.md)

Run URLs are generated locally into ignored `.tracking/verified.json` when running `make wandb-verify` or `make causal-lenses-verify` against your configured `WANDB_ENTITY` and `WANDB_PROJECT`. Private hosted tracking URLs are omitted from this public repository; all underlying aggregate tables and figures for archived studies are committed directly under [`prior-work/studies/`](../prior-work/studies/).

## Archived Study Runs (`prior-work/studies/`)

| Run Identifier | Type | Local Artifact Location |
|---|---|---|
| `qwen4-pilot`, `qwen4-directions`, `qwen4-{occupation,object,winogender,bbq,wiki}`, `qwen4-report` | Qwen4 R-lens | [`prior-work/studies/results/qwen4/`](../prior-work/studies/results/qwen4/) |
| `historical-readouts-{jlens,jpp}` | Readout baselines | [`prior-work/studies/results/`](../prior-work/studies/results/) |
| `historical-exp1`, `historical-exp5-{last,all}`, `historical-exp6-das-{bbq,winogender}`, `historical-sweep-*`, `historical-exp7-knob-run{1,2}`, `historical-neuron-arrows-run2` | Historical summaries | [`prior-work/studies/`](../prior-work/studies/) |
