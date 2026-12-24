# Progress and handoff

**Complete.** Read [the evidence report](RESULTS.md) and the final handoff below before using compute. The dated entries are a chronological log.

2026-12-13 IST. Local branch based on 9068747. Host RUNNING, four BF16 ranks passed all-reduce. R-out hash and map structure verified.

- [x] Create research branch and documentation structure.
- [x] Save the complete research plan and root AGENTS.md.
- [x] Integrate the verified TorchTPU runner.
- [x] Verify model and R-lens compatibility.
- [x] Prepare and validate evaluation datasets.
- [x] Implement activation capture and intervention hooks.
- [x] Validate random and shuffled-label controls.
- [x] Verify cached-suffix inference against clean inference.
- [x] Run throughput pilot and freeze the protocol.
- [x] Execute primary crossover and controls.
- [x] Execute all three transfer evaluations.
- [x] Complete rank sensitivity and collateral evaluations.
- [x] Generate statistical tables and research figures.
- [x] Write results and reproduction instructions.
- [x] Verify a fresh agent can resume from AGENTS.md.

Runner copied from the verified host setup. The uv analysis group is independent of TPU dependencies.

2026-12-13 07:50 IST. The 33 model shards, token boundaries and source hashes passed. Prepared all six corpora. Pilot passed clean and edited parity at six layers. Single versus batch vocabulary logits differed by 0.0929 nats on average with the same argmax. Evaluations will use matched batch shapes. Captured all 720 discovery prompts and constructed direction files. Held-out lexical accuracy was 67.5% at 22 and 74.2% at 30. Four local design tests passed. Evidence is under [manifests](../../../results/qwen4/manifests).

2026-12-13 07:54 IST. [Protocol](../../../results/qwen4/manifests/protocol.json) frozen before experimental outcomes. The pilot supports full coverage with no reductions. Padding substitutions had zero effect. The published orientation scored a slightly higher cosine than the transpose in the four-passage perturbation probe, with weak absolute alignment at layer 22. This is a diagnostic only. All planned conditions are running. The workstation mirror verified the first batch (32 × 271) and all 42 matched axes per primary layer.

2026-12-13 09:41 IST. All 54 occupation shards and 19 object-pronoun shards passed the analysis loader’s receipt, shape and numerical checks. The primary rank-256 crossover criterion failed. The raw layer-22 contrast was negative. The 512 sensitivity analysis showed the predicted pattern. No protocol changes. The first workstation mirror process stopped with signal 15. A one-time sync recovered all remote shards and the same script was restarted as the transient user service j-lens-qwen4-mirror. The TPU continued uninterrupted.

2026-12-13 09:58 IST. Integrated [PR 4](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/4) from e5c9056 in local merge 56a75fa. All 318 upstream additions are under `exp6/`. No changes to Experiment 1, Qwen4 sources, manifests, task selection or execution. The TPU ran continuously through a workstation interruption. Reconnected and caught up from the remote receipts.

2026-12-13 10:15 IST. Winogender finished with 720 sentences scored in both orders. BBQ is running. Installed isolated TPU-top and tpu-info tools and verified four live v6e devices in the j-lens tmux session. Connected the mirrored stages to [W&B](../../../../../tracking/README.md) without changing the frozen inference environment. Remote history verification passed for the first five Qwen4 stages and all 15 historical imports, including the two PR 4 failures. The API summary projection returned empty fields, so the verifier reads logged histories by run ID.

2026-12-13 12:16 IST. The four-rank run finished 2,054 of 2,054 shards and 534,670 observations. Worker logs end with run complete. No extra allocation or evaluation retries were needed. During BBQ a workstation observer exited with signal 15 and resumed using the original W&B ID. The mirror was refreshed after an interruption and its final sync retrieved all receipts. Hosted history has 1,685 distinct BBQ steps and 20 WikiText steps. The scheduled deletion remains 20 December at 07:01 IST. The instance was left running with its j-lens TPU-top tmux session.

2026-12-13 12:19 IST. All 23 [W&B histories](../../../../../tracking/RUNS.md) verified, comprising 15 historical imports and eight Qwen4 runs. Eleven research and eight tracking tests passed in isolation. A git archive of 436f2ce without the workstation .env reconstructed the pinned data and reproduced the seven CSV tables, five PNG figures and numeric archive byte for byte. The [report](RESULTS.md) records the failed primary hypothesis, exploratory rank-512 contrast, shuffled controls, weak transfer and a post hoc tie check.

**Original execution handoff.** No unfinished condition remains. To reproduce offline from an existing mirror, follow [the local guide](../../../exp_qwen4/README.md). The original workstation copy is `results/qwen4/cache/qwen4-measurements.tar.gz`. Verify it against the [receipt](../../../results/qwen4/manifests/observations.json). Do not relaunch the frozen run. A future confirmatory rank-512 study would need an independent protocol and control set.

## Publication audit · 13 December 2026

- Mayank requested a private, local PR package. The [verified archive](../../../results/qwen4/archives/qwen4-measurements.tar.gz) is now committed at `b8f0e59`. The extracted files and activation caches remain ignored. This updates the initial archive policy.
- A clean source export and fresh pinned inputs reproduced seven CSVs, five figures and the deterministic archive byte for byte. The [independent implementation](../../../exp_qwen4/analysis/audit.py) in `99ab2ba` checked all 1,745 rows. The [evidence audit](AUDIT.md) records numerical limits, separate workstation checks and the 23 hosted run checks.
- The [expanded report](RESULTS.md) preserves the primary failure, distinguishes the three PR methods and separates the exploratory rank and tie checks. No changes were made to the frozen inference sources, original observations or existing analyses. No new compute allocation or inference was needed.

The [PR description](../../pr/qwen4-r-lens/PR_DESCRIPTION.md) and [ten comments](../../pr/qwen4-r-lens/README.md) are ready locally. Each GitHub evidence link points to `c38797f52c1aa53e54883ad0262e77a8fe5034ab`. The reviewer workflow passed from a clean export of that revision without TPU or W&B credentials.

Publication QA passed on the workstation. Twenty-one research and publication tests and eight tracking tests passed. A local GitHub Flavored Markdown render parsed 17 tables, five images and four collapsible blocks across the guide and drafts. KaTeX validated 14 expressions. All 101 pinned links resolve to 42 distinct files in the evidence snapshot. GitHub rendering and access to private links can only be confirmed after the branch is published.

## PR #5 and the separate rank-512 study

13 December 2026. The original description and ten comments were published to [PR #5](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/5). All ten bodies and 101 evidence links were checked. The [original report](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/5#issuecomment-7669316689) remains unchanged. Keep the PR open.

At 14:38:49 IST the [rank-512 protocol](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/5#issuecomment-7669496813) was published before scoring began at 14:43:29. The original [directions and four-chip replay checks](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/5#issuecomment-7669577794) matched. The separate [follow-up guide](../../../exp_qwen4/followup512/README.md) explains the held-out jobs and frames, all control blocks and recovery.
