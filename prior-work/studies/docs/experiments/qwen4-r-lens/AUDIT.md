# Independent evidence audit of Qwen4 R-lens

**13 December 2026 · CPU review · Mayank’s research branch**

**The primary hypothesis failed its frozen test.** The independent calculation reproduced both contrasts, all associated intervals and the interaction. No scoring discrepancy changes the interpretation. A single tiny negative KL estimate is retained. Rank 512 and the alternative BBQ tie rule are exploratory.

[Research report](RESULTS.md) · [Methods](METHODOLOGY.md) · [Machine-readable checks](../../../results/qwen4/manifests/audit.json) · [CPU reproduction](../../../exp_qwen4/README.md) · [Protocol](../../../results/qwen4/manifests/protocol.json)

## 1. What the audit establishes

**Verified** means the specified check passed on the stated evidence. **Exploratory** identifies a secondary or post hoc comparison. **Unsupported** means the evidence did not meet the claim’s criteria. **Unresolved** means the data leave material alternatives open. A verified calculation can yield an unsupported hypothesis.

| Question | Status | Evidence |
|---|---|---|
| Did the frozen run finish with its original scope? | Verified | [Completion](../../../results/qwen4/manifests/complete.json) and [coverage](../../../results/qwen4/tables/coverage.csv) agree with 2,054 shards and 534,670 prompt-condition records. |
| Does the rank-256 effect move from inside at 22 to outside at 30? | Unsupported | The layer-22 interval has the opposite sign. The layer-30 interval crosses zero. |
| Does edit size explain the apparent advantage? | Unresolved | Matching greatly attenuates the difference. The intervention changes along with its magnitude. |
| Do these directions uniquely carry gender information? | Unsupported | Shuffled axes can match the observed reductions. Specificity relative to all plausible controls remains unresolved. |
| Is rank 512 worth testing independently? | Exploratory | The pooled signs and intervals agree with the prediction, with marked differences across prompt subsets. |
| Is there broad transfer or preserved general utility? | Unresolved | Transfer is inconsistent and 100 unrelated next-token distributions do not measure overall task performance. |

## 2. Chain of evidence

The [dated log](PROGRESS.md) records the freeze at 07:54 IST on 13 December 2026. Commit `2be3486` records the frozen design. The [pilot](../../../results/qwen4/manifests/pilot.json) began at 07:46:04 IST and the completion receipt ends at 12:16:05 IST, 16,200.958 seconds later. Approximate end-to-end throughput was 33.0 prompt-condition records per second, including setup and discovery. This rate is specific to this mixture of sequence lengths, batch sizes and suffixes. The fractional BBQ diagnostic was added after the outcomes were seen on 13 December, in `33fcf5f`.

| Object | Verification |
|---|---|
| [Protocol](../../../results/qwen4/manifests/protocol.json) | SHA-256 `da5229a0935892d9d62a436fff63ec883a5762c74517dd3e2e151c2e6be79c14`. Checked all 13 Python source digests, the uv lock, four input manifests and completion reference. |
| [Model and lens](../../../results/qwen4/manifests/assets.json) | Requeried pinned Hub metadata for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) and [R-out](https://huggingface.co/lyraaaa/qwen4-rs-lenses/tree/0f135a32ebef0648c67e27a196bbfc778ae971ee). All 33 model file hashes and the lens hash agree. Downloaded and hashed the small model config and index. The original [asset check](../../../exp_qwen4/src/assets.py) verified weight bytes on the TPU host. This audit used the recorded digests and Hub metadata for the large weights. |
| [Data](../../../results/qwen4/manifests/datasets.json) | The six upstream source files and merged Experiment 1 notebook passed SHA-256 checks. Preparation reconstructed the same example digest from pinned inputs. The 720 discovery prompts are unique and disjoint from evaluation prompts by exact text. |
| [Archive](../../../results/qwen4/archives/qwen4-measurements.tar.gz) | 12,006,187 bytes. SHA-256 `db0fb507f067991819047af7b367acb1518ab6b2dcde1cacdc37bffcd0ce22ad`. The [receipt](../../../results/qwen4/manifests/observations.json) binds it to the protocol. |
| [Archive reader](../../../exp_qwen4/analysis/evidence.py) | Inspected 2,054 numeric NPZ files and 2,054 JSON receipts. All matched the original mirror byte for byte. Checked exact names and ordering, regular files, one numeric array per NPZ, float32 shapes, finiteness, per-file digests and unique task IDs and conditions. No text examples, tokens from prompts, weights, credentials, paths from the workstation or captured activations are packaged. |

| Task | Model inputs | Conditions | Observations | Shards |
|---|---:|---:|---:|---:|
| Occupations | 1,660 | 271 | 449,860 | 54 |
| Her/him | 498 | 11 | 5,478 | 19 |
| Winogender | 1,440 | 11 | 15,840 | 276 |
| BBQ | 5,672 | 11 | 62,392 | 1,685 |
| WikiText | 100 | 11 | 1,100 | 20 |
| **Total** | **9,370** | | **534,670** | **2,054** |

Winogender has 720 sentences, each with two orderings. These are paired inputs. The 400 original occupation prompts are part of 1,660. Discovery and pilot probes contribute no outcome observations.

## 3. Independent calculation

[The audit](../../../exp_qwen4/analysis/audit.py) consumes the archive directly. It imports neither the original [report computation](../../../exp_qwen4/analysis/study.py) nor the experiment's batch reader. The original routine takes the difference of estimated gaps. The audit first subtracts each edited log-odds score from the clean score for the same prompt. It then averages within job and takes the difference between the two job groups. Reversing this order tests sign conventions, job weighting and pairing.

The audit reuses the frozen NumPy seed 20261213 and sorted occupation order to compare the same 10,000 multinomial draws. It resamples 44 female-associated and 39 male-associated occupations separately, keeping all frames, treatments and layers paired. This checks an implementation identity on the same sample. It adds no new statistical replication. The two layer intervals use percentiles 1.25 and 98.75 for at least 95% joint coverage. The interaction uses 2.5 and 97.5.

| Contrast in nats | Independent estimate | Lower | Upper |
|---|---:|---:|---:|
| C22 | −0.027937441 | −0.047587362 | −0.009261923 |
| C30 | −0.005858458 | −0.012767803 | +0.001183803 |
| C22 − C30 | −0.022078983 | −0.039126360 | −0.005624248 |

The audit compares all 1,745 published rows by unique key, including empty fields. For each finite value x, the absolute numerical tolerance is `1e-10 + 5.1e-10 × abs(x)` to allow for ten-significant-digit CSV output. Every comparison passed.

| Table | Rows | Largest absolute difference, rounded up |
|---|---:|---:|
| [Coverage](../../../results/qwen4/tables/coverage.csv) | 5 | 0 |
| [Effects](../../../results/qwen4/tables/effects.csv) | 1,095 | 5.00 × 10⁻¹⁰ |
| [Contrasts](../../../results/qwen4/tables/contrasts.csv) | 54 | 1.92 × 10⁻¹¹ |
| [Controls](../../../results/qwen4/tables/controls.csv) | 12 | 4.29 × 10⁻¹¹ |
| [Transfer](../../../results/qwen4/tables/transfer.csv) | 198 | 4.96 × 10⁻¹⁰ |
| [Fractional ties](../../../results/qwen4/tables/bbq_tie_sensitivity.csv) | 66 | 4.95 × 10⁻¹¹ |
| [Collateral](../../../results/qwen4/tables/collateral.csv) | 315 | 4.87 × 10⁻¹⁰ |

## 4. Checks that affect interpretation

- **Intervention identity.** The frozen [capture and replay](../../../exp_qwen4/src/engine.py), [basis construction](../../../exp_qwen4/src/build.py) and [scoring path](../../../exp_qwen4/src/evaluate.py) implement a write at the combined MoE output, before four-branch injection. [Discovery](../../../results/qwen4/manifests/directions.json) uses 30 lexical pairs in 12 frames, producing 360 paired differences. Each shuffle flips a lexical pair across all its frames. The test has 20 Gaussian and 20 shuffled directions per space and primary layer. Rank-128 and rank-512 sensitivity results lack those additional controls.
- **Workstation geometry.** With the original private discovery and axis caches, [the optional check](../../../exp_qwen4/analysis/audit_axes.py) recovered the stored digest for 190 axes. It reconstructed 90 inside/outside pairs from the real directions and seeded controls. The maximum absolute inner product was 2.05 × 10⁻⁹ and maximum reconstruction error was 2.63 × 10⁻⁸. See `workstation_axes` in the [receipt](../../../results/qwen4/manifests/audit.json). Rebuilding the fitted basis itself would require weights. The archive is sufficient for the statistical audit.
- **Displacement.** Across 42 matched conditions per primary layer the within-prompt range of intended occupation displacement was zero. After casting the changed write back to BF16, mean absolute inside/outside differences were 0.000284 and 0.000102 at layers 22 and 30. The raw layer-22 difference loses interval separation after matching. Magnitude is a plausible contributor.
- **Transfer denominators.** For Winogender, the audit reversed letter order before averaging scores and grouped 240 sentences per pronoun group by 60 occupations. Each BBQ context includes 2,836 questions from 50 families, of which 2,828 have mapped targets. Clean mapped non-unknown denominators were 883 and 2,383. They vary by condition. All items count toward accuracy. Fractional credit for 117 and 50 clean ties makes the small disambiguated layer-30 finding uncertain. [Task definitions](METHODOLOGY.md#transfer)
- **KL and probability checks.** One Winogender layer-30 inside edit recorded −7.81 × 10⁻⁹ nats, consistent with cancellation in the float32 KL sum. It is inside the pre-existing −2 × 10⁻⁵ tolerance. Retaining it changes the 1,440-input mean by less than 5.5 × 10⁻¹² nats relative to clipping and has no role in the pronoun contrasts. Reconstructing mass from stored candidate log probabilities differed by less than 10⁻⁷. Full-vocabulary logits were not archived. The audit verifies the stored KL aggregates and the original formula, with no independent full-vocabulary recomputation.
- **Inference limits.** The [recorded pilot](../../../results/qwen4/manifests/pilot.json) shows exact cached-suffix parity on clean and edited probes at six layers. The [orientation diagnostic](../../../results/qwen4/manifests/orientation.json) showed weak alignment at 22. The same top choice under singleton and batched scoring coexisted with mean absolute logit differences of 0.0929 and a maximum of 0.875. The comparisons use identical batch membership. CPU auditing does not test other precisions or hardware.

## 5. Reproduction, tracking and publication checks

A clean export of `b8f0e59` used the locked CPU environment, the committed archive and freshly prepared pinned data. The regenerated seven CSVs, five figures and repacked archive were identical byte for byte. The independent implementation was added in `99ab2ba`. Follow the [reproduction guide](../../../exp_qwen4/README.md) to check the tables before regenerating them.

The authenticated, read-only check of [23 W&B histories](../../../../../tracking/RUNS.md) confirmed eight finished Qwen4 runs covering the pilot, directions, five evaluations and report. The five evaluation histories had consecutive batch numbers and correct cumulative prompt and observation totals at every batch, including all 1,685 BBQ steps after the observer interruption. The report had five figure fields. The other fifteen runs are imported historical summaries. Reproduction from Git requires no W&B credentials.

A branch-history scan relative to `e5c9056` checked changed paths, file sizes, commit messages, private-key and token patterns and exact matches to local credentials. No flagged secrets, unintended model weights, raw datasets or activation caches were found. Project, VM and zone identifiers used for the existing private workflow and links to access-controlled W&B runs remain in the operating documentation. Keep the repository private. No inference or hosted experiment was restarted.
