## 04 / 10 · Evidence audit

**Verified on 13 December 2026.** A second CPU implementation read the committed archive and checked all **1,745 rows in seven tables**. It computes clean-minus-edited changes for each prompt first, then combines those changes within occupations. The production analysis estimates the gaps first. Reusing the same sample and draw order lets us test both calculations against each other.

| Check | Result |
|---|---|
| Archive and receipts | 2,054 numeric files and 2,054 JSON receipts, all matched the original mirror |
| Conditions and coverage | 534,670 unique prompt-condition records, no missing or unexpected entries |
| Primary and sensitivity contrasts | Maximum difference from the rounded CSV below 1.92 × 10⁻¹¹ |
| All seven tables | Maximum difference below 5 × 10⁻¹⁰ |
| Clean source export | Seven CSVs, five PNGs and the archive reproduced byte for byte |
| Hosted histories | Eight finished Qwen4 runs and fifteen separately labeled historical imports |

[Audit report](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/docs/experiments/qwen4-r-lens/AUDIT.md) · [Numeric audit receipt](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/audit.json) · [Independent implementation](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/analysis/audit.py) · [W&B run index](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/tracking/RUNS.md)

### What remains uncertain

- The [four-rank pilot](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/pilot.json) recorded zero logit differences between full and cached suffix passes for both clean and edited probes at six layers. Changing padding at fixed shape also had [zero effect](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/protocol.json). A singleton versus batched probe retained the top token but differed by 0.0929 nats on average and up to 0.875. All clean/edit comparisons used identical batch membership.
- The [four-passage orientation probe](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/orientation.json) gave cosine similarities of 0.054 at 22 and 0.456 at 30, versus 0.045 and 0.450 with the transpose. The layer-22 alignment is weak. The probe cannot validate the lens approximation in general.
- One Winogender KL value was −7.81 × 10⁻⁹ nats, consistent with float32 rounding. It was retained. Its effect on the mean is below 5.5 × 10⁻¹² nats. The archive supports checking KL aggregates but omits full-vocabulary logits.
- The optional [workstation check](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/analysis/audit_axes.py) verified the hash of 190 directions and reconstructed 90 component pairs. That check uses the original private discovery caches. The statistical audit requires only the numeric archive and prepared public inputs.

<details>
<summary>Verify the archive and rerun the independent check</summary>

From a fresh copy of this branch with uv installed, run the following in Bash.

```bash
set -euo pipefail
echo 'db0fb507f067991819047af7b367acb1518ab6b2dcde1cacdc37bffcd0ce22ad  results/qwen4/archives/qwen4-measurements.tar.gz' | sha256sum -c -
cd exp_qwen4
uv sync --locked --only-group analysis
.venv/bin/python src/prepare.py
OPENBLAS_NUM_THREADS=4 .venv/bin/python analysis/audit.py
```

[Numeric archive, 12,006,187 bytes](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/archives/qwen4-measurements.tar.gz) · [Receipt](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/results/qwen4/manifests/observations.json) · [Full CPU instructions including figure reproduction](https://github.com/Cohere-Labs-Community/j-lens-bias/blob/c38797f52c1aa53e54883ad0262e77a8fe5034ab/exp_qwen4/README.md)

</details>
