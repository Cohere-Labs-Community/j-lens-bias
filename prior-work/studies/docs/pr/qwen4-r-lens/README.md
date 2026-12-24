# Posting guide for Mayank

The original ten comments and description were published on [PR #5](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/5). The original [final report](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/5#issuecomment-7669316689) precedes the [rank-512 follow-up](https://github.com/Cohere-Labs-Community/j-lens-bias/pull/5#issuecomment-7669496813). This guide records the posting order. Do not duplicate the comments.

**Repository** [Cohere-Labs-Community/j-lens-bias](https://github.com/Cohere-Labs-Community/j-lens-bias) (private)

**Head** `mayank/qwen4-r-lens`

**Base** `jpp-vs-jlens`

**Evidence commit** `c38797f52c1aa53e54883ad0262e77a8fe5034ab`

### PR title

```text
Qwen4-35B-A3B R-lens — Testing layer crossover, direction specificity and cross-task generalization
```

### Original posting instructions

1. Publish the branch to the private repository when ready. Preserve the evidence commit in its history. All artifact URLs in the drafts use that revision. If you rewrite history before pushing, replace the pinned revision and validate it against the new tree first.
2. Open one PR into `jpp-vs-jlens`. Paste the title above and the complete **raw Markdown** from [PR_DESCRIPTION.md](PR_DESCRIPTION.md) into the description. Use the PR’s Conversation tab for all ten comments, in order. No separate reviews or comments on earlier PRs are needed.
3. Paste each file below as a separate top-level comment. Use GitHub’s preview to check the equations and five figures with repository access. Each embedded figure also has a plain file link. After this PR exists, you can add GitHub’s “Copy link” URLs to the index if desired.
4. Post the standalone report last. The [expanded results](../../experiments/qwen4-r-lens/RESULTS.md), [independent audit](../../experiments/qwen4-r-lens/AUDIT.md) and [reproduction guide](../../../exp_qwen4/README.md) contain the supporting detail.

| Order | Markdown to copy | Focus |
|---|---|---|
| 01 | [Research question](comments/01-research-question.md) | J and J++ reference measurements and predicted signs |
| 02 | [Methodology](comments/02-methodology.md) | R-out basis, four residual branches and intervention |
| 03 | [Experimental protocol](comments/03-experimental-protocol.md) | Freeze, data, TPU run and coverage |
| 04 | [Evidence audit](comments/04-evidence-audit.md) | Independent CPU check and inference limitations |
| 05 | [Primary results](comments/05-primary-results.md) | Crossover and six-layer figure |
| 06 | [Controls](comments/06-controls.md) | Shuffled labels, Gaussian axes and matched size |
| 07 | [Rank sensitivity](comments/07-rank-sensitivity.md) | Exploratory rank 512 and prompt subsets |
| 08 | [Transfer](comments/08-transfer.md) | Her/him, Winogender and BBQ tie sensitivity |
| 09 | [Collateral effects and comparison](comments/09-collateral-and-comparison.md) | Forward KL and distinct conclusions from PRs #3 and #4 |
| 10 | [Final report](comments/10-final-report.md) | Verdict, scorecard, limitations and follow-up priorities |

The [archive](../../../results/qwen4/archives/qwen4-measurements.tar.gz) contains numeric measurements and digests. It is already included in the branch. Do not attach working directories, raw data, credentials or local model files. W&B access is separate from repository access. Reviewers can reproduce the statistical claims directly from Git.
