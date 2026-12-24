# Agent operating rules

## Scope
This repository is a new Qwen 3.5 J vs J++ BBQ bias experiment. `D:\AI-sp` is read-only reference material. Do not resume or modify the historical Cohere J++ project.

## Models
- Workers/scouts/routine reviewers: `opencode-go/deepseek-v4.1-flash`.
- Additional critical reviewer/verifier: `stepfun/step-5#high`.
- Review padding is enabled for load-bearing methodology, implementation, statistics, and result claims.

## Work partitioning
Split implementation/design modules into three non-overlapping lenses where practical. Each worker owns one deliverable file. Verification uses independent reviewers rather than duplicating implementation work.

## Evidence and reporting
- Label claims VERIFIED, INFERRED, or UNKNOWN.
- Cite official URLs, revisions, file:line evidence, and check dates.
- Never fabricate model availability, Kaggle status, measurements, or completion.
- Preserve negative and inconclusive results and exact denominators.
- Parent/orchestrator reproduces every blocking finding before accepting a fix.

## Security
- Never print, copy, commit, or send credentials to agents.
- Read credentials only inside local credential-resolution code; strip trailing whitespace.
- Commit only sanitized logs/receipts. Rotate any credential accidentally exposed in output.

## Kaggle
- One live job per account. Ordinary unpinned GPU metadata; internet enabled; private kernels.
- Queue limit: 5 minutes. Preserve status/source evidence before deletion or re-push.
- Correct papermill `kernelspec` is mandatory. Let real exceptions and tracebacks surface.
- Use bounded output collection and retain raw outputs outside Git; commit summaries and hashes.

## Git
- Keep `main` clean and commits logically scoped.
- Commit reviewed milestones, not secrets, model weights, or raw bulky run artifacts.
- Update this file, `DECISIONS.md`, and the relevant report when a load-bearing decision changes.
