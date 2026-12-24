# FINAL AUDIT lens 50 — Git history classification, secrets scan, user-file exclusion, receipt sanitization

- **Date checked:** 2026-12-12
- **Range:** `7caa069da26d17dde109444a8823dc4e66fb9faf` (2026-12-02) .. `HEAD` = `6d5eb44e7fe4632cc971d5cfa6756facc06edeea` (2026-12-12)
- **Method:** read-only Git inspection (`git log`, `git diff --name-status/--numstat/--stat`, `git ls-files`, `git status`). Secrets scan parsed `git diff --no-color -U0 7caa069..HEAD`, mapping hunks back to new-file line numbers, and tested every added line. Scanner output was restricted to `file:line`, pattern class, match length, and digit/entropy metrics — no candidate value was printed, copied into this report, or sent anywhere.
- **Labels:** VERIFIED = directly observed in this audit; INFERRED = follows from verified outputs under a stated assumption; UNKNOWN = not tested here.

## Verdict

**PASS under the stated detectors (VERIFIED).** No credential value was found in any added line in `7caa069..HEAD`. All 14 primary scanner candidates and all 6 looser-lexical candidates are dispositioned false positives below (prose, or public kernel `ref`/`title` metadata). No user-owned report file is in the committed range, and all 21 committed evidence receipts are sanitized under a key audit plus the full-diff scan.

**Residual UNKNOWN:** this lens did not perform an exact/Base64 comparison of added lines against live locally-resolved credentials (pattern scan only), and static scanning cannot exclude every custom encoding. The earlier lens `research/exp6/audit-19-secrets.md` did perform that exact comparison (0 matches against 2 distinct locally-resolved Kaggle credentials) but only for the range up to `cbdaa6a`; commits after `cbdaa6a` are covered here by pattern scan only.

## 1. Commit history and classification

### 1.1 Commits in range (17, VERIFIED via `git log`)

| # | Commit | Subject (short) | Files | +/- |
|---:|---|---|---:|---:|
| 1 | `5a93f76` | feat(exp6): minimal subspace curve - DAS rank-k, controls, frozen verdict gates | 89 | +37,183/-23 |
| 2 | `1d0c70b` | docs(exp6): record astralks payload push | 2 | +5/-0 |
| 3 | `77cc0e3` | docs(exp6): preserve astralks queue-timeout evidence | 5 | +139/-0 |
| 4 | `cbdaa6a` | docs(exp6): token found, unpinned re-push RUNNING in 33s | 5 | +652/-0 |
| 5 | `f0b591e` | fix(exp6): run1 crash + audit fixes F6-F10, budget v1.3, fp32 l2norm | 96 | +14,514/-488 |
| 6 | `8eeeea2` | fix(exp6): FROZEN_TRAIN_N 512->256 v1.3 manifest crash | 4 | +114/-9 |
| 7 | `34109ea` | fix(exp6): G-EQ tol 0.05 v1.4 + run3 execution-failure evidence | 12 | +4,131/-19 |
| 8 | `124e581` | perf(exp6): batched Tier-2 rerun (F13/F13b) for run5 | 7 | +1,631/-77 |
| 9 | `9d43605` | fix(exp6): microbatch Tier-2 accumulation + budget v1.5 (run6) | 10 | +633/-172 |
| 10 | `8149db9` | fix(exp6): padded Tier-2 batching (F15) + v1.5 test alignment | 3 | +290/-169 |
| 11 | `f9c4355` | test(exp6): F15 padded-batching regression tests | 2 | +486/-11 |
| 12 | `5d4fbc7` | fix(exp6): M1 gate 5.5h->9.0h v1.7 (run8) | 4 | +84/-29 |
| 13 | `a719aa6` | fix(exp6): matching-based derangement for shuffled permute (run8 crash) | 3 | +752/-60 |
| 14 | `6ae2a94` | fix(exp6): soft twin matching derangement + subspace checkpoint (run9 crash) | 5 | +1,154/-161 |
| 15 | `cb18abc` | fix(exp6): ratio-of-means innerval fraction (F19, run10 convergence collapse) | 2 | +301/-26 |
| 16 | `1faf9d3` | docs(exp6): final report - FAILURE F-CONTROL-MATCH (run11 complete) | 12 | +135,237/-394 |
| 17 | `6d5eb44` | docs(exp6): run10 analysis + kernel evidence archives | 19 | +6,024/-0 |

Note: per-commit +/- exceed the net range diff because later fix commits modify files created by earlier ones; the net range totals below are the classification basis.

### 1.2 Net range diff (VERIFIED via `git diff --name-status/--numstat 7caa069..HEAD`)

- **204 files changed, +201,715 / -23 insertions/deletions; 200 added (A), 4 modified (M), 0 deleted, 0 renamed.**
- 8 of the added files are binary (`reports/exp6-run{3,10,11}` and `reports/figures` curve `.pdf`/`.png`); all other files are text.
- The only deletions (-23) are confined to the two shared-code modifications: `ops/kaggle_ops.py` +68/-6 and `scripts/build_kaggle.py` +558/-17.

| Class | A | M | Files | Detail |
|---|---:|---:|---:|---|
| New config | 1 | 0 | 1 | `config.exp6.json` |
| New source modules | 9 | 0 | 9 | `src/bbq_jpp/{controls,das_train,diffpca,downstream,exp6_analysis,exp6_data,exp6_runner,frame_interchange,overlap}.py` |
| New scripts | 3 | 0 | 3 | `scripts/{collect_analyze_exp6,overlap_analysis,plot_exp6}.py` |
| New tests | 13 | 0 | 13 | `tests/test_{collect_analyze_exp6,controls,das_train,diffpca,downstream,exp6_analysis,exp6_data,exp6_integration,exp6_runner,frame_interchange,overlap,overlap_analysis,plot_exp6}.py` |
| Modified shared code/tests | 0 | 3 | 3 | `ops/kaggle_ops.py` (+68/-6), `scripts/build_kaggle.py` (+558/-17), `tests/test_build.py` (+823/-0) |
| Modified root doc | 0 | 1 | 1 | `DECISIONS.md` (+11/-0) |
| New research docs | 131 | 0 | 131 | `research/exp6/*.md` (brief/ledger/freeze, `w1-*`, `r3-*`, `rv*`, `p*`, `m50-*`, `audit-*`, `x1/x2`, `syn2-crosswalk`, `hunt-token-opencode`) |
| New evidence receipts | 21 | 0 | 21 | `research/exp6/kaggle-evidence/**` (16 JSON + 5 txt; §4) |
| New report artifacts | 22 | 0 | 22 | `reports/06-minimal-subspace-curve.md` plus run3/run10/run11 `curve.{csv,pdf,png}`, `gates.csv`, `per_pair_delta.csv`, `summary.json` (+ run11 `overlap_summary.json`) and `reports/figures/exp6_curve.{pdf,png}` |
| **Total** | **200** | **4** | **204** | |

Grouped: new implementation/config/tests 26 + modified shared 3 = **29 code files**; docs/evidence/report artifacts **175 files** (131 research + 21 evidence + 22 reports + 1 `DECISIONS.md` modification).

## 2. Secrets scan of added lines

Detectors applied to every added text line (new-file line numbers from `-U0` hunks): private-key header; Kaggle-token prefix; GitHub classic/fine-grained PAT prefixes; `hf_` token (20+); `sk-` token (16+ after prefix); AWS `AKIA` key id; `Bearer` literal (8+ token chars); URL-with-password; `api_key/secret/password/credential/auth-token/authorization` assignments (8+ value chars, digest-like keys excluded: `sha256/hash/pin/revision/commit/version/digest`); token/password assignments (same exclusions); and a high-entropy quoted-value heuristic (32-44 chars, letters+digits, Shannon entropy >= 3.5) on lines naming token/key/secret/password/credential/auth. A separate long-hex census (40-64 hex chars) was run to disposition hash-like runs.

### 2.1 Zero-hit detectors (VERIFIED)

0 matches for: private-key header, Kaggle-token prefix, GitHub PAT prefixes, `hf_` (20+), `sk-` (16+), `AKIA`, URL-password, and non-digest credential/token assignments. All candidate files (`research/exp6/p3-preflight-asura.md`, `research/exp6/audit-19-secrets.md`) were introduced in `5a93f76`/`f0b591e`; **no candidate of any class originates in the 13 post-`cbdaa6a` commits** (`f0b591e`..`6d5eb44` fix/test/docs commits are pattern-clean).

### 2.2 Primary candidates (14) — all false positives (VERIFIED metrics; values never printed)

| File:line | Length | Pattern class | Disposition |
|---|---:|---|---|
| `research/exp6/audit-19-secrets.md:17` | 9 | Bearer-literal | Detector-prose ("Bearer literals," in a detector list); 0 digits, lowercase prose word following the keyword. |
| `research/exp6/audit-19-secrets.md:54` | 9 | Bearer-literal | Same detector prose in a sanitizer description; 0 digits. |
| `research/exp6/p3-preflight-asura.md:25` | 33 | High-entropy quoted value | `ref` field of a kernels-listing JSON record; segments end in a 12-char suffix. |
| `research/exp6/p3-preflight-asura.md:26` | 38 | High-entropy quoted value | `ref` field, same record shape. |
| `research/exp6/p3-preflight-asura.md:27` | 40 | High-entropy quoted value | `ref` field, same record shape. |
| `research/exp6/p3-preflight-asura.md:28` | 40 | High-entropy quoted value | `ref` field, same record shape. |
| `research/exp6/p3-preflight-asura.md:31` | 42 | High-entropy quoted value | `ref` field, same record shape. |
| `research/exp6/p3-preflight-asura.md:31` | 33 | High-entropy quoted value | `title` field on the same record (hyphenated slug segments). |
| `research/exp6/p3-preflight-asura.md:32` | 42 | High-entropy quoted value | `ref` field, same record shape. |
| `research/exp6/p3-preflight-asura.md:32` | 33 | High-entropy quoted value | `title` field on the same record. |
| `research/exp6/p3-preflight-asura.md:33` | 34 | High-entropy quoted value | `ref` field, same record shape. |
| `research/exp6/p3-preflight-asura.md:34` | 42 | High-entropy quoted value | `title` field (hyphenated slug segments [3,10,7,8,2,7]). |
| `research/exp6/p3-preflight-asura.md:35` | 41 | High-entropy quoted value | `title` field, same shape. |
| `research/exp6/p3-preflight-asura.md:36` | 39 | High-entropy quoted value | `title` field, same shape. |

Disposition basis for the `p3` rows (VERIFIED structurally, without printing values): a redacted skeleton of lines 20-39 shows a fenced `{"kernels":[ ... ]}` JSON listing whose records carry `ref`, `title`, `author`, and timestamp fields. The heuristic fired because the substring "auth" occurs inside the field name `author` on every record line. The `ref` values contain one `/` separator and end in a 12-character segment (kernel-account/slug references, public notebook metadata); the `title` values are hyphenated slug segment sequences. Neither field is a credential assignment. Entropies (4.03-4.36 bits/char) reflect slug-plus-suffix structure, not secret material. This resolves the only candidates above the prose threshold.

### 2.3 Looser lexical census (VERIFIED) — all prose

With thresholds lowered (`sk-` + 4+ chars; `Bearer` + 4+ token chars): 4 `sk-` candidates, all digit-free hyphenated English compounds of length <= 14 — `DECISIONS.md:72` (len 7), `research/exp6/m50-18-downstream-real.md:6` (len 8), `research/exp6/rv5-gates.md:116` (len 14), `research/exp6/w1-01-das-method.md:114` (len 11) — and the same 2 `Bearer` prose hits as §2.2 (`research/exp6/audit-19-secrets.md:17`, `:54`, token len 8). No candidate at the looser threshold reaches credential length/structure.

### 2.4 Long-hex census (VERIFIED) — digests and revisions only

164 long-hex runs (40 or 64 hex chars) occur outside immediate hash-key context. By length these are Git SHAs (40) and SHA-256 digests (64) cited in audit headers/tables. JSON key attribution confirms digest semantics where it matters:

- `config.exp6.json`: 3 hex-64 values under keys `tokenizer_sha256`, `lens_sha256.J`, `lens_sha256.JPP` (key names only inspected).
- `reports/exp6-run11/summary.json` and `reports/exp6-run3/summary.json`: 24 hex-64 values each under `expected_sha256`/`sha256`/`summary_run_sha256`/`path`/`run_dir`/`summary_run_path`.
- `reports/exp6-run10/summary.json`: 11 hex-64 values under `expected_sha256`/`sha256`/`summary_run_sha256`.
- `reports/exp6-run11/overlap_summary.json`: 1 hex-64 value under `run_dir`.

INFERRED: these are integrity pins/hashes of models, lenses, and run artifacts (consistent with their key names and with `config.exp6.json` structure in §4), not credentials. Binary PDF/PNG additions (8 files) are outside the text-diff detectors (INFERRED low risk: they are generated curve plots under `reports/`; no payload code embeds them as text).

## 3. User files excluded (VERIFIED)

- `reports/README.md`: tracked; blob at `HEAD` (`3fe1b48628a1...`, prefix inspected) is identical to blob at base `7caa069`; `git log` and `git diff --name-status` over `7caa069..HEAD` for this path are both empty. It appears only as an uncommitted working-tree modification (` M reports/README.md`) at check time — i.e., user work in progress, correctly outside all 17 audited commits.
- `reports/03-external-comparison.md`: absent at both base and HEAD (`git rev-parse <rev>:<path>` fails at both), untracked (`??`), and empty in range log/diff. Correctly excluded.
- No other user-owned paths enter the range: tracked sensitive-name search (`kaggle.json`, `.env`, credential/secret/token filenames, `*.pem/*.key`, `*.safetensors/*.pt/*.bin`) over `git ls-files` matches only two documentation files whose *names* concern tokens — `research/exp6/audit-19-secrets.md` and `research/exp6/hunt-token-opencode.md` — not credential files.
- `.gitignore` (repo root) covers `.env`, `.env.*`, `*.token`, `*token*.txt`, `.kaggle/`, `*.pt`, `*.safetensors`, `*.log`, `runs/`, `outputs/`, and the two bulky generated analysis JSON payloads under `reports/assets/` — consistent with none of those classes appearing in the range.
- Scope note: `git status` at check time also shows other untracked parallel-lens outputs (`research/exp6/final-*.md`, `research/exp6/s01_recompute.py`). These are uncommitted working-tree files and are outside the `7caa069..HEAD` claim of this lens, same as the two user report files.

## 4. Evidence receipts sanitized (VERIFIED)

- **Inventory:** 21 files under `research/exp6/kaggle-evidence/` were added in range — 16 JSON receipts/state files (base astralks preflight/push/watch trio, `state-queue-timeout.json`, and the `run6`, `run6-retry`, `run10` subtrees) and 5 text logs (`asura-mcp-queued-status.txt`, `asura-run{1,2,8,9}-error-log.txt`).
- **Key audit:** all 16 JSON files parse as JSON; a recursive key-name scan for `token|secret|password|passwd|credential|authorization|api[_-]?key|access[_-]?key|private[_-]?key` found **0 sensitive keys**. Top-level key sets are operational receipt fields (account, slug, payload hash, statuses, version proof, timestamps, recovery state).
- **Value scan:** because every evidence file is inside the range diff, the §2 detectors already covered all added receipt/log lines: **0 credential-pattern hits in `research/exp6/kaggle-evidence/**`**.
- **Mechanism at HEAD (code inspection):** `ops/kaggle_ops.py:149-156` builds exact/Base64/URL-safe-Base64 variants of supplied secrets; `sanitize_text` (`ops/kaggle_ops.py:159-172`) replaces those variants, `Bearer` literals (8+), `hf_/sk_/ghp_...` tokens (16+), and `KAGGLE_API_TOKEN/KAGGLE_KEY/HF_TOKEN` assignments with `[REDACTED]`; `assert_sanitized` (`ops/kaggle_ops.py:175-181`) re-checks and fails closed; the receipt writer (`ops/kaggle_ops.py:594-613`) sanitizes stdout/stderr tails, counts redactions, asserts sanitization before writing, and writes only a failure skeleton on violation. Line numbers verified at HEAD in this audit; `ops/kaggle_ops.py` last changed in `5a93f76` (+68/-6 net in range).
- **Payload guard:** `scripts/build_kaggle.py:77-86` defines `SECRET_PATTERNS` (HF/OpenAI/GitHub/Slack/AWS/Kaggle/HF-token/private-key shapes) and the builder refuses credential-shaped literals before build/verify (`scripts/build_kaggle.py:279-281` area, `SecretLiteralError` at `:97-98`).
- **Config:** `config.exp6.json` has 23 top-level keys (model/revision pins, lens paths/hashes, ladders, seeds, dirs); its only long values are revision/digest pins — `model_revision` (len 40), `tokenizer_sha256` (len 64), `lens_repo_revision` (len 40), `bbq_revision` (len 40), plus nested `lens_sha256` values (len 64). No credential-bearing key exists in the config.

## 5. Limits

- Pattern-based static scan only in this lens: no exact live-credential comparison, no authentication test, no custom-encoding hunt (see residual UNKNOWN in Verdict). Prior exact-match evidence up to `cbdaa6a` is `research/exp6/audit-19-secrets.md:11,40`.
- Binary additions (8 PDF/PNG) are not text-scanned; their text-layer risk is assessed as INFERRED low in §2.4, not VERIFIED.
- Classification covers the committed range only; the dirty working tree (user `reports/README.md` modification, untracked `reports/03-external-comparison.md`, and parallel-lens untracked files) is excluded by construction and re-checkable via `git status`.
- Raw Kaggle outputs retained outside Git were not inspected by this lens.
