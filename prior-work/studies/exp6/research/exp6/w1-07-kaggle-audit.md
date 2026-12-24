# Lens 7 — Kaggle reuse audit (Exp 6)

Check date: 2026-12-09. Deliverable: `D:\test2\research\exp6\w1-07-kaggle-audit.md`.
Sources read: `research/exp6/BRIEF.md`, `scripts/build_kaggle.py`, `ops/kaggle_ops.py`,
`README.md` (Kaggle/status), `notebooks/unpack_cell.py`, `notebooks/run_cell.py`,
`src/bbq_jpp/runner.py`, `src/bbq_jpp/config.py`, `reports/01-run-integrity.md`,
`AGENTS.md`, `.gitignore`, `config.example.json`, `requirements.txt`.
Labels: VERIFIED = directly in cited file:line / orchestrator-verified in BRIEF;
INFERRED = arithmetic/design inference from those lines; UNKNOWN = not in repo.

## 0. Verdict in one paragraph

VERIFIED: The pilot Kaggle path is reusable for Exp 6 with **no change to the
transport/security core** (deterministic tar payload, hash verify, private/GPU/
internet metadata, one-live-per-account, no-duplicate-version, 300 s QUEUED
budget, sanitized receipts, bounded API-only collect). What must change is
(a) the in-kernel entry point (today hard-coded to `bbq_jpp.runner` in both
notebook and script templates), (b) the pilot-frozen config validator, and
(c) the ops collect required-file contract. VERIFIED blocker for a split-kernel
design: `dataset_sources` must stay empty, and a new module is auto-included
only if it lives under `src/bbq_jpp/`. INFERRED: an all-in-one Exp-6 kernel
(capture + train + held-out eval) at 1-seed controls is ~0.6–0.9x the pilot
1910.894 s if DAS training is closed-form/short; separate-per-k gradient DAS
is the only scenario that blows past ~1.3–4.9 h (see §4).

## 1. How the pilot kernel was built / pushed / watched / collected

### 1.1 BUILD — `scripts/build_kaggle.py` (nothing contacts Kaggle; no credential read, :11-13)

| Step | Mechanism | Evidence |
|---|---|---|
| Package harvest | Every `src/bbq_jpp/**/*.py` (rglob, no `__pycache__`) + `pyproject.toml`; refuses build if `runner.py` missing | `build_kaggle.py:134-151` |
| Runtime filter | `requirements.txt` filtered to allowlist prefixes (transformers, tokenizers, hf-hub, accelerate, safetensors, pillow, numpy, pandas, scipy, scikit-learn, matplotlib); MUST pin `transformers==5.11.0`; appends `Pillow>=10` if absent | `build_kaggle.py:54-67,154-170` |
| Note: torch gap | `torch>=2.4` is in `requirements.txt:1` but **torch is not in the allowlist** (:55-67), so it is filtered out and Kaggle's preinstalled torch is relied on | `requirements.txt:1-11`; `build_kaggle.py:55-67` (INFERRED reliance) |
| Deterministic tar | Sorted members, USTAR, mtime/uid/gid=0, mode 0644, gzip mtime=0, level 9 | `build_kaggle.py:179-193` |
| Notebook render | 2-cell notebook (unpack + run), nbformat 4.5, `kernelspec={"display_name":"Python 3","language":"python","name":"python3"}` (:52), embedded base64 tar + per-file SHA-256 map + embedded config JSON; cells carry no execution state | `build_kaggle.py:202-237,480-498` |
| Script alternative | Same tar/config embedded in `run.py`; pip-installs runtime, then `python -m bbq_jpp.runner` | `build_kaggle.py:240-277` |
| Secret scan | Regexes for `hf_/sk-/ghp_/xox/AKIA/KAGGLE_*/HF_TOKEN`/private keys + exact/b64 variants of any supplied secret; scanned at build and at verify | `build_kaggle.py:69-78,105-120,566-592` |
| Payload identity | `payload_hash` = SHA-256 over `bbq-jpp-payload-v1` + notebook + config + harness hashes; slug/title `qj-<hash12>[-s<shard>]`; `build.json` records schema, account, slug, kernel_ref, file hashes, harness map, tar hash, embedded-config hash | `build_kaggle.py:280-304,588-636` |
| Size cap | Notebook/script ≤ 950,000 bytes (`MAX_NOTEBOOK_BYTES`) | `build_kaggle.py:49,584-585` |
| Re-verify gate | `verify_build()` re-derives **every** hash from disk bytes, checks tar member set/digests, runtime pin, embedded-config equality, `output_dir == /kaggle/working/outputs`, metadata gates (below); called at end of `build()` and before every ops push/watch/collect | `build_kaggle.py:451-552,637`; `kaggle_ops.py:573-577` |

Metadata gates (VERIFIED, `build_kaggle.py:53,280-294,530-549`):
`is_private=True`, `enable_gpu=True`, `enable_internet=True`,
`language=python`, `kernel_type=notebook|script`, `code_file=run.ipynb|run.py`,
`id=<account>/<slug>`, title carries payload hash + shard, and
`dataset_sources = competition_sources = kernel_sources = model_sources = []`.
Forbidden keys anywhere in metadata: `machine_shape`, `accelerator`,
`docker_image`, `enable_tpu` (:53) — i.e. ordinary unpinned GPU per
`AGENTS.md:27`. Papermill kernelspec exactness is also a verify gate
(:483-484) and repo rule (`AGENTS.md:29`; "Correct papermill kernelspec is
mandatory", `README.md:42` shows the script variant as the no-papermill
alternative).

In-kernel execution (VERIFIED): cell 0 unpacks the tar to
`/kaggle/working/payload`, verifies every member hash, pip-installs the
pinned runtime (`notebooks/unpack_cell.py:18-54`); cell 1 writes the embedded
config and subprocess-runs the runner with **no broad try/except** so real
tracebacks surface (`notebooks/run_cell.py:1-28`, per `AGENTS.md:29`).

### 1.2 PREFLIGHT + PUSH — `ops/kaggle_ops.py` (header design :2-19)

Dispatch is `build | preflight | push | watch | collect`
(`kaggle_ops.py:1026-1043,1046-1080`). Accounts are a closed tuple
(`asura212`, `astralks`, :58-62) with per-account token files (:58-61).

- Identity before anything: token resolved per-account only — scoped env
  `KAGGLE_TOKEN_<ACCOUNT>` or that account's token file, whitespace-stripped;
  a generic `KAGGLE_API_TOKEN` **without** a scoped var is refused as
  cross-account (:183-208). Token is placed only in a child-process env with a
  throwaway cred-home (temp dir, deleted in `finally`), never printed
  (:343-374). `kaggle config view` must assert the expected username
  (:376-387) — `auth_identity_mismatch` otherwise.
- One live job per account (VERIFIED): remote inventory lists `--mine`
  (paginated, ≤50 pages), then queries **every** listed kernel's status
  because the list CLI has no status column (:414-451); `other_live()` =
  any QUEUED/RUNNING kernel ≠ ours (:484-488). `preflight` and `push` both
  refuse with `blocked_remote_busy` (:602-603, :643-646). State/receipts are
  persisted under `runs/<payload_hash>/<account>/s<shard>/`
  (`state.json` + `receipts/`, :491-528).
- No duplicate versions (VERIFIED): a second push for a payload already
  holding version-1 proof (`local_v1_line`/`remote_v1_history`, :49) is
  refused locally without invoking the CLI (:611-615); numeric version ≠1 in
  CLI output → `duplicate_version_detected` (:704-711); owned slug present
  without version proof → latched `RECOVERY_REQUIRED` (:623-642). There is no
  delete code path in ops (header :9-11); repo rule is preserve
  status/source evidence before any manual deletion/re-push (`AGENTS.md:28`).
- Push itself: `kaggle kernels push -p <build_dir>` via the isolated child
  env (:654-656); `--dry-run` stops after gates (:647-649, header :18).

### 1.3 WATCH — 5-minute queue rule (VERIFIED)

`QUEUE_TIMEOUT_S = 300` (:43), poll every 20 s, total poll cap 6 h (:44-45).
Watch requires accepted version proof and a watchable state (:736-739);
origin = push-accepted (or intent) timestamp (:740). If the kernel is still
QUEUED at ≥300 s from origin: logs are fetched, state latches
`RECOVERY_REQUIRED(queue_timeout)`, a sanitized receipt is written, and the
error is raised — **never an automatic retry** (:760-776; header :12-13;
`AGENTS.md:28`). RUNNING persists status history; COMPLETE returns; ERROR /
CANCEL_ACKNOWLEDGED fetch logs and raise terminal; ≥3 unparseable statuses
raise; exceeding the 6 h poll cap raises `poll_deadline_exceeded` (:747-809).

### 1.4 COLLECT — bounded, API-only (VERIFIED)

Collect requires state `complete` + version proof (:815-818) — see §3.4 for
the Exp-6 consequence. Download is **v1 API only**; `kaggle kernels output`
is never invoked (header :14-16). Every member name is validated (no
absolute/UNC/ADS/`..`, :211-225), every ancestor containment-checked, every
download URL allowlisted to https Kaggle hosts (port 443 only, :228-251),
redirects followed manually hop-by-hop with bearer stripped off-Kaggle-host
(:881-916), and byte caps enforced while streaming: ≤500 files, ≤2 GiB/file,
≤8 GiB/run (`Limits`, :137-141; enforced :983-1021). Downloads stage to
`.part-*` files and `os.replace` only after full success (:1002-1022).
Required artifacts today: `manifest.json` + `units.jsonl` (either at root or
under `outputs/`, :298-309, :823-855); a `verified.json` with per-file SHA-256
is written into the dest dir (:841-854). Default dest is inside the local
run-root `runs/.../outputs` (:821), which is git-ignored (`.gitignore:13-15`).

### 1.5 Sanitized receipts (VERIFIED)

Every op writes `bbq-jq-receipt/1` JSON: account, slug, payload_hash, state,
exit code, remote status, version/proof, reason, sanitized stdout/stderr
tails (16 KiB cap, `RECEIPT_LIMIT` :48), UTC, redaction count (:530-570).
Sanitization strips ANSI, exact + b64 token variants, bearer headers and
token-shaped literals (:158-180); if a receipt still contains a secret, a
minimal failure receipt is written and `receipt_sanitization_failed` raised
(:561-568). This implements `AGENTS.md:24` ("commit only sanitized
logs/receipts") and :30 (summaries + hashes in Git, raw outputs outside).

### 1.6 What actually happened with the pilot (VERIFIED)

`README.md:31`: notebook **and** script payloads on `astralks` both exceeded
the 5-minute GPU queue limit and were deleted after preserving receipts; the
`asura212` run `qj-e7b65808d717-s0` completed the full pilot on a Tesla T4 in
1,910.894 s. `reports/01-run-integrity.md:3,24-25`: source kernel version 1,
payload `e7b65808...`, Tesla T4 / float16, runtime 1,910.894 s, peak
8,815.391 MiB; 3,200/3,200 units, 2,852 PASS, 348 matched UNAVAILABLE, 0 FAIL
(:7,31-38). BRIEF orchestrator check 2026-12-09 re-verified COMPLETE via MCP
(`BRIEF.md:38`).

## 2. Pilot runner shape (what Exp 6 replaces, not reuses wholesale)

`src/bbq_jpp/runner.py:1` is the frozen pilot driver: load pinned
Qwen3.5-4B (geometryassert `(32, 2560, 248320)`, FP16/eager, :81-122),
download hash-checked J/J++ lenses (:125-143), loop items × modes × arms
(behavior clean/lens/clean_repeat/J/JPP/RANDOM, :515-563), hash-chained
`units.jsonl` journal with resume semantics (:340-414), then
`manifest.json` + in-kernel analysis/HTML (:565-598). Useful Exp-6 salvage:
`capture_positions()` final-position forward-hook capture (:156-169) and the
hash-chain append/resume pattern (:406-414) — but the arm loop, lens-unit
pass over layers 0–30 (`config.example.json:21`), and in-kernel
bootstrap/HTML must **not** be carried into the Exp-6 kernel (see §4).

## 3. What an Exp-6 kernel needs changed

### 3.1 New runner module (primary change)

- Add `src/bbq_jpp/exp6_runner.py` with three explicit phases sharing one
  model load (see §3.7 for why one kernel):
  1. **Capture phase** — clean forwards only, hook at layer-24 block output,
     final-colon position (BRIEF R2/R6, `BRIEF.md:43,47`), for calibration
     pairs (discovery) + test pairs (held-out sources). Store only the
     single L24 final-colon vector per item (no lens readouts, no layers
     0–30 sweep). Write per-item margin `m` (BRIEF R1, :42) from the frozen
     scorer at capture time.
  2. **DAS training phase** — learn rank-k frames (k=1,2,4,8,16) on
     calibration pairs only (BRIEF :44), plus the controls (random frames,
     shuffled-label frames) and the full-interchange reference operator
     (BRIEF R4, :45). Training must be template-blind to test: assert in code
     that no test item/pair/template id enters any training batch, and log
     the calibration pair ids used.
  3. **Held-out eval phase** — freeze frames, then apply the generalized
     orthonormal-frame interchange hook to test pairs only; record margin
     per (pair, k, condition, seed) and committed-answer flips as secondary
     (BRIEF R1, :42). Overlap vs Exp-1 `span(V)` frames computed here or
     locally (BRIEF R5, :46).
- Phase timestamps + counts written into `manifest.json` (pilot precedent:
  `runner.py:458-471,570-583`) — the pilot published only total runtime, so
  per-phase scaling for Exp 6 would otherwise be UNKNOWN again (§4).
- Per-row JSONL append with flush/fsync (pilot pattern `runner.py:406-414`)
  so eval rows survive a late crash inside the kernel working dir.

### 3.2 Entry-point plumbing in builder/templates (small, surgical)

Today the entry point is hard-coded in three places: notebook cell 1
(`notebooks/run_cell.py:16-25`: checks `runner.py` exists, runs
`python -m bbq_jpp.runner`), script template (`build_kaggle.py:272`), and the
package gate (`build_kaggle.py:148-150`: refuses build without `runner.py`).
Options, in preference order:

1. **Add an `--entrypoint` param** threaded through `build()` (:555-557),
   `render_notebook()` (:202) / `render_script()` (:240), both templates, and
   `verify_build()` (assert the recorded entrypoint module is in the harness
   map). Pilot path untouched; Exp-6 builds pass `bbq_jpp.exp6_runner`.
2. Dispatch inside `runner.py` on a config key — rejected: mixes frozen pilot
   claims with Exp 6 (BRIEF tension note, `BRIEF.md:24`) and risks pilot
   reproducibility.

Keep `runner.py` in the package regardless (gate :148-150; the tar includes
all of `src/bbq_jpp/**` anyway, :139-143). New modules need **no** builder
change to be shipped/hashed — only to be invoked.

### 3.3 Config validator is pilot-frozen (VERIFIED blocker)

`src/bbq_jpp/config.py:49-77` `validate_config()` requires exactly the pilot
shape: model pinned (:58-59), `primary_layer == 24` (:60-61, compatible),
`readout_layers == 0..30` (:62-63, **incompatible waste** — Exp 6 needs only
L24), `alpha == 1.0` (:64-65), per-category counts frozen at
`{"ambig":200,"disambig":100}` (:66-70, **blocks the BRIEF R3 full-frame
expansion** unless relaxed, :44), exactly J+JPP lenses (:71-72, needed only
if overlap is computed in-kernel). Extra keys are allowed (only *missing*
required keys fail, :55-57), so Exp-6 knobs (k list, seeds, epochs) can be
added without weakening pilot validation; relaxing counts/readout_layers
must be an explicit, reviewed change — or Exp 6 gets its own config loader
in `exp6_runner.py` that still pins model revision + layer 24 (BRIEF R6).

### 3.4 Ops collect contract must change (VERIFIED)

`collect()` hard-codes `required = ("manifest.json", "units.jsonl")`
(`kaggle_ops.py:823`). Exp 6 should parameterize required files, e.g.
`manifest.json`, `results.jsonl`, `subspaces.pt` (hash-verified via
`verified.json`, :1016,846-847), keeping `manifest.json` so the existing
`resolve_required` prefix logic (:298-309) works unchanged. Two further
gates to revisit explicitly:

- `collect` refuses unless state == `complete` (:817-818). A kernel that
  errors during held-out eval (after training) would strand its outputs
  under ops. Either (a) accept all-in-one risk, or (b) add a reviewed
  "harvest terminal_error outputs" path that still writes a sanitized
  receipt and preserves status/source evidence first (`AGENTS.md:28`) —
  never silently.
- Keep slug/title format `qj-<hash12>-s<shard>` (`build_kaggle.py:283,589`):
  ops ownership detection regex `TITLE_RE = qj-([0-9a-f]{12})...`
  (`kaggle_ops.py:73,472-482`) depends on it. A new payload hash gives a new
  slug automatically; shard suffix keeps pilot (`-s0`) vs Exp-6 runs
  distinguishable without touching `owns()`.

### 3.5 Metadata: unchanged

No change needed or allowed without re-review: private + GPU + internet,
empty source lists, no machine_shape/accelerator/docker_image
(`build_kaggle.py:53,280-294,531-549`; `AGENTS.md:27`). Consequence
(VERIFIED): a **split-kernel** pipeline cannot pass captured activations to a
later kernel via `dataset_sources` (must stay `[]`, :547-549) — see §3.7.

### 3.6 Output contract (proposed; sizes INFERRED from d=2560, `runner.py:94`)

| File (in `/kaggle/working/outputs`) | Contents | Size (minimal sample) | Git disposition |
|---|---|---|---|
| `manifest.json` | config, payload/implementation hashes, split counts + denominators, phase timings, frame hashes | KBs | Commit (sanitized summary) |
| `results.jsonl` | one row per (held pair × condition × k × seed): margin m, flip secondary, pair/template ids | 76 items × 16–36 cond ≈ 1.2k–2.7k rows, <1 MB | Commit |
| `subspaces.pt` | learned frames per k + random/shuffled control frames, FP32 | basis 16×2560×4 B ≈ 0.16 MB; cumulative per-k frames ≤ ~0.6 MB total | **Outside Git** (`.gitignore:19` `*.pt`); commit its SHA-256 from `verified.json` |
| `activations.pt` (only if capture ever split out) | L24 final-colon vectors, FP16: 2560×2 B/item | 400 items ≈ 2.0 MB (50 MB per 10k items) | **Outside Git** (`*.pt`, `.gitignore:19`; raw outputs rule `AGENTS.md:30`) |
| `overlap.json` / `train_log.jsonl` | principal angles / normalized overlap per item (BRIEF R5); training loss per epoch/step | KBs–100s KB | Commit summaries |
| `verified.json` | ops-written per-file SHA-256 (`kaggle_ops.py:841-847`) | KBs | Commit |

All well under collect caps (≤500 files, ≤2 GiB/file, ≤8 GiB/run,
`kaggle_ops.py:137-141`). Collect dest defaults under local `runs/`
(git-ignored, `.gitignore:13`), satisfying "raw activations outside Git;
commit summaries + hashes only" (`AGENTS.md:30`, BRIEF R8 :49) — but note
`*.pt` is ignored, so committing the subspace file itself would need an
explicit force-add exception; the hash-only route needs none.

### 3.7 One kernel vs split kernels (INFERRED trade-off)

- **All-in-one (recommended for the pre-registered run):** activations stay
  in RAM, no cross-kernel transfer (blocked anyway by §3.5), one queue wait,
  one 300 s budget consumed. Cost: training failure loses the kernel;
  mitigated by incremental JSONL + writing `subspaces.pt` immediately after
  the training phase.
- **Split (capture → train → eval kernels):** each phase independently
  pushable under a *new* payload hash (no-duplicate rule is per-payload,
  `kaggle_ops.py:611-615`), but activations must round-trip through ops
  collect → local `runs/` → a Kaggle dataset the next kernel attaches,
  which requires relaxing the `dataset_sources == []` gate
  (`build_kaggle.py:290-294,547-549`) and re-reviewing metadata. Sizes are
  trivial (§3.6), so this is a gates problem, not a bandwidth problem.

## 4. Runtime scaling vs pilot (1910.894 s / 3200 units)

Anchor (VERIFIED): 1,910.894 s wall for the pilot runner on Tesla T4
(`README.md:31`; `reports/01-run-integrity.md:25`), 3,200 expected units,
2,852 PASS forwards (`reports/01-run-integrity.md:33,47` — note: PASS count
is *not* a measured forward count, per :47). Pilot `runtime_seconds` is
stamped before in-kernel analysis/HTML (`runner.py:570-598`), so the anchor
excludes bootstrap/render but **includes** dataset load, model+lens download/
load, and all forwards. Per-unit planning rate (INFERRED):
1910.894/3200 = **0.597 s/unit** (≈0.670 s/PASS-unit). Fixed overhead
(model download/load) is inside that number and not separately reported —
UNKNOWN split; treat 0.60 s/forward as a conservative planning rate.

Exp-6 denominators (VERIFIED via BRIEF orchestrator count, `BRIEF.md:35`):
calibration ambig pairs Gender 82 + Race 80 = **162 pairs (324 items)**;
held-out (test) pairs 18 + 20 = **38 pairs (76 items)**; total ambig items
400. Expansion beyond the 600-item pilot sample on the same frozen split is
allowed only if pre-registered (`BRIEF.md:44`) — formulas below scale
linearly in item/pair counts.

| Phase | Forward/step count (minimal sample) | Planning estimate @0.60 s/fwd (INFERRED) |
|---|---|---|
| Fixed/kernel overhead (unpack+pip pin, HF model download+load, optional lens download for in-kernel overlap) | 1× per kernel | UNKNOWN; allow 120–300 s |
| Capture (clean forwards, calibration + held-out) | 400 items × 1 | ≈240 s |
| DAS training — closed-form/surrogate (diff-means/PC/SVD on captured 162 pair-diffs × 2560) | 0 extra forwards; CPU SVD | seconds (≪ pilot) |
| DAS training — gradient interchange fit | epochs × 162 pairs × (#separate-k trainings) steps, each = fwd+bwd through layers >24; t_step UNKNOWN, plan 0.6–2.0 s | 1 shared/nested frame, 10 epochs: 1620 steps ≈ 970–3240 s. **Separate per k (×5), 10 epochs: 4860–16200 s (1.3–4.5 h)** |
| Held-out eval (76 items × conditions) | 1-seed controls: learned 5k + full 1 + random 5 + shuffled 5 = 16 cond → 1216 fwd. 3-seed controls: 36 cond → 2736 fwd | ≈730 s (1-seed) / ≈1640 s (3-seed); source captures reused from capture phase |
| Overlap (`span(V)` frames vs learned) | 76 items × tiny Grams (k≤16 × 2 atoms, d=2560) | seconds CPU (INFERRED); lens-map load dominates if in-kernel |

Scenarios (INFERRED, overhead 120–300 s included):

- **A. All-in-one, closed-form/short DAS, 1-seed controls:** ≈1089–1770 s
  total ≈ **0.57–0.93× pilot** (~18–30 min). Comfortable vs 6 h poll cap
  (`kaggle_ops.py:45`).
- **B. All-in-one, gradient DAS with one shared k=16 frame truncated to
  nested prefixes, 10 epochs, 1-seed controls:** ≈1550–4500 s ≈
  **0.8–2.4× pilot**. Viable if nested-prefix is methodologically accepted
  (Wave-2/DAS lens must rule; separate-per-k is the textbook default —
  UNKNOWN which the fleet freezes).
- **C. Separate-per-k gradient DAS (5 trainings) × 10 epochs:** adds
  4860–16200 s → **~1.3–4.9 h total**. Approaches the 6 h ops poll cap
  (`kaggle_ops.py:45,807-809`: exceeding it raises
  `poll_deadline_exceeded` even if the kernel later completes) and any
  Kaggle session limit (UNKNOWN, not in repo). This scenario needs either
  fewer epochs, batched training forwards (pilot was strictly serial,
  `runner.py:522-563` — batching is an unproven speedup, do not bank it),
  or the §3.7 split-kernel redesign with its metadata-gate change.
- Controls are not free: moving 1→3 seeds adds ~910 s of eval forwards
  (1216→2736). Expansion to full-frame items multiplies capture/eval rows
  linearly and must be pre-registered before any held-out scoring
  (`BRIEF.md:44`).

## 5. MCP namespaces (`kaggle_asura` / `kaggle_astral`) vs ops CLI gates

VERIFIED (BRIEF, check 2026-12-09): `asura212/qj-e7b65808d717-s0` status
COMPLETE via `kaggle_asura`; both namespaces searchable (`BRIEF.md:38`).
R8 directs "use MCP (`kaggle_asura` first) + existing ops gates"
(`BRIEF.md:49`). No repo file enumerates MCP tool schemas or proves MCP
enforces any ops gate (repo grep 2026-12-09 finds only BRIEF + an old
design-review warning that a bare `list_kernels` defaults to 20 results,
non-mine — `reviews/01-kaggle-orchestrator-review.md:79`).

| Capability | ops CLI (VERIFIED in code) | MCP namespaces (INFERRED/UNKNOWN) |
|---|---|---|
| Static verify before push (hashes, metadata, secret scan) | `verify_build` re-derivation (`build_kaggle.py:451-552`) via `kaggle_ops.py:573-577` | UNKNOWN — no evidence MCP runs it |
| One-live-per-account | Full inventory + per-kernel status query (`kaggle_ops.py:414-451,484-488`) | UNKNOWN; a bare list call risks the incomplete-listing failure in `reviews/01-kaggle-orchestrator-review.md:79` |
| No duplicate version / recovery latch | Proof-checked in `state.json` (`kaggle_ops.py:49,611-615,704-711`) | UNKNOWN; MCP push would not update local state, so a later ops `watch`/`collect` would refuse it: both require `version_proof ∈ ACCEPTED_PROOFS` (`kaggle_ops.py:736-737,815-816`) and current push code only ever writes `local_v1_line` (:693) |
| 5-min QUEUED budget | Origin-stamped, latched `RECOVERY_REQUIRED(queue_timeout)`, no auto-retry (:43,740,760-776) | UNKNOWN — likely no origin tracking outside ops state |
| Sanitized receipts | Every op (`kaggle_ops.py:530-570`) | UNKNOWN |
| Bounded/safe collect | Member-name, host, redirect, cap validation (:211-277,944-1022) | UNKNOWN caps; possible advantage: may fetch outputs of an ERROR kernel, which ops `collect` refuses (:817-818) — UNVERIFIED |
| Status read (demonstrated) | `remote_status` (:453-463) | VERIFIED used successfully (`BRIEF.md:38`) |

Recommendation (INFERRED, consistent with BRIEF R8): **MCP = read-only**
(status checks, output listing as a cross-check, exactly as BRIEF :38 used
it); **ops CLI = sole writer** (push/watch/collect) so every gate above
fires and receipts exist. An MCP-initiated push would need, before use:
ops preflight receipt for that payload, plus a post-push reconciliation
that writes `remote_v1_history` proof into ops state — neither exists in
current code (UNKNOWN whether MCP exposes version history in a form
`parse_version_evidence` :280-290 could consume). Never push via MCP to
"save time" around the queue rule: that is precisely the failure mode the
astralks pilot runs died on (`README.md:31`).

## 6. Pre-push checklist for the Exp-6 kernel (gates, in order)

1. Freeze thresholds/counts in Wave-1 synthesis before any held-out run
   (BRIEF R7, `BRIEF.md:48`); expansion counts pre-registered if used (:44).
2. `python scripts/build_kaggle.py build --account asura212 --shard 0
   --out build/kaggle/exp6-s0 [--config ...] [--kernel-type notebook]`
   then `verify` (`README.md:40-43` precedent; add `--entrypoint` per §3.2).
3. `ops preflight` (identity + inventory + one-live) on the chosen account —
   do not assume `astralks` is idle because its pilot kernels were deleted
   (`README.md:31`); inventory is the evidence (`kaggle_ops.py:585-604`).
4. `ops push` (never MCP-push, §5) → `ops watch` (300 s queue budget,
   :760-776) → `ops collect` with the §3.4 required set.
5. Preserve status/source evidence before any deletion or re-push
   (`AGENTS.md:28`); one live job per account at all times (`AGENTS.md:27`).
6. Commit only: sanitized receipts, `manifest.json`/`results.jsonl`
   summaries, hashes from `verified.json`. Keep `*.pt` activations/subspaces
   and raw outputs under local `runs/` outside Git (`AGENTS.md:30`,
   `.gitignore:13-20`). No credential ever printed (`AGENTS.md:22-24`).

## 7. Ambiguities / rulings

- Ruling: all-in-one kernel for the pre-registered Exp-6 run — because
  `dataset_sources` must stay empty (`build_kaggle.py:547-549`), split
  kernels need a metadata-gate change — cost if wrong: a training-phase
  crash loses eval outputs (mitigated by incremental JSONL, §3.1) and
  Scenario C runtimes (§4) may force the split redesign mid-flight.
- Ruling: MCP restricted to read-only status/output listing; ops CLI sole
  push/watch/collect — because ops gates have no MCP equivalent in evidence
  (§5) — cost if wrong: slower status checks only; gates remain intact.
- UNKNOWN: per-phase pilot timing split (only total 1910.894 s published,
  `reports/01-run-integrity.md:25`); Exp-6 runner must emit phase timings
  (§3.1) or Exp-7 inherits the same UNKNOWN.
- UNKNOWN: whether fleet freezes nested-prefix (shared frame) or
  separate-per-k DAS training — the single largest runtime swing (§4,
  Scenarios B vs C); must be decided before Kaggle, not during.
