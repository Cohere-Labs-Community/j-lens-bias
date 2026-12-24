# AUDIT 17 — Pre-existing pilot dependency surface

Check date: 2026-12-09. Scope: read-only source audit; no subagents and no source/test edits. Repository HEAD: `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`; baseline: `7caa069da26d17dde109444a8823dc4e66fb9faf`.

Evidence labels: **VERIFIED** = observed in code or reproduced by a local probe; **INFERRED** = consequence of cited code; **UNKNOWN** = not established by this audit.

## Verdict

**PASS with inherited constraints; no current Exp6 misuse found in the reviewed call paths.** The six named pilot interfaces contain latent batch/layout/lifecycle assumptions, but Exp6 either avoids the defective helper or uses the interfaces within their actual contracts. The principal inherited correctness hazard is `score_letters` silently accepting a multi-row `[B,S]` tensor while returning only row 0; current Exp6 call sites are batch-1. The principal inherited provenance gap is that the tokenizer hash is checked on one downloaded file but the tokenizer is loaded through a separate `from_pretrained` resolution.

`capture_positions` is **not a live Exp6 runtime dependency**. It is a design reference only: Exp6 capture code uses `resolve_blocks` and cloned CPU tensors instead (`src/bbq_jpp/frame_interchange.py:598-665`; `src/bbq_jpp/downstream.py:262-344`).

## Baseline immutability — VERIFIED

Command:

```text
git diff --exit-code 7caa069..HEAD -- src/bbq_jpp/runner.py src/bbq_jpp/lenses.py src/bbq_jpp/editing.py src/bbq_jpp/prompts.py src/bbq_jpp/data.py src/bbq_jpp/analysis.py src/bbq_jpp/visualize.py src/bbq_jpp/config.py
```

Result: exit 0, no diff output. The eight pilot dependency files are unchanged between baseline `7caa069` and HEAD `cbdaa6a`.

Current normalized Git blob IDs:

| File | Blob ID |
|---|---|
| `runner.py` | `495eff1e59b70ce1c5151a08d9785243faeecdfd` |
| `lenses.py` | `19ae41fb51e4003c232e9b5e9ae49b9d36eed8f5` |
| `editing.py` | `eea09445d6b5ba14bfc5747d9facfc17acac2b9a` |
| `prompts.py` | `be5d7dd714d7862537caca55efecc285a42f052e` |
| `data.py` | `04f67c527a9d6738443686c6be80767c794668ca` |
| `analysis.py` | `f1897edd2a2da0b0adc662cb168fe21932e86064` |
| `visualize.py` | `7a5a1161f73cd12a431aab6168ea7a5a500998fe` |
| `config.py` | `65163e271be2c49a127c2d74acf05fd62ba8e7ce` |

## (a) Pilot defects / risks inherited by Exp6

### P1 — `score_letters` silently scores only the first batch row (MEDIUM, latent)

**VERIFIED.** `src/bbq_jpp/prompts.py:106-114` accepts any rank-2 tensor, not only `[1,S]`, but reads `.logits[0, -1]`. Thus `[B,S]` with `B>1` returns a score for row 0 and silently discards the other rows. A direct probe with two rows whose last-position winners were different letters returned row 0's winner (`A`, probability ≈0.99991), not an error or a batch result.

**Inherited exposure:** Exp6 currently constructs `[1,T]` tensors in capture/evaluation (`frame_interchange.py:584-595`; `downstream.py:291-301`) and Tier-1 normalization requires prompt tensors of that form (`das_train.py:1468-1469`). No active misuse found. This becomes a serious correctness bug if future optimization introduces tensor batching without changing the scorer.

### P2 — `capture_positions` has layout, lifetime, and cleanup defects (LOW–MEDIUM, avoided)

**VERIFIED.** `src/bbq_jpp/runner.py:157-169`:

- hardcodes `model.model.layers` rather than `resolve_blocks`;
- stores `tensor[0, position, :].detach()`, a view retaining the full live block output;
- has no rank/range/output-type validation beyond tuple unwrapping;
- registers hooks before entering `try`, so a partial registration failure can leak earlier handles;
- overwrites the same dictionary entry on every forward while installed.

**Inherited exposure:** none in current Exp6 runtime. Exp6's `capture_final_colon` and `capture_h24_full` explicitly resolve blocks, validate `[1,S,d]` and position/length, clone to CPU, and remove the hook in `finally` (`frame_interchange.py:621-656`; `downstream.py:288-333`). Reusing the pilot helper verbatim would regress these protections.

### P3 — Single-position / batch-1 coupling is an API constraint, not a general batching contract (MEDIUM, respected)

**VERIFIED.** `score_letters` reads `[0,-1]` (`prompts.py:114`); `capture_positions` reads `[0,position]` (`runner.py:163`); `_BlockHook._resolve_position` produces one index and `_transform` applies it to every batch row (`editing.py:256-290`). Negative `-1` means the final row of the whole tensor, which is unsafe under right padding.

**Inherited exposure:** current Exp6 is deliberately unpadded batch-1. Capture/evaluation pass explicit `len(prompt_ids)-1`; Tier-1 items default to `-1` (`das_train.py:1459,1526-1528`) but originate from scaffold-checked prompts whose last tokens are exactly `Answer:` (`frame_interchange.py:586-593`; `downstream.py:291-300`). No current misuse found. Variable-length padded batching would require per-row positions and masks and is not compatible with these interfaces as written.

### P4 — `score_letters` is inference-only (`@torch.no_grad`) (LOW if respected)

**VERIFIED.** `src/bbq_jpp/prompts.py:102-126` is decorated `@torch.no_grad()` and returns Python floats/lists. It cannot train a DAS basis.

**Inherited exposure:** none. Exp6 uses it only for clean/evaluation scores (`frame_interchange.py:647-651,851-856`; `downstream.py:326-330`). Tier-1 training instead runs `_tier1_logits` and a differentiable margin without `no_grad` (`das_train.py:1499-1539,1662-1680`). Using `score_letters` inside training would silently detach the objective; current code does not.

### P5 — Eager attention is an operational/numerical risk, not itself a defect (MEDIUM runtime risk)

**VERIFIED.** The pilot loader fixes `attn_implementation="eager"`, FP16, CUDA, eval mode, and frozen parameters (`runner.py:81-122`). Native `model(input_ids=..., use_cache=False)` constructs the model's own causal masks; the eager setting does not make the native full-model path bidirectional. Exp6's direct Tier-2 downstream shim initially had a separate mask bug, but current code supplies explicit 4-D causal masks to full-attention blocks and 2-D all-ones masks to linear blocks (`downstream.py:465-533,738-755`).

**INFERRED.** Eager attention is slower and materializes more attention workspace than fused alternatives; this matters for Exp6's large forward count but does not alter the defined intervention. Numerical equivalence of the shim to the native path on the real 4B model remains **UNKNOWN** here; tiny-model tests/reviews are not a substitute for the real-model G-EQ gate.

### P6 — Tokenizer hash provenance is weaker than the returned hash suggests (LOW)

**VERIFIED.** `runner.py:84-91` downloads and hashes `tokenizer.json` under `cache_dir`, then calls `AutoTokenizer.from_pretrained(repo_id, revision=...)` without `local_dir=cache_dir`. The returned `tokenizer_hash` therefore authenticates the downloaded file, not necessarily the exact file set/object used by `from_pretrained`.

**INFERRED.** Risk is low because model revision is pinned (`config.py:9-12`) and Exp6's summary records that revision, but a cache/remote-resolution discrepancy would not be detected by the hash check. This is a pre-existing pilot provenance defect, not Exp6 misuse.

### P7 — `official_unit_atoms` returns normalized columns, not an orthonormal frame (LOW if consumed correctly)

**VERIFIED.** `lenses.py:352-375` computes no-gain `J^T u_t`, rejects non-finite/zero atoms, and normalizes each column independently. It does not orthogonalize columns.

**Inherited exposure:** none in current Exp6. `build_overlap_frames` QR-orthonormalizes for span metrics while preserving raw atoms separately for cone calculations (`exp6_runner.py:1499-1523`). Feeding raw atoms directly to an orthonormal-frame interchange hook would be misuse; no such call was found.

### P8 — `_BlockHook` is a private API with stateful diagnostics (LOW maintainability)

**VERIFIED.** `_BlockHook` is absent from `editing.__all__` (`editing.py:38-47`) yet is imported by Exp6 modules (`das_train.py:77`; `downstream.py:97`; `frame_interchange.py:72`). It installs in the constructor, edits every forward while installed, and retains `block_output` (`editing.py:207-244,276-292`).

**Inherited exposure:** current callers remove hooks in `finally` and issue one intended forward per installation. This is a coupling risk for future pilot refactors, not a current correctness failure.

## (b) Exp6 misuse

**None found in the reviewed dependency call paths.** Specifically:

| Potential misuse | Current disposition |
|---|---|
| Calling `score_letters` on a padded/multi-row batch | Not found; all live paths are `[1,T]`. |
| Using `score_letters` for gradient training | Not found; Tier-1 uses differentiable logits/margin. |
| Reusing `capture_positions` and retaining views | Not found; Exp6 capture helpers clone to CPU and use `resolve_blocks`. |
| Editing a non-final/padded position | Not found; capture/eval use explicit final-colon index; Tier-1 `-1` is protected by scaffold checks. |
| Treating raw official atoms as orthonormal | Not found; span and cone paths are separated. |
| Running extra forwards while an edit hook is installed | Not found in the reviewed scoring paths; hooks are removed in `finally`. |
| Assuming eager direct block calls need no mask | Fixed in current Exp6 shim; explicit masks are supplied. |

## Residual limits

- **UNKNOWN:** real 4B Kaggle numerical equivalence, memory headroom, and runtime under eager attention were not measured by this audit.
- **UNKNOWN:** no held-out Exp6 artifacts were evaluated.
- Existing repository changes under `reports/` were present before this audit and were not touched.
