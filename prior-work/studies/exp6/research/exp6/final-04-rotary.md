# FINAL AUDIT 04 — downstream rotary `position_embeddings` (per-item + batched `[B,T]` ids), fail-closed paths

Check date: 2026-12-12. Scope: `src/bbq_jpp/downstream.py` rotary computation and every
fail-closed path around it; `tests/test_downstream.py` rotary coverage; production callers
(`das_train.py`, `exp6_runner.py` — grep VERIFIED: no rotary/`position_embeddings` handling
there, all computation is internal to `downstream.py`). Read-only audit; no code changed this
session (probes executed in-process only). Local transformers **5.12.1**; Kaggle pins 5.11.0 —
5.11.0 rotary/mask semantics remain **UNKNOWN** locally (as already flagged at
`downstream.py:14-15,63-65`).

## Verdict

**No BLOCKING or MAJOR production-reachable defect found.** Rotary computation is VERIFIED
correct in both paths, and every production-reachable fail-closed path (missing rotary,
exploding rotary, non-pair return, non-finite return, required-parameter guard) fires
*before any downstream block is called*, in both the per-item and batched reruns (probe
VERIFIED, §3). Remaining issues are MINOR fail-open validation gaps in the exported
`compute_position_embeddings` helper (returned-pair shape/dtype, ids batch/value validation)
that are unreachable from the three production call sites, plus committed-test coverage gaps
for the batched fail-closed cells. Details in §4.

## 1. Computation — per-item vs batched (VERIFIED)

| Aspect | Per-item `rerun_fixed_margin` | Batched `rerun_fixed_margins_batched` |
|---|---|---|
| ids built | `arange(T)` `[1,T]` long on head device (`downstream.py:1035`) | `arange(T_max).expand(B,T_max).contiguous()` `[B,T_max]` (`:1353-1358`); ragged rows seen by blocks probe-VERIFIED `[[0..5],[0..5],[0..5]]` for `T=[6,4,5]` |
| pair built | once, before block loop & before `fp32_l2norm_context` (`:1051-1061`) | once, inside the single `fp32_l2norm_context`, before block loop (`:1312,1360-1364`) |
| need decision | `requires` = any required `position_embeddings` param; `wants` = any present (`:1044-1050`) | same scan; `needs_rotary = requires or (wants and rotary resolves)` (`:1298-1307`) |
| call | `rotary(x_fp16[B=1,T,d], ids[1,T])` (`:669`) | `rotary(x_fp16[B,T_max,d], ids[B,T_max])` |
| reuse | same pair to all downstream blocks (`:1083`) — mirrors native single build | same pair to all blocks (`:1384`) |

Real-class equivalence (transformers 5.12.1, probe VERIFIED this session on a tiny
`Qwen3_5ForCausalLM`, `head_dim=16`, rotary dim 4, fp16): rotary at `model.model.rotary_emb`
called with `[B,T]` arange rows returns cos/sin **exactly equal** (`torch.equal`) to the native
`[3,B,T]` mRoPE-copies call, and `[1,T]` broadcast-equals both. Native `Qwen3_5TextModel`
builds `arange(...).view(1,1,-1).expand(4,B,-1)`, takes `text_position_ids = position_ids[0]`,
and calls `self.rotary_emb(hidden_states, position_ids)` once (source inspected). Upstream
`Qwen3_5TextRotaryEmbedding.forward` expands 2-D ids to 3 identical copies internally and
returns `cos/sin.to(x.dtype)` — so the shim's fp16 `x` gives fp16 pairs matching Tier-1.
Ragged-pad safety of continuing pad ids (`:1350-1352,1144-1149` claim): pad keys are masked
in full-attention (`_padded_causal_attention_mask`, key `< T_i`), pad query rows are never
gathered (`:1407`), and GDN blocks do not consume rotary — consistent with
`tests/test_downstream.py:1810` (real-class ragged `seqs=[5,8,6,8]`, margins+grads vs
per-item; run status §5).

## 2. Resolution (VERIFIED)

`_ROTARY_PATHS` (`downstream.py:581-589`) searched in order via `_find_rotary` (`:592-597`),
first callable wins. Production wrapper (`AutoModelForCausalLM`, `runner.py:96`) resolves at
path 1 `model.rotary_emb` (= text-model rotary; probe message confirms), multimodal wrapper
at path 2 `model.language_model.rotary_emb`. No-fallback-on-first-hit is safe-direction
(Finding F4).

## 3. Fail-closed matrix (probe VERIFIED this session)

Toy-model probes (`tests/test_downstream.py` fixtures, in-process):

| Cell | Per-item | Batched |
|---|---|---|
| required blocks + rotary deleted | `DownstreamError` "no usable rotary…", block calls `[0,0]` | `DownstreamError`, calls `[0,0]` |
| required blocks + exploding rotary | `DownstreamError` "rotary boom (fail closed)", calls `[0,0]` | `DownstreamError`, calls `[0,0]` |
| optional-only blocks + rotary deleted | succeeds, kwarg **omitted** (`saw=False`) | succeeds, kwarg omitted (`saw=False`, redo probe) |
| optional-only + exploding rotary present | `DownstreamError` before blocks (stricter than omit — correct) | `DownstreamError` |
| `_block_kwargs` required + `pair=None` (bound params) | `DownstreamError` (`:923-927`, second defence) | same code path |
| direct: NaN rotary / 3-tuple return | `DownstreamError` (`:676-690`) | — (shared helper) |
| direct: ids length mismatch / 3-D ids / hidden dim∉{2,3} / `T=0` | `DownstreamError` (`:635-658`) | — |

Existing committed tests cover the per-item missing/exploding cells
(`tests/test_downstream.py:650-665`, incl. blocks-never-invoked assertion `:657-658`) and the
happy paths (`:593-618,621-647,1288-1310`). Batched fail-closed cells are **not** in the
committed suite (Finding F6) — probe-verified only.

## 4. Findings (all MINOR; none production-reachable today)

- **F1. Returned pair shape/dtype/device unvalidated** (`downstream.py:676-691` checks only
  tuple/list, len 2, tensors, finite). Probe VERIFIED: a fake rotary returning `[1,1,D]` for
  `[1,4,D]` / `[3,5,D]` inputs passes `compute_position_embeddings` *and both reruns*,
  broadcasting silently into blocks (batched wrong-shape margins exactly equalled the
  no-rotary margins — zero angles everywhere, no error). Complex cos also passes
  (`.float()` discards imaginary part with a warning); int cos passes. Unreachable in
  production: the real rotary's output shape follows the supplied ids and dtype follows
  `x.dtype` (source VERIFIED), and all call sites supply correctly-shaped ids. Fix direction:
  require `cos.shape == sin.shape`, leading dims `== (resolved_ids.shape[0], seq_len)`,
  floating dtype, device `== x.device` (rotary dim itself is config-dependent — leave free).
- **F2. ids batch dimension never checked against hidden `B`** (`:644-659`). Probe VERIFIED:
  default ids for `B=3` hidden are `[1,T]` (real rotary returns `[1,T,dim]`); supplied
  `[2,T]` ids for `B=3` hidden return `[2,T,dim]` silently. Numerically benign for the
  production uniform-arange rows (broadcast-equal, §1), and unreachable from production
  (per-item `B=1` `:1035`; batched explicit `[B,T_max]` `:1353-1358`; grep VERIFIED those plus
  the dead wrapper are the only src call sites). Direct-API footgun only.
- **F3. ids values unvalidated** (`:651` `.to(dtype=long)`): negative ids accepted, float ids
  silently truncated, bool cast — all probe VERIFIED. Production ids are `arange` long ≥ 0
  only. Fix with F1/F2: require integral dtype (or document truncation) and `>= 0`.
- **F4. First-callable-wins, no path fallback** (`:592-597`; known since r3-r4 m5): probe
  VERIFIED an exploding rotary at path 1 shadows a good one at path 6 — fails closed with
  `DownstreamError`, never silently wrong. Robustness only; production layouts have exactly
  one rotary.
- **F5. `**kwargs`-only block signatures receive no `position_embeddings`** (probe VERIFIED:
  kwargs-only toy block saw `{}`): `_forward_params` drops `VAR_KEYWORD` (`:864-867`) and the
  scan only sees explicit params. Real `Qwen3_5DecoderLayer` has an explicit *required*
  `position_embeddings` (5.12.1 VERIFIED, r3-v2 §1b), so production is unaffected; the 5.11.0
  signature remaining **UNKNOWN** is the only residual risk, and failure there is loud
  (missing-arg error inside the block), not silent-wrong.
- **F6. Committed-test coverage gaps:** no batched+missing-rotary, batched+exploding-rotary,
  non-pair/non-finite-return, or wrong-shape-return tests (per-item/direct cells exist,
  `tests/test_downstream.py:621-665`). Code is shared (`compute_position_embeddings`) except
  the mirrored need-decision (`:1044-1061` vs `:1298-1307`), which could drift. Probe §3
  covers the batched cells manually today.
- Cosmetic: `_build_position_embeddings` (`:879-883`) is dead code (grep VERIFIED: definition
  only, no callers in src).

## 5. Test run this session

PENDING_AT_DRAFT — updated on completion of the targeted subset
(`test_compute_position_embeddings*`, required-posemb rerun, batched-rotary kwargs,
padded toy var-T, padded real-class var-T).

## Bottom line

Rotary pair computation and fail-closing are VERIFIED sound for the production paths in both
reruns: real pairs built once from the model's own rotary, correct `[1,T]` / `[B,T]` ids,
never `None` into a required parameter, and every failure raises `DownstreamError` before any
downstream block runs. The six MINOR items above are validation-hardening and test-coverage
gaps in the exported helper, not defects reachable by the pinned runner today; 5.11.0
equivalence remains **UNKNOWN** until measured on the Kaggle stack.
