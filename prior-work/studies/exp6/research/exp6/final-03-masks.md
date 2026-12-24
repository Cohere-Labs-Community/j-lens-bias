# FINAL AUDIT lens 03 — `downstream.py` causal/padding masks per block type vs installed transformers `modeling_qwen3_5`

- **Date:** 2026-12-12. **Mode:** read-only source audit (no code changes, no subagents).
- **Local code:** `D:\test2\src\bbq_jpp\downstream.py` (read in full, 2029 lines).
- **Upstream (installed):** `C:\Users\AstralK\AppData\Local\Programs\Python\Python314\Lib\site-packages\transformers\models\qwen3_5\modeling_qwen3_5.py`
  and `...\transformers\masking_utils.py`.
- **Installed version:** `transformers 5.12.1` — VERIFIED by `import transformers` in this session
  (`__file__` = the site-packages path above). Repo/runtime pin is **5.11.0**
  (`pyproject.toml:12`, `requirements.txt:2`, `scripts/build_kaggle.py:62`) — see F5.
- **Tests:** test code inspected in `tests/test_downstream.py`; a targeted pytest re-run was
  aborted by a server restart and is **not** claimed as executed here. Execution claims below
  rest on source inspection; test existence/coverage is cited by line.

## Verdict

**PASS vs installed transformers 5.12.1, for both the per-item and the batched right-padded
paths, for both block types.** Routing, mask forms, dtypes, and the `None`-equivalences all
match the installed interfaces. Residual risks are (a) pinned-5.11.0 parity, which is UNKNOWN
and already flagged in-code, and (b) two LOW robustness notes on unreachable-by-default paths.

## Per-block-type contract (installed 5.12.1) vs `downstream.py`

Installed routing facts:

- `Qwen3_5DecoderLayer.__init__` sets `self.layer_type = config.layer_types[layer_idx]` and
  exactly one token mixer: `linear_attn = Qwen3_5GatedDeltaNet` for `"linear_attention"`,
  `self.self_attn = Qwen3_5Attention` for `"full_attention"`
  (`modeling_qwen3_5.py:760-764`). Its `forward` (`:769-799`) forwards the *same*
  `attention_mask` argument to whichever mixer exists (`:783-799`).
- `Qwen3_5TextModel.forward` builds one `causal_mask = create_causal_mask(...)` (`:1188-1194`)
  and one `linear_attn_mask = _update_linear_attn_mask(attention_mask, past_key_values)`
  (`:1195`), then per layer passes `layer_mask = linear_attn_mask if layer_types[i] ==
  "linear_attention" else causal_mask` (`:1200-1206`).
- Full attention under the pinned eager backend: `eager_attention_forward` adds the mask
  **only if it is not `None`** (`:634-635`) and never consults `Qwen3_5Attention.is_causal`
  (`:656`). Hence `attention_mask=None` at a full block = bidirectional. The runner pins
  `attn_implementation="eager"` (`src/bbq_jpp/runner.py:101`), VERIFIED.
- `create_causal_mask` (eager interface) materialises a 4-D float mask via `eager_mask`
  (`masking_utils.py:566-634`): `[B, 1, q, kv]`, `0` where allowed, `torch.finfo(dtype).min`
  where not (`:631-633`), with `dtype = inputs_embeds.dtype` (`:958,1010`). Causal pattern is
  `key <= query` (`causal_mask_function`, combined with the 2-D padding mask in
  `sdpa_mask:527-528`).
- GatedDeltaNet consumes `attention_mask` only through `apply_mask_to_padding_states`
  (`modeling_qwen3_5.py:205-214`, called first in `Qwen3_5GatedDeltaNet.forward:444`):
  a **2-D** `[B, T]` mask; the multiply `hidden * mask[:, :, None]` runs only when
  `mask is not None and mask.shape[1] > 1 and mask.shape[0] > 1` (`:210-212`).
  `_update_linear_attn_mask` (`:1220-1232`) returns `None` when there is no previous cache
  state and the user mask is absent/all-ones, else passes the 2-D user mask through.

`downstream.py` dispatch (`_block_attention_mask`, `:799-835`): `layer_type` substring
`"linear"` → 2-D padding mask; `"full"` → 4-D causal mask; fallbacks `linear_attn` attr →
padding, `self_attn` attr → causal, GatedDeltaNet type name → padding, `is_causal` → causal,
default causal. `_block_kwargs` (`:929-934`) supplies the chosen mask only to blocks whose
`forward` actually declares `attention_mask` (`Qwen3_5DecoderLayer.forward:773` does).

| Block type | Native (Tier-1, 5.12.1) | `rerun_fixed_margin` (single, `:1066-1084`) | `rerun_fixed_margins_batched` (`:1371-1385`) | Label |
|---|---|---|---|---|
| `full_attention` | 4-D additive `[B,1,T,T]`, 0 / `finfo.min`, dtype = embed dtype, causal (+ key-padding if padded) | `_causal_attention_mask` `[1,1,T,T]` `:694-717`, dtype = fp16 hidden (`x.dtype`, `:1027,1066`), `key<=query` | `_padded_causal_attention_mask` `[B,1,T_max,T_max]` `:766-796`, allowed iff `k<=q` AND `k<T_i` | **VERIFIED match** |
| `linear_attention` (GDN) | 2-D `[B,T]` user mask, or `None` if absent/all-ones (`:1227-1232`); no-op at `B==1` | `_padding_attention_mask` long all-ones `[1,T]` `:720-734` → guard `B>1` fails → no-op ≡ native `None` | `_padded_padding_attention_mask` long 1-real/0-pad `[B,T_max]` `:737-763` → `apply_mask...` zeroes pad rows at GDN entry | **VERIFIED match** |

## Findings

**F1 — Full-attention routing and form: PASS (VERIFIED).**
`layer_type` substring dispatch (`downstream.py:820-825`) matches the installed values
`"linear_attention"`/`"full_attention"` (`modeling_qwen3_5.py:760-764,1201`) and the native
per-layer selection (`:1201`). The 4-D additive form, `0`/`finfo(dtype).min` values, and
fp16 dtype reproduce `eager_mask`/`create_causal_mask` exactly (`masking_utils.py:631-633,
958,1010`). Supplying the explicit mask (never `None`) is *required* for correctness under
the pinned eager backend (`modeling_qwen3_5.py:634-635`); the old blanket-`None` bug class
is closed. Test coverage: `tests/test_downstream.py:742-797` (form + no-future-leak).

**F2 — GatedDeltaNet routing and form: PASS (VERIFIED).**
Linear blocks receive the 2-D padding mask their only consumer accepts
(`apply_mask_to_padding_states`, `modeling_qwen3_5.py:205-214,444`). Passing the 4-D causal
mask here would be wrong-form; dispatch prevents it (`downstream.py:822-823,826-827,831-832`).
Single-sequence all-ones is numerically and gradient-identical to native `None` because the
`B>1` guard (`:210`) skips the multiply at `B=1`. Batched mixed-length masks pass through
exactly as a native 2-D user mask would (`:1227-1232` path). Coverage:
`tests/test_downstream.py:742-754,1566-1594,1633-1671`.

**F3 — Batched right-padding safety: PASS by construction (VERIFIED from installed causality).**
(a) Full blocks: real queries `q<T_i` admit only keys `k<=q<T_i`, so pad keys never enter
real outputs (`downstream.py:790-796`); pad query rows still admit all real keys, so every
softmax row has ≥1 allowed entry (itself for real rows) — no all-`finfo.min` row, no NaN.
(b) GDN blocks: the token mixer is causal — depthwise conv padded only on the left
(`modeling_qwen3_5.py:390-397,497`), chunk delta-rule triangular masks (`:285,304`), recurrent
form strictly sequential (`:352-363`) — and pads sit strictly after real positions, so pad
state cannot reach real outputs; the 2-D mask additionally zeroes pad rows at each GDN entry
(`:444`). (c) Margins gather `hidden[B, T_i-1]` before norm/head
(`downstream.py:1332-1334,1407`), so pad-row outputs (full-block pad queries, post-real GDN
state) are never read. Edited-row gradients reach only the item's own final query/state
position on both paths. Coverage: `tests/test_downstream.py:1633-1717` (toy hybrid),
`:1765-1807` (pad-poison), `:1810-1924` (real-class tiny hybrid, batched vs per-item).

**F4 — Equivalence chain is transitive but indirect on the real 4B (INFERRED, coverage note).**
The G-EQ gates compare Tier-2 *per-item* vs Tier-1 (`downstream.py:1666-1675` forward,
`:1968-2000` gradient). The batched path used in training (`das_train.py:1600`,
`exp6_runner.py:1656`) is directly checked only against per-item Tier-2 — on toys and on a
tiny real-class hybrid (`tests/test_downstream.py:1810-1924`, layers `[L,F,L,F]`, downstream
of layer 1 = one GDN + one full), not on Qwen3.5-4B blocks 25-31 (5×linear + full at 27,31).
Mask routing is stateless per block, so the tiny-hybrid result transfers by the F3 argument;
a direct batched-vs-Tier-1 check on the real geometry remains **UNKNOWN** until a Kaggle
probe measures it. Not a code defect.

**F5 — Pinned-runtime version drift: UNKNOWN (already flagged in-code; MEDIUM residual risk).**
All mask evidence above is for installed **5.12.1**; production pins **5.11.0**
(`pyproject.toml:12`, `requirements.txt:2`, `scripts/build_kaggle.py:62`). `downstream.py`
itself states 5.11.0 mask-semantics parity is UNKNOWN (`:58-65`) and hard-codes the 5.12.1
forms (4-D additive / 2-D padding), so parity is assumed, not enforced, for 5.11.0.
Recommendation: run the existing real-class batched-vs-per-item test
(`tests/test_downstream.py:1810`) and a per-item Tier-2-vs-Tier-1 grad probe under the
pinned 5.11.0 stack (Kaggle M0) before treating batched training masks as verified there.

**F6 — LOW robustness: two unreachable-by-default hazards.**
(a) `_block_kwargs` defaults `attention_mask=None` (`downstream.py:895`) and would forward an
explicit `None` — bidirectional under eager for a full block — if a future caller omitted the
argument (`:929-934`). Both current call sites always pass
`_block_attention_mask(block, causal_mask, padding_mask)` (`:1084,1385`), so this is latent,
not live. (b) The default-causal fallback for unrecognized blocks (`:833-835`) would send a
4-D mask to a hypothetical unrecognized linear mixer; at `B>1,T>1` the GDN guard
(`modeling_qwen3_5.py:210`) would *not* skip it and `mask[:, :, None]` broadcasting would
error or corrupt (INFERRED from shapes `:205-214`). Unreachable for installed classes:
`Qwen3_5DecoderLayer` always sets `layer_type` (`:760`) with exactly one mixer submodule
(`:761-764`), and `Qwen3_5GatedDeltaNet` sets `layer_idx` and matches the type-name/attr
fallbacks. Optional hardening: fail closed on unrecognized block types instead of defaulting
to causal. No change required for correctness against installed 5.12.1.

## Summary of labels

- VERIFIED: full/GDN routing, 4-D causal form+dtype+values, 2-D padding form, single-seq
  `None`-equivalence, batched key-padding, right-pad causality/no-NaN-row argument,
  eager pin (`runner.py:101`), installed version 5.12.1 vs pin 5.11.0.
- INFERRED: batched-vs-Tier-1 on real 4B geometry via transitivity (per-item G-EQ ∧
  batched-vs-per-item tiny-hybrid); F6(b) broadcast consequence.
- UNKNOWN: transformers 5.11.0 mask parity on the pinned Kaggle/T4 stack; direct
  real-4B batched mask measurement.
