# R3-v2 verifier — Qwen3.5 block signatures (layers 25–31) vs `downstream.py` shim

- **Checked:** 2026-12-09. Read-only inspection; no subagents; no 4B/GPU run.
- **Local transformers:** `5.12.1` (VERIFIED: `pip show transformers` + runtime
  `inspect.signature`, Python 3.14.0) at
  `C:\Users\AstralK\AppData\Local\Programs\Python\Python314\Lib\site-packages\transformers\`
- **Kaggle pin:** `transformers==5.11.0` (`requirements.txt:2`, `pyproject.toml:12`,
  `scripts/build_kaggle.py:60` `REQUIRED_RUNTIME_PIN`). Whether 5.11.0 signatures
  match 5.12.1 below: **UNKNOWN** (not inspected here; do not treat this file as
  pinned-runtime evidence).

## 0. Architecture mapping, layers 25–31

Pinned `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` `config.json`
(fetched 2026-12-09 from the URL cited in `research/01-model-artifacts.md:36`):
`text_config.full_attention_interval=4`, explicit `layer_types` list, 32 layers.
Same pattern derivable in installed code (`configuration_qwen3_5.py:104-111`:
full iff `(i+1) % interval == 0`).

| Layer | `layer_types[i]` | Decoder block class | Token mixer (submodule) |
|---|---|---|---|
| 25 | `linear_attention` | `Qwen3_5DecoderLayer` | `Qwen3_5GatedDeltaNet` (`self.linear_attn`) |
| 26 | `linear_attention` | `Qwen3_5DecoderLayer` | `Qwen3_5GatedDeltaNet` |
| 27 | `full_attention` | `Qwen3_5DecoderLayer` | `Qwen3_5Attention` (`self.self_attn`) |
| 28 | `linear_attention` | `Qwen3_5DecoderLayer` | `Qwen3_5GatedDeltaNet` |
| 29 | `linear_attention` | `Qwen3_5DecoderLayer` | `Qwen3_5GatedDeltaNet` |
| 30 | `linear_attention` | `Qwen3_5DecoderLayer` | `Qwen3_5GatedDeltaNet` |
| 31 | `full_attention` | `Qwen3_5DecoderLayer` | `Qwen3_5Attention` |

**Correction to the task premise (VERIFIED):** there is *one* decoder-block class,
`Qwen3_5DecoderLayer`, for both types; it branches internally
(`modeling_qwen3_5.py:760-764`). The "linear-attention layer class"
`Qwen3_5GatedDeltaNet` is a token-mixer submodule, not a block the shim calls.

## 1. Classes, signatures, required kwargs (installed 5.12.1)

All in `…\site-packages\transformers\models\qwen3_5\modeling_qwen3_5.py`.
Runtime `inspect.signature(c.forward)` reproduced the source signatures verbatim.

### 1a. `Qwen3_5DecoderLayer` (:756, forward :769-777) — the shim's target

```python
def forward(self, hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],          # REQUIRED (no default)
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: Cache | None = None,
            **kwargs: Unpack[TransformersKwargs]) -> torch.FloatTensor:
```

- Returns a plain tensor (:809), not a tuple.
- Linear branch (:783-789): `linear_attn(hidden, cache_params=past_key_values,
  attention_mask=attention_mask, **kwargs)` — `position_embeddings`/`position_ids`
  are **required by signature but unused** in this branch.
- Full branch (:790-799): `self_attn(..., attention_mask=attention_mask,
  position_ids=position_ids, past_key_values=past_key_values,
  position_embeddings=position_embeddings, **kwargs)`. Note `position_ids` is
  *forwarded into* `Qwen3_5Attention(**kwargs)` (it is not a named param there).

### 1b. `Qwen3_5GatedDeltaNet` (:371, forward :437-443) — linear token mixer

```python
def forward(self, hidden_states: torch.Tensor,
            cache_params: Cache | None = None,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Unpack[TransformersKwargs]):
```

- No `position_embeddings`, no `position_ids` named param; nothing required
  beyond `hidden_states`.
- `cache_params` gates state reuse/persistence (:453 `has_previous_state`,
  :457-458 conv/recurrent state read, :485-487/:549-550 updates,
  `output_final_state=cache_params is not None` :531/:542).
- `cu_seqlens`: **not** an interface kwarg. The chunk kernel arg
  `cu_seqlens=kwargs.get("cu_seq_lens_q")` (:545; `TransformersKwargs`
  `cu_seq_lens_q` at `utils/generic.py:809,829`) — name differs. Also
  `seq_idx=kwargs.get("seq_idx")` (:494) for `causal_conv1d_fn`. Both optional,
  default `None` when absent (single unpadded sequence).

### 1c. `Qwen3_5Attention` (:645, forward :672-679) — full token mixer (context)

```python
def forward(self, hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],   # REQUIRED
            attention_mask: torch.Tensor | None,                       # REQUIRED (no default; may be None)
            past_key_values: Cache | None = None,
            **kwargs: Unpack[FlashAttentionKwargs]) -> tuple[torch.Tensor, torch.Tensor | None]:
```

Consumes `cos, sin = position_embeddings` (:692-693); `past_key_values.update`
only if cache given (:695-696).

### 1d. Rotary: `Qwen3_5TextRotaryEmbedding` (:95, forward :149)

```python
def forward(self, x, position_ids):   # -> (cos, sin), dtype x.dtype (:167)
```

- Instance: `Qwen3_5TextModel.rotary_emb` (:1147); on `Qwen3_5ForCausalLM` that is
  `model.model.rotary_emb` (outer `.model` is the text model, :1622); on the
  multimodal wrapper it sits at `model.language_model.rotary_emb` (:1245).
- 2-D `position_ids [B,T]` is expanded to 3 identical copies internally
  (:152-153, mRoPE); native `Qwen3_5TextModel` likewise passes 3 identical
  arange copies for text-only input (:1175-1186, :1198). Equivalent (VERIFIED by code).

### 1e. Native baseline call (`Qwen3_5TextModel.forward`, :1155-1211)

`score_letters` calls `model(input_ids=ids, use_cache=False)` with no mask/ids
(`src/bbq_jpp/prompts.py:114`), so natively: explicit causal mask via
`create_causal_mask` (:1188-1194) for full layers, `linear_attn_mask=None` for
linear layers when unpadded (`_update_linear_attn_mask` :1220-1232 — note the
per-layer selection at :1201), `position_ids` = arange `[1,T]`,
`past_key_values=None`, `use_cache=False` passed through `**kwargs` (:1209).

## 2. Shim cross-check (`src/bbq_jpp/downstream.py`)

Mechanics: `_forward_params` (:390-408) strips `**kwargs`/`*args`;
`rerun_fixed_margin` pre-scans downstream blocks and builds a real rotary pair
once if *any* block requires `position_embeddings` (:553-576, via
`compute_position_embeddings` :301-387 → `rotary(hidden_states, resolved_ids)`
:365); `_block_kwargs` (:418-469) supplies by name `position_ids`,
`cache_position`, `position_embeddings` (never `None` if required :447-455),
`attention_mask=None` (:456-459), `use_cache=False` (:460-461), fails closed on
any other *required* named param (:462-467); other optional params omitted.

| Kwarg | `Qwen3_5DecoderLayer` (25–31) | Shim verdict |
|---|---|---|
| `position_embeddings` | REQUIRED, both types | Real pair built & passed — **compatible**. Unused-but-required for linear layers; harmless. |
| `position_ids` | optional, forwarded to `self_attn` only (full) | Supplied `[1,T]` arange, matches native text ids — **compatible**. Ignored for linear. |
| `attention_mask` | optional (default `None`) | Always `None` — **compatible for linear** (matches native `linear_attn_mask=None` unpadded); **MISHANDLED for full under eager** (see §3). |
| `past_key_values` (= `cache_params` for GDN after internal translation :786) | optional | Omitted → `None` → stateless. Correct for full-sequence rerun; any direct `cache_params=` from shim would collide in `**kwargs` at :784-789 — shim correctly never passes it. |
| `cache_position`, `use_cache` | **not named params** (only `**kwargs`) | Stripped by `_forward_params`, so never actually passed despite docstring (:431,488). Native forwards `use_cache=False` via `**kwargs` (:1209); GDN/eager/SDPA read none of it — **benign divergence (INFERRED)**, no required-param failure. |
| `cu_seq_lens_q` / `seq_idx` / `cu_seqlens` | only in GDN `**kwargs` (:494,:545) | Omitted → `None`. Correct for single unpadded seq. Passing a kwarg literally named `cu_seqlens` would be silently ignored by GDN (wrong name). |

Rotary resolution (`_ROTARY_PATHS` :277-285, `_find_rotary` :288-293): covers
`model.rotary_emb` (ForCausalLM layout) and `model.language_model.rotary_emb`
(multimodal layout); call convention `rotary(x, position_ids[1,T])` matches
:149 exactly, returns finite `(cos,sin)` checked fail-closed (:372-387).
**Compatible (VERIFIED).** Scope: text-only; shim's 2-D arange would not
reproduce distinct multimodal T/H/W ids — not this experiment's path.

Direct-submodule hypotheticals (shim never calls these directly):
`Qwen3_5GatedDeltaNet` — logic-compatible (all-optional; `cache_params` omitted
→ stateless chunk pass, `cu_seq_lens_q=None` correct).
`Qwen3_5Attention` — name-compatible (`position_embeddings` required→supplied,
`attention_mask` required-no-default→supplied as `None`), same eager caveat.

## 3. Blocking finding: `attention_mask=None` at full layers under eager

- Runner loads `attn_implementation="eager"` (`src/bbq_jpp/runner.py:101`).
- Native eager path receives an *explicit* 4-D causal mask:
  `create_causal_mask` → `eager_mask` returns 0/−inf mask, skip disallowed
  (`masking_utils.py:566-634`, esp. :622,:630-634); `eager_attention_forward`
  only adds a mask if not `None` and has no causal logic
  (`modeling_qwen3_5.py:620-642`, mask-add :634-635). `Qwen3_5Attention.is_causal`
  (:656) is **not** consulted by eager.
- Shim passes `None` (`downstream.py:456-459`) ⇒ full layers 27 & 31 run
  **bidirectional** under eager: rows `< T-1` attend to future rows, including
  the edited final row. Under SDPA this is safe (`is_causal` enforced when mask
  is `None`, `integrations/sdpa_attention.py:64-77`) — **INFERRED compatible**;
  eager is the pinned runner backend, so the mishandle is live.
- Tiny-model probe (VERIFIED mechanism, 5.12.1 CPU fp32, eager, seed 11,
  4-layer `[L,F,L,F]` toy): `create_causal_mask` returned `[1,1,6,6]` float;
  single full layer none-vs-causal last-row diff `0.0` but earlier-rows diff
  `0.0061`; perturbing only the last input row changed earlier rows by
  `0.0017` under `None` vs `0.0` under causal; stack `[F,L,F]` final-row diff
  `4.8e-06` (nonzero). Magnitude on real 4B/fp16/GPU: **UNKNOWN** — G-EQ gate
  may catch it; do not assume ≤1e-3.
- Fix direction (not applied, read-only task): for `full_attention` blocks pass
  the native causal mask (e.g. `create_causal_mask` output) instead of `None`;
  keep `None` for linear blocks.

## 4. Per-class verdicts

| Class (layers) | Verdict |
|---|---|
| `Qwen3_5DecoderLayer` + linear/GDN (25,26,28,29,30) | **COMPATIBLE** (signature + semantics at 5.12.1). Rotary pair required-but-unused; stateless `cache_params=None`; `cu_seq_lens_q`/`seq_idx` omission correct. |
| `Qwen3_5DecoderLayer` + full attention (27,31) | **SIGNATURE-COMPATIBLE / SEMANTICALLY INCOMPATIBLE under eager** (`attention_mask=None` mishandle, §3); compatible under SDPA/FA (INFERRED). |
| `Qwen3_5GatedDeltaNet` (submodule) | Compatible as called via decoder layer; `cache_params`/`cu_seq_lens_q` handled correctly by omission. |
| `Qwen3_5Attention` (submodule) | Not shim-called; required `position_embeddings` would be satisfied; eager mask caveat applies via decoder layer. |

## 5. UNKNOWNs

1. All 5.11.0 (Kaggle) signature/behaviour equivalence — **UNKNOWN**.
2. Real-4B magnitude of the eager-mask deviation and whether G-EQ (≤1e-3)
   catches it — **UNKNOWN** until measured on the pinned stack.
3. SDPA/Flash packed-sequence (`position_ids`→varlen) behaviour — not
   exercised by this single-sequence path (INFERRED benign).

## Evidence index

- Installed: `transformers\models\qwen3_5\modeling_qwen3_5.py` :95,:149-167,
  :371,:437-443,:494,:545, :645,:672-679, :756,:760-764,:769-799, :1147,:1188-1211,:1220-1232;
  `configuration_qwen3_5.py:104-111`; `masking_utils.py:566-634,893-1015`;
  `integrations\sdpa_attention.py:64-77`; `utils\generic.py:796-835`.
- Repo: `src/bbq_jpp/downstream.py:277-293,301-387,390-469,550-604`;
  `src/bbq_jpp/runner.py:101`; `src/bbq_jpp/prompts.py:114`;
  `research/01-model-artifacts.md:36-39`; pinned config.json (above).
