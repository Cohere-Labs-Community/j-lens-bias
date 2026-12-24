# Lens 18 — `downstream.py` Tier-2 rerun on REAL Qwen3.5-4B blocks 25–31

- **Checked:** 2026-12-09. Read-only audit; no subagents; no 4B/GPU run (local CPU inspection only).
- **Local transformers:** `5.12.1` (VERIFIED: `transformers.__version__` + `inspect.signature` reproduced below) at
  `C:\Users\AstralK\AppData\Local\Programs\Python\Python314\Lib\site-packages\transformers\`.
- **Files:** `src/bbq_jpp/downstream.py` (current HEAD, mask-aware shim), `src/bbq_jpp/exp6_runner.py`,
  installed `models/qwen3_5/modeling_qwen3_5.py` + `masking_utils.py`, run1 log
  `research/exp6/kaggle-evidence/asura-run1-error-log.txt` (347 JSON entries, t = 7.1–2136.6 s).

## Verdict summary

| Question | Verdict |
|---|---|
| Full-attention blocks 27, 31 (eager): 4-D causal mask? | **VERIFIED compatible** — shim passes native-form `[1,1,T,T]` additive fp16 mask; matches `create_causal_mask`→`eager_mask` on every axis (shape/values/dtype). |
| Linear blocks 25, 26, 28, 29, 30 (GatedDeltaNet): 2-D padding mask? | **VERIFIED compatible** — shim passes `[1,T]` all-ones long; no-op at batch 1 exactly like native `None`. |
| Rotary call | **VERIFIED compatible** — real pair built once via `rotary(x, [1,T])`, reused for all 7 blocks, mirrors native single build; fail-closed if unresolvable. |
| `cache_params` / `past_key_values` omission | **VERIFIED correct** — stateless single-prefill semantics; omission mirrors native `use_cache=False`. |
| KV-cache threading between sequential blocks in one rerun? | **NOT NEEDED (VERIFIED by code)** — hidden-state threading (already done) is the only required threading. See §5 for the reuse hazard. |
| Did run1 execute Tier-2? | **UNKNOWN from the log** — silence is expected under either tier; three scenarios all reach the eval crash. Discriminator is the Kaggle manifest, not in evidence. See §7. |

## 1. Architecture mapping, blocks 25–31

**VERIFIED:** one decoder-block class `Qwen3_5DecoderLayer` for both types; it branches internally on
`config.layer_types[layer_idx]` (`modeling_qwen3_5.py:760-764`). The 4B pattern (3×linear + 1×full,
`full_attention_interval=4`; `research/01a-4b-artifacts.md:21`, `research/exp6/r3-v2-block-sigs.md:20-28` — pinned
`Qwen/Qwen3.5-4B@851bf6e8…` config fetched 2026-12-09):

| Block | `layer_type` | Token mixer |
|---|---|---|
| 25, 26 | `linear_attention` | `Qwen3_5GatedDeltaNet` (`self.linear_attn`) |
| **27** | `full_attention` | `Qwen3_5Attention` (`self.self_attn`) |
| 28, 29, 30 | `linear_attention` | `Qwen3_5GatedDeltaNet` |
| **31** | `full_attention` | `Qwen3_5Attention` |

So the Tier-2 rerun (`blocks[layer+1:]` after layer 24, `downstream.py:67-68,713`) executes **5 gated-deltanet
blocks + 2 full-attention blocks**, all through the single `Qwen3_5DecoderLayer.forward`.

## 2. Installed 5.12.1 signatures (VERIFIED via `inspect.signature`, matches source verbatim)

```python
Qwen3_5DecoderLayer.forward(self, hidden_states,
    position_embeddings: tuple[Tensor, Tensor],                 # REQUIRED, no default
    attention_mask: Tensor | None = None,
    position_ids: LongTensor | None = None,
    past_key_values: Cache | None = None, **kwargs) -> Tensor   # plain tensor, :769-809
Qwen3_5Attention.forward(self, hidden_states, position_embeddings,  # REQUIRED
    attention_mask: Tensor | None,                                 # REQUIRED (may be None)
    past_key_values: Cache | None = None, **kwargs) -> (Tensor, Tensor|None)  # :672-717
Qwen3_5GatedDeltaNet.forward(self, hidden_states,
    cache_params: Cache | None = None, attention_mask: Tensor | None = None, **kwargs)  # :437-559
Qwen3_5TextRotaryEmbedding.forward(self, x, position_ids)        # :149-167 -> (cos, sin) in x.dtype
```

Branch behaviour (`:783-799`): linear → `linear_attn(hidden, cache_params=past_key_values,
attention_mask=attention_mask, **kwargs)` — `position_embeddings`/`position_ids` are **required by the
decoder signature but unused** in this branch (forwarded into GDN `**kwargs`, where only `seq_idx`
(`:494`) and `cu_seq_lens_q` (`:545`) are ever read). Full → `self_attn(..., attention_mask,
position_ids=position_ids, past_key_values=past_key_values, position_embeddings=..., **kwargs)`; the mixer
consumes `cos, sin = position_embeddings` (`:692-693`) and updates KV only `if past_key_values is not None`
(`:695-696`).

## 3. Mask forms — 4-D (full) vs 2-D (linear)

### Native baseline (what Tier-1/full forwards do)

`score_letters` calls `model(input_ids=ids, use_cache=False).logits` (`prompts.py:114`, no 2-D mask), so
`Qwen3_5TextModel.forward` (`:1188-1211`) builds **two different masks** and selects per layer (`:1201`):

- Full layers: `causal_mask = create_causal_mask(config, inputs_embeds, attention_mask=None,
  past_key_values=None, …)`. Under the pinned `attn_implementation="eager"` (`runner.py:100-101`, model
  loaded fp16) the mask interface is `eager_mask`: 4-D `[B,1,Tq,Tk]`, `0` allowed /
  `torch.finfo(dtype).min` disallowed (`masking_utils.py:581-583,631-633`), with
  `dtype = inputs_embeds.dtype` = **fp16** (`:958,:1010`).
- Linear layers: `linear_attn_mask = _update_linear_attn_mask(None, None)` = **`None`** for a single
  unpadded sequence (`:1220-1232`). GDN consumes a mask only via `apply_mask_to_padding_states`
  (`:205-214`), a **2-D `[B,T]` padding** contract guarded by `shape[1] > 1 and shape[0] > 1` (`:210`) —
  i.e. a no-op at batch 1 even if a mask were passed.

Eager adds the mask **only if it is not None** and never consults `Qwen3_5Attention.is_causal`
(`eager_attention_forward :620-642`, mask-add `:634-635`; `is_causal=True` set at `:656` is for SDPA/FA).
Hence for full blocks `attention_mask=None` under eager = **bidirectional** (the pre-fix bug documented in
`research/exp6/r3-v2-block-sigs.md` §3).

### Shim behaviour (current HEAD)

- `_causal_attention_mask` (`downstream.py:465-482`): `[1,1,T,T]`, 0 / `finfo(hidden_dtype).min`,
  hidden dtype = fp16 (rerun base cast at `:702`; model weights fp16 per `runner.py:100`), built once (`:741`).
- `_padding_attention_mask` (`:485-494`): `[1,T]` all-ones `long`.
- `_block_attention_mask` (`:497-533`) picks per block: `layer_type` string first (`"linear"`→padding,
  `"full"`→causal), then `hasattr(linear_attn/self_attn)` fallbacks, then type-name heuristics. On real
  5.12.1 blocks `layer_type` is authoritative (`:760`) and agrees with the decoder's own branch (`:761-764`)
  and TextModel's per-layer selection (`:1201`). **VERIFIED.**
- `_block_kwargs` supplies `attention_mask` in the picked form to every block accepting it (`:607-612`);
  the loop passes the per-block pick (`:747-756`). **VERIFIED.**

**Equivalence claims:**

- Full blocks: shim mask is shape/value/dtype-identical to native eager mask at B=1 unpadded
  (`finfo.min` fp16 = −65504 is finite; eager softmax is fp32, `:637`, so future weights underflow to 0).
  **VERIFIED by code reading.** (Toy-level regression tests exist: `tests/test_downstream.py:738-793` —
  mask form per interface + no-future-leak on final-row perturbation.)
- Linear blocks: native passes `None`; shim passes `[1,T]` ones. Both are no-ops at B=1
  (guard `:210` requires `shape[0] > 1`). Numerically identical. **VERIFIED.** A 4-D mask sent here would
  also be silently ignored (`shape[1]==1`), but the shim correctly never sends one.
- Batch safety: shim asserts B=1 (`:670-671`), so the batch-1 guard equivalence always holds. **VERIFIED.**

## 4. Rotary call

- Native: `position_embeddings = self.rotary_emb(hidden_states, position_ids)` built **once** (`:1198`)
  from embeds in model dtype (fp16), with `position_ids` the 3-copy mRoPE form (`:1178,:1182-1186`); the
  same tuple is passed to every layer (`:1205`), and `position_ids=text_position_ids` `[1,T]` is passed
  alongside (`:1207`).
- Shim: `compute_position_embeddings(model, x, position_ids[1,T])` (`downstream.py:376-462,729,734`) calls
  `rotary(hidden_states, resolved_ids)` (`:440`); the module expands 2-D→3 identical copies internally
  (`:152-153`) and squeezes via `freqs[0]` (`:179-184`), returning `(cos, sin)` in `x.dtype` (`:167`) —
  the same `[B,T,D]` pair the native 3-D call produces. Rotary path resolution covers
  `model.model.rotary_emb` (ForCausalLM layout, text model at `:1147`) and `model.language_model.rotary_emb`
  (multimodal wrapper) (`downstream.py:352-368`); `_resolve_path` returns `None` on any missing attr, so
  the ordered search cannot false-hit. The pair is built **once per rerun and reused for all 7 blocks**
  (`:719-756`), exactly mirroring native. **VERIFIED.**
- Fail-closed: no rotary / rotary raises / non-pair / non-finite ⇒ `DownstreamError` (`:432-461`); a
  required `position_embeddings` is never passed `None` (`:598-605,726-736`). **VERIFIED.**
- dtype parity: shim feeds fp16 `x` (pinned runner loads fp16), native feeds fp16 embeds — same cos/sin
  dtype. **VERIFIED for the pinned load config** (`runner.py:100`); on a hypothetical bf16 load the shim's
  fp16 cast would mismatch weights anyway (out of pinned scope).
- `position_ids` is also supplied to linear blocks by both native (`:1207`) and shim (`:594-595`); GDN
  ignores it. Harmless parity. **VERIFIED.**

## 5. `cache_params` omission & hybrid cache across sequential blocks — the core question

**Short answer: NO KV-cache threading is needed between blocks in a rerun. Hidden-state threading is
required and already done (`downstream.py:744-771`, `hidden = out` per block).**

Mechanism (all 5.12.1, VERIFIED):

1. Native threading exists but is conditional: TextModel creates `DynamicCache(config)` only
   `if use_cache and past_key_values is None` (`:1171-1172`) and passes that one object to every layer
   (`:1208`). Tier-1 capture runs `use_cache=False` (`prompts.py:114`), so the native path itself is
   **stateless**: `past_key_values=None` at every layer. The shim's omission mirrors this exactly.
2. Full blocks with `past_key_values=None`: no KV update (`:695-696`); K/V are computed for the full
   current `T` in this call and restricted by the causal mask. A single prefill needs no cache.
3. Linear blocks with `cache_params=None`: `use_precomputed_states=False` (`:453`); conv runs with
   zero left-padding (`padding=kernel-1`, `:396`; `F.silu(self.conv1d…)`, `:497`); the chunk gated-delta
   kernel runs with `initial_state=None`, `output_final_state = cache_params is not None` = False
   (`:535-546`); no conv/recurrent state is read (`:456-458`) or written (`:485-487,:548-550`). The
   recurrent state is built **from scratch across `T` inside the call** — that is the prefill semantics.
4. Blocks are distinct layers (`layer_idx`-keyed slots, `:457-458`): even *if* a fresh cache were passed
   through depth, slots would not interact. Omission is therefore result-equivalent to a fresh-cache
   single prefill, and simpler.

**Hazard if someone "fixes" this by threading a cache (INFERRED from the same code):** (a) passing
`cache_params=` directly to `Qwen3_5DecoderLayer` from the shim would collide with the decoder's explicit
`cache_params=past_key_values` (`:786`) ⇒ duplicate-kwarg `TypeError` — the shim correctly never does
(`downstream.py` contains no `past_key_values`/`cache_params` kwarg; grep hits only the docstring `:17`);
(b) **reusing** a cache across rerun calls is corrupting: a second call with populated state takes the
chunk-continuation branch — conv state prepended (`:484`) and prefix outputs dropped (`:498-499`), and
`initial_state=recurrent_state` (`:541`) seeded from the *previous* (differently-edited) sequence. The
current omission makes cross-call leakage impossible by construction. **Do not thread/reuse.**

Shim mechanics for the cache slot: `past_key_values` is an optional named param, so `_block_kwargs`
omits it and the block default `None` applies (`downstream.py:615-621`). `cache_position`/`use_cache`
are **not** named params of `Qwen3_5DecoderLayer` (only `**kwargs`), so `_forward_params` strips them
(`:543-546`) and they are never actually forwarded — benign: native forwards `use_cache=False` via
`**kwargs` (`:1209`) which neither mixer nor eager reads. **VERIFIED** (matches prior
`r3-v2-block-sigs.md` §2).

`GradientCheckpointingLayer` note: `Qwen3_5DecoderLayer` (`:756`) inherits `modeling_layers.py:34`, whose
`__call__` (`:59-93`) only diverts when `gradient_checkpointing and training`; otherwise it forwards to
`super().__call__` → `forward`. The shim calls `block(hidden, **kwargs)` with hidden positional (`:757`),
satisfying the checkpointing positional-grad-input requirement (`modeling_layers.py:43-53`) if ever enabled.
**VERIFIED benign.**

## 6. Pin-version caveat

Run1 executed **transformers 5.11.0** (log `:10,:185`), not local 5.12.1. Everything in §§1–5 is VERIFIED
for 5.12.1 only. Whether 5.11.0 has identical mask/cache/rotary semantics is **UNKNOWN** locally — the
shim's own docstring flags this (`downstream.py:62-64`). The identical import-time `[ERROR] …docstring…`
strings in run1 (log `:193-196`) and local 5.12.1 import suggest the files are close, but that is
**INFERRED**, not proof of semantic identity. The shim is signature/interface-driven either way (per-block
`layer_type` + forward-signature inspection), which is the right defence.

## 7. Run1 log forensics — did Tier-2 execute?

Evidence file parsed programmatically (347 entries): **VERIFIED negatives** — zero entries containing
`tier`, `downstream`, `rerun`, `equivalence`, `geeq`, `mask`, `rotary`, `position_emb`, `past_key`,
`cache_params`, or `phase` (`das` hits are `pandas` false positives; `converged` hits only at the crash).
Timeline: pip install 5.11.0 (t≈10–23 s, log `:10,:185`) → `{"harness_files": 20, …}` (`:188`, t≈22.8 s) →
HF fetch + fast-path-unavailable torch fallback warning (`:199-204`, t≈97 s) → 426 weights loaded
(`:205-214`, t≈101.7 s) → **complete silence until t=2125.4 s** → `TypeError: converged must be a bool`
at `record_from_scored` (payload `exp6_runner.py:603`) via `_emit_eval` (`:2364`) ← `run_exp6` (`:2396`),
repeated 3× (log `:215-317`), `{"runner_returncode": 1}` (`:318`).

Why the silence decides nothing (VERIFIED from current runner code):

- `_phase_done` prints nothing — it only timetables (`exp6_runner.py:1662-1667`); tier/G-EQ results go to
  the manifest file (`:1851-1870,:1992,:2021-2032`), never stdout. Log silence is expected on **both** tiers.
- Program order to the crash (`:1822-2074`): M0 `equivalence_check` always runs, wrapped in
  `try/except` → any shim exception silently selects Tier-1 (`:1826-1827,:1877-1890`); a forward pass must
  also survive the gradient gate, itself exception-wrapped → Tier-1 (`:1898-1906`, gate at `:1355-1368`);
  only then does training run — Tier-2 via `make_downstream_fn → rerun_fixed_margin` (`:1408-1426,:2074`,
  called per step at `das_train.py:819`) **or** Tier-1 via `train_das_tier1` full forwards
  (`das_train.py:1643`). Phase-4 held-out captures feeding `eval_scored` are plain full forwards
  (`:2039-2045`), tier-independent.

**Three scenarios, all consistent with reaching the eval crash (UNKNOWN which occurred):**

| # | Scenario | Tier-2 rerun executed? |
|---|---|---|
| (a) | Forward G-EQ pass + grad-gate pass → Tier-2 trained to completion | Yes, extensively (gates + probes + every training step) with no uncaught exception |
| (b) | `equivalence_check` or grad gate raised (e.g. first rerun) → caught → Tier-1 fallback trained | Attempted at least once; may have died on the first rerun call |
| (c) | Forward pass, grad gate failed/raised → Tier-1 fallback trained | Yes during forward G-EQ; no during training |

What the crash **does** prove (VERIFIED): phases 0–5 completed in whichever tier was selected — no
uncaught downstream/mask/rotary/cache exception escaped M0, the tier probe, or training in 5.11.0; the
failure is the unrelated phase-6 `converged` bool validation (current HEAD already carries a boundary-coercion
comment referencing this crash, `exp6_runner.py:2395-2398` — payload lines in the log differ slightly from
current HEAD, so line maps are approximate). The 2023.7 s gap (101.7→2125.4 s) cannot be inverted into a
tier without the run config (ks/restarts/epochs/pairs) — **UNKNOWN**. The discriminator is
`manifest_exp6.json` → `m0.tier` / `fallback_reason` / `grad_equivalence` on the Kaggle output, which is
**not** in the evidence file.

## 8. UNKNOWNs / open risks

1. Run1's selected tier and whether Tier-2 reruns succeeded on 5.11.0 — **UNKNOWN** (needs the manifest).
2. 5.11.0 ↔ 5.12.1 semantic equivalence for masks, GDN cache branches, rotary — **UNKNOWN**; audit scope is 5.12.1.
3. Real-4B/fp16/GPU numeric magnitude of any residual Tier-2-vs-Tier-1 deviation (G-EQ ≤2e-2) — **UNKNOWN**
   until a rerun records `max_abs_margin_diff` on the pinned stack; the toy tests cover mechanism, not magnitude.
4. SDPA/Flash packed-sequence behaviour (`position_ids`→varlen) — not exercised by this single-sequence
   eager path; **INFERRED benign**, pinned backend is eager.

## Evidence index

- Installed 5.12.1: `modeling_qwen3_5.py` rotary `:95,:149-167,:169-184`; padding-mask guard `:205-214`;
  GDN `:371,:437-559` (cache `:453,:456-458,:480-499,:535-550`); eager `:620-642`; Attention `:645,:656,:672-717`;
  RMSNorm `:736-750`; DecoderLayer `:756-809`; TextModel `:1137-1232` (cache `:1171-1172`, masks `:1188-1195`,
  rotary `:1198`, loop `:1200-1211`, linear-mask `:1220-1232`); `masking_utils.py` eager_mask `:566-634`,
  create_causal_mask `:893-1015` (dtype `:958,:1010`); `modeling_layers.py` GradientCheckpointingLayer `:34-93`.
- Repo: `downstream.py` mask/rope/shim `:352-533,:557-622,:625-782` (loop `:744-771`); `exp6_runner.py`
  gates `:1324-1386,:1820-1914`, probes `:1916-1992`, phase4 `:2035-2053`, tier training `:2073-2074`,
  `_phase_done` `:1662-1667`, `_emit_eval` `:2374-2410`; `runner.py:100-101` (fp16+eager); `prompts.py:114`;
  `das_train.py:819,:934,:1643`; tests `tests/test_downstream.py:688-793`.
- Run1 log: `research/exp6/kaggle-evidence/asura-run1-error-log.txt` — pin `:10,:185`; harness `:188`;
  import ERRORs `:193-196`; torch-fallback `:199-204`; weights `:205-214`; crash `:215-317`; returncode `:318`.
