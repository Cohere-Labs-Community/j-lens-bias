# AUDIT M50-43 — Tiny-model fidelity: integration fakes vs real Qwen3.5-4B

- **Check date:** 2026-12-09
- **Scope:** `tests/test_downstream.py`, `tests/test_das_train.py` fakes vs the real
  path they stand in for (`src/bbq_jpp/downstream.py` Tier-2 shim,
  `src/bbq_jpp/das_train.py` Tier-1/Tier-2 training, `src/bbq_jpp/runner.py` loader)
  and installed `transformers` 5.12.1 `models/qwen3_5/modeling_qwen3_5.py`.
- **Mode:** read-only audit; no subagents. HEAD `cbdaa6a`; audited source/test files
  are unmodified in the working tree.
- **Labels:** VERIFIED = read in source/tests this audit; INFERRED = follows from
  cited source under stated conditions; UNKNOWN = not established anywhere locally.

## Verdict

**The tiny suite is a shim-logic test, not a model test.** It verifies signature
inspection, fail-closed guards, QR/Huber/pair-batching math, and (post-fix) mask
*forms* on hand-labelled toys. It cannot — by construction — catch real-path
behaviours that live in (i) heterogeneous hybrid blocks, (ii) `**kwargs`-only
parameters, (iii) CUDA/fp16 kernels, (iv) real-scale numerics, or (v) the pinned
`transformers==5.11.0` runtime (`requirements.txt:2`), which differs from the
locally inspected 5.12.1 and has never executed this code. The mask leak is the
precedent: the original `attention_mask=None` shim passed every elementwise-toy
test and was caught only by reading the installed eager-attention source
(`research/exp6/r3-v2-block-sigs.md` §3). Several structurally identical blind
spots remain; §4 lists what M0 must catch instead.

## 1. Fake inventory (VERIFIED)

`test_downstream.py`: `TinyBlock` elementwise `hidden*scale` (:54-62, optional
tuple return); `KwargsBlock`/`PosEmbBlock` consume named `position_ids`/
`cache_position`/`position_embeddings` elementwise (:75-106); `BadBlock` required
unknown kwarg (:109-111); `TinyRotary`/`RecordingRotary` `pos*linspace(0.1,0.8,D)`
→ cos/sin `(1,1,D)` (:114-119,:569-579); `TinyRMSNorm` with `1+weight`, `eps=1e-3`
default (:122-133); `TinyModel` = `model.{embed_tokens,layers,norm,rotary_emb}` +
tied `lm_head` (`:136-177`), whose `forward` loops `layer(hidden)` and **ignores
rotary, masks, and position entirely**; `RequiredPosEmbBlock`/
`AttentionRecordingBlock` with named sentinel defaults (:529-566);
`CausalAttentionBlock`/`LinearPaddingBlock` added for the mask fix (:688-729);
31-block toy with fp16-exact quarter embeddings and power-of-two scales
(`:154-155,:264-267`). `test_das_train.py`: analytic downstream `edited@w`
ignoring base/letters (`:93-97`); `_Tier1ToyModel` with **zero embeddings,
identity blocks, no norm module, no rotary, untied head** (`row357=e0, row417=0`)
(`:649-673`); `CapturedPair` toys with `T=3` zero rows except final (`:42-64`).
All CPU, `D=8`, `T∈{3,6,10}`, fp32 except where `.half()` is applied explicitly.

## 2. Real-path reference (VERIFIED, 5.12.1 source; 4B config per `research/01-model-artifacts.md:38-42`)

32 layers, `hidden=2560`, `vocab=248320`, `head_dim=256`, 16/4 heads,
`tie_word_embeddings=true`, `rope_theta=1e7`, `partial_rotary_factor=0.25`
(rotary width **64**), interleaved mRoPE `[11,11,10]`, `full_attention_interval=4`.
Downstream of layer 24 = blocks 25–31 = `[linear,linear,full,linear,linear,linear,full]`,
one class `Qwen3_5DecoderLayer` (:769-809: residual → `input_layernorm` →
mixer → +residual → `post_attention_layernorm` → MLP → +residual, plain-tensor
return). Full mixer `Qwen3_5Attention` (:672-717) applies RoPE to q/k with q/k
RMSNorms, GQA, sigmoid-gated output. Linear mixer `Qwen3_5GatedDeltaNet`
(:437-559) is a causal-conv + chunked gated-delta-rule recurrence with optional
fast-path kernels (`is_fast_path_available`, :217-219; torch fallback :496-497).

## 3. Fidelity matrix — what tiny tests cannot catch

### 3.1 Block signatures and `**kwargs` — the largest structural gap

- **VERIFIED:** Real `Qwen3_5DecoderLayer.forward` is
  `(hidden, position_embeddings REQUIRED, attention_mask=None, position_ids=None,
  past_key_values=None, **kwargs)` (:769-777). `cache_position` and `use_cache`
  are **not named parameters** — they exist only inside `**kwargs`
  (`TransformersKwargs`); the native `Qwen3_5TextModel` passes `use_cache` that
  way to every layer (:1203-1211).
- **VERIFIED:** The shim strips `VAR_POSITIONAL/VAR_KEYWORD` and supplies only
  named known params (`downstream.py:536-554,:564-622`), so to a real block it
  passes **neither** `use_cache` nor `cache_position`, ever.
- **Gap:** `test_rerun_matches_direct_forward_with_kwargs_shim`
  (`test_downstream.py:339-364`) asserts `cache_position` **is** passed, and
  `AttentionRecordingBlock` (:547-566) asserts named `use_cache=False` — both
  behaviours the real block never sees. The actual real-path question — "is
  silently dropping all `**kwargs` harmless?" — is untested by construction.
  Sub-questions tiny cannot answer: whether 5.11.0 mixers read `cache_position`/
  `use_cache`/`cu_seq_lens_q`/`seq_idx` from kwargs (5.12.1 GDN reads only the
  last two, :494,:545, where omission = `None` = correct for one unpadded
  sequence); whether an unknown kwarg would be silently absorbed by the real
  `**kwargs` where `BadBlock`'s named-param version fails closed.
- **Gap (heterogeneity):** Toys are homogeneous per model (all-plain, all-kwargs,
  all-posemb) except the dedicated mask test. No fake is one class branching on
  `layer_type`, with residual stream, two internal RMSNorms, MLP, and a mixer
  that *ignores* a required-but-unused `position_embeddings` in the linear
  branch (:783-789) while consuming it in the full branch (:790-799). Shim
  pre-scan logic (`downstream.py:716-736`: build one pair if *any* block
  requires it) is thus tested only on uniform stacks.
- **Gap:** Real blocks subclass `GradientCheckpointingLayer` (:756); toys are
  plain `nn.Module`. Checkpointing is off by default
  (`TextModel.gradient_checkpointing=False`, :1148) and the runner never enables
  it — but a 5.11/behaviour change there alters direct-call and hook semantics
  in ways no toy exercises.

### 3.2 Rotary

- **VERIFIED:** Real rotary (:149-184) builds fp32 under no-autocast,
  `inv_freq` from `rope_theta=1e7` over width 64, expands 2-D ids to 3 mRoPE
  copies, interleaves, `cat(freqs,freqs)` → cos/sin `[B,T,64]` in `x.dtype`;
  `apply_rotary_pos_emb` (:570-605) rotates only the first 64 of 256 head dims.
  Tiny rotary returns `(1,6,8)` full-width angles and `PosEmbBlock` applies them
  to the whole hidden vector — no partial rotation, no heads, no mRoPE layout.
- **VERIFIED (mitigating):** The shim never computes rotary itself; it calls the
  model's module (`downstream.py:432-462`), so the computation is exact *if*
  resolution and call shape are right. Residual risks: (a) shim passes 2-D
  `[1,T]` ids (`:710`) relying on the rotary's internal 2-D→3 expansion
  (:152-153), whereas native passes `[4,B,T]` (:1178,:1198) — equivalent for
  text-only in 5.12.1, **UNKNOWN in 5.11.0**; (b) the shim validates only
  finiteness, not shape/dtype/device (`:447-462`), and the test suite bakes in
  the wrong shape expectation `cos.shape==(1,seq,D)` (`:618`) — real is
  `(1,T,64)`; any future shape assert modelled on the toy would false-fail (or
  false-pass if "fixed" wrongly); (c) real rotary is `@dynamic_rope_update`
  (:148) — buffer-caching keyed by sequence length, a stateful behaviour no
  stateless toy has; (d) shim calls rotary on the *post-edit* hidden (values
  unused in 5.12.1 — only dtype/device/shape, :155,:167).

### 3.3 Masks (the precedent, and what remains)

- **VERIFIED history:** `attention_mask=None` at full layers under pinned eager
  (`runner.py:101`) meant bidirectional attention, because
  `eager_attention_forward` adds a mask only `if not None` (:634-635) and never
  consults `is_causal` (:656). Elementwise toys passed regardless — the leak was
  invisible until source reading. Fixed by explicit masks
  (`downstream.py:465-533,:738-755`) + `CausalAttentionBlock` no-leak test
  (`test_downstream.py:753-793`).
- **Remaining gaps:** (1) *Detection labels are perfect in toys*
  (`layer_type="full_attention"/"linear_attention"` hand-set, :696,:718); the
  shim's real detection order — `layer_type` substring → `linear_attn` attr →
  `self_attn` attr → class name → default causal (`downstream.py:517-533`) — is
  never exercised against a mislabelled/attr-ambiguous block. Misclassifying a
  **full** block as linear passes a 2-D `[1,T]` mask that eager attention
  trailing-broadcasts onto `[B,H,T,T]` as a silent per-key bias (INFERRED from
  :633-635 shapes); `LinearPaddingBlock` only *records* its mask, never applies
  it, so wrong-form delivery is undetectable in the toy. Misclassifying linear
  as full passes 4-D to GDN, whose `apply_mask_to_padding_states` guard
  (`shape[1]>1 and shape[0]>1`, :210) silently ignores it at B=1 — benign only
  under that guard. (2) Toy scores are fp32 (`hidden.float()`, :706); real eager
  adds an fp16 mask to fp16 weights then softmaxes in fp32 (:633-637) — rounding
  differs. (3) Native mask comes from `create_causal_mask` (:1188-1194); the
  shim hand-replicates `eager_mask` form (`downstream.py:465-482`) — verified
  for 5.12.1, **UNKNOWN for 5.11.0**. (4) The linear-side equivalence
  (shim 2-D all-ones vs native `None` via `_update_linear_attn_mask`,
  :1195,:1220-1232) is a source-reading inference, not a toy-verified behaviour;
  all-ones multiplication is identity, so risk is INFERRED low at B=1.
- **Why G-EQ alone may under-catch a residual leak (INFERRED):** the final row
  is the last *query* — causality violations reach it only second-order (edited
  final row → earlier rows at layer 27 → final row at layer 31), measured
  `4.8e-6` in the r3-v2 toy stack. A small leak can sit under the 2e-2 forward
  tolerance while still corrupting gradients (the grad gate is the sensitive
  catch) and while making Tier-2 "earlier-row" semantics wrong in principle.

### 3.4 Tied head

- **VERIFIED:** Toy ties by construction (`lm_head.weight = embed.weight`,
  `test_downstream.py:163-164`, `bias=False`); real tie is asserted at load
  (`runner.py:120-121`) along with norm class, fp16, CUDA (:114-121). Shim reads
  rows by path priority (`downstream.py:199-207`) and uses them detached
  (`:777-781`).
- **Gaps:** (a) Tied identity makes embed-row vs head-row confusion *undetectable
  in the toy and harmless on the real tied model* — fine, but only because the
  load assert pins tying; a 5.11 load that unties fails loud at `runner.py:120`,
  not in any test. (b) A hypothetical head bias/bias-like term is excluded from
  the Tier-2 row-difference and absent in both toys; only G-EQ would catch it.
  (c) Tier-2 assumes `margin = norm(h)@(W_t−W_c)` exactly — true iff the head is
  a plain affine map with no bias/softcap/scaling; neither toy has anything
  else. (d) Vocab 512 vs 248320; frozen ids 357/417/351 are hardcoded in
  `FakeTokenizer` (:36) whereas real capture enforces them via
  `candidate_ids` against the real tokenizer (`downstream.py:299`).

### 3.5 RMSNorm gain (final norm is reimplemented, not called)

- **VERIFIED:** Real `Qwen3_5RMSNorm` (:736-750): `_norm(x.float()) *
  (1.0+weight.float())`, `.type_as(x)`; `eps` config-driven (`rms_norm_eps`),
  weight zero-init. Shim reimplementation (`downstream.py:210-254`) is
  mathematically identical on 5.12.1, computes gain fp32, casts to model dtype,
  casts margin to float at the end (`:773-782`).
- **Gaps:** (a) The toy `_manual_norm_margin` (`test_downstream.py:270-275`)
  replicates the *same assumed formula* — circular for gain semantics; the
  guarantee is source reading, and 5.11.0 gain convention (`1+w` vs `w`) is
  **UNKNOWN** (a wrong convention produces a large G-EQ diff → Tier-1 fallback,
  so the failure mode is safe but silent tier loss). (b) Eps plumbing fallbacks
  (`norm.eps` → `variance_epsilon` → default `1e-6`, `downstream.py:230-233`)
  are untested — toy always has `.eps` (with toy default `1e-3`, :125). If
  5.11.0's norm exposed neither attr, the shim would silently use `1e-6`
  regardless of config. (c) Missing-weight → gain=ones path (`:221`) untested.
  (d) Internal norms (block input/post-attention, q/k head-dim norms, GDN gated
  norm with *plain* weight, :187-202) run inside real blocks during rerun and
  are exact — but no toy has any internal norm, so a shim bug that perturbed
  block inputs (e.g. dtype) would meet norms the tests never modelled.

### 3.6 Precision engineered away in the toys

- **VERIFIED:** The 31-block G-EQ toy uses quarter-embedded weights and scales
  `{1, 0.5, 2}` so every fp16 operation is exact (`test_downstream.py:154-155,
  :264-267`); `test_rerun_margin_in_model_dtype_then_float` (:796-821) computes
  its "expected" Tier-2-style (row-difference in fp16), never via a full
  `lm_head(norm(·))` forward. Real Tier-1 computes two separate fp16 logits via
  `nn.Linear` and log-softmaxes in fp32 (`prompts.py:114-116`); Tier-2 computes
  one fp16 row-difference matvec at `d=2560`. The gap between these is exactly
  what the `2e-2` tolerance (`downstream.py:119`) prices in — and the toy sets
  it to ~0 by construction. Real max-diff magnitude is **UNKNOWN**.
- **VERIFIED:** `TinyModel.forward` ignores rotary/mask, so the tiny
  `equivalence_check` (`:457-488`) compares Tier-2 vs Tier-1 where *both* sides
  use position-blind elementwise blocks — a tautology for every mask/rope/cache
  behaviour. Real G-EQ (native `TextModel` forward vs manual shim) is the first
  meaningful comparison in the project.
- Overflow: toy activations ~N(0,1); the shim checks base-cast finiteness
  (`downstream.py:703-704`) but not the edited-row cast (`:705`) — real fp16
  overflow would surface only as non-finite margin/grad downstream.

### 3.7 `test_das_train` integration fakes

- **Tier-2 analytic downstream** (`edited@w`, `:93-97`) ignores
  `base_h24_full`, letter ids, blocks, norm, head, device, and dtype. Training
  tests (`:513-559`) therefore validate QR/Huber/scheduler/plateau/batching on a
  linear separable problem only. They cannot catch: the runner's binding
  (`exp6_runner.py:1414-1432`), CUDA-vs-CPU basis/edit movement, fp16 casts
  inside `rerun_fixed_margin`, GDN chunk-kernel backward, or memory/time at
  `d=2560`, real `T`. The only first-step protection is the grad-flow assert
  (`das_train.py:909-931`) — which checks finite/non-zero, not correctness.
- **Tier-1 toy model** (`:649-673`) has zero embeddings (prompt content is
  irrelevant except for the marker-recording subclass), identity blocks, **no
  norm and no rotary modules at all**, and an untied head; margin = edited[0]
  exactly. It cannot catch: hook tuple/plain-output handling on
  `GradientCheckpointingLayer` blocks (real: plain tensor, :809; hook handles
  both, `editing.py:266-274`); fp32-edit→fp16-insert casts (`editing.py:287-290`,
  `das_train.py:1425-1431`) — toy is fp32 throughout; native TextModel
  mask/rope/cache construction inside the Tier-1 forward (common-mode with
  Tier-2's blocks: a wrong-but-shared kernel gradient passes both tiny tests
  and real G-EQ).
- **Gradient-scale blind spot (VERIFIED, cf. audit-04 A04-01):** M0 gates grad
  equivalence on `cos_min ≥ 0.99` only; `rel_norm_diff_max` is recorded, not
  gated (`exp6_runner.py:1375-1392`). A uniformly rescaled Tier-2 gradient
  (e.g. from fp16 row-diff vs separate-logit rounding at real scale, or any
  future gain error) passes direction-only gating while changing effective
  step size. The toy suite has a *rolled-coordinates* regression
  (`test_downstream.py:851-869`) but no *scaled-gradient* regression.

### 3.8 Capture/tokenizer/template

- `FakeTokenizer` (`test_downstream.py:180-200`) hardcodes scaffold ids and
  letter surfaces; capture tests verify fail-closed scaffold logic. Real
  behaviours outside toy reach: chat-template rendering, BOS/special-token
  insertion shifting positions (would fail loud via scaffold/shape asserts,
  `downstream.py:293-321` — safe), real prompt lengths (toy `T=10`), and hook
  firing exactly once per forward on real blocks. Capture dtype: toy casts
  fp32→fp16 (`:324`); real capture is native fp16→fp16 (no-op), so toy capture
  is actually *lossier* than reality — INFERRED benign.

## 4. Residual real-model unknowns M0 must catch (checklist)

Existing M0 machinery (VERIFIED): load asserts (`runner.py:94-121`: geometry,
fp16/CUDA, norm class, tied head); forward G-EQ ≥20 pairs, k∈{1,16}, tol `2e-2`,
exceptions→Tier-1 (`exp6_runner.py:1808-1891`, `downstream.py:893-1060`);
gradient G-EQ ≥5 pairs, `cos_min≥0.99`, exceptions→Tier-1
(`exp6_runner.py:1898-1914`); rerun/Tier-1 timing probes (`:1918-1991`).
M0 must additionally record/probe — none of these are reachable by tiny tests:

1. **Pinned-runtime identity:** effective `transformers==5.11.0` signatures for
   `Qwen3_5DecoderLayer`/GDN/Attention, `layer_type` attribute, rotary path and
   2-D→3 expansion, eager mask form, RMSNorm gain/eps attributes, tied-head
   identity, `GradientCheckpointingLayer` call semantics. (All 5.12.1-verified
   items above are UNKNOWN under the pin until dumped on Kaggle.)
2. **Per-block kwargs audit for 25–31:** resolved `layer_type`, mask form
   actually delivered (4-D additive fp16 to full; 2-D/None to linear), named vs
   `**kwargs` parameters present, `past_key_values` omitted→`None`, and the
   effect of dropped `**kwargs` (`use_cache`, `cache_position`,
   `cu_seq_lens_q`, `seq_idx`) under 5.11.0.
3. **Explicit no-future-leak probe on the real model** (the toy analog is
   `test_downstream.py:753-793`): perturb only the final row of the block-25
   input and assert earlier-row outputs at blocks 27/31 are unchanged.
   Forward G-EQ's final-row diff is second-order sensitive to leaks (§3.3).
4. **Rotary probe:** resolved module path; cos/sin shape/dtype/device
   (expect `[1,T,64]` fp16 CUDA); numeric equivalence of shim pair vs the pair
   a native forward feeds block 27 (hook-capturable) — catches 2-D vs 4-copy
   id differences under the pin; repeat-call/`dynamic_rope_update` buffer
   behaviour across varying `T`.
5. **Final-norm probe:** shim `_rms_norm_model_dtype` output vs calling the
   actual `model.model.norm` module on identical real hidden states; record
   `eps` actually read vs `config.rms_norm_eps`; gain statistics.
6. **Head probe:** `lm_head.bias is None`, tied identity (load-asserted), and
   row-difference vs full `lm_head` two-logit difference on a real post-norm
   hidden — isolates head/norm rounding from block divergence.
7. **GDN kernel path + backward:** which conv/chunk kernels are active on T4
   (fast FLA vs torch fallback), grad finiteness/determinism through them,
   statelessness across repeated/interleaved reruns (same input twice ⇒ same
   output; cached `h24` unmutated), and absence of in-place state leakage when
   `cache_params=None`.
8. **Real-scale numerics:** forward G-EQ max/per-pair diffs at `d=2560`, real
   `T`, real magnitudes (incl. edited-row fp16 cast finiteness), and the
   gradient `rel_norm_diff_max` — with an explicit decision on gating it
   (currently recorded-only, §3.7).
9. **Modes/flags:** `model.training is False`, gradient checkpointing off,
   dropout inert, deterministic repeat forwards; hook fires exactly once per
   block per forward, output shape `[1,T,2560]`.
10. **Capture on real items:** scaffold/candidate-id asserts pass on first-20
    discovery pairs; record prompt-length distribution of the (sorted-order,
    unstratified) G-EQ sample, since mask/rope effects scale with `T`.
11. **Device/memory/time at real geometry:** rerun fwd+bwd per call already
    probed (`exp6_runner.py:1926-1943`); confirm no OOM at
    `batch_pairs=8` sequential backward and that CPU-basis→CUDA movement in
    both tiers is exercised by the Tier-1 probe step (`:1983-1991`).

## 5. What the tiny suite does legitimately guarantee

Signature-inspection/fail-closed logic for *named* params, geometry/cardinality
guards, edited-row-only gradient plumbing (incl. through dtype casts), mask
*values* on correctly labelled toys, QR-Stiefel training mathematics, pair
batching, permutation controls, and plateau/best-snapshot bookkeeping
(`research/exp6/audit-04-downstream.md`, `audit-05-dastrain.md`). The shim's
design choices are source-verified for 5.12.1; every residual above is a
pinned-runtime, real-kernel, or real-scale question that only M0 on the real
model can answer. None of the UNKNOWNs should be relabelled VERIFIED by toy
passes.
