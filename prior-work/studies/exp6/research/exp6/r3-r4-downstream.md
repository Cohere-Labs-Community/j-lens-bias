# ROUTINE REVIEW D — downstream.py Tier-2 rerun / Tier-1 hook / G-EQ equivalence

Check date: 2026-12-09. Scope: `src/bbq_jpp/downstream.py`, `tests/test_downstream.py`,
w1-14 §5 (`research/exp6/w1-14-das-feasibility.md:207-263`), plus the Tier-1 hook code the
gate actually exercises (`das_train.py` Tier-1 fallback, `frame_interchange.py`,
`editing.py:_BlockHook`). Read-only review; no code changed.

Environment evidence (VERIFIED locally this session): transformers **5.12.1** installed —
`Qwen3_5DecoderLayer` / `Qwen3_5Attention` / `Qwen3_5GatedDeltaNet` signatures and source
inspected in `transformers/models/qwen3_5/modeling_qwen3_5.py`; default
`Qwen3_5TextConfig().layer_types` pattern confirms full-attention at indices
3,7,11,15,19,23,**27,31**. Kaggle pins 5.11.0 (downstream.py:10-11) — 5.11.0 behaviour
UNKNOWN locally; the shim is signature-driven so it adapts, but the eager-mask issue
below is a semantics issue, not a signature issue.

Tests run by reviewer (VERIFIED): `python -m pytest tests/test_downstream.py -q` →
**21 passed** in 42.24 s (PowerShell reported exit 1 only because the pydantic-v1
stderr warning is surfaced as a NativeCommandError; pytest itself reported 21 passed,
matching the 21 `def test_` in the file).

## Verdict

**BLOCKING (1 finding). Tier-2 as implemented cannot pass G-EQ on the real model.**
The failure is safe-direction: `exp6_runner.py:1213,1222` applies the frozen
`GE_EQ_TOLERANCE = 1e-3` (`exp6_runner.py:161`, SYNTHESIS-FREEZE.md:43) and falls back
to Tier-1 training, whose hook/grad/restoration path is sound (below). But Tier-2
PRIMARY (w1-14 §0, §5.2) will not run until B1 is fixed. All other audited areas pass
or are minor.

---

## BLOCKING

### B1. `attention_mask=None` is wrong for eager full-attention blocks — Tier-2 diverges from Tier-1 on the real hybrid model

- Shim: `downstream.py:456-459` passes `attention_mask=None` whenever the parameter
  exists ("no padding in a single cached sequence", :457-458). This conflates a
  *padding* mask with the *causal* mask.
- Real Tier-1 path (transformers 5.12.1, VERIFIED): `Qwen3_5TextModel.forward`
  builds `causal_mask = create_causal_mask(...)` (:1188-1194) and passes
  `layer_mask = causal_mask` to every `full_attention` decoder layer (:1201,1206),
  while linear-attention layers get `linear_attn_mask` which is `None` for an
  unpadded single sequence (:1195, :1220-1232).
- Production loads `attn_implementation="eager"` (`runner.py:101`, VERIFIED).
  Reviewer-verified empirically: `create_causal_mask` under eager returns an explicit
  float32 `[1,1,T,T]` additive mask (0 / −3.4e38 upper triangle). The eager attention
  function adds the mask only `if attention_mask is not None`
  (`modeling_qwen3_5.py:634-635`); `Qwen3_5Attention.is_causal=True` (:656) does not
  rescue the eager path. So `None` ⇒ **bidirectional** attention in full-attn blocks.
- Downstream of layer 24 = blocks 25–31 (`downstream.py:553`, w1-14 §5.2). In the
  default 3:1 pattern, blocks **27 and 31 are full-attention** (VERIFIED default
  config; exact checkpoint `layer_types` UNKNOWN — no local checkpoint — but any
  non-final full-attention block in 25..30 triggers the divergence).
- Mechanism (VERIFIED by construction): at block 27 the last row's output is still
  correct (last row attends to everything either way), but earlier rows absorb future
  (edited) information bidirectionally; blocks 28–30 (linear, causal-recurrent) then
  propagate those contaminated earlier-row states into the final row, and block 31
  reads them as K/V. Tier-2 margin ≠ Tier-1 margin by ≫ G-EQ tolerance (magnitude
  UNKNOWN on real weights; mechanism VERIFIED). Linear-attention blocks are
  unaffected (Tier-1 also passes `None`, `modeling_qwen3_5.py:1227-1231`).
- The toy tests cannot see this: every fake block is elementwise/kwargs-only
  (`tests/test_downstream.py:54-119`), and one test actively pins the wrong
  expectation — `test_rerun_passes_attention_mask_none_and_use_cache_false_when_accepted`
  asserts `attention_mask is None` for all downstream blocks (:631-639).
- Fix direction (not applied, read-only): build the causal mask the way Tier-1 does
  (transformers `create_causal_mask`, or an equivalent additive `[1,1,T,T]` mask)
  for `full_attention` layers and pass `None` only to `linear_attention` layers
  (distinguishable via `block.layer_type`, `modeling_qwen3_5.py:760-764`), plus a
  hybrid toy test with a causal-attention block that fails under `None`.
  Note the G-EQ gate will catch this on Kaggle M0 (fail → Tier-1), so this blocks
  Tier-2 PRIMARY feasibility/cost (w1-14 §6.3), not correctness of any result.

## MAJOR

### M1. Tier-2 margin is computed in fp32 after the norm; Tier-1 rounds norm output to fp16 before the head — against a tightened 1e-3 tolerance

- Tier-2: `_rms_norm_fp32` returns fp32 (`downstream.py:177-179,606`), head rows
  `.float()` (:607). Tier-1: `Qwen3_5RMSNorm.forward` returns `output.type_as(x)`
  (fp16, `modeling_qwen3_5.py:745-750`), then the tied fp16 `lm_head` matmul, then
  `score_letters` float32 log-softmax (`prompts.py:114`).
- w1-14 §4.2/§10 prescribe the fp32 form (`w1-14..md:179-184,481-482`), so Tier-2
  follows the design; but w1-14 §5.4 G-EQ allowance was **5e-3**, while
  SYNTHESIS-FREEZE §5 froze **1e-3** (`SYNTHESIS-FREEZE.md:43`, applied
  `exp6_runner.py:161,1213`). Whether the fp32-vs-fp16 head-path asymmetry alone
  exceeds 1e-3 on real weights is UNKNOWN (freeze §8 already lists "Tier-2 shim
  equivalence tolerance" as an attack surface). After fixing B1 the gate may still
  false-fail → Tier-1 fallback (safe, costly). Reviewer judgement: MAJOR for
  Tier-2 feasibility, not a correctness defect in either path.

### M2. Test suite has no causal/hybrid block and no real-signature decoder mock — B1-class bugs are invisible offline

- No toy distinguishes full- vs linear-attention, none applies a causal mask, and
  the 31-block equivalence toy calls plain `layer(hidden)` (`test_downstream.py:172-175`),
  so Tier-1 in the toy never exercises the real block-call contract (the test header
  at :7-8 honestly labels real compatibility UNKNOWN until Kaggle M0).
- `AttentionRecordingBlock` (:510-529) declares an explicit `use_cache` parameter;
  the real `Qwen3_5DecoderLayer` has none (only `**kwargs: TransformersKwargs`,
  `modeling_qwen3_5.py:769-776`), so the `use_cache=False` behaviour pinned at
  :631-639 never occurs on real blocks (see m1).
- No test for `equivalence_check(..., alpha != 1.0)` threading, none for the
  production rotary path `model.language_model.rotary_emb` specifically (tests cover
  `model.model.rotary_emb` :161 and top-level :605-610). All 21 tests pass; these
  gaps are why B1 shipped.

## MINOR

- **m1. `use_cache=False` claim vs VAR_KEYWORD exclusion.** `_forward_params` drops
  `VAR_POSITIONAL`/`VAR_KEYWORD` (`downstream.py:397-400`), so `use_cache` is only
  passed if it is an explicit named parameter (:460-461). The real decoder layer
  accepts it only via `**kwargs`, which the shim never populates — the docstring
  claim at :432,:488 ("`use_cache=False` when accepted") is toy-only. Numerically
  harmless (VERIFIED): with `past_key_values` omitted, `cache_params=None`, the
  gated-delta-net takes the no-cache path (`modeling_qwen3_5.py:453,485-487,542,
  549-550`) and full attention skips the cache update (:695-696) — identical to
  Tier-1's `use_cache=False` (`modeling_qwen3_5.py:1171-1172,1209`).
- **m2. "Only the edited final row carries gradient" overclaims.** Module docstring
  :28-31 and `rerun_fixed_margin` :496-498. Base rows are detached fp16 constants
  (:507,542) and norm/head are detached (:163,607) — VERIFIED — but downstream
  block *parameters* are not detached inside `rerun_fixed_margin`; `margin.backward()`
  accumulates `.grad` into them unless the caller froze the model. Production is
  safe (runner freezes all parameters at load, `runner.py:106-107`); `train_das`
  (Tier-2) relies on that global freeze and does not itself freeze/restore
  (`das_train.py:625-766` has no `requires_grad` handling), unlike `train_das_tier1`.
  Docstring should scope the claim to the production caller.
- **m3. Tier-1 train hook still pays per-step `.tolist()` record syncs.** w1-14
  §1/§10 required the trainable variant to drop records (`w1-14..md:48-53,510-511`).
  `_Tier1TrainHook._edit_vectors` calls `self._record(...)` (`das_train.py:1079`)
  → `editing.py:303-304` `.tolist()` on every training item. Correctness unaffected
  (grad flows via the returned tensor), but it is a GPU→CPU sync per micro-batch in
  the already-slow Tier-1 fallback.
- **m4. Redundant double clone in capture.** `downstream.py:249`
  `tensor[0].detach().clone().to(cpu, fp16).clone()` — the `.to()` already copies;
  the trailing `.clone()` is wasted work per capture (~0.77 MB at T=128, w1-14 §5.2).
  Clone-not-view itself is VERIFIED correct (test :293-295 mutates the live output).
- **m5. Rotary resolution stops at the first callable, even if wrong-layout.**
  `_find_rotary` returns the first callable path hit (`downstream.py:288-293`,
  order :277-285 puts `model.rotary_emb` first). If a wrong rotary shadowed the real
  text rotary, `compute_position_embeddings` fails closed on the call error
  (:364-371) instead of trying the next path. Fail-closed is safe; robustness only.
  Production path `model.language_model.rotary_emb` is in the list (:279) and matches
  the real layout (`modeling_qwen3_5.py:1147`).
- **m6. `equivalence_check` does not itself enforce the frozen gate cardinality.**
  It accepts any non-empty pair set (:777-778) and any positive ks (:784-798); the
  ≥20 pairs × k∈{1,16} and tolerance application are the caller's job (:749-751
  docstring says so). Runner passes `discovery_pairs[:20]` but only asserts ≥1 pair
  (`exp6_runner.py:1159-1161`) — with the frozen 2,544-pair pool this is moot, but
  the function-level contract is weaker than w1-14 §5.4's gate statement. Its return
  also carries only max|Δ|/n per k (:849) — no per-item diffs, so w1-14 §5.4's
  "no systematic sign flips" clause is unimplementable from the return value
  (freeze §5 M0, which governs, defines the gate purely as max ≤ 1e-3).
- **m7. Dead wrapper.** `_build_position_embeddings` (`downstream.py:411-415`) is
  defined but never called (rerun calls `compute_position_embeddings` directly,
  :569,574). Cosmetic.
- **m8. Capture stores whatever the model emits without a finite check**
  (:230-249); non-finite captures are caught later at rerun (:513-514,543-544).
  Fail-closed at use-time; noted for completeness. The `:546` leakage guard is an
  `assert` (stripped under `python -O`) but the invariant holds by construction
  (single index assignment :545 through a validated shape :519-522).

---

## VERIFIED sound (no action)

- **Capture cloning** (`capture_h24_full`, :187-269): one forward via `score_letters`
  under a hook on `resolve_blocks(model)[layer]`; scaffold assert precedes any
  forward (:218-223, test :308-312 `forward_count==0`); shape/position validation
  (:234-246,260-261); stored `[T,d]` fp16 CPU detached clone (:249); `h_final` is an
  independent fp32 clone of the last row (:264); hook removed in `finally` (:254-255);
  `prompt_ids`/`cand` returned as copies (:266-267).
- **Required `position_embeddings`** (shim): real decoder layer requires it
  (transformers 5.12.1 `:772`, VERIFIED signature `hidden, position_embeddings,
  attention_mask=None, position_ids=None, past_key_values=None, **kwargs`).
  Shim computes a *real* pair via the model rotary (:566-569), never forwards `None`
  to a required parameter (:447-455), fails closed if rotary is missing/exploding/
  non-finite (:358-386), and discards blocks before calling them in that case
  (test :613-621 asserts `calls==0`). The optional-parameter branch supplies the
  real pair when a rotary exists and omits the kwarg otherwise (:570-576) — correct.
- **Rotary computation**: `compute_position_embeddings` calls `rotary(x, ids)` with
  `[1,T]` arange (:340-355,550), matching `Qwen3_5TextRotaryEmbedding.forward(x,
  position_ids)` 2-D handling (`modeling_qwen3_5.py:149-167`); dtype follows `x`
  (fp16 rerun input :542 → fp16 cos/sin, as in Tier-1 :1198). One pair computed once
  and reused for all blocks (:569,588), exactly as `Qwen3_5TextModel` does (:1198,1205).
  The decoder layer does not forward `position_embeddings` to linear-attention
  (:783-789) and forwards to full attention (:792-799) — shim behaviour aligns.
- **`past_key_values` / cache**: omitted → `None` in both branches = Tier-1's
  `use_cache=False` semantics (above, m1). `position_ids` arange `[1,T]` matches
  Tier-1's text position ids for unpadded text-only prompts (:1175-1184). Unknown
  *required* kwargs fail closed naming block+parameter (:462-467, test :412-415);
  tuple outputs and exact `[1,T,d]` output shape enforced (:591-603).
- **Grad isolation (Tier-2)**: base detached (:507), only row −1 replaced (:545),
  norm gain/head rows detached constants (:163,607); gradient reaches `edited_final`
  through the fp16 cast and reaches a non-leaf swap graph (das_train `edited_row`
  is undetached, `das_train.py:240-252`; rerun preserves graph tensors, :516).
  Test `test_rerun_grad_flows_to_edited_row_only` (:373-386) VERIFIED by run.
  Subject to m2's scoping note re block parameters.
- **Tier-1 hook grad + `requires_grad` restoration**: `_Tier1TrainHook._edit_vectors`
  never detaches (`das_train.py:1074-1078`); `_BlockHook._transform` clone+assign
  preserves the graph (`editing.py:287-292`); `_tier1_margin` removes the hook in
  `finally` (:1185-1186, remove is idempotent `editing.py:239-244`); training
  forwards are not under `no_grad` (:1369-1374), inner-val eval alone is (:1204);
  `train_das_tier1` snapshots every parameter's flag (:1337), freezes inside the
  `try` (:1358-1360) and restores the *original per-parameter flags* in `finally`
  (:1380-1382) — restoration holds on exceptions from training/eval. VERIFIED sound.
- **`equivalence_check` fairness** (:720-849): same captures per pair for both
  members (:807-810), same permutation both paths (:808,837), same frame object and
  same `alpha` both paths (:825-827 vs :835-838), mathematically identical operator
  (`interchange_vectors`, `frame_interchange.py:303-305` ≡ hook :439-440), Tier-2
  edited cast to fp16 (:545) mirrors Tier-1 `_transform` cast (`editing.py:290`),
  source/base vectors are the *same* fp32-from-fp16 tensors both paths (:823-824,836),
  Tier-1 margin recomputed pair-fixed by letter token id rather than the hook's
  base-relative margin (:702-717,839), both directions × every k (:821), explicit
  final-colon position both paths (:225,848), mate candidate-id agreement asserted
  (:812-813), geometry/pair preconditions validated *before any forward* (:758-798).
  Tolerance application is correctly delegated to the caller and enforced there
  (1e-3, `exp6_runner.py:161,1213,1222`; freeze governs over w1-14's 5e-3).
  Caveat: Tier-1 and capture are separate forwards, so GPU nondeterminism is inside
  the tolerance budget by design (and see M1).

## Bottom line

Fix B1 (causal mask for full-attention downstream blocks; `None` only for linear)
and add a hybrid causal toy test (M2); then re-examine the 1e-3 tolerance against
the fp32-head asymmetry (M1) at Kaggle M0. Everything else — capture cloning,
required-position-embeddings shim, rotary, grad isolation, Tier-1 hook
grad/restoration, and equivalence fairness — is VERIFIED sound as written.
