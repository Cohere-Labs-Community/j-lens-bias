# AUDIT 04 — Tier-2 downstream shim and gradient equivalence

- **Check date:** 2026-12-09
- **Reviewed commit:** `cbdaa6ad86c8781dcbee6e6f06cbd6bd67123c69`
- **Scope:** `src/bbq_jpp/downstream.py`, `tests/test_downstream.py`, and the installed `transformers` 5.12.1 Qwen3.5 implementation.
- **Mode:** Read-only source/test audit; no subagents; only this report was written.
- **File hashes (SHA256):** `downstream.py` = `8127d945a809dc33efd7673eee0f9e5eabada79e26abc8a7adaed8195425f865`; `test_downstream.py` = `d5f6c30350d15a3394c4d5535797eda0f76bb8c52b8c6bf94afee18a92bfa34c`.

## Verdict

**CHANGES REQUESTED — one BLOCKING training risk reproduced in the real Qwen3.5 FP16/eager linear-attention backward path.** The shim's signatures, RoPE, causal/padding mask dispatch, final norm/head arithmetic, and edited-row hook are otherwise coherent against installed 5.12.1. The checked-in toy suite passes, but it does not exercise GatedDeltaNet autograd.

The blocking finding is upstream of the shim: installed Qwen3.5 computes `l2norm` in FP16 before the chunk delta rule casts its inputs to FP32. A real-class tiny hybrid model produced a finite forward margin but NaN edited-row gradients on both the native Tier-1 path and the Tier-2 rerun. Recomputing only that normalization in FP32 restored finite, matching gradients. Because Tier-1 fallback uses the same native operation, the existing fallback does not by itself make this safe.

This is **not** real-4B/T4 evidence. The Kaggle pin is `transformers==5.11.0` (`requirements.txt:2`), while this audit inspected installed **5.12.1** (`transformers/__init__.py:21`). Real-model incidence, pinned-5.11 parity, and GPU behavior remain **UNKNOWN** until measured; they are not assumed benign.

## Verification performed

**VERIFIED:** targeted tests passed:

```text
python -m pytest tests/test_downstream.py -q
27 passed in 100.69s (0:01:40)
```

One unrelated `langsmith`/Pydantic-V1-on-Python-3.14 warning was emitted. No test or source file was changed.

**VERIFIED:** installed version is 5.12.1. Source inspection used:

- `transformers/models/qwen3_5/modeling_qwen3_5.py`
- `transformers/models/qwen3_5/configuration_qwen3_5.py`
- `transformers/masking_utils.py`

Official upstream reference: <https://github.com/huggingface/transformers/tree/v5.12.1/src/transformers/models/qwen3_5>.

**VERIFIED independent real-class probes (CPU, random weights, FP16, eager, no FLA fast path):** a four-layer `Qwen3_5ForCausalLM` with layer types `[linear_attention, full_attention, linear_attention, full_attention]`; gradient checks were run after layer 1, so the downstream path contained one GatedDeltaNet block and one full-attention block. Full-attention-only and all-full controls produced exact gradient agreement. The hybrid controls and normalization experiment are reported below.

## Findings

### A04-01 — BLOCKING: FP16 GatedDeltaNet `l2norm` backward can produce NaN training gradients

**VERIFIED reproduction.** With the real Qwen3.5 classes above, `grad_equivalence_check(..., layer=1)` failed closed with:

```text
DownstreamError: pair 0: Tier-2 edited-row gradient is non-finite
```

A direct Tier-2 backward confirmed the failure enters at the linear-attention block: the block's incoming gradient was finite (`max=0.0352783203125`), while its outgoing gradient was NaN. The forward margin was finite (`-0.1112060546875`). The same NaN occurred on the native Tier-1 hooked full-model backward, so this is not caused by the shim's mask or cached-input substitution.

**Root cause evidence.** Installed `modeling_qwen3_5.py:240-243` computes:

```python
inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
return x * inv_norm
```

in the input dtype. `torch_chunk_gated_delta_rule` calls this at `:258-261` and only afterwards casts query/key/value to FP32 at `:262-264`. Thus the normalization's FP16 square/sum/backward is on the training gradient path. In an in-memory diagnostic only, replacing `l2norm` with the same calculation in FP32 followed by a cast back to the input dtype:

- preserved the native forward margin (`-0.0096435546875` in the controlled native probe);
- changed the native edited-row gradient from NaN to finite (`max=0.06195068359375`);
- made the hybrid gradient gate pass: `cos_min=0.9999999403953552`, `rel_norm_diff_max=0.0`, `n=2`;
- gave a Tier-1/Tier-2 forward difference of `8.392333984375e-05` logp in the separate direct-forward probe.

**Impact on the running kernel.** The experiment's downstream blocks 25–31 include GatedDeltaNet layers. If this occurs on the pinned stack, the M0 gradient gate rejects Tier-2 and selects Tier-1, but the native Tier-1 path has reproduced the same NaN. Tier-1 training then reaches `optimizer.step()` before its first-step gradient assertion (`das_train.py:1087-1098,909-931`), so the run fails rather than yielding a valid fit. This is a blocking training-path risk even though it is fail-loud rather than silent.

**Required disposition before treating the kernel as training-ready:**

1. Parent/orchestrator reproduce this on the pinned stack and real 4B/T4, recording per-block gradient finiteness in M0.
2. Apply an upstream-safe FP32 `l2norm` implementation to **both** Tier-1 and Tier-2 paths (or pin a verified fixed Transformers build / verified safe fused backend). Do not rely on Tier-1 fallback alone.
3. Add a real-class FP16 hybrid backward regression; the current toy tests cannot catch this.

**Scope limit:** random tiny CPU weights do not establish the frequency on pretrained 4B. They do establish a concrete failure mechanism in the exact installed FP16/eager Qwen3.5 code path, so a clean bill of health is not supported.

### A04-02 — MAJOR, non-blocking: gradient gate accepts a large gradient-scale mismatch

**VERIFIED by code inspection:** `grad_equivalence_check` computes both cosine and relative norm difference (`downstream.py:1304-1319`) and returns both (`:1326-1331`). However, `_m0_grad_gate` in `exp6_runner.py` checks only `cos_min >= 0.99`; `rel_norm_diff_max` is recorded but not gated.

**VERIFIED adversarial probe:** multiplying only the Tier-2 rerun margin by 10 produced:

```text
{'cos_min': 0.9999998211860657, 'cos_mean': 0.9999998211860657,
 'rel_norm_diff_max': 0.9000000953674316, 'n': 2}
```

This passes the runner's cosine threshold despite a roughly 10x gradient-scale error, which changes the effective DAS step size. The current rerun has no explicit scale factor, so this is a gate blind spot rather than evidence of an existing 10x kernel gradient.

**Required disposition:** gate a frozen relative-norm tolerance using the existing diagnostic, or explicitly document that the gate certifies direction only and must not be described as gradient equivalence. Add the constant-rescaling regression.

### A04-03 — LOW, non-blocking: rerun gradient isolation is a caller precondition

**VERIFIED:** `rerun_fixed_margin` detaches the cached base and head/norm constants (`downstream.py:667,698,776-781`), but it does not disable gradients on downstream block parameters. With an unfrozen model, `margin.backward()` populates those parameters' `.grad` tensors as well as the edited row's gradient.

The current kernel is protected: `runner.load_model` freezes every parameter (`runner.py:105-107`) and asserts FP16/CUDA (`:114-121`); `grad_equivalence_check` also freezes and restores parameter flags (`downstream.py:1241-1248,1320-1322`). No current in-kernel parameter-gradient leakage was found. The public function should nevertheless enforce or explicitly document this precondition, with an unfrozen-toy regression.

## Verified contracts

| Area | Result | Evidence |
|---|---|---|
| Required rotary argument | **VERIFIED.** `Qwen3_5DecoderLayer.forward` requires `position_embeddings`; the shim builds a real `(cos, sin)` pair and fails closed if unavailable. | Installed `modeling_qwen3_5.py:769-777`; `downstream.py:376-462,716-736,747-757` |
| Rotary computation | **VERIFIED for text-only input.** Native text forward creates `[3,B,T]` positions and the rotary module expands 2-D `[B,T]` IDs to three identical grids before interleaved MRoPE. The shim's `[1,T]` arange therefore produces the same text RoPE. | Installed `modeling_qwen3_5.py:149-167,1174-1198`; `downstream.py:414-430,710,729-734` |
| Full-attention mask | **VERIFIED.** Eager attention adds a mask only when non-None and does not infer causality from `is_causal`; native eager masks are 4-D additive `0/finfo.min`. The shim passes `[1,1,T,T]` in hidden dtype to full blocks. | Installed `modeling_qwen3_5.py:620-642,656,760-764`; `masking_utils.py:566-634`; `downstream.py:465-482,517-533,738-755` |
| Linear-attention mask | **VERIFIED.** GatedDeltaNet consumes a 2-D padding mask; native batch-1 all-ones is reduced to `None`, and the shim's all-ones `[1,T]` is a no-op under the installed `shape[0] > 1` guard. | Installed `modeling_qwen3_5.py:205-214,437-444,1195,1220-1232`; `downstream.py:485-494,517-525` |
| Downstream geometry | **VERIFIED.** Blocks are `blocks[layer+1:]`, not a hardcoded slice; the 32-block/layer-24 path is blocks 25–31. | `downstream.py:664-665,713-714`; `runner.py:94` |
| Final norm/head numerics | **VERIFIED.** The implementation mirrors `Qwen3_5RMSNorm`: FP32 variance/gain math followed by `type_as(x)`, then FP16 head-row arithmetic and a final FP32 conversion for the frozen FP16 model. | Installed `modeling_qwen3_5.py:736-750,1831-1833`; `downstream.py:239-254,773-782`; `runner.py:100,116-117` |
| Edited-row gradient routing | **VERIFIED mechanically; numerically BLOCKED by A04-01 for GDN.** Only the edited final row is attached to the differentiable input; base rows are detached. FP16/model-dtype casts preserve autograd. The Tier-1 hook writes the same leaf through a differentiable clone/cast. | `downstream.py:667-705,744-782,1103-1116`; `editing.py:266-292` |
| Gradient-probe hygiene | **VERIFIED.** Parameter flags are restored in `finally`; each comparison uses fresh leaves; missing, zero, or non-finite gradients fail closed; the Tier-1 hook is removed in `finally`. | `downstream.py:1146-1157,1241-1248,1274-1302,1320-1322` |
| Forward G-EQ coordinates | **VERIFIED.** Both directions and every supplied k are compared; Tier-1 margins are recomputed from `option_logp` by fixed token ID rather than using the base-relative helper margin. Minimum 20 pairs and 31 blocks fail closed before forward. | `downstream.py:875-890,942-990,997-1052` |
| Failure routing | **VERIFIED.** Forward G-EQ exceptions or excess difference select Tier-1; gradient-gate exceptions or low cosine also select Tier-1. This is fail-closed but does not mitigate A04-01 because native Tier-1 shares the failing operation. | `exp6_runner.py`, `_m0_grad_gate` and phase-2 M0 wiring |

## Test coverage assessment

The 27 tests cover toy signatures, required/optional RoPE, exact mask values and forms, no-future-leakage, FP16 norm/head arithmetic, edited-row-only gradients, G-EQ cardinality/geometry, and a deliberately coordinate-rolled Tier-2 gradient. They do **not** commit a real-Qwen GatedDeltaNet backward regression, an unfrozen-parameter isolation test, or a gradient-scale gate regression. The independent probes above exposed both the NaN backward and the scale-gate blind spot despite the green toy suite.

## Residual UNKNOWNs

1. Frequency and magnitude of A04-01 on pretrained Qwen3.5-4B/T4 and on the pinned `transformers==5.11.0`.
2. Whether the Kaggle image has a safe fused linear-attention backend; the audited local path used the PyTorch fallback.
3. Real-4B forward and gradient G-EQ magnitudes after the normalization issue is dispositioned.
4. GPU memory/time for the full gradient probe and repeated Tier-2 reruns.
5. Whether the frozen forward tolerance (`2e-2` logp) and cosine-only gradient criterion bound optimizer-trajectory disagreement on the real model.

None of these UNKNOWNs should be relabelled VERIFIED by the toy suite or by this source audit.
