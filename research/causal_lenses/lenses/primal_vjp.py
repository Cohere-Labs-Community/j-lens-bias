"""stdlogits/neuron-lens-style @torch.no_grad() primal-linearization + batched-cotangent VJP engine.

Zero dependency on safety-research/jpp_lens (which OOMs 32 GiB v6e via retain_graph=True
and crashes on Gemma4RMSNorm.variance_epsilon).

Runs ONE compact @torch.no_grad() primal pass per prompt (caching detached RMS inv-stds,
activations, attention weights / DeltaNet states, router weights, and branch scales), then
sweeps K=64..256 cotangent rows simultaneously backward through pure matrix-multiply VJPs.

Supports ALL 5 Wave 1 & Wave 2 architecture families:
  - Qwen3.5 Dense (M1/M2)
  - Qwen3.5 MoE   (M3)
  - Qwen4 MoE     (M4: 4-stream HC, sigmoid DeltaNet, HostNgrams L1 PLE, H_39 & H_40 endpoints)
  - Gemma 4 MoE   (M7: dual inner norms + outer norm + layer_scalar + k_eq_v + scaling=1.0)
  - Gemma 4 Dense (M5 PLE + KV-sharing store/reuse; M6 k_eq_v + layer_scalar)

Supports both:
  - rules="true": Exact linear Jacobian transport (J-Lens), matching autograd.functional.jacobian.
  - rules="relp": RelP modified backward transport (R-Lens & J++), using frozen RMS scales
                  (LN-rule), half-rule (beta=0.5) on gated MLP products, and frozen attention /
                  DeltaNet / router / shared / HC gates.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from causal_lenses.infrastructure.torchtpu_runtime import (
    DEFAULT_MOE_K_CHUNK,
    assert_m4_autocast_disabled,
)
from causal_lenses.models.adapters import (
    BaseTorchModelAdapter,
    Gemma4DenseAdapter,
    Gemma4MoEAdapter,
    Qwen4MoEAdapter,
    Qwen35DenseAdapter,
    Qwen35MoEAdapter,
    _norm_effective_weight_and_eps,
)
from causal_lenses.models.components import (
    GatedDeltaNet,
    GatedMLP,
    Gemma4Attention,
    Qwen4HyperConnection,
    QwenFullAttention,
    QwenSparseMoEBlock,
    apply_activation,
    apply_activation_grad,
    apply_rope,
    apply_rope_inverse,
    compute_rope_cos_sin,
    gelu_pytorch_tanh,
    gelu_pytorch_tanh_grad,
    rms_norm_inv_std,
    silu_grad,
)


def _activation_secant(x: torch.Tensor, name: str) -> torch.Tensor:
    """Smooth secant ratio phi(x) / x for RelP half-rule (limit at x=0 is 0.5 for SiLU/GELU)."""
    phi = apply_activation(x, name)
    return torch.where(x.abs() > 1e-6, phi / x, torch.full_like(x, 0.5))


def _resolve_tp_reduce(
    experts: nn.Module,
    tp_all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Resolve explicit layer-level tensor-parallel expert all-reduce when experts.world > 1.

    Fail-closed: never implicitly falls back to the global default torch.distributed group,
    which could be a data-parallel prompt-sharding group running unrelated prompts per rank.
    """
    world = int(getattr(experts, "world", 1))
    if world <= 1:
        return None
    if tp_all_reduce_fn is not None:
        return tp_all_reduce_fn
    exp_fn = getattr(experts, "all_reduce_fn", None)
    if exp_fn is not None:
        return exp_fn
    raise RuntimeError(
        f"Tensor-parallel ParallelExperts (world={world}) requires an explicit "
        "tp_all_reduce_fn or experts.all_reduce_fn scoped to the TP process group "
        "(implicit default torch.distributed group fallback is disabled)."
    )


def _qwen4_injection_weights_fp32(hc: Qwen4HyperConnection, h_hat: torch.Tensor) -> torch.Tensor:
    """Compute Qwen4 4-branch injection weights strictly in FP32 (BF16-safe, autocast-off)."""
    assert hc.block_inject_weight is not None
    w_inj = hc.block_inject_weight.weight.detach().float()
    inv_c = 1.0 / float(hc.hc_count)
    return 2.0 * torch.sigmoid(inv_c * (h_hat.float() @ w_inj.T))


def _qwen4_combine_fp32(
    h_4: torch.Tensor, w_inj: torch.Tensor, block_out: torch.Tensor
) -> torch.Tensor:
    """Pure FP32 H_res=I_4 branch injection matching Qwen4HyperConnection.combine."""
    injected = (block_out.float().unsqueeze(-2) * w_inj.float().unsqueeze(-1)).flatten(-2)
    return h_4.float() + injected


def _rmsnorm_primal(x: torch.Tensor, norm_mod: nn.Module) -> tuple[torch.Tensor, dict[str, Any]]:
    x_f = x.float()
    w_eff, eps = _norm_effective_weight_and_eps(norm_mod)
    r = rms_norm_inv_std(x_f, eps)
    y = x_f * r
    if w_eff is not None:
        y = y * w_eff.to(device=x.device, dtype=torch.float32)
    return y, {"x": x_f, "r": r, "mod": norm_mod}


def _rmsnorm_vjp(grad_y: torch.Tensor, cache: dict[str, Any], *, rules: str) -> torch.Tensor:
    """Batched cotangent VJP through RMSNorm. grad_y: (K, ..., d), cache['x']: (..., d)."""
    x = cache["x"]
    r = cache["r"]
    w_eff, _ = _norm_effective_weight_and_eps(cache["mod"])
    w = w_eff.to(device=grad_y.device, dtype=torch.float32) if w_eff is not None else None
    g = grad_y * w if w is not None else grad_y
    if rules == "relp":
        return r.unsqueeze(0) * g
    d = float(x.shape[-1])
    dot = (g * x.unsqueeze(0)).sum(dim=-1, keepdim=True)
    r_u = r.unsqueeze(0)
    return r_u * (g - (r_u * r_u / d) * dot * x.unsqueeze(0))


def _grouped_rmsnorm_primal(
    x: torch.Tensor, norm_mod: nn.Module
) -> tuple[torch.Tensor, dict[str, Any]]:
    num_groups = int(norm_mod.num_groups)
    group_size = int(norm_mod.group_size)
    x_g = x.float().view(*x.shape[:-1], num_groups, group_size)
    w_eff = norm_mod.effective_weight.to(device=x.device, dtype=torch.float32).view(
        num_groups, group_size
    )
    eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
    r = rms_norm_inv_std(x_g, eps)
    y = (x_g * r * w_eff).view_as(x)
    return y, {
        "x_g": x_g,
        "r": r,
        "mod": norm_mod,
        "num_groups": num_groups,
        "group_size": group_size,
    }


def _grouped_rmsnorm_vjp(
    grad_y: torch.Tensor, cache: dict[str, Any], *, rules: str
) -> torch.Tensor:
    num_groups = cache["num_groups"]
    group_size = cache["group_size"]
    g_y = grad_y.view(grad_y.shape[0], *grad_y.shape[1:-1], num_groups, group_size)
    x_g = cache["x_g"]
    r = cache["r"]
    w = (
        cache["mod"]
        .effective_weight.to(device=grad_y.device, dtype=torch.float32)
        .view(num_groups, group_size)
    )
    g = g_y * w
    r_u = r.unsqueeze(0)
    if rules == "relp":
        out = r_u * g
    else:
        d = float(group_size)
        dot = (g * x_g.unsqueeze(0)).sum(dim=-1, keepdim=True)
        out = r_u * (g - (r_u * r_u / d) * dot * x_g.unsqueeze(0))
    return out.view_as(grad_y)


def _l2norm_vjp(
    grad_y: torch.Tensor, x: torch.Tensor, inv_norm: torch.Tensor, *, rules: str
) -> torch.Tensor:
    r_u = inv_norm.unsqueeze(0)
    if rules == "relp":
        return r_u * grad_y
    dot = (grad_y * x.unsqueeze(0)).sum(dim=-1, keepdim=True)
    return r_u * (grad_y - (r_u * r_u) * dot * x.unsqueeze(0))


def _gated_mlp_primal(x: torch.Tensor, mlp: GatedMLP) -> tuple[torch.Tensor, dict[str, Any]]:
    x_f = x.float()
    w_g = mlp.gate_proj.weight.detach().float()
    w_u = mlp.up_proj.weight.detach().float()
    w_d = mlp.down_proj.weight.detach().float()
    g = x_f @ w_g.T
    u = x_f @ w_u.T
    phi_g = apply_activation(g, mlp.activation)
    m = phi_g * u
    y = m @ w_d.T
    return y, {
        "g": g,
        "u": u,
        "phi_g": phi_g,
        "activation": mlp.activation,
        "mod": mlp,
    }


def _gated_mlp_vjp(
    grad_y: torch.Tensor,
    cache: dict[str, Any],
    *,
    rules: str,
    relp_beta: float = 0.5,
) -> torch.Tensor:
    mlp: GatedMLP = cache["mod"]
    w_d = mlp.down_proj.weight.detach().float()
    w_u = mlp.up_proj.weight.detach().float()
    grad_m = torch.matmul(grad_y, w_d)
    g = cache["g"].unsqueeze(0)
    u = cache["u"].unsqueeze(0)
    phi_g = cache["phi_g"].unsqueeze(0)
    act = cache["activation"]
    if rules == "true":
        grad_g = grad_m * u * apply_activation_grad(g, act)
        grad_u = grad_m * phi_g
    else:
        beta = float(relp_beta)
        grad_g = (beta * grad_m * u * _activation_secant(g, act)) if beta != 0.0 else 0.0
        grad_u = (1.0 - beta) * grad_m * phi_g
    out = torch.matmul(grad_u, w_u)
    if not isinstance(grad_g, float):
        w_g = mlp.gate_proj.weight.detach().float()
        out = out + torch.matmul(grad_g, w_g)
    return out


# ---------------------------------------------------------------------------
# Attention & DeltaNet Primal + VJP
# ---------------------------------------------------------------------------


def _qwen_full_attn_primal(
    x: torch.Tensor, attn: QwenFullAttention
) -> tuple[torch.Tensor, dict[str, Any]]:
    seq_len = x.shape[0]
    x_f = x.float()
    w_q = attn.q_proj.weight.detach().float()
    w_k = attn.k_proj.weight.detach().float()
    w_v = attn.v_proj.weight.detach().float()
    w_o = attn.o_proj.weight.detach().float()

    q_full = x_f @ w_q.T
    if attn.attn_output_gate:
        q_raw, gate_raw = q_full.chunk(2, dim=-1)
        gate_sig = torch.sigmoid(gate_raw)
    else:
        q_raw = q_full
        gate_raw = None
        gate_sig = None

    q_in = q_raw.view(seq_len, attn.num_heads, attn.head_dim)
    k_in = (x_f @ w_k.T).view(seq_len, attn.num_kv_heads, attn.head_dim)
    v_in = (x_f @ w_v.T).view(seq_len, attn.num_kv_heads, attn.head_dim)

    q_normed, q_norm_cache = _rmsnorm_primal(q_in, attn.q_norm)
    k_normed, k_norm_cache = _rmsnorm_primal(k_in, attn.k_norm)

    cos_4, sin_4 = compute_rope_cos_sin(
        seq_len, attn.head_dim, device=x.device, dtype=torch.float32
    )
    cos = cos_4[0]  # (1, S, D)
    sin = sin_4[0]

    q_rope = apply_rope(q_normed.transpose(0, 1), cos, sin)  # (H, S, D)
    k_rope = apply_rope(k_normed.transpose(0, 1), cos, sin)  # (H_kv, S, D)
    v_h = v_in.transpose(0, 1)  # (H_kv, S, D)

    if attn.num_kv_groups > 1:
        k_att = k_rope.repeat_interleave(attn.num_kv_groups, dim=0)
        v_att = v_h.repeat_interleave(attn.num_kv_groups, dim=0)
    else:
        k_att, v_att = k_rope, v_h

    scores = torch.matmul(q_rope, k_att.transpose(-2, -1)) * attn.scaling
    mask = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)  # (H, S, S)
    o_h = torch.matmul(probs, v_att)  # (H, S, D)
    o_flat = o_h.transpose(0, 1).reshape(seq_len, attn.num_heads * attn.head_dim)
    o_gated = o_flat * gate_sig if gate_sig is not None else o_flat
    y = o_gated @ w_o.T
    return y, {
        "q_rope": q_rope,
        "k_att": k_att,
        "v_att": v_att,
        "probs": probs,
        "o_flat": o_flat,
        "gate_sig": gate_sig,
        "q_norm_cache": q_norm_cache,
        "k_norm_cache": k_norm_cache,
        "cos": cos,
        "sin": sin,
        "mod": attn,
        "num_heads": attn.num_heads,
        "num_kv_heads": attn.num_kv_heads,
        "num_kv_groups": attn.num_kv_groups,
        "head_dim": attn.head_dim,
        "scaling": attn.scaling,
        "attn_output_gate": attn.attn_output_gate,
    }


def _qwen_full_attn_vjp(grad_y: torch.Tensor, cache: dict[str, Any], *, rules: str) -> torch.Tensor:
    k_cot, seq_len, _ = grad_y.shape
    h_n = cache["num_heads"]
    h_kv = cache["num_kv_heads"]
    groups = cache["num_kv_groups"]
    d_h = cache["head_dim"]

    attn: QwenFullAttention = cache["mod"]
    grad_o_gated = torch.matmul(grad_y, attn.o_proj.weight.detach().float())  # (K, S, H*D)
    gate_sig = cache["gate_sig"]
    if gate_sig is not None:
        grad_o_flat = grad_o_gated * gate_sig.unsqueeze(0)
        if rules == "true":
            grad_gate = (
                grad_o_gated
                * cache["o_flat"].unsqueeze(0)
                * (gate_sig * (1.0 - gate_sig)).unsqueeze(0)
            )
        else:
            grad_gate = None
    else:
        grad_o_flat = grad_o_gated
        grad_gate = None

    grad_o = grad_o_flat.view(k_cot, seq_len, h_n, d_h).transpose(1, 2)  # (K, H, S, D)
    probs = cache["probs"]  # (H, S, S)

    grad_v_att = torch.einsum("hqk,chqd->chkd", probs, grad_o)
    if groups > 1:
        grad_v = grad_v_att.view(k_cot, h_kv, groups, seq_len, d_h).sum(dim=2)
    else:
        grad_v = grad_v_att
    grad_x = torch.matmul(
        grad_v.transpose(1, 2).reshape(k_cot, seq_len, h_kv * d_h),
        attn.v_proj.weight.detach().float(),
    )

    if rules == "relp":
        return grad_x

    # Exact Jacobian: differentiate through P, softmax, Q, K, RoPE, q_norm, k_norm, and output gate
    grad_p = torch.einsum("chqd,hkd->chqk", grad_o, cache["v_att"])
    dot_p = (grad_p * probs.unsqueeze(0)).sum(dim=-1, keepdim=True)
    grad_s = probs.unsqueeze(0) * (grad_p - dot_p)

    grad_q_rope = cache["scaling"] * torch.einsum("chqk,hkd->chqd", grad_s, cache["k_att"])
    grad_k_att = cache["scaling"] * torch.einsum("chqk,hqd->chkd", grad_s, cache["q_rope"])
    if groups > 1:
        grad_k_rope = grad_k_att.view(k_cot, h_kv, groups, seq_len, d_h).sum(dim=2)
    else:
        grad_k_rope = grad_k_att

    cos = cache["cos"].unsqueeze(0)
    sin = cache["sin"].unsqueeze(0)
    grad_q_normed = apply_rope_inverse(grad_q_rope, cos, sin).transpose(1, 2)  # (K, S, H, D)
    grad_k_normed = apply_rope_inverse(grad_k_rope, cos, sin).transpose(1, 2)  # (K, S, H_kv, D)

    grad_q_in = _rmsnorm_vjp(grad_q_normed, cache["q_norm_cache"], rules="true").reshape(
        k_cot, seq_len, h_n * d_h
    )
    grad_k_in = _rmsnorm_vjp(grad_k_normed, cache["k_norm_cache"], rules="true").reshape(
        k_cot, seq_len, h_kv * d_h
    )

    if cache["attn_output_gate"]:
        assert grad_gate is not None
        grad_q_full = torch.cat([grad_q_in, grad_gate], dim=-1)
    else:
        grad_q_full = grad_q_in

    return (
        grad_x
        + torch.matmul(grad_q_full, attn.q_proj.weight.detach().float())
        + torch.matmul(grad_k_in, attn.k_proj.weight.detach().float())
    )


def _gemma4_attn_primal(
    x: torch.Tensor,
    attn: Gemma4Attention,
    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, dict[str, Any]]:
    seq_len = x.shape[0]
    x_f = x.float()
    w_q = attn.q_proj.weight.detach().float()
    w_o = attn.o_proj.weight.detach().float()

    cos_4, sin_4 = compute_rope_cos_sin(
        seq_len, attn.head_dim, device=x.device, dtype=torch.float32
    )
    cos, sin = cos_4[0], sin_4[0]

    q_in = (x_f @ w_q.T).view(seq_len, attn.num_heads, attn.head_dim)
    q_normed, q_norm_cache = _rmsnorm_primal(q_in, attn.q_norm)
    q_rope = apply_rope(q_normed.transpose(0, 1), cos, sin)  # (H, S, D)

    if attn.kv_sharing_mode == "reuse":
        k_rope, v_h = shared_kv_states[attn.layer_type]
        k_norm_cache = None
        v_norm_cache = None
        w_k = None
        w_v = None
    else:
        assert attn.k_proj is not None and attn.k_norm is not None and attn.v_norm is not None
        w_k = attn.k_proj.weight.detach().float()
        k_in = (x_f @ w_k.T).view(seq_len, attn.num_kv_heads, attn.head_dim)
        if attn.attention_k_eq_v:
            w_v = None
            v_in = k_in
        else:
            assert attn.v_proj is not None
            w_v = attn.v_proj.weight.detach().float()
            v_in = (x_f @ w_v.T).view(seq_len, attn.num_kv_heads, attn.head_dim)
        k_normed, k_norm_cache = _rmsnorm_primal(k_in, attn.k_norm)
        v_normed, v_norm_cache = _rmsnorm_primal(v_in, attn.v_norm)
        k_rope = apply_rope(k_normed.transpose(0, 1), cos, sin)
        v_h = v_normed.transpose(0, 1)
        if attn.kv_sharing_mode == "store":
            shared_kv_states[attn.layer_type] = (k_rope, v_h)

    if attn.num_kv_groups > 1:
        k_att = k_rope.repeat_interleave(attn.num_kv_groups, dim=0)
        v_att = v_h.repeat_interleave(attn.num_kv_groups, dim=0)
    else:
        k_att, v_att = k_rope, v_h

    scores = torch.matmul(q_rope, k_att.transpose(-2, -1)) * attn.scaling
    mask = attn.build_mask(seq_len, x.device)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    o_h = torch.matmul(probs, v_att)
    o_flat = o_h.transpose(0, 1).reshape(seq_len, attn.num_heads * attn.head_dim)
    y = o_flat @ w_o.T
    return y, {
        "q_rope": q_rope,
        "k_att": k_att,
        "v_att": v_att,
        "probs": probs,
        "q_norm_cache": q_norm_cache,
        "k_norm_cache": k_norm_cache,
        "v_norm_cache": v_norm_cache,
        "cos": cos,
        "sin": sin,
        "mod": attn,
        "num_heads": attn.num_heads,
        "num_kv_heads": attn.num_kv_heads,
        "num_kv_groups": attn.num_kv_groups,
        "head_dim": attn.head_dim,
        "scaling": attn.scaling,
        "attention_k_eq_v": attn.attention_k_eq_v,
        "kv_sharing_mode": attn.kv_sharing_mode,
        "layer_type": attn.layer_type,
    }


def _gemma4_attn_vjp(
    grad_y: torch.Tensor,
    cache: dict[str, Any],
    *,
    rules: str,
    grad_shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    k_cot, seq_len, _ = grad_y.shape
    h_n = cache["num_heads"]
    h_kv = cache["num_kv_heads"]
    groups = cache["num_kv_groups"]
    d_h = cache["head_dim"]
    mode = cache["kv_sharing_mode"]
    ltype = cache["layer_type"]

    attn: Gemma4Attention = cache["mod"]
    grad_o_flat = torch.matmul(grad_y, attn.o_proj.weight.detach().float())
    grad_o = grad_o_flat.view(k_cot, seq_len, h_n, d_h).transpose(1, 2)  # (K, H, S, D)
    probs = cache["probs"]

    grad_v_att = torch.einsum("hqk,chqd->chkd", probs, grad_o)
    if groups > 1:
        grad_v_h = grad_v_att.view(k_cot, h_kv, groups, seq_len, d_h).sum(dim=2)
    else:
        grad_v_h = grad_v_att

    if rules == "relp":
        if mode == "reuse":
            # Track 3 verified property: under RelP (frozen attn weights), M5 KV-reuse layers
            # cannot pull V back into current layer x; V gradient routes to store layer only
            # if store layer is downstream of intervention (accumulate into grad_shared_kv).
            if ltype in grad_shared_kv:
                prev_k, prev_v = grad_shared_kv[ltype]
                grad_shared_kv[ltype] = (prev_k, prev_v + grad_v_h)
            else:
                grad_shared_kv[ltype] = (torch.zeros_like(grad_v_h), grad_v_h)
            return torch.zeros_like(grad_y)
        if mode == "store" and ltype in grad_shared_kv:
            _, shared_gv = grad_shared_kv.pop(ltype)
            grad_v_h = grad_v_h + shared_gv
        grad_v_in = _rmsnorm_vjp(
            grad_v_h.transpose(1, 2), cache["v_norm_cache"], rules="relp"
        ).reshape(k_cot, seq_len, h_kv * d_h)
        if cache["attention_k_eq_v"]:
            assert attn.k_proj is not None
            w_target = attn.k_proj.weight.detach().float()
        else:
            assert attn.v_proj is not None
            w_target = attn.v_proj.weight.detach().float()
        return torch.matmul(grad_v_in, w_target)

    # Exact Jacobian ("true"): differentiate Q, K, V, RoPE, q_norm, k_norm, unscaled v_norm
    grad_p = torch.einsum("chqd,hkd->chqk", grad_o, cache["v_att"])
    dot_p = (grad_p * probs.unsqueeze(0)).sum(dim=-1, keepdim=True)
    grad_s = probs.unsqueeze(0) * (grad_p - dot_p)

    grad_q_rope = cache["scaling"] * torch.einsum("chqk,hkd->chqd", grad_s, cache["k_att"])
    grad_k_att = cache["scaling"] * torch.einsum("chqk,hqd->chkd", grad_s, cache["q_rope"])
    if groups > 1:
        grad_k_rope = grad_k_att.view(k_cot, h_kv, groups, seq_len, d_h).sum(dim=2)
    else:
        grad_k_rope = grad_k_att

    cos = cache["cos"].unsqueeze(0)
    sin = cache["sin"].unsqueeze(0)
    grad_q_normed = apply_rope_inverse(grad_q_rope, cos, sin).transpose(1, 2)
    grad_q_in = _rmsnorm_vjp(grad_q_normed, cache["q_norm_cache"], rules="true").reshape(
        k_cot, seq_len, h_n * d_h
    )
    grad_x = torch.matmul(grad_q_in, attn.q_proj.weight.detach().float())

    if mode == "reuse":
        if ltype in grad_shared_kv:
            prev_k, prev_v = grad_shared_kv[ltype]
            grad_shared_kv[ltype] = (prev_k + grad_k_rope, prev_v + grad_v_h)
        else:
            grad_shared_kv[ltype] = (grad_k_rope, grad_v_h)
        return grad_x

    if mode == "store" and ltype in grad_shared_kv:
        shared_gk, shared_gv = grad_shared_kv.pop(ltype)
        grad_k_rope = grad_k_rope + shared_gk
        grad_v_h = grad_v_h + shared_gv

    grad_k_normed = apply_rope_inverse(grad_k_rope, cos, sin).transpose(1, 2)
    grad_k_in = _rmsnorm_vjp(grad_k_normed, cache["k_norm_cache"], rules="true").reshape(
        k_cot, seq_len, h_kv * d_h
    )
    grad_v_in = _rmsnorm_vjp(grad_v_h.transpose(1, 2), cache["v_norm_cache"], rules="true").reshape(
        k_cot, seq_len, h_kv * d_h
    )

    assert attn.k_proj is not None
    w_k = attn.k_proj.weight.detach().float()
    if cache["attention_k_eq_v"]:
        return grad_x + torch.matmul(grad_k_in + grad_v_in, w_k)
    assert attn.v_proj is not None
    return (
        grad_x
        + torch.matmul(grad_k_in, w_k)
        + torch.matmul(grad_v_in, attn.v_proj.weight.detach().float())
    )


def _deltanet_primal(x: torch.Tensor, dn: GatedDeltaNet) -> tuple[torch.Tensor, dict[str, Any]]:
    seq_len = x.shape[0]
    x_f = x.float()
    w_qkv = dn.in_proj_qkv.weight.detach().float()
    w_z = dn.in_proj_z.weight.detach().float()
    w_b = dn.in_proj_b.weight.detach().float()
    w_a = dn.in_proj_a.weight.detach().float()
    w_conv = dn.conv1d.weight.detach().float()
    w_out = dn.out_proj.weight.detach().float()

    qkv_raw = x_f @ w_qkv.T  # (S, 3*inner)
    qkv_conv = F.conv1d(
        qkv_raw.T.unsqueeze(0),
        w_conv,
        groups=3 * dn.inner_dim,
        padding=dn.conv_kernel_size - 1,
    )[0, :, :seq_len].T  # (S, 3*inner)
    qkv = F.silu(qkv_conv)
    q_pre, k_pre, v_raw = qkv.chunk(3, dim=-1)

    q_pre_h = q_pre.view(seq_len, dn.num_heads, dn.head_dim)
    k_pre_h = k_pre.view(seq_len, dn.num_heads, dn.head_dim)
    v_h = v_raw.view(seq_len, dn.num_heads, dn.head_dim)

    dn_eps = float(getattr(dn, "variance_epsilon", getattr(dn, "eps", 1e-6)))
    q_inv = torch.rsqrt((q_pre_h * q_pre_h).sum(dim=-1, keepdim=True) + dn_eps)
    k_inv = torch.rsqrt((k_pre_h * k_pre_h).sum(dim=-1, keepdim=True) + dn_eps)
    q = q_pre_h * q_inv
    k = k_pre_h * k_inv

    b_raw = x_f @ w_b.T
    beta = torch.sigmoid(b_raw)  # (S, H)
    a_raw = x_f @ w_a.T + dn.dt_bias.detach().float()
    a_exp = torch.exp(dn.A_log.detach().float())
    decay = torch.exp(-a_exp * F.softplus(a_raw))  # (S, H)

    state = torch.zeros(
        (dn.num_heads, dn.head_dim, dn.head_dim), device=x.device, dtype=torch.float32
    )
    states_before: list[torch.Tensor] = []
    states_dec: list[torch.Tensor] = []
    states_after: list[torch.Tensor] = []
    sk_list: list[torch.Tensor] = []
    dv_list: list[torch.Tensor] = []
    outs: list[torch.Tensor] = []

    for t in range(seq_len):
        states_before.append(state)
        s_dec = state * decay[t].unsqueeze(-1).unsqueeze(-1)
        states_dec.append(s_dec)
        sk = torch.einsum("hij,hj->hi", s_dec, k[t])
        sk_list.append(sk)
        dv = (v_h[t] - sk) * beta[t].unsqueeze(-1)
        dv_list.append(dv)
        state = s_dec + torch.einsum("hi,hj->hij", dv, k[t])
        states_after.append(state)
        outs.append(torch.einsum("hij,hj->hi", state, q[t]))

    o = torch.stack(outs, dim=0)  # (S, H, D)
    o_normed, o_norm_cache = _rmsnorm_primal(o, dn.norm)
    z = (x_f @ w_z.T).view(seq_len, dn.num_heads, dn.head_dim)
    gate_z = F.silu(z) if dn.output_gate_type == "silu" else torch.sigmoid(z)
    o_gated = (o_normed * gate_z).reshape(seq_len, dn.inner_dim)
    y = o_gated @ w_out.T
    return y, {
        "qkv_conv": qkv_conv,
        "q_pre_h": q_pre_h,
        "k_pre_h": k_pre_h,
        "q_inv": q_inv,
        "k_inv": k_inv,
        "q": q,
        "k": k,
        "v_h": v_h,
        "beta": beta,
        "a_raw": a_raw,
        "a_exp": a_exp,
        "decay": decay,
        "states_before": states_before,
        "states_dec": states_dec,
        "states_after": states_after,
        "sk_list": sk_list,
        "dv_list": dv_list,
        "o_normed": o_normed,
        "o_norm_cache": o_norm_cache,
        "z": z,
        "gate_z": gate_z,
        "output_gate_type": dn.output_gate_type,
        "conv_kernel_size": dn.conv_kernel_size,
        "num_heads": dn.num_heads,
        "head_dim": dn.head_dim,
        "inner_dim": dn.inner_dim,
        "mod": dn,
    }


def _deltanet_vjp(grad_y: torch.Tensor, cache: dict[str, Any], *, rules: str) -> torch.Tensor:
    k_cot, seq_len, _ = grad_y.shape
    h_n = cache["num_heads"]
    d_h = cache["head_dim"]
    inner = cache["inner_dim"]

    dn: GatedDeltaNet = cache["mod"]
    grad_o_gated = torch.matmul(grad_y, dn.out_proj.weight.detach().float()).view(
        k_cot, seq_len, h_n, d_h
    )
    gate_z = cache["gate_z"].unsqueeze(0)
    grad_o_normed = grad_o_gated * gate_z

    if rules == "true":
        z = cache["z"].unsqueeze(0)
        if cache["output_gate_type"] == "silu":
            g_prime = silu_grad(z)
        else:
            g_prime = gate_z * (1.0 - gate_z)
        grad_z = (grad_o_gated * cache["o_normed"].unsqueeze(0) * g_prime).reshape(
            k_cot, seq_len, inner
        )
        grad_x = torch.matmul(grad_z, dn.in_proj_z.weight.detach().float())
    else:
        grad_x = torch.zeros_like(grad_y)

    grad_o = _rmsnorm_vjp(grad_o_normed, cache["o_norm_cache"], rules=rules)  # (K, S, H, D)

    grad_q = torch.zeros((k_cot, seq_len, h_n, d_h), device=grad_y.device, dtype=torch.float32)
    grad_k = torch.zeros((k_cot, seq_len, h_n, d_h), device=grad_y.device, dtype=torch.float32)
    grad_v = torch.zeros((k_cot, seq_len, h_n, d_h), device=grad_y.device, dtype=torch.float32)
    grad_beta = torch.zeros((k_cot, seq_len, h_n), device=grad_y.device, dtype=torch.float32)
    grad_decay = torch.zeros((k_cot, seq_len, h_n), device=grad_y.device, dtype=torch.float32)

    grad_s_next = torch.zeros((k_cot, h_n, d_h, d_h), device=grad_y.device, dtype=torch.float32)
    q = cache["q"]
    k = cache["k"]
    v_h = cache["v_h"]
    beta = cache["beta"]
    decay = cache["decay"]

    for t in range(seq_len - 1, -1, -1):
        g_ot = grad_o[:, t]  # (K, H, D)
        g_st = grad_s_next + torch.einsum("khi,hj->khij", g_ot, q[t])
        if rules == "true":
            grad_q[:, t] = torch.einsum("hij,khi->khj", cache["states_after"][t], g_ot)

        g_dv = torch.einsum("khij,hj->khi", g_st, k[t])
        bt = beta[t].unsqueeze(0).unsqueeze(-1)  # (1, H, 1)
        grad_v[:, t] = g_dv * bt
        g_sk = -g_dv * bt
        g_s_dec = g_st + torch.einsum("khi,hj->khij", g_sk, k[t])

        if rules == "true":
            grad_beta[:, t] = torch.einsum("khi,hi->kh", g_dv, v_h[t] - cache["sk_list"][t])
            grad_k[:, t] = torch.einsum("khij,hi->khj", g_st, cache["dv_list"][t]) + torch.einsum(
                "hij,khi->khj", cache["states_dec"][t], g_sk
            )
            grad_decay[:, t] = torch.einsum("khij,hij->kh", g_s_dec, cache["states_before"][t])

        grad_s_next = g_s_dec * decay[t].unsqueeze(0).unsqueeze(-1).unsqueeze(-1)

    if rules == "true":
        grad_q_pre = _l2norm_vjp(grad_q, cache["q_pre_h"], cache["q_inv"], rules="true")
        grad_k_pre = _l2norm_vjp(grad_k, cache["k_pre_h"], cache["k_inv"], rules="true")
    else:
        grad_q_pre = grad_q  # zeros
        grad_k_pre = grad_k  # zeros

    grad_qkv = torch.cat(
        [
            grad_q_pre.reshape(k_cot, seq_len, inner),
            grad_k_pre.reshape(k_cot, seq_len, inner),
            grad_v.reshape(k_cot, seq_len, inner),
        ],
        dim=-1,
    )
    qkv_conv = cache["qkv_conv"].unsqueeze(0)
    if rules == "true":
        grad_qkv_conv = grad_qkv * silu_grad(qkv_conv)
    else:
        grad_qkv_conv = grad_qkv * _activation_secant(qkv_conv, "silu")

    # Exact adjoint of causal conv1d(..., padding=K_c-1)[..., :seq_len]
    k_c = cache["conv_kernel_size"]
    grad_padded = F.pad(grad_qkv_conv.transpose(1, 2), (0, k_c - 1))  # (K, 3*inner, S + k_c - 1)
    grad_qkv_raw = F.conv_transpose1d(
        grad_padded, dn.conv1d.weight.detach().float(), groups=3 * inner, padding=k_c - 1
    ).transpose(1, 2)
    grad_x = grad_x + torch.matmul(grad_qkv_raw, dn.in_proj_qkv.weight.detach().float())

    if rules == "true":
        g_b_raw = grad_beta * (beta * (1.0 - beta)).unsqueeze(0)
        g_a_raw = grad_decay * (
            decay * (-cache["a_exp"].unsqueeze(0)) * torch.sigmoid(cache["a_raw"])
        ).unsqueeze(0)
        grad_x = (
            grad_x
            + torch.matmul(g_b_raw, dn.in_proj_b.weight.detach().float())
            + torch.matmul(g_a_raw, dn.in_proj_a.weight.detach().float())
        )

    return grad_x


# ---------------------------------------------------------------------------
# Sparse MoE & Qwen4 Hyper-Connection Primal + VJP
# ---------------------------------------------------------------------------


def _grouped_mm_or_sliced(
    x_2d: torch.Tensor,
    w_3d: torch.Tensor,
    offs: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Execute F.grouped_mm(x_2d, w_3d, offs=offs) with exact contiguous-slice fallback."""
    if hasattr(F, "grouped_mm"):
        try:
            return F.grouped_mm(x_2d, w_3d, offs=offs), True
        except (RuntimeError, NotImplementedError):
            pass
    out = torch.empty((x_2d.shape[0], w_3d.shape[2]), device=x_2d.device, dtype=x_2d.dtype)
    start = 0
    for eid, end in enumerate(offs.tolist()):
        if end > start:
            out[start:end] = x_2d[start:end] @ w_3d[eid]
        start = end
    return out, False


def _moe_experts_grouped_primal(
    x_f: torch.Tensor,
    top_idx: torch.Tensor,
    experts: nn.Module,
    *,
    num_experts: int,
    activation: str,
    tp_reduce: Callable[[torch.Tensor], torch.Tensor] | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Sort (token, slot) pairs ONCE by expert id and run F.grouped_mm primal."""
    seq_len, d_model = x_f.shape
    top_k = int(top_idx.shape[1])
    n_pairs = seq_len * top_k
    flat_ids = top_idx.reshape(-1).long()
    tok_idx = torch.arange(seq_len, device=x_f.device, dtype=torch.long).repeat_interleave(top_k)
    slot_idx = torch.arange(top_k, device=x_f.device, dtype=torch.long).repeat(seq_len)

    order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    sorted_tok = tok_idx[order]
    sorted_slot = slot_idx[order]
    counts = torch.bincount(sorted_ids, minlength=num_experts).to(torch.int32)
    offs = counts.cumsum(dim=0, dtype=torch.int32)

    gu_all = experts.gate_up_proj.detach().float()
    down_all = experts.down_proj.detach().float()
    x_sorted = x_f.index_select(0, sorted_tok).contiguous()
    gu_out, used_gmm_gu = _grouped_mm_or_sliced(x_sorted, gu_all.transpose(1, 2), offs)
    g_sorted, u_sorted = gu_out.chunk(2, dim=-1)
    phi_g_sorted = apply_activation(g_sorted, activation)
    act_sorted = (phi_g_sorted * u_sorted).contiguous()
    down_out_sorted, used_gmm_down = _grouped_mm_or_sliced(
        act_sorted, down_all.transpose(1, 2), offs
    )

    flat_pair_idx = sorted_tok * top_k + sorted_slot
    slot_outs_flat = torch.empty((n_pairs, d_model), device=x_f.device, dtype=torch.float32)
    slot_outs_flat[flat_pair_idx] = down_out_sorted
    slot_outs = slot_outs_flat.view(seq_len, top_k, d_model)
    if tp_reduce is not None:
        slot_outs = tp_reduce(slot_outs)

    return slot_outs, {
        "sorted_tok": sorted_tok,
        "sorted_slot": sorted_slot,
        "offs": offs,
        "g_sorted": g_sorted.contiguous(),
        "u_sorted": u_sorted.contiguous(),
        "phi_g_sorted": phi_g_sorted.contiguous(),
        "used_grouped_mm": bool(used_gmm_gu and used_gmm_down),
    }


def _moe_experts_grouped_vjp(
    grad_y: torch.Tensor,
    top_w: torch.Tensor,
    slot_outs: torch.Tensor,
    grouped_cache: dict[str, Any],
    experts: nn.Module,
    *,
    activation: str,
    rules: str,
    relp_beta: float = 0.5,
    moe_k_chunk: int = DEFAULT_MOE_K_CHUNK,
    tp_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-resort F.grouped_mm batched VJP using contiguous offs * kc micro-chunking.

    Live Stage 1A verdict (TPU v6e-4, M7 TP4): processing K cotangents in
    micro-chunks of kc <= moe_k_chunk (default 16) with contiguous (N, kc, d) layout
    and offs_k = offs * kc reuses the primal expert sort order with zero re-sorting
    and bounds M7 TP4 K=128 peak HBM to 28.01 GiB/chip.
    """
    k_cot, seq_len, d_model = grad_y.shape
    top_k = int(top_w.shape[1])
    sorted_tok: torch.Tensor = grouped_cache["sorted_tok"]
    sorted_slot: torch.Tensor = grouped_cache["sorted_slot"]
    offs: torch.Tensor = grouped_cache["offs"]
    g_s: torch.Tensor = grouped_cache["g_sorted"]
    u_s: torch.Tensor = grouped_cache["u_sorted"]
    phi_g_s: torch.Tensor = grouped_cache["phi_g_sorted"]
    n_pairs = int(sorted_tok.shape[0])
    d_inter = int(g_s.shape[-1])

    if rules == "true":
        grad_w_slots = torch.einsum("ksd,std->kst", grad_y, slot_outs)
    else:
        grad_w_slots = torch.zeros(
            (k_cot, seq_len, top_k), device=grad_y.device, dtype=torch.float32
        )

    sorted_w = top_w[sorted_tok, sorted_slot]  # (N,)
    gu_all = experts.gate_up_proj.detach().float()
    down_all = experts.down_proj.detach().float()
    grad_x_routed = torch.zeros(
        (k_cot, seq_len, d_model), device=grad_y.device, dtype=torch.float32
    )
    step = max(1, int(moe_k_chunk))
    for k0 in range(0, k_cot, step):
        k1 = min(k_cot, k0 + step)
        kc = k1 - k0
        gy_chunk = grad_y[k0:k1]  # (kc, S, d)
        gy_tok = gy_chunk.index_select(1, sorted_tok)  # (kc, N, d)
        gy_e = (gy_tok * sorted_w.view(1, n_pairs, 1)).transpose(0, 1).contiguous()
        offs_k = (offs * kc).to(torch.int32)
        grad_m_flat, _ = _grouped_mm_or_sliced(
            gy_e.reshape(n_pairs * kc, d_model), down_all, offs_k
        )
        grad_m = grad_m_flat.view(n_pairs, kc, d_inter)

        g_b = g_s.unsqueeze(1)
        u_b = u_s.unsqueeze(1)
        phi_b = phi_g_s.unsqueeze(1)
        if rules == "true":
            grad_g = grad_m * u_b * apply_activation_grad(g_b, activation)
            grad_u = grad_m * phi_b
        else:
            beta = float(relp_beta)
            grad_u = (1.0 - beta) * grad_m * phi_b
            if beta != 0.0:
                grad_g = beta * grad_m * u_b * _activation_secant(g_b, activation)
            else:
                grad_g = torch.zeros_like(grad_u)
        grad_gu = torch.cat([grad_g, grad_u], dim=-1).contiguous()
        grad_x_flat, _ = _grouped_mm_or_sliced(
            grad_gu.reshape(n_pairs * kc, 2 * d_inter), gu_all, offs_k
        )
        grad_x_sorted = grad_x_flat.view(n_pairs, kc, d_model).transpose(0, 1)
        grad_x_routed[k0:k1].index_add_(1, sorted_tok, grad_x_sorted)

    if tp_reduce is not None:
        grad_x_routed = tp_reduce(grad_x_routed)
    return grad_x_routed, grad_w_slots


def _qwen_moe_primal(
    x: torch.Tensor,
    moe: QwenSparseMoEBlock,
    *,
    tp_all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    x_f = x.float()
    w_gate = moe.gate.weight.detach().float()
    logits = x_f @ w_gate.T
    probs = F.softmax(logits, dim=-1)
    top_p, top_idx = torch.topk(probs, k=moe.top_k, dim=-1)
    z_sum = top_p.sum(dim=-1, keepdim=True)
    top_w = top_p / z_sum  # (S, top_k)

    tp_reduce = _resolve_tp_reduce(moe.experts, tp_all_reduce_fn)
    slot_outs, grouped_cache = _moe_experts_grouped_primal(
        x_f,
        top_idx,
        moe.experts,
        num_experts=moe.num_experts,
        activation="silu",
        tp_reduce=tp_reduce,
    )
    routed_out = (slot_outs * top_w.unsqueeze(-1)).sum(dim=1)

    sh_out, sh_cache = _gated_mlp_primal(x_f, moe.shared_expert)
    w_sg = moe.shared_expert_gate.weight.detach().float()
    sh_gate = torch.sigmoid(x_f @ w_sg.T)  # (S, 1)
    y = routed_out + sh_gate * sh_out
    return y, {
        "mod": moe,
        "probs": probs,
        "top_idx": top_idx,
        "top_w": top_w,
        "z_sum": z_sum,
        "grouped_cache": grouped_cache,
        "slot_outs": slot_outs,
        "sh_out": sh_out,
        "sh_cache": sh_cache,
        "sh_gate": sh_gate,
        "num_experts": moe.num_experts,
        "top_k": moe.top_k,
    }


def _qwen_moe_vjp(
    grad_y: torch.Tensor,
    cache: dict[str, Any],
    *,
    rules: str,
    relp_beta: float = 0.5,
    moe_k_chunk: int = DEFAULT_MOE_K_CHUNK,
    tp_all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    k_cot, seq_len, _ = grad_y.shape
    moe: QwenSparseMoEBlock = cache["mod"]
    tp_reduce = _resolve_tp_reduce(moe.experts, tp_all_reduce_fn)
    top_w = cache["top_w"]
    top_idx = cache["top_idx"]
    grad_x, grad_w_slots = _moe_experts_grouped_vjp(
        grad_y,
        top_w,
        cache["slot_outs"],
        cache["grouped_cache"],
        moe.experts,
        activation="silu",
        rules=rules,
        relp_beta=relp_beta,
        moe_k_chunk=moe_k_chunk,
        tp_reduce=tp_reduce,
    )

    if rules == "true":
        # Backprop through top-k renorm + softmax + replicated router gate
        dot_w = (grad_w_slots * top_w.unsqueeze(0)).sum(dim=-1, keepdim=True)
        grad_top_p = (grad_w_slots - dot_w) / cache["z_sum"].unsqueeze(0)
        grad_probs = torch.zeros(
            (k_cot, seq_len, cache["num_experts"]), device=grad_y.device, dtype=torch.float32
        )
        grad_probs.scatter_add_(-1, top_idx.unsqueeze(0).expand(k_cot, -1, -1), grad_top_p)
        probs = cache["probs"].unsqueeze(0)
        grad_logits = probs * (grad_probs - (grad_probs * probs).sum(dim=-1, keepdim=True))
        grad_x = grad_x + torch.matmul(grad_logits, moe.gate.weight.detach().float())

    # Replicated shared expert branch
    sh_gate = cache["sh_gate"].unsqueeze(0)
    grad_sh = _gated_mlp_vjp(grad_y * sh_gate, cache["sh_cache"], rules=rules, relp_beta=relp_beta)
    grad_x = grad_x + grad_sh
    if rules == "true":
        grad_sg = (grad_y * cache["sh_out"].unsqueeze(0)).sum(dim=-1, keepdim=True)
        grad_sg_pre = grad_sg * sh_gate * (1.0 - sh_gate)
        grad_x = grad_x + torch.matmul(grad_sg_pre, moe.shared_expert_gate.weight.detach().float())

    return grad_x


def _qwen4_hc_select_primal(
    h_4: torch.Tensor, hc: Qwen4HyperConnection
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    h_hat, norm_cache = _grouped_rmsnorm_primal(h_4, hc.hc_norm)
    inv_c = 1.0 / float(hc.hc_count)
    w_down = hc.input_mix_weight_down.weight.detach().float()
    w_up = hc.input_mix_weight_up.weight.detach().float()

    d_raw = inv_c * (h_hat @ w_down.T)
    d_act = F.silu(d_raw)
    g_pre_flat = torch.sigmoid(d_act @ w_up.T)

    seq_len = h_4.shape[0]
    h_hat_4 = h_hat.view(seq_len, hc.hc_count, hc.hidden_size)
    g_pre = g_pre_flat.view(seq_len, hc.hc_count, hc.hidden_size)
    x_in = inv_c * (g_pre * h_hat_4).sum(dim=-2)
    cache = {
        "norm_cache": norm_cache,
        "h_hat": h_hat,
        "h_hat_4": h_hat_4,
        "d_raw": d_raw,
        "d_act": d_act,
        "g_pre_flat": g_pre_flat,
        "g_pre": g_pre,
        "mod": hc,
        "hc_count": hc.hc_count,
        "hidden_size": hc.hidden_size,
        "inv_c": inv_c,
    }
    return x_in, h_hat, cache


def _qwen4_hc_select_vjp(
    grad_x_in: torch.Tensor,
    cache: dict[str, Any],
    *,
    rules: str,
    extra_grad_h_hat: torch.Tensor | None = None,
) -> torch.Tensor:
    k_cot, seq_len, _ = grad_x_in.shape
    inv_c = cache["inv_c"]
    hc_c = cache["hc_count"]
    d = cache["hidden_size"]

    # x_in = inv_c * sum_s g_pre_s * h_hat_s
    grad_h_hat_4 = inv_c * cache["g_pre"].unsqueeze(0) * grad_x_in.unsqueeze(-2)
    grad_h_hat = grad_h_hat_4.reshape(k_cot, seq_len, hc_c * d)

    if rules == "true":
        grad_g_pre = (inv_c * cache["h_hat_4"].unsqueeze(0) * grad_x_in.unsqueeze(-2)).reshape(
            k_cot, seq_len, hc_c * d
        )
        gp = cache["g_pre_flat"].unsqueeze(0)
        grad_u_raw = grad_g_pre * gp * (1.0 - gp)
        hc: Qwen4HyperConnection = cache["mod"]
        grad_d_act = torch.matmul(grad_u_raw, hc.input_mix_weight_up.weight.detach().float())
        grad_d_raw = grad_d_act * silu_grad(cache["d_raw"].unsqueeze(0))
        grad_h_hat = grad_h_hat + inv_c * torch.matmul(
            grad_d_raw, hc.input_mix_weight_down.weight.detach().float()
        )

    if extra_grad_h_hat is not None:
        grad_h_hat = grad_h_hat + extra_grad_h_hat

    return _grouped_rmsnorm_vjp(grad_h_hat, cache["norm_cache"], rules=rules)


# ---------------------------------------------------------------------------
# Full-Model Primal Cache & Batched-Cotangent VJP Engine
# ---------------------------------------------------------------------------


@dataclass
class PrimalLinearizationCache:
    """Compact @torch.no_grad() primal linearization state for one prompt."""

    arch_family: str
    seq_len: int
    d_model: int
    num_layers: int
    target_endpoint: str
    target_layer_inclusive: int
    layer_caches: list[dict[str, Any]]
    write_z_by_layer: dict[int, torch.Tensor]
    final_repr: torch.Tensor
    final_norm_cache: dict[str, Any] | None = None
    final_hc_cache: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _infer_arch_family(adapter: BaseTorchModelAdapter) -> str:
    if isinstance(adapter, Qwen4MoEAdapter):
        return "qwen4_moe"
    if isinstance(adapter, Qwen35MoEAdapter):
        return "qwen35_moe"
    if isinstance(adapter, Qwen35DenseAdapter):
        return "qwen35_dense"
    if isinstance(adapter, Gemma4MoEAdapter):
        return "gemma4_moe"
    if isinstance(adapter, Gemma4DenseAdapter):
        return "gemma4_dense"
    raise TypeError(f"Unsupported adapter type for primal VJP: {type(adapter).__name__}")


class PrimalLinearizationEngine:
    """@torch.no_grad() primal-linearization + batched-cotangent VJP engine (K=64..256).

    Computes exact J-Lens (rules="true") and RelP R-Lens/J++ (rules="relp") Jacobians
    J_L = d(h_target) / d(z_L) of shape [d_out, d_in] in pure matrix-multiply VJP sweeps
    without constructing any PyTorch autograd graph.
    """

    def __init__(
        self,
        adapter: BaseTorchModelAdapter,
        *,
        cotangent_chunk_size: int = 64,
        moe_k_chunk: int = DEFAULT_MOE_K_CHUNK,
        relp_beta: float = 0.5,
        tp_all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if cotangent_chunk_size < 1:
            raise ValueError(f"cotangent_chunk_size must be >= 1, got {cotangent_chunk_size}")
        if moe_k_chunk < 1:
            raise ValueError(f"moe_k_chunk must be >= 1, got {moe_k_chunk}")
        self.adapter = adapter
        self.arch_family = _infer_arch_family(adapter)
        self.cotangent_chunk_size = int(cotangent_chunk_size)
        self.moe_k_chunk = int(moe_k_chunk)
        self.relp_beta = float(relp_beta)
        # Layer-level tensor-parallel expert collective (distinct from DP corpus reduction)
        self.tp_all_reduce_fn = tp_all_reduce_fn
        self.all_reduce_fn = all_reduce_fn

    def _resolve_target_layer(self, target_endpoint: str) -> int:
        n_layers = self.adapter.num_layers
        if target_endpoint == "final":
            return n_layers - 1
        if target_endpoint == "penultimate":
            if n_layers < 2:
                raise ValueError("penultimate endpoint requires at least 2 layers")
            return n_layers - 2
        raise ValueError(
            f"target_endpoint must be 'final' or 'penultimate', got {target_endpoint!r}"
        )

    @torch.no_grad()
    def run_primal(
        self,
        prompt_tokens: Sequence[int],
        *,
        target_endpoint: str = "final",
        include_final_norm: bool = True,
    ) -> PrimalLinearizationCache:
        """Run ONE @torch.no_grad() primal pass caching linearizations for all layers."""
        if self.arch_family == "qwen4_moe":
            assert_m4_autocast_disabled("M4")

        ids = torch.tensor([list(prompt_tokens)], dtype=torch.long, device=self.adapter.device)
        seq_len = int(ids.shape[1])
        target_idx = self._resolve_target_layer(target_endpoint)
        bb = self.adapter.backbone
        d_model = int(self.adapter.model.lm_head.weight.shape[1])

        layer_caches: list[dict[str, Any]] = []
        write_z_by_layer: dict[int, torch.Tensor] = {}

        if self.arch_family in {"qwen35_dense", "qwen35_moe"}:
            h = bb.embed_tokens(ids)[0].float()
            for i in range(target_idx + 1):
                blk = bb.layers[i]
                in_normed, in_norm_c = _rmsnorm_primal(h, blk.input_layernorm)
                if blk.linear_attn is not None:
                    attn_out, attn_c = _deltanet_primal(in_normed, blk.linear_attn)
                    attn_kind = "deltanet"
                else:
                    attn_out, attn_c = _qwen_full_attn_primal(in_normed, blk.self_attn)
                    attn_kind = "qwen_full"
                post_attn = h + attn_out
                mlp_in, post_attn_norm_c = _rmsnorm_primal(post_attn, blk.post_attention_layernorm)
                if self.arch_family == "qwen35_dense":
                    z_l, mlp_c = _gated_mlp_primal(mlp_in, blk.mlp)
                else:
                    z_l, mlp_c = _qwen_moe_primal(
                        mlp_in, blk.mlp, tp_all_reduce_fn=self.tp_all_reduce_fn
                    )
                h = post_attn + z_l
                write_z_by_layer[i] = z_l.detach().clone()
                layer_caches.append(
                    {
                        "in_norm_c": in_norm_c,
                        "attn_kind": attn_kind,
                        "attn_c": attn_c,
                        "post_attn_norm_c": post_attn_norm_c,
                        "mlp_c": mlp_c,
                    }
                )
            if include_final_norm:
                final_repr, final_norm_c = _rmsnorm_primal(h, bb.norm)
            else:
                final_repr, final_norm_c = h, None
            return PrimalLinearizationCache(
                arch_family=self.arch_family,
                seq_len=seq_len,
                d_model=d_model,
                num_layers=self.adapter.num_layers,
                target_endpoint=target_endpoint,
                target_layer_inclusive=target_idx,
                layer_caches=layer_caches,
                write_z_by_layer=write_z_by_layer,
                final_repr=final_repr,
                final_norm_cache=final_norm_c,
            )

        if self.arch_family == "qwen4_moe":
            hc_count = int(bb.hyper_connection_mixer.hc_count)
            model_dtype = self.adapter.dtype
            h = bb.embed_tokens(ids)[0].float().repeat(1, hc_count)
            for i in range(target_idx + 1):
                blk = bb.layers[i]
                if getattr(blk, "ple", None) is not None:
                    h = blk.ple(h.unsqueeze(0).to(model_dtype), ids)[0].float()
                attn_in, h_hat_a, hc_a_c = _qwen4_hc_select_primal(h, blk.attn_hyper_connection)
                w_inj_a = _qwen4_injection_weights_fp32(blk.attn_hyper_connection, h_hat_a)
                if blk.linear_attn is not None:
                    attn_out, attn_c = _deltanet_primal(attn_in, blk.linear_attn)
                    attn_kind = "deltanet"
                else:
                    attn_out, attn_c = _qwen_full_attn_primal(attn_in, blk.self_attn)
                    attn_kind = "qwen_full"
                post_attn = _qwen4_combine_fp32(h, w_inj_a, attn_out)

                mlp_in, h_hat_m, hc_m_c = _qwen4_hc_select_primal(
                    post_attn, blk.mlp_hyper_connection
                )
                w_inj_m = _qwen4_injection_weights_fp32(blk.mlp_hyper_connection, h_hat_m)
                z_l, mlp_c = _qwen_moe_primal(
                    mlp_in, blk.mlp, tp_all_reduce_fn=self.tp_all_reduce_fn
                )
                h = _qwen4_combine_fp32(post_attn, w_inj_m, z_l)
                write_z_by_layer[i] = z_l.detach().clone()
                layer_caches.append(
                    {
                        "blk": blk,
                        "hc_a_c": hc_a_c,
                        "w_inj_a": w_inj_a,
                        "attn_out": attn_out,
                        "attn_kind": attn_kind,
                        "attn_c": attn_c,
                        "hc_m_c": hc_m_c,
                        "w_inj_m": w_inj_m,
                        "z_l": z_l,
                        "mlp_c": mlp_c,
                        "hc_count": hc_count,
                    }
                )
            final_repr, _, final_hc_c = _qwen4_hc_select_primal(h, bb.hyper_connection_mixer)
            return PrimalLinearizationCache(
                arch_family=self.arch_family,
                seq_len=seq_len,
                d_model=d_model,
                num_layers=self.adapter.num_layers,
                target_endpoint=target_endpoint,
                target_layer_inclusive=target_idx,
                layer_caches=layer_caches,
                write_z_by_layer=write_z_by_layer,
                final_repr=final_repr,
                final_hc_cache=final_hc_c,
            )

        if self.arch_family == "gemma4_moe":
            h = (bb.embed_tokens(ids)[0].float()) * float(bb.embed_scale)
            shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for i in range(target_idx + 1):
                blk = bb.layers[i]
                in_normed, in_norm_c = _rmsnorm_primal(h, blk.input_layernorm)
                attn_raw, attn_c = _gemma4_attn_primal(in_normed, blk.self_attn, shared_kv)
                attn_normed, post_attn_norm_c = _rmsnorm_primal(
                    attn_raw, blk.post_attention_layernorm
                )
                post_attn = h + attn_normed

                # Dense path h_1
                r1, pre1_c = _rmsnorm_primal(post_attn, blk.pre_feedforward_layernorm)
                dense_raw, dense_mlp_c = _gated_mlp_primal(r1, blk.mlp)
                h_1, post1_c = _rmsnorm_primal(dense_raw, blk.post_feedforward_layernorm_1)

                # Routed path h_2 (router reads raw post_attn!)
                rt_normed, rt_norm_c = _rmsnorm_primal(post_attn, blk.router.norm)
                rt_scale = blk.router.scale.detach().float() * (float(d_model) ** -0.5)
                rt_scaled = rt_normed * rt_scale
                w_rt_proj = blk.router.proj.weight.detach().float()
                rt_logits = rt_scaled @ w_rt_proj.T
                rt_probs = F.softmax(rt_logits, dim=-1)
                top_p, top_idx = torch.topk(rt_probs, k=blk.router.top_k, dim=-1)
                z_sum = top_p.sum(dim=-1, keepdim=True)
                renorm_p = top_p / z_sum
                per_exp_s = blk.router.per_expert_scale.detach().float()
                top_w = renorm_p * per_exp_s[top_idx]

                r2, pre2_c = _rmsnorm_primal(post_attn, blk.pre_feedforward_layernorm_2)
                tp_reduce = _resolve_tp_reduce(blk.experts, self.tp_all_reduce_fn)
                slot_outs, grouped_cache = _moe_experts_grouped_primal(
                    r2,
                    top_idx,
                    blk.experts,
                    num_experts=blk.router.num_experts,
                    activation="gelu_pytorch_tanh",
                    tp_reduce=tp_reduce,
                )
                routed_raw = (slot_outs * top_w.unsqueeze(-1)).sum(dim=1)

                h_2, post2_c = _rmsnorm_primal(routed_raw, blk.post_feedforward_layernorm_2)
                z_l = h_1 + h_2
                outer_normed, outer_norm_c = _rmsnorm_primal(z_l, blk.post_feedforward_layernorm)
                ls = float(blk.layer_scalar.detach().item())
                h = (post_attn + outer_normed) * ls
                write_z_by_layer[i] = z_l.detach().clone()
                layer_caches.append(
                    {
                        "blk": blk,
                        "in_norm_c": in_norm_c,
                        "attn_c": attn_c,
                        "post_attn_norm_c": post_attn_norm_c,
                        "pre1_c": pre1_c,
                        "dense_mlp_c": dense_mlp_c,
                        "post1_c": post1_c,
                        "rt_norm_c": rt_norm_c,
                        "rt_probs": rt_probs,
                        "top_idx": top_idx,
                        "renorm_p": renorm_p,
                        "z_sum": z_sum,
                        "top_w": top_w,
                        "pre2_c": pre2_c,
                        "grouped_cache": grouped_cache,
                        "slot_outs": slot_outs,
                        "num_experts": blk.router.num_experts,
                        "top_k": blk.router.top_k,
                        "post2_c": post2_c,
                        "outer_norm_c": outer_norm_c,
                        "layer_scalar": ls,
                    }
                )
            if include_final_norm:
                final_repr, final_norm_c = _rmsnorm_primal(h, bb.norm)
            else:
                final_repr, final_norm_c = h, None
            return PrimalLinearizationCache(
                arch_family=self.arch_family,
                seq_len=seq_len,
                d_model=d_model,
                num_layers=self.adapter.num_layers,
                target_endpoint=target_endpoint,
                target_layer_inclusive=target_idx,
                layer_caches=layer_caches,
                write_z_by_layer=write_z_by_layer,
                final_repr=final_repr,
                final_norm_cache=final_norm_c,
            )

        if self.arch_family == "gemma4_dense":
            inputs_embeds_native = bb.embed_tokens(ids) * float(bb.embed_scale)
            pli_all = bb.compute_per_layer_inputs(ids, inputs_embeds_native)
            h = inputs_embeds_native[0].float()
            shared_kv = {}
            for i in range(target_idx + 1):
                blk = bb.layers[i]
                in_normed, in_norm_c = _rmsnorm_primal(h, blk.input_layernorm)
                attn_raw, attn_c = _gemma4_attn_primal(in_normed, blk.self_attn, shared_kv)
                attn_normed, post_attn_norm_c = _rmsnorm_primal(
                    attn_raw, blk.post_attention_layernorm
                )
                post_attn = h + attn_normed
                mlp_in, pre_ffn_c = _rmsnorm_primal(post_attn, blk.pre_feedforward_layernorm)
                z_l, mlp_c = _gated_mlp_primal(mlp_in, blk.mlp)
                z_normed, post_ffn_c = _rmsnorm_primal(z_l, blk.post_feedforward_layernorm)
                h_mid = post_attn + z_normed

                ple_c: dict[str, Any] | None = None
                if blk.has_ple:
                    assert pli_all is not None
                    e_ple = pli_all[0, :, i, :].float()
                    w_pg = blk.per_layer_input_gate.weight.detach().float()
                    w_pp = blk.per_layer_projection.weight.detach().float()
                    pg_pre = h_mid @ w_pg.T
                    pg_act = gelu_pytorch_tanh(pg_pre)
                    p_raw = (pg_act * e_ple) @ w_pp.T
                    p_normed, p_norm_c = _rmsnorm_primal(p_raw, blk.post_per_layer_input_norm)
                    h_mid = h_mid + p_normed
                    ple_c = {
                        "blk": blk,
                        "e_ple": e_ple,
                        "pg_pre": pg_pre,
                        "p_norm_c": p_norm_c,
                    }

                ls = float(blk.layer_scalar.detach().item())
                h = h_mid * ls
                write_z_by_layer[i] = z_l.detach().clone()
                layer_caches.append(
                    {
                        "in_norm_c": in_norm_c,
                        "attn_c": attn_c,
                        "post_attn_norm_c": post_attn_norm_c,
                        "pre_ffn_c": pre_ffn_c,
                        "mlp_c": mlp_c,
                        "post_ffn_c": post_ffn_c,
                        "ple_c": ple_c,
                        "layer_scalar": ls,
                    }
                )
            if include_final_norm:
                final_repr, final_norm_c = _rmsnorm_primal(h, bb.norm)
            else:
                final_repr, final_norm_c = h, None
            return PrimalLinearizationCache(
                arch_family=self.arch_family,
                seq_len=seq_len,
                d_model=d_model,
                num_layers=self.adapter.num_layers,
                target_endpoint=target_endpoint,
                target_layer_inclusive=target_idx,
                layer_caches=layer_caches,
                write_z_by_layer=write_z_by_layer,
                final_repr=final_repr,
                final_norm_cache=final_norm_c,
            )

        raise RuntimeError(f"Unhandled arch_family={self.arch_family!r}")

    @torch.no_grad()
    def vjp_cotangent_sweep(
        self,
        cache: PrimalLinearizationCache,
        cotangents_final: torch.Tensor,
        *,
        readout_position: int,
        rules: str = "true",
        capture_layers: Sequence[int] | None = None,
    ) -> dict[int, torch.Tensor]:
        """Run one backward VJP sweep for K cotangent rows (K, d_out) at readout_position.

        Returns dict[layer -> grad_z_L of shape (K, seq_len, d_in)] for all requested layers.
        """
        if rules not in {"true", "relp"}:
            raise ValueError(f"rules must be 'true' or 'relp', got {rules!r}")

        k_cot = int(cotangents_final.shape[0])
        seq_len = cache.seq_len
        d_model = cache.d_model
        read_pos = seq_len + readout_position if readout_position < 0 else readout_position
        wanted = set(
            range(cache.target_layer_inclusive + 1) if capture_layers is None else capture_layers
        )
        min_layer = min(wanted) if wanted else 0

        grad_final_seq = torch.zeros(
            (k_cot, seq_len, d_model), device=cotangents_final.device, dtype=torch.float32
        )
        grad_final_seq[:, read_pos, :] = cotangents_final.float()

        grad_z_out: dict[int, torch.Tensor] = {}

        if cache.arch_family in {"qwen35_dense", "qwen35_moe"}:
            grad_h = (
                _rmsnorm_vjp(grad_final_seq, cache.final_norm_cache, rules=rules)
                if cache.final_norm_cache is not None
                else grad_final_seq
            )
            for i in range(cache.target_layer_inclusive, min_layer - 1, -1):
                lc = cache.layer_caches[i]
                # h = post_attn + z_L => d/dz_L = grad_h
                if i in wanted:
                    gz = grad_h.clone()
                    if self.all_reduce_fn is not None:
                        gz = self.all_reduce_fn(gz)
                    grad_z_out[i] = gz
                if i == min_layer:
                    break
                # Continue backward through MLP -> post_attn_norm -> attention -> in_norm
                if cache.arch_family == "qwen35_dense":
                    grad_mlp_in = _gated_mlp_vjp(
                        grad_h, lc["mlp_c"], rules=rules, relp_beta=self.relp_beta
                    )
                else:
                    grad_mlp_in = _qwen_moe_vjp(
                        grad_h,
                        lc["mlp_c"],
                        rules=rules,
                        relp_beta=self.relp_beta,
                        moe_k_chunk=self.moe_k_chunk,
                        tp_all_reduce_fn=self.tp_all_reduce_fn,
                    )
                grad_post_attn = grad_h + _rmsnorm_vjp(
                    grad_mlp_in, lc["post_attn_norm_c"], rules=rules
                )
                if lc["attn_kind"] == "deltanet":
                    grad_in_normed = _deltanet_vjp(grad_post_attn, lc["attn_c"], rules=rules)
                else:
                    grad_in_normed = _qwen_full_attn_vjp(grad_post_attn, lc["attn_c"], rules=rules)
                grad_h = grad_post_attn + _rmsnorm_vjp(grad_in_normed, lc["in_norm_c"], rules=rules)
            return grad_z_out

        if cache.arch_family == "qwen4_moe":
            assert cache.final_hc_cache is not None
            grad_h = _qwen4_hc_select_vjp(grad_final_seq, cache.final_hc_cache, rules=rules)
            for i in range(cache.target_layer_inclusive, min_layer - 1, -1):
                lc = cache.layer_caches[i]
                hc_c = lc["hc_count"]
                grad_h4 = grad_h.view(k_cot, seq_len, hc_c, d_model)
                w_inj_m = lc["w_inj_m"]  # (S, 4)
                # Through combine: H_out_s = post_attn_s + w_inj_m_s * z_L
                grad_z_l = (grad_h4 * w_inj_m.unsqueeze(0).unsqueeze(-1)).sum(dim=-2)
                if i in wanted:
                    gz = grad_z_l.clone()
                    if self.all_reduce_fn is not None:
                        gz = self.all_reduce_fn(gz)
                    grad_z_out[i] = gz
                if i == min_layer:
                    break

                blk = lc["blk"]
                extra_hh_m: torch.Tensor | None = None
                if rules == "true":
                    gw_m = (grad_h4 * lc["z_l"].unsqueeze(0).unsqueeze(-2)).sum(dim=-1)
                    gw_m_pre = gw_m * (w_inj_m * (1.0 - 0.5 * w_inj_m)).unsqueeze(0)
                    w_inj_m_w = blk.mlp_hyper_connection.block_inject_weight.weight.detach().float()
                    extra_hh_m = (1.0 / float(hc_c)) * torch.matmul(gw_m_pre, w_inj_m_w)

                grad_mlp_in = _qwen_moe_vjp(
                    grad_z_l,
                    lc["mlp_c"],
                    rules=rules,
                    relp_beta=self.relp_beta,
                    moe_k_chunk=self.moe_k_chunk,
                    tp_all_reduce_fn=self.tp_all_reduce_fn,
                )
                grad_post_attn = grad_h + _qwen4_hc_select_vjp(
                    grad_mlp_in, lc["hc_m_c"], rules=rules, extra_grad_h_hat=extra_hh_m
                )

                # Attention hyper-connection backward
                grad_pa4 = grad_post_attn.view(k_cot, seq_len, hc_c, d_model)
                w_inj_a = lc["w_inj_a"]
                grad_attn_out = (grad_pa4 * w_inj_a.unsqueeze(0).unsqueeze(-1)).sum(dim=-2)
                extra_hh_a: torch.Tensor | None = None
                if rules == "true":
                    gw_a = (grad_pa4 * lc["attn_out"].unsqueeze(0).unsqueeze(-2)).sum(dim=-1)
                    gw_a_pre = gw_a * (w_inj_a * (1.0 - 0.5 * w_inj_a)).unsqueeze(0)
                    w_inj_a_w = (
                        blk.attn_hyper_connection.block_inject_weight.weight.detach().float()
                    )
                    extra_hh_a = (1.0 / float(hc_c)) * torch.matmul(gw_a_pre, w_inj_a_w)

                if lc["attn_kind"] == "deltanet":
                    grad_attn_in = _deltanet_vjp(grad_attn_out, lc["attn_c"], rules=rules)
                else:
                    grad_attn_in = _qwen_full_attn_vjp(grad_attn_out, lc["attn_c"], rules=rules)
                grad_h = grad_post_attn + _qwen4_hc_select_vjp(
                    grad_attn_in, lc["hc_a_c"], rules=rules, extra_grad_h_hat=extra_hh_a
                )
            return grad_z_out

        if cache.arch_family == "gemma4_moe":
            grad_h = (
                _rmsnorm_vjp(grad_final_seq, cache.final_norm_cache, rules=rules)
                if cache.final_norm_cache is not None
                else grad_final_seq
            )
            grad_shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for i in range(cache.target_layer_inclusive, min_layer - 1, -1):
                lc = cache.layer_caches[i]
                # h = (post_attn + post_ffn_norm(z_L)) * layer_scalar
                grad_pre_scalar = grad_h * float(lc["layer_scalar"])
                grad_z_l = _rmsnorm_vjp(grad_pre_scalar, lc["outer_norm_c"], rules=rules)
                if i in wanted:
                    gz = grad_z_l.clone()
                    if self.all_reduce_fn is not None:
                        gz = self.all_reduce_fn(gz)
                    grad_z_out[i] = gz
                if i == min_layer:
                    break

                # Dense branch h_1 = post1(mlp(pre1(post_attn)))
                grad_dense_raw = _rmsnorm_vjp(grad_z_l, lc["post1_c"], rules=rules)
                grad_r1 = _gated_mlp_vjp(
                    grad_dense_raw, lc["dense_mlp_c"], rules=rules, relp_beta=self.relp_beta
                )
                grad_pa_dense = _rmsnorm_vjp(grad_r1, lc["pre1_c"], rules=rules)

                # Routed branch h_2 = post2(experts(pre2(post_attn), router(post_attn)))
                blk = lc["blk"]
                tp_reduce = _resolve_tp_reduce(blk.experts, self.tp_all_reduce_fn)
                grad_routed_raw = _rmsnorm_vjp(grad_z_l, lc["post2_c"], rules=rules)
                top_w = lc["top_w"]
                top_idx = lc["top_idx"]
                grad_r2, grad_w_slots = _moe_experts_grouped_vjp(
                    grad_routed_raw,
                    top_w,
                    lc["slot_outs"],
                    lc["grouped_cache"],
                    blk.experts,
                    activation="gelu_pytorch_tanh",
                    rules=rules,
                    relp_beta=self.relp_beta,
                    moe_k_chunk=self.moe_k_chunk,
                    tp_reduce=tp_reduce,
                )
                grad_pa_routed = _rmsnorm_vjp(grad_r2, lc["pre2_c"], rules=rules)
                grad_post_attn = grad_pre_scalar + grad_pa_dense + grad_pa_routed

                if rules == "true":
                    # Backprop: per_expert_scale -> renorm -> softmax -> router.proj ->
                    # scale -> router.norm
                    per_exp_s = blk.router.per_expert_scale.detach().float()
                    rt_scale = blk.router.scale.detach().float() * (float(d_model) ** -0.5)
                    w_rt_proj = blk.router.proj.weight.detach().float()
                    grad_renorm = grad_w_slots * per_exp_s[top_idx].unsqueeze(0)
                    dot_r = (grad_renorm * lc["renorm_p"].unsqueeze(0)).sum(dim=-1, keepdim=True)
                    grad_top_p = (grad_renorm - dot_r) / lc["z_sum"].unsqueeze(0)
                    grad_probs = torch.zeros(
                        (k_cot, seq_len, lc["num_experts"]),
                        device=grad_h.device,
                        dtype=torch.float32,
                    )
                    grad_probs.scatter_add_(
                        -1, top_idx.unsqueeze(0).expand(k_cot, -1, -1), grad_top_p
                    )
                    probs = lc["rt_probs"].unsqueeze(0)
                    grad_rt_logits = probs * (
                        grad_probs - (grad_probs * probs).sum(dim=-1, keepdim=True)
                    )
                    grad_rt_scaled = torch.matmul(grad_rt_logits, w_rt_proj)
                    grad_rt_normed = grad_rt_scaled * rt_scale
                    grad_post_attn = grad_post_attn + _rmsnorm_vjp(
                        grad_rt_normed, lc["rt_norm_c"], rules="true"
                    )

                grad_attn_raw = _rmsnorm_vjp(grad_post_attn, lc["post_attn_norm_c"], rules=rules)
                grad_in_normed = _gemma4_attn_vjp(
                    grad_attn_raw, lc["attn_c"], rules=rules, grad_shared_kv=grad_shared_kv
                )
                grad_h = grad_post_attn + _rmsnorm_vjp(grad_in_normed, lc["in_norm_c"], rules=rules)
            return grad_z_out

        if cache.arch_family == "gemma4_dense":
            grad_h = (
                _rmsnorm_vjp(grad_final_seq, cache.final_norm_cache, rules=rules)
                if cache.final_norm_cache is not None
                else grad_final_seq
            )
            grad_shared_kv = {}
            for i in range(cache.target_layer_inclusive, min_layer - 1, -1):
                lc = cache.layer_caches[i]
                grad_h_mid = grad_h * float(lc["layer_scalar"])

                # Optional M5 post-MLP PLE residual sub-block
                ple_c = lc["ple_c"]
                if ple_c is not None:
                    ple_blk = ple_c["blk"]
                    grad_p_raw = _rmsnorm_vjp(grad_h_mid, ple_c["p_norm_c"], rules=rules)
                    grad_pg_mul = torch.matmul(
                        grad_p_raw, ple_blk.per_layer_projection.weight.detach().float()
                    )
                    grad_pg_act = grad_pg_mul * ple_c["e_ple"].unsqueeze(0)
                    pg_pre = ple_c["pg_pre"].unsqueeze(0)
                    if rules == "true":
                        grad_pg_pre = grad_pg_act * gelu_pytorch_tanh_grad(pg_pre)
                    else:
                        grad_pg_pre = grad_pg_act * _activation_secant(pg_pre, "gelu_pytorch_tanh")
                    grad_h_mid = grad_h_mid + torch.matmul(
                        grad_pg_pre, ple_blk.per_layer_input_gate.weight.detach().float()
                    )

                grad_z_l = _rmsnorm_vjp(grad_h_mid, lc["post_ffn_c"], rules=rules)
                if i in wanted:
                    gz = grad_z_l.clone()
                    if self.all_reduce_fn is not None:
                        gz = self.all_reduce_fn(gz)
                    grad_z_out[i] = gz
                if i == min_layer:
                    break

                grad_mlp_in = _gated_mlp_vjp(
                    grad_z_l, lc["mlp_c"], rules=rules, relp_beta=self.relp_beta
                )
                grad_post_attn = grad_h_mid + _rmsnorm_vjp(
                    grad_mlp_in, lc["pre_ffn_c"], rules=rules
                )
                grad_attn_raw = _rmsnorm_vjp(grad_post_attn, lc["post_attn_norm_c"], rules=rules)
                grad_in_normed = _gemma4_attn_vjp(
                    grad_attn_raw, lc["attn_c"], rules=rules, grad_shared_kv=grad_shared_kv
                )
                grad_h = grad_post_attn + _rmsnorm_vjp(grad_in_normed, lc["in_norm_c"], rules=rules)
            return grad_z_out

        raise RuntimeError(f"Unhandled arch_family={cache.arch_family!r}")

    @torch.no_grad()
    def compute_full_jacobians_from_cache(
        self,
        cache: PrimalLinearizationCache,
        *,
        readout_position: int = -1,
        source_position: int | None = None,
        rules: str = "true",
        layers: Sequence[int] | None = None,
    ) -> tuple[dict[int, torch.Tensor], int]:
        """Compute exact [d_out, d_in] Jacobians J_L = d(h_final[read_pos]) / d(z_L[src_pos]).

        Sweeps the identity basis in chunks of K = cotangent_chunk_size (default 64..256)
        strictly under @torch.no_grad(). Returns (jacobians_by_layer, num_vjp_sweeps).
        """
        d = cache.d_model
        seq_len = cache.seq_len
        read_pos = seq_len + readout_position if readout_position < 0 else readout_position
        src_pos = (
            read_pos
            if source_position is None
            else (seq_len + source_position if source_position < 0 else source_position)
        )
        target_layers = (
            list(range(cache.target_layer_inclusive + 1)) if layers is None else list(layers)
        )
        eye = torch.eye(d, device=cache.final_repr.device, dtype=torch.float32)

        acc: dict[int, list[torch.Tensor]] = {layer: [] for layer in target_layers}
        sweeps = 0
        for start in range(0, d, self.cotangent_chunk_size):
            end = min(d, start + self.cotangent_chunk_size)
            cot_chunk = eye[start:end]  # (K_chunk, d)
            res = self.vjp_cotangent_sweep(
                cache,
                cot_chunk,
                readout_position=read_pos,
                rules=rules,
                capture_layers=target_layers,
            )
            sweeps += 1
            for layer in target_layers:
                # res[layer] has shape (K_chunk, seq_len, d) -> slice src_pos -> (K_chunk, d)
                acc[layer].append(res[layer][:, src_pos, :])

        jacobians = {layer: torch.cat(chunks, dim=0) for layer, chunks in acc.items()}
        return jacobians, sweeps
