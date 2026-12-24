"""Exact PyTorch building blocks for Qwen3.5, Qwen4, and Gemma 4 adapters & synthetic tests.

Preserves verified transformers==5.27.1 and exp_qwen4/src/qwen_tpu.py execution semantics:
  - Qwen3.5 zero-centered RMSNorm (1 + weight, self.eps)
  - Gemma 4 multiplicative RMSNorm (self.variance_epsilon, optional with_scale=False)
  - Qwen4 4-stream Grouped RMSNorm + HyperConnection (H_res = I_4, dynamic G_pre, 4-branch w_inj)
  - Qwen4 HostNgrams + MappedEmbedding (CPU-hosted sharded mmap lookup for Layer-1 PLE)
  - ParallelExperts chunked index_select + bmm with F.grouped_mm empty-bin fallback
  - GatedDeltaNet supporting Qwen3.5 silu vs Qwen4 sigmoid output gate
  - Gemma 4 Attention with scaling=1.0, unscaled v_norm, k_eq_v=True (no v_proj), M5 KV-sharing
  - Gemma 4 Router with raw residual input, unscaled router.norm, unconstrained per_expert_scale
  - Gemma 4 final_logit_softcapping=30.0
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

_SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)
_GELU_COEFF: float = 0.044715


def gelu_pytorch_tanh(x: torch.Tensor) -> torch.Tensor:
    """Exact Gemma 4 gelu_pytorch_tanh activation."""
    return F.gelu(x, approximate="tanh")


def gelu_pytorch_tanh_grad(x: torch.Tensor) -> torch.Tensor:
    """Exact derivative d/dx gelu_pytorch_tanh(x) for analytic VJP."""
    x3 = x * x * x
    inner = _SQRT_2_OVER_PI * (x + _GELU_COEFF * x3)
    tanh_inner = torch.tanh(inner)
    sech2 = 1.0 - tanh_inner * tanh_inner
    d_inner = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_COEFF * x * x)
    return 0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * d_inner


def silu_grad(x: torch.Tensor) -> torch.Tensor:
    """Exact derivative d/dx silu(x) = sig(x) * (1 + x * (1 - sig(x)))."""
    sig = torch.sigmoid(x)
    return sig * (1.0 + x * (1.0 - sig))


def apply_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "silu":
        return F.silu(x)
    if name in {"gelu_pytorch_tanh", "gelu_tanh", "gelu"}:
        return gelu_pytorch_tanh(x)
    raise ValueError(f"Unsupported activation: {name!r}")


def apply_activation_grad(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "silu":
        return silu_grad(x)
    if name in {"gelu_pytorch_tanh", "gelu_tanh", "gelu"}:
        return gelu_pytorch_tanh_grad(x)
    raise ValueError(f"Unsupported activation: {name!r}")


def apply_logit_softcap(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """Apply Gemma 4 final_logit_softcapping: tanh(logits / softcap) * softcap."""
    if softcap is None:
        return logits
    cap = float(softcap)
    return torch.tanh(logits / cap) * cap


def rms_norm_inv_std(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute r = (mean(x^2, dim=-1, keepdim=True) + eps)^(-1/2) in float32."""
    x_f = x.float()
    return torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))


class Qwen35RMSNorm(nn.Module):
    """Qwen3.5 zero-centered RMSNorm: (1.0 + weight) * x * r (attribute self.eps)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim))

    @property
    def effective_weight(self) -> torch.Tensor:
        return 1.0 + self.weight.float()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x_f = hidden_states.float()
        r = rms_norm_inv_std(x_f, self.eps)
        out = x_f * r * self.effective_weight
        return out.type_as(hidden_states)


class Qwen35RMSNormGated(nn.Module):
    """Exact transformers==5.27.1 Qwen3_5RMSNormGated (self.variance_epsilon, NOT self.eps).

    Live Stage 1A verdict (transformers==5.27.1): both Gemma4RMSNorm and
    Qwen3_5RMSNormGated expose .variance_epsilon (not .eps), with multiplicative
    weight initialized to ones.
    """

    def __init__(self, dim: int, eps: float = 1e-6, *, output_gate_type: str = "silu") -> None:
        super().__init__()
        if output_gate_type not in {"silu", "sigmoid"}:
            raise ValueError(
                f"output_gate_type must be 'silu' or 'sigmoid', got {output_gate_type!r}"
            )
        self.variance_epsilon = float(eps)
        self.output_gate_type = output_gate_type
        self.weight = nn.Parameter(torch.ones(dim))

    @property
    def effective_weight(self) -> torch.Tensor:
        return self.weight.float()

    def forward(
        self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None
    ) -> torch.Tensor:
        x_f = hidden_states.float()
        r = rms_norm_inv_std(x_f, self.variance_epsilon)
        out = x_f * r * self.effective_weight
        if gate is not None:
            g_f = gate.float()
            g_act = F.silu(g_f) if self.output_gate_type == "silu" else torch.sigmoid(g_f)
            out = out * g_act
        return out.type_as(hidden_states)


class Gemma4RMSNorm(nn.Module):
    """Exact transformers==5.27.1 Gemma4RMSNorm (self.variance_epsilon, optional with_scale).

    Matches modeling_gemma4.py:196-215:
      - Attribute is strictly self.variance_epsilon (NOT self.eps).
      - When with_scale=True, self.weight is initialized to ones (plain multiplicative scale).
      - When with_scale=False (v_norm, router.norm), self.weight is omitted.
    """

    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True) -> None:
        super().__init__()
        self.variance_epsilon = float(eps)
        self.with_scale = bool(with_scale)
        if self.with_scale:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    @property
    def effective_weight(self) -> torch.Tensor | None:
        if not self.with_scale or self.weight is None:
            return None
        return self.weight.float()

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        mean_squared = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.pow(mean_squared + self.variance_epsilon, -0.5)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = self._norm(hidden_states.float())
        if self.with_scale and self.weight is not None:
            normed = normed * self.weight.float()
        return normed.type_as(hidden_states)


class Qwen4GroupedRMSNorm(nn.Module):
    """Qwen4MoeTextRMSNorm(hc_count * d_model, group_size=d_model), zero-centered (1 + w)."""

    def __init__(self, total_dim: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        if total_dim % group_size != 0:
            raise ValueError(f"total_dim={total_dim} must be divisible by group_size={group_size}")
        self.total_dim = int(total_dim)
        self.group_size = int(group_size)
        self.num_groups = self.total_dim // self.group_size
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(total_dim))

    @property
    def effective_weight(self) -> torch.Tensor:
        return 1.0 + self.weight.float()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.float().view(*orig_shape[:-1], self.num_groups, self.group_size)
        r = rms_norm_inv_std(x, self.eps)
        w = self.effective_weight.view(self.num_groups, self.group_size)
        out = (x * r * w).view(*orig_shape)
        return out.type_as(hidden_states)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def compute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    *,
    theta: float = 10000.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute rotary embedding (cos, sin) of shape (1, 1, seq_len, head_dim)."""
    inv_freq = 1.0 / (
        float(theta)
        ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype=dtype)[None, None, :, :]
    sin = emb.sin().to(dtype=dtype)[None, None, :, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to tensor x of shape (..., seq_len, head_dim)."""
    return (x * cos) + (rotate_half(x) * sin)


def apply_rope_inverse(grad_y: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact transpose (inverse rotation) of apply_rope for analytic VJP."""
    return (grad_y * cos) - (rotate_half(grad_y) * sin)


# ---------------------------------------------------------------------------
# Host-RAM Sharded N-gram Embedding (adapted cleanly from exp_qwen4/src/qwen_tpu.py)
# ---------------------------------------------------------------------------


class MappedEmbedding(nn.Module):
    """Index sharded CPU memory-mapped n-gram tables without concatenating into a giant tensor."""

    def __init__(self, parts: Sequence[torch.Tensor], shape: tuple[int, int]) -> None:
        super().__init__()
        if not parts:
            raise ValueError("parts must be a non-empty sequence of shard tensors")
        first = parts[0]
        if first.ndim != 2:
            raise ValueError(f"Expected 2D shard tensors, got {first.shape}")
        if not all(tuple(p.shape) == tuple(first.shape) for p in parts):
            raise ValueError("All n-gram shards must have identical shapes")
        self.width = int(first.size(0))
        self.embedding_dim = int(first.size(1))
        expected = (len(parts) * self.width, self.embedding_dim)
        if expected != tuple(shape):
            raise ValueError(f"Expected combined shape {tuple(shape)}, got {expected}")
        # Plain tuple of CPU tensors ensures .to(device) never migrates PLE table onto HBM
        self._parts: tuple[torch.Tensor, ...] = tuple(p.detach().cpu() for p in parts)

    @property
    def parts(self) -> tuple[torch.Tensor, ...]:
        return self._parts

    @property
    def weight(self) -> torch.Tensor:
        return self._parts[0]

    @property
    def num_shards(self) -> int:
        return len(self._parts)

    @property
    def host_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self._parts)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.detach().cpu().long().flatten()
        shard_ids = torch.div(flat, self.width, rounding_mode="floor")
        local_idx = flat % self.width
        out = self._parts[0].new_empty((flat.numel(), self.embedding_dim))
        for shard_idx in shard_ids.unique().tolist():
            mask = shard_ids == shard_idx
            out[mask] = self._parts[int(shard_idx)].index_select(0, local_idx[mask])
        return out.view(*ids.shape, self.embedding_dim)


class HostNgrams(nn.Module):
    """Keep integer n-gram hashing and the sharded PLE table strictly on host CPU RAM.

    Reuses exp_qwen4/src/qwen_tpu.py's proven zero-HBM-footprint pattern for Qwen4 Layer-1 PLE.
    """

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def _apply(self, fn: Any, recurse: bool = True) -> HostNgrams:
        # Never migrate host n-gram tables to accelerator memory when model.to(...) is called.
        return self

    def forward(self, ids: torch.Tensor, cache: Any = None, **kwargs: Any) -> torch.Tensor:
        target_device = ids.device
        out = self.inner(ids.detach().cpu(), cache, **kwargs)
        return out.to(target_device)


class SyntheticQwen4NgramTable(nn.Module):
    """Lightweight n-gram hash + MappedEmbedding mimicking Qwen4 Layer-1 PLE lookup."""

    def __init__(
        self,
        *,
        num_shards: int = 4,
        rows_per_shard: int = 64,
        shard_dim: int = 8,
        num_heads: int = 2,
        output_dim: int = 16,
        seed: int = 101,
    ) -> None:
        super().__init__()
        if num_heads * shard_dim != output_dim:
            raise ValueError(
                f"num_heads * shard_dim ({num_heads * shard_dim}) "
                f"must equal output_dim={output_dim}"
            )
        gen = torch.Generator().manual_seed(seed)
        parts = [
            torch.randn((rows_per_shard, shard_dim), generator=gen) * 0.1 for _ in range(num_shards)
        ]
        total_rows = num_shards * rows_per_shard
        self.ngram_embedding = MappedEmbedding(parts, (total_rows, shard_dim))
        self.num_heads = int(num_heads)
        self.total_rows = int(total_rows)
        self.register_buffer(
            "head_multipliers",
            torch.tensor([31 + 17 * h for h in range(num_heads)], dtype=torch.long),
        )
        self.register_buffer(
            "head_offsets",
            torch.tensor([13 * (h + 1) for h in range(num_heads)], dtype=torch.long),
        )

    def forward(self, input_ids: torch.Tensor, cache: Any = None, **kwargs: Any) -> torch.Tensor:
        ids = input_ids.detach().cpu().long()
        prev_ids = F.pad(ids[:, :-1], (1, 0), value=0)
        head_outs: list[torch.Tensor] = []
        for h in range(self.num_heads):
            hashed = (
                ids * self.head_multipliers[h]
                + prev_ids * (self.head_multipliers[h] + 7)
                + self.head_offsets[h]
            ) % self.total_rows
            head_outs.append(self.ngram_embedding(hashed))
        return torch.cat(head_outs, dim=-1)


# ---------------------------------------------------------------------------
# Chunked ParallelExperts with F.grouped_mm Empty-Bin Fallback
# ---------------------------------------------------------------------------


def _has_empty_expert_bins(top_k_index: torch.Tensor, num_experts: int) -> bool:
    counts = torch.bincount(top_k_index.reshape(-1).long(), minlength=num_experts)
    return bool((counts == 0).any().item())


class ParallelExperts(nn.Module):
    """Chunked index_select + bmm MoE expert executor (adapted from exp_qwen4/src/qwen_tpu.py).

    Supports:
      - Splitting expert intermediate width across world_size chips with dist.all_reduce.
      - Both 'silu' (Qwen3.5/Qwen4) and 'gelu_pytorch_tanh' (Gemma 4 M7).
      - Evaluating arbitrary subsets of experts (including inactive union experts).
      - Safe fallback from F.grouped_mm whenever empty expert bins occur (TorchTPU #7266).
    """

    def __init__(
        self,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        *,
        activation: str = "silu",
        rank: int = 0,
        world: int = 1,
        chunk_size: int = 16,
        moe_backend: str = "grouped_mm",
        prefer_grouped_mm: bool | None = None,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        num_experts, hidden_dim, inter_dim = down_proj.shape
        if inter_dim % world != 0:
            raise ValueError(f"inter_dim={inter_dim} must be divisible by world={world}")
        if gate_up_proj.shape != (num_experts, 2 * inter_dim, hidden_dim):
            raise ValueError(
                f"Expected gate_up_proj shape {(num_experts, 2 * inter_dim, hidden_dim)}, "
                f"got {tuple(gate_up_proj.shape)}"
            )
        if prefer_grouped_mm is not None:
            resolved_backend = "grouped_mm" if prefer_grouped_mm else "parallel_experts"
        else:
            resolved_backend = str(moe_backend)
        if resolved_backend not in {"grouped_mm", "parallel_experts"}:
            raise ValueError(
                f"Unsupported moe_backend={resolved_backend!r}; "
                "expected 'grouped_mm' or 'parallel_experts'"
            )
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.inter_dim = int(inter_dim)
        self.local_inter_dim = int(inter_dim // world)
        self.activation = activation
        self.rank = int(rank)
        self.world = int(world)
        self.chunk_size = int(chunk_size)
        self.moe_backend = resolved_backend
        self.prefer_grouped_mm = resolved_backend == "grouped_mm"
        self.all_reduce_fn = all_reduce_fn
        self.last_execution_backend: str = resolved_backend

        gate, up = gate_up_proj.chunk(2, dim=1)
        gu_shard = torch.cat([g.chunk(world, dim=1)[rank] for g in (gate, up)], dim=1).contiguous()
        down_shard = down_proj.chunk(world, dim=2)[rank].contiguous()
        if device is not None:
            gu_shard = gu_shard.to(device)
            down_shard = down_shard.to(device)
        self.gate_up_proj = nn.Parameter(gu_shard, requires_grad=False)
        self.down_proj = nn.Parameter(down_shard, requires_grad=False)

    def _partial_chunk(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        n, k = ids.shape
        idx = ids.flatten().long()
        tok = x[:, None, :].expand(n, k, -1).reshape(n * k, -1, 1)
        gu = self.gate_up_proj.index_select(0, idx)
        gate, up = torch.bmm(gu, tok).chunk(2, dim=1)
        act = apply_activation(gate, self.activation) * up
        res = torch.bmm(self.down_proj.index_select(0, idx), act)
        return (res.view(n, k, -1).float() * weights.unsqueeze(-1).float()).sum(dim=1)

    def _forward_chunked(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        flat_x = hidden_states.reshape(-1, self.hidden_dim)
        flat_ids = top_k_index.reshape(-1, top_k_index.shape[-1])
        flat_w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        pieces = [
            self._partial_chunk(x_c, id_c, w_c)
            for x_c, id_c, w_c in zip(
                flat_x.split(self.chunk_size),
                flat_ids.split(self.chunk_size),
                flat_w.split(self.chunk_size),
                strict=True,
            )
        ]
        result = torch.cat(pieces, dim=0)
        result = self._tp_reduce(result)
        return result.to(hidden_states.dtype).view(*orig_shape)

    def _tp_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world <= 1:
            return tensor
        if self.all_reduce_fn is not None:
            return self.all_reduce_fn(tensor)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(tensor)
            return tensor
        return tensor

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Gate 0-1 empirical verdict: F.grouped_mm passed fwd + grad_input + grad_weight
        # with forced empty bins on both E=128 (M7) and E=256 (M3/M4); default primary
        # backend with chunked ParallelExperts preserved as explicit fallback.
        if self.moe_backend == "grouped_mm" and hasattr(F, "grouped_mm"):
            try:
                out = self._forward_grouped_mm(hidden_states, top_k_index, top_k_weights)
                self.last_execution_backend = "grouped_mm"
                return out
            except (RuntimeError, NotImplementedError):
                self.last_execution_backend = "parallel_experts_fallback_runtime"
                return self._forward_chunked(hidden_states, top_k_index, top_k_weights)

        self.last_execution_backend = "parallel_experts_chunked"
        return self._forward_chunked(hidden_states, top_k_index, top_k_weights)

    def _forward_grouped_mm(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        flat_x = hidden_states.reshape(-1, self.hidden_dim)
        n_tok, k = top_k_index.reshape(-1, top_k_index.shape[-1]).shape
        flat_ids = top_k_index.reshape(-1).long()
        flat_w = top_k_weights.reshape(-1)
        tok_idx = torch.arange(n_tok, device=flat_x.device).repeat_interleave(k)

        order = torch.argsort(flat_ids, stable=True)
        sorted_ids = flat_ids[order]
        sorted_tok = tok_idx[order]
        sorted_w = flat_w[order]
        counts = torch.bincount(sorted_ids, minlength=self.num_experts).to(torch.int32)
        offs = counts.cumsum(dim=0, dtype=torch.int32)

        x_sorted = flat_x.index_select(0, sorted_tok)
        gu_out = F.grouped_mm(x_sorted, self.gate_up_proj.transpose(1, 2), offs=offs)
        gate, up = gu_out.chunk(2, dim=-1)
        act = apply_activation(gate, self.activation) * up
        down_out = F.grouped_mm(act, self.down_proj.transpose(1, 2), offs=offs)

        weighted = down_out.float() * sorted_w.unsqueeze(-1).float()
        acc = torch.zeros((n_tok, self.hidden_dim), device=flat_x.device, dtype=torch.float32)
        acc.index_add_(0, sorted_tok, weighted)
        acc = self._tp_reduce(acc)
        return acc.to(hidden_states.dtype).view(*orig_shape)

    def evaluate_single_expert(
        self, x_vec: torch.Tensor, expert_id: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate one expert on a single vector x_vec [d_model].

        Returns (output [d], gated_act [d_i], gate_pre [d_i], down_w [d, d_i]).
        """
        if self.world != 1:
            raise NotImplementedError("evaluate_single_expert expects unsharded local experts")
        x = x_vec.reshape(-1)
        gu_w = self.gate_up_proj[expert_id]
        down_w = self.down_proj[expert_id]
        gu = gu_w @ x
        gate_pre, up_pre = gu.chunk(2, dim=-1)
        gated_act = apply_activation(gate_pre, self.activation) * up_pre
        out = down_w @ gated_act
        return out, gated_act, gate_pre, down_w


# ---------------------------------------------------------------------------
# Dense & MoE FFN Modules
# ---------------------------------------------------------------------------


class GatedMLP(nn.Module):
    """Standard SwiGLU (Qwen) or GeGLU (Gemma 4) dense MLP without bias."""

    def __init__(self, hidden_size: int, intermediate_size: int, activation: str = "silu") -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.activation = activation
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward_with_internals(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate_pre = self.gate_proj(x)
        up_pre = self.up_proj(x)
        gated_act = apply_activation(gate_pre, self.activation) * up_pre
        out = self.down_proj(gated_act)
        return out, gated_act, gate_pre

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_internals(x)
        return out


class QwenSparseMoEBlock(nn.Module):
    """Qwen3.5 / Qwen4 Sparse MoE block: top-k routed experts + sigmoid-gated shared expert."""

    def __init__(
        self,
        hidden_size: int,
        moe_intermediate_size: int,
        shared_intermediate_size: int,
        num_experts: int,
        top_k: int,
        *,
        moe_backend: str = "grouped_mm",
        prefer_grouped_mm: bool | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        gen = torch.Generator().manual_seed(seed + 17)
        scale = 1.0 / math.sqrt(hidden_size)
        gu = (
            torch.randn((num_experts, 2 * moe_intermediate_size, hidden_size), generator=gen)
            * scale
        )
        down = torch.randn((num_experts, hidden_size, moe_intermediate_size), generator=gen) * (
            1.0 / math.sqrt(moe_intermediate_size)
        )
        self.experts = ParallelExperts(
            gu,
            down,
            activation="silu",
            moe_backend=moe_backend,
            prefer_grouped_mm=prefer_grouped_mm,
        )
        self.shared_expert = GatedMLP(hidden_size, shared_intermediate_size, activation="silu")
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (top_k_weights, top_k_index, router_probs_fp32)."""
        logits = self.gate(x).float()
        probs = F.softmax(logits, dim=-1)
        top_k_weights, top_k_index = torch.topk(probs, k=self.top_k, dim=-1)
        top_k_weights = (top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)).to(x.dtype)
        return top_k_weights, top_k_index, probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        top_k_weights, top_k_index, _ = self.route(x)
        routed_out = self.experts(x, top_k_index, top_k_weights)
        shared_gate = torch.sigmoid(self.shared_expert_gate(x))
        shared_out = shared_gate * self.shared_expert(x)
        return routed_out + shared_out


class Gemma4Router(nn.Module):
    """Exact transformers==5.27.1 Gemma4TextRouter (modeling_gemma4.py:1288-1322).

    Reads raw residual (NOT pre_feedforward_layernorm_2), applies unscaled router.norm,
    scales by router.scale * hidden_size^-0.5, fp32 softmax, top-k renorm, then multiplies
    by unconstrained per_expert_scale[top_k_index].
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm = Gemma4RMSNorm(hidden_size, eps=eps, with_scale=False)
        self.scale = nn.Parameter(torch.ones(hidden_size))
        self.proj = nn.Linear(hidden_size, num_experts, bias=False)
        self.per_expert_scale = nn.Parameter(torch.ones(num_experts))

    def forward(
        self, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (top_k_weights_scaled, top_k_index, renorm_probs_topk, full_probs_fp32)."""
        normed = self.norm(residual)
        scaled = normed * self.scale * (self.hidden_size**-0.5)
        logits = self.proj(scaled).float()
        probs = F.softmax(logits, dim=-1)
        top_k_probs, top_k_index = torch.topk(probs, k=self.top_k, dim=-1)
        renorm_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        expert_scales = self.per_expert_scale[top_k_index].float()
        top_k_weights = (renorm_probs * expert_scales).to(residual.dtype)
        return top_k_weights, top_k_index, renorm_probs, probs


# ---------------------------------------------------------------------------
# Qwen4 4-Stream Hyper-Connection (Qwen4MoeTextGatedResidual, H_res = I_4)
# ---------------------------------------------------------------------------


class Qwen4HyperConnection(nn.Module):
    """Exact Qwen4 4-stream hyper-connection (H_res = I_4, modeling_qwen4_moe.py:1494-1523)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        hc_count: int = 4,
        hc_lowrank: int = 16,
        eps: float = 1e-6,
        use_combine: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.total_dim = self.hidden_size * self.hc_count
        self.use_combine = bool(use_combine)
        self.hc_norm = Qwen4GroupedRMSNorm(self.total_dim, group_size=self.hidden_size, eps=eps)
        self.input_mix_weight_down = nn.Linear(self.total_dim, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, self.total_dim, bias=False)
        if self.use_combine:
            self.block_inject_weight: nn.Linear | None = nn.Linear(
                self.total_dim, self.hc_count, bias=False
            )
        else:
            self.block_inject_weight = None

    def select(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collapse 4-stream H [B,S,4*d] -> (x_in [B,S,d], h_hat [B,S,4*d], g_pre [B,S,4,d])."""
        h_hat = self.hc_norm(hidden_states)
        inv_c = 1.0 / float(self.hc_count)
        g_pre_flat = torch.sigmoid(
            self.input_mix_weight_up(F.silu(inv_c * self.input_mix_weight_down(h_hat)))
        )
        orig = hidden_states.shape[:-1]
        h_hat_4 = h_hat.view(*orig, self.hc_count, self.hidden_size)
        g_pre = g_pre_flat.view(*orig, self.hc_count, self.hidden_size)
        x_in = inv_c * (g_pre * h_hat_4).sum(dim=-2)
        return x_in, h_hat, g_pre

    def injection_weights(self, h_hat: torch.Tensor) -> torch.Tensor:
        """Compute 4-branch scalar injection gains w_inj = 2 * sigmoid((1/4) * W_inj(h_hat))."""
        if self.block_inject_weight is None:
            raise RuntimeError("injection_weights called on mixer with use_combine=False")
        inv_c = 1.0 / float(self.hc_count)
        return 2.0 * torch.sigmoid(inv_c * self.block_inject_weight(h_hat))

    def combine(
        self,
        residual: torch.Tensor,
        w_inj: torch.Tensor,
        block_write: torch.Tensor,
    ) -> torch.Tensor:
        """Inject d-wide write z into 4 streams: H_out_s = H_s + w_inj_s * z (H_res = I_4)."""
        injected = (block_write.unsqueeze(-2) * w_inj.unsqueeze(-1)).flatten(-2)
        return residual + injected

    def forward(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_in, h_hat, _ = self.select(hidden_states)
        if not self.use_combine:
            return x_in
        w_inj = self.injection_weights(h_hat)
        return x_in, hidden_states, w_inj


class Qwen4Layer1PLE(nn.Module):
    """Qwen4 Layer-1 PLE residual bypass backed by host-RAM HostNgrams table."""

    def __init__(
        self,
        hidden_size: int,
        *,
        hc_count: int = 4,
        num_shards: int = 4,
        rows_per_shard: int = 64,
        conv_kernel_size: int = 4,
        eps: float = 1e-6,
        seed: int = 101,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        shard_dim = max(1, hidden_size // 2)
        num_heads = hidden_size // shard_dim
        self.ple_embedding = HostNgrams(
            SyntheticQwen4NgramTable(
                num_shards=num_shards,
                rows_per_shard=rows_per_shard,
                shard_dim=shard_dim,
                num_heads=num_heads,
                output_dim=hidden_size,
                seed=seed,
            )
        )
        self.value_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm_key = Qwen35RMSNorm(hidden_size, eps=eps)
        self.conv1d = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=conv_kernel_size,
            groups=hidden_size,
            padding=conv_kernel_size - 1,
            bias=False,
        )
        self.stream_inject = nn.Linear(hidden_size, hc_count, bias=False)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute host-gathered PLE feature and inject into 4-stream residual state."""
        ple_tok = self.ple_embedding(input_ids).to(hidden_states.dtype)
        seq_len = input_ids.shape[1]
        k = self.norm_key(self.key_proj(ple_tok))
        v = self.value_proj(ple_tok)
        gated = F.silu(k) * v
        conv_out = self.conv1d(gated.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        w_ple = 0.25 * torch.sigmoid(self.stream_inject(conv_out))
        injected = (conv_out.unsqueeze(-2) * w_ple.unsqueeze(-1)).flatten(-2)
        return (hidden_states + injected).to(hidden_states.dtype)


# ---------------------------------------------------------------------------
# Attention & Gated DeltaNet Layers (Qwen3.5, Qwen4, Gemma 4)
# ---------------------------------------------------------------------------


class GatedDeltaNet(nn.Module):
    """Pure-PyTorch Gated DeltaNet (linear_attention) for Qwen3.5 (silu) & Qwen4 (sigmoid).

    Runs core recurrence in float32 (matching mamba_ssm_dtype='float32') with causal depthwise
    conv1d and configurable output_gate_type ('silu' for M1-M3, 'sigmoid' for M4).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 2,
        head_dim: int = 8,
        conv_kernel_size: int = 4,
        output_gate_type: str = "silu",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if output_gate_type not in {"silu", "sigmoid"}:
            raise ValueError(
                f"output_gate_type must be 'silu' or 'sigmoid', got {output_gate_type!r}"
            )
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim
        self.conv_kernel_size = int(conv_kernel_size)
        self.output_gate_type = output_gate_type
        self.eps = float(eps)

        self.in_proj_qkv = nn.Linear(hidden_size, 3 * self.inner_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_heads, bias=False)
        self.conv1d = nn.Conv1d(
            3 * self.inner_dim,
            3 * self.inner_dim,
            kernel_size=conv_kernel_size,
            groups=3 * self.inner_dim,
            padding=conv_kernel_size - 1,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(num_heads))
        self.norm = Qwen35RMSNormGated(head_dim, eps=eps, output_gate_type=output_gate_type)
        self.out_proj = nn.Linear(self.inner_dim, hidden_size, bias=False)

    def _gate_fn(self, z: torch.Tensor) -> torch.Tensor:
        return F.silu(z) if self.output_gate_type == "silu" else torch.sigmoid(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv_raw = self.in_proj_qkv(x)
        qkv_conv = self.conv1d(qkv_raw.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        qkv = F.silu(qkv_conv)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).float()
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).float()
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).float()

        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + self.eps)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + self.eps)

        beta = torch.sigmoid(self.in_proj_b(x).float())
        g_log = -torch.exp(self.A_log.float()) * F.softplus(
            self.in_proj_a(x).float() + self.dt_bias.float()
        )
        decay = torch.exp(g_log)

        state = torch.zeros(
            (bsz, self.num_heads, self.head_dim, self.head_dim),
            device=x.device,
            dtype=torch.float32,
        )
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            qt = q[:, t]
            kt = k[:, t]
            vt = v[:, t]
            bt = beta[:, t].unsqueeze(-1)
            dt = decay[:, t].unsqueeze(-1).unsqueeze(-1)

            state = state * dt
            sk = torch.einsum("bhij,bhj->bhi", state, kt)
            delta_v = (vt - sk) * bt
            state = state + torch.einsum("bhi,bhj->bhij", delta_v, kt)
            ot = torch.einsum("bhij,bhj->bhi", state, qt)
            outs.append(ot)

        o = torch.stack(outs, dim=1)
        o_normed = self.norm(o.to(x.dtype))
        z = self.in_proj_z(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        o_gated = (o_normed * self._gate_fn(z)).reshape(bsz, seq_len, self.inner_dim)
        return self.out_proj(o_gated)

    def forward_solve_triangular(self, x: torch.Tensor) -> torch.Tensor:
        """WY-form DeltaNet prefill using native torch.linalg.solve_triangular.

        Gate 0-1 verified torch.linalg.solve_triangular passes fwd + grad_rhs + grad_ut
        (<=3.81e-5, 95.2 MiB) natively on TorchTPU 0.3.0; exact algebraic equivalent of
        the recurrent forward() scan.
        """
        bsz, seq_len, _ = x.shape
        qkv_raw = self.in_proj_qkv(x)
        qkv_conv = self.conv1d(qkv_raw.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        qkv = F.silu(qkv_conv)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).float().transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).float().transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).float().transpose(1, 2)

        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + self.eps)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + self.eps)

        beta = torch.sigmoid(self.in_proj_b(x).float()).transpose(1, 2)
        g_log = (
            -torch.exp(self.A_log.float())
            * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())
        ).transpose(1, 2)
        cum_g = torch.cumsum(g_log, dim=-1)
        # Causal log-decay matrix G_{t, s} = cum_g[t] - cum_g[s] for t >= s
        idx = torch.arange(seq_len, device=x.device)
        strict_lower = idx[:, None] > idx[None, :]
        causal = idx[:, None] >= idx[None, :]
        g_diff = (cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)).clamp(max=0.0)
        decay_strict = torch.where(strict_lower, torch.exp(g_diff), torch.zeros_like(g_diff))
        decay_causal = torch.where(causal, torch.exp(g_diff), torch.zeros_like(g_diff))

        kk = torch.matmul(k, k.transpose(-1, -2))
        eye = torch.eye(seq_len, device=x.device, dtype=torch.float32)
        lower_mat = eye + beta.unsqueeze(-1) * decay_strict * kk
        rhs = beta.unsqueeze(-1) * v
        u_mat = torch.linalg.solve_triangular(lower_mat, rhs, upper=False, unitriangular=True)
        qk = torch.matmul(q, k.transpose(-1, -2)) * decay_causal
        o = torch.matmul(qk, u_mat).transpose(1, 2)
        o_normed = self.norm(o.to(x.dtype))
        z = self.in_proj_z(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        o_gated = (o_normed * self._gate_fn(z)).reshape(bsz, seq_len, self.inner_dim)
        return self.out_proj(o_gated)


class QwenFullAttention(nn.Module):
    """Eager causal multi-head attention with q/k norm, RoPE, and attn_output_gate=True."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 2,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        *,
        attn_output_gate: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.attn_output_gate = bool(attn_output_gate)
        self.scaling = float(head_dim) ** -0.5

        q_out_mult = 2 if self.attn_output_gate else 1
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim * q_out_mult, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = Qwen35RMSNorm(head_dim, eps=eps)
        self.k_norm = Qwen35RMSNorm(head_dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q_raw = self.q_proj(x)
        if self.attn_output_gate:
            q_raw, gate = q_raw.chunk(2, dim=-1)
        else:
            gate = None

        q = self.q_norm(q_raw.view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = compute_rope_cos_sin(seq_len, self.head_dim, device=x.device, dtype=x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scaling
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        probs = F.softmax(scores, dim=-1).to(x.dtype)
        out = (
            torch.matmul(probs, v)
            .transpose(1, 2)
            .reshape(bsz, seq_len, self.num_heads * self.head_dim)
        )
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class Gemma4Attention(nn.Module):
    """Exact transformers==5.27.1 Gemma4TextAttention.

    Supports:
      - scaling = 1.0 (NOT head_dim^-0.5)
      - q_norm, k_norm, and unscaled v_norm(with_scale=False)
      - attention_k_eq_v = True on full-attention layers (self.v_proj is None; V comes from k_proj)
      - sliding window causal mask on sliding_attention layers
      - M5 kv_sharing_mode in {"none", "store", "reuse"}
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 2,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        *,
        layer_type: str = "sliding_attention",
        sliding_window: int | None = 4,
        attention_k_eq_v: bool = False,
        kv_sharing_mode: str = "none",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if layer_type not in {"sliding_attention", "full_attention"}:
            raise ValueError(f"Unsupported layer_type={layer_type!r}")
        if kv_sharing_mode not in {"none", "store", "reuse"}:
            raise ValueError(f"Unsupported kv_sharing_mode={kv_sharing_mode!r}")

        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.layer_type = layer_type
        self.sliding_window = sliding_window if layer_type == "sliding_attention" else None
        self.is_full_attention = layer_type == "full_attention"
        self.attention_k_eq_v = bool(attention_k_eq_v and self.is_full_attention)
        self.kv_sharing_mode = kv_sharing_mode
        self.scaling = 1.0

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.q_norm = Gemma4RMSNorm(head_dim, eps=eps, with_scale=True)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        if self.kv_sharing_mode != "reuse":
            self.k_proj: nn.Linear | None = nn.Linear(
                hidden_size, num_kv_heads * head_dim, bias=False
            )
            self.k_norm: Gemma4RMSNorm | None = Gemma4RMSNorm(head_dim, eps=eps, with_scale=True)
            self.v_norm: Gemma4RMSNorm | None = Gemma4RMSNorm(head_dim, eps=eps, with_scale=False)
            if self.attention_k_eq_v:
                self.v_proj: nn.Linear | None = None
            else:
                self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None
            self.k_norm = None
            self.v_norm = None

    def build_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        row = torch.arange(seq_len, device=device)[:, None]
        col = torch.arange(seq_len, device=device)[None, :]
        mask = col > row
        if self.sliding_window is not None:
            mask = mask | ((row - col) >= self.sliding_window)
        return mask

    def forward(
        self,
        x: torch.Tensor,
        *,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        cos, sin = compute_rope_cos_sin(seq_len, self.head_dim, device=x.device, dtype=x.dtype)
        q = self.q_norm(self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(
            1, 2
        )
        q = apply_rope(q, cos, sin)

        if self.kv_sharing_mode == "reuse":
            if shared_kv_states is None or self.layer_type not in shared_kv_states:
                raise RuntimeError(
                    f"Gemma4Attention in kv_sharing_mode='reuse' requires "
                    f"shared_kv_states[{self.layer_type!r}] from store layer."
                )
            k, v = shared_kv_states[self.layer_type]
        else:
            assert self.k_proj is not None and self.k_norm is not None and self.v_norm is not None
            k_raw = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            if self.attention_k_eq_v:
                v_raw = k_raw
            else:
                assert self.v_proj is not None
                v_raw = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            k = apply_rope(self.k_norm(k_raw).transpose(1, 2), cos, sin)
            v = self.v_norm(v_raw).transpose(1, 2)
            if self.kv_sharing_mode == "store" and shared_kv_states is not None:
                shared_kv_states[self.layer_type] = (k, v)

        if self.num_kv_groups > 1:
            k_att = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_att = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_att, v_att = k, v

        scores = torch.matmul(q.float(), k_att.float().transpose(-2, -1)) * self.scaling
        mask = self.build_mask(seq_len, x.device)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = F.softmax(scores, dim=-1).to(x.dtype)
        out = (
            torch.matmul(probs, v_att)
            .transpose(1, 2)
            .reshape(bsz, seq_len, self.num_heads * self.head_dim)
        )
        return self.o_proj(out)
