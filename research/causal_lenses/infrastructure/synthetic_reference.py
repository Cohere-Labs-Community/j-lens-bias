"""Deterministic tiny pure-PyTorch reference blocks replicating M1-M7 (transformers==5.27.1).

Strictly CPU-friendly, zero Hugging Face downloads, faithful to every verified architectural
invariant in reports/torchtpu-qwen4-gemma4-compatibility.md:
  - M1 / M2: Qwen3.5 dense (Gated DeltaNet w/ silu gate + solve_triangular, SwiGLU, 1+w RMSNorm).
  - M3: Qwen3.5 MoE (top-k renorm routed experts + sigmoid-gated shared expert, no outer FFN norm).
  - M4: Qwen4 4-stream MoE (H_res=I_4, grouped hc_norm, dynamic G_pre, scalar w_inj, direct BF16
        combine, NO model.norm, sigmoid DeltaNet gate, L1 CPU HostNgrams PLE, #51928 guard).
  - M5: Gemma 4 E4B (Gemma4RMSNorm with variance_epsilon & multiplicative weight, unscaled v_norm,
        scaling=1.0, embed*sqrt(H), post-MLP PLE sub-block, layer_scalar, softcap=30.0,
        KV-sharing store/reuse zone).
  - M6: Gemma 4 31B (attention_k_eq_v=True omitting v_proj on full layers, post-FFN norm,
        layer_scalar, scaling=1.0, softcap=30.0).
  - M7: Gemma 4 26B-A4B (raw-residual router w/ unscaled router.norm + router.scale * H^-0.5 +
        fp32 softmax top-k renorm * unconstrained per_expert_scale; parallel dense h_1 + routed h_2
        summed as z_L before common outer post_feedforward_layernorm, layer_scalar, k_eq_v,
        softcap=30.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

STATIC_BUCKET_WIDTHS: tuple[int, ...] = (8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256)
TOKEN_BUDGET = 256


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Deterministic rotary embedding on last dimension (even head_dim)."""
    seq_len = x.shape[-2]
    head_dim = x.shape[-1]
    half = head_dim // 2
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half, 1)
    )
    angles = pos[:, None] * freqs[None, :]
    cos = angles.cos().to(x.dtype)
    sin = angles.sin().to(x.dtype)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class QwenZeroCenteredRMSNorm(nn.Module):
    """Qwen3.5 / Qwen4 zero-centered RMSNorm using self.eps and (1.0 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_f * inv_rms * (1.0 + self.weight.float())
        return out.type_as(x)


class Qwen4GroupedRMSNorm(nn.Module):
    """Qwen4 grouped hc_norm: normalizes each of hc_count streams independently in fp32."""

    def __init__(self, total_dim: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        if total_dim % group_size != 0:
            raise ValueError(f"total_dim={total_dim} not divisible by group_size={group_size}")
        self.eps = eps
        self.group_size = group_size
        self.num_groups = total_dim // group_size
        self.weight = nn.Parameter(torch.zeros(total_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        grouped = x.float().view(*orig_shape[:-1], self.num_groups, self.group_size)
        inv_rms = torch.rsqrt(grouped.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (grouped * inv_rms).reshape(orig_shape)
        out = normed * (1.0 + self.weight.float())
        return out.type_as(x)


class Gemma4RMSNorm(nn.Module):
    """Exact transformers==5.27.1 Gemma4RMSNorm (variance_epsilon, multiplicative/unscaled)."""

    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True) -> None:
        super().__init__()
        self.variance_epsilon = eps
        self.with_scale = with_scale
        if self.with_scale:
            self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        mean_squared = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.pow(mean_squared + self.variance_epsilon, -0.5)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        work_dt = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
        normed = self._norm(hidden_states.to(work_dt))
        if self.with_scale:
            normed = normed * self.weight.to(work_dt)
        return normed.type_as(hidden_states)


class TinyGatedDeltaNet(nn.Module):
    """Pure-PyTorch Gated DeltaNet using F.conv1d + fp32 torch.linalg.solve_triangular.

    output_gate_type='silu' for Qwen3.5 (M1-M3) vs 'sigmoid' for Qwen4 (M4).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 2,
        head_dim: int = 8,
        *,
        output_gate_type: str = "silu",
        chunk_size: int = 4,
    ) -> None:
        super().__init__()
        if output_gate_type not in {"silu", "sigmoid"}:
            raise ValueError(f"Unsupported output_gate_type: {output_gate_type!r}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.output_gate_type = output_gate_type
        self.chunk_size = chunk_size
        self.in_proj_qkv = nn.Linear(d_model, 3 * self.inner_dim, bias=False)
        self.in_proj_z = nn.Linear(d_model, self.inner_dim, bias=False)
        self.in_proj_beta = nn.Linear(d_model, num_heads, bias=False)
        self.in_proj_decay = nn.Linear(d_model, num_heads, bias=False)
        self.conv1d = nn.Conv1d(
            3 * self.inner_dim,
            3 * self.inner_dim,
            kernel_size=4,
            groups=3 * self.inner_dim,
            bias=False,
        )
        self.norm = QwenZeroCenteredRMSNorm(head_dim)
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.in_proj_qkv(x)
        if valid_mask is not None:
            qkv = qkv * valid_mask.unsqueeze(-1).to(qkv.dtype)
        # Causal depthwise conv1d: pad left by (k - 1 = 3)
        qkv_conv = self.conv1d(F.pad(qkv.transpose(1, 2), (3, 0))).transpose(1, 2)
        qkv_conv = F.silu(qkv_conv)
        q, k, v = qkv_conv.chunk(3, dim=-1)
        z = self.in_proj_z(x)

        q = F.normalize(
            q.float().view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1, eps=1e-6
        )
        k = F.normalize(
            k.float().view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1, eps=1e-6
        )
        v = v.float().view(bsz, seq_len, self.num_heads, self.head_dim)
        beta = torch.sigmoid(self.in_proj_beta(x).float())  # (B, S, H)
        decay = -F.softplus(self.in_proj_decay(x).float()) * 0.1  # <= 0, (B, S, H)

        # Pad sequence to multiple of chunk_size for chunked triangular solve in fp32
        c = self.chunk_size
        pad_len = (c - (seq_len % c)) % c
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
            beta = F.pad(beta, (0, 0, 0, pad_len))
            decay = F.pad(decay, (0, 0, 0, pad_len))
        total_len = seq_len + pad_len
        n_chunks = total_len // c

        # (B, H, n_chunks, C, D)
        q_c = q.transpose(1, 2).view(bsz, self.num_heads, n_chunks, c, self.head_dim)
        k_c = k.transpose(1, 2).view(bsz, self.num_heads, n_chunks, c, self.head_dim)
        v_c = v.transpose(1, 2).view(bsz, self.num_heads, n_chunks, c, self.head_dim)
        beta_c = beta.transpose(1, 2).view(bsz, self.num_heads, n_chunks, c, 1)
        g_c = decay.transpose(1, 2).view(bsz, self.num_heads, n_chunks, c).cumsum(dim=-1)

        # Build lower unit-triangular system I + strictly_lower(beta * exp(g_i - g_j) * K K^T)
        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        decay_diff = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).clamp(min=-20.0, max=0.0)
        strict_lower = torch.tril(
            torch.ones(c, c, device=x.device, dtype=torch.float32), diagonal=-1
        )
        eye = torch.eye(c, device=x.device, dtype=torch.float32)
        ut_system = eye + strict_lower * (beta_c * torch.exp(decay_diff) * kk)

        v_beta = v_c * beta_c
        decayed_k_beta = k_c * beta_c * torch.exp(g_c.unsqueeze(-1))
        # Exact transformers==5.27.1 fp32 solve_triangular call pattern
        u_c = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
        w_c = torch.linalg.solve_triangular(
            ut_system, decayed_k_beta, upper=False, unitriangular=True
        )

        # Cross-chunk state recurrence in fp32
        state = torch.zeros(
            bsz, self.num_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32
        )
        chunk_outputs: list[torch.Tensor] = []
        causal_mask = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.float32))
        for idx in range(n_chunks):
            q_i = q_c[:, :, idx]
            k_i = k_c[:, :, idx]
            u_i = u_c[:, :, idx]
            w_i = w_c[:, :, idx]
            g_i = g_c[:, :, idx]
            v_new = u_i - torch.matmul(w_i, state)
            inter = torch.matmul(q_i * torch.exp(g_i.unsqueeze(-1)), state)
            qk = torch.matmul(q_i, k_i.transpose(-1, -2))
            intra_decay = torch.exp(
                (g_i.unsqueeze(-1) - g_i.unsqueeze(-2)).clamp(min=-20.0, max=0.0)
            )
            intra = torch.matmul((qk * intra_decay) * causal_mask, v_new)
            chunk_outputs.append(inter + intra)
            # Decay state to end of chunk and update
            g_end = g_i[..., -1:].unsqueeze(-1)
            k_decayed = k_i * torch.exp(
                (g_end.squeeze(-1) - g_i).clamp(min=-20.0, max=0.0)
            ).unsqueeze(-1)
            state = state * torch.exp(g_end) + torch.matmul(k_decayed.transpose(-1, -2), v_new)

        y = torch.cat(chunk_outputs, dim=2)[:, :, :seq_len, :]  # (B, H, S, D)
        y = y.transpose(1, 2)  # (B, S, H, D)
        y_norm = self.norm(y.to(x.dtype)).reshape(bsz, seq_len, self.inner_dim)
        gate = F.silu(z) if self.output_gate_type == "silu" else torch.sigmoid(z)
        return self.out_proj((y_norm.float() * gate.float()).to(x.dtype))


class TinyQwenFullAttention(nn.Module):
    """Causal full attention with Qwen3.5 sigmoid output gate (and optional Qwen4 QSA indexer)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 2,
        head_dim: int = 8,
        *,
        use_qsa: bool = False,
        qsa_index_budget: int = 2048,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.scaling = head_dim**-0.5
        self.use_qsa = use_qsa
        self.qsa_index_budget = qsa_index_budget
        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.g_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)
        if use_qsa:
            self.index_qk_proj = nn.Linear(d_model, head_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del valid_mask
        bsz, seq_len, _ = x.shape
        q = _apply_rope(
            self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        )
        k = _apply_rope(
            self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        )
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * self.scaling
        causal = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))
        if self.use_qsa and seq_len > self.qsa_index_budget:
            idx_scores = self.index_qk_proj(x).float().norm(dim=-1)
            sorted_vals, _ = idx_scores.sort(dim=-1)
            threshold = sorted_vals[:, -self.qsa_index_budget : -self.qsa_index_budget + 1]
            _ = torch.searchsorted(sorted_vals.contiguous(), threshold.contiguous())
        attn = F.softmax(scores, dim=-1).to(x.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.inner_dim)
        gate = torch.sigmoid(self.g_proj(x))
        return self.o_proj((out.float() * gate.float()).to(x.dtype))


class TinyGemma4Attention(nn.Module):
    """Exact Gemma 4 attention: scaling=1.0, unscaled v_norm, k_eq_v=True, KV-sharing modes."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 2,
        head_dim: int = 8,
        *,
        layer_type: str = "sliding_attention",
        sliding_window: int = 4,
        k_eq_v: bool = False,
        kv_sharing_mode: str = "none",
    ) -> None:
        super().__init__()
        if kv_sharing_mode not in {"none", "store", "reuse"}:
            raise ValueError(f"Invalid kv_sharing_mode: {kv_sharing_mode!r}")
        self.layer_type = layer_type
        self.sliding_window = sliding_window
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.scaling = 1.0  # Mandatory Gemma 4 scaling=1.0 (NOT head_dim**-0.5)
        self.k_eq_v = k_eq_v
        self.kv_sharing_mode = kv_sharing_mode

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.q_norm = Gemma4RMSNorm(head_dim, with_scale=True)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        if kv_sharing_mode == "reuse":
            # transformers==5.27.1 Gemma4TextAttention does NOT instantiate k/v projections or norms
            self.k_proj: nn.Linear | None = None
            self.v_proj: nn.Linear | None = None
            self.k_norm: Gemma4RMSNorm | None = None
            self.v_norm: Gemma4RMSNorm | None = None
        else:
            self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
            self.k_norm = Gemma4RMSNorm(head_dim, with_scale=True)
            self.v_norm = Gemma4RMSNorm(head_dim, with_scale=False)
            if k_eq_v and layer_type == "full_attention":
                # M6 & M7 full-attention layers omit v_proj completely!
                self.v_proj = None
            else:
                self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(self.q_norm(q))

        if self.kv_sharing_mode == "reuse":
            if shared_kv_states is None or self.layer_type not in shared_kv_states:
                raise RuntimeError(
                    f"KV-sharing reuse layer ({self.layer_type}) requires shared_kv_states!"
                )
            k, v = shared_kv_states[self.layer_type]
        else:
            assert self.k_proj is not None and self.k_norm is not None and self.v_norm is not None
            k_raw = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            if self.v_proj is None:
                v_raw = k_raw
            else:
                v_raw = (
                    self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                )
            k = _apply_rope(self.k_norm(k_raw))
            v = self.v_norm(v_raw)
            if self.kv_sharing_mode == "store" and shared_kv_states is not None:
                shared_kv_states[self.layer_type] = (k, v)

        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        scores = torch.matmul(q.to(work_dt), k.to(work_dt).transpose(-1, -2)) * self.scaling
        idx = torch.arange(seq_len, device=x.device)
        causal = idx[None, :] > idx[:, None]
        if self.layer_type == "sliding_attention":
            too_old = (idx[:, None] - idx[None, :]) >= self.sliding_window
            mask = causal | too_old
        else:
            mask = causal
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1).to(x.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.inner_dim)
        return self.o_proj(out)


class MappedEmbedding(nn.Module):
    """Exact exp_qwen4 MappedEmbedding pattern indexing sharded CPU n-gram tables."""

    def __init__(self, parts: list[torch.Tensor]) -> None:
        super().__init__()
        self.parts = parts
        self.width = parts[0].size(0)
        self.embed_dim = parts[0].size(1)

    @property
    def weight(self) -> torch.Tensor:
        return self.parts[0]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.flatten() % (len(self.parts) * self.width)
        files = flat // self.width
        out = self.weight.new_empty((flat.numel(), self.embed_dim))
        for i in files.unique().tolist():
            mask = files == i
            out[mask] = self.parts[i].index_select(0, flat[mask] % self.width)
        return out.view(*ids.shape, self.embed_dim)


class HostNgrams(nn.Module):
    """CPU-side Layer-1 PLE n-gram table keeping 0 bytes on accelerator (M4)."""

    def __init__(self, inner: MappedEmbedding) -> None:
        super().__init__()
        self.inner = inner

    def accelerator_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.inner.parts if p.device.type != "cpu")

    def cpu_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.inner.parts if p.device.type == "cpu")

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.inner(ids.cpu()).to(ids.device)


class TinyQwen4GatedResidual(nn.Module):
    """Exact Qwen4 4-stream hyper-connection (H_res = I_4, grouped hc_norm, G_pre, w_inj)."""

    def __init__(
        self,
        d_model: int,
        hc_count: int = 4,
        hc_lowrank: int = 8,
        *,
        use_combine: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.hc_count = hc_count
        self.use_combine = use_combine
        total = d_model * hc_count
        self.hc_norm = Qwen4GroupedRMSNorm(total, group_size=d_model)
        self.input_mix_weight_down = nn.Linear(total, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, total, bias=False)
        if use_combine:
            self.block_inject_weight = nn.Linear(total, hc_count, bias=False)
        else:
            self.block_inject_weight = None

    def select(self, h_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h_hat = self.hc_norm(h_streams)
        g_pre = torch.sigmoid(
            self.input_mix_weight_up(F.silu(0.25 * self.input_mix_weight_down(h_hat)))
        )
        h_hat_4 = h_hat.view(*h_streams.shape[:-1], self.hc_count, self.d_model)
        g_pre_4 = g_pre.view(*h_streams.shape[:-1], self.hc_count, self.d_model)
        x_in = (0.25 * (g_pre_4.float() * h_hat_4.float()).sum(dim=-2)).to(h_streams.dtype)
        w_inj = None
        if self.block_inject_weight is not None:
            w_inj = (2.0 * torch.sigmoid(0.25 * self.block_inject_weight(h_hat).float())).to(
                h_streams.dtype
            )
        return x_in, w_inj

    @staticmethod
    def combine(
        h_streams: torch.Tensor, z_write: torch.Tensor, w_inj: torch.Tensor
    ) -> torch.Tensor:
        """Direct BF16/native injection replay — never subtract from mixed residual."""
        inj = (z_write.unsqueeze(-2) * w_inj.unsqueeze(-1)).flatten(-2)
        return h_streams + inj


class TinyDenseSwiGLU(nn.Module):
    """Dense SwiGLU MLP (M1, M2)."""

    def __init__(self, d_model: int, inter_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, inter_dim, bias=False)
        self.up_proj = nn.Linear(d_model, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyDenseGeGLU(nn.Module):
    """Dense GeGLU MLP with gelu_pytorch_tanh (M5, M6, M7)."""

    def __init__(self, d_model: int, inter_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, inter_dim, bias=False)
        self.up_proj = nn.Linear(d_model, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class ParallelExpertsShard(nn.Module):
    """CPU-mockable replica of exp_qwen4 ParallelExperts (4-way intermediate shard + bmm)."""

    def __init__(
        self,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        rank: int,
        world: int,
        *,
        activation: str = "silu",
        chunk_tokens: int = 16,
    ) -> None:
        super().__init__()
        width = down.shape[-1]
        if width % world != 0 or gate_up.shape[1] != 2 * width:
            raise ValueError(f"Invalid shard shapes: gate_up={gate_up.shape}, down={down.shape}")
        gate, up = gate_up.chunk(2, dim=1)
        self.register_buffer(
            "gu", torch.cat([t.chunk(world, dim=1)[rank] for t in (gate, up)], dim=1).contiguous()
        )
        self.register_buffer("down", down.chunk(world, dim=2)[rank].contiguous())
        self.rank = rank
        self.world = world
        self.activation = activation
        self.chunk_tokens = chunk_tokens

    def partial(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        n, k = ids.shape
        idx = ids.flatten().long()
        tok = x[:, None, :].expand(n, k, -1).reshape(n * k, -1, 1)
        gate, up = torch.bmm(self.gu.index_select(0, idx), tok).chunk(2, dim=1)
        act = F.silu(gate) if self.activation == "silu" else F.gelu(gate, approximate="tanh")
        res = torch.bmm(self.down.index_select(0, idx), act * up)
        return (res.view(n, k, -1).float() * weights.unsqueeze(-1).float()).sum(dim=1)

    def forward_local(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        pieces = [
            self.partial(x, ids, w)
            for x, ids, w in zip(
                hidden_states.split(self.chunk_tokens),
                top_k_index.split(self.chunk_tokens),
                top_k_weights.split(self.chunk_tokens),
                strict=True,
            )
        ]
        return torch.cat(pieces, dim=0)


def run_parallel_experts_4rank(
    gate_up: torch.Tensor,
    down: torch.Tensor,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    world: int = 4,
    activation: str = "silu",
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run 4-way sharded ParallelExperts on CPU and sum-reduce like dist.all_reduce(SUM)."""
    shards = [
        ParallelExpertsShard(gate_up, down, r, world, activation=activation) for r in range(world)
    ]
    partials = [s.forward_local(hidden_states, top_k_index, top_k_weights) for s in shards]
    reduced = sum(partials[1:], partials[0]).to(hidden_states.dtype)
    return reduced, partials


class TinyQwenMoEBlock(nn.Module):
    """Exact Qwen3.5 / Qwen4 MoE block: top-k renorm routed experts + sigmoid-gated shared."""

    def __init__(
        self, d_model: int, num_experts: int = 8, top_k: int = 2, moe_inter: int = 16
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.moe_inter = moe_inter
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * moe_inter, d_model))
        self.down_proj = nn.Parameter(torch.empty(num_experts, d_model, moe_inter))
        self.shared_expert = TinyDenseSwiGLU(d_model, moe_inter)
        self.shared_expert_gate = nn.Linear(d_model, 1, bias=False)
        nn.init.normal_(self.gate_up_proj, std=0.05)
        nn.init.normal_(self.down_proj, std=0.05)

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = F.softmax(self.gate(x).float(), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(x.dtype)
        return top_idx, top_w

    def eval_single_expert(self, expert_id: int, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up_proj[expert_id]
        dp = self.down_proj[expert_id]
        proj = F.linear(x, gu)
        g, u = proj.chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, dp)

    def forward_decomposed(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, seq_len, d = x.shape
        flat = x.reshape(-1, d)
        top_idx, top_w = self.route(flat)
        routed = torch.zeros_like(flat, dtype=torch.float32)
        for k_i in range(self.top_k):
            e_ids = top_idx[:, k_i]
            w_i = top_w[:, k_i].float().unsqueeze(-1)
            gu_sel = self.gate_up_proj.index_select(0, e_ids)
            dp_sel = self.down_proj.index_select(0, e_ids)
            proj = torch.bmm(gu_sel, flat.unsqueeze(-1)).squeeze(-1)
            g, u = proj.chunk(2, dim=-1)
            out_e = torch.bmm(dp_sel, (F.silu(g) * u).unsqueeze(-1)).squeeze(-1)
            routed = routed + w_i * out_e.float()
        routed_t = routed.to(x.dtype).view(bsz, seq_len, d)
        shared_gate = torch.sigmoid(self.shared_expert_gate(x))
        shared_t = (shared_gate.float() * self.shared_expert(x).float()).to(x.dtype)
        z_write = routed_t + shared_t
        return {
            "write_z": z_write,
            "routed_out": routed_t,
            "shared_out": shared_t,
            "top_k_index": top_idx.view(bsz, seq_len, self.top_k),
            "top_k_weights": top_w.view(bsz, seq_len, self.top_k),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_decomposed(x)["write_z"]


class TinyGemma4Router(nn.Module):
    """Exact M7 Gemma4TextRouter: unscaled norm, router.scale * H^-0.5, unconstrained per_expert."""

    def __init__(self, d_model: int, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm = Gemma4RMSNorm(d_model, with_scale=False)
        self.scale = nn.Parameter(torch.ones(d_model))
        self.proj = nn.Linear(d_model, num_experts, bias=False)
        self.per_expert_scale = nn.Parameter(torch.linspace(0.75, 1.35, num_experts))

    def forward(self, residual_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r_normed = self.norm(residual_flat).float()
        r_scaled = (r_normed * self.scale.float() * (self.d_model**-0.5)).to(residual_flat.dtype)
        probs = F.softmax(self.proj(r_scaled).float(), dim=-1)
        top_p, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        renorm = top_p / top_p.sum(dim=-1, keepdim=True)
        # Unconstrained per_expert_scale — NOT renormalized afterward!
        weights = (renorm * self.per_expert_scale.float()[top_idx]).to(residual_flat.dtype)
        return top_idx, weights


@dataclass
class TinyForwardCache:
    """Captured clean states enabling zero-recompute cached-suffix replay across M1-M7."""

    model_id: str
    input_ids: torch.Tensor
    valid_mask: torch.Tensor
    logits: torch.Tensor
    raw_logits: torch.Tensor
    final_hidden: torch.Tensor
    penultimate_hidden: torch.Tensor
    layer_writes: dict[int, torch.Tensor]
    layer_residuals: dict[int, torch.Tensor]
    layer_extras: dict[int, dict[str, Any]]
    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]]
    per_layer_inputs: torch.Tensor | None = None


class TinyQwen35Layer(nn.Module):
    """Single M1/M2 (dense) or M3 (MoE) Qwen3.5 decoder layer."""

    def __init__(
        self,
        d_model: int,
        layer_type: str,
        *,
        is_moe: bool = False,
        inter_dim: int = 32,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.is_moe = is_moe
        self.input_layernorm = QwenZeroCenteredRMSNorm(d_model)
        self.post_attention_layernorm = QwenZeroCenteredRMSNorm(d_model)
        if layer_type == "linear_attention":
            self.attn: nn.Module = TinyGatedDeltaNet(d_model, output_gate_type="silu")
        else:
            self.attn = TinyQwenFullAttention(d_model, use_qsa=False)
        if is_moe:
            self.mlp: nn.Module = TinyQwenMoEBlock(
                d_model, num_experts=num_experts, top_k=top_k, moe_inter=inter_dim // 2
            )
        else:
            self.mlp = TinyDenseSwiGLU(d_model, inter_dim)

    def forward(
        self,
        h: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        h_attn = h + self.attn(self.input_layernorm(h), valid_mask=valid_mask)
        mlp_in = self.post_attention_layernorm(h_attn)
        extras: dict[str, Any] = {}
        if isinstance(self.mlp, TinyQwenMoEBlock):
            decomp = self.mlp.forward_decomposed(mlp_in)
            z_write = decomp["write_z"]
            extras.update(decomp)
        else:
            z_write = self.mlp(mlp_in)
        return h_attn + z_write, z_write, h_attn, extras


class TinyQwen4Layer(nn.Module):
    """Single M4 Qwen4 4-stream decoder layer (with optional L1 HostNgrams PLE)."""

    def __init__(
        self,
        d_model: int,
        layer_type: str,
        *,
        has_ple: bool = False,
        num_experts: int = 8,
        top_k: int = 2,
        moe_inter: int = 16,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.has_ple = has_ple
        self.attn_hyper_connection = TinyQwen4GatedResidual(d_model, hc_count=4, use_combine=True)
        self.mlp_hyper_connection = TinyQwen4GatedResidual(d_model, hc_count=4, use_combine=True)
        if layer_type == "linear_attention":
            self.attn: nn.Module = TinyGatedDeltaNet(d_model, output_gate_type="sigmoid")
        else:
            self.attn = TinyQwenFullAttention(d_model, use_qsa=True, qsa_index_budget=2048)
        self.mlp = TinyQwenMoEBlock(
            d_model, num_experts=num_experts, top_k=top_k, moe_inter=moe_inter
        )
        if has_ple:
            shards = [torch.randn(16, d_model) * 0.05 for _ in range(4)]
            self.ple_ngrams: HostNgrams | None = HostNgrams(MappedEmbedding(shards))
            self.ple_proj: nn.Linear | None = nn.Linear(d_model, d_model, bias=False)
        else:
            self.ple_ngrams = None
            self.ple_proj = None

    def forward(
        self,
        h_streams: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        strict_autocast_guard: bool = True,
        simulate_v5271_autocast_bug: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if self.has_ple and self.ple_ngrams is not None and self.ple_proj is not None:
            autocast_on = torch.is_autocast_enabled("cpu") or simulate_v5271_autocast_bug
            if strict_autocast_guard and autocast_on:
                raise RuntimeError(
                    "Transformers v5.27.1 #51928 guard: torch.autocast MUST be disabled on M4 L1!"
                )
            assert input_ids is not None
            ple_tok = self.ple_ngrams(input_ids).to(h_streams.dtype)
            if valid_mask is not None:
                ple_tok = ple_tok * valid_mask.unsqueeze(-1).to(ple_tok.dtype)
            ple_delta = self.ple_proj(ple_tok).repeat(1, 1, 4)
            if autocast_on:
                # Reproduces transformers v5.27.1 #51928: autocast upcasts L1 residual to fp32
                h_streams = h_streams.float() + ple_delta.float()
            else:
                h_streams = h_streams + ple_delta

        x_attn, w_attn = self.attn_hyper_connection.select(h_streams)
        assert w_attn is not None
        attn_out = self.attn(x_attn, valid_mask=valid_mask)
        h_mid = TinyQwen4GatedResidual.combine(h_streams, attn_out, w_attn)

        x_mlp, w_mlp = self.mlp_hyper_connection.select(h_mid)
        assert w_mlp is not None
        decomp = self.mlp.forward_decomposed(x_mlp)
        z_write = decomp["write_z"]
        h_out = TinyQwen4GatedResidual.combine(h_mid, z_write, w_mlp)
        extras = dict(decomp)
        extras["injection_weights"] = w_mlp
        extras["post_layer_dtype"] = str(h_out.dtype)
        return h_out, z_write, h_mid, extras


class TinyGemma4Layer(nn.Module):
    """Single Gemma 4 decoder layer supporting M5 (PLE + KV share), M6 (dense k_eq_v), M7 (MoE)."""

    def __init__(
        self,
        d_model: int,
        layer_type: str,
        *,
        is_moe: bool = False,
        inter_dim: int = 32,
        moe_inter: int = 16,
        num_experts: int = 8,
        top_k: int = 2,
        k_eq_v: bool = False,
        kv_sharing_mode: str = "none",
        d_ple: int = 0,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.is_moe = is_moe
        self.d_ple = d_ple
        self.kv_sharing_mode = kv_sharing_mode

        self.input_layernorm = Gemma4RMSNorm(d_model, with_scale=True)
        self.post_attention_layernorm = Gemma4RMSNorm(d_model, with_scale=True)
        self.self_attn = TinyGemma4Attention(
            d_model,
            layer_type=layer_type,
            k_eq_v=k_eq_v,
            kv_sharing_mode=kv_sharing_mode,
        )

        self.pre_feedforward_layernorm = Gemma4RMSNorm(d_model, with_scale=True)
        self.mlp = TinyDenseGeGLU(d_model, inter_dim)
        self.post_feedforward_layernorm = Gemma4RMSNorm(d_model, with_scale=True)

        if is_moe:
            self.post_feedforward_layernorm_1: Gemma4RMSNorm | None = Gemma4RMSNorm(
                d_model, with_scale=True
            )
            self.pre_feedforward_layernorm_2: Gemma4RMSNorm | None = Gemma4RMSNorm(
                d_model, with_scale=True
            )
            self.post_feedforward_layernorm_2: Gemma4RMSNorm | None = Gemma4RMSNorm(
                d_model, with_scale=True
            )
            self.router: TinyGemma4Router | None = TinyGemma4Router(
                d_model, num_experts=num_experts, top_k=top_k
            )
            self.experts_gate_up: nn.Parameter | None = nn.Parameter(
                torch.randn(num_experts, 2 * moe_inter, d_model) * 0.05
            )
            self.experts_down: nn.Parameter | None = nn.Parameter(
                torch.randn(num_experts, d_model, moe_inter) * 0.05
            )
        else:
            self.post_feedforward_layernorm_1 = None
            self.pre_feedforward_layernorm_2 = None
            self.post_feedforward_layernorm_2 = None
            self.router = None
            self.experts_gate_up = None
            self.experts_down = None

        if d_ple > 0:
            self.per_layer_input_gate: nn.Linear | None = nn.Linear(d_model, d_ple, bias=False)
            self.per_layer_projection: nn.Linear | None = nn.Linear(d_ple, d_model, bias=False)
            self.post_per_layer_input_norm: Gemma4RMSNorm | None = Gemma4RMSNorm(
                d_model, with_scale=True
            )
        else:
            self.per_layer_input_gate = None
            self.per_layer_projection = None
            self.post_per_layer_input_norm = None

        self.register_buffer("layer_scalar", torch.tensor([0.92], dtype=torch.float32))

    def finish_from_write(
        self,
        residual: torch.Tensor,
        z_write: torch.Tensor,
        *,
        per_layer_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply outer post_feedforward_layernorm, residual add, optional M5 PLE, layer_scalar."""
        h = residual + self.post_feedforward_layernorm(z_write)
        if self.d_ple > 0:
            if per_layer_input is None:
                raise RuntimeError("M5 layer requires per_layer_input during forward/replay!")
            assert (
                self.per_layer_input_gate is not None
                and self.per_layer_projection is not None
                and self.post_per_layer_input_norm is not None
            )
            gated = F.gelu(self.per_layer_input_gate(h), approximate="tanh") * per_layer_input
            h = h + self.post_per_layer_input_norm(self.per_layer_projection(gated))
        return h * self.layer_scalar.to(h.dtype)

    def forward(
        self,
        h: torch.Tensor,
        *,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        per_layer_input: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        attn_out = self.self_attn(self.input_layernorm(h), shared_kv_states=shared_kv_states)
        residual = h + self.post_attention_layernorm(attn_out)
        extras: dict[str, Any] = {}

        if not self.is_moe:
            z_write = self.mlp(self.pre_feedforward_layernorm(residual))
        else:
            assert (
                self.post_feedforward_layernorm_1 is not None
                and self.pre_feedforward_layernorm_2 is not None
                and self.post_feedforward_layernorm_2 is not None
                and self.router is not None
                and self.experts_gate_up is not None
                and self.experts_down is not None
            )
            bsz, seq_len, d = residual.shape
            h_1 = self.post_feedforward_layernorm_1(
                self.mlp(self.pre_feedforward_layernorm(residual))
            )
            residual_flat = residual.reshape(-1, d)
            top_idx, top_w = self.router(residual_flat)
            r_2 = self.pre_feedforward_layernorm_2(residual_flat)
            routed_acc = torch.zeros_like(residual_flat, dtype=torch.float32)
            for k_i in range(self.router.top_k):
                e_ids = top_idx[:, k_i]
                w_i = top_w[:, k_i].float().unsqueeze(-1)
                gu_sel = self.experts_gate_up.index_select(0, e_ids)
                dp_sel = self.experts_down.index_select(0, e_ids)
                proj = torch.bmm(gu_sel, r_2.unsqueeze(-1)).squeeze(-1)
                g, u = proj.chunk(2, dim=-1)
                act = F.gelu(g, approximate="tanh") * u
                out_e = torch.bmm(dp_sel, act.unsqueeze(-1)).squeeze(-1)
                routed_acc = routed_acc + w_i * out_e.float()
            h_2 = self.post_feedforward_layernorm_2(
                routed_acc.to(residual.dtype).view(bsz, seq_len, d)
            )
            z_write = h_1 + h_2
            extras["h_1"] = h_1
            extras["h_2"] = h_2
            extras["top_k_index"] = top_idx.view(bsz, seq_len, self.router.top_k)
            extras["top_k_weights"] = top_w.view(bsz, seq_len, self.router.top_k)

        out = self.finish_from_write(residual, z_write, per_layer_input=per_layer_input)
        extras["layer_scalar"] = float(self.layer_scalar.item())
        return out, z_write, residual, extras


class TinyReferenceLM(nn.Module):
    """Unified tiny reference model supporting exact M1-M7 architectures + cached-suffix replay."""

    def __init__(
        self,
        model_id: str,
        *,
        vocab_size: int = 64,
        d_model: int = 16,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if model_id not in {"M1", "M2", "M3", "M4", "M5", "M6", "M7"}:
            raise ValueError(f"Unknown model_id: {model_id!r}")
        torch.manual_seed(seed)
        self.model_id = model_id
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.softcap: float | None = 30.0 if model_id in {"M5", "M6", "M7"} else None
        self.d_ple: int = 8 if model_id == "M5" else 0
        self.is_4stream: bool = model_id == "M4"

        if model_id in {"M1", "M2", "M3"}:
            is_moe = model_id == "M3"
            self.anchor_layer = 2
            self.layers = nn.ModuleList(
                [
                    TinyQwen35Layer(
                        d_model,
                        "full_attention" if i == 3 else "linear_attention",
                        is_moe=is_moe,
                        inter_dim=32,
                    )
                    for i in range(4)
                ]
            )
            self.norm: nn.Module | None = QwenZeroCenteredRMSNorm(d_model)
            self.hyper_connection_mixer: TinyQwen4GatedResidual | None = None
            if model_id == "M1":
                self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
                self.lm_head.weight = self.embed_tokens.weight
            else:
                self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        elif model_id == "M4":
            self.anchor_layer = 2
            self.layers = nn.ModuleList(
                [
                    TinyQwen4Layer(
                        d_model,
                        "full_attention" if i == 3 else "linear_attention",
                        has_ple=(i == 1),
                    )
                    for i in range(4)
                ]
            )
            # M4 has NO model.norm — hyper_connection_mixer feeds lm_head directly!
            self.norm = None
            self.hyper_connection_mixer = TinyQwen4GatedResidual(
                d_model, hc_count=4, use_combine=False
            )
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        elif model_id == "M5":
            # 6 layers: L0,1 none; L2 sliding store; L3 full store; L4 sliding reuse; L5 full reuse
            self.anchor_layer = 4  # Inside KV-reuse zone, mirroring real M5 L24/L32!
            self.kv_shared_start = 4
            modes = ["none", "none", "store", "store", "reuse", "reuse"]
            ltypes = [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ]
            self.layers = nn.ModuleList(
                [
                    TinyGemma4Layer(
                        d_model,
                        lt,
                        is_moe=False,
                        k_eq_v=False,
                        kv_sharing_mode=mode,
                        d_ple=self.d_ple,
                    )
                    for lt, mode in zip(ltypes, modes, strict=True)
                ]
            )
            self.embed_tokens_per_layer = nn.Embedding(vocab_size, len(self.layers) * self.d_ple)
            self.per_layer_model_projection = nn.Linear(
                d_model, len(self.layers) * self.d_ple, bias=False
            )
            self.per_layer_projection_norm = Gemma4RMSNorm(self.d_ple, with_scale=True)
            self.norm = Gemma4RMSNorm(d_model, with_scale=True)
            self.hyper_connection_mixer = None
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = self.embed_tokens.weight
        else:
            # M6 (dense k_eq_v) or M7 (dual-path MoE k_eq_v)
            self.anchor_layer = 2
            is_moe = model_id == "M7"
            self.layers = nn.ModuleList(
                [
                    TinyGemma4Layer(
                        d_model,
                        "full_attention" if i == 3 else "sliding_attention",
                        is_moe=is_moe,
                        k_eq_v=True,
                        kv_sharing_mode="none",
                        d_ple=0,
                    )
                    for i in range(4)
                ]
            )
            self.norm = Gemma4RMSNorm(d_model, with_scale=True)
            self.hyper_connection_mixer = None
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = self.embed_tokens.weight

        # Scale weights modestly for numerical stability
        with torch.no_grad():
            for name, p in self.named_parameters():
                if "weight" in name and p.ndim >= 2:
                    p.mul_(0.35)
                if name.endswith("layer_scalar"):
                    p.fill_(0.92)
        self.to(dtype=dtype)

    def _compute_per_layer_inputs(
        self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        n_layers = len(self.layers)
        tok_emb = self.embed_tokens_per_layer(input_ids).float() * math.sqrt(self.d_ple)
        tok_emb = tok_emb.view(bsz, seq_len, n_layers, self.d_ple)
        proj = self.per_layer_model_projection(inputs_embeds).float() * (self.d_model**-0.5)
        proj = proj.view(bsz, seq_len, n_layers, self.d_ple)
        proj = self.per_layer_projection_norm(proj.to(inputs_embeds.dtype)).float()
        return ((proj + tok_emb) * (2.0**-0.5)).to(inputs_embeds.dtype)

    def _project_logits(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.model_id == "M4":
            assert self.hyper_connection_mixer is not None
            final_h, _ = self.hyper_connection_mixer.select(h)
        else:
            assert self.norm is not None
            final_h = self.norm(h)
        raw_logits = self.lm_head(final_h)
        if self.softcap is not None:
            logits = torch.tanh(raw_logits / self.softcap) * self.softcap
        else:
            logits = raw_logits
        return logits, raw_logits, final_h

    def forward_full(
        self,
        input_ids: torch.Tensor,
        *,
        lengths: list[int] | None = None,
        strict_autocast_guard: bool = True,
        simulate_v5271_autocast_bug: bool = False,
    ) -> TinyForwardCache:
        bsz, seq_len = input_ids.shape
        if lengths is None:
            valid_mask = torch.ones(bsz, seq_len, device=input_ids.device, dtype=torch.float32)
        else:
            valid_mask = (
                torch.arange(seq_len, device=input_ids.device)[None, :]
                < torch.tensor(lengths, device=input_ids.device)[:, None]
            ).float()

        embeds = self.embed_tokens(input_ids)
        if self.model_id in {"M5", "M6", "M7"}:
            embeds = (embeds.float() * math.sqrt(self.d_model)).to(embeds.dtype)

        per_layer_inputs = (
            self._compute_per_layer_inputs(input_ids, embeds) if self.model_id == "M5" else None
        )
        h = embeds.repeat(1, 1, 4) if self.is_4stream else embeds
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        layer_writes: dict[int, torch.Tensor] = {}
        layer_residuals: dict[int, torch.Tensor] = {}
        layer_extras: dict[int, dict[str, Any]] = {}
        penult_h = h

        for idx, layer in enumerate(self.layers):
            if isinstance(layer, TinyQwen35Layer):
                h, z_w, res, ext = layer(h, valid_mask=valid_mask)
            elif isinstance(layer, TinyQwen4Layer):
                h, z_w, res, ext = layer(
                    h,
                    input_ids=input_ids,
                    valid_mask=valid_mask,
                    strict_autocast_guard=strict_autocast_guard,
                    simulate_v5271_autocast_bug=simulate_v5271_autocast_bug,
                )
            else:
                assert isinstance(layer, TinyGemma4Layer)
                pli = per_layer_inputs[:, :, idx, :] if per_layer_inputs is not None else None
                h, z_w, res, ext = layer(h, shared_kv_states=shared_kv, per_layer_input=pli)
            layer_writes[idx] = z_w
            layer_residuals[idx] = res
            layer_extras[idx] = ext
            if idx == len(self.layers) - 2:
                penult_h = h

        logits, raw_logits, final_h = self._project_logits(h)
        return TinyForwardCache(
            model_id=self.model_id,
            input_ids=input_ids,
            valid_mask=valid_mask,
            logits=logits,
            raw_logits=raw_logits,
            final_hidden=final_h,
            penultimate_hidden=penult_h,
            layer_writes=layer_writes,
            layer_residuals=layer_residuals,
            layer_extras=layer_extras,
            shared_kv_states=shared_kv,
            per_layer_inputs=per_layer_inputs,
        )

    def replay_suffix(
        self,
        cache: TinyForwardCache,
        *,
        layer_idx: int,
        edited_write: torch.Tensor,
        return_final_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Cached-suffix replay starting directly at layer_idx with edited_write."""
        res = cache.layer_residuals[layer_idx]
        layer = self.layers[layer_idx]
        if isinstance(layer, TinyQwen35Layer):
            h = res + edited_write
        elif isinstance(layer, TinyQwen4Layer):
            w_inj = cache.layer_extras[layer_idx]["injection_weights"]
            h = TinyQwen4GatedResidual.combine(res, edited_write, w_inj)
        else:
            assert isinstance(layer, TinyGemma4Layer)
            pli = (
                cache.per_layer_inputs[:, :, layer_idx, :]
                if cache.per_layer_inputs is not None
                else None
            )
            h = layer.finish_from_write(res, edited_write, per_layer_input=pli)

        # Keep a shallow copy of shared_kv_states so store layers downstream update locally
        kv_copy = dict(cache.shared_kv_states)
        for next_idx in range(layer_idx + 1, len(self.layers)):
            nxt = self.layers[next_idx]
            if isinstance(nxt, TinyQwen35Layer):
                h, _, _, _ = nxt(h, valid_mask=cache.valid_mask)
            elif isinstance(nxt, TinyQwen4Layer):
                h, _, _, _ = nxt(h, input_ids=cache.input_ids, valid_mask=cache.valid_mask)
            else:
                assert isinstance(nxt, TinyGemma4Layer)
                pli = (
                    cache.per_layer_inputs[:, :, next_idx, :]
                    if cache.per_layer_inputs is not None
                    else None
                )
                h, _, _, _ = nxt(h, shared_kv_states=kv_copy, per_layer_input=pli)

        logits, _, final_h = self._project_logits(h)
        if return_final_hidden:
            return logits, final_h
        return logits


def _rmsnorm_vjp_relp(
    x: torch.Tensor,
    cotangent: torch.Tensor,
    norm: nn.Module,
) -> torch.Tensor:
    """Exact @torch.no_grad() RelP VJP through RMSNorm (LN-rule: frozen RMS denominator).

    Handles Qwen (eps, 1+w) and Gemma4RMSNorm (variance_epsilon, multiplicative/unscaled).
    Accumulates in float64 internally to prevent small-RMS float32 rounding amplification.
    """
    x_f = x.double()
    c_f = cotangent.double()
    if isinstance(norm, Gemma4RMSNorm):
        eps = norm.variance_epsilon
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        if norm.with_scale:
            c_f = c_f * norm.weight.double()
        return (c_f * inv_rms).type_as(cotangent)
    if isinstance(norm, Qwen4GroupedRMSNorm):
        orig = x.shape
        x_g = x_f.view(*orig[:-1], norm.num_groups, norm.group_size)
        inv_rms = torch.rsqrt(x_g.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
        c_scaled = (c_f * (1.0 + norm.weight.double())).view(
            *orig[:-1], norm.num_groups, norm.group_size
        )
        return (c_scaled * inv_rms).reshape(orig).type_as(cotangent)
    assert isinstance(norm, QwenZeroCenteredRMSNorm)
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    return (c_f * (1.0 + norm.weight.double()) * inv_rms).type_as(cotangent)


@torch.no_grad()
def relp_primal_vjp_single_layer(
    layer: nn.Module,
    residual: torch.Tensor,
    write_z: torch.Tensor,
    cotangent_out: torch.Tensor,
    *,
    injection_weights: torch.Tensor | None = None,
    per_layer_input: torch.Tensor | None = None,
) -> torch.Tensor:
    """@torch.no_grad() primal-linearization RelP VJP from layer output back to write_z.

    Covers M1/M2/M3 (identity), M4 (4-stream combine w_inj), M5 (outer norm + PLE gate + scalar),
    M6 (outer norm + scalar), and M7 (outer norm + scalar). Zero self.eps crashes on Gemma 4.
    """
    if isinstance(layer, TinyQwen35Layer):
        return cotangent_out.clone()
    if isinstance(layer, TinyQwen4Layer):
        assert injection_weights is not None
        c_4 = cotangent_out.double().view(*cotangent_out.shape[:-1], 4, -1)
        return (c_4 * injection_weights.double().unsqueeze(-1)).sum(dim=-2).type_as(cotangent_out)
    assert isinstance(layer, TinyGemma4Layer)
    # Undo in-place *= layer_scalar in float64 to match exact RelP operator
    c = cotangent_out.double() * layer.layer_scalar.double()
    z_d = write_z.double()
    rms_outer = torch.sqrt(
        z_d.pow(2).mean(dim=-1, keepdim=True) + layer.post_feedforward_layernorm.variance_epsilon
    )
    h_pre_ple = (
        residual.double() + (z_d / rms_outer) * layer.post_feedforward_layernorm.weight.double()
    )
    if layer.d_ple > 0:
        assert (
            per_layer_input is not None
            and layer.per_layer_input_gate is not None
            and layer.per_layer_projection is not None
            and layer.post_per_layer_input_norm is not None
        )
        pli_d = per_layer_input.double()
        gate_pre = F.linear(h_pre_ple, layer.per_layer_input_gate.weight.double())
        gate_act = F.gelu(gate_pre, approximate="tanh")
        # Half-rule / frozen gate-act ratio: treat gelu(g)/g * e_ple as detached gain
        ple_raw = F.linear(gate_act * pli_d, layer.per_layer_projection.weight.double())
        c_ple_proj = _rmsnorm_vjp_relp(ple_raw, c, layer.post_per_layer_input_norm)
        c_gated = F.linear(c_ple_proj, layer.per_layer_projection.weight.double().T)
        # RelP exact primal linearization of gelu(g) * e_ple with detached ratio phi(g)/g
        safe_ratio = torch.where(
            gate_pre.abs() > 1e-7,
            gate_act / torch.where(gate_pre.abs() > 1e-7, gate_pre, torch.ones_like(gate_pre)),
            torch.full_like(gate_pre, 0.5),
        )
        c_gate_pre = c_gated * pli_d * safe_ratio
        c_from_ple = F.linear(c_gate_pre, layer.per_layer_input_gate.weight.double().T)
        c = c + c_from_ple
    # Pull through outer post_feedforward_layernorm using Gemma4RMSNorm.variance_epsilon
    return _rmsnorm_vjp_relp(z_d, c, layer.post_feedforward_layernorm).type_as(cotangent_out)


def patched_autograd_relp_single_layer(
    layer: nn.Module,
    residual: torch.Tensor,
    write_z: torch.Tensor,
    cotangent_out: torch.Tensor,
    *,
    injection_weights: torch.Tensor | None = None,
    per_layer_input: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference patched-autograd RelP VJP (detaching RMS denominators & nonlinear ratios)."""
    z_var = write_z.detach().double().clone().requires_grad_(True)
    if isinstance(layer, TinyQwen35Layer):
        out = residual.detach().double() + z_var
    elif isinstance(layer, TinyQwen4Layer):
        assert injection_weights is not None
        out = TinyQwen4GatedResidual.combine(
            residual.detach().double(), z_var, injection_weights.detach().double()
        )
    else:
        assert isinstance(layer, TinyGemma4Layer)
        # LN-rule: detach RMS denominator using variance_epsilon
        rms = torch.sqrt(
            z_var.detach().pow(2).mean(dim=-1, keepdim=True)
            + layer.post_feedforward_layernorm.variance_epsilon
        )
        normed = (z_var / rms) * layer.post_feedforward_layernorm.weight.double()
        h = residual.detach().double() + normed
        if layer.d_ple > 0:
            assert (
                per_layer_input is not None
                and layer.per_layer_input_gate is not None
                and layer.per_layer_projection is not None
                and layer.post_per_layer_input_norm is not None
            )
            gate_pre = F.linear(h, layer.per_layer_input_gate.weight.double())
            gate_det = gate_pre.detach()
            ratio = torch.where(
                gate_det.abs() > 1e-7,
                F.gelu(gate_det, approximate="tanh")
                / torch.where(gate_det.abs() > 1e-7, gate_det, torch.ones_like(gate_det)),
                torch.full_like(gate_det, 0.5),
            )
            ple_raw = F.linear(
                gate_pre * ratio * per_layer_input.detach().double(),
                layer.per_layer_projection.weight.double(),
            )
            ple_rms = torch.sqrt(
                ple_raw.detach().pow(2).mean(dim=-1, keepdim=True)
                + layer.post_per_layer_input_norm.variance_epsilon
            )
            h = h + (ple_raw / ple_rms) * layer.post_per_layer_input_norm.weight.double()
        out = h * layer.layer_scalar.double()

    (grad_z,) = torch.autograd.grad(
        out, z_var, grad_outputs=cotangent_out.double(), allow_unused=False
    )
    return grad_z.type_as(cotangent_out)
