"""Tiny deterministic synthetic PyTorch models matching transformers==5.27.1 layouts.

Designed for fast (<30s) CPU unit tests of all Wave 1 & Wave 2 adapters, recorders,
8-cell counterfactuals, and primal-linearization VJP lens fitting without downloading weights.
All non-trivial scale parameters (layer_scalar, per_expert_scale, RMSNorm weights, router scale)
are initialized away from 1.0/0.0 so any missing scaling or norm bug is caught immediately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from causal_lenses.models.components import (
    GatedDeltaNet,
    GatedMLP,
    Gemma4Attention,
    Gemma4RMSNorm,
    Gemma4Router,
    ParallelExperts,
    Qwen4HyperConnection,
    Qwen4Layer1PLE,
    Qwen35RMSNorm,
    QwenFullAttention,
    QwenSparseMoEBlock,
    apply_logit_softcap,
    gelu_pytorch_tanh,
)


def _init_linear_weights(module: nn.Module, *, seed: int) -> None:
    """Deterministically initialize weights with non-trivial norm weights & scalars."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if not param.is_floating_point():
                continue
            if name.endswith("layer_scalar"):
                param.copy_(0.85 + 0.3 * torch.rand(param.shape, generator=gen))
            elif name.endswith("per_expert_scale"):
                param.copy_(0.7 + 0.8 * torch.rand(param.shape, generator=gen))
            elif name.endswith("router.scale"):
                param.copy_(0.8 + 0.4 * torch.rand(param.shape, generator=gen))
            elif "norm" in name and name.endswith("weight"):
                # Qwen zero-centered norms start near 0; Gemma multiplicative norms near 1
                if torch.allclose(param, torch.ones_like(param)):
                    param.copy_(0.85 + 0.3 * torch.rand(param.shape, generator=gen))
                else:
                    param.copy_(0.1 * torch.randn(param.shape, generator=gen))
            elif name.endswith("A_log"):
                param.copy_(-0.5 + 0.4 * torch.randn(param.shape, generator=gen))
            elif name.endswith("dt_bias"):
                param.copy_(0.2 * torch.randn(param.shape, generator=gen))
            elif param.ndim >= 2:
                fan_in = param.shape[-1]
                std = 0.5 / math.sqrt(max(1, fan_in))
                param.copy_(torch.randn(param.shape, generator=gen) * std)
            else:
                param.copy_(0.1 * torch.randn(param.shape, generator=gen))


# ---------------------------------------------------------------------------
# 1. Qwen3.5 Dense (M1 / M2) & Qwen3.5 MoE (M3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticQwen35Config:
    vocab_size: int = 64
    hidden_size: int = 16
    num_layers: int = 4
    num_heads: int = 2
    head_dim: int = 8
    intermediate_size: int = 24
    is_moe: bool = False
    num_experts: int = 6
    top_k: int = 2
    moe_intermediate_size: int = 8
    shared_intermediate_size: int = 8
    rms_norm_eps: float = 1e-6
    moe_backend: str = "grouped_mm"
    prefer_grouped_mm: bool | None = None
    think_token_id: int = 2
    end_think_token_id: int = 3


class SyntheticQwen35Layer(nn.Module):
    """Single Qwen3.5 decoder layer (linear_attention or full_attention + Dense/MoE MLP)."""

    def __init__(self, cfg: SyntheticQwen35Config, layer_idx: int, seed: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = "full_attention" if (layer_idx % 4 == 3) else "linear_attention"
        self.input_layernorm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.linear_attn: GatedDeltaNet | None = GatedDeltaNet(
                cfg.hidden_size,
                num_heads=cfg.num_heads,
                head_dim=cfg.head_dim,
                output_gate_type="silu",
                eps=cfg.rms_norm_eps,
            )
            self.self_attn: QwenFullAttention | None = None
        else:
            self.linear_attn = None
            self.self_attn = QwenFullAttention(
                cfg.hidden_size,
                num_heads=cfg.num_heads,
                num_kv_heads=cfg.num_heads,
                head_dim=cfg.head_dim,
                attn_output_gate=True,
                eps=cfg.rms_norm_eps,
            )
        self.post_attention_layernorm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if cfg.is_moe:
            self.mlp: nn.Module = QwenSparseMoEBlock(
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                cfg.shared_intermediate_size,
                cfg.num_experts,
                cfg.top_k,
                moe_backend=cfg.moe_backend,
                prefer_grouped_mm=cfg.prefer_grouped_mm,
                seed=seed + layer_idx * 31,
            )
        else:
            self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size, activation="silu")

    def forward_attention(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = self.input_layernorm(hidden_states)
        if self.linear_attn is not None:
            attn_out = self.linear_attn(normed)
        else:
            assert self.self_attn is not None
            attn_out = self.self_attn(normed)
        return hidden_states + attn_out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        post_attn = self.forward_attention(hidden_states)
        mlp_in = self.post_attention_layernorm(post_attn)
        z = self.mlp(mlp_in)
        return post_attn + z


class SyntheticQwen35Backbone(nn.Module):
    def __init__(self, cfg: SyntheticQwen35Config, seed: int) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [SyntheticQwen35Layer(cfg, i, seed=seed) for i in range(cfg.num_layers)]
        )
        self.norm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class SyntheticQwen35CausalLM(nn.Module):
    """Tiny Qwen3.5 Dense (M1/M2) or MoE (M3) causal LM matching HF layout."""

    def __init__(self, cfg: SyntheticQwen35Config, *, seed: int = 7) -> None:
        super().__init__()
        self.config = cfg
        self.model = SyntheticQwen35Backbone(cfg, seed=seed)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        _init_linear_weights(self, seed=seed)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        if use_cache:
            raise ValueError("use_cache must be False per Track 3 contract")
        h = self.model(input_ids)
        return self.lm_head(h)


# ---------------------------------------------------------------------------
# 2. Qwen4 MoE (M4: 4-stream HC, sigmoid DeltaNet, L1 HostNgrams PLE, no model.norm)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticQwen4Config:
    vocab_size: int = 64
    hidden_size: int = 16
    hc_count: int = 4
    hc_lowrank: int = 12
    num_layers: int = 4
    num_heads: int = 2
    head_dim: int = 8
    num_experts: int = 6
    top_k: int = 2
    moe_intermediate_size: int = 8
    shared_intermediate_size: int = 8
    ple_layer_idx: int = 1
    ple_num_shards: int = 4
    ple_rows_per_shard: int = 32
    rms_norm_eps: float = 1e-6
    linear_attn_output_gate_type: str = "sigmoid"
    moe_backend: str = "grouped_mm"
    prefer_grouped_mm: bool | None = None


class SyntheticQwen4Layer(nn.Module):
    """Single Qwen4 4-stream decoder layer with H_res=I_4, sigmoid DeltaNet, optional L1 PLE."""

    def __init__(self, cfg: SyntheticQwen4Config, layer_idx: int, seed: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = "full_attention" if (layer_idx % 4 == 3) else "linear_attention"
        self.attn_hyper_connection = Qwen4HyperConnection(
            cfg.hidden_size,
            hc_count=cfg.hc_count,
            hc_lowrank=cfg.hc_lowrank,
            eps=cfg.rms_norm_eps,
            use_combine=True,
        )
        if self.layer_type == "linear_attention":
            self.linear_attn: GatedDeltaNet | None = GatedDeltaNet(
                cfg.hidden_size,
                num_heads=cfg.num_heads,
                head_dim=cfg.head_dim,
                output_gate_type=cfg.linear_attn_output_gate_type,
                eps=cfg.rms_norm_eps,
            )
            self.self_attn: QwenFullAttention | None = None
        else:
            self.linear_attn = None
            self.self_attn = QwenFullAttention(
                cfg.hidden_size,
                num_heads=cfg.num_heads,
                num_kv_heads=cfg.num_heads,
                head_dim=cfg.head_dim,
                attn_output_gate=True,
                eps=cfg.rms_norm_eps,
            )

        self.mlp_hyper_connection = Qwen4HyperConnection(
            cfg.hidden_size,
            hc_count=cfg.hc_count,
            hc_lowrank=cfg.hc_lowrank,
            eps=cfg.rms_norm_eps,
            use_combine=True,
        )
        self.mlp = QwenSparseMoEBlock(
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.shared_intermediate_size,
            cfg.num_experts,
            cfg.top_k,
            moe_backend=cfg.moe_backend,
            prefer_grouped_mm=cfg.prefer_grouped_mm,
            seed=seed + layer_idx * 41,
        )
        if layer_idx == cfg.ple_layer_idx:
            self.ple: Qwen4Layer1PLE | None = Qwen4Layer1PLE(
                cfg.hidden_size,
                hc_count=cfg.hc_count,
                num_shards=cfg.ple_num_shards,
                rows_per_shard=cfg.ple_rows_per_shard,
                eps=cfg.rms_norm_eps,
                seed=seed + 503,
            )
        else:
            self.ple = None

    def forward_attention_and_ple(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = hidden_states
        if self.ple is not None:
            if input_ids is None:
                raise RuntimeError("Qwen4 Layer-1 PLE requires input_ids")
            h = self.ple(h, input_ids)
        attn_in, h_hat_a, _ = self.attn_hyper_connection.select(h)
        w_inj_a = self.attn_hyper_connection.injection_weights(h_hat_a)
        if self.linear_attn is not None:
            attn_out = self.linear_attn(attn_in)
        else:
            assert self.self_attn is not None
            attn_out = self.self_attn(attn_in)
        return self.attn_hyper_connection.combine(h, w_inj_a, attn_out)

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        post_attn = self.forward_attention_and_ple(hidden_states, input_ids=input_ids)
        mlp_in, h_hat_m, _ = self.mlp_hyper_connection.select(post_attn)
        w_inj_m = self.mlp_hyper_connection.injection_weights(h_hat_m)
        z = self.mlp(mlp_in)
        return self.mlp_hyper_connection.combine(post_attn, w_inj_m, z)


class SyntheticQwen4Backbone(nn.Module):
    """Qwen4 backbone with 4-stream state and hyper_connection_mixer (NO model.norm!)."""

    def __init__(self, cfg: SyntheticQwen4Config, seed: int) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [SyntheticQwen4Layer(cfg, i, seed=seed) for i in range(cfg.num_layers)]
        )
        # Crucially: NO self.norm attribute — hyper_connection_mixer feeds lm_head directly!
        self.hyper_connection_mixer = Qwen4HyperConnection(
            cfg.hidden_size,
            hc_count=cfg.hc_count,
            hc_lowrank=cfg.hc_lowrank,
            eps=cfg.rms_norm_eps,
            use_combine=False,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embed_tokens(input_ids)
        h = emb.repeat(1, 1, self.config.hc_count)
        for layer in self.layers:
            h = layer(h, input_ids=input_ids)
        mixed = self.hyper_connection_mixer(h)
        assert isinstance(mixed, torch.Tensor)
        return mixed


class SyntheticQwen4CausalLM(nn.Module):
    def __init__(self, cfg: SyntheticQwen4Config, *, seed: int = 11) -> None:
        super().__init__()
        self.config = cfg
        self.model = SyntheticQwen4Backbone(cfg, seed=seed)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        _init_linear_weights(self, seed=seed)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        if use_cache:
            raise ValueError("use_cache must be False per Track 3 contract")
        h_final = self.model(input_ids)
        return self.lm_head(h_final)


# ---------------------------------------------------------------------------
# 3. Gemma 4 MoE (M7: dual-norm dense+routed, outer norm, layer_scalar, k_eq_v, softcap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticGemma4MoEConfig:
    vocab_size: int = 64
    hidden_size: int = 16
    num_layers: int = 4
    num_heads: int = 2
    num_kv_heads: int = 2
    head_dim: int = 8
    sliding_window: int = 4
    intermediate_size: int = 12
    moe_intermediate_size: int = 8
    num_experts: int = 6
    top_k: int = 2
    attention_k_eq_v: bool = True
    final_logit_softcapping: float = 30.0
    rms_norm_eps: float = 1e-6
    moe_backend: str = "grouped_mm"
    prefer_grouped_mm: bool | None = None


class SyntheticGemma4MoELayer(nn.Module):
    """Exact transformers==5.27.1 M7 Gemma 4 26B-A4B dual-path MoE decoder layer."""

    def __init__(self, cfg: SyntheticGemma4MoEConfig, layer_idx: int, seed: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = "full_attention" if (layer_idx % 3 == 2) else "sliding_attention"
        self.input_layernorm = Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True)
        self.self_attn = Gemma4Attention(
            cfg.hidden_size,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            layer_type=self.layer_type,
            sliding_window=cfg.sliding_window,
            attention_k_eq_v=cfg.attention_k_eq_v,
            kv_sharing_mode="none",
            eps=cfg.rms_norm_eps,
        )
        self.post_attention_layernorm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )

        # Parallel dense ("shared") path h_1
        self.pre_feedforward_layernorm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size, activation="gelu_pytorch_tanh")
        self.post_feedforward_layernorm_1 = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )

        # Routed MoE path h_2
        self.router = Gemma4Router(
            cfg.hidden_size, cfg.num_experts, cfg.top_k, eps=cfg.rms_norm_eps
        )
        self.pre_feedforward_layernorm_2 = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )
        gen = torch.Generator().manual_seed(seed + layer_idx * 53)
        gu = torch.randn(
            (cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size), generator=gen
        ) * (0.5 / math.sqrt(cfg.hidden_size))
        down = torch.randn(
            (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size), generator=gen
        ) * (0.5 / math.sqrt(cfg.moe_intermediate_size))
        self.experts = ParallelExperts(
            gu,
            down,
            activation="gelu_pytorch_tanh",
            moe_backend=cfg.moe_backend,
            prefer_grouped_mm=cfg.prefer_grouped_mm,
        )
        self.post_feedforward_layernorm_2 = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )

        # Outer common FFN norm + full-block layer_scalar
        self.post_feedforward_layernorm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )
        self.layer_scalar = nn.Parameter(torch.ones(1))

    def forward_attention(self, hidden_states: torch.Tensor) -> torch.Tensor:
        attn_in = self.input_layernorm(hidden_states)
        attn_out = self.post_attention_layernorm(self.self_attn(attn_in))
        return hidden_states + attn_out

    def compute_dual_paths(
        self, post_attn_residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Compute (h_1_dense, h_2_routed, z_L = h_1 + h_2, diagnostics)."""
        r1 = self.pre_feedforward_layernorm(post_attn_residual)
        dense_raw = self.mlp(r1)
        h_1 = self.post_feedforward_layernorm_1(dense_raw)

        top_k_weights, top_k_index, renorm_probs, full_probs = self.router(post_attn_residual)
        r2 = self.pre_feedforward_layernorm_2(post_attn_residual)
        routed_raw = self.experts(r2, top_k_index, top_k_weights)
        h_2 = self.post_feedforward_layernorm_2(routed_raw)
        z_l = h_1 + h_2
        diag = {
            "r1": r1,
            "r2": r2,
            "dense_raw": dense_raw,
            "routed_raw": routed_raw,
            "top_k_weights": top_k_weights,
            "top_k_index": top_k_index,
            "renorm_probs": renorm_probs,
            "full_probs": full_probs,
        }
        return h_1, h_2, z_l, diag

    def finish_from_write(
        self, post_attn_residual: torch.Tensor, z_l: torch.Tensor
    ) -> torch.Tensor:
        outer = self.post_feedforward_layernorm(z_l)
        return (post_attn_residual + outer) * self.layer_scalar

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        post_attn = self.forward_attention(hidden_states)
        _, _, z_l, _ = self.compute_dual_paths(post_attn)
        return self.finish_from_write(post_attn, z_l)


class SyntheticGemma4MoEBackbone(nn.Module):
    def __init__(self, cfg: SyntheticGemma4MoEConfig, seed: int) -> None:
        super().__init__()
        self.config = cfg
        self.embed_scale = math.sqrt(float(cfg.hidden_size))
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [SyntheticGemma4MoELayer(cfg, i, seed=seed) for i in range(cfg.num_layers)]
        )
        self.norm = Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids) * self.embed_scale
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class SyntheticGemma4MoECausalLM(nn.Module):
    def __init__(self, cfg: SyntheticGemma4MoEConfig, *, seed: int = 19) -> None:
        super().__init__()
        self.config = cfg
        self.model = SyntheticGemma4MoEBackbone(cfg, seed=seed)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        _init_linear_weights(self, seed=seed)
        # Tie embeddings as in Gemma 4 (tie_word_embeddings=True)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self, input_ids: torch.Tensor, use_cache: bool = False, *, apply_softcap: bool = True
    ) -> torch.Tensor:
        if use_cache:
            raise ValueError("use_cache must be False per Track 3 contract")
        h = self.model(input_ids)
        logits = self.lm_head(h)
        if apply_softcap:
            logits = apply_logit_softcap(logits, self.config.final_logit_softcapping)
        return logits


# ---------------------------------------------------------------------------
# 4. Gemma 4 Dense (M5 E4B-it with PLE + KV-sharing; M6 31B-it with k_eq_v=True)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticGemma4DenseConfig:
    vocab_size: int = 64
    hidden_size: int = 16
    num_layers: int = 6
    num_heads: int = 2
    num_kv_heads: int = 2
    head_dim: int = 8
    sliding_window: int = 4
    intermediate_size: int = 24
    attention_k_eq_v: bool = False
    hidden_size_per_layer_input: int = 0  # >0 for M5 (e.g. 8), 0 for M6
    num_kv_shared_layers: int = 0  # >0 for M5 (e.g. 2 -> last 2 layers reuse earlier K/V)
    final_logit_softcapping: float = 30.0
    rms_norm_eps: float = 1e-6

    @property
    def first_kv_shared_layer_idx(self) -> int:
        return self.num_layers - self.num_kv_shared_layers


def _gemma4_dense_layer_schedule(cfg: SyntheticGemma4DenseConfig) -> tuple[list[str], list[str]]:
    """Assign layer types (sliding/full) and M5 KV-sharing modes (none/store/reuse)."""
    layer_types = [
        "full_attention" if (i % 3 == 2) else "sliding_attention" for i in range(cfg.num_layers)
    ]
    modes = ["none"] * cfg.num_layers
    if cfg.num_kv_shared_layers > 0:
        first_shared = cfg.first_kv_shared_layer_idx
        last_non_shared: dict[str, int] = {}
        for i in range(first_shared):
            last_non_shared[layer_types[i]] = i
        for store_idx in last_non_shared.values():
            modes[store_idx] = "store"
        for i in range(first_shared, cfg.num_layers):
            modes[i] = "reuse"
    return layer_types, modes


class SyntheticGemma4DenseLayer(nn.Module):
    """Exact transformers==5.27.1 Gemma 4 Dense layer (M5 with PLE/KV-sharing or M6)."""

    def __init__(
        self,
        cfg: SyntheticGemma4DenseConfig,
        layer_idx: int,
        layer_type: str,
        kv_sharing_mode: str,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.kv_sharing_mode = kv_sharing_mode
        self.has_ple = cfg.hidden_size_per_layer_input > 0

        self.input_layernorm = Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True)
        self.self_attn = Gemma4Attention(
            cfg.hidden_size,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            layer_type=layer_type,
            sliding_window=cfg.sliding_window,
            attention_k_eq_v=cfg.attention_k_eq_v,
            kv_sharing_mode=kv_sharing_mode,
            eps=cfg.rms_norm_eps,
        )
        self.post_attention_layernorm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )
        self.pre_feedforward_layernorm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size, activation="gelu_pytorch_tanh")
        self.post_feedforward_layernorm = Gemma4RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
        )

        if self.has_ple:
            d_ple = cfg.hidden_size_per_layer_input
            self.per_layer_input_gate: nn.Linear | None = nn.Linear(
                cfg.hidden_size, d_ple, bias=False
            )
            self.per_layer_projection: nn.Linear | None = nn.Linear(
                d_ple, cfg.hidden_size, bias=False
            )
            self.post_per_layer_input_norm: Gemma4RMSNorm | None = Gemma4RMSNorm(
                cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True
            )
        else:
            self.per_layer_input_gate = None
            self.per_layer_projection = None
            self.post_per_layer_input_norm = None

        self.layer_scalar = nn.Parameter(torch.ones(1))

    def forward_attention(
        self,
        hidden_states: torch.Tensor,
        *,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        attn_in = self.input_layernorm(hidden_states)
        attn_out = self.post_attention_layernorm(
            self.self_attn(attn_in, shared_kv_states=shared_kv_states)
        )
        return hidden_states + attn_out

    def finish_from_write(
        self,
        post_attn_residual: torch.Tensor,
        z_l: torch.Tensor,
        *,
        per_layer_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = post_attn_residual + self.post_feedforward_layernorm(z_l)
        if self.has_ple:
            if per_layer_input is None:
                raise RuntimeError("Gemma 4 M5 layer with PLE requires per_layer_input")
            assert (
                self.per_layer_input_gate is not None
                and self.per_layer_projection is not None
                and self.post_per_layer_input_norm is not None
            )
            ple_gate = gelu_pytorch_tanh(self.per_layer_input_gate(h))
            ple_write = self.post_per_layer_input_norm(
                self.per_layer_projection(ple_gate * per_layer_input)
            )
            h = h + ple_write
        return h * self.layer_scalar

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        post_attn = self.forward_attention(hidden_states, shared_kv_states=shared_kv_states)
        z_l = self.mlp(self.pre_feedforward_layernorm(post_attn))
        return self.finish_from_write(post_attn, z_l, per_layer_input=per_layer_input)


class SyntheticGemma4DenseBackbone(nn.Module):
    def __init__(self, cfg: SyntheticGemma4DenseConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_scale = math.sqrt(float(cfg.hidden_size))
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layer_types, self.kv_sharing_modes = _gemma4_dense_layer_schedule(cfg)

        if cfg.hidden_size_per_layer_input > 0:
            d_ple = cfg.hidden_size_per_layer_input
            self.ple_scale = math.sqrt(float(d_ple))
            self.embed_tokens_per_layer: nn.Embedding | None = nn.Embedding(
                cfg.vocab_size, cfg.num_layers * d_ple
            )
            self.per_layer_model_projection: nn.Linear | None = nn.Linear(
                cfg.hidden_size, cfg.num_layers * d_ple, bias=False
            )
            self.per_layer_projection_norm: Gemma4RMSNorm | None = Gemma4RMSNorm(
                d_ple, eps=cfg.rms_norm_eps, with_scale=True
            )
        else:
            self.ple_scale = 0.0
            self.embed_tokens_per_layer = None
            self.per_layer_model_projection = None
            self.per_layer_projection_norm = None

        self.layers = nn.ModuleList(
            [
                SyntheticGemma4DenseLayer(cfg, i, self.layer_types[i], self.kv_sharing_modes[i])
                for i in range(cfg.num_layers)
            ]
        )
        self.norm = Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True)

    def compute_per_layer_inputs(
        self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor | None:
        """Compute M5 per_layer_inputs of shape (B, S, num_layers, d_ple)."""
        if self.config.hidden_size_per_layer_input <= 0:
            return None
        assert (
            self.embed_tokens_per_layer is not None
            and self.per_layer_model_projection is not None
            and self.per_layer_projection_norm is not None
        )
        bsz, seq_len = input_ids.shape
        d_ple = self.config.hidden_size_per_layer_input
        tok_ple = (
            self.embed_tokens_per_layer(input_ids).view(bsz, seq_len, self.config.num_layers, d_ple)
            * self.ple_scale
        )
        proj = self.per_layer_model_projection(inputs_embeds).view(
            bsz, seq_len, self.config.num_layers, d_ple
        ) * (float(self.config.hidden_size) ** -0.5)
        proj_normed = self.per_layer_projection_norm(proj)
        return (proj_normed + tok_ple) * (2.0**-0.5)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        inputs_embeds = self.embed_tokens(input_ids) * self.embed_scale
        per_layer_inputs = self.compute_per_layer_inputs(input_ids, inputs_embeds)
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        h = inputs_embeds
        for i, layer in enumerate(self.layers):
            pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            h = layer(h, per_layer_input=pli, shared_kv_states=shared_kv_states)
        return self.norm(h)


class SyntheticGemma4DenseCausalLM(nn.Module):
    def __init__(self, cfg: SyntheticGemma4DenseConfig, *, seed: int = 23) -> None:
        super().__init__()
        self.config = cfg
        self.model = SyntheticGemma4DenseBackbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        _init_linear_weights(self, seed=seed)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self, input_ids: torch.Tensor, use_cache: bool = False, *, apply_softcap: bool = True
    ) -> torch.Tensor:
        if use_cache:
            raise ValueError("use_cache must be False per Track 3 contract")
        h = self.model(input_ids)
        logits = self.lm_head(h)
        if apply_softcap:
            logits = apply_logit_softcap(logits, self.config.final_logit_softcapping)
        return logits


def build_synthetic_wave1_models(*, seed_base: int = 100) -> dict[str, nn.Module]:
    """Convenience factory returning tiny deterministic synthetic models for M1/M3/M4/M5/M6/M7."""
    return {
        "M1": SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=seed_base + 1),
        "M3": SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=True), seed=seed_base + 3),
        "M4": SyntheticQwen4CausalLM(SyntheticQwen4Config(), seed=seed_base + 4),
        "M5": SyntheticGemma4DenseCausalLM(
            SyntheticGemma4DenseConfig(
                num_layers=6,
                hidden_size_per_layer_input=8,
                num_kv_shared_layers=2,
                attention_k_eq_v=False,
            ),
            seed=seed_base + 5,
        ),
        "M6": SyntheticGemma4DenseCausalLM(
            SyntheticGemma4DenseConfig(
                num_layers=4,
                hidden_size_per_layer_input=0,
                num_kv_shared_layers=0,
                attention_k_eq_v=True,
            ),
            seed=seed_base + 6,
        ),
        "M7": SyntheticGemma4MoECausalLM(SyntheticGemma4MoEConfig(), seed=seed_base + 7),
    }
