"""Concrete Wave 1 & Wave 2 ModelAdapter implementations (§5.2, §5.3, Track 1 & Track 3).

Implements exact architecture-native capture, routing, normalization, and suffix replay for:
  - Qwen35DenseAdapter (M1 Qwen3.5-4B, M2 Qwen3.5-27B)
  - Qwen35MoEAdapter   (M3 Qwen3.5-35B-A3B)
  - Qwen4MoEAdapter    (M4 Qwen4-35B-A3B: 4-branch HC, L1 PLE, no model.norm, autocast off)
  - Gemma4MoEAdapter   (M7 Gemma 4 26B-A4B-it: dual inner + outer norm, layer_scalar, softcap)
  - Gemma4DenseAdapter (M5 Gemma 4 E4B-it PLE + KV-sharing; M6 Gemma 4 31B-it k_eq_v + softcap)

Enforces the fail-closed E3 / 111 EmbargoFirewall on suffix evaluation: any 111, E3 full-write,
recombined inside+outside, or confirmation-split suffix evaluation raises SealedTargetLeakageError
unless an explicit evaluator-only firewall has been unblinded after all 36 (29+7) checks pass.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from causal_lenses.infrastructure.torchtpu_runtime import (
    DEFAULT_CAUSAL_REPLAY_CONFIG,
    CausalReplayPrecisionConfig,
    assert_m4_autocast_disabled,
    assert_m4_post_ple_dtype,
    causal_replay_precision_context,
    validate_causal_replay_precision,
)
from causal_lenses.interventions.identity import (
    CanonicalInterventionSpec,
    EmbargoFirewall,
    InspectionPurpose,
    SealedTargetLeakageError,
)
from causal_lenses.models.base import InterventionSiteSpec, ModelAdapter, ModelSpec
from causal_lenses.models.components import (
    HostNgrams,
    MappedEmbedding,
    apply_activation,
    apply_logit_softcap,
    gelu_pytorch_tanh,
    rms_norm_inv_std,
)
from causal_lenses.models.registry import CORE_MODELS, M5_PRE_KV_SHARING_DIAGNOSTIC_ANCHORS


def _resolve_pos(seq_len: int, token_position: int) -> int:
    pos = seq_len + token_position if token_position < 0 else token_position
    if pos < 0 or pos >= seq_len:
        raise IndexError(f"token_position={token_position} out of range for seq_len={seq_len}")
    return int(pos)


def _norm_effective_weight_and_eps(norm_module: nn.Module) -> tuple[torch.Tensor | None, float]:
    """Extract (effective multiplicative weight or None, eps) for Qwen or Gemma RMSNorm."""
    if hasattr(norm_module, "variance_epsilon"):
        eps = float(norm_module.variance_epsilon)
        with_scale = bool(getattr(norm_module, "with_scale", True))
        w = getattr(norm_module, "weight", None)
        eff = w.detach().float() if (with_scale and w is not None) else None
        return eff, eps
    eps = float(getattr(norm_module, "eps", 1e-6))
    if hasattr(norm_module, "effective_weight"):
        eff = norm_module.effective_weight
        return (eff.detach().float() if eff is not None else None), eps
    w = getattr(norm_module, "weight", None)
    return (w.detach().float() if w is not None else None), eps


def _rms_linear_diagonal_scale(x: torch.Tensor, norm_module: nn.Module) -> torch.Tensor:
    """Return realized per-coordinate diagonal multiplier w_eff / rms(x) for RMSNorm."""
    eff_w, eps = _norm_effective_weight_and_eps(norm_module)
    inv_std = rms_norm_inv_std(x.float(), eps).squeeze(-1)  # scalar or (...,)
    if eff_w is None:
        return inv_std.unsqueeze(-1).expand_as(x.float())
    return inv_std.unsqueeze(-1) * eff_w.to(device=x.device, dtype=torch.float32)


def _param_fingerprint(model: nn.Module, *, max_tensors: int = 16) -> str:
    """Fast deterministic SHA-256 over parameter names, shapes, dtypes, and sample bytes."""
    h = hashlib.sha256()
    for idx, (name, p) in enumerate(sorted(model.named_parameters())):
        h.update(f"{name}:{tuple(p.shape)}:{p.dtype}".encode())
        if idx < max_tensors and p.numel() > 0:
            sample = p.detach().float().cpu().reshape(-1)[:16].numpy().tobytes()
            h.update(sample)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Native HF transformers==5.27.1 + Synthetic Layer Dispatch Helpers
# ---------------------------------------------------------------------------


def _unwrap_tensor(val: Any) -> torch.Tensor:
    return val[0] if isinstance(val, tuple) else val


def _mlp_forward_with_internals(
    mlp: nn.Module, x_t: torch.Tensor, *, default_activation: str = "silu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (out, gated_act, gate_pre) on synthetic OR native HF GatedMLP."""
    if hasattr(mlp, "forward_with_internals"):
        return mlp.forward_with_internals(x_t)
    gate_pre = mlp.gate_proj(x_t)
    up_pre = mlp.up_proj(x_t)
    act_fn = getattr(mlp, "act_fn", None)
    if callable(act_fn):
        gated_act = act_fn(gate_pre) * up_pre
    else:
        act_name = str(getattr(mlp, "activation", default_activation))
        gated_act = apply_activation(gate_pre, act_name) * up_pre
    out = mlp.down_proj(gated_act)
    return out, gated_act, gate_pre


def build_qwen35_mrope_position_ids(
    batch_size: int,
    seq_len: int,
    *,
    device: torch.device | str | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build 3D MRoPE position_ids (3, B, S) required by transformers==5.27.1 Qwen3_5TextModel.

    For text-only prompts, all three MRoPE axes (temporal, height, width) carry identical
    1D token positions (respecting attention_mask cumulative offsets when provided).
    """
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"batch_size={batch_size} and seq_len={seq_len} must be >= 1")
    if attention_mask is not None:
        if attention_mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} != {(batch_size, seq_len)}"
            )
        mask_long = attention_mask.to(device=device, dtype=torch.long)
        pos_2d = (mask_long.cumsum(dim=-1) - 1).clamp_min(0)
    else:
        pos_1d = torch.arange(seq_len, device=device, dtype=torch.long)
        pos_2d = pos_1d.unsqueeze(0).expand(batch_size, seq_len).contiguous()
    return pos_2d.unsqueeze(0).expand(3, batch_size, seq_len).contiguous()


def get_per_layer_num_key_value_heads(model_or_config: Any, layer_idx: int) -> int:
    """Read num_key_value_heads for a specific layer safely on Gemma 4 & Qwen checkpoints.

    Live Stage 1A verdict (transformers==5.27.1): accessing global config.num_key_value_heads
    on Gemma 4 models raises AmbiguousGlobalPerLayerAttributeError because sliding vs full
    attention layers have distinct KV head counts. Always resolve per-layer config or the
    layer module first, never relying on global config.num_key_value_heads.
    """
    if layer_idx < 0:
        raise ValueError(f"layer_idx must be >= 0, got {layer_idx}")
    cfg = getattr(model_or_config, "config", model_or_config)
    text_cfg = getattr(cfg, "text_config", cfg)

    # 1. Per-layer config accessors (transformers==5.27.1 Gemma 4)
    for owner in (text_cfg, cfg):
        if owner is None:
            continue
        get_lc = getattr(owner, "get_layer_config", None)
        if callable(get_lc):
            lc = get_lc(layer_idx)
            val = getattr(lc, "num_key_value_heads", None)
            if val is not None:
                return int(val)
        for list_attr in ("layer_configs", "per_layer_configs", "num_key_value_heads_per_layer"):
            seq = getattr(owner, list_attr, None)
            if seq is not None and layer_idx < len(seq):
                entry = seq[layer_idx]
                if isinstance(entry, int):
                    return int(entry)
                val = getattr(entry, "num_key_value_heads", None)
                if val is not None:
                    return int(val)

    # 2. Layer module inspection (self_attn.num_key_value_heads or k_proj shape)
    backbone = getattr(model_or_config, "model", model_or_config)
    layers = getattr(backbone, "layers", None)
    if layers is not None and layer_idx < len(layers):
        blk = layers[layer_idx]
        attn = getattr(blk, "self_attn", None)
        if attn is not None:
            for attr in ("num_key_value_heads", "num_kv_heads"):
                val = getattr(attn, attr, None)
                if val is not None:
                    return int(val)
            k_proj = getattr(attn, "k_proj", None)
            head_dim = getattr(attn, "head_dim", None)
            if k_proj is not None and head_dim:
                return int(k_proj.weight.shape[0] // int(head_dim))

    # 3. Safe fallback to global attribute (catching AmbiguousGlobalPerLayerAttributeError)
    for owner in (text_cfg, cfg):
        if owner is None:
            continue
        try:
            val = getattr(owner, "num_key_value_heads", None)
            if val is not None:
                return int(val)
        except Exception as exc:
            if "AmbiguousGlobalPerLayerAttributeError" in type(exc).__name__:
                continue
            raise
    raise AttributeError(f"Unable to resolve per-layer num_key_value_heads for layer {layer_idx}")


def _qwen35_attn_residual(blk: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Run attention sub-block on synthetic OR native HF Qwen3.5 decoder layer."""
    if hasattr(blk, "forward_attention"):
        return blk.forward_attention(h)
    normed = blk.input_layernorm(h)
    pos_ids_3d = build_qwen35_mrope_position_ids(
        int(normed.shape[0]), int(normed.shape[1]), device=normed.device
    )
    lin_attn = getattr(blk, "linear_attn", None)
    if lin_attn is not None:
        try:
            attn_out = _unwrap_tensor(lin_attn(normed, position_ids=pos_ids_3d))
        except TypeError:
            attn_out = _unwrap_tensor(lin_attn(normed))
    else:
        try:
            attn_out = _unwrap_tensor(blk.self_attn(normed, position_ids=pos_ids_3d))
        except TypeError:
            attn_out = _unwrap_tensor(blk.self_attn(normed))
    return h + attn_out


def _qwen4_attn_and_ple(
    blk: nn.Module, h: torch.Tensor, *, input_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Run optional L1 PLE + 4-stream attention on synthetic OR native HF Qwen4 layer."""
    if hasattr(blk, "forward_attention_and_ple"):
        return blk.forward_attention_and_ple(h, input_ids=input_ids)
    cur = h
    ple = getattr(blk, "ple", None)
    if ple is not None:
        if input_ids is None:
            raise RuntimeError("Qwen4 Layer-1 PLE requires input_ids")
        cur = ple(cur, input_ids)
    attn_in, h_hat_a, _ = blk.attn_hyper_connection.select(cur)
    w_inj_a = blk.attn_hyper_connection.injection_weights(h_hat_a)
    lin_attn = getattr(blk, "linear_attn", None)
    if lin_attn is not None:
        attn_out = _unwrap_tensor(lin_attn(attn_in))
    else:
        attn_out = _unwrap_tensor(blk.self_attn(attn_in))
    return blk.attn_hyper_connection.combine(cur, w_inj_a, attn_out)


def _gemma4_embed_scale(backbone: nn.Module) -> float:
    if hasattr(backbone, "embed_scale"):
        return float(backbone.embed_scale)
    return math.sqrt(float(backbone.embed_tokens.weight.shape[1]))


def _gemma4_compute_per_layer_inputs(
    backbone: nn.Module, ids: torch.Tensor, inputs_embeds: torch.Tensor
) -> torch.Tensor | None:
    if hasattr(backbone, "compute_per_layer_inputs"):
        return backbone.compute_per_layer_inputs(ids, inputs_embeds)
    if hasattr(backbone, "get_per_layer_inputs") and hasattr(backbone, "project_per_layer_inputs"):
        raw_pli = backbone.get_per_layer_inputs(ids)
        return backbone.project_per_layer_inputs(inputs_embeds, raw_pli)
    return None


def _gemma4_moe_attn_residual(blk: nn.Module, h: torch.Tensor) -> torch.Tensor:
    if hasattr(blk, "forward_attention"):
        return blk.forward_attention(h)
    attn_in = blk.input_layernorm(h)
    attn_out = blk.post_attention_layernorm(_unwrap_tensor(blk.self_attn(attn_in)))
    return h + attn_out


def _gemma4_moe_dual_paths(
    blk: nn.Module, post_attn: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    if hasattr(blk, "compute_dual_paths"):
        return blk.compute_dual_paths(post_attn)
    r1 = blk.pre_feedforward_layernorm(post_attn)
    dense_raw = blk.mlp(r1)
    h_1 = blk.post_feedforward_layernorm_1(dense_raw)
    router_out = blk.router(post_attn)
    if len(router_out) >= 4:
        top_k_weights, top_k_index, renorm_probs, full_probs = router_out[:4]
    else:
        top_k_weights, top_k_index = router_out[0], router_out[1]
        renorm_probs, full_probs = top_k_weights, top_k_weights
    r2 = blk.pre_feedforward_layernorm_2(post_attn)
    routed_raw = blk.experts(r2, top_k_index, top_k_weights)
    h_2 = blk.post_feedforward_layernorm_2(routed_raw)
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


def _gemma4_moe_finish(blk: nn.Module, post_attn: torch.Tensor, z_l: torch.Tensor) -> torch.Tensor:
    if hasattr(blk, "finish_from_write"):
        return blk.finish_from_write(post_attn, z_l)
    outer = blk.post_feedforward_layernorm(z_l)
    return (post_attn + outer) * blk.layer_scalar


def _gemma4_dense_attn_residual(
    blk: nn.Module,
    h: torch.Tensor,
    *,
    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    if hasattr(blk, "forward_attention"):
        return blk.forward_attention(h, shared_kv_states=shared_kv_states)
    attn_in = blk.input_layernorm(h)
    try:
        attn_raw = blk.self_attn(attn_in, shared_kv_states=shared_kv_states)
    except TypeError:
        attn_raw = blk.self_attn(attn_in)
    attn_out = blk.post_attention_layernorm(_unwrap_tensor(attn_raw))
    return h + attn_out


def _gemma4_dense_finish(
    blk: nn.Module,
    post_attn: torch.Tensor,
    z_l: torch.Tensor,
    *,
    per_layer_input: torch.Tensor | None = None,
) -> torch.Tensor:
    if hasattr(blk, "finish_from_write"):
        return blk.finish_from_write(post_attn, z_l, per_layer_input=per_layer_input)
    h = post_attn + blk.post_feedforward_layernorm(z_l)
    gate_mod = getattr(blk, "per_layer_input_gate", None)
    if gate_mod is not None and per_layer_input is not None:
        gated = gelu_pytorch_tanh(gate_mod(h)) * per_layer_input
        proj = blk.per_layer_projection(gated)
        h = h + blk.post_per_layer_input_norm(proj)
    return h * blk.layer_scalar


def _gemma4_dense_run_layer(
    blk: nn.Module,
    h: torch.Tensor,
    *,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    post_attn = _gemma4_dense_attn_residual(blk, h, shared_kv_states=shared_kv_states)
    z_l = blk.mlp(blk.pre_feedforward_layernorm(post_attn))
    return _gemma4_dense_finish(blk, post_attn, z_l, per_layer_input=per_layer_input)


def _run_qwen35_layer(blk: nn.Module, h: torch.Tensor) -> torch.Tensor:
    post_attn = _qwen35_attn_residual(blk, h)
    z = blk.mlp(blk.post_attention_layernorm(post_attn))
    return post_attn + z


def _run_qwen4_layer(
    blk: nn.Module, h: torch.Tensor, *, input_ids: torch.Tensor | None = None
) -> torch.Tensor:
    post_attn = _qwen4_attn_and_ple(blk, h, input_ids=input_ids)
    mlp_in, h_hat_m, _ = blk.mlp_hyper_connection.select(post_attn)
    w_inj_m = blk.mlp_hyper_connection.injection_weights(h_hat_m)
    z = blk.mlp(mlp_in)
    return blk.mlp_hyper_connection.combine(post_attn, w_inj_m, z)


def _run_gemma4_moe_layer(blk: nn.Module, h: torch.Tensor) -> torch.Tensor:
    post_attn = _gemma4_moe_attn_residual(blk, h)
    _, _, z_l, _ = _gemma4_moe_dual_paths(blk, post_attn)
    return _gemma4_moe_finish(blk, post_attn, z_l)


class BaseTorchModelAdapter(ModelAdapter):
    """Shared PyTorch ModelAdapter base implementing E3/111 suffix firewall & attestation."""

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec,
        *,
        tokenizer_revision: str = "SYNTHETIC_OR_PINNED",
        evaluator_firewall: EmbargoFirewall | None = None,
        causal_replay_precision: CausalReplayPrecisionConfig | None = None,
    ) -> None:
        self.model = model
        self._spec = spec
        self.tokenizer_revision = tokenizer_revision
        # Fail-closed evaluator-only guard (defaults to CLOSED)
        self.evaluator_firewall: EmbargoFirewall = (
            evaluator_firewall if evaluator_firewall is not None else EmbargoFirewall()
        )
        # §13.4 Addendum A1: ground-truth causal suffix replay defaults to FP32 highest
        self.causal_replay_precision: CausalReplayPrecisionConfig = (
            causal_replay_precision
            if causal_replay_precision is not None
            else DEFAULT_CAUSAL_REPLAY_CONFIG
        )
        self.model.eval()

    @property
    def model_spec(self) -> ModelSpec:
        return self._spec

    @property
    def device(self) -> torch.device:
        for p in self.model.parameters():
            return p.device
        return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        for p in self.model.parameters():
            if p.is_floating_point():
                return p.dtype
        return torch.float32

    @property
    def backbone(self) -> nn.Module:
        if hasattr(self.model, "model"):
            m = self.model.model
            if hasattr(m, "language_model"):
                return m.language_model
            return m
        return self.model

    @property
    def layers(self) -> nn.ModuleList:
        return self.backbone.layers  # type: ignore[return-value]

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def _validate_layer(self, layer: int) -> int:
        if layer < 0 or layer >= self.num_layers:
            raise IndexError(f"layer={layer} out of bounds for num_layers={self.num_layers}")
        return int(layer)

    def _enforce_suffix_embargo(
        self,
        intervention_spec: CanonicalInterventionSpec | None,
        firewall: EmbargoFirewall | None = None,
    ) -> None:
        """Fail-closed guard blocking unspecified, sealed 111 / E3, or confirmation replays."""
        if intervention_spec is None:
            raise SealedTargetLeakageError(
                "replay_suffix requires an explicit CanonicalInterventionSpec; unspecified "
                "writes cannot bypass the closed E3/111 embargo firewall. Use "
                "verify_noop_parity() for clean identity checks."
            )
        fw = firewall if firewall is not None else self.evaluator_firewall
        fw.check_specs([intervention_spec], purpose=InspectionPurpose.OUTCOME_INSPECTION)

    def _verify_noop_claim(
        self,
        intervention_spec: CanonicalInterventionSpec,
        edited_write: np.ndarray,
        clean_write: torch.Tensor,
    ) -> None:
        """Block forged 000/noop labels carrying non-identity donor writes."""
        if not intervention_spec.is_noop:
            return
        clean_np = clean_write.detach().float().cpu().numpy().astype(np.float64)
        ed_np = np.asarray(edited_write, dtype=np.float64)
        tol = 2e-2 if clean_write.dtype == torch.bfloat16 else 1e-4
        max_delta = float(np.max(np.abs(ed_np - clean_np)))
        if max_delta > tol:
            raise SealedTargetLeakageError(
                f"InterventionSpec claims noop/000 but edited_write differs from clean write "
                f"by max_abs={max_delta:.3e} > {tol:.3e}."
            )

    def _build_clean_noop_spec(
        self, *, layer: int, token_position: int
    ) -> CanonicalInterventionSpec:
        return CanonicalInterventionSpec(
            model_revision=self._spec.pinned_revision,
            layer=int(layer),
            token_position=int(token_position),
            donor_id="clean_self",
            recipient_id="clean_self",
            edit_type="write_patch",
            write_components=("000",),
            experiment_tag="noop_parity",
        )

    def _suffix_floating_dtypes(self, layer: int, *, include_prefix: bool) -> set[torch.dtype]:
        """Collect all floating-point parameter dtypes executed during suffix replay."""
        dtypes: set[torch.dtype] = set()
        if include_prefix:
            for p in self.model.parameters():
                if p.is_floating_point():
                    dtypes.add(p.dtype)
            return dtypes
        modules: list[nn.Module] = [self.layers[i] for i in range(layer, self.num_layers)]
        for attr in ("norm", "hyper_connection_mixer"):
            mod = getattr(self.backbone, attr, None)
            if isinstance(mod, nn.Module):
                modules.append(mod)
        lm_head = getattr(self.model, "lm_head", None)
        if isinstance(lm_head, nn.Module):
            modules.append(lm_head)
        for mod in modules:
            for p in mod.parameters():
                if p.is_floating_point():
                    dtypes.add(p.dtype)
        return dtypes

    def _resolve_replay_dtype(
        self,
        layer: int,
        *,
        uses_replay_cache: bool,
        allow_diagnostic_bf16: bool = False,
        config_override: CausalReplayPrecisionConfig | None = None,
    ) -> torch.dtype:
        """Resolve executed replay dtype and enforce Addendum A1 FP32-highest rules fail-closed."""
        cfg = config_override if config_override is not None else self.causal_replay_precision
        dtypes = self._suffix_floating_dtypes(layer, include_prefix=not uses_replay_cache)
        if not dtypes or dtypes == {torch.float32}:
            return torch.float32
        for dt in sorted(dtypes, key=str):
            if dt != torch.float32:
                validate_causal_replay_precision(
                    dt,
                    config=cfg,
                    allow_diagnostic_bf16=allow_diagnostic_bf16,
                    check_live_tpu_excess_precision=False,
                )
        return torch.bfloat16 if torch.bfloat16 in dtypes else next(iter(dtypes))

    def _enter_causal_replay_precision(
        self,
        layer: int,
        *,
        uses_replay_cache: bool,
        allow_diagnostic_bf16: bool = False,
    ) -> tuple[torch.dtype, Any]:
        """Validate executed suffix dtypes and return (replay_dtype, precision_context)."""
        replay_dtype = self._resolve_replay_dtype(
            layer,
            uses_replay_cache=uses_replay_cache,
            allow_diagnostic_bf16=allow_diagnostic_bf16,
        )
        ctx = causal_replay_precision_context(
            replay_dtype,
            config=self.causal_replay_precision,
            allow_diagnostic_bf16=allow_diagnostic_bf16,
        )
        return replay_dtype, ctx

    def verify_noop_parity(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
        atol: float = 1e-4,
        allow_diagnostic_bf16: bool = False,
    ) -> float:
        """Verify §5.2/§16 clean no-op write replay using a narrowly checked 000 spec."""
        captured = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        clean_logits = captured["clean_logits"]
        noop_spec = self._build_clean_noop_spec(layer=layer, token_position=token_position)
        replayed = self.replay_suffix(
            prompt_tokens,
            layer=layer,
            token_position=token_position,
            edited_write=captured["write_z"],
            replay_cache=captured.get("replay_cache"),
            intervention_spec=noop_spec,
            allow_diagnostic_bf16=allow_diagnostic_bf16,
        )
        diff_mask = replayed != clean_logits
        max_diff = (
            float(np.max(np.abs(replayed[diff_mask] - clean_logits[diff_mask])))
            if np.any(diff_mask)
            else 0.0
        )
        if max_diff > atol:
            raise AssertionError(
                f"No-op suffix replay parity failed for {self.model_spec.model_id} L{layer}: "
                f"max_diff={max_diff:.3e} > {atol:.3e}"
            )
        return max_diff

    def _tokens_tensor(self, prompt_tokens: Sequence[int]) -> torch.Tensor:
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        return torch.tensor([list(prompt_tokens)], dtype=torch.long, device=self.device)

    def unembedding_matrix(self, *, include_final_norm_weight: bool = True) -> np.ndarray:
        """Return effective unembedding W_U [vocab_size, d_model] with final norm gain once."""
        lm_head = self.model.lm_head
        w_u = lm_head.weight.detach().float().cpu()  # [V, d]
        if include_final_norm_weight:
            final_norm = getattr(self.backbone, "norm", None)
            if final_norm is not None:
                eff_w, _ = _norm_effective_weight_and_eps(final_norm)
                if eff_w is not None:
                    w_u = w_u * eff_w.cpu().unsqueeze(0)
        return w_u.numpy().astype(np.float64)

    def attest_revision(self) -> dict[str, Any]:
        return {
            "model_id": self._spec.model_id,
            "hf_repo": self._spec.hf_repo,
            "pinned_revision": self._spec.pinned_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "dtype": str(self.dtype),
            "device": str(self.device),
            "num_layers_actual": self.num_layers,
            "hidden_width_actual": int(self.model.lm_head.weight.shape[1]),
            "site_name": self._spec.site.site_name,
            "attn_implementation": "eager",
            "use_cache": False,
            "causal_replay_precision": self.causal_replay_precision.mode,
            "causal_replay_matmul_precision": self.causal_replay_precision.float32_matmul_precision,
            "param_fingerprint_sha256": _param_fingerprint(self.model),
        }

    def native_routing(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        """Default dense routing response (None / structurally unavailable for dense models)."""
        self._validate_layer(layer)
        return {
            "is_moe": False,
            "layer": layer,
            "token_position": _resolve_pos(len(prompt_tokens), token_position),
            "selected_experts": None,
            "routing_weights": None,
            "shared_gate": None,
        }


# ---------------------------------------------------------------------------
# 1. Qwen35DenseAdapter (M1 Qwen3.5-4B, M2 Qwen3.5-27B)
# ---------------------------------------------------------------------------


class Qwen35DenseAdapter(BaseTorchModelAdapter):
    """Adapter for Qwen3.5 Dense checkpoints (M1 4B, M2 27B).

    Write site z_L: dense SiLU-gated MLP output immediately before residual addition.
    Includes native post-norm unembedding readout and <think> suppression for direct-answer mode.
    """

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec | None = None,
        *,
        suppress_thinking: bool = True,
        think_token_ids: Sequence[int] | None = None,
        tokenizer_revision: str = "SYNTHETIC_OR_PINNED",
        evaluator_firewall: EmbargoFirewall | None = None,
        causal_replay_precision: CausalReplayPrecisionConfig | None = None,
    ) -> None:
        resolved_spec = spec or CORE_MODELS["M1"]
        super().__init__(
            model,
            resolved_spec,
            tokenizer_revision=tokenizer_revision,
            evaluator_firewall=evaluator_firewall,
            causal_replay_precision=causal_replay_precision,
        )
        self.suppress_thinking = bool(suppress_thinking)
        if think_token_ids is not None:
            self.think_token_ids: tuple[int, ...] = tuple(int(t) for t in think_token_ids)
        else:
            cfg = getattr(model, "config", None)
            t_id = getattr(cfg, "think_token_id", None)
            self.think_token_ids = (int(t_id),) if t_id is not None else ()

    def apply_think_suppression(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask <think> token IDs to -inf in direct-answer mode when suppress_thinking=True."""
        if not self.suppress_thinking or not self.think_token_ids:
            return logits
        out = logits.clone()
        for tid in self.think_token_ids:
            if 0 <= tid < out.shape[-1]:
                out[..., tid] = float("-inf")
        return out

    def format_direct_answer_prompt(self, prompt: str) -> str:
        """Append empty thinking block (<think>\n\n</think>\n) for Qwen3.5 direct-answer mode."""
        if not self.suppress_thinking:
            return prompt
        if "<think>" in prompt and "</think>" in prompt:
            return prompt
        return f"{prompt}<think>\n\n</think>\n"

    def attest_revision(self) -> dict[str, Any]:
        info = super().attest_revision()
        info["suppress_thinking"] = self.suppress_thinking
        info["think_token_ids"] = list(self.think_token_ids)
        return info

    def apply_native_normalization(
        self,
        write_vector: np.ndarray,
        *,
        layer: int,
        branch: str = "combined",
    ) -> np.ndarray:
        self._validate_layer(layer)
        # Qwen3.5 dense adds z_L directly to residual stream (identity normalization at write site)
        return np.asarray(write_vector, dtype=np.float64).copy()

    @torch.no_grad()
    def capture_site(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, np.ndarray]:
        layer = self._validate_layer(layer)
        ids = self._tokens_tensor(prompt_tokens)
        pos = _resolve_pos(ids.shape[1], token_position)

        h = self.backbone.embed_tokens(ids)
        captured_z: torch.Tensor | None = None
        captured_x: torch.Tensor | None = None
        captured_post_attn: torch.Tensor | None = None
        captured_post_block: torch.Tensor | None = None

        for i, blk in enumerate(self.layers):
            post_attn = _qwen35_attn_residual(blk, h)
            mlp_in = blk.post_attention_layernorm(post_attn)
            z = blk.mlp(mlp_in)
            h = post_attn + z
            if i == layer:
                captured_post_attn = post_attn
                captured_x = mlp_in
                captured_z = z
                captured_post_block = h

        assert captured_z is not None and captured_x is not None
        assert captured_post_attn is not None and captured_post_block is not None

        final_post_norm = self.backbone.norm(h)
        logits_raw = self.model.lm_head(final_post_norm[:, pos, :])[0]
        logits = self.apply_think_suppression(logits_raw)

        return {
            "write_z": captured_z[0, pos].float().cpu().numpy().astype(np.float64),
            "pre_site_x": captured_x[0, pos].float().cpu().numpy().astype(np.float64),
            "post_attn_residual": captured_post_attn[0, pos]
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
            "post_block_residual": captured_post_block[0, pos]
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
            "final_hidden_pre_norm": h[0, pos].float().cpu().numpy().astype(np.float64),
            "final_hidden_post_norm": final_post_norm[0, pos]
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
            "clean_logits_raw": logits_raw.float().cpu().numpy().astype(np.float64),
            "clean_logits": logits.float().cpu().numpy().astype(np.float64),
            "replay_cache": {
                "layer": layer,
                "post_attn_residual": captured_post_attn.detach().clone(),
                "clean_write_z": captured_z.detach().clone(),
            },
        }

    @torch.no_grad()
    def replay_suffix(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int,
        edited_write: np.ndarray,
        replay_cache: dict[str, Any] | None = None,
        intervention_spec: CanonicalInterventionSpec | None = None,
        firewall: EmbargoFirewall | None = None,
        allow_diagnostic_bf16: bool = False,
    ) -> np.ndarray:
        self._enforce_suffix_embargo(intervention_spec, firewall=firewall)
        assert intervention_spec is not None
        layer = self._validate_layer(layer)
        replay_dtype, prec_ctx = self._enter_causal_replay_precision(
            layer,
            uses_replay_cache=replay_cache is not None,
            allow_diagnostic_bf16=allow_diagnostic_bf16,
        )
        with prec_ctx:
            ids = self._tokens_tensor(prompt_tokens)
            pos = _resolve_pos(ids.shape[1], token_position)

            if replay_cache is not None:
                if "post_attn_residual" not in replay_cache or "clean_write_z" not in replay_cache:
                    raise ValueError(
                        "Qwen3.5 replay_cache must include post_attn_residual and clean_write_z"
                    )
                post_attn = replay_cache["post_attn_residual"].to(
                    device=self.device, dtype=replay_dtype
                )
                z = replay_cache["clean_write_z"].to(device=self.device, dtype=replay_dtype)
            else:
                h = self.backbone.embed_tokens(ids)
                for i in range(layer):
                    h = _run_qwen35_layer(self.layers[i], h)
                blk = self.layers[layer]
                post_attn = _qwen35_attn_residual(blk, h)
                z = blk.mlp(blk.post_attention_layernorm(post_attn))

            self._verify_noop_claim(intervention_spec, edited_write, z[0, pos])
            z_edit = z.clone()
            z_edit[0, pos] = torch.as_tensor(edited_write, dtype=z.dtype, device=z.device)
            h = post_attn + z_edit

            for i in range(layer + 1, self.num_layers):
                h = _run_qwen35_layer(self.layers[i], h)

            final_post_norm = self.backbone.norm(h)
            logits = self.apply_think_suppression(self.model.lm_head(final_post_norm[:, pos, :])[0])
            return logits.float().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def extract_neuron_internals(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        """Extract exact §9.1 dense MLP neuron activations, gate pre-acts, and down_proj."""
        cap = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        mlp = self.layers[layer].mlp
        x_t = torch.as_tensor(cap["pre_site_x"], dtype=self.dtype, device=self.device)
        out, gated_act, gate_pre = _mlp_forward_with_internals(mlp, x_t, default_activation="silu")
        ga_np = gated_act.float().cpu().numpy().astype(np.float64)
        return {
            "write_z": cap["write_z"],
            "gated_activations": ga_np,
            "routing_weights": None,
            "effective_activations": ga_np,
            "gate_pre_activations": gate_pre.float().cpu().numpy().astype(np.float64),
            "down_proj": mlp.down_proj.weight.detach().float().cpu().numpy().astype(np.float64),
            "path_labels": tuple(["dense"] * gated_act.numel()),
            "neuron_ids": tuple(f"L{layer}:dense:{j}" for j in range(gated_act.numel())),
            "recomputed_write": out.float().cpu().numpy().astype(np.float64),
            "source_dtype": str(self.dtype).replace("torch.", ""),
            "realized_branch_scales": {"dense": 1.0},
        }


# ---------------------------------------------------------------------------
# 2. Qwen35MoEAdapter (M3 Qwen3.5-35B-A3B)
# ---------------------------------------------------------------------------


class Qwen35MoEAdapter(Qwen35DenseAdapter):
    """Adapter for Qwen3.5 MoE (M3 35B-A3B).

    Write site z_L: combined routed experts (top-k) + sigmoid-gated shared expert.
    Supports union-of-experts local evaluation and chunked ParallelExperts fallback on empty bins.
    """

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec | None = None,
        *,
        suppress_thinking: bool = True,
        think_token_ids: Sequence[int] | None = None,
        tokenizer_revision: str = "SYNTHETIC_OR_PINNED",
        evaluator_firewall: EmbargoFirewall | None = None,
        causal_replay_precision: CausalReplayPrecisionConfig | None = None,
    ) -> None:
        super().__init__(
            model,
            spec or CORE_MODELS["M3"],
            suppress_thinking=suppress_thinking,
            think_token_ids=think_token_ids,
            tokenizer_revision=tokenizer_revision,
            evaluator_firewall=evaluator_firewall,
            causal_replay_precision=causal_replay_precision,
        )

    @torch.no_grad()
    def native_routing(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        layer = self._validate_layer(layer)
        cap = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        x_t = torch.as_tensor(cap["pre_site_x"], dtype=self.dtype, device=self.device).view(
            1, 1, -1
        )
        moe = self.layers[layer].mlp
        top_k_w, top_k_idx, probs = moe.route(x_t)
        shared_gate = float(torch.sigmoid(moe.shared_expert_gate(x_t)).item())
        indices = [int(i) for i in top_k_idx[0, 0].tolist()]
        weights = {int(i): float(w) for i, w in zip(indices, top_k_w[0, 0].tolist(), strict=True)}
        return {
            "is_moe": True,
            "layer": layer,
            "token_position": _resolve_pos(len(prompt_tokens), token_position),
            "selected_experts": tuple(indices),
            "routing_weights": weights,
            "shared_gate": shared_gate,
            "router_probs": probs[0, 0].float().cpu().numpy().astype(np.float64),
            "execution_backend": getattr(moe.experts, "last_execution_backend", "unknown"),
        }

    @torch.no_grad()
    def evaluate_union_experts(
        self,
        pre_site_x: np.ndarray,
        expert_ids: Sequence[int],
        *,
        layer: int,
    ) -> dict[int, dict[str, np.ndarray]]:
        """Evaluate every expert in expert_ids (including inactive ones) at clean input x."""
        layer = self._validate_layer(layer)
        moe = self.layers[layer].mlp
        x_t = torch.as_tensor(pre_site_x, dtype=self.dtype, device=self.device).reshape(-1)
        results: dict[int, dict[str, np.ndarray]] = {}
        for eid in sorted({int(e) for e in expert_ids}):
            out, gated_act, gate_pre, down_w = moe.experts.evaluate_single_expert(x_t, eid)
            results[eid] = {
                "output": out.float().cpu().numpy().astype(np.float64),
                "gated_activations": gated_act.float().cpu().numpy().astype(np.float64),
                "gate_pre_activations": gate_pre.float().cpu().numpy().astype(np.float64),
                "down_proj": down_w.detach().float().cpu().numpy().astype(np.float64),
            }
        return results

    @torch.no_grad()
    def evaluate_shared_path(
        self,
        pre_site_x: np.ndarray,
        *,
        layer: int,
    ) -> dict[str, Any]:
        """Evaluate gated shared expert path at clean input x."""
        layer = self._validate_layer(layer)
        moe = self.layers[layer].mlp
        x_t = torch.as_tensor(pre_site_x, dtype=self.dtype, device=self.device).reshape(-1)
        gate_scalar = float(torch.sigmoid(moe.shared_expert_gate(x_t)).item())
        raw_out, gated_act, gate_pre = _mlp_forward_with_internals(
            moe.shared_expert, x_t, default_activation="silu"
        )
        return {
            "output": (gate_scalar * raw_out).float().cpu().numpy().astype(np.float64),
            "raw_output": raw_out.float().cpu().numpy().astype(np.float64),
            "shared_gate": gate_scalar,
            "gated_activations": gated_act.float().cpu().numpy().astype(np.float64),
            "gate_pre_activations": gate_pre.float().cpu().numpy().astype(np.float64),
            "down_proj": moe.shared_expert.down_proj.weight.detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
        }

    @torch.no_grad()
    def extract_neuron_internals(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        """Extract exact §9.1 combined routed + gated shared neuron contributions for M3."""
        cap = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        routing = self.native_routing(prompt_tokens, layer=layer, token_position=token_position)
        x = cap["pre_site_x"]
        selected = routing["selected_experts"]
        r_weights = routing["routing_weights"]

        exp_evals = self.evaluate_union_experts(x, selected, layer=layer)
        shared_eval = self.evaluate_shared_path(x, layer=layer)

        raw_acts: list[np.ndarray] = []
        r_weight_vec: list[np.ndarray] = []
        eff_acts: list[np.ndarray] = []
        gate_pres: list[np.ndarray] = []
        down_cols: list[np.ndarray] = []
        paths: list[str] = []
        nids: list[str] = []

        for eid in selected:
            w_e = float(r_weights[eid])
            ev = exp_evals[eid]
            ga = ev["gated_activations"]
            raw_acts.append(ga)
            r_weight_vec.append(np.full(ga.shape[0], w_e, dtype=np.float64))
            eff_acts.append(w_e * ga)
            gate_pres.append(ev["gate_pre_activations"])
            down_cols.append(ev["down_proj"])
            n_u = ga.shape[0]
            paths.extend(["routed"] * n_u)
            nids.extend(f"L{layer}:expert_{eid}:{j}" for j in range(n_u))

        s_gate = float(shared_eval["shared_gate"])
        ga_s = shared_eval["gated_activations"]
        raw_acts.append(ga_s)
        r_weight_vec.append(np.full(ga_s.shape[0], s_gate, dtype=np.float64))
        eff_acts.append(s_gate * ga_s)
        gate_pres.append(shared_eval["gate_pre_activations"])
        down_cols.append(shared_eval["down_proj"])
        n_s = ga_s.shape[0]
        paths.extend(["shared"] * n_s)
        nids.extend(f"L{layer}:shared:{j}" for j in range(n_s))

        return {
            "write_z": cap["write_z"],
            "gated_activations": np.concatenate(raw_acts, axis=0),
            "routing_weights": np.concatenate(r_weight_vec, axis=0),
            "effective_activations": np.concatenate(eff_acts, axis=0),
            "gate_pre_activations": np.concatenate(gate_pres, axis=0),
            "down_proj": np.concatenate(down_cols, axis=1),
            "path_labels": tuple(paths),
            "neuron_ids": tuple(nids),
            "source_dtype": str(self.dtype).replace("torch.", ""),
            "realized_branch_scales": {"shared_gate": s_gate, "routing_weights": dict(r_weights)},
        }


# ---------------------------------------------------------------------------
# 3. Qwen4MoEAdapter (M4 Qwen4-35B-A3B)
# ---------------------------------------------------------------------------


class Qwen4MoEAdapter(BaseTorchModelAdapter):
    """Adapter for Qwen4-35B-A3B (M4): 4-branch HC (H_res=I_4), HostNgrams L1 PLE, no model.norm.

    Write site z_L: combined d_model-wide MoE write BEFORE 4-branch residual injection.
    Hard-enforces torch.autocast disabled (HF #51928) and logs all 4 injection weights separately.
    """

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec | None = None,
        *,
        tokenizer_revision: str = "SYNTHETIC_OR_PINNED",
        evaluator_firewall: EmbargoFirewall | None = None,
        causal_replay_precision: CausalReplayPrecisionConfig | None = None,
    ) -> None:
        super().__init__(
            model,
            spec or CORE_MODELS["M4"],
            tokenizer_revision=tokenizer_revision,
            evaluator_firewall=evaluator_firewall,
            causal_replay_precision=causal_replay_precision,
        )
        if getattr(self.backbone, "norm", None) is not None:
            raise ValueError(
                "Qwen4-35B-A3B must NOT have a separate backbone.norm "
                "(reads hyper_connection_mixer -> lm_head directly)."
            )
        if not hasattr(self.backbone, "hyper_connection_mixer"):
            raise ValueError("Qwen4 backbone must define hyper_connection_mixer.")

    def _check_m4_guards(self) -> None:
        assert_m4_autocast_disabled("M4")

    def host_ngrams_audit(self) -> dict[str, Any]:
        """Inspect Layer-1 PLE HostNgrams residency to confirm 0 bytes on accelerator."""
        ple_layers: list[int] = []
        host_bytes = 0
        all_on_cpu = True
        for i, blk in enumerate(self.layers):
            ple = getattr(blk, "ple", None)
            if ple is None:
                continue
            ple_layers.append(i)
            emb = getattr(ple, "ple_embedding", None)
            if isinstance(emb, HostNgrams):
                inner = emb.inner
                ng = getattr(inner, "ngram_embedding", None)
                if isinstance(ng, MappedEmbedding):
                    host_bytes += ng.host_bytes
                    all_on_cpu = all_on_cpu and all(p.device.type == "cpu" for p in ng.parts)
        return {
            "ple_layer_indices": ple_layers,
            "host_ngram_bytes": host_bytes,
            "all_shards_on_cpu": all_on_cpu,
        }

    def delta_net_gate_types(self) -> tuple[str, ...]:
        """Inspect linear_attention layers to confirm Qwen4 sigmoid output gate awareness."""
        types: set[str] = set()
        for blk in self.layers:
            la = getattr(blk, "linear_attn", None)
            if la is not None:
                types.add(str(getattr(la, "output_gate_type", "unknown")))
        return tuple(sorted(types))

    def attest_revision(self) -> dict[str, Any]:
        info = super().attest_revision()
        info["has_separate_final_norm"] = False
        info["readout_chain"] = "hyper_connection_mixer(H_L) -> lm_head"
        info["linear_attn_output_gate_types"] = list(self.delta_net_gate_types())
        info["host_ngrams_ple"] = self.host_ngrams_audit()
        info["autocast_hard_off_enforced"] = True
        return info

    def unembedding_matrix(self, *, include_final_norm_weight: bool = True) -> np.ndarray:
        # Qwen4 has NO separate model.norm; hc_norm lives inside hyper_connection_mixer.
        return self.model.lm_head.weight.detach().float().cpu().numpy().astype(np.float64)

    def apply_native_normalization(
        self,
        write_vector: np.ndarray,
        *,
        layer: int,
        branch: str = "combined",
    ) -> np.ndarray:
        self._validate_layer(layer)
        return np.asarray(write_vector, dtype=np.float64).copy()

    @torch.no_grad()
    def capture_site(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, np.ndarray]:
        self._check_m4_guards()
        layer = self._validate_layer(layer)
        ids = self._tokens_tensor(prompt_tokens)
        pos = _resolve_pos(ids.shape[1], token_position)

        hc_count = int(self.backbone.hyper_connection_mixer.hc_count)
        emb = self.backbone.embed_tokens(ids)
        h = emb.repeat(1, 1, hc_count)
        expected_dtype = h.dtype

        captured_z: torch.Tensor | None = None
        captured_x: torch.Tensor | None = None
        captured_pre_inj_h: torch.Tensor | None = None
        captured_w_inj: torch.Tensor | None = None
        captured_post_block_h: torch.Tensor | None = None
        penultimate_h: torch.Tensor | None = None

        for i, blk in enumerate(self.layers):
            post_attn = _qwen4_attn_and_ple(blk, h, input_ids=ids)
            if getattr(blk, "ple", None) is not None and expected_dtype == torch.bfloat16:
                assert_m4_post_ple_dtype(post_attn, expected_dtype=torch.bfloat16)
            mlp_in, h_hat_m, _ = blk.mlp_hyper_connection.select(post_attn)
            w_inj_m = blk.mlp_hyper_connection.injection_weights(h_hat_m)
            z = blk.mlp(mlp_in)
            h = blk.mlp_hyper_connection.combine(post_attn, w_inj_m, z)
            if i == layer:
                captured_z = z
                captured_x = mlp_in
                captured_pre_inj_h = post_attn
                captured_w_inj = w_inj_m
                captured_post_block_h = h
            if i == self.num_layers - 2:
                penultimate_h = h

        assert captured_z is not None and captured_x is not None
        assert captured_pre_inj_h is not None and captured_w_inj is not None
        assert captured_post_block_h is not None

        final_mixed = self.backbone.hyper_connection_mixer(h)
        assert isinstance(final_mixed, torch.Tensor)
        logits = self.model.lm_head(final_mixed[:, pos, :])[0]

        w_inj_np = captured_w_inj[0, pos].float().cpu().numpy().astype(np.float64)
        out: dict[str, Any] = {
            "write_z": captured_z[0, pos].float().cpu().numpy().astype(np.float64),
            "pre_site_x": captured_x[0, pos].float().cpu().numpy().astype(np.float64),
            "pre_injection_4stream_residual": captured_pre_inj_h[0, pos]
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
            "post_block_residual": captured_post_block_h[0, pos]
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
            "injection_weights": w_inj_np,
            "final_hidden_mixed": final_mixed[0, pos].float().cpu().numpy().astype(np.float64),
            "clean_logits": logits.float().cpu().numpy().astype(np.float64),
            "replay_cache": {
                "layer": layer,
                "residual": captured_pre_inj_h.detach().clone(),
                "injection_weights": captured_w_inj.detach().clone(),
                "clean_write_z": captured_z.detach().clone(),
            },
        }
        # Preserve and log all 4 branch injection weights separately (§5.2)
        for b in range(len(w_inj_np)):
            out[f"injection_weight_branch_{b}"] = np.array(w_inj_np[b], dtype=np.float64)
        if penultimate_h is not None:
            penult_mixed = self.backbone.hyper_connection_mixer(penultimate_h)
            assert isinstance(penult_mixed, torch.Tensor)
            out["penultimate_hidden_mixed"] = (
                penult_mixed[0, pos].float().cpu().numpy().astype(np.float64)
            )
        return out

    @torch.no_grad()
    def native_routing(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        self._check_m4_guards()
        layer = self._validate_layer(layer)
        cap = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        x_t = torch.as_tensor(cap["pre_site_x"], dtype=self.dtype, device=self.device).view(
            1, 1, -1
        )
        moe = self.layers[layer].mlp
        top_k_w, top_k_idx, probs = moe.route(x_t)
        shared_gate = float(torch.sigmoid(moe.shared_expert_gate(x_t)).item())
        indices = [int(i) for i in top_k_idx[0, 0].tolist()]
        weights = {int(i): float(w) for i, w in zip(indices, top_k_w[0, 0].tolist(), strict=True)}
        return {
            "is_moe": True,
            "layer": layer,
            "token_position": _resolve_pos(len(prompt_tokens), token_position),
            "selected_experts": tuple(indices),
            "routing_weights": weights,
            "shared_gate": shared_gate,
            "injection_weights": [float(v) for v in cap["injection_weights"]],
            "router_probs": probs[0, 0].float().cpu().numpy().astype(np.float64),
            "execution_backend": getattr(moe.experts, "last_execution_backend", "unknown"),
        }

    @torch.no_grad()
    def evaluate_union_experts(
        self,
        pre_site_x: np.ndarray,
        expert_ids: Sequence[int],
        *,
        layer: int,
    ) -> dict[int, dict[str, np.ndarray]]:
        layer = self._validate_layer(layer)
        moe = self.layers[layer].mlp
        x_t = torch.as_tensor(pre_site_x, dtype=self.dtype, device=self.device).reshape(-1)
        results: dict[int, dict[str, np.ndarray]] = {}
        for eid in sorted({int(e) for e in expert_ids}):
            out, gated_act, gate_pre, down_w = moe.experts.evaluate_single_expert(x_t, eid)
            results[eid] = {
                "output": out.float().cpu().numpy().astype(np.float64),
                "gated_activations": gated_act.float().cpu().numpy().astype(np.float64),
                "gate_pre_activations": gate_pre.float().cpu().numpy().astype(np.float64),
                "down_proj": down_w.detach().float().cpu().numpy().astype(np.float64),
            }
        return results

    @torch.no_grad()
    def evaluate_shared_path(
        self,
        pre_site_x: np.ndarray,
        *,
        layer: int,
    ) -> dict[str, Any]:
        layer = self._validate_layer(layer)
        moe = self.layers[layer].mlp
        x_t = torch.as_tensor(pre_site_x, dtype=self.dtype, device=self.device).reshape(-1)
        gate_scalar = float(torch.sigmoid(moe.shared_expert_gate(x_t)).item())
        raw_out, gated_act, gate_pre = _mlp_forward_with_internals(
            moe.shared_expert, x_t, default_activation="silu"
        )
        return {
            "output": (gate_scalar * raw_out).float().cpu().numpy().astype(np.float64),
            "raw_output": raw_out.float().cpu().numpy().astype(np.float64),
            "shared_gate": gate_scalar,
            "gated_activations": gated_act.float().cpu().numpy().astype(np.float64),
            "gate_pre_activations": gate_pre.float().cpu().numpy().astype(np.float64),
            "down_proj": moe.shared_expert.down_proj.weight.detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
        }

    @torch.no_grad()
    def replay_suffix(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int,
        edited_write: np.ndarray,
        replay_cache: dict[str, Any] | None = None,
        intervention_spec: CanonicalInterventionSpec | None = None,
        firewall: EmbargoFirewall | None = None,
        allow_diagnostic_bf16: bool = False,
    ) -> np.ndarray:
        self._check_m4_guards()
        self._enforce_suffix_embargo(intervention_spec, firewall=firewall)
        assert intervention_spec is not None
        layer = self._validate_layer(layer)
        replay_dtype, prec_ctx = self._enter_causal_replay_precision(
            layer,
            uses_replay_cache=replay_cache is not None,
            allow_diagnostic_bf16=allow_diagnostic_bf16,
        )
        with prec_ctx:
            ids = self._tokens_tensor(prompt_tokens)
            pos = _resolve_pos(ids.shape[1], token_position)
            expected_dtype = replay_dtype
            blk = self.layers[layer]

            if replay_cache is not None:
                if "residual" not in replay_cache or "injection_weights" not in replay_cache:
                    raise ValueError(
                        "Qwen4 M4 replay_cache must include 4-stream residual and injection_weights"
                    )
                post_attn = replay_cache["residual"].to(device=self.device, dtype=replay_dtype)
                w_inj_m = replay_cache["injection_weights"].to(
                    device=self.device, dtype=replay_dtype
                )
                if "clean_write_z" in replay_cache:
                    z = replay_cache["clean_write_z"].to(device=self.device, dtype=replay_dtype)
                else:
                    mlp_in, _, _ = blk.mlp_hyper_connection.select(post_attn)
                    z = blk.mlp(mlp_in)
            else:
                hc_count = int(self.backbone.hyper_connection_mixer.hc_count)
                h = self.backbone.embed_tokens(ids).repeat(1, 1, hc_count)
                expected_dtype = h.dtype
                for i in range(layer):
                    h = _run_qwen4_layer(self.layers[i], h, input_ids=ids)
                    if (
                        getattr(self.layers[i], "ple", None) is not None
                        and expected_dtype == torch.bfloat16
                    ):
                        assert_m4_post_ple_dtype(h, expected_dtype=torch.bfloat16)
                post_attn = _qwen4_attn_and_ple(blk, h, input_ids=ids)
                mlp_in, h_hat_m, _ = blk.mlp_hyper_connection.select(post_attn)
                w_inj_m = blk.mlp_hyper_connection.injection_weights(h_hat_m)
                z = blk.mlp(mlp_in)

            self._verify_noop_claim(intervention_spec, edited_write, z[0, pos])
            z_edit = z.clone()
            z_edit[0, pos] = torch.as_tensor(edited_write, dtype=z.dtype, device=z.device)
            h = blk.mlp_hyper_connection.combine(post_attn, w_inj_m, z_edit)

            for i in range(layer + 1, self.num_layers):
                h = _run_qwen4_layer(self.layers[i], h, input_ids=ids)
                if (
                    getattr(self.layers[i], "ple", None) is not None
                    and expected_dtype == torch.bfloat16
                ):
                    assert_m4_post_ple_dtype(h, expected_dtype=torch.bfloat16)

            final_mixed = self.backbone.hyper_connection_mixer(h)
            assert isinstance(final_mixed, torch.Tensor)
            logits = self.model.lm_head(final_mixed[:, pos, :])[0]
            return logits.float().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def extract_neuron_internals(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        """Extract exact §9.1 combined 2048-d MoE neuron decomposition + 4 injection weights."""
        cap = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        routing = self.native_routing(prompt_tokens, layer=layer, token_position=token_position)
        x = cap["pre_site_x"]
        selected = routing["selected_experts"]
        r_weights = routing["routing_weights"]

        exp_evals = self.evaluate_union_experts(x, selected, layer=layer)
        shared_eval = self.evaluate_shared_path(x, layer=layer)

        raw_acts: list[np.ndarray] = []
        r_weight_vec: list[np.ndarray] = []
        eff_acts: list[np.ndarray] = []
        gate_pres: list[np.ndarray] = []
        down_cols: list[np.ndarray] = []
        paths: list[str] = []
        nids: list[str] = []

        for eid in selected:
            w_e = float(r_weights[eid])
            ev = exp_evals[eid]
            ga = ev["gated_activations"]
            raw_acts.append(ga)
            r_weight_vec.append(np.full(ga.shape[0], w_e, dtype=np.float64))
            eff_acts.append(w_e * ga)
            gate_pres.append(ev["gate_pre_activations"])
            down_cols.append(ev["down_proj"])
            n_u = ga.shape[0]
            paths.extend(["routed"] * n_u)
            nids.extend(f"L{layer}:expert_{eid}:{j}" for j in range(n_u))

        s_gate = float(shared_eval["shared_gate"])
        ga_s = shared_eval["gated_activations"]
        raw_acts.append(ga_s)
        r_weight_vec.append(np.full(ga_s.shape[0], s_gate, dtype=np.float64))
        eff_acts.append(s_gate * ga_s)
        gate_pres.append(shared_eval["gate_pre_activations"])
        down_cols.append(shared_eval["down_proj"])
        n_s = ga_s.shape[0]
        paths.extend(["shared"] * n_s)
        nids.extend(f"L{layer}:shared:{j}" for j in range(n_s))

        return {
            "write_z": cap["write_z"],
            "gated_activations": np.concatenate(raw_acts, axis=0),
            "routing_weights": np.concatenate(r_weight_vec, axis=0),
            "effective_activations": np.concatenate(eff_acts, axis=0),
            "gate_pre_activations": np.concatenate(gate_pres, axis=0),
            "down_proj": np.concatenate(down_cols, axis=1),
            "path_labels": tuple(paths),
            "neuron_ids": tuple(nids),
            "source_dtype": str(self.dtype).replace("torch.", ""),
            "realized_branch_scales": {
                "shared_gate": s_gate,
                "routing_weights": dict(r_weights),
                "injection_weights": [float(v) for v in cap["injection_weights"]],
            },
        }


# ---------------------------------------------------------------------------
# 4. Gemma4MoEAdapter (M7 Gemma 4 26B-A4B-it)
# ---------------------------------------------------------------------------


class Gemma4MoEAdapter(BaseTorchModelAdapter):
    """Adapter for Gemma 4 26B-A4B-it (M7) exact dual-path MoE + outer norm + layer_scalar.

    Write site z_L = h_1 + h_2 where:
      - h_1 = post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(r)))
      - h_2 = post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(r), router(r)))
    Followed downstream by outer post_feedforward_layernorm(z_L) and *= layer_scalar.
    Recomputes both inner norms and outer norm for every hybrid, and logs outer-RMS coupling!
    """

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec | None = None,
        *,
        tokenizer_revision: str = "SYNTHETIC_OR_PINNED",
        evaluator_firewall: EmbargoFirewall | None = None,
        causal_replay_precision: CausalReplayPrecisionConfig | None = None,
    ) -> None:
        super().__init__(
            model,
            spec or CORE_MODELS["M7"],
            tokenizer_revision=tokenizer_revision,
            evaluator_firewall=evaluator_firewall,
            causal_replay_precision=causal_replay_precision,
        )
        self.softcap: float | None = getattr(
            getattr(model, "config", None), "final_logit_softcapping", self._spec.site.logit_softcap
        )

    def attest_revision(self) -> dict[str, Any]:
        info = super().attest_revision()
        full_layers = [
            i
            for i, blk in enumerate(self.layers)
            if getattr(blk, "layer_type", "") == "full_attention"
        ]
        k_eq_v_verified = all(
            getattr(self.layers[i].self_attn, "v_proj", None) is None
            and bool(getattr(self.layers[i].self_attn, "attention_k_eq_v", False))
            for i in full_layers
        )
        scaling_ok = all(
            float(getattr(blk.self_attn, "scaling", 0.0)) == 1.0 for blk in self.layers
        )
        info["final_logit_softcapping"] = self.softcap
        info["full_attention_layers"] = full_layers
        info["attention_k_eq_v_verified"] = k_eq_v_verified
        info["attention_scaling_1_verified"] = scaling_ok
        info["layer_scalars"] = [float(blk.layer_scalar.detach().item()) for blk in self.layers]
        return info

    @torch.no_grad()
    def apply_native_normalization(
        self,
        write_vector: np.ndarray,
        *,
        layer: int,
        branch: str = "combined",
    ) -> np.ndarray:
        """Apply M7 branch-specific inner or outer Gemma4RMSNorm (+ optional layer_scalar)."""
        layer = self._validate_layer(layer)
        blk = self.layers[layer]
        t = torch.as_tensor(write_vector, dtype=self.dtype, device=self.device)
        if branch in {"dense", "shared", "post_1"}:
            out = blk.post_feedforward_layernorm_1(t)
        elif branch in {"routed", "post_2"}:
            out = blk.post_feedforward_layernorm_2(t)
        elif branch in {"combined", "outer"}:
            out = blk.post_feedforward_layernorm(t)
        elif branch == "outer_scaled":
            out = blk.post_feedforward_layernorm(t) * blk.layer_scalar
        else:
            raise ValueError(
                f"Unsupported M7 normalization branch={branch!r}; expected one of "
                "'dense'/'shared'/'post_1', 'routed'/'post_2', 'combined'/'outer', 'outer_scaled'."
            )
        return out.float().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def outer_rms_coupling_diagnostics(
        self,
        writes_by_cell: dict[str, np.ndarray],
        *,
        layer: int,
    ) -> dict[str, Any]:
        """Quantify M7 outer post_feedforward_layernorm(h_1 + h_2) cross-path RMS coupling.

        Compares exact recomputed outer norm * layer_scalar across the 8-cell factorial cube
        against the frozen-recipient-RMS linear approximation.
        """
        layer = self._validate_layer(layer)
        blk = self.layers[layer]
        z0 = torch.as_tensor(writes_by_cell["000"], dtype=self.dtype, device=self.device)
        frozen_diag = (
            _rms_linear_diagonal_scale(z0, blk.post_feedforward_layernorm)
            * blk.layer_scalar.detach().float()
        )
        frozen_diag_np = frozen_diag.cpu().numpy().astype(np.float64)

        recomputed: dict[str, np.ndarray] = {}
        linear_approx: dict[str, np.ndarray] = {}
        rms_diff_by_cell: dict[str, float] = {}
        for code, z_vec in writes_by_cell.items():
            rec = self.apply_native_normalization(z_vec, layer=layer, branch="outer_scaled")
            lin = frozen_diag_np * np.asarray(z_vec, dtype=np.float64)
            recomputed[code] = rec
            linear_approx[code] = lin
            rms_diff_by_cell[code] = float(np.linalg.norm(rec - lin))

        def _norm_if_present(terms: list[tuple[float, str]]) -> float | None:
            if not all(k in recomputed for _, k in terms):
                return None
            acc = sum(coef * recomputed[k] for coef, k in terms)
            return float(np.linalg.norm(acc))

        return {
            "layer": layer,
            "layer_scalar": float(blk.layer_scalar.detach().item()),
            "outer_recomputed_by_cell": recomputed,
            "outer_frozen_linear_by_cell": linear_approx,
            "frozen_vs_recomputed_l2_by_cell": rms_diff_by_cell,
            "outer_gs_face_coupling_norm": _norm_if_present(
                [(1.0, "101"), (-1.0, "100"), (-1.0, "001"), (1.0, "000")]
            ),
            "outer_es_face_coupling_norm": _norm_if_present(
                [(1.0, "011"), (-1.0, "010"), (-1.0, "001"), (1.0, "000")]
            ),
            "outer_third_diff_coupling_norm": _norm_if_present(
                [
                    (1.0, "111"),
                    (-1.0, "110"),
                    (-1.0, "101"),
                    (-1.0, "011"),
                    (1.0, "100"),
                    (1.0, "010"),
                    (1.0, "001"),
                    (-1.0, "000"),
                ]
            ),
        }

    @torch.no_grad()
    def capture_site(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, np.ndarray]:
        layer = self._validate_layer(layer)
        ids = self._tokens_tensor(prompt_tokens)
        pos = _resolve_pos(ids.shape[1], token_position)

        h = self.backbone.embed_tokens(ids) * _gemma4_embed_scale(self.backbone)
        cap_store: dict[str, torch.Tensor] = {}

        for i, blk in enumerate(self.layers):
            post_attn = _gemma4_moe_attn_residual(blk, h)
            h_1, h_2, z_l, diag = _gemma4_moe_dual_paths(blk, post_attn)
            h = _gemma4_moe_finish(blk, post_attn, z_l)
            if i == layer:
                cap_store = {
                    "write_z": z_l,
                    "h_1_dense": h_1,
                    "h_2_routed": h_2,
                    "pre_site_x": post_attn,
                    "pre_dense_x": diag["r1"],
                    "pre_routed_x": diag["r2"],
                    "dense_raw": diag["dense_raw"],
                    "routed_raw": diag["routed_raw"],
                    "post_outer_norm": blk.post_feedforward_layernorm(z_l),
                    "post_block_residual": h,
                }

        final_post_norm = self.backbone.norm(h)
        logits_pre_cap = self.model.lm_head(final_post_norm[:, pos, :])[0]
        logits = apply_logit_softcap(logits_pre_cap, self.softcap)

        out: dict[str, Any] = {
            k: v[0, pos].float().cpu().numpy().astype(np.float64) for k, v in cap_store.items()
        }
        out["layer_scalar"] = np.array(
            float(self.layers[layer].layer_scalar.detach().item()), dtype=np.float64
        )
        out["final_hidden_pre_norm"] = h[0, pos].float().cpu().numpy().astype(np.float64)
        out["final_hidden_post_norm"] = (
            final_post_norm[0, pos].float().cpu().numpy().astype(np.float64)
        )
        out["clean_logits_pre_softcap"] = logits_pre_cap.float().cpu().numpy().astype(np.float64)
        out["clean_logits"] = logits.float().cpu().numpy().astype(np.float64)
        out["replay_cache"] = {
            "layer": layer,
            "post_attn_residual": cap_store["pre_site_x"].detach().clone(),
            "clean_write_z": cap_store["write_z"].detach().clone(),
        }
        return out

    @torch.no_grad()
    def native_routing(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        layer = self._validate_layer(layer)
        cap = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        blk = self.layers[layer]
        r_t = torch.as_tensor(cap["pre_site_x"], dtype=self.dtype, device=self.device).view(
            1, 1, -1
        )
        top_k_w, top_k_idx, renorm_probs, full_probs = blk.router(r_t)
        indices = [int(i) for i in top_k_idx[0, 0].tolist()]
        weights = {int(i): float(w) for i, w in zip(indices, top_k_w[0, 0].tolist(), strict=True)}
        per_exp_scales = {
            int(i): float(blk.router.per_expert_scale[i].detach().item()) for i in indices
        }
        return {
            "is_moe": True,
            "layer": layer,
            "token_position": _resolve_pos(len(prompt_tokens), token_position),
            "selected_experts": tuple(indices),
            "routing_weights": weights,
            "renorm_probs": {
                int(i): float(p) for i, p in zip(indices, renorm_probs[0, 0].tolist(), strict=True)
            },
            "per_expert_scales": per_exp_scales,
            "shared_gate": 1.0,
            "layer_scalar": float(blk.layer_scalar.detach().item()),
            "router_probs": full_probs[0, 0].float().cpu().numpy().astype(np.float64),
            "execution_backend": getattr(blk.experts, "last_execution_backend", "unknown"),
        }

    @torch.no_grad()
    def evaluate_union_experts(
        self,
        pre_routed_x: np.ndarray,
        expert_ids: Sequence[int],
        *,
        layer: int,
    ) -> dict[int, dict[str, np.ndarray]]:
        """Evaluate union of M7 routed experts on pre_feedforward_layernorm_2(residual)."""
        layer = self._validate_layer(layer)
        blk = self.layers[layer]
        x_t = torch.as_tensor(pre_routed_x, dtype=self.dtype, device=self.device).reshape(-1)
        results: dict[int, dict[str, np.ndarray]] = {}
        for eid in sorted({int(e) for e in expert_ids}):
            out, gated_act, gate_pre, down_w = blk.experts.evaluate_single_expert(x_t, eid)
            results[eid] = {
                "output": out.float().cpu().numpy().astype(np.float64),
                "gated_activations": gated_act.float().cpu().numpy().astype(np.float64),
                "gate_pre_activations": gate_pre.float().cpu().numpy().astype(np.float64),
                "down_proj": down_w.detach().float().cpu().numpy().astype(np.float64),
            }
        return results

    @torch.no_grad()
    def evaluate_shared_path(
        self,
        pre_dense_x: np.ndarray,
        *,
        layer: int,
    ) -> dict[str, Any]:
        """Evaluate M7 parallel dense path on pre_feedforward_layernorm(residual)."""
        layer = self._validate_layer(layer)
        blk = self.layers[layer]
        x_t = torch.as_tensor(pre_dense_x, dtype=self.dtype, device=self.device).reshape(-1)
        raw_out, gated_act, gate_pre = _mlp_forward_with_internals(
            blk.mlp, x_t, default_activation="gelu_pytorch_tanh"
        )
        normed_h1 = blk.post_feedforward_layernorm_1(raw_out)
        diag_scale_1 = _rms_linear_diagonal_scale(raw_out, blk.post_feedforward_layernorm_1)
        return {
            "output": normed_h1.float().cpu().numpy().astype(np.float64),
            "raw_output": raw_out.float().cpu().numpy().astype(np.float64),
            "inner_norm_diag_scale": diag_scale_1.cpu().numpy().astype(np.float64),
            "shared_gate": 1.0,
            "gated_activations": gated_act.float().cpu().numpy().astype(np.float64),
            "gate_pre_activations": gate_pre.float().cpu().numpy().astype(np.float64),
            "down_proj": blk.mlp.down_proj.weight.detach().float().cpu().numpy().astype(np.float64),
        }

    @torch.no_grad()
    def replay_suffix(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int,
        edited_write: np.ndarray,
        replay_cache: dict[str, Any] | None = None,
        intervention_spec: CanonicalInterventionSpec | None = None,
        firewall: EmbargoFirewall | None = None,
        allow_diagnostic_bf16: bool = False,
    ) -> np.ndarray:
        """Replay from edited z_L = h_1 + h_2 through outer FFN norm and layer_scalar."""
        self._enforce_suffix_embargo(intervention_spec, firewall=firewall)
        assert intervention_spec is not None
        layer = self._validate_layer(layer)
        replay_dtype, prec_ctx = self._enter_causal_replay_precision(
            layer,
            uses_replay_cache=replay_cache is not None,
            allow_diagnostic_bf16=allow_diagnostic_bf16,
        )
        with prec_ctx:
            ids = self._tokens_tensor(prompt_tokens)
            pos = _resolve_pos(ids.shape[1], token_position)
            blk = self.layers[layer]

            if replay_cache is not None:
                if "post_attn_residual" not in replay_cache or "clean_write_z" not in replay_cache:
                    raise ValueError(
                        "Gemma 4 M7 replay_cache must include post_attn_residual and clean_write_z"
                    )
                post_attn = replay_cache["post_attn_residual"].to(
                    device=self.device, dtype=replay_dtype
                )
                z_l = replay_cache["clean_write_z"].to(device=self.device, dtype=replay_dtype)
            else:
                h = self.backbone.embed_tokens(ids) * _gemma4_embed_scale(self.backbone)
                for i in range(layer):
                    h = _run_gemma4_moe_layer(self.layers[i], h)
                post_attn = _gemma4_moe_attn_residual(blk, h)
                _, _, z_l, _ = _gemma4_moe_dual_paths(blk, post_attn)

            self._verify_noop_claim(intervention_spec, edited_write, z_l[0, pos])
            z_edit = z_l.clone()
            z_edit[0, pos] = torch.as_tensor(edited_write, dtype=z_l.dtype, device=z_l.device)
            h = _gemma4_moe_finish(blk, post_attn, z_edit)

            for i in range(layer + 1, self.num_layers):
                h = _run_gemma4_moe_layer(self.layers[i], h)

            final_post_norm = self.backbone.norm(h)
            logits_pre_cap = self.model.lm_head(final_post_norm[:, pos, :])[0]
            logits = apply_logit_softcap(logits_pre_cap, self.softcap)
            return logits.float().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def extract_neuron_internals(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        """Extract exact §9.1 dual-norm M7 neuron decomposition reconstructing z_L = h_1 + h_2.

        Incorporates realized post_feedforward_layernorm_1 diagonal scale into dense ('shared')
        neuron columns and realized post_feedforward_layernorm_2 diagonal scale into routed
        neuron columns so sum_i c_i == z_L = h_1 + h_2 identically! Also records outer norm scale.
        """
        cap = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        routing = self.native_routing(prompt_tokens, layer=layer, token_position=token_position)
        blk = self.layers[layer]

        selected = routing["selected_experts"]
        r_weights = routing["routing_weights"]

        exp_evals = self.evaluate_union_experts(cap["pre_routed_x"], selected, layer=layer)
        shared_eval = self.evaluate_shared_path(cap["pre_dense_x"], layer=layer)

        routed_raw_t = torch.as_tensor(cap["routed_raw"], dtype=self.dtype, device=self.device)
        diag_scale_2 = (
            _rms_linear_diagonal_scale(routed_raw_t, blk.post_feedforward_layernorm_2)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        diag_scale_1 = shared_eval["inner_norm_diag_scale"]
        z_t = torch.as_tensor(cap["write_z"], dtype=self.dtype, device=self.device)
        outer_diag_scale = (
            (
                _rms_linear_diagonal_scale(z_t, blk.post_feedforward_layernorm)
                * blk.layer_scalar.detach().float()
            )
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        raw_acts: list[np.ndarray] = []
        r_weight_vec: list[np.ndarray] = []
        eff_acts: list[np.ndarray] = []
        gate_pres: list[np.ndarray] = []
        down_cols: list[np.ndarray] = []
        paths: list[str] = []
        nids: list[str] = []

        for eid in selected:
            w_e = float(r_weights[eid])
            ev = exp_evals[eid]
            ga = ev["gated_activations"]
            raw_acts.append(ga)
            r_weight_vec.append(np.full(ga.shape[0], w_e, dtype=np.float64))
            eff_acts.append(w_e * ga)
            gate_pres.append(ev["gate_pre_activations"])
            # Incorporate realized inner post_feedforward_layernorm_2 diagonal scale into columns
            down_cols.append(diag_scale_2[:, None] * ev["down_proj"])
            n_u = ga.shape[0]
            paths.extend(["routed"] * n_u)
            nids.extend(f"L{layer}:expert_{eid}:{j}" for j in range(n_u))

        ga_s = shared_eval["gated_activations"]
        raw_acts.append(ga_s)
        r_weight_vec.append(np.ones(ga_s.shape[0], dtype=np.float64))
        eff_acts.append(ga_s)
        gate_pres.append(shared_eval["gate_pre_activations"])
        # Incorporate realized inner post_feedforward_layernorm_1 diagonal scale into dense columns
        down_cols.append(diag_scale_1[:, None] * shared_eval["down_proj"])
        n_s = ga_s.shape[0]
        paths.extend(["shared"] * n_s)
        nids.extend(f"L{layer}:shared:{j}" for j in range(n_s))

        return {
            "write_z": cap["write_z"],
            "gated_activations": np.concatenate(raw_acts, axis=0),
            "routing_weights": np.concatenate(r_weight_vec, axis=0),
            "effective_activations": np.concatenate(eff_acts, axis=0),
            "gate_pre_activations": np.concatenate(gate_pres, axis=0),
            "down_proj": np.concatenate(down_cols, axis=1),
            "path_labels": tuple(paths),
            "neuron_ids": tuple(nids),
            "source_dtype": str(self.dtype).replace("torch.", ""),
            "realized_branch_scales": {
                "post_1_diag_l2": float(np.linalg.norm(diag_scale_1)),
                "post_2_diag_l2": float(np.linalg.norm(diag_scale_2)),
                "outer_norm_times_scalar_diag": outer_diag_scale,
                "layer_scalar": float(blk.layer_scalar.detach().item()),
                "per_expert_scales": dict(routing["per_expert_scales"]),
            },
        }


# ---------------------------------------------------------------------------
# 5. Gemma4DenseAdapter (M5 Gemma 4 E4B-it PLE + KV-sharing; M6 Gemma 4 31B-it)
# ---------------------------------------------------------------------------


class Gemma4DenseAdapter(BaseTorchModelAdapter):
    """Adapter for Gemma 4 Dense models (M5 E4B-it with PLE & KV-sharing; M6 31B-it).

    Write site z_L: dense GELU-tanh MLP output BEFORE post_feedforward_layernorm, optional M5
    PLE residual sub-block, and *= layer_scalar. Preserves per_layer_inputs & shared_kv_states
    during suffix replay and supports M5 pre-KV-sharing diagnostic anchors (L18, L22).
    """

    def __init__(
        self,
        model: nn.Module,
        spec: ModelSpec | None = None,
        *,
        tokenizer_revision: str = "SYNTHETIC_OR_PINNED",
        evaluator_firewall: EmbargoFirewall | None = None,
        causal_replay_precision: CausalReplayPrecisionConfig | None = None,
    ) -> None:
        super().__init__(
            model,
            spec or CORE_MODELS["M5"],
            tokenizer_revision=tokenizer_revision,
            evaluator_firewall=evaluator_firewall,
            causal_replay_precision=causal_replay_precision,
        )
        cfg = getattr(model, "config", None)
        self.softcap: float | None = getattr(
            cfg, "final_logit_softcapping", self._spec.site.logit_softcap
        )
        self.num_kv_shared_layers: int = int(getattr(cfg, "num_kv_shared_layers", 0))
        self.first_kv_shared_layer_idx: int = self.num_layers - self.num_kv_shared_layers
        self.has_ple: bool = int(getattr(cfg, "hidden_size_per_layer_input", 0)) > 0

    def is_kv_shared_reuse_layer(self, layer: int) -> bool:
        """Return True iff layer reuses frozen K/V states from an earlier store layer."""
        layer = self._validate_layer(layer)
        return getattr(self.layers[layer], "kv_sharing_mode", "none") == "reuse"

    def diagnostic_anchor_layers(self) -> dict[str, tuple[int, ...]]:
        """Return prespecified anchors alongside pre-KV-sharing diagnostic anchors for M5."""
        if self.num_kv_shared_layers <= 0:
            return {
                "primary": (self._spec.early_anchor_layer, self._spec.late_anchor_layer),
                "pre_kv_sharing_diagnostic": (),
            }
        # For full 42-layer M5, return locked (18, 22) alongside (24, 32);
        # for tiny synthetic M5 models, derive valid pre-sharing anchors dynamically.
        if self.num_layers == 42 and self.first_kv_shared_layer_idx == 24:
            pre_diag: tuple[int, ...] = M5_PRE_KV_SHARING_DIAGNOSTIC_ANCHORS
            primary: tuple[int, ...] = (24, 32)
        else:
            first_s = self.first_kv_shared_layer_idx
            cands = tuple(sorted({max(0, first_s - 2), max(0, first_s - 1)}))
            pre_diag = tuple(i for i in cands if i < first_s)
            primary = tuple(sorted({min(self.num_layers - 1, first_s), self.num_layers - 1}))
        return {
            "primary": primary,
            "pre_kv_sharing_diagnostic": pre_diag,
        }

    def attest_revision(self) -> dict[str, Any]:
        info = super().attest_revision()
        info["final_logit_softcapping"] = self.softcap
        info["has_per_layer_embeddings"] = self.has_ple
        info["num_kv_shared_layers"] = self.num_kv_shared_layers
        info["first_kv_shared_layer_idx"] = self.first_kv_shared_layer_idx
        info["kv_sharing_modes"] = [
            str(getattr(blk, "kv_sharing_mode", "none")) for blk in self.layers
        ]
        info["diagnostic_anchors"] = {
            k: list(v) for k, v in self.diagnostic_anchor_layers().items()
        }
        return info

    @torch.no_grad()
    def apply_native_normalization(
        self,
        write_vector: np.ndarray,
        *,
        layer: int,
        branch: str = "combined",
    ) -> np.ndarray:
        layer = self._validate_layer(layer)
        blk = self.layers[layer]
        t = torch.as_tensor(write_vector, dtype=self.dtype, device=self.device)
        out = blk.post_feedforward_layernorm(t)
        if branch == "outer_scaled":
            out = out * blk.layer_scalar
        return out.float().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def capture_site(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, np.ndarray]:
        layer = self._validate_layer(layer)
        ids = self._tokens_tensor(prompt_tokens)
        pos = _resolve_pos(ids.shape[1], token_position)

        inputs_embeds = self.backbone.embed_tokens(ids) * _gemma4_embed_scale(self.backbone)
        per_layer_inputs = _gemma4_compute_per_layer_inputs(self.backbone, ids, inputs_embeds)
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        shared_kv_at_layer: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        h = inputs_embeds
        captured_z: torch.Tensor | None = None
        captured_x: torch.Tensor | None = None
        captured_post_attn: torch.Tensor | None = None
        captured_post_block: torch.Tensor | None = None

        for i, blk in enumerate(self.layers):
            post_attn = _gemma4_dense_attn_residual(blk, h, shared_kv_states=shared_kv_states)
            mlp_in = blk.pre_feedforward_layernorm(post_attn)
            z_l = blk.mlp(mlp_in)
            pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            h = _gemma4_dense_finish(blk, post_attn, z_l, per_layer_input=pli)
            if i == layer:
                captured_z = z_l
                captured_x = mlp_in
                captured_post_attn = post_attn
                captured_post_block = h
                shared_kv_at_layer = {
                    lt: (k_t.detach().clone(), v_t.detach().clone())
                    for lt, (k_t, v_t) in shared_kv_states.items()
                }

        assert captured_z is not None and captured_x is not None
        assert captured_post_attn is not None and captured_post_block is not None

        final_post_norm = self.backbone.norm(h)
        logits_pre_cap = self.model.lm_head(final_post_norm[:, pos, :])[0]
        logits = apply_logit_softcap(logits_pre_cap, self.softcap)

        out: dict[str, Any] = {
            "write_z": captured_z[0, pos].float().cpu().numpy().astype(np.float64),
            "pre_site_x": captured_x[0, pos].float().cpu().numpy().astype(np.float64),
            "post_attn_residual": captured_post_attn[0, pos]
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
            "post_block_residual": captured_post_block[0, pos]
            .float()
            .cpu()
            .numpy()
            .astype(np.float64),
            "layer_scalar": np.array(
                float(self.layers[layer].layer_scalar.detach().item()), dtype=np.float64
            ),
            "final_hidden_pre_norm": h[0, pos].float().cpu().numpy().astype(np.float64),
            "final_hidden_post_norm": (
                final_post_norm[0, pos].float().cpu().numpy().astype(np.float64)
            ),
            "clean_logits_pre_softcap": logits_pre_cap.float().cpu().numpy().astype(np.float64),
            "clean_logits": logits.float().cpu().numpy().astype(np.float64),
            "is_kv_shared_reuse_layer": np.array(
                int(self.is_kv_shared_reuse_layer(layer)), dtype=np.int64
            ),
            "replay_cache": {
                "layer": layer,
                "post_attn_residual": captured_post_attn.detach().clone(),
                "clean_write_z": captured_z.detach().clone(),
                "shared_kv_states": shared_kv_at_layer,
                "per_layer_inputs": (
                    per_layer_inputs.detach().clone() if per_layer_inputs is not None else None
                ),
            },
        }
        if per_layer_inputs is not None:
            out["per_layer_inputs"] = per_layer_inputs[0].float().cpu().numpy().astype(np.float64)
        for lt, (k_t, v_t) in shared_kv_states.items():
            out[f"shared_kv_{lt}_k"] = k_t[0].float().cpu().numpy().astype(np.float64)
            out[f"shared_kv_{lt}_v"] = v_t[0].float().cpu().numpy().astype(np.float64)
        return out

    @torch.no_grad()
    def replay_suffix(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int,
        edited_write: np.ndarray,
        replay_cache: dict[str, Any] | None = None,
        intervention_spec: CanonicalInterventionSpec | None = None,
        firewall: EmbargoFirewall | None = None,
        readout_position: int | None = None,
        allow_diagnostic_bf16: bool = False,
    ) -> np.ndarray:
        """Replay from edited dense MLP write z_L preserving per_layer_inputs & shared_kv_states.

        readout_position defaults to token_position (or can be set to -1 when testing
        cross-position causal flow from an earlier token t < T to the final token T on M5!).
        """
        self._enforce_suffix_embargo(intervention_spec, firewall=firewall)
        assert intervention_spec is not None
        layer = self._validate_layer(layer)
        replay_dtype, prec_ctx = self._enter_causal_replay_precision(
            layer,
            uses_replay_cache=replay_cache is not None,
            allow_diagnostic_bf16=allow_diagnostic_bf16,
        )
        with prec_ctx:
            ids = self._tokens_tensor(prompt_tokens)
            seq_len = ids.shape[1]
            edit_pos = _resolve_pos(seq_len, token_position)
            read_pos = (
                edit_pos if readout_position is None else _resolve_pos(seq_len, readout_position)
            )
            blk = self.layers[layer]

            if replay_cache is not None:
                if "post_attn_residual" not in replay_cache or "clean_write_z" not in replay_cache:
                    raise ValueError(
                        "Gemma 4 dense replay_cache must include post_attn_residual and "
                        "clean_write_z"
                    )
                has_downstream_reuse = any(
                    self.is_kv_shared_reuse_layer(j) for j in range(layer + 1, self.num_layers)
                )
                if has_downstream_reuse and not replay_cache.get("shared_kv_states"):
                    raise ValueError(
                        "M5 replay_cache missing required shared_kv_states for downstream KV-reuse"
                    )
                if (
                    self._spec.site.has_per_layer_embeddings
                    and replay_cache.get("per_layer_inputs") is None
                ):
                    raise ValueError("M5 replay_cache missing required per_layer_inputs")
                post_attn = replay_cache["post_attn_residual"].to(
                    device=self.device, dtype=replay_dtype
                )
                z_l = replay_cache["clean_write_z"].to(device=self.device, dtype=replay_dtype)
                raw_kv = replay_cache.get("shared_kv_states") or {}
                shared_kv_states = {
                    lt: (
                        kv[0].to(device=self.device, dtype=replay_dtype).clone(),
                        kv[1].to(device=self.device, dtype=replay_dtype).clone(),
                    )
                    for lt, kv in raw_kv.items()
                }
                pli_cached = replay_cache.get("per_layer_inputs")
                per_layer_inputs = (
                    pli_cached.to(device=self.device, dtype=replay_dtype)
                    if pli_cached is not None
                    else None
                )
            else:
                inputs_embeds = self.backbone.embed_tokens(ids) * _gemma4_embed_scale(self.backbone)
                per_layer_inputs = _gemma4_compute_per_layer_inputs(
                    self.backbone, ids, inputs_embeds
                )
                shared_kv_states = {}
                h = inputs_embeds
                for i in range(layer):
                    pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                    h = _gemma4_dense_run_layer(
                        self.layers[i], h, per_layer_input=pli, shared_kv_states=shared_kv_states
                    )
                post_attn = _gemma4_dense_attn_residual(blk, h, shared_kv_states=shared_kv_states)
                z_l = blk.mlp(blk.pre_feedforward_layernorm(post_attn))

            self._verify_noop_claim(intervention_spec, edited_write, z_l[0, edit_pos])
            z_edit = z_l.clone()
            z_edit[0, edit_pos] = torch.as_tensor(edited_write, dtype=z_l.dtype, device=z_l.device)
            pli_l = per_layer_inputs[:, :, layer, :] if per_layer_inputs is not None else None
            h = _gemma4_dense_finish(blk, post_attn, z_edit, per_layer_input=pli_l)

            for i in range(layer + 1, self.num_layers):
                pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                h = _gemma4_dense_run_layer(
                    self.layers[i], h, per_layer_input=pli, shared_kv_states=shared_kv_states
                )

            final_post_norm = self.backbone.norm(h)
            logits_pre_cap = self.model.lm_head(final_post_norm[:, read_pos, :])[0]
            logits = apply_logit_softcap(logits_pre_cap, self.softcap)
            return logits.float().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def extract_neuron_internals(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, Any]:
        """Extract exact §9.1 dense GeGLU neuron contributions (reconstructing pre-norm z_L)."""
        cap = self.capture_site(prompt_tokens, layer=layer, token_position=token_position)
        blk = self.layers[layer]
        x_t = torch.as_tensor(cap["pre_site_x"], dtype=self.dtype, device=self.device)
        out, gated_act, gate_pre = _mlp_forward_with_internals(
            blk.mlp, x_t, default_activation="gelu_pytorch_tanh"
        )
        post_diag = (
            (
                _rms_linear_diagonal_scale(out, blk.post_feedforward_layernorm)
                * blk.layer_scalar.detach().float()
            )
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        ga_np = gated_act.float().cpu().numpy().astype(np.float64)
        return {
            "write_z": cap["write_z"],
            "gated_activations": ga_np,
            "routing_weights": None,
            "effective_activations": ga_np,
            "gate_pre_activations": gate_pre.float().cpu().numpy().astype(np.float64),
            "down_proj": blk.mlp.down_proj.weight.detach().float().cpu().numpy().astype(np.float64),
            "path_labels": tuple(["dense"] * gated_act.numel()),
            "neuron_ids": tuple(f"L{layer}:dense:{j}" for j in range(gated_act.numel())),
            "source_dtype": str(self.dtype).replace("torch.", ""),
            "realized_branch_scales": {
                "post_ffn_norm_times_scalar_diag": post_diag,
                "layer_scalar": float(blk.layer_scalar.detach().item()),
            },
        }


def build_synthetic_spec(
    base_model_id: str,
    model: nn.Module,
    *,
    early_anchor: int = 1,
    late_anchor: int = 2,
) -> ModelSpec:
    """Create a matching ModelSpec for a tiny synthetic model preserving §5.2 site metadata."""
    ref = CORE_MODELS[base_model_id]
    cfg = getattr(model, "config", None)
    num_layers = int(getattr(cfg, "num_layers", ref.num_layers))
    hidden_width = int(getattr(cfg, "hidden_size", ref.hidden_width))
    num_experts = getattr(cfg, "num_experts", ref.num_routed_experts) if ref.is_moe else None
    top_k = getattr(cfg, "top_k", ref.top_k_experts) if ref.is_moe else None
    site: InterventionSiteSpec = ref.site
    return ModelSpec(
        model_id=ref.model_id,
        hf_repo=ref.hf_repo,
        family=ref.family,
        architecture=ref.architecture,
        is_moe=ref.is_moe,
        num_layers=num_layers,
        hidden_width=hidden_width,
        num_routed_experts=int(num_experts) if num_experts is not None else None,
        top_k_experts=int(top_k) if top_k is not None else None,
        early_anchor_layer=min(early_anchor, num_layers - 1),
        late_anchor_layer=min(late_anchor, num_layers - 1),
        site=site,
        is_base_checkpoint=ref.is_base_checkpoint,
        matched_core_id=ref.matched_core_id,
        pinned_revision=ref.pinned_revision,
    )
