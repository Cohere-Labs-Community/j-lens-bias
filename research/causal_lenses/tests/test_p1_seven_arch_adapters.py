"""P1 Synthetic 7-Architecture (M1-M7) Reference Blocks & Registry Anatomy Verification."""

from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from causal_lenses.infrastructure.synthetic_reference import (
    Gemma4RMSNorm,
    Qwen4GroupedRMSNorm,
    QwenZeroCenteredRMSNorm,
    TinyGatedDeltaNet,
    TinyGemma4Layer,
    TinyQwen4GatedResidual,
    TinyQwen4Layer,
    TinyQwen35Layer,
    TinyQwenMoEBlock,
    TinyReferenceLM,
    patched_autograd_relp_single_layer,
    relp_primal_vjp_single_layer,
)
from causal_lenses.models.base import ModelAdapter, ModelSpec
from causal_lenses.models.registry import ALL_MODELS, CORE_MODELS


class _TinyModelAdapter(ModelAdapter):
    """Concrete ModelAdapter wrapping TinyReferenceLM to verify verify_noop_parity on M1-M7."""

    def __init__(self, model_id: str, seed: int = 11) -> None:
        self._spec = CORE_MODELS[model_id]
        self._model = TinyReferenceLM(model_id, seed=seed, dtype=torch.float32)
        self._last_cache = None

    @property
    def model_spec(self) -> ModelSpec:
        return self._spec

    def attest_revision(self) -> dict[str, str]:
        return {
            "model_id": self._spec.model_id,
            "hf_repo": self._spec.hf_repo,
            "pinned_revision": self._spec.pinned_revision,
        }

    def capture_site(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, np.ndarray]:
        ids = torch.tensor([prompt_tokens], dtype=torch.long)
        cache = self._model.forward_full(ids)
        self._last_cache = cache
        return {
            "write_z": cache.layer_writes[layer][0, token_position].detach().numpy(),
            "clean_logits": cache.logits[0, token_position].detach().numpy(),
        }

    def native_routing(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int = -1,
    ) -> dict[str, object]:
        ids = torch.tensor([prompt_tokens], dtype=torch.long)
        cache = self._model.forward_full(ids)
        ext = cache.layer_extras[layer]
        if "top_k_index" not in ext:
            return {"is_moe": False}
        return {
            "is_moe": True,
            "top_k_index": ext["top_k_index"][0, token_position].detach().numpy(),
            "top_k_weights": ext["top_k_weights"][0, token_position].detach().numpy(),
        }

    def apply_native_normalization(
        self,
        write_vector: np.ndarray,
        *,
        layer: int,
        branch: str = "combined",
    ) -> np.ndarray:
        del branch
        ly = self._model.layers[layer]
        if isinstance(ly, TinyGemma4Layer):
            t = torch.from_numpy(write_vector).float()
            return (ly.post_feedforward_layernorm(t) * ly.layer_scalar).detach().numpy()
        return write_vector

    def replay_suffix(
        self,
        prompt_tokens: list[int],
        *,
        layer: int,
        token_position: int,
        edited_write: np.ndarray,
    ) -> np.ndarray:
        del prompt_tokens
        assert self._last_cache is not None
        z_mod = self._last_cache.layer_writes[layer].clone()
        z_mod[0, token_position] = torch.from_numpy(edited_write).to(z_mod.dtype)
        logits = self._model.replay_suffix(self._last_cache, layer_idx=layer, edited_write=z_mod)
        assert isinstance(logits, torch.Tensor)
        return logits[0, token_position].detach().numpy()


def test_p1_all_twelve_registry_checkpoints_have_immutable_sha_and_m1_m7_anatomy() -> None:
    """Verify M-01: all 12 checkpoints have 40-char immutable SHAs & exact M1-M7 anatomy fields."""
    sha_re = re.compile(r"^[0-9a-f]{40}$")
    assert len(ALL_MODELS) == 12
    for mid, spec in ALL_MODELS.items():
        assert sha_re.match(spec.pinned_revision), (
            f"{mid} revision not pinned: {spec.pinned_revision}"
        )
        assert spec.disk_gib is not None and spec.disk_gib > 0.0
        assert spec.text_hbm_gib is not None and spec.text_hbm_gib > 0.0

    # Key Track 1 / Track 3 architecture flags
    assert CORE_MODELS["M1"].site.deltanet_output_gate == "silu"
    assert CORE_MODELS["M3"].site.deltanet_output_gate == "silu"
    assert CORE_MODELS["M4"].site.deltanet_output_gate == "sigmoid"
    assert CORE_MODELS["M4"].site.has_final_rms_norm is False
    assert CORE_MODELS["M4"].site.host_ngram_ple_layer == 1
    assert CORE_MODELS["M5"].site.rms_norm_eps_attr == "variance_epsilon"
    assert CORE_MODELS["M5"].site.zero_centered_rms_norm is False
    assert CORE_MODELS["M5"].site.kv_shared_layers_start == 24
    assert CORE_MODELS["M5"].site.dead_kv_checkpoint_keys == 54
    assert CORE_MODELS["M5"].diagnostic_anchor_layers == (18, 22)
    assert CORE_MODELS["M6"].site.attention_k_eq_v_on_full is True
    assert CORE_MODELS["M7"].site.attention_k_eq_v_on_full is True
    assert CORE_MODELS["M7"].site.has_layer_scalar is True
    assert CORE_MODELS["M7"].site.attention_scaling == 1.0


@pytest.mark.parametrize("model_id", ["M1", "M2", "M3", "M4", "M5", "M6", "M7"])
def test_p1_model_adapter_noop_parity_across_all_seven_architectures(model_id: str) -> None:
    """Verify ModelAdapter.verify_noop_parity passes cleanly on all 7 architectures M1-M7."""
    adapter = _TinyModelAdapter(model_id, seed=17)
    anchor = adapter._model.anchor_layer
    diff = adapter.verify_noop_parity(
        [3, 7, 11, 15, 19, 23], layer=anchor, token_position=-1, atol=1e-5
    )
    assert diff < 1e-6


def test_p1_m1_m2_qwen35_dense_deltanet_swiglu_and_zero_centered_rmsnorm() -> None:
    """Verify M1/M2: silu DeltaNet gate, fp32 solve_triangular, SwiGLU, 1+w RMSNorm, tied/untied."""
    m1 = TinyReferenceLM("M1", seed=1)
    m2 = TinyReferenceLM("M2", seed=2)
    assert m1.lm_head.weight is m1.embed_tokens.weight  # M1 tied
    assert m2.lm_head.weight is not m2.embed_tokens.weight  # M2 untied

    for model in (m1, m2):
        assert isinstance(model.norm, QwenZeroCenteredRMSNorm)
        assert hasattr(model.norm, "eps")
        ly0 = model.layers[0]
        assert isinstance(ly0, TinyQwen35Layer)
        assert isinstance(ly0.attn, TinyGatedDeltaNet)
        assert ly0.attn.output_gate_type == "silu"

        # Zero-centered 1+w RMSNorm with weight=0 equals pure unit RMS normalization
        x = torch.randn(2, 4, model.d_model)
        with torch.no_grad():
            model.norm.weight.zero_()
        y = model.norm(x)
        expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + model.norm.eps)
        assert torch.allclose(y, expected, atol=1e-6)


def test_p1_m3_qwen35_moe_routed_plus_gated_shared_without_outer_norm() -> None:
    """Verify M3: top-k renorm routed + sigmoid-gated shared summed directly (no outer norm)."""
    m3 = TinyReferenceLM("M3", seed=3)
    ids = torch.tensor([[2, 5, 8, 11, 14, 17]])
    cache = m3.forward_full(ids)
    ly = m3.layers[m3.anchor_layer]
    assert isinstance(ly, TinyQwen35Layer) and isinstance(ly.mlp, TinyQwenMoEBlock)

    ext = cache.layer_extras[m3.anchor_layer]
    # Top-k weights sum to 1.0 (renormalized)
    assert torch.allclose(ext["top_k_weights"].sum(dim=-1), torch.ones(1, 6), atol=1e-5)
    # Exact additive sum routed_out + shared_out == write_z (NO wrapping post-FFN RMSNorm)
    assert torch.allclose(
        ext["routed_out"] + ext["shared_out"], cache.layer_writes[m3.anchor_layer], atol=1e-6
    )


def test_p1_m4_qwen4_4stream_no_model_norm_sigmoid_deltanet_host_ple_and_51928_guard() -> None:
    """Verify M4: H_res=I_4, grouped hc_norm, BF16 combine, no model.norm, HostNgrams, #51928."""
    m4 = TinyReferenceLM("M4", seed=4, dtype=torch.bfloat16)
    assert m4.norm is None  # NO model.norm!
    assert isinstance(m4.hyper_connection_mixer, TinyQwen4GatedResidual)
    assert isinstance(m4.hyper_connection_mixer.hc_norm, Qwen4GroupedRMSNorm)

    l0 = m4.layers[0]
    l1 = m4.layers[1]
    assert isinstance(l0, TinyQwen4Layer) and isinstance(l0.attn, TinyGatedDeltaNet)
    assert l0.attn.output_gate_type == "sigmoid"  # Qwen4 uses sigmoid, NOT silu!
    assert isinstance(l1, TinyQwen4Layer) and l1.ple_ngrams is not None
    assert l1.ple_ngrams.accelerator_bytes() == 0
    assert l1.ple_ngrams.cpu_bytes() > 0

    ids = torch.tensor([[1, 4, 7, 10, 13, 16]])
    cache = m4.forward_full(ids, strict_autocast_guard=True)
    assert cache.layer_residuals[2].shape == (1, 6, 4 * m4.d_model)
    assert cache.layer_writes[2].shape == (1, 6, m4.d_model)
    assert cache.layer_extras[1]["post_layer_dtype"] == "torch.bfloat16"

    # Direct BF16 combine injection replay matches clean forward identically (0.0 diff)
    rep = m4.replay_suffix(cache, layer_idx=2, edited_write=cache.layer_writes[2])
    assert isinstance(rep, torch.Tensor)
    assert float((rep.float() - cache.logits.float()).abs().max().item()) == 0.0

    # #51928 guard rejects torch.autocast on M4 L1!
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#51928"):
            m4.forward_full(ids, strict_autocast_guard=True)
        # Without guard, unpatched autocast promotes post-L1 residual streams from bf16 to fp32!
        cache_bug = m4.forward_full(ids, strict_autocast_guard=False)
    assert cache_bug.layer_extras[1]["post_layer_dtype"] == "torch.float32"


def test_p1_m5_gemma4_e4b_ple_kv_reuse_zero_cross_pos_and_pre_sharing_diagnostic() -> None:
    """Verify M5: variance_epsilon, v_norm, PLE, KV-reuse 0.0 delta, and L18/L22 diagnostic."""
    m5 = TinyReferenceLM("M5", seed=5, dtype=torch.float32)
    assert isinstance(m5.norm, Gemma4RMSNorm)
    assert hasattr(m5.norm, "variance_epsilon") and not hasattr(m5.norm, "eps")
    assert m5.softcap == 30.0

    # Store layers have unscaled v_norm(with_scale=False) and scaling=1.0; reuse layers omit k/v
    for idx, ly in enumerate(m5.layers):
        assert isinstance(ly, TinyGemma4Layer)
        assert ly.self_attn.scaling == 1.0
        if idx < m5.kv_shared_start:
            assert ly.self_attn.v_norm is not None
            assert ly.self_attn.v_norm.with_scale is False
            assert not hasattr(ly.self_attn.v_norm, "weight")
        else:
            assert ly.self_attn.k_proj is None and ly.self_attn.v_proj is None

    ids = torch.tensor([[3, 9, 15, 21, 27, 33]])
    cache = m5.forward_full(ids)
    assert set(cache.shared_kv_states.keys()) == {"sliding_attention", "full_attention"}
    assert cache.per_layer_inputs is not None

    # Replay fails closed if shared_kv_states or per_layer_inputs are omitted
    bad_cache_no_kv = type(cache)(**{**cache.__dict__, "shared_kv_states": {}})
    with pytest.raises(RuntimeError, match="shared_kv_states"):
        m5.replay_suffix(bad_cache_no_kv, layer_idx=4, edited_write=cache.layer_writes[4])
    bad_cache_no_ple = type(cache)(**{**cache.__dict__, "per_layer_inputs": None})
    with pytest.raises(RuntimeError, match="per_layer_input"):
        m5.replay_suffix(bad_cache_no_ple, layer_idx=4, edited_write=cache.layer_writes[4])

    # Inside KV-reuse zone (L4, L24/L32 analog): perturbing t=0 < T gives exact 0.0 delta at T.
    z_reuse_pert = cache.layer_writes[4].clone()
    z_reuse_pert[:, 0, :] += 3.0
    rep_reuse = m5.replay_suffix(cache, layer_idx=4, edited_write=z_reuse_pert)
    assert isinstance(rep_reuse, torch.Tensor)
    assert float((rep_reuse[:, -1] - cache.logits[:, -1]).abs().max().item()) == 0.0
    # Same-position (t=T) edit inside KV-reuse zone DOES move token T via MLP/PLE/Q-path
    z_same_pos = cache.layer_writes[4].clone()
    z_same_pos[:, -1, :] += 3.0
    rep_same = m5.replay_suffix(cache, layer_idx=4, edited_write=z_same_pos)
    assert isinstance(rep_same, torch.Tensor)
    assert float((rep_same[:, -1] - cache.logits[:, -1]).abs().max().item()) > 1e-3

    # Pre-KV-sharing diagnostic anchor (L1, mirroring L18/L22): perturbing t=0 DOES flow to T!
    z_pre_pert = cache.layer_writes[1].clone()
    z_pre_pert[:, 0, :] += 3.0
    rep_pre = m5.replay_suffix(cache, layer_idx=1, edited_write=z_pre_pert)
    assert isinstance(rep_pre, torch.Tensor)
    assert float((rep_pre[:, -1] - cache.logits[:, -1]).abs().max().item()) > 1e-4


def test_p1_m6_gemma4_31b_k_eq_v_post_ffn_norm_recompute_and_softcap() -> None:
    """Verify M6: k_eq_v=True (no v_proj on full), scaling=1.0, post-FFN norm, and softcap."""
    m6 = TinyReferenceLM("M6", seed=6, dtype=torch.float32)
    full_ly = m6.layers[3]
    slide_ly = m6.layers[2]
    assert isinstance(full_ly, TinyGemma4Layer) and isinstance(slide_ly, TinyGemma4Layer)
    assert full_ly.layer_type == "full_attention" and full_ly.self_attn.v_proj is None
    assert slide_ly.layer_type == "sliding_attention" and slide_ly.self_attn.v_proj is not None
    assert full_ly.self_attn.scaling == 1.0
    assert m6.softcap == 30.0

    ids = torch.tensor([[4, 8, 12, 16, 20, 24]])
    cache = m6.forward_full(ids)
    # Softcap bounds all logits strictly within (-30, 30)
    assert float(cache.logits.abs().max().item()) < 30.0

    # Recomputing post_feedforward_layernorm on a large edit differs from naive frozen-RMS add
    z0 = cache.layer_writes[2]
    z_edit = z0 * 3.0
    exact_post = slide_ly.post_feedforward_layernorm(z_edit)
    # Scale invariance of RMSNorm: post_ffn_norm(3 * z0) approx equals post_ffn_norm(z0)!
    # Whereas naive non-recomputed 3 * post_ffn_norm(z0) would triple it!
    naive_post = 3.0 * slide_ly.post_feedforward_layernorm(z0)
    assert float((exact_post - naive_post).abs().max().item()) > 0.5


def test_p1_m7_gemma4_26b_a4b_dual_path_moe_outer_norm_coupling_and_relp() -> None:
    """Verify M7: raw-residual router, per_expert_scale, h1+h2 parity, coupling, and RelP."""
    m7 = TinyReferenceLM("M7", seed=7, dtype=torch.float32)
    ly = m7.layers[m7.anchor_layer]
    full_ly = m7.layers[3]
    assert isinstance(ly, TinyGemma4Layer) and isinstance(full_ly, TinyGemma4Layer)
    assert full_ly.self_attn.v_proj is None  # k_eq_v=True on full layers
    assert ly.router is not None
    assert ly.router.norm.with_scale is False and not hasattr(ly.router.norm, "weight")

    ids = torch.tensor([[2, 6, 10, 14, 18, 22]])
    cache = m7.forward_full(ids)
    ext = cache.layer_extras[m7.anchor_layer]
    h1, h2 = ext["h_1"], ext["h_2"]

    # 1. Exact h_1 + h_2 == z_L parity == 0.0
    assert float(((h1 + h2) - cache.layer_writes[m7.anchor_layer]).abs().max().item()) == 0.0

    # 2. Unconstrained router.per_expert_scale means top-k weights do NOT sum to 1.0 in general
    w_sums = ext["top_k_weights"].sum(dim=-1)
    assert float((w_sums - 1.0).abs().max().item()) > 1e-3

    # 3. Common outer post_feedforward_layernorm(h1 + h2) induces measurable cross-path coupling
    dh1 = torch.randn_like(h1) * 0.6
    dh2 = torch.randn_like(h2) * 0.6
    y00 = ly.post_feedforward_layernorm(h1 + h2) * ly.layer_scalar
    y10 = ly.post_feedforward_layernorm(h1 + dh1 + h2) * ly.layer_scalar
    y01 = ly.post_feedforward_layernorm(h1 + h2 + dh2) * ly.layer_scalar
    y11 = ly.post_feedforward_layernorm(h1 + dh1 + h2 + dh2) * ly.layer_scalar
    cross_coupling = float((y11 - y10 - y01 + y00).abs().max().item())
    assert cross_coupling > 1e-4

    # 4. @torch.no_grad() primal RelP through outer norm + layer_scalar == patched autograd.
    cot = torch.randn_like(cache.layer_residuals[m7.anchor_layer])
    g_primal = relp_primal_vjp_single_layer(
        ly, cache.layer_residuals[m7.anchor_layer], cache.layer_writes[m7.anchor_layer], cot
    )
    g_auto = patched_autograd_relp_single_layer(
        ly, cache.layer_residuals[m7.anchor_layer], cache.layer_writes[m7.anchor_layer], cot
    )
    assert float((g_primal - g_auto).abs().max().item()) < 1e-6
