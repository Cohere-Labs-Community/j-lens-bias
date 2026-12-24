"""Synthetic CPU tests for all 5 Wave 1/2 ModelAdapters & E3/111 suffix embargo firewall."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from causal_lenses.infrastructure.torchtpu_runtime import AutocastGuardError
from causal_lenses.interventions.identity import (
    CanonicalInterventionSpec,
    EmbargoFirewall,
    SealedTargetLeakageError,
    recombine_complementary_edits,
)
from causal_lenses.models.adapters import (
    Gemma4DenseAdapter,
    Gemma4MoEAdapter,
    Qwen4MoEAdapter,
    Qwen35DenseAdapter,
    Qwen35MoEAdapter,
    build_qwen35_mrope_position_ids,
    build_synthetic_spec,
    get_per_layer_num_key_value_heads,
)
from causal_lenses.models.synthetic import (
    SyntheticGemma4DenseCausalLM,
    SyntheticGemma4DenseConfig,
    SyntheticGemma4MoECausalLM,
    SyntheticGemma4MoEConfig,
    SyntheticQwen4CausalLM,
    SyntheticQwen4Config,
    SyntheticQwen35CausalLM,
    SyntheticQwen35Config,
)


def test_qwen35_dense_adapter_capture_noop_and_think_suppression() -> None:
    model = SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=101)
    spec = build_synthetic_spec("M1", model, early_anchor=1, late_anchor=2)
    adapter = Qwen35DenseAdapter(model, spec=spec, suppress_thinking=True)

    tokens = [5, 11, 19, 23, 31]
    cap = adapter.capture_site(tokens, layer=1, token_position=-1)
    assert cap["write_z"].shape == (16,)
    assert np.isneginf(cap["clean_logits"][model.config.think_token_id])
    assert np.isfinite(cap["clean_logits_raw"][model.config.think_token_id])
    assert "<think>\n\n</think>\n" in adapter.format_direct_answer_prompt("Question: A or B?")

    diff = adapter.verify_noop_parity(tokens, layer=1, token_position=-1, atol=1e-5)
    assert diff < 1e-6

    # Unspecified intervention_spec MUST fail closed (cannot bypass E3/111 embargo)
    with pytest.raises(SealedTargetLeakageError):
        adapter.replay_suffix(tokens, layer=1, token_position=-1, edited_write=cap["write_z"] + 0.5)

    # Forged 000/noop spec carrying a modified write MUST also fail closed
    forged_noop = CanonicalInterventionSpec(
        model_revision=spec.pinned_revision,
        layer=1,
        token_position=-1,
        donor_id="d1",
        recipient_id="r1",
        edit_type="write_patch",
        write_components=("000",),
    )
    with pytest.raises(SealedTargetLeakageError, match="noop/000"):
        adapter.replay_suffix(
            tokens,
            layer=1,
            token_position=-1,
            edited_write=cap["write_z"] + 0.5,
            intervention_spec=forged_noop,
        )

    # Verify non-zero edit with explicit non-sealed spec genuinely changes logits & matches cache
    edit_spec = CanonicalInterventionSpec(
        model_revision=spec.pinned_revision,
        layer=1,
        token_position=-1,
        donor_id="d1",
        recipient_id="r1",
        edit_type="steering",
        write_components=("inside_j",),
    )
    edited = adapter.replay_suffix(
        tokens,
        layer=1,
        token_position=-1,
        edited_write=cap["write_z"] + 0.5,
        intervention_spec=edit_spec,
    )
    edited_cached = adapter.replay_suffix(
        tokens,
        layer=1,
        token_position=-1,
        edited_write=cap["write_z"] + 0.5,
        replay_cache=cap["replay_cache"],
        intervention_spec=edit_spec,
    )
    assert np.allclose(edited[np.isfinite(edited)], edited_cached[np.isfinite(edited)], atol=1e-6)
    finite_mask = np.isfinite(cap["clean_logits"])
    assert np.max(np.abs(edited[finite_mask] - cap["clean_logits"][finite_mask])) > 1e-2


def test_qwen35_moe_adapter_union_experts_and_grouped_mm_default_vs_fallback() -> None:
    # Gate 0-1 verdict: F.grouped_mm is default even with empty bins (12 experts, 4 tokens),
    # with chunked ParallelExperts preserved as an explicit fallback with identical outputs.
    cfg_gmm = SyntheticQwen35Config(is_moe=True, num_experts=12, top_k=2, moe_backend="grouped_mm")
    cfg_pe = SyntheticQwen35Config(
        is_moe=True, num_experts=12, top_k=2, moe_backend="parallel_experts"
    )
    model = SyntheticQwen35CausalLM(cfg_gmm, seed=103)
    model_pe = SyntheticQwen35CausalLM(cfg_pe, seed=103)
    spec = build_synthetic_spec("M3", model, early_anchor=1, late_anchor=2)
    adapter = Qwen35MoEAdapter(model, spec=spec)

    tokens_r = [4, 9, 14, 21]
    tokens_d = [7, 13, 25, 39]
    cap_r = adapter.capture_site(tokens_r, layer=1)
    rt_r = adapter.native_routing(tokens_r, layer=1)
    rt_d = adapter.native_routing(tokens_d, layer=1)

    assert rt_r["is_moe"] is True
    assert len(rt_r["selected_experts"]) == 2
    assert sum(rt_r["routing_weights"].values()) == pytest.approx(1.0, abs=1e-5)
    with torch.no_grad():
        out_gmm = model(torch.tensor([tokens_r], dtype=torch.long))
        out_pe = model_pe(torch.tensor([tokens_r], dtype=torch.long))
    assert model.model.layers[1].mlp.experts.last_execution_backend == "grouped_mm"
    assert model_pe.model.layers[1].mlp.experts.last_execution_backend == "parallel_experts_chunked"
    assert torch.allclose(out_gmm, out_pe, atol=1e-5)

    # Evaluate union (including inactive experts!) and verify exact write reconstruction
    union_ids = sorted(set(rt_r["selected_experts"]) | set(rt_d["selected_experts"]) | {0, 11})
    exp_evals = adapter.evaluate_union_experts(cap_r["pre_site_x"], union_ids, layer=1)
    shared_eval = adapter.evaluate_shared_path(cap_r["pre_site_x"], layer=1)
    routed_sum = sum(w * exp_evals[eid]["output"] for eid, w in rt_r["routing_weights"].items())
    assert np.allclose(routed_sum + shared_eval["output"], cap_r["write_z"], atol=1e-5)
    assert adapter.verify_noop_parity(tokens_r, layer=1, atol=1e-5) < 1e-6


def test_qwen4_moe_adapter_4branch_host_ngrams_no_model_norm_and_autocast_guard() -> None:
    cfg = SyntheticQwen4Config(num_layers=4, hidden_size=16, num_experts=8, top_k=2)
    model = SyntheticQwen4CausalLM(cfg, seed=104)
    assert not hasattr(model.model, "norm")  # Qwen4 has NO separate model.norm
    spec = build_synthetic_spec("M4", model, early_anchor=1, late_anchor=2)
    adapter = Qwen4MoEAdapter(model, spec=spec)

    attest = adapter.attest_revision()
    assert attest["has_separate_final_norm"] is False
    assert attest["linear_attn_output_gate_types"] == ["sigmoid"]
    assert attest["host_ngrams_ple"]["ple_layer_indices"] == [1]
    assert attest["host_ngrams_ple"]["all_shards_on_cpu"] is True
    assert attest["host_ngrams_ple"]["host_ngram_bytes"] > 0

    tokens = [5, 12, 20, 29]
    cap = adapter.capture_site(tokens, layer=2)
    assert cap["write_z"].shape == (16,)
    assert cap["pre_injection_4stream_residual"].shape == (64,)
    assert cap["injection_weights"].shape == (4,)
    for b in range(4):
        assert float(cap[f"injection_weight_branch_{b}"]) == pytest.approx(
            float(cap["injection_weights"][b])
        )
    assert "penultimate_hidden_mixed" in cap
    assert "final_hidden_mixed" in cap

    # Exact no-op suffix replay parity
    assert adapter.verify_noop_parity(tokens, layer=2, atol=1e-5) < 1e-6

    # Hard torch.autocast guard (HF #51928) blocks M4 capture & replay when autocast enabled
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        with pytest.raises(AutocastGuardError, match="HF #51928"):
            adapter.capture_site(tokens, layer=2)
        with pytest.raises(AutocastGuardError, match="HF #51928"):
            adapter.replay_suffix(tokens, layer=2, token_position=-1, edited_write=cap["write_z"])


def test_gemma4_moe_adapter_dual_norm_outer_norm_softcap_and_k_eq_v() -> None:
    cfg = SyntheticGemma4MoEConfig(num_layers=4, hidden_size=16, num_experts=8, top_k=2)
    model = SyntheticGemma4MoECausalLM(cfg, seed=107)
    spec = build_synthetic_spec("M7", model, early_anchor=1, late_anchor=2)
    adapter = Gemma4MoEAdapter(model, spec=spec)

    attest = adapter.attest_revision()
    assert attest["attention_k_eq_v_verified"] is True
    assert attest["attention_scaling_1_verified"] is True
    assert attest["final_logit_softcapping"] == 30.0
    assert model.model.layers[2].self_attn.v_proj is None  # full-attention layer omits v_proj

    tokens = [6, 15, 27, 42]
    cap = adapter.capture_site(tokens, layer=1)
    rt = adapter.native_routing(tokens, layer=1)

    # Exact dual-path write z_L = h_1 + h_2 before outer post_feedforward_layernorm
    assert np.allclose(cap["h_1_dense"] + cap["h_2_routed"], cap["write_z"], atol=1e-6)
    # Softcap applied strictly at final logits
    expected_softcap = np.tanh(cap["clean_logits_pre_softcap"] / 30.0) * 30.0
    assert np.allclose(cap["clean_logits"], expected_softcap, atol=1e-6)
    # Unconstrained per_expert_scale causes sum of routing weights != 1.0 in general
    assert any(abs(s - 1.0) > 1e-3 for s in rt["per_expert_scales"].values())
    assert abs(float(cap["layer_scalar"]) - 1.0) > 1e-3

    # Exact no-op suffix replay parity
    assert adapter.verify_noop_parity(tokens, layer=1, atol=1e-5) < 1e-6


def test_gemma4_dense_m5_ple_kv_sharing_and_m6_k_eq_v() -> None:
    # M5: 6 layers, num_kv_shared_layers=2 -> L0..L3 normal/store, L4..L5 reuse frozen K/V
    cfg_m5 = SyntheticGemma4DenseConfig(
        num_layers=6,
        hidden_size=16,
        hidden_size_per_layer_input=8,
        num_kv_shared_layers=2,
        attention_k_eq_v=False,
    )
    model_m5 = SyntheticGemma4DenseCausalLM(cfg_m5, seed=105)
    spec_m5 = build_synthetic_spec("M5", model_m5, early_anchor=4, late_anchor=5)
    adapter_m5 = Gemma4DenseAdapter(model_m5, spec=spec_m5)

    anchors = adapter_m5.diagnostic_anchor_layers()
    assert anchors["pre_kv_sharing_diagnostic"] == (2, 3)
    assert adapter_m5.is_kv_shared_reuse_layer(2) is False
    assert adapter_m5.is_kv_shared_reuse_layer(4) is True
    assert adapter_m5.is_kv_shared_reuse_layer(5) is True

    tokens = [3, 9, 18, 27, 41]
    # Exact no-op parity at BOTH pre-sharing diagnostic anchor (L2) and KV-reuse anchor (L4)
    assert adapter_m5.verify_noop_parity(tokens, layer=2, atol=1e-5) < 1e-6
    assert adapter_m5.verify_noop_parity(tokens, layer=4, atol=1e-5) < 1e-6

    # Track 3 structural KV-sharing property:
    # Editing earlier token pos=1 at KV-reuse layer L4 has ZERO causal effect on final token pos=4!
    probe_l4 = CanonicalInterventionSpec(
        model_revision=spec_m5.pinned_revision,
        layer=4,
        token_position=1,
        donor_id="d1",
        recipient_id="r1",
        edit_type="steering",
        write_components=("inside_j",),
    )
    probe_l2 = CanonicalInterventionSpec(
        model_revision=spec_m5.pinned_revision,
        layer=2,
        token_position=1,
        donor_id="d1",
        recipient_id="r1",
        edit_type="steering",
        write_components=("inside_j",),
    )
    cap_l4_pos1 = adapter_m5.capture_site(tokens, layer=4, token_position=1)
    cap_l4_last = adapter_m5.capture_site(tokens, layer=4, token_position=4)
    replayed_reuse = adapter_m5.replay_suffix(
        tokens,
        layer=4,
        token_position=1,
        edited_write=cap_l4_pos1["write_z"] + 5.0,
        replay_cache=cap_l4_pos1["replay_cache"],
        intervention_spec=probe_l4,
        readout_position=4,
    )
    assert np.max(np.abs(replayed_reuse - cap_l4_last["clean_logits"])) == 0.0

    # M5 replay_cache missing shared_kv_states or per_layer_inputs MUST fail closed
    with pytest.raises(ValueError, match="shared_kv_states"):
        bad_cache = dict(cap_l4_pos1["replay_cache"])
        bad_cache["shared_kv_states"] = {}
        adapter_m5.replay_suffix(
            tokens,
            layer=4,
            token_position=1,
            edited_write=cap_l4_pos1["write_z"] + 5.0,
            replay_cache=bad_cache,
            intervention_spec=probe_l4,
            readout_position=4,
        )
    with pytest.raises(ValueError, match="per_layer_inputs"):
        bad_pli = dict(cap_l4_pos1["replay_cache"])
        bad_pli["per_layer_inputs"] = None
        adapter_m5.replay_suffix(
            tokens,
            layer=4,
            token_position=1,
            edited_write=cap_l4_pos1["write_z"] + 5.0,
            replay_cache=bad_pli,
            intervention_spec=probe_l4,
            readout_position=4,
        )

    # Editing earlier token pos=1 at pre-KV-sharing anchor L2 DOES affect final token pos=4!
    cap_l2_pos1 = adapter_m5.capture_site(tokens, layer=2, token_position=1)
    replayed_pre = adapter_m5.replay_suffix(
        tokens,
        layer=2,
        token_position=1,
        edited_write=cap_l2_pos1["write_z"] + 5.0,
        replay_cache=cap_l2_pos1["replay_cache"],
        intervention_spec=probe_l2,
        readout_position=4,
    )
    assert np.max(np.abs(replayed_pre - cap_l4_last["clean_logits"])) > 1e-3

    # M6: dense, no PLE, no KV sharing, attention_k_eq_v=True on full layers
    cfg_m6 = SyntheticGemma4DenseConfig(
        num_layers=4,
        hidden_size=16,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        attention_k_eq_v=True,
    )
    model_m6 = SyntheticGemma4DenseCausalLM(cfg_m6, seed=106)
    spec_m6 = build_synthetic_spec("M6", model_m6, early_anchor=1, late_anchor=2)
    adapter_m6 = Gemma4DenseAdapter(model_m6, spec=spec_m6)
    assert model_m6.model.layers[2].self_attn.v_proj is None
    assert adapter_m6.verify_noop_parity(tokens, layer=1, atol=1e-5) < 1e-6


def test_adapter_suffix_replay_enforces_e3_111_embargo_firewall() -> None:
    model = SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=True), seed=200)
    spec = build_synthetic_spec("M3", model, early_anchor=1, late_anchor=2)
    fw = EmbargoFirewall()
    adapter = Qwen35MoEAdapter(model, spec=spec, evaluator_firewall=fw)
    tokens = [4, 8, 12, 16]
    cap = adapter.capture_site(tokens, layer=1)

    common = dict(
        model_revision=spec.pinned_revision,
        layer=1,
        token_position=-1,
        donor_id="donor_01",
        recipient_id="recip_01",
        split="discovery",
    )
    spec_100 = CanonicalInterventionSpec.from_moe_cell(cell_bits="100", **common)
    spec_111 = CanonicalInterventionSpec.from_moe_cell(cell_bits="111", **common)
    spec_e3 = CanonicalInterventionSpec.from_e3_patch(patch_kind="full_write", **common)
    spec_recomb = recombine_complementary_edits(
        CanonicalInterventionSpec.from_e3_patch(patch_kind="inside", lens_family="R", **common),
        CanonicalInterventionSpec.from_e3_patch(patch_kind="outside", lens_family="R", **common),
    )

    # Discovery single edit (100) executes cleanly
    out_100 = adapter.replay_suffix(
        tokens, layer=1, token_position=-1, edited_write=cap["write_z"], intervention_spec=spec_100
    )
    assert out_100.shape == cap["clean_logits"].shape

    # Sealed 111, E3 full write, and recombined inside+outside ALL fail closed before unblinding
    for sealed_spec in (spec_111, spec_e3, spec_recomb):
        with pytest.raises(SealedTargetLeakageError):
            adapter.replay_suffix(
                tokens,
                layer=1,
                token_position=-1,
                edited_write=cap["write_z"],
                intervention_spec=sealed_spec,
            )

    # Explicit 36/36 unblinding unlocks evaluator suffix replay
    fw.unblind(
        frozen_forecast_sha256="b" * 64,
        checks_passed=36,
        checks_total=36,
        approval_id="MAYANK-TEST-UNBLIND",
    )
    out_111 = adapter.replay_suffix(
        tokens, layer=1, token_position=-1, edited_write=cap["write_z"], intervention_spec=spec_111
    )
    assert out_111.shape == cap["clean_logits"].shape


def test_deltanet_solve_triangular_matches_recurrent_fwd_and_both_backward_vjps() -> None:
    from causal_lenses.models.components import GatedDeltaNet

    for gate_type in ("silu", "sigmoid"):
        torch.manual_seed(31 if gate_type == "silu" else 37)
        dn = GatedDeltaNet(16, num_heads=2, head_dim=8, output_gate_type=gate_type)
        x_rec = torch.randn(1, 5, 16, requires_grad=True)
        x_tri = x_rec.detach().clone().requires_grad_(True)
        cot = torch.randn(1, 5, 16)

        y_rec = dn.forward(x_rec)
        y_tri = dn.forward_solve_triangular(x_tri)
        assert torch.allclose(y_rec, y_tri, atol=1e-5)

        (gx_rec,) = torch.autograd.grad((y_rec * cot).sum(), x_rec)
        (gx_tri,) = torch.autograd.grad((y_tri * cot).sum(), x_tri)
        assert torch.allclose(gx_rec, gx_tri, atol=1e-4)


def test_native_hf_style_decoder_layers_without_synthetic_helpers_and_m4_replay_cache() -> None:
    import copy

    # Strip ALL synthetic helper methods from Qwen3.5 & Gemma4MoE decoder layers to verify
    # pure HF transformers==5.27.1 submodule compatibility.
    class _NativeQwenLayerWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.input_layernorm = inner.input_layernorm
            self.linear_attn = inner.linear_attn
            self.self_attn = inner.self_attn
            self.post_attention_layernorm = inner.post_attention_layernorm
            self.mlp = inner.mlp

    class _NativeGemma4MoELayerWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.layer_type = inner.layer_type
            self.input_layernorm = inner.input_layernorm
            self.self_attn = inner.self_attn
            self.post_attention_layernorm = inner.post_attention_layernorm
            self.pre_feedforward_layernorm = inner.pre_feedforward_layernorm
            self.mlp = inner.mlp
            self.post_feedforward_layernorm_1 = inner.post_feedforward_layernorm_1
            self.router = inner.router
            self.pre_feedforward_layernorm_2 = inner.pre_feedforward_layernorm_2
            self.experts = inner.experts
            self.post_feedforward_layernorm_2 = inner.post_feedforward_layernorm_2
            self.post_feedforward_layernorm = inner.post_feedforward_layernorm
            self.layer_scalar = inner.layer_scalar

    m1 = SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=211)
    m1_native = copy.deepcopy(m1)
    m1_native.model.layers = torch.nn.ModuleList(
        [_NativeQwenLayerWrapper(ly) for ly in m1_native.model.layers]
    )
    assert not hasattr(m1_native.model.layers[0], "forward_attention")
    ad_m1_ref = Qwen35DenseAdapter(m1, spec=build_synthetic_spec("M1", m1))
    ad_m1_nat = Qwen35DenseAdapter(m1_native, spec=build_synthetic_spec("M1", m1_native))
    tokens = [5, 11, 19, 23]
    assert np.allclose(
        ad_m1_ref.capture_site(tokens, layer=1)["write_z"],
        ad_m1_nat.capture_site(tokens, layer=1)["write_z"],
        atol=1e-6,
    )
    assert ad_m1_nat.verify_noop_parity(tokens, layer=1, atol=1e-5) < 1e-6

    m7 = SyntheticGemma4MoECausalLM(SyntheticGemma4MoEConfig(), seed=217)
    m7_native = copy.deepcopy(m7)
    m7_native.model.layers = torch.nn.ModuleList(
        [_NativeGemma4MoELayerWrapper(ly) for ly in m7_native.model.layers]
    )
    assert not hasattr(m7_native.model.layers[0], "compute_dual_paths")
    assert not hasattr(m7_native.model.layers[0], "finish_from_write")
    ad_m7_ref = Gemma4MoEAdapter(m7, spec=build_synthetic_spec("M7", m7))
    ad_m7_nat = Gemma4MoEAdapter(m7_native, spec=build_synthetic_spec("M7", m7_native))
    assert np.allclose(
        ad_m7_ref.capture_site(tokens, layer=1)["write_z"],
        ad_m7_nat.capture_site(tokens, layer=1)["write_z"],
        atol=1e-6,
    )
    assert ad_m7_nat.verify_noop_parity(tokens, layer=1, atol=1e-5) < 1e-6

    # M4 replay_cache parity + fail-closed missing keys
    m4 = SyntheticQwen4CausalLM(SyntheticQwen4Config(), seed=214)
    spec_m4 = build_synthetic_spec("M4", m4)
    ad_m4 = Qwen4MoEAdapter(m4, spec=spec_m4)
    cap_m4 = ad_m4.capture_site(tokens, layer=2)
    edit_spec = CanonicalInterventionSpec(
        model_revision=spec_m4.pinned_revision,
        layer=2,
        token_position=-1,
        donor_id="d1",
        recipient_id="r1",
        edit_type="steering",
        write_components=("inside_r",),
    )
    out_full = ad_m4.replay_suffix(
        tokens,
        layer=2,
        token_position=-1,
        edited_write=cap_m4["write_z"] + 0.25,
        intervention_spec=edit_spec,
    )
    out_cached = ad_m4.replay_suffix(
        tokens,
        layer=2,
        token_position=-1,
        edited_write=cap_m4["write_z"] + 0.25,
        replay_cache=cap_m4["replay_cache"],
        intervention_spec=edit_spec,
    )
    assert np.allclose(out_full, out_cached, atol=1e-6)
    with pytest.raises(ValueError, match="injection_weights"):
        ad_m4.replay_suffix(
            tokens,
            layer=2,
            token_position=-1,
            edited_write=cap_m4["write_z"],
            replay_cache={"residual": cap_m4["replay_cache"]["residual"]},
            intervention_spec=edit_spec,
        )


def test_stage1a_phase2_transformers_5271_gotchas_kv_heads_variance_eps_and_mrope() -> None:
    # 3b. Gemma 4 global config.num_key_value_heads raises AmbiguousGlobalPerLayerAttributeError
    class AmbiguousGlobalPerLayerAttributeError(AttributeError):
        pass

    class _FakeLayerCfg:
        def __init__(self, kv: int) -> None:
            self.num_key_value_heads = kv

    class _FakeGemma4Config:
        def __init__(self) -> None:
            self.layer_configs = [_FakeLayerCfg(8), _FakeLayerCfg(2), _FakeLayerCfg(8)]

        @property
        def num_key_value_heads(self) -> int:
            raise AmbiguousGlobalPerLayerAttributeError("use per-layer config")

    cfg = _FakeGemma4Config()
    with pytest.raises(AmbiguousGlobalPerLayerAttributeError):
        _ = cfg.num_key_value_heads
    assert get_per_layer_num_key_value_heads(cfg, 0) == 8
    assert get_per_layer_num_key_value_heads(cfg, 1) == 2
    assert get_per_layer_num_key_value_heads(cfg, 2) == 8

    # 3c. Gemma4RMSNorm & Qwen3_5RMSNormGated (DeltaNet.norm) expose .variance_epsilon, not .eps
    m1 = SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=301)
    dn = m1.model.layers[0].linear_attn
    assert dn is not None
    assert hasattr(dn.norm, "variance_epsilon") and not hasattr(dn.norm, "eps")
    m7 = SyntheticGemma4MoECausalLM(SyntheticGemma4MoEConfig(), seed=307)
    ly7 = m7.model.layers[0]
    assert hasattr(ly7.post_feedforward_layernorm, "variance_epsilon")
    assert not hasattr(ly7.post_feedforward_layernorm, "eps")

    # 3d. Qwen3_5TextModel requires 3D MRoPE position_ids of shape (3, B, S)
    pos_3d = build_qwen35_mrope_position_ids(batch_size=2, seq_len=5)
    assert pos_3d.shape == (3, 2, 5)
    assert pos_3d.dtype == torch.long
    assert torch.equal(pos_3d[0], pos_3d[1]) and torch.equal(pos_3d[1], pos_3d[2])
    assert pos_3d[0, 0].tolist() == [0, 1, 2, 3, 4]

    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    pos_masked = build_qwen35_mrope_position_ids(2, 5, attention_mask=mask)
    assert pos_masked.shape == (3, 2, 5)
    assert pos_masked[0, 0].tolist() == [0, 1, 2, 2, 2]
    assert pos_masked[0, 1].tolist() == [0, 1, 2, 3, 4]

    # Verify native HF Qwen35 attention fallback forwards 3D (3, B, S) position_ids
    seen_pos_shapes: list[tuple[int, ...]] = []

    class _NativeMRoPEAttn(torch.nn.Module):
        def forward(
            self, x: torch.Tensor, *, position_ids: torch.Tensor | None = None
        ) -> tuple[torch.Tensor]:
            assert position_ids is not None
            seen_pos_shapes.append(tuple(position_ids.shape))
            return (x * 0.5,)

    class _NativeMRoPELayer(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.input_layernorm = inner.input_layernorm
            self.post_attention_layernorm = inner.post_attention_layernorm
            self.linear_attn = None
            self.self_attn = _NativeMRoPEAttn()
            self.mlp = inner.mlp

    m1_mrope = SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=302)
    m1_mrope.model.layers = torch.nn.ModuleList(
        [_NativeMRoPELayer(ly) for ly in m1_mrope.model.layers]
    )
    ad_mrope = Qwen35DenseAdapter(m1_mrope, spec=build_synthetic_spec("M1", m1_mrope))
    ad_mrope.capture_site([4, 8, 12, 16], layer=1)
    assert seen_pos_shapes and all(s == (3, 1, 4) for s in seen_pos_shapes)


def test_addendum_a1_adapters_enforce_fp32_highest_and_reject_bf16_without_diagnostic_flag() -> (
    None
):
    from causal_lenses.infrastructure.torchtpu_runtime import (
        CausalReplayPrecisionConfig,
        CausalReplayPrecisionError,
    )
    from causal_lenses.interventions import (
        DEFAULT_INTERVENTION_REPLAY_CONFIG,
        InterventionReplayConfig,
    )

    assert DEFAULT_INTERVENTION_REPLAY_CONFIG == InterventionReplayConfig()
    assert DEFAULT_INTERVENTION_REPLAY_CONFIG.precision.mode == "fp32_highest"
    assert DEFAULT_INTERVENTION_REPLAY_CONFIG.allow_diagnostic_bf16 is False

    tokens = [3, 9, 15, 22]
    # Test all 5 concrete adapter families in BF16: must fail closed by default!
    bf16_cases = [
        (
            "M1",
            SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=401).to(
                dtype=torch.bfloat16
            ),
            Qwen35DenseAdapter,
            1,
        ),
        (
            "M3",
            SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=True), seed=403).to(
                dtype=torch.bfloat16
            ),
            Qwen35MoEAdapter,
            1,
        ),
        (
            "M4",
            SyntheticQwen4CausalLM(SyntheticQwen4Config(), seed=404).to(dtype=torch.bfloat16),
            Qwen4MoEAdapter,
            2,
        ),
        (
            "M5",
            SyntheticGemma4DenseCausalLM(
                SyntheticGemma4DenseConfig(
                    num_layers=6,
                    hidden_size=16,
                    hidden_size_per_layer_input=8,
                    num_kv_shared_layers=2,
                    attention_k_eq_v=False,
                ),
                seed=405,
            ).to(dtype=torch.bfloat16),
            Gemma4DenseAdapter,
            2,
        ),
        (
            "M7",
            SyntheticGemma4MoECausalLM(SyntheticGemma4MoEConfig(), seed=407).to(
                dtype=torch.bfloat16
            ),
            Gemma4MoEAdapter,
            1,
        ),
    ]
    for model_id, model, adapter_cls, layer_idx in bf16_cases:
        spec = build_synthetic_spec(model_id, model)
        adapter = adapter_cls(model, spec=spec)
        assert adapter.attest_revision()["causal_replay_precision"] == "fp32_highest"
        cap = adapter.capture_site(tokens, layer=layer_idx)
        edit_spec = CanonicalInterventionSpec(
            model_revision=spec.pinned_revision,
            layer=layer_idx,
            token_position=-1,
            donor_id="d1",
            recipient_id="r1",
            edit_type="steering",
            write_components=("inside_r",),
            split="discovery",
        )

        # Fail-closed BF16 rejection on cached replay, uncached replay, and verify_noop_parity
        with pytest.raises(CausalReplayPrecisionError, match="W1A-0 RED"):
            adapter.replay_suffix(
                tokens,
                layer=layer_idx,
                token_position=-1,
                edited_write=cap["write_z"] + 0.1,
                replay_cache=cap["replay_cache"],
                intervention_spec=edit_spec,
            )
        with pytest.raises(CausalReplayPrecisionError, match="W1A-0 RED"):
            adapter.replay_suffix(
                tokens,
                layer=layer_idx,
                token_position=-1,
                edited_write=cap["write_z"] + 0.1,
                intervention_spec=edit_spec,
            )
        with pytest.raises(CausalReplayPrecisionError, match="W1A-0 RED"):
            adapter.verify_noop_parity(tokens, layer=layer_idx, atol=5e-2)

        # Explicit call-site diagnostic override succeeds cleanly (W1A-0 mode)
        logits_diag = adapter.replay_suffix(
            tokens,
            layer=layer_idx,
            token_position=-1,
            edited_write=cap["write_z"] + 0.1,
            replay_cache=cap["replay_cache"],
            intervention_spec=edit_spec,
            allow_diagnostic_bf16=True,
        )
        assert logits_diag.shape == cap["clean_logits"].shape
        finite_mask = np.isfinite(cap["clean_logits"])
        assert np.isfinite(logits_diag[finite_mask]).all()
        assert np.array_equal(np.isneginf(logits_diag), np.isneginf(cap["clean_logits"]))
        assert (
            adapter.verify_noop_parity(
                tokens, layer=layer_idx, atol=5e-2, allow_diagnostic_bf16=True
            )
            < 5e-2
        )

        # Adapter-level diagnostic config also works while keeping embargo firewall CLOSED
        diag_adapter = adapter_cls(
            model,
            spec=spec,
            causal_replay_precision=CausalReplayPrecisionConfig.diagnostic_bf16(),
        )
        logits_cfg_diag = diag_adapter.replay_suffix(
            tokens,
            layer=layer_idx,
            token_position=-1,
            edited_write=cap["write_z"] + 0.1,
            replay_cache=cap["replay_cache"],
            intervention_spec=edit_spec,
        )
        assert np.allclose(logits_cfg_diag, logits_diag, atol=1e-6)
        sealed_111 = CanonicalInterventionSpec.from_moe_cell(
            model_revision=spec.pinned_revision,
            layer=layer_idx,
            token_position=-1,
            donor_id="d1",
            recipient_id="r1",
            cell_bits="111",
            split="discovery",
        )
        with pytest.raises(SealedTargetLeakageError):
            diag_adapter.replay_suffix(
                tokens,
                layer=layer_idx,
                token_position=-1,
                edited_write=cap["write_z"],
                replay_cache=cap["replay_cache"],
                intervention_spec=sealed_111,
                allow_diagnostic_bf16=True,
            )

    # Mixed-dtype bypass guard: FP32 embed_tokens + BF16 suffix layers MUST still fail closed!
    m1_mixed = SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=411)
    m1_mixed.model.layers[2].to(dtype=torch.bfloat16)
    spec_mixed = build_synthetic_spec("M1", m1_mixed)
    ad_mixed = Qwen35DenseAdapter(m1_mixed, spec=spec_mixed)
    edit_m1 = CanonicalInterventionSpec(
        model_revision=spec_mixed.pinned_revision,
        layer=1,
        token_position=-1,
        donor_id="d1",
        recipient_id="r1",
        edit_type="steering",
        write_components=("inside_r",),
        split="discovery",
    )
    with pytest.raises(CausalReplayPrecisionError, match="W1A-0 RED"):
        ad_mixed.replay_suffix(
            tokens,
            layer=1,
            token_position=-1,
            edited_write=np.zeros(16, dtype=np.float64),
            replay_cache={
                "post_attn_residual": torch.zeros((1, len(tokens), 16)),
                "clean_write_z": torch.zeros((1, len(tokens), 16)),
            },
            intervention_spec=edit_m1,
        )

    # Production cached-suffix FP32 pattern: BF16 prefix + FP32 suffix SUCCEEDS with replay_cache!
    m1_split = SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=412)
    m1_split.model.embed_tokens.to(dtype=torch.bfloat16)
    m1_split.model.layers[0].to(dtype=torch.bfloat16)
    spec_split = build_synthetic_spec("M1", m1_split)
    ad_split = Qwen35DenseAdapter(m1_split, spec=spec_split)
    torch.set_float32_matmul_precision("high")
    observed_prec: list[str] = []
    orig_lm_head = m1_split.lm_head.forward

    def _spy_lm_head(x: torch.Tensor) -> torch.Tensor:
        observed_prec.append(str(torch.get_float32_matmul_precision()))
        assert x.dtype == torch.float32
        return orig_lm_head(x)

    m1_split.lm_head.forward = _spy_lm_head  # type: ignore[method-assign]
    out_fp32_suffix = ad_split.replay_suffix(
        tokens,
        layer=1,
        token_position=-1,
        edited_write=np.zeros(16, dtype=np.float64),
        replay_cache={
            "post_attn_residual": torch.zeros((1, len(tokens), 16), dtype=torch.bfloat16),
            "clean_write_z": torch.zeros((1, len(tokens), 16), dtype=torch.bfloat16),
        },
        intervention_spec=edit_m1,
    )
    assert out_fp32_suffix.shape == (m1_split.config.vocab_size,)
    assert observed_prec == ["highest"]
    assert torch.get_float32_matmul_precision() == "high"

    # Outer BF16 torch.autocast MUST fail closed across FP32 M1/M3/M5/M7 adapters unless
    # allow_diagnostic_bf16=True is explicitly requested (M4 keeps HF #51928 AutocastGuardError).
    fp32_autocast_cases = [
        (
            "M1",
            SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=False), seed=421),
            Qwen35DenseAdapter,
            1,
        ),
        (
            "M3",
            SyntheticQwen35CausalLM(SyntheticQwen35Config(is_moe=True), seed=423),
            Qwen35MoEAdapter,
            1,
        ),
        (
            "M5",
            SyntheticGemma4DenseCausalLM(
                SyntheticGemma4DenseConfig(
                    num_layers=6,
                    hidden_size=16,
                    hidden_size_per_layer_input=8,
                    num_kv_shared_layers=2,
                    attention_k_eq_v=False,
                ),
                seed=425,
            ),
            Gemma4DenseAdapter,
            2,
        ),
        (
            "M7",
            SyntheticGemma4MoECausalLM(SyntheticGemma4MoEConfig(), seed=427),
            Gemma4MoEAdapter,
            1,
        ),
    ]
    for model_id, model, adapter_cls, layer_idx in fp32_autocast_cases:
        spec = build_synthetic_spec(model_id, model)
        adapter = adapter_cls(model, spec=spec)
        cap = adapter.capture_site(tokens, layer=layer_idx)
        edit_spec = CanonicalInterventionSpec(
            model_revision=spec.pinned_revision,
            layer=layer_idx,
            token_position=-1,
            donor_id="d1",
            recipient_id="r1",
            edit_type="steering",
            write_components=("inside_r",),
            split="discovery",
        )
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            with pytest.raises(CausalReplayPrecisionError, match="autocast"):
                adapter.replay_suffix(
                    tokens,
                    layer=layer_idx,
                    token_position=-1,
                    edited_write=cap["write_z"] + 0.1,
                    replay_cache=cap["replay_cache"],
                    intervention_spec=edit_spec,
                )
            diag_out = adapter.replay_suffix(
                tokens,
                layer=layer_idx,
                token_position=-1,
                edited_write=cap["write_z"] + 0.1,
                replay_cache=cap["replay_cache"],
                intervention_spec=edit_spec,
                allow_diagnostic_bf16=True,
            )
            assert diag_out.shape == cap["clean_logits"].shape
