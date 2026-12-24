"""Synthetic CPU tests for LocalNeuronRecorder, 200-seed rotation & 8-cell counterfactuals."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from causal_lenses.experts.counterfactual import (
    DISCOVERY_LOCAL_CELL_BITS,
    GuardedSuffixEvaluator,
    LocalCounterfactualEngine,
)
from causal_lenses.interventions.identity import (
    CanonicalInterventionSpec,
    EmbargoFirewall,
    SealedTargetLeakageError,
)
from causal_lenses.models.adapters import (
    Gemma4DenseAdapter,
    Gemma4MoEAdapter,
    Qwen4MoEAdapter,
    Qwen35DenseAdapter,
    Qwen35MoEAdapter,
    build_synthetic_spec,
)
from causal_lenses.models.synthetic import build_synthetic_wave1_models
from causal_lenses.neurons.recorder import (
    LocalNeuronRecorder,
    NeuronReconstructionError,
)
from causal_lenses.neurons.rotation import OrthogonalRotationEngine
from causal_lenses.predictors.design_checks import LENS_ORDER


def test_neuron_recorder_exact_write_reconstruction_across_all_wave1_families() -> None:
    models = build_synthetic_wave1_models(seed_base=300)
    adapters = {
        "M1": Qwen35DenseAdapter(models["M1"], spec=build_synthetic_spec("M1", models["M1"])),
        "M3": Qwen35MoEAdapter(models["M3"], spec=build_synthetic_spec("M3", models["M3"])),
        "M4": Qwen4MoEAdapter(models["M4"], spec=build_synthetic_spec("M4", models["M4"])),
        "M5": Gemma4DenseAdapter(models["M5"], spec=build_synthetic_spec("M5", models["M5"])),
        "M6": Gemma4DenseAdapter(models["M6"], spec=build_synthetic_spec("M6", models["M6"])),
        "M7": Gemma4MoEAdapter(models["M7"], spec=build_synthetic_spec("M7", models["M7"])),
    }

    rng = np.random.default_rng(7)
    u_a = rng.standard_normal(16)
    tokens = [4, 11, 19, 28]
    recorder = LocalNeuronRecorder(recon_rtol=1e-4, recon_atol=1e-5)

    for mid, adapter in adapters.items():
        layer = 1
        summary = recorder.record_from_adapter(
            adapter,
            tokens,
            layer=layer,
            lens_family="R",
            lens_answer_vector=u_a,
            token_position=-1,
        )
        assert summary.model_id == mid
        assert summary.metadata["reconstruction_passed"] is True
        assert summary.metadata["reconstruction_rel_l2_err"] < 1e-5
        assert summary.metadata["linear_projection_identity_err"] < 1e-5
        assert summary.metadata["is_zero_mass"] is False
        assert 0.0 <= summary.cancellation <= 1.0
        assert 0.0 < summary.concentration <= 1.0
        assert summary.n_eff >= 1.0
        assert len(summary.metadata["sign_triples"]) == len(summary.signed_scores)

    # Mandatory write-reconstruction check MUST fail closed when write_z is corrupted
    internals = adapters["M7"].extract_neuron_internals(tokens, layer=1)
    with pytest.raises(NeuronReconstructionError, match="Write reconstruction failed"):
        recorder.record_local_contributions(
            pre_activations=internals["effective_activations"],
            down_proj_weight=internals["down_proj"],
            routing_weights=None,
            lens_answer_vector=u_a,
            path_labels=internals["path_labels"],
            neuron_ids=internals["neuron_ids"],
            expected_write_z=internals["write_z"] + 0.5,
        )

    # Zero-mass input handled cleanly without NaN crash
    zero_summary = recorder.record_local_contributions(
        pre_activations=np.zeros(8),
        down_proj_weight=rng.standard_normal((16, 8)),
        routing_weights=None,
        lens_answer_vector=u_a,
        path_labels=tuple(["dense"] * 8),
        neuron_ids=tuple(f"u{i}" for i in range(8)),
        expected_write_z=np.zeros(16),
    )
    assert zero_summary.metadata["is_zero_mass"] is True
    assert zero_summary.n_eff == 0.0


def test_200_seed_orthogonal_rotation_exact_output_invariance_fp32() -> None:
    rng = np.random.default_rng(42)
    u_a = rng.standard_normal(16)
    engine = OrthogonalRotationEngine(num_seeds=200, base_seed=1000)

    # 1. Power-of-2 dimension -> seeded randomized Walsh-Hadamard across all 200 seeds
    a_pow2 = rng.standard_normal(16).astype(np.float32)
    w_pow2 = rng.standard_normal((16, 16)).astype(np.float32)
    audit_pow2 = engine.run_dense_multi_seed_audit(
        a_pow2, w_pow2, lens_answer_vector=u_a, work_dtype=np.float32, atol=1e-5
    )
    assert audit_pow2.num_seeds == 200
    assert audit_pow2.basis_kind == "randomized_hadamard"
    assert audit_pow2.all_passed is True
    assert audit_pow2.worst_max_abs_write_diff < 1e-5
    assert audit_pow2.worst_orthogonality_err < 1e-5
    assert len(audit_pow2.per_seed_max_abs_diffs) == 200

    # 2. Non-power-of-2 dimension -> QR Haar orthogonal across all 200 seeds
    a_nonpow2 = rng.standard_normal(12).astype(np.float32)
    w_nonpow2 = rng.standard_normal((16, 12)).astype(np.float32)
    audit_nonpow2 = engine.run_dense_multi_seed_audit(
        a_nonpow2, w_nonpow2, lens_answer_vector=u_a, work_dtype=np.float32, atol=1e-5
    )
    assert audit_nonpow2.num_seeds == 200
    assert audit_nonpow2.basis_kind == "qr_haar"
    assert audit_nonpow2.all_passed is True
    assert audit_nonpow2.worst_max_abs_write_diff < 1e-5
    assert audit_nonpow2.worst_orthogonality_err < 1e-5

    # 3. Within-expert MoE rotation preserves routing & exact combined write
    exp_acts = {
        0: rng.standard_normal(8).astype(np.float32),
        2: rng.standard_normal(8).astype(np.float32),
    }
    exp_downs = {
        0: rng.standard_normal((16, 8)).astype(np.float32),
        2: rng.standard_normal((16, 8)).astype(np.float32),
    }
    sh_act = rng.standard_normal(12).astype(np.float32)
    sh_down = rng.standard_normal((16, 12)).astype(np.float32)
    moe_rot = engine.rotate_moe_within_experts(
        expert_activations=exp_acts,
        expert_down_projs=exp_downs,
        routing_weights={0: 0.65, 2: 0.35},
        seed_idx=77,
        shared_activation=sh_act,
        shared_down_proj=sh_down,
        shared_gate=0.42,
        work_dtype=np.float32,
        atol=1e-5,
    )
    assert moe_rot["passed"] is True
    assert moe_rot["basis_kinds"]["expert_0"] == "randomized_hadamard"
    assert moe_rot["basis_kinds"]["shared"] == "qr_haar"
    assert moe_rot["total_write_max_abs_diff"] < 1e-5


@pytest.mark.parametrize("model_id", ["M3", "M4", "M7"])
def test_eight_cell_union_expert_counterfactual_engine_and_111_embargo(model_id: str) -> None:
    models = build_synthetic_wave1_models(seed_base=400)
    model = models[model_id]
    spec = build_synthetic_spec(model_id, model, early_anchor=1, late_anchor=2)
    if model_id == "M3":
        adapter = Qwen35MoEAdapter(model, spec=spec)
    elif model_id == "M4":
        adapter = Qwen4MoEAdapter(model, spec=spec)
    else:
        adapter = Gemma4MoEAdapter(model, spec=spec)

    rng = np.random.default_rng(55)
    lens_mats = {
        "J": rng.standard_normal((16, 16)),
        "R": rng.standard_normal((16, 16)),
        "J++": rng.standard_normal((16, 16)),
    }
    answer_u = rng.standard_normal(16)

    recip_tokens = [4, 10, 18, 25]
    donor_tokens = [7, 15, 29, 44]
    engine = LocalCounterfactualEngine(adapter, top_k_neurons=8)

    # Default call: emits discovery local writes (000..011) only; blind_111 fields remain None
    bundle = engine.build_local_bundle(
        recip_tokens,
        donor_tokens,
        layer=1,
        lens_matrices=lens_mats,
        answer_contrast=answer_u,
        include_111_blind_features=False,
    )
    assert bundle.discovery_cell_order == DISCOVERY_LOCAL_CELL_BITS
    assert "111" not in bundle.discovery_writes
    assert bundle.blind_111_local_write is None
    assert bundle.noop_write_err < 1e-5
    # Pre-outer-norm additivity holds identically across M3, M4, and M7 z_L = h_1 + h_2
    assert bundle.additive_face_residual_gs < 1e-12
    assert bundle.additive_face_residual_es < 1e-12
    assert bundle.third_difference_norm < 1e-12

    # Method A (12 & 39), Method B (pooled & fixed quota), Method C (24 & 21) shapes & algebra
    assert bundle.method_a_12.shape == (7, 12)
    assert bundle.method_a_39.shape == (7, 39)
    assert bundle.method_b_pooled_12.shape == (7, 12)
    assert bundle.method_b_fixed_quota_12.shape == (7, 12)
    assert bundle.method_c_pooled_report.x_24.shape == (7, 24)
    assert bundle.method_c_pooled_report.x_21.shape == (7, 21)
    assert bundle.method_c_pooled_report.exact_reconstruction_passed is True
    assert bundle.method_c_fixed_quota_report.exact_reconstruction_passed is True
    for lf in LENS_ORDER:
        assert bundle.max_neuron_projection_residual_by_lens[lf] < 1e-5
        assert bundle.method_c_pooled_report.max_write_residual_by_lens[lf] < 1e-5
        assert isinstance(bundle.boundary_crossings_by_lens[lf], list)

    # Explicitly enable isolated local-only 111 features (still ZERO suffix eval!)
    blind_bundle = engine.build_local_bundle(
        recip_tokens,
        donor_tokens,
        layer=1,
        lens_matrices=lens_mats,
        answer_contrast=answer_u,
        include_111_blind_features=True,
    )
    assert blind_bundle.blind_111_local_write is not None
    assert blind_bundle.blind_111_method_a_12 is not None
    assert blind_bundle.blind_111_method_a_12.shape == (1, 12)
    assert blind_bundle.blind_111_method_c_21 is not None
    assert blind_bundle.blind_111_method_c_21.shape == (1, 21)

    if model_id == "M7":
        # Gemma 4 M7 MUST log nonzero outer-RMS coupling residual induced by outer post_ffn_norm
        assert blind_bundle.outer_rms_coupling is not None
        assert blind_bundle.outer_rms_coupling["outer_gs_face_coupling_norm"] > 1e-6
        assert blind_bundle.outer_rms_coupling["outer_es_face_coupling_norm"] > 1e-6
        assert blind_bundle.outer_rms_coupling["outer_third_diff_coupling_norm"] > 1e-7
    else:
        assert blind_bundle.outer_rms_coupling is None

    # GuardedSuffixEvaluator enforces CLOSED embargo for 111 & E3 full-write by default
    eval_fw = EmbargoFirewall()
    evaluator = GuardedSuffixEvaluator(adapter, evaluator_firewall=eval_fw)
    assert evaluator.is_unblinded is False

    # Discovery 100 works cleanly
    logits_100 = evaluator.evaluate_cell_suffix(
        recip_tokens,
        layer=1,
        token_position=-1,
        edited_write=bundle.discovery_writes["100"],
        donor_id="d1",
        recipient_id="r1",
        cell_bits="100",
        split="discovery",
    )
    assert logits_100.ndim == 1

    # 111 & E3 full-write blocked fail-closed until 36/36 unblinding
    with pytest.raises(SealedTargetLeakageError):
        evaluator.evaluate_cell_suffix(
            recip_tokens,
            layer=1,
            token_position=-1,
            edited_write=blind_bundle.blind_111_local_write,
            donor_id="d1",
            recipient_id="r1",
            cell_bits="111",
            split="discovery",
        )
    e3_spec = CanonicalInterventionSpec.from_e3_patch(
        model_revision=spec.pinned_revision,
        layer=1,
        token_position=-1,
        donor_id="d1",
        recipient_id="r1",
        patch_kind="full_write",
        split="discovery",
    )
    with pytest.raises(SealedTargetLeakageError):
        evaluator.evaluate_spec_suffix(
            recip_tokens,
            layer=1,
            token_position=-1,
            edited_write=blind_bundle.blind_111_local_write,
            spec=e3_spec,
        )

    # Explicit 36/36 unblinding allows evaluator-only 111 execution
    eval_fw.unblind(
        frozen_forecast_sha256="c" * 64,
        checks_passed=36,
        checks_total=36,
        approval_id="MAYANK-EVAL-UNBLIND",
    )
    logits_111 = evaluator.evaluate_cell_suffix(
        recip_tokens,
        layer=1,
        token_position=-1,
        edited_write=blind_bundle.blind_111_local_write,
        donor_id="d1",
        recipient_id="r1",
        cell_bits="111",
        split="discovery",
    )
    assert logits_111.shape == logits_100.shape


def test_neuron_recorder_bf16_rounding_m7_negative_scale_and_3part_outer_residuals() -> None:
    # 1. BF16 rounding tolerance handles valid BF16 captures cleanly while still logging error
    models = build_synthetic_wave1_models(seed_base=420)
    m1_bf16 = models["M1"].to(dtype=torch.bfloat16)
    ad_m1_bf16 = Qwen35DenseAdapter(m1_bf16, spec=build_synthetic_spec("M1", m1_bf16))
    rng = np.random.default_rng(77)
    u_a = rng.standard_normal(16)
    recorder = LocalNeuronRecorder()
    summary_bf16 = recorder.record_from_adapter(
        ad_m1_bf16, [3, 9, 15, 21], layer=1, lens_family="R", lens_answer_vector=u_a
    )
    assert summary_bf16.metadata["source_dtype"] == "bfloat16"
    assert summary_bf16.metadata["reconstruction_passed"] is True

    # 2. M7 unconstrained negative per_expert_scale preserves raw post-GELU activation sign
    m7 = models["M7"]
    with torch.no_grad():
        m7.model.layers[1].router.per_expert_scale.fill_(-1.25)
    ad_m7 = Gemma4MoEAdapter(m7, spec=build_synthetic_spec("M7", m7))
    internals = ad_m7.extract_neuron_internals([4, 11, 22, 33], layer=1)
    assert internals["routing_weights"] is not None
    assert np.any(internals["routing_weights"] < 0.0)
    summary_m7 = recorder.record_from_adapter(
        ad_m7, [4, 11, 22, 33], layer=1, lens_family="J", lens_answer_vector=u_a
    )
    assert summary_m7.metadata["has_negative_routing_weights"] is True
    triples = summary_m7.metadata["sign_triples"]
    raw_ga = internals["gated_activations"]
    rw = internals["routing_weights"]
    # For every routed neuron with raw_ga > 0 and rw < 0, gated_activation_sign MUST stay +1!
    neg_routed_pos_act = [i for i in range(len(raw_ga)) if raw_ga[i] > 1e-6 and rw[i] < -1e-6]
    assert len(neg_routed_pos_act) > 0
    for idx in neg_routed_pos_act:
        assert triples[idx].gated_activation_sign == 1

    # 3. M7 3-part additive outer-norm / layer_scalar / bias residual decomposition
    d = 16
    w_outer = np.linspace(0.7, 1.4, d)
    layer_scalar = 0.88
    bias_off = rng.standard_normal(d) * 0.02
    dz = rng.standard_normal(d) * 0.45
    # Build BF16 realized outer output delta
    z_nb = internals["down_proj"] @ internals["effective_activations"]
    z_0 = z_nb + bias_off
    z_1 = z_0 + dz

    def _bf16_outer(vec: np.ndarray) -> np.ndarray:
        t = torch.as_tensor(vec, dtype=torch.bfloat16)
        inv_r = torch.rsqrt(t.float().pow(2).mean() + 1e-6)
        w_t = torch.as_tensor(w_outer, dtype=torch.float32)
        return ((t.float() * inv_r * w_t) * layer_scalar).to(torch.bfloat16).double().numpy()

    realized_delta = _bf16_outer(z_1) - _bf16_outer(z_0)
    summary_decomp = recorder.record_local_contributions(
        pre_activations=internals["gated_activations"],
        down_proj_weight=internals["down_proj"],
        routing_weights=internals["routing_weights"],
        lens_answer_vector=u_a,
        path_labels=internals["path_labels"],
        neuron_ids=internals["neuron_ids"],
        outer_norm_scale=w_outer,
        layer_scalar=layer_scalar,
        bias_offset=bias_off,
        delta_write=dz,
        realized_outer_delta=realized_delta,
        model_id="M7",
        layer=1,
        lens_family="J",
    )
    decomp = summary_decomp.metadata["outer_residual_decomposition"]
    assert decomp["identity_max_abs_err"] < 1e-13
    assert decomp["res_bias_l2"] > 0.0
    assert decomp["res_norm_l2"] > 1e-4
    assert decomp["res_float_l2"] > 0.0
    assert decomp["actual_margin_err_nats"] <= decomp["bound_total_nats"] + 1e-12
    assert decomp["bound_total_nats"] <= decomp["bound_sum_parts_nats"] + 1e-12


def test_guarded_suffix_evaluator_enforces_addendum_a1_fp32_and_diagnostic_bf16_override() -> None:
    from causal_lenses.infrastructure.torchtpu_runtime import CausalReplayPrecisionError

    models = build_synthetic_wave1_models(seed_base=520)
    m7_bf16 = models["M7"].to(dtype=torch.bfloat16)
    spec = build_synthetic_spec("M7", m7_bf16)
    adapter = Gemma4MoEAdapter(m7_bf16, spec=spec)
    tokens = [4, 11, 18, 25]
    cap = adapter.capture_site(tokens, layer=1)

    evaluator = GuardedSuffixEvaluator(adapter)
    assert evaluator.causal_replay_precision.mode == "fp32_highest"

    # Fail-closed rejection of pure BF16 on discovery cell 100
    with pytest.raises(CausalReplayPrecisionError, match="W1A-0 RED"):
        evaluator.evaluate_cell_suffix(
            tokens,
            layer=1,
            token_position=-1,
            edited_write=cap["write_z"] + 0.1,
            donor_id="d1",
            recipient_id="r1",
            cell_bits="100",
            split="discovery",
            replay_cache=cap["replay_cache"],
        )

    # Diagnostic BF16 override succeeds on discovery cell 100
    logits_100 = evaluator.evaluate_cell_suffix(
        tokens,
        layer=1,
        token_position=-1,
        edited_write=cap["write_z"] + 0.1,
        donor_id="d1",
        recipient_id="r1",
        cell_bits="100",
        split="discovery",
        replay_cache=cap["replay_cache"],
        allow_diagnostic_bf16=True,
    )
    assert logits_100.shape == cap["clean_logits"].shape

    # Embargo remains CLOSED for cell 111 even when allow_diagnostic_bf16=True
    with pytest.raises(SealedTargetLeakageError):
        evaluator.evaluate_cell_suffix(
            tokens,
            layer=1,
            token_position=-1,
            edited_write=cap["write_z"] + 0.1,
            donor_id="d1",
            recipient_id="r1",
            cell_bits="111",
            split="discovery",
            replay_cache=cap["replay_cache"],
            allow_diagnostic_bf16=True,
        )
