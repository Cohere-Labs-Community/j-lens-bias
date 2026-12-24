"""Tests for §15 core interfaces, §3/§5 model matrix, §9 neuron metrics, & §10 MoE hybrids."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.stats import ortho_group

from causal_lenses import (
    CORE_INTERFACES,
    DatasetAdapter,
    EvidenceAuditor,
    ExperimentRunner,
    ExpertRecorder,
    Intervention,
    LensAdapter,
    ModelAdapter,
    NeuronRecorder,
    Predictor,
)
from causal_lenses.configs import load_provisional_config
from causal_lenses.experts.hybrids import ALL_CELL_BITS, build_moe_factorial_writes
from causal_lenses.models import ALL_MODELS, BASE_MODELS, CORE_MODELS, map_relative_layer
from causal_lenses.neurons.metrics import (
    compute_signed_distribution_stats,
    verify_neuron_write_reconstruction,
    verify_rotation_output_invariance,
)


def test_all_nine_core_interfaces_exported_and_abstract() -> None:
    expected = {
        ModelAdapter,
        LensAdapter,
        DatasetAdapter,
        Intervention,
        NeuronRecorder,
        ExpertRecorder,
        Predictor,
        ExperimentRunner,
        EvidenceAuditor,
    }
    assert len(CORE_INTERFACES) == 9
    assert set(CORE_INTERFACES) == expected
    for iface in CORE_INTERFACES:
        assert inspect.isabstract(iface), f"{iface.__name__} must be an abstract base class"


def test_model_matrix_matches_proposal_section3_and_section5() -> None:
    assert set(CORE_MODELS.keys()) == {"M1", "M2", "M3", "M4", "M5", "M6", "M7"}
    assert set(BASE_MODELS.keys()) == {"B1", "B3", "B5", "B6", "B7"}
    assert len(ALL_MODELS) == 12

    # Verify exact §5.3 anchors and §5.2 architecture sites
    assert (CORE_MODELS["M1"].early_anchor_layer, CORE_MODELS["M1"].late_anchor_layer) == (18, 24)
    assert (CORE_MODELS["M2"].early_anchor_layer, CORE_MODELS["M2"].late_anchor_layer) == (37, 49)
    assert (CORE_MODELS["M3"].early_anchor_layer, CORE_MODELS["M3"].late_anchor_layer) == (22, 30)
    assert (CORE_MODELS["M4"].early_anchor_layer, CORE_MODELS["M4"].late_anchor_layer) == (22, 30)
    assert (CORE_MODELS["M5"].early_anchor_layer, CORE_MODELS["M5"].late_anchor_layer) == (24, 32)
    assert (CORE_MODELS["M6"].early_anchor_layer, CORE_MODELS["M6"].late_anchor_layer) == (34, 46)
    assert (CORE_MODELS["M7"].early_anchor_layer, CORE_MODELS["M7"].late_anchor_layer) == (16, 22)

    assert CORE_MODELS["M4"].site.preserves_residual_branches == 4
    assert CORE_MODELS["M5"].site.has_per_layer_embeddings is True
    assert CORE_MODELS["M5"].site.post_ffn_norm is True
    assert CORE_MODELS["M7"].site.separate_routed_shared_norms is True
    assert CORE_MODELS["M7"].site.logit_softcap == 30.0
    assert sum(1 for m in CORE_MODELS.values() if m.is_moe) == 3
    assert sum(1 for m in CORE_MODELS.values() if not m.is_moe) == 4


def test_relative_depth_mapping_formula() -> None:
    assert map_relative_layer(18, 32) == 18
    assert map_relative_layer(24, 32) == 24
    assert map_relative_layer(18, 64) == 37
    assert map_relative_layer(24, 64) == 49
    assert map_relative_layer(24, 40) == 30
    assert map_relative_layer(24, 30) == 22


def test_neuron_reconstruction_cancellation_and_rotation_invariance() -> None:
    rng = np.random.default_rng(42)
    d_model, d_mlp = 32, 64
    b = rng.normal(size=d_mlp)
    w = rng.normal(size=(d_model, d_mlp))
    z = w @ b

    recon = verify_neuron_write_reconstruction(b, w, z)
    assert recon["passed"] is True
    assert recon["max_abs_err"] < 1e-12

    # Balanced opposing signs -> 100% cancellation, N_eff = N
    balanced = np.array([1.0, -1.0, 1.0, -1.0])
    stats = compute_signed_distribution_stats(balanced)
    assert stats.is_zero_mass is False
    assert stats.cancellation == pytest.approx(1.0)
    assert stats.concentration == pytest.approx(0.25)
    assert stats.n_eff == pytest.approx(4.0)
    assert stats.positive_fraction == pytest.approx(0.5)

    # Zero-mass handled explicitly
    zstats = compute_signed_distribution_stats(np.zeros(8))
    assert zstats.is_zero_mass is True
    assert zstats.cancellation is None
    assert zstats.n_eff is None

    # §9.7 Post-activation orthogonal rotation preserves model output exactly
    q = ortho_group.rvs(dim=d_mlp, random_state=7)
    batch_acts = rng.normal(size=(5, d_mlp))
    rot_report = verify_rotation_output_invariance(batch_acts, w, q)
    assert rot_report.passed is True
    assert rot_report.max_abs_write_diff < 1e-12
    assert rot_report.orthogonality_err < 1e-12


def test_moe_factorial_writes_exact_additive_and_dual_norm_decomposition() -> None:
    rng = np.random.default_rng(123)
    d = 16
    # Union of experts {0, 1, 2, 3}: recipient uses {0, 1}, donor uses {1, 2, 3}
    r_weights = {0: 0.6, 1: 0.4}
    d_weights = {1: 0.3, 2: 0.5, 3: 0.2}
    r_outs = {e: rng.normal(size=d) for e in range(4)}
    d_outs = {e: rng.normal(size=d) for e in range(4)}
    r_shared = rng.normal(size=d)
    d_shared = rng.normal(size=d)

    # Additive routed + shared (Qwen-style) -> GS, ES, and third difference vanish identically
    fac = build_moe_factorial_writes(
        recipient_weights=r_weights,
        donor_weights=d_weights,
        recipient_expert_outputs=r_outs,
        donor_expert_outputs=d_outs,
        recipient_shared=r_shared,
        donor_shared=d_shared,
    )
    assert set(fac.writes.keys()) == set(ALL_CELL_BITS)
    assert fac.additive_face_residual_gs < 1e-13
    assert fac.additive_face_residual_es < 1e-13
    assert fac.third_difference_norm < 1e-13

    # Reconstruct every cell z_abc - z_000 = a*dG + b*dE + c*dS + ab*dGE
    for code in ALL_CELL_BITS:
        a, b, c = int(code[0]), int(code[1]), int(code[2])
        expected = (
            fac.writes["000"]
            + a * fac.delta_g
            + b * fac.delta_e
            + c * fac.delta_s
            + (a * b) * fac.delta_ge
        )
        assert np.allclose(fac.writes[code], expected, atol=1e-13)

    # Gemma-style separate routed & shared RMS-like normalization still preserves additivity
    # between routed and shared paths BEFORE the final common norm
    def rms_norm(v: np.ndarray) -> np.ndarray:
        return v / (np.sqrt(np.mean(v * v)) + 1e-6)

    fac_dual = build_moe_factorial_writes(
        recipient_weights=r_weights,
        donor_weights=d_weights,
        recipient_expert_outputs=r_outs,
        donor_expert_outputs=d_outs,
        recipient_shared=r_shared,
        donor_shared=d_shared,
        routed_norm_fn=rms_norm,
        shared_norm_fn=rms_norm,
    )
    assert fac_dual.additive_face_residual_gs < 1e-13
    assert fac_dual.third_difference_norm < 1e-13

    # Missing union expert raises KeyError fail-closed
    with pytest.raises(KeyError, match="missing from union expert_outputs"):
        build_moe_factorial_writes(
            recipient_weights=r_weights,
            donor_weights=d_weights,
            recipient_expert_outputs={0: r_outs[0], 1: r_outs[1]},
            donor_expert_outputs=d_outs,
            recipient_shared=r_shared,
            donor_shared=d_shared,
        )


def test_provisional_config_marks_all_four_gates_awaiting_lock() -> None:
    cfg = load_provisional_config()
    assert cfg["status"] == "PROVISIONAL — AWAITING MAYANK LOCK"
    gates = cfg["pending_decision_gates"]
    assert len(gates) == 4
    for gate in gates.values():
        assert gate["status"] == "PROVISIONAL — AWAITING MAYANK LOCK"
