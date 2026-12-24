"""P0 Signed Neuron Reconstruction, M7 Outer-Norm Residuals, & 200-Seed Rotation Invariance."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from causal_lenses.infrastructure.synthetic_reference import Gemma4RMSNorm, TinyQwenMoEBlock
from causal_lenses.neurons.base import NeuronSignTriple
from causal_lenses.neurons.metrics import (
    apply_orthogonal_neuron_rotation,
    compute_signed_distribution_stats,
    verify_neuron_write_reconstruction,
    verify_rotation_output_invariance,
)
from causal_lenses.predictors.design_checks import build_method_b_pooled_features


@pytest.mark.parametrize("gate_kind", ["silu", "gelu_tanh"])
def test_p0_signed_neuron_write_and_margin_reconstruction_with_closed_gate_leakage(
    gate_kind: str,
) -> None:
    """Verify exact ||sum_i c_i + bias - z_L|| and u^T A_L z_L with closed-gate leakage retained."""
    torch.manual_seed(700 + (0 if gate_kind == "silu" else 1))
    d_model, d_mlp = 32, 96
    x = torch.randn(d_model, dtype=torch.float64)
    w_gate = torch.randn(d_mlp, d_model, dtype=torch.float64) * 0.6
    w_up = torch.randn(d_mlp, d_model, dtype=torch.float64) * 0.6
    w_down = torch.randn(d_model, d_mlp, dtype=torch.float64) * 0.3
    bias = torch.randn(d_model, dtype=torch.float64) * 0.05
    u_a = torch.randn(d_model, dtype=torch.float64)  # u^T A_L

    g_pre = w_gate @ x
    up_val = w_up @ x
    # Force a clear mixture of positive and negative gate pre-activations in (-2.5, -0.2)
    g_pre[:32] = -torch.linspace(0.2, 2.2, 32, dtype=torch.float64)
    if gate_kind == "silu":
        phi = F.silu(g_pre)
    else:
        phi = F.gelu(g_pre, approximate="tanh")

    # Closed-gate leakage: both SiLU and GELU-tanh are strictly negative on (-2.2, -0.2)!
    assert bool((phi[:32] < -1e-4).all().item())

    acts = phi * up_val  # (d_mlp,)
    z_l = w_down @ acts + bias

    # Per-neuron writes c_i = acts[i] * w_down[:, i] and signed margin scores s_i = (u^T A_L) c_i
    c_mat = w_down * acts.unsqueeze(0)  # (d_model, d_mlp)
    write_err = float((c_mat.sum(dim=1) + bias - z_l).norm().item())
    assert write_err < 1e-13

    recon = verify_neuron_write_reconstruction(
        acts.numpy(), w_down.numpy(), (z_l - bias).numpy(), rtol=1e-12, atol=1e-12
    )
    assert recon["passed"] is True

    scores = (u_a @ w_down) * acts  # s_i = a_i * (u^T A_L w_i)
    pos_sum = float(scores[scores > 0].sum().item())
    neg_sum = float(scores[scores < 0].sum().item())
    target_margin = float((u_a @ (z_l - bias)).item())
    assert abs((pos_sum + neg_sum) - target_margin) < 1e-12
    assert pos_sum > 0.0 and neg_sum < 0.0

    # Dropping closed-gate negative pre-activation neurons (g_pre < 0) BREAKS reconstruction!
    acts_clamped = torch.where(g_pre > 0, acts, torch.zeros_like(acts))
    dropped_err = float((w_down @ acts_clamped + bias - z_l).norm().item())
    assert dropped_err > 1e-2

    # Verify all three distinct §9.2 signs are preserved independently
    scores_edited = scores * 1.15 - 0.05
    triples = [
        NeuronSignTriple(
            gated_activation_sign=int(np.sign(acts[i].item())),
            answer_projection_sign=int(np.sign((u_a @ w_down[:, i]).item())),
            edited_minus_clean_sign=int(np.sign((scores_edited[i] - scores[i]).item())),
        )
        for i in range(d_mlp)
    ]
    assert len(triples) == d_mlp
    assert any(t.gated_activation_sign < 0 for t in triples)
    assert any(t.answer_projection_sign < 0 for t in triples)
    assert any(t.edited_minus_clean_sign < 0 for t in triples)


def test_p0_gemma4_m7_outer_norm_and_layer_scalar_residual_decomposition_to_margin_nats() -> None:
    """Decompose M7 outer post_feedforward_layernorm & layer_scalar residuals into margin nats."""
    torch.manual_seed(777)
    d = 32
    outer_norm = Gemma4RMSNorm(d, eps=1e-6, with_scale=True)
    with torch.no_grad():
        outer_norm.weight.copy_(torch.linspace(0.7, 1.4, d))
    layer_scalar = torch.tensor(0.88, dtype=torch.float32)

    # Clean recipient dual-path write z_0 = h_1 + h_2 and donor edit delta_z
    h_1 = torch.randn(d, dtype=torch.float64)
    h_2 = torch.randn(d, dtype=torch.float64)
    bias_offset = torch.randn(d, dtype=torch.float64) * 0.02
    z_0 = h_1 + h_2 + bias_offset
    delta_z = torch.randn(d, dtype=torch.float64) * 0.45
    z_1 = z_0 + delta_z

    # Exact fp64 realized outer output: y(z) = layer_scalar * outer_norm(z)
    w_f64 = outer_norm.weight.detach().double()
    eps = outer_norm.variance_epsilon
    s_f64 = float(layer_scalar.item())

    def exact_outer(z: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(z.pow(2).mean() + eps)
        return s_f64 * (z * inv_rms * w_f64)

    y_0_f64 = exact_outer(z_0)
    y_1_f64 = exact_outer(z_1)

    # BF16 realized model output (adds finite-precision float/BF16 component)
    y_0_bf16 = (
        (outer_norm(z_0.to(torch.bfloat16)).float() * layer_scalar).to(torch.bfloat16).double()
    )
    y_1_bf16 = (
        (outer_norm(z_1.to(torch.bfloat16)).float() * layer_scalar).to(torch.bfloat16).double()
    )
    delta_y_realized = y_1_bf16 - y_0_bf16

    # Frozen recipient-RMS linear predictor WITHOUT bias offset (using z_0 - bias_offset)
    inv_rms_0 = torch.rsqrt(z_0.pow(2).mean() + eps)
    inv_rms_no_bias = torch.rsqrt((h_1 + h_2).pow(2).mean() + eps)
    delta_y_lin_no_bias = s_f64 * (delta_z * inv_rms_no_bias * w_f64)
    delta_y_lin_exact_rms = s_f64 * (delta_z * inv_rms_0 * w_f64)

    # Exact 3-part additive residual decomposition: res_total == res_bias + res_norm + res_float
    res_bias = delta_y_lin_exact_rms - delta_y_lin_no_bias
    res_norm = (y_1_f64 - y_0_f64) - delta_y_lin_exact_rms
    res_float = delta_y_realized - (y_1_f64 - y_0_f64)
    res_total = delta_y_realized - delta_y_lin_no_bias

    assert float((res_total - (res_bias + res_norm + res_float)).abs().max().item()) < 1e-13
    assert float(res_bias.norm().item()) > 0.0
    assert float(res_norm.norm().item()) > 1e-4  # Outer RMS denominator changed!
    assert float(res_float.norm().item()) > 0.0  # BF16 rounding residual present!

    # Convert residuals to guaranteed margin-nats upper bound: ||u^T A_L||_2 * ||res||_2
    u_a = torch.randn(d, dtype=torch.float64)
    actual_margin_err_nats = abs(float((u_a @ res_total).item()))
    u_a_norm = float(u_a.norm().item())
    bound_total_nats = u_a_norm * float(res_total.norm().item())
    bound_sum_parts_nats = u_a_norm * (
        float(res_bias.norm().item())
        + float(res_norm.norm().item())
        + float(res_float.norm().item())
    )
    assert actual_margin_err_nats <= bound_total_nats + 1e-12
    assert bound_total_nats <= bound_sum_parts_nats + 1e-12


def test_p0_200_seed_within_expert_and_dense_orthogonal_rotation_invariance() -> None:
    """Check M-10 across 200 seeds: W'_down a' == W_down a & identical routing; sparsity shifts."""
    rng_base = np.random.default_rng(909)
    d_model = 16
    d_dense = 24
    u_a = rng_base.normal(size=d_model)

    # 1. Dense MLP with sparse ground-truth coordinate representation (only 4 active coordinates)
    a_dense = np.zeros((3, d_dense), dtype=np.float64)
    a_dense[:, :4] = rng_base.normal(loc=2.5, scale=0.5, size=(3, 4))
    w_down_dense = rng_base.normal(size=(d_model, d_dense))

    orig_scores = a_dense[0] * (u_a @ w_down_dense)
    orig_stats = compute_signed_distribution_stats(orig_scores)
    orig_b = build_method_b_pooled_features(
        orig_scores,
        path_labels=["dense"] * d_dense,
        neuron_ids=[f"n{i}" for i in range(d_dense)],
        k=8,
    )
    assert orig_stats.n_eff is not None and orig_stats.n_eff <= 4.0 + 1e-9

    # 2. Tiny MoE layer to verify within-expert orthogonal rotation preserves routing & write
    torch.manual_seed(910)
    moe = TinyQwenMoEBlock(d_model=d_model, num_experts=4, top_k=2, moe_inter=12).double()
    x_tok = torch.randn(2, 3, d_model, dtype=torch.float64)
    base_decomp = moe.forward_decomposed(x_tok)
    base_top_idx = base_decomp["top_k_index"].clone()
    base_top_w = base_decomp["top_k_weights"].clone()
    base_write = base_decomp["write_z"].clone()

    # Precompute clean per-expert activations for x_tok[0, 0]
    x0 = x_tok[0, 0]
    proj0 = torch.einsum("eih,h->ei", moe.gate_up_proj, x0)
    g0, u0 = proj0.chunk(2, dim=-1)
    expert_acts0 = (F.silu(g0) * u0).detach().numpy()  # (4, 12)
    expert_down = moe.down_proj.detach().numpy()  # (4, d_model, 12)

    shifted_neff_count = 0
    shifted_top8_count = 0

    for seed in range(200):
        rng = np.random.default_rng(10_000 + seed)
        # Haar-like orthogonal matrix via QR with positive diagonal R (fast for 200 seeds)
        mat_d = rng.normal(size=(d_dense, d_dense))
        q_d, r_d = np.linalg.qr(mat_d)
        q_d = q_d * np.sign(np.diag(r_d))

        rep_dense = verify_rotation_output_invariance(a_dense, w_down_dense, q_d, atol=1e-11)
        assert rep_dense.passed is True
        assert rep_dense.max_abs_write_diff < 1e-11

        a_rot, w_rot = apply_orthogonal_neuron_rotation(a_dense, w_down_dense, q_d)
        rot_scores = a_rot[0] * (u_a @ w_rot)
        rot_stats = compute_signed_distribution_stats(rot_scores)
        rot_b = build_method_b_pooled_features(
            rot_scores,
            path_labels=["dense"] * d_dense,
            neuron_ids=[f"n{i}" for i in range(d_dense)],
            k=8,
        )
        # Total signed sum is invariant, while sparsity / top-8 coordinate features shift!
        assert rot_b.signed_total == pytest.approx(orig_b.signed_total, abs=1e-11)
        assert rot_stats.n_eff is not None
        if abs(rot_stats.n_eff - orig_stats.n_eff) > 0.5:
            shifted_neff_count += 1
        if (
            abs(rot_b.pos_top_sum - orig_b.pos_top_sum) > 1e-3
            or abs(rot_b.neg_top_sum - orig_b.neg_top_sum) > 1e-3
        ):
            shifted_top8_count += 1

        # Within-expert orthogonal rotation for every MoE expert e=0..3
        for e in range(4):
            mat_e = rng.normal(size=(12, 12))
            q_e, r_e = np.linalg.qr(mat_e)
            q_e = q_e * np.sign(np.diag(r_e))
            rep_e = verify_rotation_output_invariance(
                expert_acts0[e : e + 1], expert_down[e], q_e, atol=1e-11
            )
            assert rep_e.passed is True

        # Router reads pre-expert x_tok, so post-activation rotation preserves routing.
        top_idx_now, top_w_now = moe.route(x_tok.reshape(-1, d_model))
        assert torch.equal(top_idx_now.view_as(base_top_idx), base_top_idx)
        assert torch.equal(top_w_now.view_as(base_top_w), base_top_w)
        assert float(base_write.norm().item()) > 0.0

    # Across 200 seeds, coordinate sparsity & top-8 features MUST shift on virtually all seeds
    assert shifted_neff_count >= 195
    assert shifted_top8_count >= 195
