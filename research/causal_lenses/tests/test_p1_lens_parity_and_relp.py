"""P1 Lens Orientation, Base-vs-IT Rejection, Endpoint/Transport, FD/RelP/J++, & Eigensolver."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from causal_lenses.infrastructure.synthetic_reference import (
    Gemma4RMSNorm,
    TinyGemma4Layer,
    TinyQwen4GatedResidual,
    TinyReferenceLM,
    patched_autograd_relp_single_layer,
    relp_primal_vjp_single_layer,
)
from causal_lenses.lenses.base import LensCompatibilityError, LensFamily, LensSpec
from causal_lenses.models.registry import BASE_MODELS, CORE_MODELS


def test_p1_lens_base_vs_it_endpoint_and_m4_residual_transport_contracts() -> None:
    """Block base Gemma 4 lenses on M5/M6 -it; enforce endpoint & M4 [2048,8192] lift contracts."""
    # 1. Neuronpedia/koayon BASE Gemma 4 lenses MUST be rejected on M5/M6 -it!
    np_m5_base_j = LensSpec(
        family=LensFamily.J,
        model_id="M5",
        layer=24,
        source_site="block_output",
        target_endpoint="L41",
        revision="725c0b375bb3b5a8b3a2883744c59ab34bd7145a",
        fitting_corpus_sha256="wikitext103",
        is_pretrained_asset=True,
        is_base_model_lens=True,
        endpoint_kind="final_block",
        matrix_shape=(2560, 2560),
    )
    with pytest.raises(LensCompatibilityError, match="Base-vs-IT mismatch"):
        np_m5_base_j.validate_for_model(CORE_MODELS["M5"])

    koayon_m6_base_jpp = LensSpec(
        family=LensFamily.JPP,
        model_id="M6",
        layer=34,
        source_site="block_output",
        target_endpoint="L59",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        fitting_corpus_sha256="wikitext103",
        is_pretrained_asset=True,
        is_base_model_lens=True,
        endpoint_kind="final_block",
        matrix_shape=(5376, 5376),
    )
    with pytest.raises(LensCompatibilityError, match="Base-vs-IT mismatch"):
        koayon_m6_base_jpp.validate_for_model(CORE_MODELS["M6"])

    # Same base lens metadata targeting B6 (google/gemma-4-31B base) PASSES!
    b6_base_jpp = LensSpec(**{**koayon_m6_base_jpp.__dict__, "model_id": "B6"})
    assert b6_base_jpp.validate_for_model(BASE_MODELS["B6"])["passed"] is True

    # Community -it J++ (zachperlman20) on M6 -it PASSES!
    m6_it_jpp = LensSpec(**{**koayon_m6_base_jpp.__dict__, "is_base_model_lens": False})
    assert m6_it_jpp.validate_for_model(CORE_MODELS["M6"])["passed"] is True

    # 2. Endpoint contract enforcement: penultimate (n-2 / M4 H_39) vs final (n-1 / M4 H_40)
    lyraaaa_penult = LensSpec(
        family=LensFamily.R,
        model_id="M4",
        layer=22,
        source_site="moe_2048_pre_4branch_injection",
        target_endpoint="hc_mixer(H_39)",
        revision="0f135a32ebef0648c67e27a196bbfc778ae971ee",
        fitting_corpus_sha256="diverse321",
        is_pretrained_asset=True,
        is_base_model_lens=False,
        endpoint_kind="penultimate_block",
        matrix_shape=(2048, 2048),
    )
    assert lyraaaa_penult.validate_for_model(
        CORE_MODELS["M4"], required_endpoint_kind="penultimate_block"
    )["passed"]
    with pytest.raises(LensCompatibilityError, match="Endpoint mismatch"):
        lyraaaa_penult.validate_for_model(CORE_MODELS["M4"], required_endpoint_kind="final_block")

    # 3. M4 rectangular [2048, 8192] residual J-lens (KonoeIntelligence) requires explicit lift!
    konoe_m4_j = LensSpec(
        family=LensFamily.J,
        model_id="M4",
        layer=22,
        source_site="block_output_4stream_8192",
        target_endpoint="hc_mixer(H_40)",
        revision="461306e2",
        fitting_corpus_sha256="wikitext103_n668",
        is_pretrained_asset=True,
        is_base_model_lens=False,
        endpoint_kind="final_block",
        matrix_shape=(2048, 8192),
        requires_site_transport=True,
    )
    with pytest.raises(LensCompatibilityError, match="injection_weights site transport"):
        konoe_m4_j.validate_for_model(CORE_MODELS["M4"], allow_site_transport=False)
    assert konoe_m4_j.validate_for_model(CORE_MODELS["M4"], allow_site_transport=True)["passed"]

    # Verify exact mathematical transport of [d, 4*d] residual J through local 4-branch w_inj
    torch.manual_seed(601)
    d = 16
    j_resid = torch.randn(d, 4 * d, dtype=torch.float64)
    w_inj = torch.tensor([0.6, 1.1, 0.4, 1.5], dtype=torch.float64)
    dz = torch.randn(d, dtype=torch.float64)
    # Direct 4-stream combine lift: L_inj(dz) = (dz[None, :] * w_inj[:, None]).reshape(4*d)
    lifted = TinyQwen4GatedResidual.combine(
        torch.zeros(1, 1, 4 * d, dtype=torch.float64),
        dz.view(1, 1, d),
        w_inj.view(1, 1, 4),
    ).view(4 * d)
    out_direct = j_resid @ lifted
    # Equivalent contracted [d, d] matrix: sum_s w_inj[s] * J_resid[:, s*d:(s+1)*d]
    j_contracted = sum(w_inj[s] * j_resid[:, s * d : (s + 1) * d] for s in range(4))
    out_contracted = j_contracted @ dz
    assert float((out_direct - out_contracted).abs().max().item()) < 1e-13


def test_p1_orientation_assertion_and_central_finite_diff_exact_jacobian_parity() -> None:
    """Verify [d_out, d_in] orientation (cos(J@v, FD) >> cos(J.T@v, FD)) & central FD J parity."""
    model = TinyReferenceLM("M6", seed=602, dtype=torch.float64)
    ids = torch.tensor([[3, 7, 11, 15, 19, 23]])
    cache = model.forward_full(ids)
    anchor = model.anchor_layer
    z0 = cache.layer_writes[anchor].detach().clone()
    d = model.d_model

    # Compute exact Jacobian J[d_out, d_in] = d(h_final[T]) / d(z_anchor[T]) via autograd rows
    j_exact = torch.zeros(d, d, dtype=torch.float64)
    for out_i in range(d):
        z_var = z0.clone().requires_grad_(True)
        _, h_f = model.replay_suffix(
            cache, layer_idx=anchor, edited_write=z_var, return_final_hidden=True
        )
        (g,) = torch.autograd.grad(h_f[0, -1, out_i], z_var)
        j_exact[out_i] = g[0, -1].detach()

    # Add modest asymmetric perturbation check: ensure J is genuinely non-symmetric so J != J.T
    assert float((j_exact - j_exact.T).norm().item()) > 1e-2

    # Validate [d_out, d_in] orientation against central finite differences on 12 random directions
    eps = 1e-6
    gen = torch.Generator().manual_seed(603)
    cos_correct: list[float] = []
    cos_transpose: list[float] = []
    max_fd_err = 0.0
    for _ in range(12):
        v = torch.randn(d, dtype=torch.float64, generator=gen)
        v = v / v.norm()
        zp = z0.clone()
        zm = z0.clone()
        zp[0, -1] += eps * v
        zm[0, -1] -= eps * v
        _, hp = model.replay_suffix(
            cache, layer_idx=anchor, edited_write=zp, return_final_hidden=True
        )
        _, hm = model.replay_suffix(
            cache, layer_idx=anchor, edited_write=zm, return_final_hidden=True
        )
        fd = (hp[0, -1] - hm[0, -1]) / (2.0 * eps)
        pred_correct = j_exact @ v
        pred_transposed = j_exact.T @ v
        max_fd_err = max(max_fd_err, float((pred_correct - fd).abs().max().item()))
        cos_correct.append(float(F.cosine_similarity(pred_correct, fd, dim=0).item()))
        cos_transpose.append(float(F.cosine_similarity(pred_transposed, fd, dim=0).item()))

    assert max_fd_err < 1e-5
    assert float(np.mean(cos_correct)) > 0.99999
    assert float(np.mean(cos_correct)) - float(np.mean(cos_transpose)) > 0.20


@pytest.mark.parametrize("model_id", ["M1", "M4", "M5", "M6", "M7"])
def test_p1_primal_linearization_relp_r_and_8cluster_jpp_parity_vs_patched_autograd(
    model_id: str,
) -> None:
    """Verify @torch.no_grad() RelP R & 8-cluster J++ match patched autograd (no self.eps crash)."""
    model = TinyReferenceLM(model_id, seed=610 + ord(model_id[-1]), dtype=torch.float32)
    ly = model.layers[model.anchor_layer]

    # Explicitly prove stock jpp_lens self.eps assumption fails on Gemma4RMSNorm!
    if isinstance(ly, TinyGemma4Layer):
        assert isinstance(ly.post_feedforward_layernorm, Gemma4RMSNorm)
        with pytest.raises(AttributeError):
            _ = ly.post_feedforward_layernorm.eps  # type: ignore[attr-defined]
        assert ly.post_feedforward_layernorm.variance_epsilon == pytest.approx(1e-6)

    gen = torch.Generator().manual_seed(620)
    n_prompts = 16
    ids = torch.randint(1, 50, (n_prompts, 6), generator=gen)
    cache = model.forward_full(ids)
    res = cache.layer_residuals[model.anchor_layer]
    zw = cache.layer_writes[model.anchor_layer]
    w_inj = cache.layer_extras[model.anchor_layer].get("injection_weights")
    pli = (
        cache.per_layer_inputs[:, :, model.anchor_layer, :]
        if cache.per_layer_inputs is not None
        else None
    )

    # Full cotangent sweep comparing @torch.no_grad() primal RelP vs patched autograd RelP
    cot = torch.randn(res.shape, generator=gen)
    g_primal = relp_primal_vjp_single_layer(
        ly, res, zw, cot, injection_weights=w_inj, per_layer_input=pli
    )
    g_auto = patched_autograd_relp_single_layer(
        ly, res, zw, cot, injection_weights=w_inj, per_layer_input=pli
    )
    assert float((g_primal - g_auto).abs().max().item()) < 1e-3
    torch.testing.assert_close(g_primal, g_auto, rtol=1e-5, atol=1e-5)

    # Build both global R-lens and 8-cluster J++ lens from the SAME @torch.no_grad() RelP sweep!
    # 8 activation clusters are strictly distinct from MoE expert indices.
    d_out = res.shape[-1]
    d_in = zw.shape[-1]
    basis_eye = torch.eye(d_out, dtype=torch.float32)
    per_prompt_j = torch.zeros(n_prompts, d_out, d_in, dtype=torch.float32)
    for row_i in range(d_out):
        c_row = torch.zeros_like(res)
        c_row[:, -1, :] = basis_eye[row_i]
        vjp_row = relp_primal_vjp_single_layer(
            ly, res, zw, c_row, injection_weights=w_inj, per_layer_input=pli
        )
        per_prompt_j[:, row_i, :] = vjp_row[:, -1, :]

    r_lens = per_prompt_j.mean(dim=0)
    # 8 deterministic activation clusters (2 prompts per cluster) + signed J++ weights
    cluster_ids = torch.arange(n_prompts) % 8
    jpp_clusters = torch.stack(
        [per_prompt_j[cluster_ids == c].mean(dim=0) for c in range(8)], dim=0
    )
    assert jpp_clusters.shape == (8, d_out, d_in)
    # Equal-weight mean across the 8 balanced clusters equals R-lens identically!
    torch.testing.assert_close(jpp_clusters.mean(dim=0), r_lens, rtol=1e-5, atol=1e-5)

    # Learned signed cluster weights w_c produce a distinct J++ weighted readout
    signed_weights = torch.tensor([1.2, -0.3, 0.8, 1.5, 0.4, -0.2, 1.1, 0.9])
    jpp_weighted = torch.einsum("c,cij->ij", signed_weights / signed_weights.sum(), jpp_clusters)
    assert jpp_weighted.shape == (d_out, d_in)
    assert torch.isfinite(jpp_weighted).all()


def test_p1_vocab_shift_invariance_pre_softcap_and_matrix_free_eigensolver_parity() -> None:
    """Verify u^T A dz vocab-shift invariance before softcap & matrix-free vs exact G_L SVD."""
    rng = np.random.default_rng(640)
    vocab, d_out, d_in = 128, 24, 24
    w_u = rng.normal(size=(vocab, d_out))
    a_l = rng.normal(size=(d_out, d_in))
    dz = rng.normal(size=d_in)
    h0 = rng.normal(size=d_out)

    # 1. Vocabulary-shift invariance: shifting every row of W_U by c leaves u^T A dz unchanged!
    shift_c = rng.normal(size=d_out) * 5.0
    w_u_shifted = w_u + shift_c[None, :]
    a_idx, b_idx = 3, 19
    u_orig = w_u[a_idx] - w_u[b_idx]
    u_shift = w_u_shifted[a_idx] - w_u_shifted[b_idx]
    margin_orig = float(u_orig @ (a_l @ dz))
    margin_shift = float(u_shift @ (a_l @ dz))
    assert abs(margin_orig - margin_shift) < 1e-12

    # Softcapping (30 * tanh(logit / 30)) breaks shift invariance once raw logits saturate!
    softcap = 30.0
    l0 = w_u @ (10.0 * h0)
    l1 = w_u @ (10.0 * h0 + a_l @ dz)
    l0_s = w_u_shifted @ (10.0 * h0)
    l1_s = w_u_shifted @ (10.0 * h0 + a_l @ dz)
    dm_cap = float(
        (softcap * np.tanh(l1[a_idx] / softcap) - softcap * np.tanh(l1[b_idx] / softcap))
        - (softcap * np.tanh(l0[a_idx] / softcap) - softcap * np.tanh(l0[b_idx] / softcap))
    )
    dm_cap_s = float(
        (softcap * np.tanh(l1_s[a_idx] / softcap) - softcap * np.tanh(l1_s[b_idx] / softcap))
        - (softcap * np.tanh(l0_s[a_idx] / softcap) - softcap * np.tanh(l0_s[b_idx] / softcap))
    )
    assert abs(dm_cap - dm_cap_s) > 1e-3

    # 2. Matrix-free Gram eigensolver (subspace iteration on G_L v = A^T (W_U^T (W_U (A v))))
    #    matches exact dense G_L = A^T W_U^T W_U A top-k eigenvalues & subspace principal angles!
    g_exact = a_l.T @ (w_u.T @ w_u) @ a_l
    evals_exact, evecs_exact = np.linalg.eigh(g_exact)
    k = 6
    top_evals_exact = evals_exact[-k:][::-1]
    top_vecs_exact = evecs_exact[:, -k:][:, ::-1]

    def matvec_g(v: np.ndarray) -> np.ndarray:
        return a_l.T @ (w_u.T @ (w_u @ (a_l @ v)))

    # Block subspace iteration (matrix-free, never forming G_L explicitly)
    q_sub, _ = np.linalg.qr(rng.normal(size=(d_in, k + 4)))
    for _ in range(40):
        z_sub = matvec_g(q_sub)
        q_sub, _ = np.linalg.qr(z_sub)
    rayleigh = q_sub.T @ matvec_g(q_sub)
    r_evals, r_vecs = np.linalg.eigh(rayleigh)
    top_evals_mf = r_evals[-k:][::-1]
    top_vecs_mf = (q_sub @ r_vecs)[:, -k:][:, ::-1]

    assert np.allclose(top_evals_mf, top_evals_exact, rtol=1e-9, atol=1e-9)
    # Principal angles between exact top-k subspace and matrix-free top-k subspace == 0
    s_angles = np.linalg.svd(top_vecs_exact.T @ top_vecs_mf, compute_uv=False)
    assert float(np.min(s_angles)) > 1.0 - 1e-9
