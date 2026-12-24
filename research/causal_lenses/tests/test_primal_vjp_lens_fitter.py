"""Synthetic CPU tests for primal-linearization VJP lens fitter, RelP, J++ & strict loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from causal_lenses.lenses.base import LensFamily
from causal_lenses.lenses.fitter import PrimalLinearizationLensFitter
from causal_lenses.lenses.loader import (
    TRACK1_PRETRAINED_LENS_CATALOG,
    LensCompatibilityError,
    LensVerificationError,
    compose_qwen4_residual_lens_with_injection,
    load_validated_pretrained_lens,
    validate_pretrained_lens_attachment,
    verify_finite_difference_jacobian,
    verify_lens_orientation,
    verify_relp_conservation_and_consistency,
)
from causal_lenses.lenses.primal_vjp import PrimalLinearizationEngine
from causal_lenses.models.adapters import (
    BaseTorchModelAdapter,
    Gemma4DenseAdapter,
    Gemma4MoEAdapter,
    Qwen4MoEAdapter,
    Qwen35DenseAdapter,
    Qwen35MoEAdapter,
    build_synthetic_spec,
)
from causal_lenses.models.components import GatedMLP, Gemma4RMSNorm, Qwen35RMSNorm
from causal_lenses.models.registry import BASE_MODELS, CORE_MODELS
from causal_lenses.models.synthetic import (
    SyntheticGemma4MoECausalLM,
    SyntheticGemma4MoEConfig,
    SyntheticQwen4CausalLM,
    SyntheticQwen4Config,
    SyntheticQwen35CausalLM,
    SyntheticQwen35Config,
    build_synthetic_wave1_models,
)


def _autograd_jacobian_wrt_z(
    adapter: BaseTorchModelAdapter,
    prompt_tokens: list[int],
    *,
    layer: int,
    readout_position: int = -1,
    source_position: int | None = None,
    target_endpoint: str = "final",
    include_final_norm: bool = True,
) -> torch.Tensor:
    """Reference exact Jacobian via torch.autograd.functional.jacobian for parity tests."""
    engine = PrimalLinearizationEngine(adapter)
    ids = torch.tensor([prompt_tokens], dtype=torch.long, device=adapter.device)
    seq_len = int(ids.shape[1])
    read_pos = seq_len + readout_position if readout_position < 0 else readout_position
    src_pos = (
        read_pos
        if source_position is None
        else (seq_len + source_position if source_position < 0 else source_position)
    )
    target_idx = engine._resolve_target_layer(target_endpoint)
    arch = engine.arch_family
    bb = adapter.backbone

    cap = adapter.capture_site(prompt_tokens, layer=layer, token_position=src_pos)
    z0 = torch.as_tensor(cap["write_z"], dtype=torch.float32, device=adapter.device)

    def _fn(z_vec: torch.Tensor) -> torch.Tensor:
        if arch in {"qwen35_dense", "qwen35_moe"}:
            h = bb.embed_tokens(ids).float()
            for i in range(layer):
                h = bb.layers[i](h)
            blk = bb.layers[layer]
            pa = blk.forward_attention(h)
            z_full = blk.mlp(blk.post_attention_layernorm(pa))
            mask = torch.zeros_like(z_full)
            mask[0, src_pos] = 1.0
            z_edit = z_full * (1.0 - mask) + z_vec.view(1, 1, -1) * mask
            h = pa + z_edit
            for i in range(layer + 1, target_idx + 1):
                h = bb.layers[i](h)
            out = bb.norm(h) if include_final_norm else h
            return out[0, read_pos]

        if arch == "qwen4_moe":
            hc_c = int(bb.hyper_connection_mixer.hc_count)
            h = bb.embed_tokens(ids).float().repeat(1, 1, hc_c)
            for i in range(layer):
                h = bb.layers[i](h, input_ids=ids)
            blk = bb.layers[layer]
            pa = blk.forward_attention_and_ple(h, input_ids=ids)
            m_in, hh_m, _ = blk.mlp_hyper_connection.select(pa)
            w_m = blk.mlp_hyper_connection.injection_weights(hh_m)
            z_full = blk.mlp(m_in)
            mask = torch.zeros_like(z_full)
            mask[0, src_pos] = 1.0
            z_edit = z_full * (1.0 - mask) + z_vec.view(1, 1, -1) * mask
            h = blk.mlp_hyper_connection.combine(pa, w_m, z_edit)
            for i in range(layer + 1, target_idx + 1):
                h = bb.layers[i](h, input_ids=ids)
            mixed = bb.hyper_connection_mixer(h)
            assert isinstance(mixed, torch.Tensor)
            return mixed[0, read_pos]

        if arch == "gemma4_moe":
            h = (bb.embed_tokens(ids) * float(bb.embed_scale)).float()
            for i in range(layer):
                h = bb.layers[i](h)
            blk = bb.layers[layer]
            pa = blk.forward_attention(h)
            _, _, z_full, _ = blk.compute_dual_paths(pa)
            mask = torch.zeros_like(z_full)
            mask[0, src_pos] = 1.0
            z_edit = z_full * (1.0 - mask) + z_vec.view(1, 1, -1) * mask
            h = blk.finish_from_write(pa, z_edit)
            for i in range(layer + 1, target_idx + 1):
                h = bb.layers[i](h)
            out = bb.norm(h) if include_final_norm else h
            return out[0, read_pos]

        if arch == "gemma4_dense":
            inputs_embeds = (bb.embed_tokens(ids) * float(bb.embed_scale)).float()
            pli_all = bb.compute_per_layer_inputs(ids, inputs_embeds)
            shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            h = inputs_embeds
            for i in range(layer):
                pli = pli_all[:, :, i, :] if pli_all is not None else None
                h = bb.layers[i](h, per_layer_input=pli, shared_kv_states=shared_kv)
            blk = bb.layers[layer]
            pa = blk.forward_attention(h, shared_kv_states=shared_kv)
            z_full = blk.mlp(blk.pre_feedforward_layernorm(pa))
            mask = torch.zeros_like(z_full)
            mask[0, src_pos] = 1.0
            z_edit = z_full * (1.0 - mask) + z_vec.view(1, 1, -1) * mask
            pli_l = pli_all[:, :, layer, :] if pli_all is not None else None
            h = blk.finish_from_write(pa, z_edit, per_layer_input=pli_l)
            for i in range(layer + 1, target_idx + 1):
                pli = pli_all[:, :, i, :] if pli_all is not None else None
                h = bb.layers[i](h, per_layer_input=pli, shared_kv_states=shared_kv)
            out = bb.norm(h) if include_final_norm else h
            return out[0, read_pos]

        raise RuntimeError(f"Unsupported arch={arch!r}")

    return torch.autograd.functional.jacobian(_fn, z0)


@pytest.mark.parametrize(
    ("model_id", "layer", "target_endpoint"),
    [
        ("M1", 1, "final"),
        ("M3", 1, "final"),
        ("M4", 1, "final"),
        ("M4", 1, "penultimate"),
        ("M7", 1, "final"),
        ("M5", 2, "final"),  # pre-KV-sharing anchor
        ("M5", 4, "final"),  # inside KV-reuse zone
        ("M6", 1, "final"),
    ],
)
def test_primal_vjp_exact_j_lens_matches_autograd_and_finite_differences(
    model_id: str, layer: int, target_endpoint: str
) -> None:
    models = build_synthetic_wave1_models(seed_base=500)
    m = models[model_id]
    spec = build_synthetic_spec(model_id, m)
    adapter_cls = {
        "M1": Qwen35DenseAdapter,
        "M3": Qwen35MoEAdapter,
        "M4": Qwen4MoEAdapter,
        "M5": Gemma4DenseAdapter,
        "M6": Gemma4DenseAdapter,
        "M7": Gemma4MoEAdapter,
    }[model_id]
    adapter = adapter_cls(m, spec=spec)
    tokens = [5, 13, 22, 37]

    # Use small cotangent_chunk_size=6 (< d=16) to exercise multi-chunk cotangent sweeps!
    engine = PrimalLinearizationEngine(adapter, cotangent_chunk_size=6)
    cache = engine.run_primal(tokens, target_endpoint=target_endpoint, include_final_norm=True)
    jacs, sweeps = engine.compute_full_jacobians_from_cache(
        cache, readout_position=-1, rules="true", layers=[layer]
    )
    assert sweeps == 3  # ceil(16 / 6) = 3 batched cotangent sweeps
    j_vjp = jacs[layer]

    # 1. Exact match against torch.autograd.functional.jacobian
    j_auto = _autograd_jacobian_wrt_z(
        adapter,
        tokens,
        layer=layer,
        readout_position=-1,
        target_endpoint=target_endpoint,
        include_final_norm=True,
    )
    max_abs = float((j_vjp - j_auto).abs().max().item())
    assert max_abs < 1e-4, f"{model_id} L{layer} ({target_endpoint}) max_abs={max_abs:.3e}"

    # 2. Exact match against central finite differences away from routing boundaries
    fd_rep = verify_finite_difference_jacobian(
        adapter,
        tokens,
        layer=layer,
        j_matrix=j_vjp.cpu().numpy(),
        target_endpoint=target_endpoint,
        include_final_norm=True,
        n_probes=6,
        eps=1e-4,
        min_cosine=0.999,
    )
    assert fd_rep["n_routing_stable"] >= 4
    assert fd_rep["passed"] is True
    assert fd_rep["cosine"] > 0.9995

    # 3. Orientation check: published J beats transpose control by a wide margin
    rng = np.random.default_rng(12)
    probes = rng.standard_normal((12, 16))
    refs = probes @ j_auto.cpu().numpy().T
    ori = verify_lens_orientation(j_vjp.cpu().numpy(), probes, refs, min_margin=0.05)
    assert ori["cos_published"] > 0.9999
    assert ori["cos_published"] > ori["cos_transpose"] + 0.05

    # Deliberately transposed matrix MUST fail orientation guard
    with pytest.raises(LensVerificationError, match="Orientation verification failed"):
        verify_lens_orientation(j_vjp.cpu().numpy().T, probes, refs, min_margin=0.05)


def test_cross_position_jacobian_and_m5_kv_reuse_zero_relp_attention() -> None:
    models = build_synthetic_wave1_models(seed_base=520)
    adapter_m5 = Gemma4DenseAdapter(models["M5"], spec=build_synthetic_spec("M5", models["M5"]))
    tokens = [4, 9, 17, 26, 39]
    engine = PrimalLinearizationEngine(adapter_m5, cotangent_chunk_size=8)
    cache = engine.run_primal(tokens, target_endpoint="final", include_final_norm=True)

    # Pre-KV-sharing layer L2 -> final pos 4 from earlier pos 1: NONZERO cross-position Jacobian!
    j_pre_vjp, _ = engine.compute_full_jacobians_from_cache(
        cache, readout_position=4, source_position=1, rules="true", layers=[2]
    )
    j_pre_auto = _autograd_jacobian_wrt_z(
        adapter_m5, tokens, layer=2, readout_position=4, source_position=1
    )
    assert float((j_pre_vjp[2] - j_pre_auto).abs().max().item()) < 1e-4
    assert float(j_pre_vjp[2].abs().max().item()) > 1e-3

    # KV-reuse layer L4 -> final pos 4 from earlier pos 1: EXACT ZERO cross-position flow!
    for rules in ("true", "relp"):
        j_reuse, _ = engine.compute_full_jacobians_from_cache(
            cache, readout_position=4, source_position=1, rules=rules, layers=[4]
        )
        assert float(j_reuse[4].abs().max().item()) == 0.0


def test_relp_conservation_and_autograd_oracle_consistency() -> None:
    torch.manual_seed(77)
    x = torch.randn(5, 16)
    cots = torch.randn(8, 5, 16)

    # 1. Qwen3.5 SwiGLU + zero-centered Qwen35RMSNorm
    q_norm = Qwen35RMSNorm(16)
    q_norm.weight.data.uniform_(-0.2, 0.2)
    q_mlp = GatedMLP(16, 24, activation="silu")
    q_rep = verify_relp_conservation_and_consistency(q_mlp, q_norm, x, cots, relp_beta=0.5)
    assert q_rep["passed"] is True
    assert q_rep["mlp_conservation_err"] < 1e-5
    assert q_rep["full_conservation_err"] < 1e-5
    assert q_rep["oracle_max_abs_err"] < 1e-5

    # 2. Gemma 4 GeGLU + Gemma4RMSNorm (self.variance_epsilon, multiplicative weight)
    g_norm = Gemma4RMSNorm(16, with_scale=True)
    g_norm.weight.data.uniform_(0.7, 1.3)
    g_mlp = GatedMLP(16, 24, activation="gelu_pytorch_tanh")
    g_rep = verify_relp_conservation_and_consistency(g_mlp, g_norm, x, cots, relp_beta=0.5)
    assert g_rep["passed"] is True
    assert g_rep["mlp_conservation_err"] < 1e-5
    assert g_rep["full_conservation_err"] < 1e-5
    assert g_rep["oracle_max_abs_err"] < 1e-5


def test_single_pass_r_and_jpp_fitting_disjoint_split_and_4chip_sharding() -> None:
    models = build_synthetic_wave1_models(seed_base=600)
    m7 = models["M7"]
    adapter = Gemma4MoEAdapter(m7, spec=build_synthetic_spec("M7", m7))

    # 12 fitting documents (12 >= 8 clusters) + 6 strictly disjoint latent-answer val documents
    rng = np.random.default_rng(99)
    fit_prompts = [
        (f"fit_doc_{i:02d}", [int(t) for t in rng.integers(1, 60, size=4)]) for i in range(12)
    ]
    val_split = [
        {
            "doc_id": f"val_doc_{i:02d}",
            "tokens": [int(t) for t in rng.integers(1, 60, size=4)],
            "pos_token_id": 5,
            "neg_token_id": 12,
        }
        for i in range(6)
    ]

    from causal_lenses.lenses import LensFittingConfig

    tiny_cfg = LensFittingConfig(seq_len=4, n_docs=12, skip_first=3)
    fitter = PrimalLinearizationLensFitter(
        adapter,
        layer=1,
        family=LensFamily.JPP,
        target_endpoint="final",
        cotangent_chunk_size=64,
        fitting_config=tiny_cfg,
    )
    res = fitter.fit_r_and_jpp_single_pass(
        fit_prompts,
        latent_answer_val_split=val_split,
        layers=[1, 2],
        n_clusters=8,
        kmeans_seed=7,
    )

    # Single-pass invariant: exactly 1 primal pass per fit doc produces BOTH R and 8-cluster J++
    assert res.primal_passes_executed == len(fit_prompts)
    assert res.vjp_sweeps_executed == len(fit_prompts)  # K=64 >= d=16 -> 1 sweep/doc!
    assert res.r_lenses[1].shape == (16, 16)
    assert res.jpp_cluster_maps[1].shape == (8, 16, 16)
    assert res.jpp_lenses[1].shape == (16, 16)
    assert res.jpp_signed_weights[1].shape == (8,)
    assert res.jpp_cluster_models[1].cluster_names == tuple(f"jpp_cluster_{c}" for c in range(8))
    # Verify exact linear combination J++ = sum_k alpha_k R_k
    reconstructed_jpp = np.tensordot(
        res.jpp_signed_weights[1], res.jpp_cluster_maps[1], axes=([0], [0])
    )
    assert np.allclose(res.jpp_lenses[1], reconstructed_jpp, atol=1e-12)

    # Overlapping doc_id between fit & latent-answer val split MUST be rejected fail-closed
    bad_val = list(val_split) + [
        {"doc_id": "fit_doc_00", "tokens": [1, 2, 3, 4], "pos_token_id": 5, "neg_token_id": 12}
    ]
    with pytest.raises(ValueError, match="Disjointness violation"):
        fitter.fit_r_and_jpp_single_pass(fit_prompts, latent_answer_val_split=bad_val, layers=[1])

    # Simulated 4-chip distributed sharding for J-Lens MUST match 1-chip fit identically!
    ref_j = PrimalLinearizationLensFitter(
        adapter, layer=1, family=LensFamily.J, cotangent_chunk_size=64, fitting_config=tiny_cfg
    ).fit_j_lens(fit_prompts[:8], layers=[1])

    # Simulate 4 ranks accumulating disjoint slices of fit_prompts[:8] and summing via all_reduce
    rank_sums: list[torch.Tensor] = []
    rank_counts: list[float] = []
    for r in range(4):
        captured: list[torch.Tensor] = []

        def _capture_only(t: torch.Tensor, store: list[torch.Tensor] = captured) -> torch.Tensor:
            store.append(t.detach().clone())
            return t

        rf = PrimalLinearizationLensFitter(
            adapter,
            layer=1,
            family=LensFamily.J,
            cotangent_chunk_size=8,
            rank=r,
            world_size=4,
            all_reduce_fn=_capture_only,
            fitting_config=tiny_cfg,
        )
        rf.fit_j_lens(fit_prompts[:8], layers=[1])
        # First call is count_t, second call is sum_j[1]
        rank_counts.append(float(captured[0].item()))
        rank_sums.append(captured[1])

    j_4chip = (sum(rank_sums) / sum(rank_counts)).cpu().numpy().astype(np.float64)
    assert np.allclose(j_4chip, ref_j.j_lenses[1], atol=1e-5)


def test_pretrained_lens_identity_loader_rejects_base_vs_it_endpoint_and_site_mismatches(
    tmp_path: Path,
) -> None:
    cat = TRACK1_PRETRAINED_LENS_CATALOG

    # 1. Base-only Gemma 4 lenses (Neuronpedia / Koayon) REJECTED on -it checkpoints M5 / M6!
    with pytest.raises(LensCompatibilityError, match="BASE-VS-IT MISMATCH"):
        validate_pretrained_lens_attachment(cat["neuronpedia_gemma4_e4b_j"], CORE_MODELS["M5"])
    with pytest.raises(LensCompatibilityError, match="BASE-VS-IT MISMATCH"):
        validate_pretrained_lens_attachment(cat["neuronpedia_gemma4_31b_j"], CORE_MODELS["M6"])
    with pytest.raises(LensCompatibilityError, match="BASE-VS-IT MISMATCH"):
        validate_pretrained_lens_attachment(cat["koayon_gemma4_31b_jpp"], CORE_MODELS["M6"])

    # Same base-only lenses ARE valid when attached to their matched base models B5 / B6
    spec_b5 = validate_pretrained_lens_attachment(
        cat["neuronpedia_gemma4_e4b_j"], BASE_MODELS["B5"]
    )
    spec_b6 = validate_pretrained_lens_attachment(cat["koayon_gemma4_31b_jpp"], BASE_MODELS["B6"])
    assert spec_b5.model_id == "B5"
    assert spec_b6.model_id == "B6"

    # Verified -it J++ lens (zachperlman20) ACCEPTED on M6, REJECTED on base B6
    spec_m6 = validate_pretrained_lens_attachment(
        cat["zachperlman20_gemma4_31b_it_jpp"], CORE_MODELS["M6"]
    )
    assert spec_m6.model_id == "M6"
    with pytest.raises(LensCompatibilityError, match="IT-VS-BASE MISMATCH"):
        validate_pretrained_lens_attachment(
            cat["zachperlman20_gemma4_31b_it_jpp"], BASE_MODELS["B6"]
        )

    # 2. Exact endpoint alignment checks: H_39 vs H_40 on M4; L38 vs L39 on M3
    with pytest.raises(LensCompatibilityError, match="ENDPOINT MISMATCH"):
        validate_pretrained_lens_attachment(
            cat["lyraaaa_qwen4_r_penultimate"], CORE_MODELS["M4"], required_endpoint="final"
        )
    spec_m4_pen = validate_pretrained_lens_attachment(
        cat["lyraaaa_qwen4_r_penultimate"],
        CORE_MODELS["M4"],
        required_endpoint="penultimate",
        required_endpoint_label="hc_mixer(H_39)",
    )
    assert spec_m4_pen.target_endpoint == "penultimate:hc_mixer(H_39)"

    spec_m4_fin = validate_pretrained_lens_attachment(
        cat["lyraaaa_qwen4_r_final"],
        CORE_MODELS["M4"],
        required_endpoint="final",
        required_endpoint_label="hc_mixer(H_40)",
    )
    assert spec_m4_fin.target_endpoint == "final:hc_mixer(H_40)"

    with pytest.raises(LensCompatibilityError, match="ENDPOINT MISMATCH"):
        validate_pretrained_lens_attachment(
            cat["stdlogits_qwen35_35b_r_penultimate"], CORE_MODELS["M3"], required_endpoint="final"
        )
    spec_m3_pen = validate_pretrained_lens_attachment(
        cat["stdlogits_qwen35_35b_r_penultimate"],
        CORE_MODELS["M3"],
        required_endpoint="penultimate",
        required_endpoint_label="L38",
    )
    assert spec_m3_pen.target_endpoint == "penultimate:L38"

    # 3. 8192-d Qwen4 residual lens REJECTED for direct 2048-d z_L use without injection
    with pytest.raises(LensCompatibilityError, match="SOURCE SITE / WIDTH MISMATCH"):
        validate_pretrained_lens_attachment(
            cat["konoe_qwen4_j_residual_8192"], CORE_MODELS["M4"], required_endpoint="final"
        )
    # Exact local composition test
    rng = np.random.default_rng(3)
    j_res = rng.standard_normal((8, 32))
    w_inj = np.array([0.4, 0.7, 1.2, 0.9])
    z = rng.standard_normal(8)
    j_write = compose_qwen4_residual_lens_with_injection(j_res, w_inj)
    injected_4stream = np.concatenate([w * z for w in w_inj])
    assert np.allclose(j_write @ z, j_res @ injected_4stream, atol=1e-12)

    # 4. Validated file load on disk with shape & SHA-256 attestation
    fake_meta = PretrainedLensMetadataFactory_for_test(tmp_path)
    loaded_mat, loaded_spec = load_validated_pretrained_lens(
        tmp_path / "m4_r_final.npz",
        fake_meta,
        CORE_MODELS["M4"],
        layer=22,
        required_endpoint="final",
    )
    assert loaded_mat.shape == (2048, 2048)
    assert loaded_spec.layer == 22
    assert loaded_spec.asset_sha256 is not None and len(loaded_spec.asset_sha256) == 64

    # 5. Truncated catalog SHA-256 MUST fail closed by default (never silently skip!)
    short_meta = PretrainedLensMetadataFactory_for_test(tmp_path, truncate_sha=8)
    with pytest.raises(LensVerificationError, match="Incomplete catalog SHA-256"):
        load_validated_pretrained_lens(
            tmp_path / "m4_r_final.npz",
            short_meta,
            CORE_MODELS["M4"],
            layer=22,
            required_endpoint="final",
            verify_sha256=True,
        )
    # Explicit allow_prefix_sha256=True STILL verifies the prefix strictly
    mat_pfx, _ = load_validated_pretrained_lens(
        tmp_path / "m4_r_final.npz",
        short_meta,
        CORE_MODELS["M4"],
        layer=22,
        required_endpoint="final",
        verify_sha256=True,
        allow_prefix_sha256=True,
    )
    assert mat_pfx.shape == (2048, 2048)
    bad_pfx_meta = PretrainedLensMetadataFactory_for_test(
        tmp_path, truncate_sha=8, override_sha="deadbeef"
    )
    with pytest.raises(LensVerificationError, match="SHA-256 prefix mismatch"):
        load_validated_pretrained_lens(
            tmp_path / "m4_r_final.npz",
            bad_pfx_meta,
            CORE_MODELS["M4"],
            layer=22,
            required_endpoint="final",
            verify_sha256=True,
            allow_prefix_sha256=True,
        )


def PretrainedLensMetadataFactory_for_test(
    tmp_path: Path,
    *,
    truncate_sha: int | None = None,
    override_sha: str | None = None,
):
    from causal_lenses.infrastructure.manifest import file_sha256
    from causal_lenses.lenses.loader import PretrainedLensMetadata

    arr = np.eye(2048, dtype=np.float16)
    p = tmp_path / "m4_r_final.npz"
    if not p.is_file():
        np.savez(p, L22=arr)
    sha = file_sha256(p)
    if override_sha is not None:
        sha = override_sha
    elif truncate_sha is not None:
        sha = sha[:truncate_sha]
    return PretrainedLensMetadata(
        asset_key="test_m4_r_final",
        repo_id="local/test",
        revision="testrev",
        filename="m4_r_final.npz",
        family=LensFamily.R,
        trained_on_model_id="M4",
        trained_on_hf_repo="Qwen/Qwen4-35B-A3B",
        is_base_checkpoint_lens=False,
        source_site="moe_2048_pre_4branch_injection",
        target_endpoint="final",
        target_endpoint_label="hc_mixer(H_40)",
        matrix_shape=(2048, 2048),
        dtype="float16",
        fitting_corpus="test",
        n_docs=1,
        lfs_sha256=sha,
    )


def test_finite_difference_verifier_rejects_misscaled_jacobian() -> None:
    models = build_synthetic_wave1_models(seed_base=610)
    m1 = models["M1"]
    adapter = Qwen35DenseAdapter(m1, spec=build_synthetic_spec("M1", m1))
    tokens = [5, 13, 22, 37]
    engine = PrimalLinearizationEngine(adapter, cotangent_chunk_size=8)
    cache = engine.run_primal(tokens, target_endpoint="final", include_final_norm=True)
    jacs, _ = engine.compute_full_jacobians_from_cache(
        cache, readout_position=-1, rules="true", layers=[1]
    )
    j_true = jacs[1].cpu().numpy().astype(np.float64)

    fd_ok = verify_finite_difference_jacobian(
        adapter, tokens, layer=1, j_matrix=j_true, n_probes=6, eps=1e-4, seed=5
    )
    assert fd_ok["passed"] is True

    # Mis-scaled 10 * J has identical cosine = 1.0 but MUST be rejected by rel_l2_err gate!
    fd_scaled = verify_finite_difference_jacobian(
        adapter, tokens, layer=1, j_matrix=10.0 * j_true, n_probes=6, eps=1e-4, seed=5
    )
    assert fd_scaled["cosine"] > 0.999
    assert fd_scaled["rel_l2_err"] > 5.0
    assert fd_scaled["passed"] is False


def test_primal_cache_retains_zero_weight_copies_and_bf16_m4_m5_run_cleanly() -> None:
    from causal_lenses.infrastructure.torchtpu_runtime import disable_m4_autocast

    models = build_synthetic_wave1_models(seed_base=620)
    tokens = [4, 12, 23, 35]

    # 1. Verify BF16 M4 (autocast hard-disabled!) & BF16 M5 primal + VJP run without dtype errors
    m4_bf16 = models["M4"].to(dtype=torch.bfloat16)
    ad_m4_bf16 = Qwen4MoEAdapter(m4_bf16, spec=build_synthetic_spec("M4", m4_bf16))
    with disable_m4_autocast():
        eng_m4 = PrimalLinearizationEngine(ad_m4_bf16, cotangent_chunk_size=8)
        cache_m4 = eng_m4.run_primal(tokens, target_endpoint="final")
        j_m4, _ = eng_m4.compute_full_jacobians_from_cache(
            cache_m4, readout_position=-1, rules="relp", layers=[1]
        )
        assert j_m4[1].shape == (16, 16)
        assert bool(torch.isfinite(j_m4[1]).all())
        # Confirm NO weight tensor copies stored in cache layer dicts
        forbidden_weight_keys = {
            "w_q",
            "w_k",
            "w_v",
            "w_o",
            "w_g",
            "w_u",
            "w_d",
            "gu_all",
            "down_all",
            "w_gate",
            "w_sg",
            "w_inj_a_weight",
            "w_inj_m_weight",
        }
        for lc in cache_m4.layer_caches:
            assert forbidden_weight_keys.isdisjoint(lc.keys())
            assert forbidden_weight_keys.isdisjoint(lc["mlp_c"].keys())

    m5_bf16 = models["M5"].to(dtype=torch.bfloat16)
    ad_m5_bf16 = Gemma4DenseAdapter(m5_bf16, spec=build_synthetic_spec("M5", m5_bf16))
    eng_m5 = PrimalLinearizationEngine(ad_m5_bf16, cotangent_chunk_size=8)
    cache_m5 = eng_m5.run_primal(tokens, target_endpoint="final")
    j_m5, _ = eng_m5.compute_full_jacobians_from_cache(
        cache_m5, readout_position=-1, rules="true", layers=[2]
    )
    assert j_m5[2].shape == (16, 16)
    assert bool(torch.isfinite(j_m5[2]).all())


@pytest.mark.parametrize(
    ("model_id", "adapter_cls"),
    [("M3", Qwen35MoEAdapter), ("M7", Gemma4MoEAdapter)],
)
def test_tensor_parallel_world4_experts_primal_vjp_matches_unsharded_j_and_r(
    model_id: str, adapter_cls: type[BaseTorchModelAdapter]
) -> None:
    import copy

    from causal_lenses.models.components import ParallelExperts

    models = build_synthetic_wave1_models(seed_base=630)
    tokens = [5, 14, 27, 40]

    if True:
        full_model = models[model_id]
        full_ad = adapter_cls(full_model, spec=build_synthetic_spec(model_id, full_model))
        full_eng = PrimalLinearizationEngine(full_ad, cotangent_chunk_size=8)
        full_cache = full_eng.run_primal(tokens, target_endpoint="final")
        j_full, _ = full_eng.compute_full_jacobians_from_cache(
            full_cache, readout_position=-1, rules="true", layers=[1]
        )
        r_full, _ = full_eng.compute_full_jacobians_from_cache(
            full_cache, readout_position=-1, rules="relp", layers=[1]
        )

        # Build 4 tensor-parallel rank replicas with 1/4 intermediate-width expert shards
        world = 4
        rank_models = [copy.deepcopy(full_model) for _ in range(world)]
        for r in range(world):
            for ly in rank_models[r].model.layers:
                src_exp = ly.mlp.experts if model_id == "M3" else ly.experts
                sharded = ParallelExperts(
                    src_exp.gate_up_proj.detach().clone(),
                    src_exp.down_proj.detach().clone(),
                    activation=src_exp.activation,
                    rank=r,
                    world=world,
                    moe_backend="parallel_experts",
                )
                if model_id == "M3":
                    ly.mlp.experts = sharded
                else:
                    ly.experts = sharded

        # Fail-closed check #1: world=4 without explicit tp_all_reduce_fn MUST raise RuntimeError
        ad_no_tp = adapter_cls(rank_models[0], spec=build_synthetic_spec(model_id, rank_models[0]))
        with pytest.raises(RuntimeError, match="tp_all_reduce_fn"):
            PrimalLinearizationEngine(ad_no_tp).run_primal(tokens, target_endpoint="final")

        # Fail-closed check #2: combining DP prompt sharding (world_size=4) with TP-sharded
        # experts (experts.world=4) MUST raise ValueError (TP ranks must run identical prompts)
        with pytest.raises(ValueError, match="Cannot combine DP prompt sharding"):
            PrimalLinearizationLensFitter(
                ad_no_tp, layer=1, family=LensFamily.R, rank=0, world_size=4
            )

        # Simulate synchronized 4-rank TP all-reduce using threads + Barrier
        import threading

        barrier = threading.Barrier(world)
        shared_buf: list[torch.Tensor | None] = [None] * world
        results_j: list[torch.Tensor | None] = [None] * world
        results_r: list[torch.Tensor | None] = [None] * world

        def _run_rank(rank_idx: int) -> None:
            def _tp_all_reduce(t: torch.Tensor) -> torch.Tensor:
                shared_buf[rank_idx] = t.detach().clone()
                barrier.wait()
                reduced = sum(shared_buf[k] for k in range(world))  # type: ignore[misc]
                barrier.wait()
                return reduced  # type: ignore[return-value]

            ad_r = adapter_cls(
                rank_models[rank_idx],
                spec=build_synthetic_spec(model_id, rank_models[rank_idx]),
            )
            eng_r = PrimalLinearizationEngine(
                ad_r, cotangent_chunk_size=8, tp_all_reduce_fn=_tp_all_reduce
            )
            c_r = eng_r.run_primal(tokens, target_endpoint="final")
            jr, _ = eng_r.compute_full_jacobians_from_cache(
                c_r, readout_position=-1, rules="true", layers=[1]
            )
            rr, _ = eng_r.compute_full_jacobians_from_cache(
                c_r, readout_position=-1, rules="relp", layers=[1]
            )
            results_j[rank_idx] = jr[1]
            results_r[rank_idx] = rr[1]

        threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(world)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        for r in range(world):
            assert results_j[r] is not None and results_r[r] is not None
            assert torch.allclose(results_j[r], j_full[1], atol=1e-4)
            assert torch.allclose(results_r[r], r_full[1], atol=1e-4)


def test_distributed_jpp_4rank_global_clustering_matches_single_rank_exactly() -> None:
    import threading

    models = build_synthetic_wave1_models(seed_base=640)
    m7 = models["M7"]
    adapter = Gemma4MoEAdapter(m7, spec=build_synthetic_spec("M7", m7))
    rng = np.random.default_rng(123)
    # 12 fit prompts across 4 ranks -> only 3 prompts/rank (< 8 clusters per rank!),
    # proving shared global clustering handles < n_clusters per shard cleanly.
    fit_prompts = [
        (f"fit_{i:02d}", [int(t) for t in rng.integers(1, 60, size=4)]) for i in range(12)
    ]
    val_split = [
        {
            "doc_id": f"val_{i:02d}",
            "tokens": [int(t) for t in rng.integers(1, 60, size=4)],
            "pos_token_id": 5,
            "neg_token_id": 12,
        }
        for i in range(6)
    ]

    from causal_lenses.lenses import LensFittingConfig

    tiny_cfg = LensFittingConfig(seq_len=4, n_docs=12, skip_first=3)
    # Single-rank reference
    ref = PrimalLinearizationLensFitter(
        adapter, layer=1, family=LensFamily.JPP, cotangent_chunk_size=16, fitting_config=tiny_cfg
    ).fit_r_and_jpp_single_pass(
        fit_prompts, latent_answer_val_split=val_split, layers=[1], n_clusters=8, kmeans_seed=5
    )
    assert ref.peak_retained_primal_caches == 1

    # Fail-closed check: world_size=4 without all_gather_fn MUST raise ValueError
    with pytest.raises(ValueError, match="all_gather_fn"):
        PrimalLinearizationLensFitter(
            adapter, layer=1, family=LensFamily.JPP, rank=0, world_size=4, fitting_config=tiny_cfg
        ).fit_r_and_jpp_single_pass(
            fit_prompts, latent_answer_val_split=val_split, layers=[1], n_clusters=8
        )

    # Synchronized 4-rank DP execution with global all_gather + all_reduce
    world = 4
    bar_g = threading.Barrier(world)
    bar_r = threading.Barrier(world)
    gather_slots: list[np.ndarray | None] = [None] * world
    reduce_slots: list[torch.Tensor | None] = [None] * world
    rank_results: list[Any] = [None] * world

    def _worker(rank_idx: int) -> None:
        def _all_gather(arr: np.ndarray) -> np.ndarray:
            gather_slots[rank_idx] = arr.copy()
            bar_g.wait()
            # Reassemble in canonical prompt order matching 1-rank striding
            # (row order does not change global PCA/k-means when sorted deterministically;
            # interleave back to original index order for bit-for-bit centroid parity!)
            max_len = max(s.shape[0] for s in gather_slots if s is not None)
            ordered: list[np.ndarray] = []
            for idx in range(max_len):
                for r in range(world):
                    s = gather_slots[r]
                    if s is not None and idx < s.shape[0]:
                        ordered.append(s[idx])
            out = np.vstack(ordered)
            bar_g.wait()
            return out

        def _all_reduce(t: torch.Tensor) -> torch.Tensor:
            reduce_slots[rank_idx] = t.detach().clone()
            bar_r.wait()
            red = sum(reduce_slots[k] for k in range(world))  # type: ignore[misc]
            bar_r.wait()
            return red  # type: ignore[return-value]

        rf = PrimalLinearizationLensFitter(
            adapter,
            layer=1,
            family=LensFamily.JPP,
            cotangent_chunk_size=16,
            rank=rank_idx,
            world_size=world,
            all_reduce_fn=_all_reduce,
            all_gather_fn=_all_gather,
            fitting_config=tiny_cfg,
        )
        rank_results[rank_idx] = rf.fit_r_and_jpp_single_pass(
            fit_prompts,
            latent_answer_val_split=val_split,
            layers=[1],
            n_clusters=8,
            kmeans_seed=5,
        )

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    for r in range(world):
        rr = rank_results[r]
        assert np.allclose(rr.r_lenses[1], ref.r_lenses[1], atol=1e-5)
        assert np.allclose(rr.jpp_cluster_maps[1], ref.jpp_cluster_maps[1], atol=1e-5)
        assert np.allclose(rr.jpp_signed_weights[1], ref.jpp_signed_weights[1], atol=1e-5)
        assert np.allclose(rr.jpp_lenses[1], ref.jpp_lenses[1], atol=1e-5)


def test_grouped_mm_zero_resort_offs_kc_microchunk_vjp_parity() -> None:
    """Verify zero-resort F.grouped_mm batched VJP with offs*kc micro-chunking (moe_k_chunk)."""
    tokens = [3, 9, 17, 25]
    # Aligned dims (d=16, moe_inter=16 -> 16-byte stride alignment) exercise native F.grouped_mm
    cases = [
        (
            "M3",
            SyntheticQwen35CausalLM(
                SyntheticQwen35Config(
                    is_moe=True, hidden_size=16, moe_intermediate_size=16, num_experts=8, top_k=2
                ),
                seed=903,
            ),
            Qwen35MoEAdapter,
        ),
        (
            "M4",
            SyntheticQwen4CausalLM(
                SyntheticQwen4Config(
                    hidden_size=16, moe_intermediate_size=16, num_experts=8, top_k=2
                ),
                seed=904,
            ),
            Qwen4MoEAdapter,
        ),
        (
            "M7",
            SyntheticGemma4MoECausalLM(
                SyntheticGemma4MoEConfig(
                    hidden_size=16, moe_intermediate_size=16, num_experts=8, top_k=2
                ),
                seed=907,
            ),
            Gemma4MoEAdapter,
        ),
    ]
    for model_id, model, adapter_cls in cases:
        ad = adapter_cls(model, spec=build_synthetic_spec(model_id, model))
        eng_default = PrimalLinearizationEngine(ad, cotangent_chunk_size=16, moe_k_chunk=16)
        eng_micro = PrimalLinearizationEngine(ad, cotangent_chunk_size=16, moe_k_chunk=3)
        cache = eng_default.run_primal(tokens, target_endpoint="final")
        # Confirm native F.grouped_mm path ran on aligned MoE shapes
        lc0 = cache.layer_caches[0]
        gcache = lc0["grouped_cache"] if "grouped_cache" in lc0 else lc0["mlp_c"]["grouped_cache"]
        assert gcache["used_grouped_mm"] is True
        j_autograd = _autograd_jacobian_wrt_z(ad, tokens, layer=1)
        for rules in ("true", "relp"):
            j_def, _ = eng_default.compute_full_jacobians_from_cache(cache, rules=rules)
            j_mic, _ = eng_micro.compute_full_jacobians_from_cache(cache, rules=rules)
            if rules == "true":
                assert torch.allclose(j_def[1], j_autograd, atol=1e-4, rtol=1e-3)
            for layer_idx in j_def:
                assert torch.allclose(j_def[layer_idx], j_mic[layer_idx], atol=1e-5, rtol=1e-4)


def test_addendum_a1_option_l4_fitter_defaults_and_full_64char_track1_catalog() -> None:
    import re

    from causal_lenses.infrastructure.torchtpu_runtime import RuntimeGuardError
    from causal_lenses.lenses import DEFAULT_OPTION_L4_LENS_FITTING_CONFIG, LensFittingConfig

    # 1. Option L4 defaults on LensFittingConfig & PrimalLinearizationLensFitter
    cfg = DEFAULT_OPTION_L4_LENS_FITTING_CONFIG
    assert cfg == LensFittingConfig()
    assert cfg.policy_name == "option_l4"
    assert cfg.seq_len == 128
    assert cfg.n_docs == 1000
    assert cfg.skip_first == 16
    assert cfg.bridge_seq_len == 512
    assert cfg.bridge_n_docs == 64
    assert cfg.bridge_skip_first == 16
    assert cfg.bridge_models == ("M4", "M7")
    assert cfg.allow_bf16_tp4 is True
    assert len(cfg.valid_positions()) == 112
    assert cfg.valid_positions()[0] == 16 and cfg.valid_positions()[-1] == 127
    assert cfg.requires_parity_bridge("M7") is True
    assert cfg.requires_parity_bridge("M4") is True
    assert cfg.requires_parity_bridge("M1") is False

    bridge_cfg = cfg.for_parity_bridge()
    assert bridge_cfg.seq_len == 512
    assert bridge_cfg.n_docs == 64
    assert bridge_cfg.skip_first == 16
    assert len(bridge_cfg.valid_positions()) == 496

    # BF16 TP4 remains allowed for linear lens fitting by default, and fails closed if disabled
    m7_bf16 = SyntheticGemma4MoECausalLM(SyntheticGemma4MoEConfig(), seed=955).to(
        dtype=torch.bfloat16
    )
    ad_m7_bf16 = Gemma4MoEAdapter(m7_bf16, spec=build_synthetic_spec("M7", m7_bf16))
    fitter_ok = PrimalLinearizationLensFitter(ad_m7_bf16, layer=1, family=LensFamily.R)
    assert fitter_ok.fitting_config == DEFAULT_OPTION_L4_LENS_FITTING_CONFIG
    with pytest.raises(RuntimeGuardError, match="allow_bf16_tp4=False"):
        PrimalLinearizationLensFitter(
            ad_m7_bf16,
            layer=1,
            family=LensFamily.R,
            fitting_config=LensFittingConfig(allow_bf16_tp4=False),
        )

    # 2. All 12 Track 1 pretrained lens catalog entries have verified full 64-char SHA-256 digests
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    assert len(TRACK1_PRETRAINED_LENS_CATALOG) == 12
    for key, meta in TRACK1_PRETRAINED_LENS_CATALOG.items():
        assert sha_re.fullmatch(meta.lfs_sha256), (
            f"Catalog entry {key!r} must carry a full 64-char lowercase SHA-256, "
            f"got {meta.lfs_sha256!r}"
        )
    assert TRACK1_PRETRAINED_LENS_CATALOG["koayon_gemma4_31b_jpp"].filename == (
        "gemma-4-31b/lens.pt"
    )


def test_addendum_a1_option_l4_fitter_enforces_docs_seq_len_skip_first_and_bridge() -> None:
    """Verify LensFittingConfig controls docs, seq_len, skip_first, and parity bridge."""
    from causal_lenses.lenses import LensFittingConfig

    tiny_model = SyntheticQwen35CausalLM(
        SyntheticQwen35Config(
            is_moe=False,
            hidden_size=4,
            intermediate_size=8,
            num_layers=2,
            num_heads=1,
            head_dim=4,
            vocab_size=32,
        ),
        seed=961,
    )
    adapter = Qwen35DenseAdapter(tiny_model, spec=build_synthetic_spec("M1", tiny_model))
    rng = np.random.default_rng(962)

    # 1. Default Option L4 (S=128, n=1000, skip_first=16) truncates 140-token docs to 128
    #    and accumulates ALL 112 valid positions [16..127] per document (not just position 127).
    long_docs = [(f"l4_doc_{i}", [int(t) for t in rng.integers(1, 30, size=140)]) for i in range(2)]
    default_fitter = PrimalLinearizationLensFitter(
        adapter, layer=0, family=LensFamily.J, cotangent_chunk_size=16
    )
    seen_seq_lens: list[int] = []
    seen_positions: list[int] = []
    orig_primal = default_fitter.engine.run_primal
    orig_jac = default_fitter.engine.compute_full_jacobians_from_cache

    def _spy_primal(tokens, **kw):
        seen_seq_lens.append(len(tokens))
        return orig_primal(tokens, **kw)

    def _spy_jac(cache, **kw):
        seen_positions.append(int(kw["readout_position"]))
        return orig_jac(cache, **kw)

    default_fitter.engine.run_primal = _spy_primal  # type: ignore[method-assign]
    default_fitter.engine.compute_full_jacobians_from_cache = _spy_jac  # type: ignore[method-assign]
    res_l4 = default_fitter.fit_j_lens(long_docs, layers=[0])
    assert res_l4.n_fit_docs == 2
    assert res_l4.n_fit_positions == 2 * 112
    assert seen_seq_lens == [128, 128]
    assert seen_positions == list(range(16, 128)) * 2

    # Short prompt <= skip_first=16 fails closed under default Option L4
    with pytest.raises(ValueError, match="skip_first=16"):
        PrimalLinearizationLensFitter(adapter, layer=0, family=LensFamily.J).fit_j_lens(
            [("too_short", [1, 2, 3, 4] * 4)], layers=[0]
        )

    # 2. Switching between main config and for_parity_bridge() changes n_fit_docs, seq_len,
    #    and skip_first across fit_j_lens(), fit_r_and_jpp_single_pass(), and fit().
    custom_cfg = LensFittingConfig(
        seq_len=10,
        n_docs=3,
        skip_first=3,
        bridge_seq_len=14,
        bridge_n_docs=2,
        bridge_skip_first=4,
    )
    bridge_cfg = custom_cfg.for_parity_bridge()
    five_docs = [(f"doc_{i}", [int(t) for t in rng.integers(1, 30, size=20)]) for i in range(5)]
    val_split = [
        {
            "doc_id": f"val_{i}",
            "tokens": [int(t) for t in rng.integers(1, 30, size=8)],
            "pos_token_id": 3,
            "neg_token_id": 7,
        }
        for i in range(4)
    ]

    # J-Lens main vs parity bridge
    res_j_main = PrimalLinearizationLensFitter(
        adapter, layer=0, family=LensFamily.J, fitting_config=custom_cfg
    ).fit_j_lens(five_docs, layers=[0])
    res_j_bridge = PrimalLinearizationLensFitter(
        adapter, layer=0, family=LensFamily.J, fitting_config=bridge_cfg
    ).fit_j_lens(five_docs, layers=[0])
    assert res_j_main.n_fit_docs == 3
    assert res_j_main.n_fit_positions == 3 * (10 - 3)
    assert res_j_bridge.n_fit_docs == 2
    assert res_j_bridge.n_fit_positions == 2 * (14 - 4)
    assert res_j_main.fit_corpus_sha256 != res_j_bridge.fit_corpus_sha256

    # Single-pass R + J++ main vs parity bridge (verifies _collect_local_site_activations too)
    res_rj_main = PrimalLinearizationLensFitter(
        adapter, layer=0, family=LensFamily.JPP, fitting_config=custom_cfg
    ).fit_r_and_jpp_single_pass(
        five_docs, latent_answer_val_split=val_split, layers=[0], n_clusters=4, kmeans_seed=3
    )
    res_rj_bridge = PrimalLinearizationLensFitter(
        adapter, layer=0, family=LensFamily.JPP, fitting_config=bridge_cfg
    ).fit_r_and_jpp_single_pass(
        five_docs, latent_answer_val_split=val_split, layers=[0], n_clusters=4, kmeans_seed=3
    )
    assert res_rj_main.n_fit_docs == 3
    assert res_rj_main.n_fit_positions == 3 * (10 - 3)
    assert sum(res_rj_main.jpp_cluster_models[0].cluster_counts) == 3 * (10 - 3)
    assert res_rj_bridge.n_fit_docs == 2
    assert res_rj_bridge.n_fit_positions == 2 * (14 - 4)
    assert sum(res_rj_bridge.jpp_cluster_models[0].cluster_counts) == 2 * (14 - 4)

    # fit() interface uses self.fitting_config end-to-end
    spec_main = PrimalLinearizationLensFitter(
        adapter, layer=0, family=LensFamily.J, fitting_config=custom_cfg
    ).fit({"fit_prompts": five_docs})
    spec_bridge = PrimalLinearizationLensFitter(
        adapter, layer=0, family=LensFamily.J, fitting_config=bridge_cfg
    ).fit({"fit_prompts": five_docs})
    assert spec_main.fitting_corpus_sha256 == res_j_main.fit_corpus_sha256
    assert spec_bridge.fitting_corpus_sha256 == res_j_bridge.fit_corpus_sha256
