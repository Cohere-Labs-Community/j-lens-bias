"""Strict pretrained-lens identity loader & Track 1/3 orientation, FD, and RelP verifiers.

Prevents the base-vs-instruct, endpoint, and site mismatches verified in Track 1:
  - Rejects base-only lenses (e.g. Neuronpedia/Koayon Gemma 4 E4B/31B) on -it checkpoints.
  - Rejects endpoint mismatches (H_39 vs H_40 on M4; L38 vs L39 on M3; L30 vs L31 on M1).
  - Rejects applying 8192-d 4-stream residual lenses directly to 2048-d pre-injection z_L
    without explicit local 4-branch injection_weights composition.
  - Verifies matrix orientation ([d_out, d_in] vs transpose control), finite-difference
    agreement away from routing boundaries, and RelP backward consistency & conservation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from causal_lenses.infrastructure.manifest import file_sha256
from causal_lenses.lenses.base import LensCompatibilityError, LensFamily, LensSpec
from causal_lenses.lenses.primal_vjp import (
    PrimalLinearizationEngine,
    _activation_secant,
    _gated_mlp_primal,
    _gated_mlp_vjp,
    _rmsnorm_primal,
    _rmsnorm_vjp,
)
from causal_lenses.models.adapters import (
    BaseTorchModelAdapter,
    _norm_effective_weight_and_eps,
)
from causal_lenses.models.base import ModelSpec
from causal_lenses.models.components import GatedMLP


class LensVerificationError(AssertionError):
    """Raised when a lens fails orientation, finite-difference, or RelP consistency checks."""


@dataclass(frozen=True)
class PretrainedLensMetadata:
    """Verified Track 1 provenance record for a pretrained workspace lens."""

    asset_key: str
    repo_id: str
    revision: str
    filename: str
    family: LensFamily
    trained_on_model_id: str
    trained_on_hf_repo: str
    is_base_checkpoint_lens: bool
    source_site: str
    target_endpoint: str  # "final" or "penultimate"
    target_endpoint_label: str  # e.g. "hc_mixer(H_39)", "hc_mixer(H_40)", "L38", "L39"
    matrix_shape: tuple[int, int]  # [d_out, d_in]
    dtype: str
    fitting_corpus: str
    n_docs: int
    lfs_sha256: str
    notes: str = ""


# Verified Track 1 pretrained lens catalog (2026-12-23)
TRACK1_PRETRAINED_LENS_CATALOG: dict[str, PretrainedLensMetadata] = {
    "neuronpedia_gemma4_e4b_j": PretrainedLensMetadata(
        asset_key="neuronpedia_gemma4_e4b_j",
        repo_id="neuronpedia/jacobian-lens",
        revision="725c0b375bb3b5a8b3a2883744c59ab34bd7145a",
        filename="gemma-4-e4b/jlens/Salesforce-wikitext/gemma-4-E4B_jacobian_lens.pt",
        family=LensFamily.J,
        trained_on_model_id="B5",
        trained_on_hf_repo="google/gemma-4-E4B",
        is_base_checkpoint_lens=True,
        source_site="block_output_residual",
        target_endpoint="final",
        target_endpoint_label="L41",
        matrix_shape=(2560, 2560),
        dtype="float16",
        fitting_corpus="Salesforce-wikitext",
        n_docs=663,
        lfs_sha256="119301db1ce48d8c5e1c9f1d374625bd8672c9522a7abb88834b1ca2a260165d",
        notes="BASE-ONLY checkpoint (google/gemma-4-E4B); strictly invalid for M5 -it.",
    ),
    "neuronpedia_gemma4_31b_j": PretrainedLensMetadata(
        asset_key="neuronpedia_gemma4_31b_j",
        repo_id="neuronpedia/jacobian-lens",
        revision="725c0b375bb3b5a8b3a2883744c59ab34bd7145a",
        filename="gemma-4-31b/jlens/Salesforce-wikitext/gemma-4-31B_jacobian_lens.pt",
        family=LensFamily.J,
        trained_on_model_id="B6",
        trained_on_hf_repo="google/gemma-4-31B",
        is_base_checkpoint_lens=True,
        source_site="block_output_residual",
        target_endpoint="final",
        target_endpoint_label="L59",
        matrix_shape=(5376, 5376),
        dtype="float16",
        fitting_corpus="Salesforce-wikitext",
        n_docs=861,
        lfs_sha256="d78d3e1483f1f2159dc955ca2871d796fd995fc4613d85103ad04475b810415f",
        notes="BASE-ONLY checkpoint (google/gemma-4-31B); strictly invalid for M6 -it.",
    ),
    "koayon_gemma4_31b_jpp": PretrainedLensMetadata(
        asset_key="koayon_gemma4_31b_jpp",
        repo_id="koayon/jpp-lenses",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        filename="gemma-4-31b/lens.pt",
        family=LensFamily.JPP,
        trained_on_model_id="B6",
        trained_on_hf_repo="google/gemma-4-31B",
        is_base_checkpoint_lens=True,
        source_site="block_output_residual",
        target_endpoint="final",
        target_endpoint_label="L59",
        matrix_shape=(5376, 5376),
        dtype="float32",
        fitting_corpus="Salesforce-wikitext",
        n_docs=64,
        lfs_sha256="4c7619e1f6f08e59ca682cd9823eeb1475f0af0318d339cf0f27a6996b902894",
        notes="BASE-ONLY (failed positive control on gemma-4-31B-it); strictly invalid for M6 -it.",
    ),
    "zachperlman20_gemma4_31b_it_jpp": PretrainedLensMetadata(
        asset_key="zachperlman20_gemma4_31b_it_jpp",
        repo_id="zachperlman20/gemma-4-31B-it-jpp-lens",
        revision="c3c4340e",
        filename="gemma-4-31B-it_jpp_lens.pt",
        family=LensFamily.JPP,
        trained_on_model_id="M6",
        trained_on_hf_repo="google/gemma-4-31B-it",
        is_base_checkpoint_lens=False,
        source_site="block_output_residual",
        target_endpoint="final",
        target_endpoint_label="L59",
        matrix_shape=(5376, 5376),
        dtype="float16",
        fitting_corpus="Salesforce-wikitext",
        n_docs=64,
        lfs_sha256="d16d81d8751ad69df3493c0b3ea7410da97f69abfb07ee115600ad21ef9ef30a",
        notes="Verified -it J++ lens matching pinned M6 revision 842da379.",
    ),
    "solarkyle_gemma4_26b_a4b_it_j": PretrainedLensMetadata(
        asset_key="solarkyle_gemma4_26b_a4b_it_j",
        repo_id="solarkyle/jspace-lenses",
        revision="f5767d1b",
        filename="gemma-4-26b-a4b-it/lens.pt",
        family=LensFamily.J,
        trained_on_model_id="M7",
        trained_on_hf_repo="google/gemma-4-26B-A4B-it",
        is_base_checkpoint_lens=False,
        source_site="block_output_residual",
        target_endpoint="final",
        target_endpoint_label="L29",
        matrix_shape=(2816, 2816),
        dtype="float16",
        fitting_corpus="Salesforce-wikitext",
        n_docs=100,
        lfs_sha256="2fbc8d2d11bf834557ec737d1772f6aec37adc00d329945850315005aee29e72",
        notes="Provisional n=100 smoke J-lens on M7 -it.",
    ),
    "lyraaaa_qwen4_r_penultimate": PretrainedLensMetadata(
        asset_key="lyraaaa_qwen4_r_penultimate",
        repo_id="lyraaaa/qwen4-rs-lenses",
        revision="0f135a32ebef0648c67e27a196bbfc778ae971ee",
        filename="qwen4-35b-a3b/r-lens/lens.pt",
        family=LensFamily.R,
        trained_on_model_id="M4",
        trained_on_hf_repo="Qwen/Qwen4-35B-A3B",
        is_base_checkpoint_lens=False,
        source_site="moe_2048_pre_4branch_injection",
        target_endpoint="penultimate",
        target_endpoint_label="hc_mixer(H_39)",
        matrix_shape=(2048, 2048),
        dtype="float32",
        fitting_corpus="diverse_321",
        n_docs=321,
        lfs_sha256="af29ca39cd51ef850c46226d44bf96f20beb51577dbf5d283328c022b76fe630",
        notes="Historical penultimate H_39 R-out lens (skips layer 39).",
    ),
    "lyraaaa_qwen4_r_final": PretrainedLensMetadata(
        asset_key="lyraaaa_qwen4_r_final",
        repo_id="lyraaaa/qwen4-rs-lenses",
        revision="cc8c38163ee3e720f345404d90f37cd988ed628f",
        filename="qwen4-35b-a3b/r-lens/lens.pt",
        family=LensFamily.R,
        trained_on_model_id="M4",
        trained_on_hf_repo="Qwen/Qwen4-35B-A3B",
        is_base_checkpoint_lens=False,
        source_site="moe_2048_pre_4branch_injection",
        target_endpoint="final",
        target_endpoint_label="hc_mixer(H_40)",
        matrix_shape=(2048, 2048),
        dtype="float32",
        fitting_corpus="diverse_321",
        n_docs=321,
        lfs_sha256="ceee1b04d80c26efe68440b88f64d2f1c3e116fa7caf69b864c77e1e89181a17",
        notes="Final-mixer H_40 R-out lens (includes layer 39).",
    ),
    "yikesawjeez_qwen4_r_final": PretrainedLensMetadata(
        asset_key="yikesawjeez_qwen4_r_final",
        repo_id="yikesawjeez/qwen4-35b-a3b-rlens",
        revision="7a345b61",
        filename="r_lens_qwen4_35b_a3b.pt",
        family=LensFamily.R,
        trained_on_model_id="M4",
        trained_on_hf_repo="Qwen/Qwen4-35B-A3B",
        is_base_checkpoint_lens=False,
        source_site="moe_2048_pre_4branch_injection",
        target_endpoint="final",
        target_endpoint_label="hc_mixer(H_40)",
        matrix_shape=(2048, 2048),
        dtype="bfloat16",
        fitting_corpus="wikitext_mbpp_64",
        n_docs=64,
        lfs_sha256="9f30d482dc518ef2d7e87177f1010163dc2dac69e5febb23037222309c493bc0",
        notes="Independent final-mixer H_40 R-lens (J_out, J_mid, J_shared).",
    ),
    "konoe_qwen4_j_residual_8192": PretrainedLensMetadata(
        asset_key="konoe_qwen4_j_residual_8192",
        repo_id="KonoeIntelligence/jlens",
        revision="461306e2",
        filename="qwen4-35b-a3b/en/qwen4_35b_a3b_jacobian_lens_n668.pt",
        family=LensFamily.J,
        trained_on_model_id="M4",
        trained_on_hf_repo="Qwen/Qwen4-35B-A3B",
        is_base_checkpoint_lens=False,
        source_site="4stream_residual_8192",
        target_endpoint="final",
        target_endpoint_label="hc_mixer(H_40)",
        matrix_shape=(2048, 8192),
        dtype="float16",
        fitting_corpus="Salesforce-wikitext",
        n_docs=668,
        lfs_sha256="979b12e09319215903558946c1bd82bc2f503da962ed3bb591a36aeb13e1ec3e",
        notes="Rectangular [2048, 8192] 4-stream residual J-lens; requires injection lift for z_L.",
    ),
    "stdlogits_qwen35_35b_r_penultimate": PretrainedLensMetadata(
        asset_key="stdlogits_qwen35_35b_r_penultimate",
        repo_id="stdlogits/rs-lenses-qwen3.5",
        revision="a15b6563e325bfef94531da3180747e8b66b2d34",
        filename="qwen3.5-35b-a3b/r-lens/lens.pt",
        family=LensFamily.R,
        trained_on_model_id="M3",
        trained_on_hf_repo="Qwen/Qwen3.5-35B-A3B",
        is_base_checkpoint_lens=False,
        source_site="moe_combined_routed_plus_gated_shared",
        target_endpoint="penultimate",
        target_endpoint_label="L38",
        matrix_shape=(2048, 2048),
        dtype="float32",
        fitting_corpus="dclm_1000",
        n_docs=1000,
        lfs_sha256="5a06a141800d9bcdcaf5fed9a7290d50b72afa053b92926f76829b75b52bebf5",
        notes="v3.0 penultimate L38 target (J[38]=J[39]=I); distinct from final L39.",
    ),
    "neuronpedia_qwen35_4b_j_n1000": PretrainedLensMetadata(
        asset_key="neuronpedia_qwen35_4b_j_n1000",
        repo_id="neuronpedia/jacobian-lens",
        revision="725c0b375bb3b5a8b3a2883744c59ab34bd7145a",
        filename="qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
        family=LensFamily.J,
        trained_on_model_id="M1",
        trained_on_hf_repo="Qwen/Qwen3.5-4B",
        is_base_checkpoint_lens=False,
        source_site="dense_mlp_pre_residual",
        target_endpoint="final",
        target_endpoint_label="L31",
        matrix_shape=(2560, 2560),
        dtype="float16",
        fitting_corpus="Salesforce-wikitext",
        n_docs=1000,
        lfs_sha256="1f9a8f8fd593f0ffec1a9640993257ca4560f8ae3e5602315643d5cc6818534e",
        notes="Canonical team n=1000 J-lens for M1 (exp1/2/3/9).",
    ),
    "stdlogits_qwen35_4b_r_penultimate": PretrainedLensMetadata(
        asset_key="stdlogits_qwen35_4b_r_penultimate",
        repo_id="stdlogits/rs-lenses-qwen3.5",
        revision="a15b6563e325bfef94531da3180747e8b66b2d34",
        filename="qwen3.5-4b/r-lens/lens.pt",
        family=LensFamily.R,
        trained_on_model_id="M1",
        trained_on_hf_repo="Qwen/Qwen3.5-4B",
        is_base_checkpoint_lens=False,
        source_site="dense_mlp_pre_residual",
        target_endpoint="penultimate",
        target_endpoint_label="L30",
        matrix_shape=(2560, 2560),
        dtype="float32",
        fitting_corpus="dclm_1000",
        n_docs=1000,
        lfs_sha256="930fb60982e64ca481e63257b4fde2eef93fe888c6923c0e20d84a42e1d3ecbe",
        notes="v3.0 penultimate L30 target (distinct from final L31 bubskee/NP R-lens).",
    ),
}


def validate_pretrained_lens_attachment(
    lens_meta: PretrainedLensMetadata,
    target_model: ModelSpec,
    *,
    required_endpoint: str | None = "final",
    required_endpoint_label: str | None = None,
    required_source_site: str | None = None,
    allow_residual_site_lift: bool = False,
) -> LensSpec:
    """Fail-closed identity guard validating pretrained lens compatibility with target_model.

    Blocks:
      1. Base-only lenses attached to -it / instruction-tuned checkpoints (Track 1 M5/M6 trap).
      2. Instruction-tuned lenses attached to Base checkpoints.
      3. Wrong checkpoint family / repo ID.
      4. Endpoint mismatches (e.g. H_39 vs H_40 on M4, L38 vs L39 on M3).
      5. Source-site / matrix input-width mismatches (e.g. 8192-d residual vs 2048-d z_L).
    """
    # 1. Strict base-vs-IT identity check (Track 1 critical trap)
    if lens_meta.is_base_checkpoint_lens and not target_model.is_base_checkpoint:
        raise LensCompatibilityError(
            f"BASE-VS-IT MISMATCH: Pretrained lens {lens_meta.asset_key!r} "
            f"({lens_meta.repo_id}, trained on base checkpoint {lens_meta.trained_on_hf_repo!r}) "
            f"cannot be attached to instruction-tuned checkpoint {target_model.model_id} "
            f"({target_model.hf_repo!r}). Restrict this asset to its matched base model."
        )
    if not lens_meta.is_base_checkpoint_lens and target_model.is_base_checkpoint:
        raise LensCompatibilityError(
            f"IT-VS-BASE MISMATCH: Pretrained lens {lens_meta.asset_key!r} "
            f"(trained on {lens_meta.trained_on_hf_repo!r}) cannot be attached to "
            f"base checkpoint {target_model.model_id} ({target_model.hf_repo!r})."
        )

    # 2. Exact HF repo / checkpoint identity check
    if lens_meta.trained_on_hf_repo != target_model.hf_repo:
        raise LensCompatibilityError(
            f"CHECKPOINT MISMATCH: Lens {lens_meta.asset_key!r} targets "
            f"{lens_meta.trained_on_hf_repo!r} ({lens_meta.trained_on_model_id}), "
            f"not {target_model.hf_repo!r} ({target_model.model_id})."
        )

    # 3. Exact endpoint alignment check (H_39 vs H_40 on M4; L38 vs L39 on M3)
    if required_endpoint is not None and lens_meta.target_endpoint != required_endpoint:
        raise LensCompatibilityError(
            f"ENDPOINT MISMATCH: Lens {lens_meta.asset_key!r} targets "
            f"{lens_meta.target_endpoint!r} ({lens_meta.target_endpoint_label}), "
            f"but required_endpoint={required_endpoint!r} for {target_model.model_id}."
        )
    if (
        required_endpoint_label is not None
        and lens_meta.target_endpoint_label != required_endpoint_label
    ):
        raise LensCompatibilityError(
            f"ENDPOINT LABEL MISMATCH: Lens {lens_meta.asset_key!r} targets "
            f"{lens_meta.target_endpoint_label!r}, expected {required_endpoint_label!r}."
        )

    # 4. Source site & matrix width alignment check (e.g. 8192-d 4-stream residual vs 2048-d z_L)
    d_out, d_in = lens_meta.matrix_shape
    if d_out != target_model.hidden_width:
        raise LensCompatibilityError(
            f"OUTPUT WIDTH MISMATCH: Lens {lens_meta.asset_key!r} has d_out={d_out}, "
            f"expected {target_model.hidden_width} for {target_model.model_id}."
        )
    if d_in != target_model.hidden_width and not allow_residual_site_lift:
        raise LensCompatibilityError(
            f"SOURCE SITE / WIDTH MISMATCH: Lens {lens_meta.asset_key!r} maps "
            f"{lens_meta.source_site!r} (d_in={d_in}) rather than {target_model.hidden_width}-d "
            f"write site {target_model.site.site_name!r}. Compose with local injection_weights "
            "or pass allow_residual_site_lift=True explicitly."
        )
    if required_source_site is not None and lens_meta.source_site != required_source_site:
        if not allow_residual_site_lift:
            raise LensCompatibilityError(
                f"SOURCE SITE MISMATCH: Lens {lens_meta.asset_key!r} has source_site="
                f"{lens_meta.source_site!r}, expected {required_source_site!r}."
            )

    return LensSpec(
        family=lens_meta.family,
        model_id=target_model.model_id,
        layer=-1,
        source_site=lens_meta.source_site,
        target_endpoint=f"{lens_meta.target_endpoint}:{lens_meta.target_endpoint_label}",
        revision=lens_meta.revision,
        fitting_corpus_sha256=f"{lens_meta.fitting_corpus}:n={lens_meta.n_docs}",
        supervised=(lens_meta.family == LensFamily.JPP),
        is_pretrained_asset=True,
        asset_sha256=lens_meta.lfs_sha256,
    )


def compose_qwen4_residual_lens_with_injection(
    j_residual: np.ndarray,
    injection_weights: np.ndarray,
) -> np.ndarray:
    """Transport a [d, 4*d] Qwen4 4-stream residual lens to the d-wide pre-injection write z_L.

    For H_out_s = H_s + w_inj_s * z_L, the exact local write map is:
        J_write = sum_{s=0}^3 w_inj_s * J_residual[:, s*d : (s+1)*d].
    """
    j_res = np.asarray(j_residual, dtype=np.float64)
    w = np.asarray(injection_weights, dtype=np.float64).ravel()
    hc_count = w.shape[0]
    d_out, d_in = j_res.shape
    if d_in != hc_count * d_out:
        raise ValueError(
            f"Expected j_residual shape ({d_out}, {hc_count * d_out}), got {j_res.shape}"
        )
    blocks = j_res.reshape(d_out, hc_count, d_out)
    return np.einsum("s,osd->od", w, blocks)


def load_validated_pretrained_lens(
    artifact_path: str | Path,
    lens_meta: PretrainedLensMetadata,
    target_model: ModelSpec,
    *,
    layer: int,
    required_endpoint: str | None = "final",
    required_endpoint_label: str | None = None,
    required_source_site: str | None = None,
    allow_residual_site_lift: bool = False,
    verify_sha256: bool = True,
    expected_sha256: str | None = None,
    allow_prefix_sha256: bool = False,
) -> tuple[np.ndarray, LensSpec]:
    """Validate metadata identity + file SHA-256 and load layer matrix [d_out, d_in].

    Fail-closed checksum verification: when verify_sha256=True, requires a complete
    64-character hex digest (either expected_sha256 or lens_meta.lfs_sha256). Truncated
    digests are rejected unless allow_prefix_sha256=True is set explicitly, in which case
    actual_sha.startswith(expected) is still strictly enforced.
    """
    base_spec = validate_pretrained_lens_attachment(
        lens_meta,
        target_model,
        required_endpoint=required_endpoint,
        required_endpoint_label=required_endpoint_label,
        required_source_site=required_source_site,
        allow_residual_site_lift=allow_residual_site_lift,
    )
    p = Path(artifact_path)
    if not p.is_file():
        raise FileNotFoundError(f"Pretrained lens file not found: {p}")
    actual_sha = file_sha256(p)
    if verify_sha256:
        expected = (expected_sha256 or lens_meta.lfs_sha256 or "").strip().lower()
        if not expected:
            raise LensVerificationError(
                f"Missing expected SHA-256 digest for {lens_meta.asset_key!r} with "
                "verify_sha256=True; supply a full 64-char expected_sha256."
            )
        if len(expected) != 64:
            if not allow_prefix_sha256:
                raise LensVerificationError(
                    f"Incomplete catalog SHA-256 digest {expected!r} ({len(expected)} chars "
                    f"< 64) for {lens_meta.asset_key!r}; supply a complete 64-char "
                    "expected_sha256 or explicitly set allow_prefix_sha256=True."
                )
            if not actual_sha.startswith(expected):
                raise LensVerificationError(
                    f"SHA-256 prefix mismatch for {p.name}: expected prefix {expected!r}, "
                    f"got {actual_sha}."
                )
        elif actual_sha != expected:
            raise LensCompatibilityError(
                f"SHA-256 mismatch for {p.name}: expected {expected}, got {actual_sha}."
            )

    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            key = f"L{layer}" if f"L{layer}" in z.files else "J"
            mat = np.asarray(z[key], dtype=np.float64)
    else:
        obj = torch.load(p, map_location="cpu", weights_only=True)
        container = obj.get("J", obj.get("jacobians", obj)) if isinstance(obj, dict) else obj
        raw = (
            container[layer]
            if isinstance(container, dict) and layer in container
            else (container[str(layer)] if isinstance(container, dict) else container[layer])
        )
        mat = raw.detach().float().cpu().numpy().astype(np.float64)

    if tuple(mat.shape) != lens_meta.matrix_shape:
        raise LensCompatibilityError(
            f"Loaded matrix shape {tuple(mat.shape)} != declared metadata shape "
            f"{lens_meta.matrix_shape} for {lens_meta.asset_key!r}."
        )
    spec = LensSpec(
        family=base_spec.family,
        model_id=base_spec.model_id,
        layer=layer,
        source_site=base_spec.source_site,
        target_endpoint=base_spec.target_endpoint,
        revision=base_spec.revision,
        fitting_corpus_sha256=base_spec.fitting_corpus_sha256,
        supervised=base_spec.supervised,
        is_pretrained_asset=True,
        asset_sha256=actual_sha,
    )
    return mat, spec


# ---------------------------------------------------------------------------
# Orientation, Finite-Difference, and RelP Backward Consistency Verifiers
# ---------------------------------------------------------------------------


def _mean_row_cosine(a: np.ndarray, b: np.ndarray, *, eps: float = 1e-12) -> float:
    a2 = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b2 = np.atleast_2d(np.asarray(b, dtype=np.float64))
    dots = np.sum(a2 * b2, axis=-1)
    norms = np.linalg.norm(a2, axis=-1) * np.linalg.norm(b2, axis=-1)
    valid = norms > eps
    if not np.any(valid):
        return 0.0
    return float(np.mean(dots[valid] / norms[valid]))


def verify_lens_orientation(
    lens_matrix: np.ndarray,
    probe_deltas: np.ndarray,
    reference_outputs: np.ndarray,
    *,
    min_margin: float = 0.05,
    enforce: bool = True,
) -> dict[str, float]:
    """Verify [d_out, d_in] orientation: cos(v @ J.T, ref) vs transpose control cos(v @ J, ref).

    Matches Track 1 §4.2 orientation guard (prevents silent transpose bugs).
    """
    j = np.asarray(lens_matrix, dtype=np.float64)
    v = np.atleast_2d(np.asarray(probe_deltas, dtype=np.float64))
    ref = np.atleast_2d(np.asarray(reference_outputs, dtype=np.float64))
    if j.ndim != 2:
        raise ValueError(f"lens_matrix must be 2D, got {j.shape}")
    if v.shape[-1] != j.shape[1] or ref.shape[-1] != j.shape[0]:
        raise ValueError(
            f"Shape mismatch: J={j.shape}, probe_deltas={v.shape}, reference_outputs={ref.shape}"
        )

    pred_published = v @ j.T
    cos_published = _mean_row_cosine(pred_published, ref)

    if j.shape[0] == j.shape[1]:
        pred_transpose = v @ j
        cos_transpose = _mean_row_cosine(pred_transpose, ref)
    else:
        cos_transpose = float("nan")

    margin = cos_published - cos_transpose if not np.isnan(cos_transpose) else cos_published
    passed = bool(cos_published > 0.0 and margin >= min_margin)
    if enforce and not passed:
        raise LensVerificationError(
            f"Orientation verification failed: cos_published={cos_published:.6f}, "
            f"cos_transpose={cos_transpose:.6f}, margin={margin:.6f} < min_margin={min_margin:.6f}"
        )
    return {
        "cos_published": float(cos_published),
        "cos_transpose": float(cos_transpose),
        "margin": float(margin),
        "passed": float(1.0 if passed else 0.0),
    }


@torch.no_grad()
def _forward_final_repr_from_edited_z(
    adapter: BaseTorchModelAdapter,
    prompt_tokens: Sequence[int],
    *,
    layer: int,
    token_position: int,
    edited_z: torch.Tensor,
    target_endpoint: str = "final",
    include_final_norm: bool = True,
) -> tuple[torch.Tensor, dict[int, tuple[int, ...]]]:
    """Evaluate final hidden repr h_target from edited z_L and record downstream router top-k."""
    engine = PrimalLinearizationEngine(adapter)
    ids = torch.tensor([list(prompt_tokens)], dtype=torch.long, device=adapter.device)
    seq_len = int(ids.shape[1])
    pos = seq_len + token_position if token_position < 0 else token_position
    target_idx = engine._resolve_target_layer(target_endpoint)
    bb = adapter.backbone
    arch = engine.arch_family

    downstream_routes: dict[int, tuple[int, ...]] = {}

    if arch in {"qwen35_dense", "qwen35_moe"}:
        h = bb.embed_tokens(ids).float()
        for i in range(layer):
            h = bb.layers[i](h)
        blk = bb.layers[layer]
        post_attn = blk.forward_attention(h)
        z = blk.mlp(blk.post_attention_layernorm(post_attn)).clone()
        z[0, pos] = edited_z.to(z.dtype)
        h = post_attn + z
        for i in range(layer + 1, target_idx + 1):
            b_i = bb.layers[i]
            pa = b_i.forward_attention(h)
            mlp_in = b_i.post_attention_layernorm(pa)
            if arch == "qwen35_moe":
                _, top_idx, _ = b_i.mlp.route(mlp_in)
                downstream_routes[i] = tuple(int(x) for x in top_idx[0, pos].tolist())
            h = pa + b_i.mlp(mlp_in)
        out = bb.norm(h) if include_final_norm else h
        return out[0, pos].float(), downstream_routes

    if arch == "qwen4_moe":
        hc_count = int(bb.hyper_connection_mixer.hc_count)
        h = bb.embed_tokens(ids).repeat(1, 1, hc_count)
        for i in range(layer):
            h = bb.layers[i](h, input_ids=ids)
        blk = bb.layers[layer]
        post_attn = blk.forward_attention_and_ple(h, input_ids=ids)
        mlp_in, h_hat_m, _ = blk.mlp_hyper_connection.select(post_attn)
        w_inj_m = blk.mlp_hyper_connection.injection_weights(h_hat_m)
        z = blk.mlp(mlp_in).clone()
        z[0, pos] = edited_z.to(z.dtype)
        h = blk.mlp_hyper_connection.combine(post_attn, w_inj_m, z)
        for i in range(layer + 1, target_idx + 1):
            b_i = bb.layers[i]
            pa = b_i.forward_attention_and_ple(h, input_ids=ids)
            m_in, hh_m, _ = b_i.mlp_hyper_connection.select(pa)
            w_m = b_i.mlp_hyper_connection.injection_weights(hh_m)
            _, top_idx, _ = b_i.mlp.route(m_in)
            downstream_routes[i] = tuple(int(x) for x in top_idx[0, pos].tolist())
            h = b_i.mlp_hyper_connection.combine(pa, w_m, b_i.mlp(m_in))
        mixed = bb.hyper_connection_mixer(h)
        assert isinstance(mixed, torch.Tensor)
        return mixed[0, pos].float(), downstream_routes

    if arch == "gemma4_moe":
        h = bb.embed_tokens(ids) * float(bb.embed_scale)
        for i in range(layer):
            h = bb.layers[i](h)
        blk = bb.layers[layer]
        post_attn = blk.forward_attention(h)
        _, _, z_l, _ = blk.compute_dual_paths(post_attn)
        z_edit = z_l.clone()
        z_edit[0, pos] = edited_z.to(z_l.dtype)
        h = blk.finish_from_write(post_attn, z_edit)
        for i in range(layer + 1, target_idx + 1):
            b_i = bb.layers[i]
            pa = b_i.forward_attention(h)
            _, _, z_i, diag = b_i.compute_dual_paths(pa)
            downstream_routes[i] = tuple(int(x) for x in diag["top_k_index"][0, pos].tolist())
            h = b_i.finish_from_write(pa, z_i)
        out = bb.norm(h) if include_final_norm else h
        return out[0, pos].float(), downstream_routes

    if arch == "gemma4_dense":
        inputs_embeds = bb.embed_tokens(ids) * float(bb.embed_scale)
        pli_all = bb.compute_per_layer_inputs(ids, inputs_embeds)
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        h = inputs_embeds
        for i in range(layer):
            pli = pli_all[:, :, i, :] if pli_all is not None else None
            h = bb.layers[i](h, per_layer_input=pli, shared_kv_states=shared_kv)
        blk = bb.layers[layer]
        post_attn = blk.forward_attention(h, shared_kv_states=shared_kv)
        z_l = blk.mlp(blk.pre_feedforward_layernorm(post_attn)).clone()
        z_l[0, pos] = edited_z.to(z_l.dtype)
        pli_l = pli_all[:, :, layer, :] if pli_all is not None else None
        h = blk.finish_from_write(post_attn, z_l, per_layer_input=pli_l)
        for i in range(layer + 1, target_idx + 1):
            pli = pli_all[:, :, i, :] if pli_all is not None else None
            h = bb.layers[i](h, per_layer_input=pli, shared_kv_states=shared_kv)
        out = bb.norm(h) if include_final_norm else h
        return out[0, pos].float(), downstream_routes

    raise RuntimeError(f"Unsupported arch={arch!r}")


def verify_finite_difference_jacobian(
    adapter: BaseTorchModelAdapter,
    prompt_tokens: Sequence[int],
    *,
    layer: int,
    j_matrix: np.ndarray,
    token_position: int = -1,
    target_endpoint: str = "final",
    include_final_norm: bool = True,
    n_probes: int = 8,
    eps: float = 1e-4,
    seed: int = 0,
    min_cosine: float = 0.999,
    max_rel_err: float = 0.05,
    max_abs_err: float | None = None,
) -> dict[str, Any]:
    """Verify exact J-Lens against central finite differences off routing boundaries (§6.3)."""
    cap = adapter.capture_site(list(prompt_tokens), layer=layer, token_position=token_position)
    z0 = torch.as_tensor(cap["write_z"], dtype=torch.float32, device=adapter.device)
    d = int(z0.numel())
    j_np = np.asarray(j_matrix, dtype=np.float64)

    _, routes_clean = _forward_final_repr_from_edited_z(
        adapter,
        prompt_tokens,
        layer=layer,
        token_position=token_position,
        edited_z=z0,
        target_endpoint=target_endpoint,
        include_final_norm=include_final_norm,
    )

    rng = np.random.default_rng(seed)
    deltas: list[np.ndarray] = []
    fd_outputs: list[np.ndarray] = []
    pred_outputs: list[np.ndarray] = []
    routing_stable_count = 0

    for _ in range(n_probes):
        v = rng.standard_normal(d)
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        v_t = torch.as_tensor(v, dtype=torch.float32, device=adapter.device)

        h_plus, routes_p = _forward_final_repr_from_edited_z(
            adapter,
            prompt_tokens,
            layer=layer,
            token_position=token_position,
            edited_z=z0 + eps * v_t,
            target_endpoint=target_endpoint,
            include_final_norm=include_final_norm,
        )
        h_minus, routes_m = _forward_final_repr_from_edited_z(
            adapter,
            prompt_tokens,
            layer=layer,
            token_position=token_position,
            edited_z=z0 - eps * v_t,
            target_endpoint=target_endpoint,
            include_final_norm=include_final_norm,
        )
        if routes_p == routes_clean and routes_m == routes_clean:
            routing_stable_count += 1
            fd_jvp = ((h_plus - h_minus) / (2.0 * eps)).cpu().numpy().astype(np.float64)
            deltas.append(v)
            fd_outputs.append(fd_jvp)
            pred_outputs.append(j_np @ v)

    if not deltas:
        return {
            "n_probes": n_probes,
            "n_routing_stable": 0,
            "cosine": 0.0,
            "max_abs_err": float("inf"),
            "passed": False,
        }

    fd_mat = np.vstack(fd_outputs)
    pred_mat = np.vstack(pred_outputs)
    cos = _mean_row_cosine(pred_mat, fd_mat)
    max_abs = float(np.max(np.abs(pred_mat - fd_mat)))
    denom = float(np.linalg.norm(fd_mat))
    rel_l2 = float(np.linalg.norm(pred_mat - fd_mat) / denom) if denom > 0.0 else max_abs
    abs_ok = True if max_abs_err is None else (max_abs <= max_abs_err)
    return {
        "n_probes": n_probes,
        "n_routing_stable": routing_stable_count,
        "cosine": float(cos),
        "max_abs_err": max_abs,
        "rel_l2_err": rel_l2,
        "max_rel_err_tol": float(max_rel_err),
        "passed": bool((cos >= min_cosine) and (rel_l2 <= max_rel_err) and abs_ok),
    }


def verify_relp_conservation_and_consistency(
    mlp: GatedMLP,
    norm_mod: torch.nn.Module,
    x_seq: torch.Tensor,
    cotangents: torch.Tensor,
    *,
    relp_beta: float = 0.5,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify RelP Euler conservation (<x_bar, x> == <y_bar, y>) and autograd oracle match.

    Tests BOTH:
      1. Exact conservation on RMSNorm (LN-rule) and GatedMLP (half-rule beta=0.5).
      2. Exact match between @torch.no_grad() RelP VJP and an independent detached-gate /
         detached-RMS PyTorch autograd oracle.
    """
    x_f = x_seq.detach().float()
    cot_f = cotangents.detach().float()

    # 1. @torch.no_grad() primal + RelP VJP
    with torch.no_grad():
        x_normed, norm_cache = _rmsnorm_primal(x_f, norm_mod)
        y_mlp, mlp_cache = _gated_mlp_primal(x_normed, mlp)
        grad_x_normed = _gated_mlp_vjp(cot_f, mlp_cache, rules="relp", relp_beta=relp_beta)
        grad_x_relp = _rmsnorm_vjp(grad_x_normed, norm_cache, rules="relp")

        # Conservation check on GatedMLP: <grad_x_normed, x_normed> == <cot_f, y_mlp>
        lhs_mlp = (grad_x_normed * x_normed.unsqueeze(0)).sum(dim=(-1, -2))
        rhs_mlp = (cot_f * y_mlp.unsqueeze(0)).sum(dim=(-1, -2))
        mlp_conservation_err = float((lhs_mlp - rhs_mlp).abs().max().item())

        # Conservation check on full RMSNorm -> GatedMLP: <grad_x_relp, x_f> == <cot_f, y_mlp>
        lhs_full = (grad_x_relp * x_f.unsqueeze(0)).sum(dim=(-1, -2))
        full_conservation_err = float((lhs_full - rhs_mlp).abs().max().item())

    # 2. Independent PyTorch autograd RelP reference (detached RMS & secant-linearized half-rule)
    oracle_rows: list[torch.Tensor] = []
    for k in range(cot_f.shape[0]):
        x_var = x_f.clone().requires_grad_(True)
        # Detached RMS scalar (LN-rule)
        r_det = norm_cache["r"].detach()
        w_raw, _ = _norm_effective_weight_and_eps(norm_cache["mod"])
        w_eff = w_raw.to(device=x_var.device, dtype=torch.float32) if w_raw is not None else None
        xn = x_var * r_det * w_eff if w_eff is not None else x_var * r_det

        g_lin = F.linear(xn, mlp.gate_proj.weight.detach().float())
        u_lin = F.linear(xn, mlp.up_proj.weight.detach().float())
        # Half-rule surrogate with identical forward & exact RelP backward:
        #   beta * (secant(g).detach() * g * u.detach()) + (1-beta) * (phi(g).detach() * u)
        sec_det = _activation_secant(g_lin.detach(), mlp.activation)
        phi_det = sec_det * g_lin.detach()
        m_relp = relp_beta * (sec_det * g_lin * u_lin.detach()) + (1.0 - relp_beta) * (
            phi_det * u_lin
        )
        y_relp = F.linear(m_relp, mlp.down_proj.weight.detach().float())
        scalar = (y_relp * cot_f[k]).sum()
        (gx_oracle,) = torch.autograd.grad(scalar, x_var)
        oracle_rows.append(gx_oracle.detach())

    oracle_grad = torch.stack(oracle_rows, dim=0)
    oracle_max_abs_err = float((grad_x_relp - oracle_grad).abs().max().item())
    passed = bool(
        mlp_conservation_err <= atol
        and full_conservation_err <= atol
        and oracle_max_abs_err <= atol
    )
    return {
        "mlp_conservation_err": mlp_conservation_err,
        "full_conservation_err": full_conservation_err,
        "oracle_max_abs_err": oracle_max_abs_err,
        "passed": passed,
    }
