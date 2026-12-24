"""Concrete §9.1-9.4 LocalNeuronRecorder with mandatory write-reconstruction verification."""

from __future__ import annotations

from typing import Any

import numpy as np

from causal_lenses.neurons.base import (
    NeuronContributionSummary,
    NeuronRecorder,
    NeuronSignTriple,
)
from causal_lenses.neurons.metrics import (
    compute_signed_distribution_stats,
    verify_neuron_write_reconstruction,
)


class NeuronReconstructionError(AssertionError):
    """Raised when signed neuron contributions fail to reconstruct the native layer write z_L."""


# Default reconstruction tolerances by source model dtype:
# - float64/float32: strict 1e-4 relative / 1e-5 absolute
# - float16: 5e-3 relative / 5e-3 absolute (10-bit mantissa)
# - bfloat16: 2.5e-2 relative / 1.5e-2 absolute (7-bit mantissa, eps ~= 7.8e-3)
DTYPE_RECONSTRUCTION_TOLS: dict[str, tuple[float, float]] = {
    "float64": (1e-4, 1e-5),
    "float32": (1e-4, 1e-5),
    "float16": (5e-3, 5e-3),
    "bfloat16": (2.5e-2, 1.5e-2),
}


def _normalize_dtype_name(source_dtype: str | None) -> str:
    if not source_dtype:
        return "float64"
    s = str(source_dtype).strip().lower().replace("torch.", "")
    if s in DTYPE_RECONSTRUCTION_TOLS:
        return s
    if "bfloat16" in s or "bf16" in s:
        return "bfloat16"
    if "float16" in s or "fp16" in s:
        return "float16"
    if "float32" in s or "fp32" in s:
        return "float32"
    return "float64"


def _sign_int(val: float, *, zero_tol: float = 1e-15) -> int:
    if val > zero_tol:
        return 1
    if val < -zero_tol:
        return -1
    return 0


def compute_m7_outer_residual_decomposition(
    *,
    write_no_bias: np.ndarray,
    outer_norm_scale: np.ndarray,
    layer_scalar: float,
    bias_offset: np.ndarray | None = None,
    delta_write: np.ndarray | None = None,
    realized_outer_delta: np.ndarray | None = None,
    lens_answer_vector: np.ndarray | None = None,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute exact 3-part additive M7 outer-norm & layer_scalar residual decomposition.

    Decomposes the gap between realized outer output delta (e.g., BF16) and the frozen
    recipient-RMS linear predictor without bias offset into:
      res_total == res_bias + res_norm + res_float
    and converts each residual vector to guaranteed margin-nats upper bounds via
    ||u^T A_L||_2 * ||res||_2.
    """
    z_nb = np.asarray(write_no_bias, dtype=np.float64).ravel()
    w_outer = np.asarray(outer_norm_scale, dtype=np.float64).ravel()
    s = float(layer_scalar)
    b_off = (
        np.asarray(bias_offset, dtype=np.float64).ravel()
        if bias_offset is not None
        else np.zeros_like(z_nb)
    )
    if not (z_nb.shape == w_outer.shape == b_off.shape):
        raise ValueError(
            f"Shape mismatch in outer residual decomposition: write={z_nb.shape}, "
            f"outer_norm_scale={w_outer.shape}, bias_offset={b_off.shape}"
        )

    z_0 = z_nb + b_off
    dz = (
        np.asarray(delta_write, dtype=np.float64).ravel() if delta_write is not None else z_0.copy()
    )
    z_1 = z_0 + dz

    def _exact_outer(vec: np.ndarray) -> np.ndarray:
        inv_rms = 1.0 / np.sqrt(float(np.mean(vec * vec)) + float(eps))
        return s * (vec * inv_rms * w_outer)

    y_0_f64 = _exact_outer(z_0)
    y_1_f64 = _exact_outer(z_1)
    delta_y_f64 = y_1_f64 - y_0_f64
    delta_y_realized = (
        np.asarray(realized_outer_delta, dtype=np.float64).ravel()
        if realized_outer_delta is not None
        else delta_y_f64
    )

    inv_rms_0 = 1.0 / np.sqrt(float(np.mean(z_0 * z_0)) + float(eps))
    inv_rms_nb = 1.0 / np.sqrt(float(np.mean(z_nb * z_nb)) + float(eps))
    delta_y_lin_no_bias = s * (dz * inv_rms_nb * w_outer)
    delta_y_lin_exact_rms = s * (dz * inv_rms_0 * w_outer)

    res_bias = delta_y_lin_exact_rms - delta_y_lin_no_bias
    res_norm = delta_y_f64 - delta_y_lin_exact_rms
    res_float = delta_y_realized - delta_y_f64
    res_total = delta_y_realized - delta_y_lin_no_bias
    identity_err = float(np.max(np.abs(res_total - (res_bias + res_norm + res_float))))

    out: dict[str, Any] = {
        "layer_scalar": s,
        "eps": float(eps),
        "res_bias": res_bias,
        "res_norm": res_norm,
        "res_float": res_float,
        "res_total": res_total,
        "res_bias_l2": float(np.linalg.norm(res_bias)),
        "res_norm_l2": float(np.linalg.norm(res_norm)),
        "res_float_l2": float(np.linalg.norm(res_float)),
        "res_total_l2": float(np.linalg.norm(res_total)),
        "identity_max_abs_err": identity_err,
    }
    if lens_answer_vector is not None:
        u_a = np.asarray(lens_answer_vector, dtype=np.float64).ravel()
        u_a_norm = float(np.linalg.norm(u_a))
        out["actual_margin_err_nats"] = abs(float(u_a @ res_total))
        out["bound_total_nats"] = u_a_norm * out["res_total_l2"]
        out["bound_bias_nats"] = u_a_norm * out["res_bias_l2"]
        out["bound_norm_nats"] = u_a_norm * out["res_norm_l2"]
        out["bound_float_nats"] = u_a_norm * out["res_float_l2"]
        out["bound_sum_parts_nats"] = (
            out["bound_bias_nats"] + out["bound_norm_nats"] + out["bound_float_nats"]
        )
    return out


class LocalNeuronRecorder(NeuronRecorder):
    """Concrete Interface #5 (§9.1-9.4): exact signed neuron decomposition & reconstruction guard.

    Decomposes a feed-forward/MoE write as c_{e,n}(x) = p_e(x) a_{e,n}(x) w_{e,n},
    projects onto u^T A_L to obtain signed scores s_{e,n}^A(x), logs & asserts
    ||sum c - z_L|| / ||z_L|| within dtype-aware tolerance, computes zero-mass-safe §9.4
    statistics, and supports M7's 3-part outer-norm/layer_scalar/bias residual decomposition.
    """

    def __init__(
        self,
        *,
        model_id: str = "unknown",
        layer: int = 0,
        lens_family: str = "J",
        recon_rtol: float | None = None,
        recon_atol: float | None = None,
    ) -> None:
        self.model_id = model_id
        self.layer = int(layer)
        self.lens_family = lens_family
        self.recon_rtol = float(recon_rtol) if recon_rtol is not None else None
        self.recon_atol = float(recon_atol) if recon_atol is not None else None

    def _resolve_tols(
        self,
        *,
        source_dtype: str | None,
        recon_rtol: float | None,
        recon_atol: float | None,
    ) -> tuple[float, float, str]:
        dt_name = _normalize_dtype_name(source_dtype)
        def_rtol, def_atol = DTYPE_RECONSTRUCTION_TOLS[dt_name]
        eff_rtol = (
            float(recon_rtol)
            if recon_rtol is not None
            else (self.recon_rtol if self.recon_rtol is not None else def_rtol)
        )
        eff_atol = (
            float(recon_atol)
            if recon_atol is not None
            else (self.recon_atol if self.recon_atol is not None else def_atol)
        )
        return eff_rtol, eff_atol, dt_name

    def record_local_contributions(
        self,
        *,
        pre_activations: np.ndarray,
        down_proj_weight: np.ndarray,
        routing_weights: np.ndarray | None,
        lens_answer_vector: np.ndarray,
        path_labels: tuple[str, ...],
        neuron_ids: tuple[str, ...],
        outer_norm_scale: np.ndarray | None = None,
        layer_scalar: float | None = None,
        bias_offset: np.ndarray | None = None,
        delta_write: np.ndarray | None = None,
        realized_outer_delta: np.ndarray | None = None,
        outer_norm_eps: float = 1e-6,
        expected_write_z: np.ndarray | None = None,
        gate_pre_activations: np.ndarray | None = None,
        baseline_signed_scores: np.ndarray | None = None,
        source_dtype: str | None = None,
        recon_rtol: float | None = None,
        recon_atol: float | None = None,
        model_id: str | None = None,
        layer: int | None = None,
        lens_family: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
        enforce_reconstruction: bool = True,
    ) -> NeuronContributionSummary:
        """Compute local signed neuron contributions s_{e,n}^A = p_e a_{e,n} (u^T A_L w_{e,n}).

        Preserves raw pre_activations separately from routing_weights so negative routing scales
        (such as Gemma 4 M7 unconstrained per_expert_scale) never flip gated_activation_sign.
        """
        acts = np.asarray(pre_activations, dtype=np.float64).ravel()
        w = np.asarray(down_proj_weight, dtype=np.float64)
        u_a = np.asarray(lens_answer_vector, dtype=np.float64).ravel()

        if w.ndim != 2 or w.shape[1] != acts.shape[0]:
            raise ValueError(
                f"down_proj_weight shape {w.shape} incompatible with {acts.shape[0]} neurons"
            )
        if u_a.shape[0] != w.shape[0]:
            raise ValueError(
                f"lens_answer_vector len {u_a.shape[0]} != write dimension {w.shape[0]}"
            )
        if not (len(path_labels) == len(neuron_ids) == acts.shape[0]):
            raise ValueError("path_labels, neuron_ids, and pre_activations must have equal length")

        if routing_weights is not None:
            p_w = np.asarray(routing_weights, dtype=np.float64).ravel()
            if p_w.shape != acts.shape:
                raise ValueError(
                    f"routing_weights shape {p_w.shape} != pre_activations shape {acts.shape}"
                )
            eff_acts = p_w * acts
        else:
            p_w = None
            eff_acts = acts

        eff_rtol, eff_atol, dt_name = self._resolve_tols(
            source_dtype=source_dtype,
            recon_rtol=recon_rtol,
            recon_atol=recon_atol,
        )

        # Exact vector write reconstruction: z_hat = sum_i c_i = W @ eff_acts (+ optional bias)
        recon_write_no_bias = w @ eff_acts
        b_vec = (
            np.asarray(bias_offset, dtype=np.float64).ravel()
            if bias_offset is not None
            else np.zeros_like(recon_write_no_bias)
        )
        recon_write = recon_write_no_bias + b_vec
        target_z = (
            np.asarray(expected_write_z, dtype=np.float64).ravel()
            if expected_write_z is not None
            else recon_write
        )
        recon_report = verify_neuron_write_reconstruction(
            eff_acts,
            w,
            target_z - b_vec,
            rtol=eff_rtol,
            atol=eff_atol,
        )
        recon_passed = bool(
            recon_report["rel_l2_err"] <= eff_rtol or recon_report["max_abs_err"] <= eff_atol
        )
        if enforce_reconstruction and expected_write_z is not None and not recon_passed:
            raise NeuronReconstructionError(
                f"Write reconstruction failed for {model_id or self.model_id} "
                f"L{self.layer if layer is None else layer} (source_dtype={dt_name}): "
                f"rel_l2_err={recon_report['rel_l2_err']:.3e} (tol={eff_rtol:.3e}), "
                f"max_abs_err={recon_report['max_abs_err']:.3e} (tol={eff_atol:.3e})"
            )

        # Signed readout projections: proj_i = u^T A_L w_i; score_i = eff_act_i * proj_i
        unit_projections = u_a @ w  # shape (n_neurons,)
        signed_scores = eff_acts * unit_projections

        # Linear projection identity check: sum_i s_i == (u^T A_L) @ (target_z - bias)
        proj_target = float(u_a @ (target_z - b_vec))
        proj_sum = float(np.sum(signed_scores))
        proj_identity_err = abs(proj_sum - proj_target)

        # §9.4 zero-mass-safe distribution stats
        dist_stats = compute_signed_distribution_stats(signed_scores)

        # §9.2 pole and gate-openness accounting using RAW gated activations (never flipped by
        # negative routing weights such as M7 per_expert_scale!)
        if gate_pre_activations is not None:
            g_pre = np.asarray(gate_pre_activations, dtype=np.float64).ravel()
            if g_pre.shape != acts.shape:
                raise ValueError(
                    f"gate_pre_activations shape {g_pre.shape} != pre_activations {acts.shape}"
                )
            gate_open_mask = g_pre > 0.0
            active_pos_count = int(np.sum(gate_open_mask & (acts > 0.0)))
            active_neg_count = int(np.sum(gate_open_mask & (acts < 0.0)))
            closed_gate_abs_mass = float(np.sum(np.abs(signed_scores[~gate_open_mask])))
        else:
            active_pos_count = int(np.sum(acts > 0.0))
            active_neg_count = int(np.sum(acts < 0.0))
            closed_gate_abs_mass = None

        # Preserve §9.2 three distinct signs (raw gated activation, answer projection, delta sign)
        if baseline_signed_scores is not None:
            base_s = np.asarray(baseline_signed_scores, dtype=np.float64).ravel()
            delta_s = signed_scores - base_s
        else:
            delta_s = np.zeros_like(signed_scores)

        sign_triples = tuple(
            NeuronSignTriple(
                gated_activation_sign=_sign_int(float(a_i)),
                answer_projection_sign=_sign_int(float(p_i)),
                edited_minus_clean_sign=_sign_int(float(d_i)),
            )
            for a_i, p_i, d_i in zip(acts, unit_projections, delta_s, strict=True)
        )

        # Optional M7 3-part outer-norm / layer_scalar / bias residual decomposition
        outer_decomp: dict[str, Any] | None = None
        if outer_norm_scale is not None or layer_scalar is not None or bias_offset is not None:
            eff_outer_scale = (
                np.asarray(outer_norm_scale, dtype=np.float64).ravel()
                if outer_norm_scale is not None
                else np.ones_like(recon_write_no_bias)
            )
            eff_layer_scalar = float(layer_scalar) if layer_scalar is not None else 1.0
            outer_decomp = compute_m7_outer_residual_decomposition(
                write_no_bias=recon_write_no_bias,
                outer_norm_scale=eff_outer_scale,
                layer_scalar=eff_layer_scalar,
                bias_offset=b_vec,
                delta_write=delta_write,
                realized_outer_delta=realized_outer_delta,
                lens_answer_vector=u_a,
                eps=outer_norm_eps,
            )

        meta: dict[str, Any] = {
            "source_dtype": dt_name,
            "recon_rtol": eff_rtol,
            "recon_atol": eff_atol,
            "reconstruction_max_abs_err": float(recon_report["max_abs_err"]),
            "reconstruction_rel_l2_err": float(recon_report["rel_l2_err"]),
            "reconstruction_passed": recon_passed,
            "write_l2_norm": float(np.linalg.norm(target_z)),
            "linear_projection_sum": proj_sum,
            "linear_projection_target": proj_target,
            "linear_projection_identity_err": float(proj_identity_err),
            "is_zero_mass": dist_stats.is_zero_mass,
            "total_signed": dist_stats.total_signed,
            "total_abs": dist_stats.total_abs,
            "positive_fraction": dist_stats.positive_fraction,
            "active_positive_pole_count": active_pos_count,
            "active_negative_pole_count": active_neg_count,
            "closed_gate_abs_mass": closed_gate_abs_mass,
            "has_negative_routing_weights": bool(p_w is not None and np.any(p_w < 0.0)),
            "sign_triples": sign_triples,
        }
        if outer_decomp is not None:
            meta["outer_residual_decomposition"] = outer_decomp
        if extra_metadata:
            meta.update(extra_metadata)

        return NeuronContributionSummary(
            model_id=model_id or self.model_id,
            layer=self.layer if layer is None else int(layer),
            lens_family=lens_family or self.lens_family,
            signed_scores=signed_scores,
            path_labels=tuple(path_labels),
            neuron_ids=tuple(neuron_ids),
            reconstruction_max_abs_err=float(recon_report["max_abs_err"]),
            cancellation=(
                float(dist_stats.cancellation)
                if dist_stats.cancellation is not None
                else float("nan")
            ),
            concentration=(
                float(dist_stats.concentration)
                if dist_stats.concentration is not None
                else float("nan")
            ),
            n_eff=float(dist_stats.n_eff) if dist_stats.n_eff is not None else 0.0,
            metadata=meta,
        )

    def record_from_adapter(
        self,
        adapter: Any,
        prompt_tokens: list[int],
        *,
        layer: int,
        lens_family: str,
        lens_answer_vector: np.ndarray,
        token_position: int = -1,
        outer_norm_scale: np.ndarray | None = None,
        layer_scalar: float | None = None,
        bias_offset: np.ndarray | None = None,
        enforce_reconstruction: bool = True,
    ) -> NeuronContributionSummary:
        """Extract exact §9.1 neuron decomposition directly from any Wave 1/2 ModelAdapter."""
        internals = adapter.extract_neuron_internals(
            prompt_tokens, layer=layer, token_position=token_position
        )
        # Preserve raw gated activations separately from routing_weights when available
        # so M7 negative per_expert_scale never flips gated_activation_sign.
        raw_acts = internals.get("gated_activations", internals["effective_activations"])
        r_weights = internals.get("routing_weights", None)
        src_dtype = internals.get("source_dtype", str(getattr(adapter, "dtype", "float32")))
        return self.record_local_contributions(
            pre_activations=raw_acts,
            down_proj_weight=internals["down_proj"],
            routing_weights=r_weights,
            lens_answer_vector=lens_answer_vector,
            path_labels=internals["path_labels"],
            neuron_ids=internals["neuron_ids"],
            outer_norm_scale=outer_norm_scale,
            layer_scalar=layer_scalar,
            bias_offset=bias_offset,
            expected_write_z=internals["write_z"],
            gate_pre_activations=internals["gate_pre_activations"],
            source_dtype=src_dtype,
            model_id=adapter.model_spec.model_id,
            layer=layer,
            lens_family=lens_family,
            extra_metadata={
                "realized_branch_scales": internals.get("realized_branch_scales", {}),
            },
            enforce_reconstruction=enforce_reconstruction,
        )
