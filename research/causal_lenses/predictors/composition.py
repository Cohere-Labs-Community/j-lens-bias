"""Blind degree-<=2 composition, third-difference interaction recovery, and §10.1 bounds.

Implements:
  - Feasible blind degree-<=2 composite forecast computed strictly from frozen single & paired
    predictions:
        y_hat_111(<=2) = y_hat_110 + y_hat_101 + y_hat_011 - y_hat_100 - y_hat_010 - y_hat_001
  - Blind conditional increment forecasts (D_full, D_G, D_E, D_S) via prediction differencing,
  - Post-unblinding third-difference interaction tau recovery scorer (fail-closed if firewall
    is still sealed!) plus non-blind explanatory degree-2 reference (outside blind leaderboard),
  - §10.1 finite-precision MAE lower-bound calculator max(0, (|I_obs - I_pred| - N*eps) / N)
    for both 4-cell shared-face (GS and ES) and 8-cell full-cube bounds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from causal_lenses.interventions.identity import EmbargoFirewall, SealedTargetLeakageError
from causal_lenses.predictors.design_checks import (
    degree2_composite_forecast,
    interaction_mae_lower_bound,
    signed_third_difference,
)

SIX_TRAIN_CELLS: tuple[str, ...] = ("100", "010", "001", "110", "101", "011")
ALL_EIGHT_CELLS: tuple[str, ...] = ("000", "100", "010", "001", "110", "101", "011", "111")


@dataclass(frozen=True)
class BlindCompositeForecasts:
    """Strictly blind composite predictions derived purely from frozen clean-run predictions."""

    pair_ids: tuple[str, ...]
    composite_deg2_111: np.ndarray
    direct_111: np.ndarray | None
    predicted_tau: np.ndarray | None
    conditional_increments: dict[str, np.ndarray] | None
    max_abs_predicted_tau: float | None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": len(self.pair_ids),
            "mean_composite_deg2_111": float(np.mean(self.composite_deg2_111))
            if len(self.composite_deg2_111)
            else 0.0,
            "mean_direct_111": float(np.mean(self.direct_111))
            if self.direct_111 is not None and len(self.direct_111)
            else None,
            "max_abs_predicted_tau": self.max_abs_predicted_tau,
            "has_conditional_increments": self.conditional_increments is not None,
        }


@dataclass(frozen=True)
class InteractionRecoveryReport:
    """Post-unblinding §10.2 interaction recovery and direct-vs-composite comparison."""

    n_pairs: int
    direct_111_mae: float
    composite_deg2_111_mae: float
    direct_minus_composite_mae: float
    tau_observed_mean: float
    tau_observed_mae_vs_zero: float
    tau_predicted_mae: float
    tau_predicted_rmse: float
    tau_spearman_r: float | None
    tau_sign_accuracy: float | None
    tau_mae_fraction_recovered: float | None
    tau_fraction_suppressed_below_floor: bool
    explanatory_nonblind_deg2_mae: float
    explanatory_label: str = "NON_BLIND_EXPLANATORY_ONLY"

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": int(self.n_pairs),
            "direct_111_mae": float(self.direct_111_mae),
            "composite_deg2_111_mae": float(self.composite_deg2_111_mae),
            "direct_minus_composite_mae": float(self.direct_minus_composite_mae),
            "tau_observed_mean": float(self.tau_observed_mean),
            "tau_observed_mae_vs_zero": float(self.tau_observed_mae_vs_zero),
            "tau_predicted_mae": float(self.tau_predicted_mae),
            "tau_predicted_rmse": float(self.tau_predicted_rmse),
            "tau_spearman_r": self.tau_spearman_r,
            "tau_sign_accuracy": self.tau_sign_accuracy,
            "tau_mae_fraction_recovered": self.tau_mae_fraction_recovered,
            "tau_fraction_suppressed_below_floor": bool(self.tau_fraction_suppressed_below_floor),
            "explanatory_nonblind_deg2_mae": float(self.explanatory_nonblind_deg2_mae),
            "explanatory_label": self.explanatory_label,
        }


@dataclass(frozen=True)
class InteractionLowerBoundReport:
    """§10.1 finite-precision lower bounds for 4-cell shared faces (GS, ES) and 8-cell full cube."""

    n_pairs: int
    margin_eps_nats: float
    vector_residual_l2: float | None
    lens_operator_norm: float | None
    effective_total_eps_nats: float
    # 4-cell GS shared-face bound: {000, 100, 001, 101}
    mean_abs_i_gs_obs: float
    mean_lower_bound_gs_4cell: float
    per_pair_lower_bound_gs_4cell: np.ndarray
    empirical_mae_gs_4cell: float | None
    gs_bound_satisfied: bool | None
    # 4-cell ES shared-face bound: {000, 010, 001, 011}
    mean_abs_i_es_obs: float
    mean_lower_bound_es_4cell: float
    per_pair_lower_bound_es_4cell: np.ndarray
    empirical_mae_es_4cell: float | None
    es_bound_satisfied: bool | None
    # 8-cell full-cube bound: {000..111}
    mean_abs_tau_obs: float
    mean_lower_bound_cube_8cell: float
    per_pair_lower_bound_cube_8cell: np.ndarray
    empirical_mae_cube_8cell: float | None
    cube_bound_satisfied: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": int(self.n_pairs),
            "margin_eps_nats": float(self.margin_eps_nats),
            "vector_residual_l2": self.vector_residual_l2,
            "lens_operator_norm": self.lens_operator_norm,
            "effective_total_eps_nats": float(self.effective_total_eps_nats),
            "mean_abs_i_gs_obs": float(self.mean_abs_i_gs_obs),
            "mean_lower_bound_gs_4cell": float(self.mean_lower_bound_gs_4cell),
            "empirical_mae_gs_4cell": self.empirical_mae_gs_4cell,
            "gs_bound_satisfied": self.gs_bound_satisfied,
            "mean_abs_i_es_obs": float(self.mean_abs_i_es_obs),
            "mean_lower_bound_es_4cell": float(self.mean_lower_bound_es_4cell),
            "empirical_mae_es_4cell": self.empirical_mae_es_4cell,
            "es_bound_satisfied": self.es_bound_satisfied,
            "mean_abs_tau_obs": float(self.mean_abs_tau_obs),
            "mean_lower_bound_cube_8cell": float(self.mean_lower_bound_cube_8cell),
            "empirical_mae_cube_8cell": self.empirical_mae_cube_8cell,
            "cube_bound_satisfied": self.cube_bound_satisfied,
        }


def _validate_cell_mapping(
    cell_arrays: Mapping[str, np.ndarray], required_cells: Sequence[str]
) -> int:
    missing = [c for c in required_cells if c not in cell_arrays]
    if missing:
        raise KeyError(f"Missing required cell keys: {missing}")
    lengths = {len(np.asarray(cell_arrays[c]).ravel()) for c in required_cells}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent pair lengths across cells: {lengths}")
    n = next(iter(lengths))
    if n == 0:
        raise ValueError("Cell arrays must be non-empty")
    return n


def compute_blind_composite_predictions(
    predictions_by_cell: Mapping[str, np.ndarray],
    *,
    pair_ids: Sequence[str] | None = None,
) -> BlindCompositeForecasts:
    """Compute §10.2 degree-<=2 feasible blind composite strictly from frozen predictions.

    Formula per pair:
        y_hat_111(<=2) = y_hat_110 + y_hat_101 + y_hat_011 - y_hat_100 - y_hat_010 - y_hat_001
    """
    n = _validate_cell_mapping(predictions_by_cell, SIX_TRAIN_CELLS)
    resolved_pairs = (
        tuple(str(p) for p in pair_ids)
        if pair_ids is not None
        else tuple(f"pair_{i:04d}" for i in range(n))
    )
    if len(resolved_pairs) != n:
        raise ValueError(f"pair_ids length ({len(resolved_pairs)}) != cell array length ({n})")

    arr = {c: np.asarray(predictions_by_cell[c], dtype=np.float64).ravel() for c in SIX_TRAIN_CELLS}
    composite = np.array(
        [
            degree2_composite_forecast({c: float(arr[c][i]) for c in SIX_TRAIN_CELLS})
            for i in range(n)
        ],
        dtype=np.float64,
    )

    direct_111: np.ndarray | None = None
    predicted_tau: np.ndarray | None = None
    cond_inc: dict[str, np.ndarray] | None = None
    max_tau: float | None = None

    if "111" in predictions_by_cell:
        direct_111 = np.asarray(predictions_by_cell["111"], dtype=np.float64).ravel()
        if len(direct_111) != n:
            raise ValueError("Cell '111' prediction array length does not match other cells")
        p000 = (
            np.asarray(predictions_by_cell["000"], dtype=np.float64).ravel()
            if "000" in predictions_by_cell
            else np.zeros(n, dtype=np.float64)
        )
        predicted_tau = np.array(
            [
                signed_third_difference(
                    {
                        "000": float(p000[i]),
                        "100": float(arr["100"][i]),
                        "010": float(arr["010"][i]),
                        "001": float(arr["001"][i]),
                        "110": float(arr["110"][i]),
                        "101": float(arr["101"][i]),
                        "011": float(arr["011"][i]),
                        "111": float(direct_111[i]),
                    }
                )
                for i in range(n)
            ],
            dtype=np.float64,
        )
        max_tau = float(np.max(np.abs(predicted_tau)))
        cond_inc = {
            "D_full": direct_111 - p000,
            "D_G": direct_111 - arr["011"],
            "D_E": direct_111 - arr["101"],
            "D_S": direct_111 - arr["110"],
        }

    return BlindCompositeForecasts(
        pair_ids=resolved_pairs,
        composite_deg2_111=composite,
        direct_111=direct_111,
        predicted_tau=predicted_tau,
        conditional_increments=cond_inc,
        max_abs_predicted_tau=max_tau,
    )


def score_interaction_recovery(
    firewall: EmbargoFirewall,
    *,
    observed_by_cell: Mapping[str, np.ndarray],
    predicted_by_cell: Mapping[str, np.ndarray],
    eps_floor: float = 0.005,
) -> InteractionRecoveryReport:
    """Post-unblinding §10.2 scorer for direct 111, blind degree-<=2 composite, and tau recovery.

    Fail-closed: raises SealedTargetLeakageError if called before firewall.unblind().
    """
    if not firewall.is_unblinded:
        raise SealedTargetLeakageError(
            "Interaction recovery scoring accesses sealed 111 outcomes and is strictly forbidden "
            "prior to authorized firewall.unblind() (§10.2, §13.4)."
        )

    n = _validate_cell_mapping(observed_by_cell, ALL_EIGHT_CELLS)
    _validate_cell_mapping(predicted_by_cell, SIX_TRAIN_CELLS + ("111",))

    obs = {c: np.asarray(observed_by_cell[c], dtype=np.float64).ravel() for c in ALL_EIGHT_CELLS}
    pred_comp = compute_blind_composite_predictions(predicted_by_cell)
    assert pred_comp.direct_111 is not None
    assert pred_comp.predicted_tau is not None

    y_111_obs = obs["111"] - obs["000"]
    direct_mae = float(np.mean(np.abs(pred_comp.direct_111 - y_111_obs)))
    composite_mae = float(np.mean(np.abs(pred_comp.composite_deg2_111 - y_111_obs)))

    tau_obs = np.array(
        [signed_third_difference({c: float(obs[c][i]) for c in ALL_EIGHT_CELLS}) for i in range(n)],
        dtype=np.float64,
    )
    tau_pred = pred_comp.predicted_tau

    # Non-blind explanatory oracle degree-2 reference: uses observed singles & doubles.
    # Its error on y_111 is identically -tau_obs.
    obs_y = {c: obs[c] - obs["000"] for c in SIX_TRAIN_CELLS}
    nonblind_deg2 = (
        obs_y["110"] + obs_y["101"] + obs_y["011"] - obs_y["100"] - obs_y["010"] - obs_y["001"]
    )
    nonblind_mae = float(np.mean(np.abs(nonblind_deg2 - y_111_obs)))

    tau_zero_mae = float(np.mean(np.abs(tau_obs)))
    tau_pred_mae = float(np.mean(np.abs(tau_pred - tau_obs)))
    tau_pred_rmse = float(np.sqrt(np.mean((tau_pred - tau_obs) ** 2)))

    if np.std(tau_pred) <= 1e-15 or np.std(tau_obs) <= 1e-15:
        spearman_val: float | None = None
    else:
        r_res = spearmanr(tau_pred, tau_obs)
        spearman_val = float(r_res.statistic) if np.isfinite(r_res.statistic) else None

    above_floor_mask = np.abs(tau_obs) >= eps_floor
    if np.any(above_floor_mask):
        sign_acc: float | None = float(
            np.mean(np.sign(tau_pred[above_floor_mask]) == np.sign(tau_obs[above_floor_mask]))
        )
    else:
        sign_acc = None

    suppressed = tau_zero_mae < eps_floor
    frac_recovered = None if suppressed else float(1.0 - tau_pred_mae / tau_zero_mae)

    return InteractionRecoveryReport(
        n_pairs=n,
        direct_111_mae=direct_mae,
        composite_deg2_111_mae=composite_mae,
        direct_minus_composite_mae=direct_mae - composite_mae,
        tau_observed_mean=float(np.mean(tau_obs)),
        tau_observed_mae_vs_zero=tau_zero_mae,
        tau_predicted_mae=tau_pred_mae,
        tau_predicted_rmse=tau_pred_rmse,
        tau_spearman_r=spearman_val,
        tau_sign_accuracy=sign_acc,
        tau_mae_fraction_recovered=frac_recovered,
        tau_fraction_suppressed_below_floor=suppressed,
        explanatory_nonblind_deg2_mae=nonblind_mae,
    )


def compute_interaction_lower_bounds(
    observed_by_cell: Mapping[str, np.ndarray],
    *,
    predicted_by_cell: Mapping[str, np.ndarray] | None = None,
    margin_eps: float = 0.0,
    vector_residual_l2: float | None = None,
    lens_operator_norm: float | None = None,
) -> InteractionLowerBoundReport:
    """Compute §10.1 finite-precision MAE lower bounds for 4-cell shared faces and 8-cell full cube.

    Applies:
        MAE_N >= max(0, (|I(y) - I(y_hat)| - N * eps_total) / N)
    separately for:
      - 4-cell GS face: {000, 100, 001, 101} (N = 4),
      - 4-cell ES face: {000, 010, 001, 011} (N = 4),
      - 8-cell full cube: {000..111} (N = 8).
    """
    if margin_eps < 0.0:
        raise ValueError(f"margin_eps must be non-negative, got {margin_eps}")
    if (vector_residual_l2 is None) != (lens_operator_norm is None):
        raise ValueError(
            "Both vector_residual_l2 and lens_operator_norm must be provided together "
            "to convert vector reconstruction residuals into margin units (§10.1)."
        )
    vec_margin_eps = 0.0
    if vector_residual_l2 is not None and lens_operator_norm is not None:
        if vector_residual_l2 < 0.0 or lens_operator_norm < 0.0:
            raise ValueError("vector_residual_l2 and lens_operator_norm must be non-negative")
        vec_margin_eps = float(vector_residual_l2) * float(lens_operator_norm)
    total_eps = float(margin_eps) + vec_margin_eps

    n = _validate_cell_mapping(observed_by_cell, ALL_EIGHT_CELLS)
    obs = {c: np.asarray(observed_by_cell[c], dtype=np.float64).ravel() for c in ALL_EIGHT_CELLS}

    i_gs_obs = obs["101"] - obs["100"] - obs["001"] + obs["000"]
    i_es_obs = obs["011"] - obs["010"] - obs["001"] + obs["000"]
    tau_obs = np.array(
        [signed_third_difference({c: float(obs[c][i]) for c in ALL_EIGHT_CELLS}) for i in range(n)],
        dtype=np.float64,
    )

    if predicted_by_cell is not None:
        _validate_cell_mapping(predicted_by_cell, SIX_TRAIN_CELLS + ("111",))
        pred = {
            c: np.asarray(predicted_by_cell[c], dtype=np.float64).ravel()
            for c in SIX_TRAIN_CELLS + ("111",)
        }
        pred["000"] = (
            np.asarray(predicted_by_cell["000"], dtype=np.float64).ravel()
            if "000" in predicted_by_cell
            else np.zeros(n, dtype=np.float64)
        )
        i_gs_pred = pred["101"] - pred["100"] - pred["001"] + pred["000"]
        i_es_pred = pred["011"] - pred["010"] - pred["001"] + pred["000"]
        tau_pred = np.array(
            [
                signed_third_difference({c: float(pred[c][i]) for c in ALL_EIGHT_CELLS})
                for i in range(n)
            ],
            dtype=np.float64,
        )
    else:
        pred = None
        i_gs_pred = np.zeros(n, dtype=np.float64)
        i_es_pred = np.zeros(n, dtype=np.float64)
        tau_pred = np.zeros(n, dtype=np.float64)

    lb_gs = np.array(
        [
            interaction_mae_lower_bound(
                float(i_gs_obs[i]), float(i_gs_pred[i]), n_cells=4, margin_eps=total_eps
            )
            for i in range(n)
        ],
        dtype=np.float64,
    )
    lb_es = np.array(
        [
            interaction_mae_lower_bound(
                float(i_es_obs[i]), float(i_es_pred[i]), n_cells=4, margin_eps=total_eps
            )
            for i in range(n)
        ],
        dtype=np.float64,
    )
    lb_cube = np.array(
        [
            interaction_mae_lower_bound(
                float(tau_obs[i]), float(tau_pred[i]), n_cells=8, margin_eps=total_eps
            )
            for i in range(n)
        ],
        dtype=np.float64,
    )

    emp_gs: float | None = None
    emp_es: float | None = None
    emp_cube: float | None = None
    gs_ok: bool | None = None
    es_ok: bool | None = None
    cube_ok: bool | None = None

    if pred is not None:
        obs_rel = {c: obs[c] - obs["000"] for c in ALL_EIGHT_CELLS}
        gs_cells = ("000", "100", "001", "101")
        es_cells = ("000", "010", "001", "011")
        pair_mae_gs = np.mean([np.abs(pred[c] - obs_rel[c]) for c in gs_cells], axis=0)
        pair_mae_es = np.mean([np.abs(pred[c] - obs_rel[c]) for c in es_cells], axis=0)
        pair_mae_cube = np.mean([np.abs(pred[c] - obs_rel[c]) for c in ALL_EIGHT_CELLS], axis=0)
        emp_gs = float(np.mean(pair_mae_gs))
        emp_es = float(np.mean(pair_mae_es))
        emp_cube = float(np.mean(pair_mae_cube))
        gs_ok = bool(np.all(pair_mae_gs + 1e-12 >= lb_gs))
        es_ok = bool(np.all(pair_mae_es + 1e-12 >= lb_es))
        cube_ok = bool(np.all(pair_mae_cube + 1e-12 >= lb_cube))

    return InteractionLowerBoundReport(
        n_pairs=n,
        margin_eps_nats=float(margin_eps),
        vector_residual_l2=vector_residual_l2,
        lens_operator_norm=lens_operator_norm,
        effective_total_eps_nats=total_eps,
        mean_abs_i_gs_obs=float(np.mean(np.abs(i_gs_obs))),
        mean_lower_bound_gs_4cell=float(np.mean(lb_gs)),
        per_pair_lower_bound_gs_4cell=lb_gs,
        empirical_mae_gs_4cell=emp_gs,
        gs_bound_satisfied=gs_ok,
        mean_abs_i_es_obs=float(np.mean(np.abs(i_es_obs))),
        mean_lower_bound_es_4cell=float(np.mean(lb_es)),
        per_pair_lower_bound_es_4cell=lb_es,
        empirical_mae_es_4cell=emp_es,
        es_bound_satisfied=es_ok,
        mean_abs_tau_obs=float(np.mean(np.abs(tau_obs))),
        mean_lower_bound_cube_8cell=float(np.mean(lb_cube)),
        per_pair_lower_bound_cube_8cell=lb_cube,
        empirical_mae_cube_8cell=emp_cube,
        cube_bound_satisfied=cube_ok,
    )
