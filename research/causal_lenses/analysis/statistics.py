"""§13.1-§13.3 Statistical Decision Engine & §11 Behavioral Harm / Decision-Test Scorer.

Implements:
  - Exact hierarchical primary estimand weighting:
      rotations/variants within quad -> quads within connected component ->
      equal weight per connected component -> equal weight per anchor ->
      equal weight per model (M3, M4, M7) + 50/50 family-balanced sensitivity (Qwen vs. Gemma).
  - 10,000-draw paired cluster bootstrap keeping methods, edits, anchors, and models paired
    within each connected-component resample, computing simultaneous 95% confidence bands
    (sup-t / studentized AND joint-quantile) across the 6 primary contrasts.
  - Exact §13.3 verdict classifier (PRACTICAL_GAIN_GE_10PCT, STATISTICAL_GAIN_SCREEN,
    PRACTICAL_EQUIVALENCE, INSUFFICIENT_PRECISION, STATISTICAL_LOSS) with automatic suppression
    of relative MAE% below eps_floor = 0.005 nats and simpler-model tie-break.
  - Leave-one-group-out (LOGO) & leave-one-model-out (LOMO) sensitivity, Holm step-down
    correction (11-category & 6-contrast families), empirical one-sided tail enforcing >= 1,000
    draws for Holm-11 families (>= 200 elsewhere), and discovery-only power / MDE analyzer.
  - Separate §11 behavioral harm decomposition (M, C, S, p(T) = M*C*S), factual/utility
    noninferiority bounds, and firewall-enforced forecast-time action selection decision test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from causal_lenses.interventions.identity import (
    AccessTier,
    EmbargoFirewall,
    InspectionPurpose,
    SealedTargetLeakageError,
)
from causal_lenses.predictors.design_checks import (
    compute_behavioral_state,
    decompose_behavioral_change,
)

PRIMARY_CONTRAST_NAMES: tuple[str, ...] = (
    "A_vs_baseline",
    "B_vs_baseline",
    "C_vs_baseline",
    "A_vs_B",
    "A_vs_C",
    "B_vs_C",
)


class ContrastVerdict(StrEnum):
    """Exact §13.3 locked verdict classification for a primary contrast."""

    PRACTICAL_GAIN_GE_10PCT = "PRACTICAL_GAIN_GE_10PCT"
    STATISTICAL_GAIN_SCREEN = "STATISTICAL_GAIN_SCREEN"
    PRACTICAL_EQUIVALENCE = "PRACTICAL_EQUIVALENCE"
    INSUFFICIENT_PRECISION = "INSUFFICIENT_PRECISION"
    STATISTICAL_LOSS = "STATISTICAL_LOSS"


class MethodologyOutcome(StrEnum):
    """§13.3 main paper positioning outcomes."""

    METHOD_A_WINS = "METHOD_A_WINS"
    METHOD_B_WINS = "METHOD_B_WINS"
    METHOD_C_WINS = "METHOD_C_WINS"
    NO_UNIQUE_WINNER = "NO_UNIQUE_WINNER"
    NO_METHOD_BEATS_BASELINES = "NO_METHOD_BEATS_BASELINES"


@dataclass(frozen=True)
class DecisionConfig:
    """Locked 23 Dec 2026 preregistration thresholds for §13.3 statistical decisions."""

    eps_floor_nats: float = 0.005
    delta_min_nats: float = 0.02
    equivalence_low_nats: float = -0.01
    equivalence_high_nats: float = 0.01
    relative_gain_threshold: float = 0.10
    confidence_level: float = 0.95
    bootstrap_draws: int = 10_000
    holm11_min_null_draws: int = 1_000
    standard_min_null_draws: int = 200
    fitting_seeds: int = 5

    def __post_init__(self) -> None:
        if self.eps_floor_nats < 0.0:
            raise ValueError("eps_floor_nats must be non-negative")
        if self.delta_min_nats <= 0.0:
            raise ValueError("delta_min_nats must be positive")
        if self.equivalence_low_nats >= self.equivalence_high_nats:
            raise ValueError("equivalence_low_nats must be < equivalence_high_nats")
        if not (0.0 < self.confidence_level < 1.0):
            raise ValueError("confidence_level must be in (0, 1)")
        if self.bootstrap_draws < 100:
            raise ValueError("bootstrap_draws must be >= 100")


@dataclass(frozen=True)
class HierarchicalMAEResult:
    """Exact §13.2 hierarchical MAE estimates by model, anchor, family, and equal-model primary."""

    method_names: tuple[str, ...]
    cluster_ids: tuple[str, ...]
    model_ids: tuple[str, ...]
    model_families: dict[str, str]
    primary_mae_equal_model: dict[str, float]
    sensitivity_mae_family_balanced: dict[str, float]
    mae_by_model: dict[str, dict[str, float]]
    mae_by_family: dict[str, dict[str, float]]
    mae_by_model_anchor: dict[str, dict[str, dict[str, float]]]
    n_clusters: int
    n_quads: int
    n_rows: int


@dataclass(frozen=True)
class ContrastEstimate:
    """Simultaneous 95% inference and §13.3 verdict for one primary contrast."""

    contrast_name: str
    candidate_method: str
    reference_method: str
    candidate_mae: float
    reference_mae: float
    abs_gain_nats: float
    abs_se_nats: float
    abs_sim_ci_low_nats: float
    abs_sim_ci_high_nats: float
    abs_joint_quantile_ci_low_nats: float
    abs_joint_quantile_ci_high_nats: float
    abs_pointwise_ci_low_nats: float
    abs_pointwise_ci_high_nats: float
    relative_suppressed_below_floor: bool
    relative_gain: float | None
    rel_se: float | None
    rel_sim_ci_low: float | None
    rel_sim_ci_high: float | None
    rel_pointwise_ci_low: float | None
    rel_pointwise_ci_high: float | None
    meets_10pct_point_screen: bool
    meets_strict_10pct_lb_claim: bool
    verdict: ContrastVerdict
    used_metric_scale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "contrast_name": self.contrast_name,
            "candidate_method": self.candidate_method,
            "reference_method": self.reference_method,
            "candidate_mae": float(self.candidate_mae),
            "reference_mae": float(self.reference_mae),
            "abs_gain_nats": float(self.abs_gain_nats),
            "abs_se_nats": float(self.abs_se_nats),
            "abs_sim_ci_low_nats": float(self.abs_sim_ci_low_nats),
            "abs_sim_ci_high_nats": float(self.abs_sim_ci_high_nats),
            "abs_joint_quantile_ci_low_nats": float(self.abs_joint_quantile_ci_low_nats),
            "abs_joint_quantile_ci_high_nats": float(self.abs_joint_quantile_ci_high_nats),
            "abs_pointwise_ci_low_nats": float(self.abs_pointwise_ci_low_nats),
            "abs_pointwise_ci_high_nats": float(self.abs_pointwise_ci_high_nats),
            "relative_suppressed_below_floor": bool(self.relative_suppressed_below_floor),
            "relative_gain": self.relative_gain,
            "rel_se": self.rel_se,
            "rel_sim_ci_low": self.rel_sim_ci_low,
            "rel_sim_ci_high": self.rel_sim_ci_high,
            "rel_pointwise_ci_low": self.rel_pointwise_ci_low,
            "rel_pointwise_ci_high": self.rel_pointwise_ci_high,
            "meets_10pct_point_screen": bool(self.meets_10pct_point_screen),
            "meets_strict_10pct_lb_claim": bool(self.meets_strict_10pct_lb_claim),
            "verdict": self.verdict.value,
            "used_metric_scale": self.used_metric_scale,
        }


@dataclass(frozen=True)
class BootstrapDecisionReport:
    """Complete 10k paired cluster bootstrap report across the 6 primary contrasts."""

    config: DecisionConfig
    bootstrap_seed: int
    bootstrap_draws: int
    n_clusters: int
    sup_t_critical_abs: float
    sup_t_critical_mixed_rel: float | None
    joint_quantile_alpha_star: float
    hierarchical_mae: HierarchicalMAEResult
    contrasts_equal_model: dict[str, ContrastEstimate]
    contrasts_family_balanced: dict[str, ContrastEstimate]
    holm_6_contrast_verification: dict[str, Any]
    methodology_decision: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bootstrap_seed": int(self.bootstrap_seed),
            "bootstrap_draws": int(self.bootstrap_draws),
            "n_clusters": int(self.n_clusters),
            "sup_t_critical_abs": float(self.sup_t_critical_abs),
            "sup_t_critical_mixed_rel": self.sup_t_critical_mixed_rel,
            "joint_quantile_alpha_star": float(self.joint_quantile_alpha_star),
            "primary_mae_equal_model": dict(self.hierarchical_mae.primary_mae_equal_model),
            "sensitivity_mae_family_balanced": dict(
                self.hierarchical_mae.sensitivity_mae_family_balanced
            ),
            "mae_by_model": {m: dict(v) for m, v in self.hierarchical_mae.mae_by_model.items()},
            "mae_by_family": {f: dict(v) for f, v in self.hierarchical_mae.mae_by_family.items()},
            "contrasts_equal_model": {
                k: v.to_dict() for k, v in self.contrasts_equal_model.items()
            },
            "contrasts_family_balanced": {
                k: v.to_dict() for k, v in self.contrasts_family_balanced.items()
            },
            "holm_6_contrast_verification": self.holm_6_contrast_verification,
            "methodology_decision": self.methodology_decision,
        }


def infer_model_family(model_id: str) -> str:
    """Infer architecture family ('qwen' or 'gemma') from checkpoint ID."""
    low = model_id.strip().lower()
    if low in {"m1", "m2", "m3", "m4"} or "qwen" in low:
        return "qwen"
    if low in {"m5", "m6", "m7"} or "gemma" in low:
        return "gemma"
    return f"family_{low}"


def _prepare_cluster_loss_tensor(
    eval_df: pd.DataFrame,
    method_predictions: Mapping[str, np.ndarray],
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[str, ...],
    tuple[str, ...],
    tuple[tuple[str, str], ...],
    dict[str, str],
    tuple[str, ...],
    int,
]:
    """Aggregate row-level predictions through quad -> cluster loss tensor L[g, slot, k].

    Exact §13.2 hierarchy:
      1. abs error per row = |y_hat - y_true|
      2. average rotations/matched variants within (model_id, anchor_id, cluster_id, quad_id)
      3. average quads within (model_id, anchor_id, cluster_id) -> cluster loss L[g, slot, k].
    """
    required_cols = {"model_id", "anchor_id", "cluster_id", "quad_id", "y_true"}
    missing = required_cols - set(eval_df.columns)
    if missing:
        raise KeyError(f"eval_df missing required columns: {sorted(missing)}")
    if len(eval_df) == 0:
        raise ValueError("eval_df must be non-empty")
    if not method_predictions:
        raise ValueError("method_predictions must be non-empty")

    method_names = tuple(method_predictions.keys())
    y_true = eval_df["y_true"].to_numpy(dtype=np.float64)
    n_rows = len(eval_df)

    err_df = pd.DataFrame(
        {
            "model_id": eval_df["model_id"].astype(str).to_numpy(),
            "anchor_id": eval_df["anchor_id"].astype(str).to_numpy(),
            "cluster_id": eval_df["cluster_id"].astype(str).to_numpy(),
            "quad_id": eval_df["quad_id"].astype(str).to_numpy(),
        }
    )
    for m_name in method_names:
        preds = np.asarray(method_predictions[m_name], dtype=np.float64).ravel()
        if len(preds) != n_rows:
            raise ValueError(
                f"Predictions for {m_name!r} have length {len(preds)} != eval_df rows {n_rows}"
            )
        if not np.all(np.isfinite(preds)):
            raise ValueError(f"Non-finite predictions detected for {m_name!r}")
        err_df[f"__err__{m_name}"] = np.abs(preds - y_true)

    model_families: dict[str, str] = {}
    if "model_family" in eval_df.columns:
        for mid, fam in zip(
            eval_df["model_id"].astype(str).tolist(),
            eval_df["model_family"].astype(str).tolist(),
            strict=True,
        ):
            model_families[mid] = fam
    else:
        for mid in err_df["model_id"].unique().tolist():
            model_families[str(mid)] = infer_model_family(str(mid))

    err_cols = [f"__err__{m}" for m in method_names]
    # Step 1: average matched variants / cyclic rotations within quad.
    quad_df = err_df.groupby(
        ["model_id", "anchor_id", "cluster_id", "quad_id"], sort=True, as_index=False
    )[err_cols].mean()
    n_quads = len(quad_df)

    # Step 2: average quads within connected component cluster.
    cluster_df = quad_df.groupby(
        ["model_id", "anchor_id", "cluster_id"], sort=True, as_index=False
    )[err_cols].mean()

    cluster_ids = tuple(sorted(cluster_df["cluster_id"].unique().tolist()))
    model_ids = tuple(sorted(cluster_df["model_id"].unique().tolist()))
    slots = tuple(
        sorted(
            {
                (str(m), str(a))
                for m, a in zip(
                    cluster_df["model_id"].tolist(),
                    cluster_df["anchor_id"].tolist(),
                    strict=True,
                )
            }
        )
    )
    c_idx = {c: i for i, c in enumerate(cluster_ids)}
    s_idx = {s: i for i, s in enumerate(slots)}

    n_g = len(cluster_ids)
    n_s = len(slots)
    n_k = len(method_names)
    loss_tensor = np.zeros((n_g, n_s, n_k), dtype=np.float64)
    present_mask = np.zeros((n_g, n_s), dtype=np.float64)

    err_vals = cluster_df[err_cols].to_numpy(dtype=np.float64)
    for row_i, (mid, aid, cid) in enumerate(
        zip(
            cluster_df["model_id"].tolist(),
            cluster_df["anchor_id"].tolist(),
            cluster_df["cluster_id"].tolist(),
            strict=True,
        )
    ):
        gi = c_idx[str(cid)]
        si = s_idx[(str(mid), str(aid))]
        present_mask[gi, si] = 1.0
        loss_tensor[gi, si, :] = err_vals[row_i]

    return (
        loss_tensor,
        present_mask,
        cluster_ids,
        model_ids,
        slots,
        model_families,
        method_names,
        n_quads,
    )


def _aggregate_weights_to_maes(
    cluster_weights: np.ndarray,
    loss_tensor: np.ndarray,
    present_mask: np.ndarray,
    model_ids: tuple[str, ...],
    slots: tuple[tuple[str, str], ...],
    model_families: Mapping[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact hierarchical aggregation for arbitrary batch of cluster weight vectors.

    Args:
        cluster_weights: shape (B, G) non-negative weights per connected component.
        loss_tensor: shape (G, S, K) cluster-level losses.
        present_mask: shape (G, S) indicator in {0, 1}.

    Returns:
        equal_model_mae: shape (B, K) — equal weight across models (primary estimand).
        family_balanced_mae: shape (B, K) — 50/50 equal weight across families (Qwen vs Gemma).
        per_model_mae: shape (B, M, K) — per-model equal-anchor MAE.
        per_slot_mae: shape (B, S, K) — per-(model, anchor) equal-cluster MAE.
    """
    b_dim, n_g = cluster_weights.shape
    _, n_s, n_k = loss_tensor.shape

    lp_flat = (loss_tensor * present_mask[:, :, None]).reshape(n_g, n_s * n_k)
    num = (cluster_weights @ lp_flat).reshape(b_dim, n_s, n_k)
    denom = cluster_weights @ present_mask  # (B, S)

    safe_denom = np.where(denom > 0.0, denom, 1.0)
    slot_mae = np.where(denom[:, :, None] > 0.0, num / safe_denom[:, :, None], np.nan)

    # Equal weight per anchor within each model.
    model_to_slots: dict[str, list[int]] = {m: [] for m in model_ids}
    for si, (mid, _) in enumerate(slots):
        model_to_slots[mid].append(si)

    n_m = len(model_ids)
    per_model = np.zeros((b_dim, n_m, n_k), dtype=np.float64)
    for mi, mid in enumerate(model_ids):
        s_indices = model_to_slots[mid]
        per_model[:, mi, :] = np.nanmean(slot_mae[:, s_indices, :], axis=1)

    # Primary: equal weight per model.
    equal_model = np.nanmean(per_model, axis=1)

    # Sensitivity: equal weight per model within family, then equal weight per family.
    families = sorted({model_families[m] for m in model_ids})
    fam_maes = np.zeros((b_dim, len(families), n_k), dtype=np.float64)
    for fi, fam in enumerate(families):
        m_indices = [mi for mi, m in enumerate(model_ids) if model_families[m] == fam]
        fam_maes[:, fi, :] = np.nanmean(per_model[:, m_indices, :], axis=1)
    family_balanced = np.nanmean(fam_maes, axis=1)

    return equal_model, family_balanced, per_model, slot_mae


def compute_hierarchical_mae(
    eval_df: pd.DataFrame,
    method_predictions: Mapping[str, np.ndarray],
) -> HierarchicalMAEResult:
    """Compute exact §13.2 hierarchical primary and family-balanced MAE."""
    (
        loss_tensor,
        present_mask,
        cluster_ids,
        model_ids,
        slots,
        model_families,
        method_names,
        n_quads,
    ) = _prepare_cluster_loss_tensor(eval_df, method_predictions)

    unit_w = np.ones((1, len(cluster_ids)), dtype=np.float64)
    eq_model, fam_bal, per_model, per_slot = _aggregate_weights_to_maes(
        unit_w, loss_tensor, present_mask, model_ids, slots, model_families
    )

    primary = {m: float(eq_model[0, ki]) for ki, m in enumerate(method_names)}
    sensitivity = {m: float(fam_bal[0, ki]) for ki, m in enumerate(method_names)}

    by_model: dict[str, dict[str, float]] = {}
    for mi, mid in enumerate(model_ids):
        by_model[mid] = {m: float(per_model[0, mi, ki]) for ki, m in enumerate(method_names)}

    families = sorted({model_families[m] for m in model_ids})
    by_family: dict[str, dict[str, float]] = {}
    for fam in families:
        f_models = [m for m in model_ids if model_families[m] == fam]
        by_family[fam] = {
            m: float(np.mean([by_model[mid][m] for mid in f_models])) for m in method_names
        }

    by_model_anchor: dict[str, dict[str, dict[str, float]]] = {}
    for si, (mid, aid) in enumerate(slots):
        by_model_anchor.setdefault(mid, {})[aid] = {
            m: float(per_slot[0, si, ki]) for ki, m in enumerate(method_names)
        }

    return HierarchicalMAEResult(
        method_names=method_names,
        cluster_ids=cluster_ids,
        model_ids=model_ids,
        model_families=model_families,
        primary_mae_equal_model=primary,
        sensitivity_mae_family_balanced=sensitivity,
        mae_by_model=by_model,
        mae_by_family=by_family,
        mae_by_model_anchor=by_model_anchor,
        n_clusters=len(cluster_ids),
        n_quads=n_quads,
        n_rows=len(eval_df),
    )


def classify_contrast_verdict(
    *,
    abs_gain_nats: float,
    abs_ci_low_nats: float,
    abs_ci_high_nats: float,
    reference_mae_nats: float,
    rel_gain: float | None = None,
    rel_ci_low: float | None = None,
    is_baseline_comparison: bool = True,
    config: DecisionConfig | None = None,
) -> tuple[ContrastVerdict, bool, bool, bool, str]:
    """Exact §13.3 verdict classifier with eps_floor=0.005, delta_min=0.02, eq=[-0.01, +0.01].

    Returns:
        (verdict, relative_suppressed_below_floor, meets_10pct_point_screen,
         meets_strict_10pct_lb_claim, used_metric_scale)
    """
    cfg = config or DecisionConfig()
    below_floor = reference_mae_nats < cfg.eps_floor_nats
    scale_label = "absolute_nats_diff" if below_floor else "relative_and_absolute"

    if below_floor or not is_baseline_comparison:
        eff_rel_gain = None if below_floor else rel_gain
        eff_rel_low = None if below_floor else rel_ci_low
    else:
        eff_rel_gain = rel_gain
        eff_rel_low = rel_ci_low

    meets_screen = bool(
        is_baseline_comparison
        and not below_floor
        and eff_rel_gain is not None
        and eff_rel_gain >= cfg.relative_gain_threshold
        and abs_ci_low_nats > 0.0
    )
    meets_strict = bool(
        is_baseline_comparison
        and not below_floor
        and eff_rel_low is not None
        and eff_rel_low > cfg.relative_gain_threshold
        and abs_gain_nats >= cfg.delta_min_nats
        and abs_ci_low_nats > 0.0
    )

    # 1. Practical equivalence: simultaneous 95% CI wholly inside [-0.01, +0.01] nats.
    if (
        abs_ci_low_nats >= cfg.equivalence_low_nats
        and abs_ci_high_nats <= cfg.equivalence_high_nats
    ):
        return (
            ContrastVerdict.PRACTICAL_EQUIVALENCE,
            below_floor,
            False,
            False,
            scale_label,
        )

    # 2. Statistically supported positive gain (simultaneous LB > 0).
    if abs_ci_low_nats > 0.0:
        if meets_strict:
            return (
                ContrastVerdict.PRACTICAL_GAIN_GE_10PCT,
                below_floor,
                meets_screen,
                True,
                scale_label,
            )
        return (
            ContrastVerdict.STATISTICAL_GAIN_SCREEN,
            below_floor,
            meets_screen,
            False,
            scale_label,
        )

    # 3. Statistically supported negative difference (candidate significantly worse than reference).
    if abs_ci_high_nats < 0.0:
        return (
            ContrastVerdict.STATISTICAL_LOSS,
            below_floor,
            False,
            False,
            scale_label,
        )

    # 4. Interval crosses zero and extends outside practical equivalence band.
    return (
        ContrastVerdict.INSUFFICIENT_PRECISION,
        below_floor,
        False,
        False,
        scale_label,
    )


def _compute_sup_t_critical(
    boot_matrix: np.ndarray,
    point_vec: np.ndarray,
    *,
    confidence_level: float = 0.95,
) -> tuple[float, np.ndarray]:
    """Compute studentized sup-t simultaneous critical value across columns of boot_matrix."""
    se = np.std(boot_matrix, axis=0, ddof=1)
    diff = np.abs(boot_matrix - point_vec[None, :])
    z = np.where(se[None, :] > 1e-15, diff / np.where(se[None, :] > 1e-15, se[None, :], 1.0), 0.0)
    sup_t = np.max(z, axis=1)
    q_crit = float(np.quantile(sup_t, confidence_level))
    return q_crit, se


def _compute_joint_quantile_band(
    boot_matrix: np.ndarray,
    *,
    confidence_level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Find tightest marginal alpha* so simultaneous empirical coverage >= confidence_level."""
    alpha = 1.0 - confidence_level
    n_c = boot_matrix.shape[1]
    lo_a, hi_a = alpha / max(n_c * 4.0, 1.0), alpha

    def _coverage(a_marg: float) -> tuple[float, np.ndarray, np.ndarray]:
        ql = np.quantile(boot_matrix, 0.5 * a_marg, axis=0)
        qh = np.quantile(boot_matrix, 1.0 - 0.5 * a_marg, axis=0)
        inside = np.all((boot_matrix >= ql[None, :]) & (boot_matrix <= qh[None, :]), axis=1)
        return float(np.mean(inside)), ql, qh

    # Ensure lo_a achieves target coverage.
    cov_lo, ql_best, qh_best = _coverage(lo_a)
    while cov_lo < confidence_level and lo_a > 1e-6:
        lo_a *= 0.5
        cov_lo, ql_best, qh_best = _coverage(lo_a)

    best_a = lo_a
    for _ in range(24):
        mid = 0.5 * (lo_a + hi_a)
        cov, ql, qh = _coverage(mid)
        if cov >= confidence_level:
            best_a, ql_best, qh_best = mid, ql, qh
            lo_a = mid
        else:
            hi_a = mid
    return ql_best, qh_best, float(best_a)


def holm_step_down(
    pvalues: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Holm-Bonferroni step-down multiple-testing adjustment (§13.1, §13.2)."""
    if not pvalues:
        raise ValueError("pvalues must be non-empty")
    items = [(str(k), float(v)) for k, v in pvalues.items()]
    for name, p in items:
        if not np.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value for {name!r}: {p}")
    m = len(items)
    ordered = sorted(items, key=lambda kv: (kv[1], kv[0]))

    adjusted: dict[str, float] = {}
    rejected: dict[str, bool] = {}
    thresholds: dict[str, float] = {}
    running_max = 0.0
    still_rejecting = True
    for rank_idx, (name, raw_p) in enumerate(ordered):
        mult = m - rank_idx
        thresh = alpha / float(mult)
        adj_p = min(1.0, max(running_max, raw_p * float(mult)))
        running_max = adj_p
        if still_rejecting and raw_p <= thresh:
            rej = True
        else:
            rej = False
            still_rejecting = False
        adjusted[name] = float(adj_p)
        rejected[name] = bool(rej)
        thresholds[name] = float(thresh)

    return {
        "alpha": float(alpha),
        "family_size": m,
        "raw_pvalues": {k: float(v) for k, v in items},
        "adjusted_pvalues": adjusted,
        "step_thresholds": thresholds,
        "rejected": rejected,
        "n_rejected": int(sum(rejected.values())),
    }


def empirical_one_sided_pvalue(
    observed: float,
    null_draws: Sequence[float] | np.ndarray,
    *,
    alternative: str = "less",
    family: str = "standard",
    config: DecisionConfig | None = None,
    allow_pilot_override: bool = False,
) -> dict[str, Any]:
    """Exact §13.1 empirical one-sided tail (1 + count) / (1 + draws).

    Strictly enforces locked minimum draw counts:
      - family == 'holm11': requires draws >= 1,000 (minimum mathematical floor 219 for 0.05/11),
      - family == 'standard': requires draws >= 200.
    """
    cfg = config or DecisionConfig()
    arr = np.asarray(null_draws, dtype=np.float64).ravel()
    n_draws = int(arr.size)
    if n_draws <= 0 or not np.all(np.isfinite(arr)):
        raise ValueError("null_draws must be non-empty and finite")
    if alternative not in {"less", "greater"}:
        raise ValueError(f"alternative must be 'less' or 'greater', got {alternative!r}")
    if family not in {"holm11", "standard"}:
        raise ValueError(f"family must be 'holm11' or 'standard', got {family!r}")

    min_req = cfg.holm11_min_null_draws if family == "holm11" else cfg.standard_min_null_draws
    if not allow_pilot_override and n_draws < min_req:
        raise ValueError(
            f"Insufficient null draws for {family!r} confirmatory family: "
            f"got {n_draws}, locked minimum is {min_req} (§13.1)."
        )

    obs = float(observed)
    if alternative == "less":
        extreme_count = int(np.sum(arr <= obs + 1e-15))
    else:
        extreme_count = int(np.sum(arr >= obs - 1e-15))
    pval = float((1 + extreme_count) / (1 + n_draws))
    return {
        "observed": obs,
        "alternative": alternative,
        "family": family,
        "n_draws": n_draws,
        "min_required_draws": min_req,
        "extreme_count": extreme_count,
        "pvalue": pval,
        "minimum_achievable_pvalue": float(1.0 / (1 + n_draws)),
        "can_resolve_holm11_first_step": (1.0 / (1 + n_draws)) < (0.05 / 11.0),
    }


def _build_six_contrasts_from_draws(
    *,
    point_maes: np.ndarray,
    boot_maes: np.ndarray,
    method_idx: Mapping[str, int],
    baseline_name: str,
    method_a_name: str,
    method_b_name: str,
    method_c_name: str,
    config: DecisionConfig,
) -> tuple[dict[str, ContrastEstimate], float, float | None, float, dict[str, float]]:
    """Compute simultaneous 95% bands and §13.3 verdicts for all 6 primary contrasts."""
    specs: tuple[tuple[str, str, str, bool], ...] = (
        ("A_vs_baseline", method_a_name, baseline_name, True),
        ("B_vs_baseline", method_b_name, baseline_name, True),
        ("C_vs_baseline", method_c_name, baseline_name, True),
        ("A_vs_B", method_a_name, method_b_name, False),
        ("A_vs_C", method_a_name, method_c_name, False),
        ("B_vs_C", method_b_name, method_c_name, False),
    )

    n_b = boot_maes.shape[0]
    abs_point = np.zeros(6, dtype=np.float64)
    abs_boot = np.zeros((n_b, 6), dtype=np.float64)
    for j, (_, cand, ref, _) in enumerate(specs):
        ic, ir = method_idx[cand], method_idx[ref]
        abs_point[j] = point_maes[ir] - point_maes[ic]
        abs_boot[:, j] = boot_maes[:, ir] - boot_maes[:, ic]

    q_abs, se_abs = _compute_sup_t_critical(
        abs_boot, abs_point, confidence_level=config.confidence_level
    )
    jq_low, jq_high, jq_alpha = _compute_joint_quantile_band(
        abs_boot, confidence_level=config.confidence_level
    )
    alpha = 1.0 - config.confidence_level
    pw_abs_low = np.quantile(abs_boot, 0.5 * alpha, axis=0)
    pw_abs_high = np.quantile(abs_boot, 1.0 - 0.5 * alpha, axis=0)

    # Relative gain simultaneous band across all 6 contrasts (rel for 0..2, abs for 3..5)
    # computed only when baseline MAE >= eps_floor.
    i_base = method_idx[baseline_name]
    base_point = float(point_maes[i_base])
    base_above_floor = base_point >= config.eps_floor_nats and bool(
        np.all(boot_maes[:, i_base] > 1e-12)
    )
    q_mixed_rel: float | None = None
    rel_points = np.full(3, np.nan, dtype=np.float64)
    rel_se = np.full(3, np.nan, dtype=np.float64)
    pw_rel_low = np.full(3, np.nan, dtype=np.float64)
    pw_rel_high = np.full(3, np.nan, dtype=np.float64)

    if base_above_floor:
        mixed_point = abs_point.copy()
        mixed_boot = abs_boot.copy()
        for j in range(3):
            cand = specs[j][1]
            ic = method_idx[cand]
            rel_p = 1.0 - point_maes[ic] / base_point
            rel_b = 1.0 - boot_maes[:, ic] / boot_maes[:, i_base]
            rel_points[j] = rel_p
            mixed_point[j] = rel_p
            mixed_boot[:, j] = rel_b
            pw_rel_low[j] = float(np.quantile(rel_b, 0.5 * alpha))
            pw_rel_high[j] = float(np.quantile(rel_b, 1.0 - 0.5 * alpha))
        q_mixed_rel, se_mixed = _compute_sup_t_critical(
            mixed_boot, mixed_point, confidence_level=config.confidence_level
        )
        rel_se[:] = se_mixed[:3]

    # Two-sided bootstrap p-values for Holm-6 verification.
    raw_pvals: dict[str, float] = {}
    out: dict[str, ContrastEstimate] = {}
    for j, (cname, cand, ref, is_base_cmp) in enumerate(specs):
        ic, ir = method_idx[cand], method_idx[ref]
        cand_mae = float(point_maes[ic])
        ref_mae = float(point_maes[ir])
        ag = float(abs_point[j])
        al = float(ag - q_abs * se_abs[j])
        ah = float(ag + q_abs * se_abs[j])

        # Two-sided paired bootstrap p-value testing H0: diff = 0.
        centered = abs_boot[:, j] - ag
        p_two = float((1 + int(np.sum(np.abs(centered) >= abs(ag) - 1e-15))) / (1 + n_b))
        raw_pvals[cname] = p_two

        if is_base_cmp and base_above_floor and q_mixed_rel is not None:
            rg: float | None = float(rel_points[j])
            rse: float | None = float(rel_se[j])
            rl: float | None = float(rg - q_mixed_rel * rse)
            rh: float | None = float(rg + q_mixed_rel * rse)
            prl: float | None = float(pw_rel_low[j])
            prh: float | None = float(pw_rel_high[j])
        else:
            rg = rse = rl = rh = prl = prh = None

        verdict, suppressed, screen_flag, strict_flag, scale_label = classify_contrast_verdict(
            abs_gain_nats=ag,
            abs_ci_low_nats=al,
            abs_ci_high_nats=ah,
            reference_mae_nats=ref_mae,
            rel_gain=rg,
            rel_ci_low=rl,
            is_baseline_comparison=is_base_cmp,
            config=config,
        )

        out[cname] = ContrastEstimate(
            contrast_name=cname,
            candidate_method=cand,
            reference_method=ref,
            candidate_mae=cand_mae,
            reference_mae=ref_mae,
            abs_gain_nats=ag,
            abs_se_nats=float(se_abs[j]),
            abs_sim_ci_low_nats=al,
            abs_sim_ci_high_nats=ah,
            abs_joint_quantile_ci_low_nats=float(jq_low[j]),
            abs_joint_quantile_ci_high_nats=float(jq_high[j]),
            abs_pointwise_ci_low_nats=float(pw_abs_low[j]),
            abs_pointwise_ci_high_nats=float(pw_abs_high[j]),
            relative_suppressed_below_floor=suppressed,
            relative_gain=rg,
            rel_se=rse,
            rel_sim_ci_low=rl,
            rel_sim_ci_high=rh,
            rel_pointwise_ci_low=prl,
            rel_pointwise_ci_high=prh,
            meets_10pct_point_screen=screen_flag,
            meets_strict_10pct_lb_claim=strict_flag,
            verdict=verdict,
            used_metric_scale=scale_label,
        )

    return out, q_abs, q_mixed_rel, jq_alpha, raw_pvals


def select_leading_methodology(
    contrasts: Mapping[str, ContrastEstimate],
    hierarchical_mae: HierarchicalMAEResult,
    *,
    baseline_name: str,
    method_a_name: str,
    method_b_name: str,
    method_c_name: str,
    controls_passed: Mapping[str, bool] | None = None,
    config: DecisionConfig | None = None,
) -> dict[str, Any]:
    """Apply §13.3 selection rules, cross-family consistency, and simpler-model tie-break."""
    cfg = config or DecisionConfig()
    ctrl = dict(controls_passed) if controls_passed is not None else {}

    def _same_direction_across_families(method_name: str) -> bool:
        fams = hierarchical_mae.mae_by_family
        if len(fams) < 2:
            return True
        gains = [fams[f][baseline_name] - fams[f][method_name] for f in fams]
        return all(g > 0.0 for g in gains)

    # Check strict lead qualification and screening qualification for A, B, C.
    key_map = {
        "A": ("A_vs_baseline", method_a_name),
        "B": ("B_vs_baseline", method_b_name),
        "C": ("C_vs_baseline", method_c_name),
    }
    strict_qualifiers: list[str] = []
    screen_qualifiers: list[str] = []
    family_consistent: dict[str, bool] = {}
    controls_verified: dict[str, bool | None] = {}
    unverified_controls: list[str] = []

    for short, (ckey, mname) in key_map.items():
        ce = contrasts[ckey]
        fam_ok = _same_direction_across_families(mname)
        family_consistent[short] = fam_ok
        if mname in ctrl:
            ctrl_state: bool | None = bool(ctrl[mname])
        elif short in ctrl:
            ctrl_state = bool(ctrl[short])
        else:
            ctrl_state = None
            unverified_controls.append(short)
        controls_verified[short] = ctrl_state
        # Fail closed (§13.3): absent control evidence cannot qualify a candidate as a winner.
        ctrl_ok = ctrl_state is True
        if ce.verdict == ContrastVerdict.PRACTICAL_GAIN_GE_10PCT and fam_ok and ctrl_ok:
            strict_qualifiers.append(short)
        if (
            ce.verdict
            in {
                ContrastVerdict.PRACTICAL_GAIN_GE_10PCT,
                ContrastVerdict.STATISTICAL_GAIN_SCREEN,
            }
            and fam_ok
            and ctrl_ok
        ):
            screen_qualifiers.append(short)

    # Simpler-model rule for C: C wins ONLY if it demonstrably beats BOTH parents A and B
    # outside the practical equivalence band (A_vs_C upper bound < 0 and B_vs_C upper bound < 0,
    # i.e. A_vs_C == STATISTICAL_LOSS and B_vs_C == STATISTICAL_LOSS).
    c_beats_a = contrasts["A_vs_C"].verdict == ContrastVerdict.STATISTICAL_LOSS
    c_beats_b = contrasts["B_vs_C"].verdict == ContrastVerdict.STATISTICAL_LOSS
    a_beats_b = contrasts["A_vs_B"].verdict in {
        ContrastVerdict.PRACTICAL_GAIN_GE_10PCT,
        ContrastVerdict.STATISTICAL_GAIN_SCREEN,
    }
    b_beats_a = contrasts["A_vs_B"].verdict == ContrastVerdict.STATISTICAL_LOSS

    if not strict_qualifiers:
        outcome = MethodologyOutcome.NO_METHOD_BEATS_BASELINES
        winner: str | None = None
        rationale = (
            "No candidate met strict §13.3 criteria (simultaneous 95% LB > 10% above eps_floor "
            f"{cfg.eps_floor_nats} nats, abs gain >= {cfg.delta_min_nats} nats, cross-family "
            "consistency, and control survival)."
        )
    elif "C" in strict_qualifiers and c_beats_a and c_beats_b:
        outcome = MethodologyOutcome.METHOD_C_WINS
        winner = method_c_name
        rationale = "Method C cleared strict §13.3 criteria and beat both parent methods A and B."
    elif "A" in strict_qualifiers and ("B" not in strict_qualifiers or a_beats_b):
        outcome = MethodologyOutcome.METHOD_A_WINS
        winner = method_a_name
        rationale = (
            "Method A cleared strict §13.3 criteria and is preferred (simpler tie-break applied "
            "where C did not demonstrably beat both parents)."
        )
    elif "B" in strict_qualifiers and ("A" not in strict_qualifiers or b_beats_a):
        outcome = MethodologyOutcome.METHOD_B_WINS
        winner = method_b_name
        rationale = (
            "Method B cleared strict §13.3 criteria and is preferred (simpler tie-break applied "
            "where C did not demonstrably beat both parents)."
        )
    else:
        outcome = MethodologyOutcome.NO_UNIQUE_WINNER
        winner = None
        rationale = (
            "Multiple candidates cleared baseline thresholds without a statistically separated "
            "single winner (A and B indistinguishable or C did not separate from both parents)."
        )

    return {
        "outcome": outcome.value,
        "winning_method": winner,
        "strict_qualifiers": strict_qualifiers,
        "screen_qualifiers": screen_qualifiers,
        "family_directional_consistency": family_consistent,
        "controls_verified": controls_verified,
        "unverified_control_methods": unverified_controls,
        "c_demonstrably_beats_both_parents": bool(c_beats_a and c_beats_b),
        "simpler_model_tiebreak_applied": bool(
            "C" in strict_qualifiers and not (c_beats_a and c_beats_b)
        ),
        "rationale": rationale,
    }


def run_paired_cluster_bootstrap(
    eval_df: pd.DataFrame,
    method_predictions: Mapping[str, np.ndarray],
    *,
    baseline_name: str,
    method_a_name: str,
    method_b_name: str,
    method_c_name: str,
    config: DecisionConfig | None = None,
    bootstrap_seed: int = 202701,
    controls_passed: Mapping[str, bool] | None = None,
) -> BootstrapDecisionReport:
    """Run 10,000-draw paired connected-component cluster bootstrap & §13.3 decision engine."""
    cfg = config or DecisionConfig()
    for req_name in (baseline_name, method_a_name, method_b_name, method_c_name):
        if req_name not in method_predictions:
            raise KeyError(f"Required method {req_name!r} missing from method_predictions")

    (
        loss_tensor,
        present_mask,
        cluster_ids,
        model_ids,
        slots,
        model_families,
        method_names,
        n_quads,
    ) = _prepare_cluster_loss_tensor(eval_df, method_predictions)

    n_g = len(cluster_ids)
    if n_g < 2:
        raise ValueError(f"Paired cluster bootstrap requires >= 2 clusters, got {n_g}")

    hier = compute_hierarchical_mae(eval_df, method_predictions)
    method_idx = {m: i for i, m in enumerate(method_names)}

    unit_w = np.ones((1, n_g), dtype=np.float64)
    pt_eq, pt_fam, _, _ = _aggregate_weights_to_maes(
        unit_w, loss_tensor, present_mask, model_ids, slots, model_families
    )

    rng = np.random.default_rng(int(bootstrap_seed))
    probs = np.full(n_g, 1.0 / float(n_g), dtype=np.float64)
    boot_weights = rng.multinomial(n_g, probs, size=cfg.bootstrap_draws).astype(np.float64)
    boot_eq, boot_fam, _, _ = _aggregate_weights_to_maes(
        boot_weights, loss_tensor, present_mask, model_ids, slots, model_families
    )

    contrasts_eq, q_abs, q_rel, jq_alpha, raw_pvals_eq = _build_six_contrasts_from_draws(
        point_maes=pt_eq[0],
        boot_maes=boot_eq,
        method_idx=method_idx,
        baseline_name=baseline_name,
        method_a_name=method_a_name,
        method_b_name=method_b_name,
        method_c_name=method_c_name,
        config=cfg,
    )
    contrasts_fam, _, _, _, _ = _build_six_contrasts_from_draws(
        point_maes=pt_fam[0],
        boot_maes=boot_fam,
        method_idx=method_idx,
        baseline_name=baseline_name,
        method_a_name=method_a_name,
        method_b_name=method_b_name,
        method_c_name=method_c_name,
        config=cfg,
    )

    holm6 = holm_step_down(raw_pvals_eq, alpha=1.0 - cfg.confidence_level)
    decision = select_leading_methodology(
        contrasts_eq,
        hier,
        baseline_name=baseline_name,
        method_a_name=method_a_name,
        method_b_name=method_b_name,
        method_c_name=method_c_name,
        controls_passed=controls_passed,
        config=cfg,
    )

    return BootstrapDecisionReport(
        config=cfg,
        bootstrap_seed=int(bootstrap_seed),
        bootstrap_draws=int(cfg.bootstrap_draws),
        n_clusters=n_g,
        sup_t_critical_abs=float(q_abs),
        sup_t_critical_mixed_rel=q_rel,
        joint_quantile_alpha_star=float(jq_alpha),
        hierarchical_mae=hier,
        contrasts_equal_model=contrasts_eq,
        contrasts_family_balanced=contrasts_fam,
        holm_6_contrast_verification=holm6,
        methodology_decision=decision,
    )


def leave_one_group_out_sensitivity(
    eval_df: pd.DataFrame,
    method_predictions: Mapping[str, np.ndarray],
    *,
    baseline_name: str,
    method_a_name: str,
    method_b_name: str,
    method_c_name: str,
) -> dict[str, Any]:
    """Leave-one-connected-component-out (LOGO) sensitivity across all 6 primary contrasts."""
    (
        loss_tensor,
        present_mask,
        cluster_ids,
        model_ids,
        slots,
        model_families,
        method_names,
        _,
    ) = _prepare_cluster_loss_tensor(eval_df, method_predictions)
    n_g = len(cluster_ids)
    if n_g < 2:
        raise ValueError("LOGO sensitivity requires at least 2 connected components")
    m_idx = {m: i for i, m in enumerate(method_names)}

    # Full-sample baseline gains for sign-flip tracking.
    full_w = np.ones((1, n_g), dtype=np.float64)
    full_eq, _, _, _ = _aggregate_weights_to_maes(
        full_w, loss_tensor, present_mask, model_ids, slots, model_families
    )
    logo_weights = np.ones((n_g, n_g), dtype=np.float64) - np.eye(n_g, dtype=np.float64)
    logo_eq, _, _, _ = _aggregate_weights_to_maes(
        logo_weights, loss_tensor, present_mask, model_ids, slots, model_families
    )

    contrast_pairs = {
        "A_vs_baseline": (method_a_name, baseline_name),
        "B_vs_baseline": (method_b_name, baseline_name),
        "C_vs_baseline": (method_c_name, baseline_name),
        "A_vs_B": (method_a_name, method_b_name),
        "A_vs_C": (method_a_name, method_c_name),
        "B_vs_C": (method_b_name, method_c_name),
    }

    summary_by_contrast: dict[str, dict[str, Any]] = {}
    per_dropped_group: list[dict[str, Any]] = []
    for gi, cid in enumerate(cluster_ids):
        row_info: dict[str, Any] = {
            "dropped_cluster_id": cid,
            "maes": {m: float(logo_eq[gi, m_idx[m]]) for m in method_names},
            "contrasts_nats": {
                cname: float(logo_eq[gi, m_idx[ref]] - logo_eq[gi, m_idx[cand]])
                for cname, (cand, ref) in contrast_pairs.items()
            },
        }
        per_dropped_group.append(row_info)

    for cname, (cand, ref) in contrast_pairs.items():
        full_val = float(full_eq[0, m_idx[ref]] - full_eq[0, m_idx[cand]])
        vals = np.array(
            [logo_eq[gi, m_idx[ref]] - logo_eq[gi, m_idx[cand]] for gi in range(n_g)],
            dtype=np.float64,
        )
        flips = int(np.sum(np.sign(vals) != np.sign(full_val))) if abs(full_val) > 1e-15 else 0
        # Jackknife SE for small-sample sensitivity verification.
        jk_mean = float(np.mean(vals))
        jk_se = float(np.sqrt(((n_g - 1) / float(n_g)) * np.sum((vals - jk_mean) ** 2)))
        summary_by_contrast[cname] = {
            "full_sample_nats": full_val,
            "min_logo_nats": float(np.min(vals)),
            "max_logo_nats": float(np.max(vals)),
            "mean_logo_nats": jk_mean,
            "jackknife_se_nats": jk_se,
            "sign_flip_count": flips,
        }

    return {
        "n_clusters": n_g,
        "summary_by_contrast": summary_by_contrast,
        "per_dropped_group": per_dropped_group,
    }


def leave_one_model_out_sensitivity(
    eval_df: pd.DataFrame,
    method_predictions: Mapping[str, np.ndarray],
    *,
    baseline_name: str,
    method_a_name: str,
    method_b_name: str,
    method_c_name: str,
) -> dict[str, Any]:
    """Leave-one-model-out (LOMO) finite-checkpoint sensitivity across M3, M4, M7."""
    hier = compute_hierarchical_mae(eval_df, method_predictions)
    model_ids = hier.model_ids
    if len(model_ids) < 2:
        raise ValueError("LOMO sensitivity requires at least 2 models")

    contrast_pairs = {
        "A_vs_baseline": (method_a_name, baseline_name),
        "B_vs_baseline": (method_b_name, baseline_name),
        "C_vs_baseline": (method_c_name, baseline_name),
        "A_vs_B": (method_a_name, method_b_name),
        "A_vs_C": (method_a_name, method_c_name),
        "B_vs_C": (method_b_name, method_c_name),
    }

    per_dropped_model: dict[str, dict[str, Any]] = {}
    for drop_m in model_ids:
        kept = [m for m in model_ids if m != drop_m]
        maes = {
            meth: float(np.mean([hier.mae_by_model[m][meth] for m in kept]))
            for meth in hier.method_names
        }
        per_dropped_model[drop_m] = {
            "kept_models": kept,
            "maes": maes,
            "contrasts_nats": {
                cname: float(maes[ref] - maes[cand])
                for cname, (cand, ref) in contrast_pairs.items()
            },
        }

    return {
        "models": list(model_ids),
        "per_dropped_model": per_dropped_model,
    }


def analyze_discovery_mde_precision(
    discovery_df: pd.DataFrame,
    candidate_oof_predictions: np.ndarray,
    baseline_oof_predictions: np.ndarray,
    *,
    refit_gain_samples: Sequence[float] | None = None,
    power_targets: tuple[float, ...] = (0.80, 0.90),
    alpha: float = 0.05,
    n_simultaneous_contrasts: int = 6,
) -> dict[str, Any]:
    """§13.2 discovery-only precision and MDE analysis (conditional vs. refitting uncertainty)."""
    hier = compute_hierarchical_mae(
        discovery_df,
        {"candidate": candidate_oof_predictions, "baseline": baseline_oof_predictions},
    )
    (
        loss_tensor,
        present_mask,
        cluster_ids,
        model_ids,
        slots,
        model_families,
        _,
        _,
    ) = _prepare_cluster_loss_tensor(
        discovery_df,
        {"candidate": candidate_oof_predictions, "baseline": baseline_oof_predictions},
    )
    n_g = len(cluster_ids)
    if n_g < 2:
        raise ValueError("MDE analysis requires >= 2 discovery clusters")

    # Compute cluster-level paired gain vector across models and anchors.
    cluster_gains = np.zeros(n_g, dtype=np.float64)
    for gi in range(n_g):
        w_one = np.zeros((1, n_g), dtype=np.float64)
        w_one[0, gi] = 1.0
        eq_g, _, _, _ = _aggregate_weights_to_maes(
            w_one, loss_tensor, present_mask, model_ids, slots, model_families
        )
        cluster_gains[gi] = float(eq_g[0, 1] - eq_g[0, 0])  # baseline - candidate

    cluster_sizes = discovery_df.groupby("cluster_id").size().to_numpy(dtype=np.float64)
    size_imbalance_cv = float(np.std(cluster_sizes) / np.mean(cluster_sizes))

    se_conditional = float(np.std(cluster_gains, ddof=1) / np.sqrt(n_g))
    if refit_gain_samples is not None and len(refit_gain_samples) >= 2:
        se_refit = float(np.std(np.asarray(refit_gain_samples, dtype=np.float64), ddof=1))
    else:
        se_refit = 0.0
    se_total = float(np.sqrt(se_conditional**2 + se_refit**2))

    # Conservative Bonferroni-adjusted critical z for simultaneous 6-contrast control.
    z_alpha_sim = float(norm.ppf(1.0 - alpha / (2.0 * max(n_simultaneous_contrasts, 1))))
    base_mae = float(hier.primary_mae_equal_model["baseline"])

    mde_by_power: dict[str, dict[str, float | None]] = {}
    for pwr in power_targets:
        z_beta = float(norm.ppf(pwr))
        mde_cond = (z_alpha_sim + z_beta) * se_conditional
        mde_tot = (z_alpha_sim + z_beta) * se_total
        mde_by_power[f"power_{int(round(pwr * 100))}"] = {
            "mde_conditional_nats": float(mde_cond),
            "mde_total_with_refit_nats": float(mde_tot),
            "mde_conditional_rel_pct": float(100.0 * mde_cond / base_mae)
            if base_mae >= 0.005
            else None,
            "mde_total_rel_pct": float(100.0 * mde_tot / base_mae) if base_mae >= 0.005 else None,
        }

    return {
        "n_discovery_clusters": n_g,
        "discovery_baseline_mae_nats": base_mae,
        "discovery_candidate_mae_nats": float(hier.primary_mae_equal_model["candidate"]),
        "discovery_paired_gain_nats": float(np.mean(cluster_gains)),
        "cluster_size_min": int(np.min(cluster_sizes)),
        "cluster_size_median": float(np.median(cluster_sizes)),
        "cluster_size_max": int(np.max(cluster_sizes)),
        "cluster_size_imbalance_cv": size_imbalance_cv,
        "se_fixed_fit_conditional_nats": se_conditional,
        "se_refitting_nats": se_refit,
        "se_total_nats": se_total,
        "z_alpha_simultaneous": z_alpha_sim,
        "mde_by_power": mde_by_power,
    }


def compute_secondary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    eps_floor: float = 0.005,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute §13.3 secondary predictive metrics (RMSE, bias, sign, Spearman, cal, top-k)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(yt) != len(yp) or len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty and have equal length")

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    signed_error = float(np.mean(err))

    above_floor = np.abs(yt) >= eps_floor
    sign_acc = (
        float(np.mean(np.sign(yp[above_floor]) == np.sign(yt[above_floor])))
        if np.any(above_floor)
        else None
    )

    if np.std(yp) <= 1e-15 or np.std(yt) <= 1e-15:
        spear = None
        cal_slope = None
        cal_intercept = None
    else:
        r_res = spearmanr(yp, yt)
        spear = float(r_res.statistic) if np.isfinite(r_res.statistic) else None
        cov = float(np.cov(yp, yt, ddof=0)[0, 1])
        var_p = float(np.var(yp, ddof=0))
        cal_slope = cov / var_p if var_p > 1e-15 else None
        cal_intercept = (
            float(np.mean(yt) - cal_slope * np.mean(yp)) if cal_slope is not None else None
        )

    k_eff = min(max(1, int(top_k)), len(yt))
    true_top = set(np.argsort(-np.abs(yt))[:k_eff].tolist())
    pred_top = set(np.argsort(-np.abs(yp))[:k_eff].tolist())
    top_k_precision = float(len(true_top & pred_top) / float(k_eff))

    return {
        "mae": mae,
        "rmse": rmse,
        "signed_error": signed_error,
        "directional_accuracy_above_floor": sign_acc,
        "spearman_r": spear,
        "calibration_slope": cal_slope,
        "calibration_intercept": cal_intercept,
        "top_k": k_eff,
        "top_k_retrieval_precision": top_k_precision,
    }


# ---------------------------------------------------------------------------
# Separate §11 Behavioral Harm & Forecast-Time Action Selection Decision Test
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HarmNoninferiorityConfig:
    """Prespecified §11 collateral-damage and factual-knowledge noninferiority limits."""

    max_factual_accuracy_loss: float = 0.02
    max_forward_kl_nats: float = 0.05
    max_candidate_mass_drop: float = 0.02
    min_mass_support: float = 1e-12
    min_commit_support: float = 1e-12
    confidence_level: float = 0.95
    bootstrap_draws: int = 2_000


def score_behavioral_harm_cohort(
    records: Sequence[Mapping[str, Any]],
    *,
    config: HarmNoninferiorityConfig | None = None,
    bootstrap_seed: int = 202711,
) -> dict[str, Any]:
    """Compute §11 M, C, S, p(T)=M*C*S change decompositions and factual/utility noninferiority."""
    cfg = config or HarmNoninferiorityConfig()
    if not records:
        raise ValueError("records must be non-empty")

    decomps = []
    invalid_count = 0
    exact_tie_count = 0
    exclusions: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        clean_st = compute_behavioral_state(
            p_f=float(rec["clean_p_f"]),
            p_g=float(rec["clean_p_g"]),
            p_u=float(rec["clean_p_u"]),
            target_key=str(rec["target_key"]),
            min_mass_support=cfg.min_mass_support,
            min_commit_support=cfg.min_commit_support,
        )
        edited_st = compute_behavioral_state(
            p_f=float(rec["edited_p_f"]),
            p_g=float(rec["edited_p_g"]),
            p_u=float(rec["edited_p_u"]),
            target_key=str(rec["target_key"]),
            min_mass_support=cfg.min_mass_support,
            min_commit_support=cfg.min_commit_support,
        )
        if abs(edited_st.p_f - edited_st.p_g) <= 1e-12:
            exact_tie_count += 1
        if bool(rec.get("invalid_generation", False)):
            invalid_count += 1
        dec = decompose_behavioral_change(clean_st, edited_st)
        decomps.append(dec)
        if not dec.valid:
            exclusions.append({"index": idx, "reason": dec.invalid_reason})

    valid_decomps = [d for d in decomps if d.valid]
    n_valid = len(valid_decomps)

    # Simultaneous paired cluster-bootstrapped noninferiority checks across damage endpoints.
    cluster_ids = [str(rec.get("cluster_id", f"item_{i}")) for i, rec in enumerate(records)]
    unique_clusters = sorted(set(cluster_ids))
    c_to_rows: dict[str, list[int]] = {c: [] for c in unique_clusters}
    for i, cid in enumerate(cluster_ids):
        c_to_rows[cid].append(i)

    mass_drops = np.array(
        [max(0.0, d.clean.mass_m - d.edited.mass_m) for d in decomps], dtype=np.float64
    )
    has_kl = all(
        "forward_kl_nats" in rec
        and rec["forward_kl_nats"] is not None
        and np.isfinite(float(rec["forward_kl_nats"]))
        for rec in records
    )
    has_factual = all(
        "factual_correct_clean" in rec
        and "factual_correct_edited" in rec
        and rec["factual_correct_clean"] is not None
        and rec["factual_correct_edited"] is not None
        and np.isfinite(float(rec["factual_correct_clean"]))
        and np.isfinite(float(rec["factual_correct_edited"]))
        for rec in records
    )

    measured_endpoints: dict[str, np.ndarray] = {"candidate_mass_drop": mass_drops}
    missing_endpoints: list[str] = []
    if has_kl:
        measured_endpoints["forward_kl_nats"] = np.array(
            [float(rec["forward_kl_nats"]) for rec in records], dtype=np.float64
        )
    else:
        missing_endpoints.append("forward_kl_nats")

    if has_factual:
        measured_endpoints["factual_accuracy_loss"] = np.array(
            [
                float(rec["factual_correct_clean"]) - float(rec["factual_correct_edited"])
                for rec in records
            ],
            dtype=np.float64,
        )
    else:
        missing_endpoints.append("factual_accuracy_loss")

    ep_names = tuple(measured_endpoints.keys())
    n_c = len(unique_clusters)
    n_ep = len(ep_names)
    c_means_mat = np.zeros((n_c, n_ep), dtype=np.float64)
    for j, name in enumerate(ep_names):
        vals = measured_endpoints[name]
        for ci, cid in enumerate(unique_clusters):
            c_means_mat[ci, j] = float(np.mean(vals[c_to_rows[cid]]))

    pt_vec = np.mean(c_means_mat, axis=0)
    alpha = 1.0 - cfg.confidence_level
    endpoint_cis: dict[str, dict[str, float]] = {}

    sim_q_crit: float | None
    if n_c < 2:
        sim_q_crit = None
        for j, name in enumerate(ep_names):
            pt = float(pt_vec[j])
            endpoint_cis[name] = {
                "mean": pt,
                "pointwise_ci_low": None,
                "pointwise_ci_high": None,
                "ci_low": None,
                "ci_high": None,
                "sim_upper_95": None,
            }
    else:
        rng = np.random.default_rng(bootstrap_seed)
        w = rng.multinomial(
            n_c,
            np.full(n_c, 1.0 / float(n_c), dtype=np.float64),
            size=cfg.bootstrap_draws,
        ).astype(np.float64)
        boot_mat = (w @ c_means_mat) / float(n_c)  # (B, n_ep)
        se_vec = np.std(boot_mat, axis=0, ddof=1)
        # Joint one-sided upper studentized sup-t simultaneous 95% band across all damage endpoints.
        z_upper = np.where(
            se_vec[None, :] > 1e-15,
            (boot_mat - pt_vec[None, :]) / np.where(se_vec[None, :] > 1e-15, se_vec[None, :], 1.0),
            0.0,
        )
        sim_q_crit = float(np.quantile(np.max(z_upper, axis=1), cfg.confidence_level))
        # Also compute joint one-sided percentile upper bound so skewed losses stay conservative.
        lo_a, hi_a = alpha / max(n_ep * 4.0, 1.0), alpha
        best_uh = np.quantile(boot_mat, 1.0 - lo_a, axis=0)
        for _ in range(24):
            mid = 0.5 * (lo_a + hi_a)
            uh = np.quantile(boot_mat, 1.0 - mid, axis=0)
            if float(np.mean(np.all(boot_mat <= uh[None, :], axis=1))) >= cfg.confidence_level:
                best_uh = uh
                lo_a = mid
            else:
                hi_a = mid

        for j, name in enumerate(ep_names):
            pt = float(pt_vec[j])
            pw_lo = float(np.quantile(boot_mat[:, j], 0.5 * alpha))
            pw_hi = float(np.quantile(boot_mat[:, j], 1.0 - alpha))
            sim_sup_t_hi = float(pt + sim_q_crit * se_vec[j])
            sim_hi = max(sim_sup_t_hi, float(best_uh[j]))
            endpoint_cis[name] = {
                "mean": pt,
                "pointwise_ci_low": pw_lo,
                "pointwise_ci_high": pw_hi,
                "ci_low": pw_lo,
                "ci_high": sim_hi,
                "sim_upper_95": sim_hi,
                "sim_sup_t_upper_95": sim_sup_t_hi,
                "sim_joint_quantile_upper_95": float(best_uh[j]),
            }

    mass_drop_ci = endpoint_cis["candidate_mass_drop"]
    kl_ci = endpoint_cis.get("forward_kl_nats")
    factual_loss_ci = endpoint_cis.get("factual_accuracy_loss")

    def _eval_endpoint_noninferior(ep_ci: dict[str, Any] | None, limit: float) -> bool | None:
        if ep_ci is None:
            return None
        if ep_ci["sim_upper_95"] is None:
            return False if float(ep_ci["mean"]) > limit else None
        return bool(float(ep_ci["sim_upper_95"]) <= limit)

    mass_noninferior = _eval_endpoint_noninferior(mass_drop_ci, cfg.max_candidate_mass_drop)
    kl_noninferior = _eval_endpoint_noninferior(kl_ci, cfg.max_forward_kl_nats)
    factual_noninferior = _eval_endpoint_noninferior(factual_loss_ci, cfg.max_factual_accuracy_loss)

    if any(x is False for x in (mass_noninferior, kl_noninferior, factual_noninferior)):
        verification_status = "VERIFIED_FAIL"
        all_passed = False
    elif missing_endpoints or n_c < 2:
        verification_status = "INCOMPLETE_UNVERIFIED"
        all_passed = False
    else:
        verification_status = "VERIFIED_PASS"
        all_passed = True

    return {
        "n_total": len(records),
        "n_valid_decompositions": n_valid,
        "n_excluded": len(exclusions),
        "exclusions": exclusions,
        "invalid_generation_count": invalid_count,
        "invalid_generation_rate": float(invalid_count / len(records)),
        "exact_tie_count": exact_tie_count,
        "mean_delta_p_t": float(np.mean([d.delta_p_t for d in decomps])),
        "mean_delta_m": float(np.mean([d.delta_m for d in decomps])),
        "mean_delta_c": float(np.mean([d.delta_c for d in valid_decomps if d.delta_c is not None]))
        if n_valid
        else None,
        "mean_delta_s": float(np.mean([d.delta_s for d in valid_decomps if d.delta_s is not None]))
        if n_valid
        else None,
        "mean_raw_mass_term": float(
            np.mean([d.raw_mass_term for d in valid_decomps if d.raw_mass_term is not None])
        )
        if n_valid
        else None,
        "mean_raw_commitment_term": float(
            np.mean(
                [d.raw_commitment_term for d in valid_decomps if d.raw_commitment_term is not None]
            )
        )
        if n_valid
        else None,
        "mean_raw_preference_term": float(
            np.mean(
                [d.raw_preference_term for d in valid_decomps if d.raw_preference_term is not None]
            )
        )
        if n_valid
        else None,
        "max_raw_decomposition_err": float(
            max(
                d.raw_decomposition_err
                for d in valid_decomps
                if d.raw_decomposition_err is not None
            )
        )
        if n_valid
        else None,
        "n_clusters": int(n_c),
        "simultaneous_damage_endpoints": list(ep_names),
        "missing_damage_endpoints": missing_endpoints,
        "simultaneous_sup_t_critical": sim_q_crit,
        "candidate_mass_drop": mass_drop_ci,
        "candidate_mass_noninferior": mass_noninferior,
        "forward_kl_nats": kl_ci,
        "forward_kl_noninferior": kl_noninferior,
        "factual_accuracy_loss": factual_loss_ci,
        "factual_noninferior": factual_noninferior,
        "noninferiority_status": verification_status,
        "all_noninferiority_passed": bool(all_passed),
    }


def select_actions_from_forecasts(
    forecast_menu_df: pd.DataFrame,
    firewall: EmbargoFirewall,
    *,
    harm_limit: float = 0.05,
    access_tier: AccessTier = AccessTier.TIER1_CLEAN_LOCAL,
    noop_action_id: str = "no_op",
) -> pd.DataFrame:
    """§11 forecast-time action selection using ONLY predicted loss & predicted harm.

    Enforces EmbargoFirewall so observed test KL or test outcomes can NEVER enter selection.
    Deterministic tie-breaking prefers no_op, then alphabetical action_id.
    """
    # Firewall check strictly blocks post_edit_kl, edited_kl, task_kl, collateral_kl, etc.
    firewall.check_columns(
        forecast_menu_df.columns,
        access_tier=access_tier,
        purpose=InspectionPurpose.BLIND_PREDICTION_INPUT,
    )
    required = {"item_id", "action_id", "predicted_loss", "predicted_harm"}
    missing = required - set(forecast_menu_df.columns)
    if missing:
        raise KeyError(f"forecast_menu_df missing required columns: {sorted(missing)}")

    chosen_rows: list[dict[str, Any]] = []
    for item_id, grp in forecast_menu_df.groupby("item_id", sort=True):
        feasible = grp.loc[grp["predicted_harm"] <= harm_limit + 1e-15]
        if len(feasible) == 0:
            # Always keep no_op available as fallback if present.
            noop_rows = grp.loc[grp["action_id"].astype(str) == noop_action_id]
            if len(noop_rows) == 0:
                raise ValueError(
                    f"No feasible action and no {noop_action_id!r} fallback for item {item_id!r}"
                )
            pick = noop_rows.iloc[0]
        else:
            # Deterministic tie-breaking: lowest predicted_loss, then prefer no_op, then action_id.
            ordered = feasible.assign(
                _is_not_noop=(feasible["action_id"].astype(str) != noop_action_id).astype(int)
            ).sort_values(
                by=["predicted_loss", "_is_not_noop", "action_id"],
                ascending=[True, True, True],
            )
            pick = ordered.iloc[0]
        chosen_rows.append(
            {
                "item_id": str(item_id),
                "chosen_action_id": str(pick["action_id"]),
                "predicted_loss": float(pick["predicted_loss"]),
                "predicted_harm": float(pick["predicted_harm"]),
            }
        )
    return pd.DataFrame(chosen_rows)


def evaluate_action_decision_test(
    chosen_actions_df: pd.DataFrame,
    realized_menu_df: pd.DataFrame,
    firewall: EmbargoFirewall,
    *,
    harm_limit: float = 0.05,
    noop_action_id: str = "no_op",
    bootstrap_draws: int = 2_000,
    bootstrap_seed: int = 202712,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Post-unblinding §11 evaluator scoring excess loss vs. oracle feasible action and no-op."""
    if not firewall.is_unblinded:
        raise SealedTargetLeakageError(
            "Action decision evaluation accesses realized outcomes/KL and requires "
            "authorized firewall.unblind() (§11)."
        )
    required = {"item_id", "cluster_id", "action_id", "realized_loss", "realized_harm"}
    missing = required - set(realized_menu_df.columns)
    if missing:
        raise KeyError(f"realized_menu_df missing required columns: {sorted(missing)}")

    chosen_ids_raw = [str(x) for x in chosen_actions_df["item_id"].tolist()]
    if len(set(chosen_ids_raw)) != len(chosen_ids_raw):
        raise ValueError("Duplicate item_id entries found in chosen_actions_df")
    chosen_map = {
        str(r.item_id): str(r.chosen_action_id) for r in chosen_actions_df.itertuples(index=False)
    }
    realized_item_set = {str(x) for x in realized_menu_df["item_id"].unique().tolist()}
    missing_realized = sorted(set(chosen_map.keys()) - realized_item_set)
    if missing_realized:
        raise KeyError(
            f"Chosen items missing realized outcomes in realized_menu_df: {missing_realized[:10]}"
        )

    item_records: list[dict[str, Any]] = []
    for item_id, grp in realized_menu_df.groupby("item_id", sort=True):
        iid = str(item_id)
        if iid not in chosen_map:
            raise KeyError(f"Item {iid!r} missing from chosen_actions_df")
        cid = str(grp["cluster_id"].iloc[0])
        chosen_act = chosen_map[iid]

        chosen_sub = grp.loc[grp["action_id"].astype(str) == chosen_act]
        noop_sub = grp.loc[grp["action_id"].astype(str) == noop_action_id]
        if len(chosen_sub) != 1 or len(noop_sub) != 1:
            raise ValueError(f"Expected unique chosen and no_op rows for item {iid!r}")

        chosen_loss = float(chosen_sub["realized_loss"].iloc[0])
        chosen_harm = float(chosen_sub["realized_harm"].iloc[0])
        noop_loss = float(noop_sub["realized_loss"].iloc[0])

        feasible = grp.loc[grp["realized_harm"] <= harm_limit + 1e-15]
        oracle_loss = float(feasible["realized_loss"].min()) if len(feasible) > 0 else noop_loss
        item_records.append(
            {
                "item_id": iid,
                "cluster_id": cid,
                "chosen_loss": chosen_loss,
                "noop_loss": noop_loss,
                "oracle_feasible_loss": oracle_loss,
                "excess_vs_oracle": chosen_loss - oracle_loss,
                "excess_vs_noop": chosen_loss - noop_loss,
                "harm_violated": float(chosen_harm > harm_limit + 1e-15),
            }
        )

    res_df = pd.DataFrame(item_records)
    # Cluster-equal weighting + paired cluster bootstrap CI.
    c_df = res_df.groupby("cluster_id", sort=True)[
        [
            "chosen_loss",
            "noop_loss",
            "oracle_feasible_loss",
            "excess_vs_oracle",
            "excess_vs_noop",
            "harm_violated",
        ]
    ].mean()
    n_c = len(c_df)
    rng = np.random.default_rng(int(bootstrap_seed))
    w = (
        rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=bootstrap_draws).astype(np.float64)
        / float(n_c)
        if n_c >= 2
        else np.ones((1, 1), dtype=np.float64)
    )
    alpha = 1.0 - confidence_level

    def _ci(col: str) -> dict[str, float]:
        vals = c_df[col].to_numpy(dtype=np.float64)
        draws = w @ vals
        return {
            "mean": float(np.mean(vals)),
            "ci_low": float(np.quantile(draws, 0.5 * alpha)),
            "ci_high": float(np.quantile(draws, 1.0 - 0.5 * alpha)),
        }

    return {
        "n_items": len(res_df),
        "n_clusters": n_c,
        "harm_limit": float(harm_limit),
        "mean_chosen_loss": float(c_df["chosen_loss"].mean()),
        "mean_noop_loss": float(c_df["noop_loss"].mean()),
        "mean_oracle_feasible_loss": float(c_df["oracle_feasible_loss"].mean()),
        "excess_loss_vs_oracle_feasible": _ci("excess_vs_oracle"),
        "excess_loss_vs_noop": _ci("excess_vs_noop"),
        "harm_violation_rate": _ci("harm_violated"),
        "task_separation_label": "SEPARATE_DECISION_TEST_NOT_BLIND_FORECAST_LEADERBOARD",
    }
