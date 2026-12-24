"""Shared leak-proof grouped-CV ridge, cost accounting, and pair-budget utilities (§10, §13)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from causal_lenses.experts.hybrids import DISCOVERY_TRAIN_CELL_BITS, SINGLES_ONLY_CELL_BITS
from causal_lenses.interventions.identity import (
    FULL_DONOR_WRITE_TOKEN,
    AccessTier,
    CanonicalInterventionSpec,
)
from causal_lenses.predictors.design_checks import (
    DesignRankReport,
    ZeroSupportReport,
    analyze_design_matrix,
    detect_and_drop_zero_support_columns,
)

DEFAULT_RIDGE_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
DEFAULT_FITTING_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
LOCKED_PAIR_BUDGET_ARMS: tuple[int, ...] = (14, 16, 32, 64)


@dataclass(frozen=True)
class CalibrationCostRecord:
    """§10.2 / §16 amortized cost and calibration budget record for one fitted predictor."""

    predictor_name: str
    access_tier: AccessTier
    pair_budget_arm: str
    distinct_pairs: int
    distinct_connected_groups: int
    unique_edited_labels: int
    fitting_seeds: int
    clean_passes_charged: int
    edited_passes_charged: int
    derivative_passes_charged: int
    nominal_parameters: int
    active_parameters: int
    design_rank: int
    effective_dof: float
    fit_wall_seconds: float
    predict_wall_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "predictor_name": self.predictor_name,
            "access_tier": self.access_tier.value,
            "pair_budget_arm": self.pair_budget_arm,
            "distinct_pairs": int(self.distinct_pairs),
            "distinct_connected_groups": int(self.distinct_connected_groups),
            "unique_edited_labels": int(self.unique_edited_labels),
            "fitting_seeds": int(self.fitting_seeds),
            "clean_passes_charged": int(self.clean_passes_charged),
            "edited_passes_charged": int(self.edited_passes_charged),
            "derivative_passes_charged": int(self.derivative_passes_charged),
            "nominal_parameters": int(self.nominal_parameters),
            "active_parameters": int(self.active_parameters),
            "design_rank": int(self.design_rank),
            "effective_dof": float(self.effective_dof),
            "fit_wall_seconds": float(self.fit_wall_seconds),
            "predict_wall_seconds": float(self.predict_wall_seconds),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RidgeCVFitResult:
    """Full diagnostics from a grouped-CV ridge fit with zero-support and rank auditing."""

    active_columns: tuple[str, ...]
    dropped_columns: tuple[str, ...]
    zero_support_report: ZeroSupportReport
    design_rank_report: DesignRankReport
    selected_lambda: float
    effective_dof: float
    weights: np.ndarray
    intercept: float
    scales: np.ndarray
    center: np.ndarray
    cv_mae_by_lambda: dict[float, float]
    best_cv_mae: float
    oof_predictions: np.ndarray
    seed_selected_lambdas: tuple[float, ...]
    seed_cv_maes: tuple[float, ...]
    n_groups: int
    n_splits: int
    fit_intercept: bool
    standardized: bool

    def predict_matrix(self, x_full: np.ndarray, full_column_names: Sequence[str]) -> np.ndarray:
        """Apply fitted weights to a feature matrix matching full_column_names."""
        arr = np.asarray(x_full, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(full_column_names):
            raise ValueError(
                f"Expected 2D matrix with {len(full_column_names)} columns, got shape {arr.shape}"
            )
        if len(self.active_columns) == 0:
            return np.full(arr.shape[0], self.intercept, dtype=np.float64)
        col_to_idx = {name: i for i, name in enumerate(full_column_names)}
        active_idx = [col_to_idx[name] for name in self.active_columns]
        x_active = arr[:, active_idx]
        x_scaled = (x_active - self.center[None, :]) / self.scales[None, :]
        return x_scaled @ self.weights + self.intercept

    def summary_dict(self) -> dict[str, Any]:
        return {
            "active_columns": list(self.active_columns),
            "dropped_columns": list(self.dropped_columns),
            "nominal_columns": len(self.active_columns) + len(self.dropped_columns),
            "active_count": len(self.active_columns),
            "dropped_count": len(self.dropped_columns),
            "rank_before_drop": self.zero_support_report.rank_before,
            "rank_after_drop": self.zero_support_report.rank_after,
            "numerical_rank": self.design_rank_report.numerical_rank,
            "linear_dependencies": self.design_rank_report.linear_dependencies,
            "effective_rank_svd": self.design_rank_report.effective_rank_svd,
            "condition_number": self.design_rank_report.condition_number,
            "selected_lambda": float(self.selected_lambda),
            "effective_dof": float(self.effective_dof),
            "best_cv_mae": float(self.best_cv_mae),
            "cv_mae_by_lambda": {str(k): float(v) for k, v in self.cv_mae_by_lambda.items()},
            "seed_selected_lambdas": [float(v) for v in self.seed_selected_lambdas],
            "seed_cv_maes": [float(v) for v in self.seed_cv_maes],
            "seed_cv_mae_std": float(np.std(self.seed_cv_maes, ddof=0))
            if self.seed_cv_maes
            else 0.0,
            "n_groups": int(self.n_groups),
            "n_splits": int(self.n_splits),
            "fit_intercept": bool(self.fit_intercept),
            "standardized": bool(self.standardized),
        }


def extract_group_ids(
    feature_table: pd.DataFrame,
    specs: Sequence[CanonicalInterventionSpec],
    group_ids: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve atomic connected-component cluster IDs for grouped CV (fail-closed)."""
    n = len(feature_table)
    if len(specs) != n:
        raise ValueError(f"feature_table rows ({n}) != specs length ({len(specs)})")
    if group_ids is not None:
        if len(group_ids) != n:
            raise ValueError(f"group_ids length ({len(group_ids)}) != feature_table rows ({n})")
        resolved = tuple(str(g).strip() for g in group_ids)
        if any(not g for g in resolved):
            raise ValueError("group_ids must not contain empty connected-component IDs")
        return resolved
    for col in ("cluster_id", "connected_component_id", "group_id"):
        if col in feature_table.columns:
            series = feature_table[col]
            if series.isna().any():
                raise ValueError(f"Connected-component column {col!r} contains missing values")
            resolved = tuple(str(g).strip() for g in series.tolist())
            if any(not g for g in resolved):
                raise ValueError(f"Connected-component column {col!r} contains empty strings")
            return resolved
    raise ValueError(
        "Connected-component group IDs are required for leak-proof grouped CV (§7.2, §13.2): "
        "pass explicit group_ids or include 'cluster_id' / 'connected_component_id' in "
        "feature_table (donor-recipient pair fallback is disallowed)."
    )


def extract_cell_bits(
    feature_table: pd.DataFrame,
    specs: Sequence[CanonicalInterventionSpec],
) -> list[tuple[int, int, int]]:
    """Extract (a, b, c) MoE component bits from feature_table or canonical specs."""
    n = len(feature_table)
    if len(specs) != n:
        raise ValueError(f"feature_table rows ({n}) != specs length ({len(specs)})")
    if "cell_bits" in feature_table.columns:
        out: list[tuple[int, int, int]] = []
        for raw in feature_table["cell_bits"].tolist():
            code = str(raw).strip()
            if len(code) != 3 or set(code) - {"0", "1"}:
                raise ValueError(f"Invalid cell_bits entry: {raw!r}")
            out.append((int(code[0]), int(code[1]), int(code[2])))
        return out
    if {"bit_a", "bit_b", "bit_c"}.issubset(feature_table.columns):
        return [
            (int(a), int(b), int(c))
            for a, b, c in zip(
                feature_table["bit_a"].tolist(),
                feature_table["bit_b"].tolist(),
                feature_table["bit_c"].tolist(),
                strict=True,
            )
        ]
    out_specs: list[tuple[int, int, int]] = []
    for spec in specs:
        comps = set(spec.canonical_write_components)
        if FULL_DONOR_WRITE_TOKEN in comps:
            out_specs.append((1, 1, 1))
        else:
            out_specs.append(
                (
                    1 if "router" in comps else 0,
                    1 if "routed_content" in comps else 0,
                    1 if "shared_path" in comps else 0,
                )
            )
    return out_specs


def make_grouped_folds(
    group_ids: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create atomic connected-component grouped K-fold indices with zero group overlap."""
    n = len(group_ids)
    if n == 0:
        raise ValueError("Cannot create grouped folds on empty dataset")
    groups = np.asarray([str(g) for g in group_ids], dtype=object)
    unique_groups = sorted(set(groups.tolist()))
    n_unique = len(unique_groups)
    if n_unique < 2:
        raise ValueError(
            f"Grouped CV requires at least 2 distinct connected components, got {n_unique}"
        )
    k = max(2, min(int(n_splits), n_unique))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_unique)
    shuffled_groups = [unique_groups[i] for i in perm]

    fold_group_sets: list[set[str]] = [set() for _ in range(k)]
    for idx, grp in enumerate(shuffled_groups):
        fold_group_sets[idx % k].add(grp)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(n, dtype=np.int64)
    for val_set in fold_group_sets:
        val_mask = np.isin(groups, list(val_set))
        val_idx = all_idx[val_mask]
        train_idx = all_idx[~val_mask]
        if len(val_idx) == 0 or len(train_idx) == 0:
            raise RuntimeError("Degenerate grouped fold encountered")
        folds.append((train_idx, val_idx))
    return folds


def group_weighted_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: Sequence[str],
) -> float:
    """Compute equal-group-weighted MAE (mean abs error per cluster, then across clusters)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(yt) != len(yp) or len(yt) != len(group_ids):
        raise ValueError("y_true, y_pred, and group_ids must have equal length")
    if len(yt) == 0:
        raise ValueError("Cannot compute group_weighted_mae on empty inputs")
    abs_err = np.abs(yt - yp)
    by_group: dict[str, list[float]] = defaultdict(list)
    for g, err in zip(group_ids, abs_err.tolist(), strict=True):
        by_group[str(g)].append(err)
    return float(np.mean([np.mean(vals) for vals in by_group.values()]))


def _compute_scales(
    x: np.ndarray, *, fit_intercept: bool, standardize: bool, zero_tol: float
) -> tuple[np.ndarray, np.ndarray]:
    n_cols = x.shape[1]
    if not standardize:
        center = np.mean(x, axis=0) if fit_intercept else np.zeros(n_cols, dtype=np.float64)
        scales = np.ones(n_cols, dtype=np.float64)
        return center, scales
    if fit_intercept:
        center = np.mean(x, axis=0)
        centered = x - center[None, :]
        scales = np.std(centered, axis=0, ddof=0)
    else:
        center = np.zeros(n_cols, dtype=np.float64)
        scales = np.sqrt(np.mean(x * x, axis=0))
    scales = np.where(scales > zero_tol, scales, 1.0)
    return center, scales


def _svd_ridge_path(
    x_scaled: np.ndarray,
    y_target: np.ndarray,
    ridge_grid: Sequence[float],
) -> dict[float, np.ndarray]:
    """Solve ridge regression across an entire lambda grid using a single SVD."""
    u, s, vt = np.linalg.svd(x_scaled, full_matrices=False)
    uty = u.T @ y_target
    s_sq = s * s
    weights_by_lam: dict[float, np.ndarray] = {}
    for lam in ridge_grid:
        lam_f = float(lam)
        if lam_f == 0.0:
            tol = max(x_scaled.shape) * np.finfo(np.float64).eps * (float(s[0]) if s.size else 1.0)
            inv_s = np.where(s > tol, 1.0 / s, 0.0)
            w = vt.T @ (inv_s * uty)
        else:
            w = vt.T @ ((s / (s_sq + lam_f)) * uty)
        weights_by_lam[lam_f] = w
    return weights_by_lam


def fit_grouped_cv_ridge(
    x: np.ndarray,
    y: np.ndarray,
    column_names: Sequence[str],
    group_ids: Sequence[str],
    *,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    n_splits: int = 5,
    fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
    fit_intercept: bool = False,
    standardize: bool = False,
    zero_tol: float = 1e-12,
) -> RidgeCVFitResult:
    """Fit zero-intercept or intercept ridge with leak-proof grouped CV and zero-support pruning."""
    arr = np.asarray(x, dtype=np.float64)
    y_vec = np.asarray(y, dtype=np.float64).ravel()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D design matrix, got shape {arr.shape}")
    if arr.shape[0] != len(y_vec) or arr.shape[0] != len(group_ids):
        raise ValueError("x, y, and group_ids must have identical row counts")
    if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(y_vec)):
        raise ValueError("Non-finite values detected in training design matrix or targets")
    if len(ridge_grid) == 0:
        raise ValueError("ridge_grid must be non-empty")
    if len(fitting_seeds) == 0:
        raise ValueError("fitting_seeds must be non-empty")

    grid = tuple(sorted(float(lam) for lam in set(ridge_grid)))
    if any(lam < 0.0 for lam in grid):
        raise ValueError(f"Ridge penalties must be non-negative, got {grid}")

    zs_report = detect_and_drop_zero_support_columns(arr, column_names, tol=zero_tol)
    x_active = zs_report.pruned_matrix
    active_cols = zs_report.kept_columns
    dropped_cols = zs_report.dropped_columns
    unique_groups = sorted(set(str(g) for g in group_ids))
    n_groups = len(unique_groups)
    actual_splits = max(2, min(int(n_splits), n_groups)) if n_groups >= 2 else 1

    if len(active_cols) == 0:
        oof_accum = np.zeros(len(y_vec), dtype=np.float64)
        seed_maes: list[float] = []
        if n_groups >= 2:
            for seed in fitting_seeds:
                folds = make_grouped_folds(group_ids, n_splits=actual_splits, seed=int(seed))
                oof_seed = np.zeros(len(y_vec), dtype=np.float64)
                for tr_idx, va_idx in folds:
                    pred_val = float(np.mean(y_vec[tr_idx])) if fit_intercept else 0.0
                    oof_seed[va_idx] = pred_val
                oof_accum += oof_seed
                seed_maes.append(group_weighted_mae(y_vec, oof_seed, group_ids))
            oof_mean = oof_accum / float(len(fitting_seeds))
        else:
            pred_val = float(np.mean(y_vec)) if fit_intercept else 0.0
            oof_mean = np.full(len(y_vec), pred_val, dtype=np.float64)
            seed_maes = [group_weighted_mae(y_vec, oof_mean, group_ids)]
        final_intercept = float(np.mean(y_vec)) if fit_intercept else 0.0
        best_mae = float(np.mean(seed_maes))
        empty_rank = DesignRankReport(
            n_rows=arr.shape[0],
            n_cols=0,
            numerical_rank=0,
            linear_dependencies=0,
            effective_rank_svd=0.0,
            condition_number=float("inf"),
            singular_values=(),
            rank_tolerance=zero_tol,
            ridge_effective_dof={lam: 0.0 for lam in grid},
        )
        return RidgeCVFitResult(
            active_columns=(),
            dropped_columns=dropped_cols,
            zero_support_report=zs_report,
            design_rank_report=empty_rank,
            selected_lambda=grid[-1],
            effective_dof=0.0,
            weights=np.zeros(0, dtype=np.float64),
            intercept=final_intercept,
            scales=np.zeros(0, dtype=np.float64),
            center=np.zeros(0, dtype=np.float64),
            cv_mae_by_lambda={lam: best_mae for lam in grid},
            best_cv_mae=best_mae,
            oof_predictions=oof_mean,
            seed_selected_lambdas=tuple(grid[-1] for _ in fitting_seeds),
            seed_cv_maes=tuple(seed_maes),
            n_groups=n_groups,
            n_splits=actual_splits,
            fit_intercept=fit_intercept,
            standardized=standardize,
        )

    seed_oof_by_lam: dict[float, np.ndarray] = {
        lam: np.zeros(len(y_vec), dtype=np.float64) for lam in grid
    }
    seed_mae_accum: dict[float, list[float]] = {lam: [] for lam in grid}
    seed_selected_lambdas: list[float] = []
    seed_best_maes: list[float] = []

    for seed in fitting_seeds:
        folds = make_grouped_folds(group_ids, n_splits=actual_splits, seed=int(seed))
        oof_seed: dict[float, np.ndarray] = {
            lam: np.zeros(len(y_vec), dtype=np.float64) for lam in grid
        }
        for tr_idx, va_idx in folds:
            x_tr = x_active[tr_idx]
            y_tr = y_vec[tr_idx]
            x_va = x_active[va_idx]
            center_f, scales_f = _compute_scales(
                x_tr,
                fit_intercept=fit_intercept,
                standardize=standardize,
                zero_tol=zero_tol,
            )
            x_tr_s = (x_tr - center_f[None, :]) / scales_f[None, :]
            x_va_s = (x_va - center_f[None, :]) / scales_f[None, :]
            y_mean = float(np.mean(y_tr)) if fit_intercept else 0.0
            y_tr_c = y_tr - y_mean
            w_path = _svd_ridge_path(x_tr_s, y_tr_c, grid)
            for lam in grid:
                oof_seed[lam][va_idx] = x_va_s @ w_path[lam] + y_mean

        best_seed_lam = grid[-1]
        best_seed_mae = float("inf")
        for lam in grid:
            mae_val = group_weighted_mae(y_vec, oof_seed[lam], group_ids)
            seed_mae_accum[lam].append(mae_val)
            seed_oof_by_lam[lam] += oof_seed[lam]
            if mae_val < best_seed_mae - 1e-12 or (
                abs(mae_val - best_seed_mae) <= 1e-12 and lam > best_seed_lam
            ):
                best_seed_mae = mae_val
                best_seed_lam = lam
        seed_selected_lambdas.append(best_seed_lam)
        seed_best_maes.append(best_seed_mae)

    cv_mae_by_lambda = {lam: float(np.mean(seed_mae_accum[lam])) for lam in grid}
    selected_lambda = grid[-1]
    best_cv_mae = float("inf")
    for lam in grid:
        m = cv_mae_by_lambda[lam]
        if m < best_cv_mae - 1e-12 or (abs(m - best_cv_mae) <= 1e-12 and lam > selected_lambda):
            best_cv_mae = m
            selected_lambda = lam

    oof_mean = seed_oof_by_lam[selected_lambda] / float(len(fitting_seeds))

    center_full, scales_full = _compute_scales(
        x_active,
        fit_intercept=fit_intercept,
        standardize=standardize,
        zero_tol=zero_tol,
    )
    x_full_scaled = (x_active - center_full[None, :]) / scales_full[None, :]
    y_full_mean = float(np.mean(y_vec)) if fit_intercept else 0.0
    final_weights = _svd_ridge_path(x_full_scaled, y_vec - y_full_mean, (selected_lambda,))[
        selected_lambda
    ]
    rank_report = analyze_design_matrix(
        x_full_scaled,
        ridge_lambdas=tuple(sorted(set(grid) | {0.0, selected_lambda})),
    )
    eff_dof = float(rank_report.ridge_effective_dof[selected_lambda]) + (
        1.0 if fit_intercept else 0.0
    )

    return RidgeCVFitResult(
        active_columns=active_cols,
        dropped_columns=dropped_cols,
        zero_support_report=zs_report,
        design_rank_report=rank_report,
        selected_lambda=float(selected_lambda),
        effective_dof=eff_dof,
        weights=final_weights,
        intercept=y_full_mean,
        scales=scales_full,
        center=center_full,
        cv_mae_by_lambda=cv_mae_by_lambda,
        best_cv_mae=float(best_cv_mae),
        oof_predictions=oof_mean,
        seed_selected_lambdas=tuple(seed_selected_lambdas),
        seed_cv_maes=tuple(seed_best_maes),
        n_groups=n_groups,
        n_splits=actual_splits,
        fit_intercept=fit_intercept,
        standardized=standardize,
    )


def sample_haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample an exact Haar-random orthogonal matrix Q in O(dim) (Mezzadri 2007)."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    z = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    return (q * diag[None, :]).astype(np.float64, copy=False)


def select_nested_pair_budget_indices(
    feature_table: pd.DataFrame,
    *,
    pair_budget: int | None = 64,
    singles_only: bool = False,
    pair_col: str = "pair_id",
    cluster_col: str = "cluster_id",
    cell_col: str = "cell_bits",
) -> np.ndarray:
    """Select nested discovery pair-budget arms (14 <= 16 <= 32 <= 64) + singles-only arm.

    Round-robin sampling across sorted connected components guarantees strict nesting:
      pairs(14) subset pairs(16) subset pairs(32) subset pairs(64),
    and strictly excludes cell '111' (and '000').
    """
    allowed_cells = set(SINGLES_ONLY_CELL_BITS if singles_only else DISCOVERY_TRAIN_CELL_BITS)
    if cell_col not in feature_table.columns:
        raise KeyError(f"Missing required column {cell_col!r} in feature_table")
    if pair_col not in feature_table.columns or cluster_col not in feature_table.columns:
        raise KeyError(f"Missing required columns {pair_col!r} or {cluster_col!r} in feature_table")

    cell_mask = feature_table[cell_col].astype(str).isin(allowed_cells).to_numpy()
    eligible_df = feature_table.loc[cell_mask]

    pairs_by_cluster: dict[str, list[str]] = defaultdict(list)
    seen_pairs: set[str] = set()
    for cid, pid in zip(
        eligible_df[cluster_col].astype(str).tolist(),
        eligible_df[pair_col].astype(str).tolist(),
        strict=True,
    ):
        if pid not in seen_pairs:
            pairs_by_cluster[cid].append(pid)
            seen_pairs.add(pid)
    for cid in pairs_by_cluster:
        pairs_by_cluster[cid].sort()

    ordered_pairs: list[str] = []
    sorted_clusters = sorted(pairs_by_cluster.keys())
    depth = 0
    while True:
        added_any = False
        for cid in sorted_clusters:
            plist = pairs_by_cluster[cid]
            if depth < len(plist):
                ordered_pairs.append(plist[depth])
                added_any = True
        if not added_any:
            break
        depth += 1

    if pair_budget is not None:
        if pair_budget <= 0:
            raise ValueError(f"pair_budget must be positive, got {pair_budget}")
        selected_pairs = set(ordered_pairs[:pair_budget])
    else:
        selected_pairs = set(ordered_pairs)

    row_mask = cell_mask & feature_table[pair_col].astype(str).isin(selected_pairs).to_numpy()
    return np.flatnonzero(row_mask)
