"""Tier 1, Tier 2, and Tier 3 intervention-prediction baselines (§10, §10.2, §13.3).

Access tiers enforced fail-closed via EmbargoFirewall:
  - Tier 1 (clean local inputs only — primary blind leaderboard):
      ZeroChangeBaseline, DiscoveryMeanBaseline, UncalibratedLensBaseline (J/R/J++),
      ProjectedWholeWriteDeltaBaseline, EditNormBaseline, RouterOverlapBaseline,
      MaskOnlyCOARBaseline, CapacityMatchedGenericRidgeBaseline, CapacityMatchedMLPBaseline.
  - Tier 2 (complete clean recipient+donor passes — parallel track):
      CleanDonorMarginBaseline, CalibratedDonorMarginBaseline.
  - Tier 3 (clean derivatives & compatible switch-aware comparator — parallel track):
      CleanPointGradientBaseline, SecondOrderHVPBaseline, XuSwitchAwareComparator
      (with explicit unsupported-cell flagging and zero silent imputation).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from causal_lenses.interventions.identity import (
    AccessTier,
    CanonicalInterventionSpec,
    EmbargoFirewall,
)
from causal_lenses.predictors.base import Predictor
from causal_lenses.predictors.common import (
    DEFAULT_FITTING_SEEDS,
    DEFAULT_RIDGE_GRID,
    CalibrationCostRecord,
    RidgeCVFitResult,
    extract_cell_bits,
    extract_group_ids,
    fit_grouped_cv_ridge,
    group_weighted_mae,
    make_grouped_folds,
)
from causal_lenses.predictors.design_checks import LENS_ORDER
from causal_lenses.predictors.method_a import extract_method_a_design


def _extract_whole_write_lens_totals(
    feature_table: pd.DataFrame,
    specs: Sequence[CanonicalInterventionSpec],
    lenses: tuple[str, ...] = LENS_ORDER,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Extract per-lens projected whole-write deltas H_l = u^T A_l (z_abc - z_000)."""
    direct_cols = [f"whole_write_delta_{lens}" for lens in lenses]
    if all(c in feature_table.columns for c in direct_cols):
        return (
            feature_table[direct_cols].to_numpy(dtype=np.float64),
            tuple(direct_cols),
        )
    alt_cols = [f"H:{lens}" for lens in lenses]
    if all(c in feature_table.columns for c in alt_cols):
        return (
            feature_table[alt_cols].to_numpy(dtype=np.float64),
            tuple(alt_cols),
        )
    x_a12, _ = extract_method_a_design(feature_table, specs, variant="a12", lenses=lenses)
    totals = [np.sum(x_a12[:, 4 * i : 4 * (i + 1)], axis=1) for i in range(len(lenses))]
    names = tuple(f"whole_write_delta_{lens}" for lens in lenses)
    return np.column_stack(totals), names


def _distinct_pairs(feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]) -> int:
    if "pair_id" in feature_table.columns:
        return int(feature_table["pair_id"].nunique())
    return len({(s.donor_id, s.recipient_id) for s in specs})


class ZeroChangeBaseline(Predictor):
    """Tier 1 zero-training baseline predicting 0.0 nats change for every edit."""

    def __init__(self, *, pair_budget_arm: str = "zero_label") -> None:
        self._pair_budget_arm = pair_budget_arm
        self._best_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        return "baseline_zero_change"

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER1_CLEAN_LOCAL

    @property
    def best_cv_mae(self) -> float:
        if self._best_cv_mae is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return float(self._best_cv_mae)

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        y_vec = np.asarray(targets, dtype=np.float64).ravel()
        cv_mae = group_weighted_mae(y_vec, np.zeros_like(y_vec), groups)
        self._best_cv_mae = cv_mae
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=_distinct_pairs(feature_table, specs),
            distinct_connected_groups=len(set(groups)),
            unique_edited_labels=0,
            fitting_seeds=0,
            clean_passes_charged=0,
            edited_passes_charged=0,
            derivative_passes_charged=0,
            nominal_parameters=0,
            active_parameters=0,
            design_rank=0,
            effective_dof=0.0,
            fit_wall_seconds=time.perf_counter() - t0,
        )
        return {
            "predictor_name": self.name,
            "access_tier": self.access_tier.value,
            "best_cv_mae": float(cv_mae),
            "effective_dof": 0.0,
            "cost_record": self._cost_record.to_dict(),
        }

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        self.validate_predict_inputs(feature_table, specs, firewall)
        return np.zeros(len(feature_table), dtype=np.float64)


class DiscoveryMeanBaseline(Predictor):
    """Tier 1 constant baseline predicting the discovery group-weighted target mean."""

    def __init__(
        self,
        *,
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        pair_budget_arm: str = "64_pairs",
    ) -> None:
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._pair_budget_arm = pair_budget_arm
        self._mean_value: float | None = None
        self._best_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        return "baseline_discovery_mean"

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER1_CLEAN_LOCAL

    @property
    def best_cv_mae(self) -> float:
        if self._best_cv_mae is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return float(self._best_cv_mae)

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    @staticmethod
    def _group_equal_mean(y_vals: np.ndarray, grp_ids: Sequence[str]) -> float:
        by_g: dict[str, list[float]] = {}
        for g, y in zip(grp_ids, y_vals.tolist(), strict=True):
            by_g.setdefault(str(g), []).append(float(y))
        return float(np.mean([np.mean(v) for v in by_g.values()]))

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        y_vec = np.asarray(targets, dtype=np.float64).ravel()

        seed_maes: list[float] = []
        for seed in self._fitting_seeds:
            folds = make_grouped_folds(groups, n_splits=self._n_splits, seed=seed)
            oof = np.zeros_like(y_vec)
            for tr_idx, va_idx in folds:
                tr_groups = [groups[i] for i in tr_idx]
                oof[va_idx] = self._group_equal_mean(y_vec[tr_idx], tr_groups)
            seed_maes.append(group_weighted_mae(y_vec, oof, groups))

        self._mean_value = self._group_equal_mean(y_vec, groups)
        self._best_cv_mae = float(np.mean(seed_maes))
        pairs = _distinct_pairs(feature_table, specs)
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=pairs,
            distinct_connected_groups=len(set(groups)),
            unique_edited_labels=len(specs),
            fitting_seeds=len(self._fitting_seeds),
            clean_passes_charged=0,
            edited_passes_charged=len(specs),
            derivative_passes_charged=0,
            nominal_parameters=1,
            active_parameters=1,
            design_rank=1,
            effective_dof=1.0,
            fit_wall_seconds=time.perf_counter() - t0,
        )
        return {
            "predictor_name": self.name,
            "access_tier": self.access_tier.value,
            "discovery_mean": float(self._mean_value),
            "best_cv_mae": float(self._best_cv_mae),
            "effective_dof": 1.0,
            "cost_record": self._cost_record.to_dict(),
        }

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        if self._mean_value is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        self.validate_predict_inputs(feature_table, specs, firewall)
        return np.full(len(feature_table), self._mean_value, dtype=np.float64)


class UncalibratedLensBaseline(Predictor):
    """Tier 1 zero-training uncalibrated single-lens projection baseline (J, R, or J++)."""

    def __init__(self, lens: str = "J", *, pair_budget_arm: str = "zero_label") -> None:
        if lens not in LENS_ORDER:
            raise ValueError(f"lens must be one of {LENS_ORDER}, got {lens!r}")
        self._lens = lens
        self._pair_budget_arm = pair_budget_arm
        self._best_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        safe = self._lens.lower().replace("+", "p")
        return f"baseline_uncalibrated_{safe}"

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER1_CLEAN_LOCAL

    @property
    def best_cv_mae(self) -> float:
        if self._best_cv_mae is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return float(self._best_cv_mae)

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    def _extract_lens_total(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> np.ndarray:
        totals, _ = _extract_whole_write_lens_totals(feature_table, specs, lenses=(self._lens,))
        return totals[:, 0]

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        preds = self._extract_lens_total(feature_table, specs)
        cv_mae = group_weighted_mae(targets, preds, groups)
        self._best_cv_mae = cv_mae
        pairs = _distinct_pairs(feature_table, specs)
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=pairs,
            distinct_connected_groups=len(set(groups)),
            unique_edited_labels=0,
            fitting_seeds=0,
            clean_passes_charged=2 * pairs,
            edited_passes_charged=0,
            derivative_passes_charged=0,
            nominal_parameters=0,
            active_parameters=0,
            design_rank=1,
            effective_dof=0.0,
            fit_wall_seconds=time.perf_counter() - t0,
            metadata={"lens": self._lens},
        )
        return {
            "predictor_name": self.name,
            "lens": self._lens,
            "access_tier": self.access_tier.value,
            "best_cv_mae": float(cv_mae),
            "effective_dof": 0.0,
            "cost_record": self._cost_record.to_dict(),
        }

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        self.validate_predict_inputs(feature_table, specs, firewall)
        return self._extract_lens_total(feature_table, specs)


class _RidgeBaselineBase(Predictor):
    """Internal base class for grouped-CV ridge baselines across Tiers 1, 2, and 3."""

    def __init__(
        self,
        *,
        predictor_name: str,
        tier: AccessTier,
        ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        fit_intercept: bool = False,
        standardize: bool = False,
        pair_budget_arm: str = "64_pairs",
        derivative_passes_per_pair: int = 0,
    ) -> None:
        self._name = predictor_name
        self._tier = tier
        self._ridge_grid = tuple(float(v) for v in ridge_grid)
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._fit_intercept = bool(fit_intercept)
        self._standardize = bool(standardize)
        self._pair_budget_arm = pair_budget_arm
        self._derivative_passes_per_pair = int(derivative_passes_per_pair)
        self._fit_result: RidgeCVFitResult | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def access_tier(self) -> AccessTier:
        return self._tier

    @property
    def fit_result(self) -> RidgeCVFitResult:
        if self._fit_result is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return self._fit_result

    @property
    def best_cv_mae(self) -> float:
        return float(self.fit_result.best_cv_mae)

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    def _build_design(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        raise NotImplementedError

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        x_mat, cols = self._build_design(feature_table, specs)
        fit_res = fit_grouped_cv_ridge(
            x_mat,
            targets,
            cols,
            groups,
            ridge_grid=self._ridge_grid,
            n_splits=self._n_splits,
            fitting_seeds=self._fitting_seeds,
            fit_intercept=self._fit_intercept,
            standardize=self._standardize,
        )
        self._fit_result = fit_res
        pairs = _distinct_pairs(feature_table, specs)
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=pairs,
            distinct_connected_groups=fit_res.n_groups,
            unique_edited_labels=len(specs),
            fitting_seeds=len(self._fitting_seeds),
            clean_passes_charged=2 * pairs,
            edited_passes_charged=len(specs),
            derivative_passes_charged=self._derivative_passes_per_pair * pairs,
            nominal_parameters=len(cols) + (1 if self._fit_intercept else 0),
            active_parameters=len(fit_res.active_columns) + (1 if self._fit_intercept else 0),
            design_rank=fit_res.design_rank_report.numerical_rank,
            effective_dof=fit_res.effective_dof,
            fit_wall_seconds=time.perf_counter() - t0,
        )
        summary = fit_res.summary_dict()
        summary["predictor_name"] = self.name
        summary["access_tier"] = self.access_tier.value
        summary["cost_record"] = self._cost_record.to_dict()
        return summary

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        fit_res = self.fit_result
        self.validate_predict_inputs(feature_table, specs, firewall)
        x_mat, cols = self._build_design(feature_table, specs)
        return fit_res.predict_matrix(x_mat, cols)


class ProjectedWholeWriteDeltaBaseline(_RidgeBaselineBase):
    """Tier 1 ridge on 3 projected whole-write deltas [H_J, H_R, H_J++] without pathway split."""

    def __init__(self, *, lenses: tuple[str, ...] = LENS_ORDER, **kwargs: Any) -> None:
        self._lenses = tuple(lenses)
        super().__init__(
            predictor_name=kwargs.pop("predictor_name", "baseline_projected_whole_write"),
            tier=AccessTier.TIER1_CLEAN_LOCAL,
            fit_intercept=False,
            standardize=False,
            **kwargs,
        )

    def _build_design(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        return _extract_whole_write_lens_totals(feature_table, specs, lenses=self._lenses)


class EditNormBaseline(_RidgeBaselineBase):
    """Tier 1 ridge on local write L2 displacement norm (and squared norm)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            predictor_name=kwargs.pop("predictor_name", "baseline_edit_norm"),
            tier=AccessTier.TIER1_CLEAN_LOCAL,
            fit_intercept=False,
            standardize=True,
            **kwargs,
        )

    def _build_design(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        if "edit_norm" not in feature_table.columns:
            raise KeyError("EditNormBaseline requires column 'edit_norm' in feature_table")
        norm = feature_table["edit_norm"].to_numpy(dtype=np.float64)
        cols = [norm, norm * norm]
        names = ["edit_norm", "edit_norm_sq"]
        if "signed_edit_norm" in feature_table.columns:
            cols.append(feature_table["signed_edit_norm"].to_numpy(dtype=np.float64))
            names.append("signed_edit_norm")
        return np.column_stack(cols), tuple(names)


class RouterOverlapBaseline(_RidgeBaselineBase):
    """Tier 1 ridge on clean-run router overlap / weight shift (no lens or neuron features)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            predictor_name=kwargs.pop("predictor_name", "baseline_router_overlap"),
            tier=AccessTier.TIER1_CLEAN_LOCAL,
            fit_intercept=False,
            standardize=True,
            **kwargs,
        )

    def _build_design(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        if "router_overlap" not in feature_table.columns:
            raise KeyError(
                "RouterOverlapBaseline requires column 'router_overlap' in feature_table"
            )
        bits = np.asarray(extract_cell_bits(feature_table, specs), dtype=np.float64)
        a_bit = bits[:, 0]
        overlap = feature_table["router_overlap"].to_numpy(dtype=np.float64)
        dissim = a_bit * (1.0 - overlap)
        cols = [dissim, a_bit * overlap]
        names = ["a_router_dissimilarity", "a_router_overlap"]
        if "router_l1_shift" in feature_table.columns:
            cols.append(a_bit * feature_table["router_l1_shift"].to_numpy(dtype=np.float64))
            names.append("a_router_l1_shift")
        return np.column_stack(cols), tuple(names)


class MaskOnlyCOARBaseline(_RidgeBaselineBase):
    """Tier 1 COAR-style mask-only ablation baseline using only edit component masks."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            predictor_name=kwargs.pop("predictor_name", "baseline_mask_only_coar"),
            tier=AccessTier.TIER1_CLEAN_LOCAL,
            fit_intercept=False,
            standardize=False,
            **kwargs,
        )

    def _build_design(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        bits = np.asarray(extract_cell_bits(feature_table, specs), dtype=np.float64)
        a, b, c = bits[:, 0], bits[:, 1], bits[:, 2]
        x = np.column_stack([a, b, c, a * b, a * c, b * c])
        return x, ("mask_a", "mask_b", "mask_c", "mask_ab", "mask_ac", "mask_bc")


class CapacityMatchedGenericRidgeBaseline(_RidgeBaselineBase):
    """Tier 1 capacity-matched generic ridge on equal-information clean local features."""

    def __init__(
        self,
        *,
        feature_columns: Sequence[str] | None = None,
        polynomial_degree: int = 2,
        **kwargs: Any,
    ) -> None:
        self._feature_columns = tuple(feature_columns) if feature_columns is not None else None
        self._polynomial_degree = int(polynomial_degree)
        super().__init__(
            predictor_name=kwargs.pop("predictor_name", "baseline_generic_ridge"),
            tier=AccessTier.TIER1_CLEAN_LOCAL,
            fit_intercept=False,
            standardize=True,
            **kwargs,
        )

    def _build_design(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        if self._feature_columns is not None:
            cols = list(self._feature_columns)
            base = feature_table[cols].to_numpy(dtype=np.float64)
            names = list(cols)
        else:
            generic_cols = sorted(c for c in feature_table.columns if c.startswith("generic_feat_"))
            if generic_cols:
                base = feature_table[generic_cols].to_numpy(dtype=np.float64)
                names = generic_cols
            else:
                # Equal-info aggregate clean local summary: whole-write deltas + norm + overlap.
                h_mat, h_names = _extract_whole_write_lens_totals(feature_table, specs)
                extra_mats = [h_mat]
                names = list(h_names)
                for col in ("edit_norm", "router_overlap", "router_l1_shift"):
                    if col in feature_table.columns:
                        extra_mats.append(feature_table[col].to_numpy(dtype=np.float64)[:, None])
                        names.append(col)
                base = np.hstack(extra_mats)

        if self._polynomial_degree < 2:
            return base, tuple(names)
        out_cols = [base]
        out_names = list(names)
        d = base.shape[1]
        for i in range(d):
            for j in range(i, d):
                out_cols.append((base[:, i] * base[:, j])[:, None])
                out_names.append(f"poly:{names[i]}*{names[j]}")
        return np.hstack(out_cols), tuple(out_names)


class CapacityMatchedMLPBaseline(Predictor):
    """Tier 1 pure-NumPy 1-hidden-layer tanh MLP with L2 decay & 5-seed grouped CV."""

    def __init__(
        self,
        *,
        feature_columns: Sequence[str] | None = None,
        hidden_dim: int = 8,
        alpha_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        max_iter: int = 120,
        pair_budget_arm: str = "64_pairs",
        predictor_name: str = "baseline_generic_mlp",
    ) -> None:
        self._feature_columns = tuple(feature_columns) if feature_columns is not None else None
        self._hidden_dim = int(hidden_dim)
        self._alpha_grid = tuple(float(a) for a in alpha_grid)
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._max_iter = int(max_iter)
        self._pair_budget_arm = pair_budget_arm
        self._name = predictor_name

        self._resolved_columns: tuple[str, ...] = ()
        self._scales: np.ndarray | None = None
        self._seed_params: list[tuple[np.ndarray, np.ndarray]] = []
        self._selected_alpha: float | None = None
        self._best_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER1_CLEAN_LOCAL

    @property
    def best_cv_mae(self) -> float:
        if self._best_cv_mae is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return float(self._best_cv_mae)

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    def _extract_features(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        if self._feature_columns is not None:
            cols = tuple(self._feature_columns)
            return feature_table[list(cols)].to_numpy(dtype=np.float64), cols
        generic_cols = sorted(c for c in feature_table.columns if c.startswith("generic_feat_"))
        if generic_cols:
            return feature_table[generic_cols].to_numpy(dtype=np.float64), tuple(generic_cols)
        h_mat, h_names = _extract_whole_write_lens_totals(feature_table, specs)
        mats = [h_mat]
        names = list(h_names)
        bits = np.asarray(extract_cell_bits(feature_table, specs), dtype=np.float64)
        mats.append(bits)
        names.extend(["bit_a", "bit_b", "bit_c"])
        for col in ("edit_norm", "router_overlap", "router_l1_shift"):
            if col in feature_table.columns:
                mats.append(feature_table[col].to_numpy(dtype=np.float64)[:, None])
                names.append(col)
        return np.hstack(mats), tuple(names)

    @staticmethod
    def _unpack_params(theta: np.ndarray, d_in: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        w1 = theta[: d_in * h].reshape(d_in, h)
        w2 = theta[d_in * h : d_in * h + h]
        return w1, w2

    @classmethod
    def _fit_single_mlp(
        cls,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        *,
        hidden_dim: int,
        alpha: float,
        seed: int,
        max_iter: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Zero-bias odd-activation (tanh) MLP guarantees exact 0 prediction at no-op (x = 0).
        n, d_in = x_tr.shape
        rng = np.random.default_rng(int(seed))
        scale1 = 1.0 / np.sqrt(max(d_in, 1))
        scale2 = 1.0 / np.sqrt(max(hidden_dim, 1))
        init = np.concatenate(
            [
                rng.normal(0.0, scale1, size=d_in * hidden_dim),
                rng.normal(0.0, scale2, size=hidden_dim),
            ]
        )

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w1, w2 = cls._unpack_params(theta, d_in, hidden_dim)
            z1 = x_tr @ w1
            h1 = np.tanh(z1)
            pred = h1 @ w2
            err = pred - y_tr
            mse = 0.5 * float(np.mean(err * err))
            reg = 0.5 * alpha * float(np.dot(theta, theta)) / float(max(n, 1))
            d_pred = err / float(max(n, 1))
            g_w2 = h1.T @ d_pred + (alpha / float(max(n, 1))) * w2
            d_h1 = np.outer(d_pred, w2)
            d_z1 = d_h1 * (1.0 - h1 * h1)
            g_w1 = x_tr.T @ d_z1 + (alpha / float(max(n, 1))) * w1
            grad = np.concatenate([g_w1.ravel(), g_w2.ravel()])
            return mse + reg, grad

        res = minimize(
            loss_and_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_iter},
        )
        return cls._unpack_params(res.x, d_in, hidden_dim)

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        x_mat, cols = self._extract_features(feature_table, specs)
        y_vec = np.asarray(targets, dtype=np.float64).ravel()

        cv_mae_by_alpha: dict[float, float] = {}
        for alpha in self._alpha_grid:
            seed_maes: list[float] = []
            for seed in self._fitting_seeds:
                folds = make_grouped_folds(groups, n_splits=self._n_splits, seed=seed)
                oof = np.zeros_like(y_vec)
                for fold_idx, (tr_idx, va_idx) in enumerate(folds):
                    x_tr = x_mat[tr_idx]
                    scales = np.sqrt(np.mean(x_tr * x_tr, axis=0))
                    scales = np.where(scales > 1e-12, scales, 1.0)
                    w1, w2 = self._fit_single_mlp(
                        x_tr / scales[None, :],
                        y_vec[tr_idx],
                        hidden_dim=self._hidden_dim,
                        alpha=alpha,
                        seed=1000 * seed + fold_idx,
                        max_iter=self._max_iter,
                    )
                    oof[va_idx] = np.tanh((x_mat[va_idx] / scales[None, :]) @ w1) @ w2
                seed_maes.append(group_weighted_mae(y_vec, oof, groups))
            cv_mae_by_alpha[alpha] = float(np.mean(seed_maes))

        best_alpha = self._alpha_grid[-1]
        best_mae = float("inf")
        for alpha in sorted(self._alpha_grid):
            m = cv_mae_by_alpha[alpha]
            if m < best_mae - 1e-12 or (abs(m - best_mae) <= 1e-12 and alpha > best_alpha):
                best_mae = m
                best_alpha = alpha

        full_scales = np.sqrt(np.mean(x_mat * x_mat, axis=0))
        full_scales = np.where(full_scales > 1e-12, full_scales, 1.0)
        x_full_s = x_mat / full_scales[None, :]
        seed_params = [
            self._fit_single_mlp(
                x_full_s,
                y_vec,
                hidden_dim=self._hidden_dim,
                alpha=best_alpha,
                seed=10_000 + seed,
                max_iter=self._max_iter,
            )
            for seed in self._fitting_seeds
        ]

        self._resolved_columns = cols
        self._scales = full_scales
        self._seed_params = seed_params
        self._selected_alpha = float(best_alpha)
        self._best_cv_mae = float(best_mae)

        n_params = x_mat.shape[1] * self._hidden_dim + self._hidden_dim
        pairs = _distinct_pairs(feature_table, specs)
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=pairs,
            distinct_connected_groups=len(set(groups)),
            unique_edited_labels=len(specs),
            fitting_seeds=len(self._fitting_seeds),
            clean_passes_charged=2 * pairs,
            edited_passes_charged=len(specs),
            derivative_passes_charged=0,
            nominal_parameters=n_params,
            active_parameters=n_params,
            design_rank=int(np.linalg.matrix_rank(x_full_s)),
            effective_dof=float(min(n_params, len(y_vec))),
            fit_wall_seconds=time.perf_counter() - t0,
            metadata={"hidden_dim": self._hidden_dim, "selected_alpha": float(best_alpha)},
        )
        return {
            "predictor_name": self.name,
            "access_tier": self.access_tier.value,
            "hidden_dim": self._hidden_dim,
            "selected_alpha": float(best_alpha),
            "cv_mae_by_alpha": {str(k): float(v) for k, v in cv_mae_by_alpha.items()},
            "best_cv_mae": float(best_mae),
            "nominal_parameters": n_params,
            "cost_record": self._cost_record.to_dict(),
        }

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        if self._scales is None or not self._seed_params:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        self.validate_predict_inputs(feature_table, specs, firewall)
        x_mat, cols = self._extract_features(feature_table, specs)
        if cols != self._resolved_columns:
            raise ValueError(f"Feature columns mismatch: {cols} != {self._resolved_columns}")
        x_s = x_mat / self._scales[None, :]
        preds = np.mean([np.tanh(x_s @ w1) @ w2 for w1, w2 in self._seed_params], axis=0)
        return preds.astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# Tier 2 Baselines: Complete clean recipient + donor forward passes
# ---------------------------------------------------------------------------


class CleanDonorMarginBaseline(Predictor):
    """Tier 2 uncalibrated clean donor-minus-recipient margin baseline (0 edited labels)."""

    def __init__(self, *, pair_budget_arm: str = "zero_label_tier2") -> None:
        self._pair_budget_arm = pair_budget_arm
        self._best_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        return "tier2_clean_donor_margin"

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER2_CLEAN_FULL_PASS

    @property
    def best_cv_mae(self) -> float:
        if self._best_cv_mae is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return float(self._best_cv_mae)

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    @staticmethod
    def _extract_margin_diff(feature_table: pd.DataFrame) -> np.ndarray:
        if "donor_minus_recipient_margin" in feature_table.columns:
            return feature_table["donor_minus_recipient_margin"].to_numpy(dtype=np.float64)
        if {"clean_donor_margin", "clean_recipient_margin"}.issubset(feature_table.columns):
            return feature_table["clean_donor_margin"].to_numpy(dtype=np.float64) - feature_table[
                "clean_recipient_margin"
            ].to_numpy(dtype=np.float64)
        raise KeyError(
            "CleanDonorMarginBaseline requires 'donor_minus_recipient_margin' or "
            "both 'clean_donor_margin' and 'clean_recipient_margin'."
        )

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        preds = self._extract_margin_diff(feature_table)
        cv_mae = group_weighted_mae(targets, preds, groups)
        self._best_cv_mae = cv_mae
        pairs = _distinct_pairs(feature_table, specs)
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=pairs,
            distinct_connected_groups=len(set(groups)),
            unique_edited_labels=0,
            fitting_seeds=0,
            clean_passes_charged=2 * pairs,
            edited_passes_charged=0,
            derivative_passes_charged=0,
            nominal_parameters=0,
            active_parameters=0,
            design_rank=1,
            effective_dof=0.0,
            fit_wall_seconds=time.perf_counter() - t0,
        )
        return {
            "predictor_name": self.name,
            "access_tier": self.access_tier.value,
            "best_cv_mae": float(cv_mae),
            "effective_dof": 0.0,
            "cost_record": self._cost_record.to_dict(),
        }

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        self.validate_predict_inputs(feature_table, specs, firewall)
        return self._extract_margin_diff(feature_table)


class CalibratedDonorMarginBaseline(_RidgeBaselineBase):
    """Tier 2 discovery-calibrated clean donor-minus-recipient margin predictor."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            predictor_name=kwargs.pop("predictor_name", "tier2_calibrated_donor_margin"),
            tier=AccessTier.TIER2_CLEAN_FULL_PASS,
            fit_intercept=False,
            standardize=False,
            **kwargs,
        )

    def _build_design(
        self, feature_table: pd.DataFrame, specs: Sequence[CanonicalInterventionSpec]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        diff = CleanDonorMarginBaseline._extract_margin_diff(feature_table)
        bits = np.asarray(extract_cell_bits(feature_table, specs), dtype=np.float64)
        a, b, c = bits[:, 0], bits[:, 1], bits[:, 2]
        # Allow per-component scaling of the clean donor-recipient margin gap (000 -> 0).
        cols = [a * diff, b * diff, c * diff, (a * b) * diff]
        names = [
            "T2:a_donor_margin_diff",
            "T2:b_donor_margin_diff",
            "T2:c_donor_margin_diff",
            "T2:ab_donor_margin_diff",
        ]
        return np.column_stack(cols), tuple(names)


# ---------------------------------------------------------------------------
# Tier 3 Baselines: Clean gradients, second-order HVP, & Xu et al. switch-aware slot
# ---------------------------------------------------------------------------


class CleanPointGradientBaseline(Predictor):
    """Tier 3 clean point-gradient baseline (grad_z m(x_0) . dz), uncalibrated or calibrated."""

    def __init__(
        self,
        *,
        calibrated: bool = False,
        ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        pair_budget_arm: str = "64_pairs_tier3",
    ) -> None:
        self._calibrated = bool(calibrated)
        self._ridge_grid = tuple(float(v) for v in ridge_grid)
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._pair_budget_arm = pair_budget_arm
        self._fit_result: RidgeCVFitResult | None = None
        self._best_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        return "tier3_clean_gradient_calibrated" if self._calibrated else "tier3_clean_gradient"

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER3_CLEAN_DERIVATIVES

    @property
    def best_cv_mae(self) -> float:
        if self._best_cv_mae is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return float(self._best_cv_mae)

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        if "clean_grad_dot_delta" not in feature_table.columns:
            raise KeyError("CleanPointGradientBaseline requires column 'clean_grad_dot_delta'")
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        g = feature_table["clean_grad_dot_delta"].to_numpy(dtype=np.float64)
        pairs = _distinct_pairs(feature_table, specs)

        if not self._calibrated:
            cv_mae = group_weighted_mae(targets, g, groups)
            self._best_cv_mae = cv_mae
            self._cost_record = CalibrationCostRecord(
                predictor_name=self.name,
                access_tier=self.access_tier,
                pair_budget_arm="zero_label_tier3",
                distinct_pairs=pairs,
                distinct_connected_groups=len(set(groups)),
                unique_edited_labels=0,
                fitting_seeds=0,
                clean_passes_charged=2 * pairs,
                edited_passes_charged=0,
                derivative_passes_charged=pairs,
                nominal_parameters=0,
                active_parameters=0,
                design_rank=1,
                effective_dof=0.0,
                fit_wall_seconds=time.perf_counter() - t0,
            )
            return {
                "predictor_name": self.name,
                "access_tier": self.access_tier.value,
                "best_cv_mae": float(cv_mae),
                "effective_dof": 0.0,
                "cost_record": self._cost_record.to_dict(),
            }

        fit_res = fit_grouped_cv_ridge(
            g[:, None],
            targets,
            ("clean_grad_dot_delta",),
            groups,
            ridge_grid=self._ridge_grid,
            n_splits=self._n_splits,
            fitting_seeds=self._fitting_seeds,
            fit_intercept=False,
        )
        self._fit_result = fit_res
        self._best_cv_mae = float(fit_res.best_cv_mae)
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=pairs,
            distinct_connected_groups=fit_res.n_groups,
            unique_edited_labels=len(specs),
            fitting_seeds=len(self._fitting_seeds),
            clean_passes_charged=2 * pairs,
            edited_passes_charged=len(specs),
            derivative_passes_charged=pairs,
            nominal_parameters=1,
            active_parameters=len(fit_res.active_columns),
            design_rank=fit_res.design_rank_report.numerical_rank,
            effective_dof=fit_res.effective_dof,
            fit_wall_seconds=time.perf_counter() - t0,
        )
        summary = fit_res.summary_dict()
        summary["predictor_name"] = self.name
        summary["access_tier"] = self.access_tier.value
        summary["cost_record"] = self._cost_record.to_dict()
        return summary

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        self.validate_predict_inputs(feature_table, specs, firewall)
        if "clean_grad_dot_delta" not in feature_table.columns:
            raise KeyError("CleanPointGradientBaseline requires column 'clean_grad_dot_delta'")
        g = feature_table["clean_grad_dot_delta"].to_numpy(dtype=np.float64)
        if not self._calibrated:
            return g
        if self._fit_result is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return self._fit_result.predict_matrix(g[:, None], ("clean_grad_dot_delta",))


class SecondOrderHVPBaseline(Predictor):
    """Tier 3 second-order clean Taylor curvature/HVP predictor (grad . dz + 0.5 * dz^T H dz)."""

    def __init__(
        self,
        *,
        calibrated: bool = True,
        ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        pair_budget_arm: str = "64_pairs_tier3",
    ) -> None:
        self._calibrated = bool(calibrated)
        self._ridge_grid = tuple(float(v) for v in ridge_grid)
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._pair_budget_arm = pair_budget_arm
        self._fit_result: RidgeCVFitResult | None = None
        self._best_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        return "tier3_second_order_hvp_calibrated" if self._calibrated else "tier3_second_order_hvp"

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER3_CLEAN_DERIVATIVES

    @property
    def best_cv_mae(self) -> float:
        if self._best_cv_mae is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return float(self._best_cv_mae)

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    @staticmethod
    def _extract_terms(feature_table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if "clean_grad_dot_delta" not in feature_table.columns:
            raise KeyError("SecondOrderHVPBaseline requires 'clean_grad_dot_delta'")
        hvp_col = (
            "hessian_vector_product" if "hessian_vector_product" in feature_table.columns else "hvp"
        )
        if hvp_col not in feature_table.columns:
            raise KeyError("SecondOrderHVPBaseline requires 'hessian_vector_product' or 'hvp'")
        g = feature_table["clean_grad_dot_delta"].to_numpy(dtype=np.float64)
        hvp = feature_table[hvp_col].to_numpy(dtype=np.float64)
        return g, hvp

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        g, hvp = self._extract_terms(feature_table)
        pairs = _distinct_pairs(feature_table, specs)

        if not self._calibrated:
            preds = g + 0.5 * hvp
            cv_mae = group_weighted_mae(targets, preds, groups)
            self._best_cv_mae = cv_mae
            self._cost_record = CalibrationCostRecord(
                predictor_name=self.name,
                access_tier=self.access_tier,
                pair_budget_arm="zero_label_tier3",
                distinct_pairs=pairs,
                distinct_connected_groups=len(set(groups)),
                unique_edited_labels=0,
                fitting_seeds=0,
                clean_passes_charged=2 * pairs,
                edited_passes_charged=0,
                derivative_passes_charged=2 * pairs,
                nominal_parameters=0,
                active_parameters=0,
                design_rank=2,
                effective_dof=0.0,
                fit_wall_seconds=time.perf_counter() - t0,
            )
            return {
                "predictor_name": self.name,
                "access_tier": self.access_tier.value,
                "best_cv_mae": float(cv_mae),
                "effective_dof": 0.0,
                "cost_record": self._cost_record.to_dict(),
            }

        x = np.column_stack([g, 0.5 * hvp])
        fit_res = fit_grouped_cv_ridge(
            x,
            targets,
            ("clean_grad_dot_delta", "half_hvp"),
            groups,
            ridge_grid=self._ridge_grid,
            n_splits=self._n_splits,
            fitting_seeds=self._fitting_seeds,
            fit_intercept=False,
        )
        self._fit_result = fit_res
        self._best_cv_mae = float(fit_res.best_cv_mae)
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=pairs,
            distinct_connected_groups=fit_res.n_groups,
            unique_edited_labels=len(specs),
            fitting_seeds=len(self._fitting_seeds),
            clean_passes_charged=2 * pairs,
            edited_passes_charged=len(specs),
            derivative_passes_charged=2 * pairs,
            nominal_parameters=2,
            active_parameters=len(fit_res.active_columns),
            design_rank=fit_res.design_rank_report.numerical_rank,
            effective_dof=fit_res.effective_dof,
            fit_wall_seconds=time.perf_counter() - t0,
        )
        summary = fit_res.summary_dict()
        summary["predictor_name"] = self.name
        summary["access_tier"] = self.access_tier.value
        summary["cost_record"] = self._cost_record.to_dict()
        return summary

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        self.validate_predict_inputs(feature_table, specs, firewall)
        g, hvp = self._extract_terms(feature_table)
        if not self._calibrated:
            return g + 0.5 * hvp
        if self._fit_result is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return self._fit_result.predict_matrix(
            np.column_stack([g, 0.5 * hvp]), ("clean_grad_dot_delta", "half_hvp")
        )


@dataclass(frozen=True)
class SwitchAwareSupportReport:
    """Explicit compatibility ledger for the Tier 3 Xu et al. switch-aware comparator (§10)."""

    predictions: np.ndarray
    supported_mask: np.ndarray
    n_total: int
    n_supported: int
    n_unsupported: int
    compatibility_rate: float
    unsupported_canonical_ids: tuple[str, ...]
    unsupported_reasons: dict[str, str]
    claim_scope_note: str


class XuSwitchAwareComparator(Predictor):
    """Tier 3 compatible Xu et al. routing-switch-aware adapter with explicit unsupported flagging.

    Never fabricates or imputes predictions on unsupported architectures/cells (e.g., dense layers,
    coupled post-FFN norm, or multi-branch injections where the switch-aware assumptions fail).
    Unsupported cells are returned as NaN and logged explicitly in SwitchAwareSupportReport.
    """

    def __init__(
        self,
        *,
        calibrated: bool = False,
        ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        pair_budget_arm: str = "64_pairs_tier3",
    ) -> None:
        self._calibrated = bool(calibrated)
        self._ridge_grid = tuple(float(v) for v in ridge_grid)
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._pair_budget_arm = pair_budget_arm
        self._fit_result: RidgeCVFitResult | None = None
        self._best_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None
        self._last_support_report: SwitchAwareSupportReport | None = None

    @property
    def name(self) -> str:
        return "tier3_xu_switch_aware_calibrated" if self._calibrated else "tier3_xu_switch_aware"

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER3_CLEAN_DERIVATIVES

    @property
    def best_cv_mae(self) -> float | None:
        return self._best_cv_mae

    @property
    def last_support_report(self) -> SwitchAwareSupportReport | None:
        return self._last_support_report

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    @staticmethod
    def _extract_switch_inputs(
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
        if "xu_switch_forecast" in feature_table.columns:
            raw = feature_table["xu_switch_forecast"].to_numpy(dtype=np.float64)
        elif "estimated_switch_second_order" in feature_table.columns:
            raw = feature_table["estimated_switch_second_order"].to_numpy(dtype=np.float64)
        else:
            raw = np.full(len(feature_table), np.nan, dtype=np.float64)

        supported = np.isfinite(raw)
        if "xu_supported" in feature_table.columns:
            supported = supported & feature_table["xu_supported"].to_numpy(dtype=bool)

        reasons: dict[str, str] = {}
        reason_col = (
            feature_table["xu_unsupported_reason"].tolist()
            if "xu_unsupported_reason" in feature_table.columns
            else [None] * len(feature_table)
        )
        for idx, (is_ok, spec, r_msg) in enumerate(zip(supported, specs, reason_col, strict=True)):
            if not is_ok:
                cid = spec.canonical_id
                if r_msg is not None and str(r_msg).strip() and str(r_msg).lower() != "nan":
                    reasons[cid] = str(r_msg).strip()
                elif not np.isfinite(raw[idx]):
                    reasons[cid] = "xu_switch_forecast_unavailable_or_nonfinite"
                else:
                    reasons[cid] = "flagged_unsupported_cell"
        return raw, supported, reasons

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        raw, supported, reasons = self._extract_switch_inputs(feature_table, specs)
        n_sup = int(np.sum(supported))
        n_unsup = int(len(supported) - n_sup)
        pairs = _distinct_pairs(feature_table, specs)

        if n_sup == 0:
            self._best_cv_mae = None
            self._fit_result = None
            return {
                "predictor_name": self.name,
                "access_tier": self.access_tier.value,
                "supported_train_count": 0,
                "unsupported_train_count": n_unsup,
                "compatibility_rate": 0.0,
                "unsupported_reasons": reasons,
                "best_cv_mae": None,
                "claim_scope_note": "No compatible cells available for Xu switch-aware comparator.",
            }

        sup_idx = np.flatnonzero(supported)
        sup_groups = [groups[i] for i in sup_idx]
        sup_targets = np.asarray(targets, dtype=np.float64).ravel()[sup_idx]
        sup_raw = raw[sup_idx]

        if not self._calibrated:
            cv_mae = group_weighted_mae(sup_targets, sup_raw, sup_groups)
            self._best_cv_mae = cv_mae
            eff_dof = 0.0
            active_params = 0
        else:
            if len(set(sup_groups)) < 2:
                raise ValueError(
                    "Calibrated XuSwitchAwareComparator requires >= 2 supported discovery groups"
                )
            fit_res = fit_grouped_cv_ridge(
                sup_raw[:, None],
                sup_targets,
                ("xu_switch_forecast",),
                sup_groups,
                ridge_grid=self._ridge_grid,
                n_splits=self._n_splits,
                fitting_seeds=self._fitting_seeds,
                fit_intercept=False,
            )
            self._fit_result = fit_res
            self._best_cv_mae = float(fit_res.best_cv_mae)
            eff_dof = float(fit_res.effective_dof)
            active_params = len(fit_res.active_columns)

        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm if self._calibrated else "zero_label_tier3",
            distinct_pairs=pairs,
            distinct_connected_groups=len(set(sup_groups)),
            unique_edited_labels=n_sup if self._calibrated else 0,
            fitting_seeds=len(self._fitting_seeds) if self._calibrated else 0,
            clean_passes_charged=2 * pairs,
            edited_passes_charged=n_sup if self._calibrated else 0,
            derivative_passes_charged=2 * pairs,
            nominal_parameters=1 if self._calibrated else 0,
            active_parameters=active_params,
            design_rank=1,
            effective_dof=eff_dof,
            fit_wall_seconds=time.perf_counter() - t0,
            metadata={"unsupported_train_count": n_unsup},
        )
        return {
            "predictor_name": self.name,
            "access_tier": self.access_tier.value,
            "supported_train_count": n_sup,
            "unsupported_train_count": n_unsup,
            "compatibility_rate": float(n_sup / len(supported)),
            "unsupported_reasons": reasons,
            "best_cv_mae": self._best_cv_mae,
            "effective_dof": eff_dof,
            "cost_record": self._cost_record.to_dict(),
        }

    def predict_with_support_report(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> SwitchAwareSupportReport:
        """Predict on supported cells and explicitly flag unsupported cells as NaN."""
        self.validate_predict_inputs(feature_table, specs, firewall)
        raw, supported, reasons = self._extract_switch_inputs(feature_table, specs)
        preds = np.full(len(feature_table), np.nan, dtype=np.float64)
        sup_idx = np.flatnonzero(supported)
        if len(sup_idx) > 0:
            if not self._calibrated:
                preds[sup_idx] = raw[sup_idx]
            else:
                if self._fit_result is None:
                    raise RuntimeError(f"{self.name} has no fitted calibration weights")
                preds[sup_idx] = self._fit_result.predict_matrix(
                    raw[sup_idx][:, None], ("xu_switch_forecast",)
                )
        n_total = len(feature_table)
        n_sup = int(len(sup_idx))
        n_unsup = n_total - n_sup
        note = (
            "All evaluation cells compatible."
            if n_unsup == 0
            else (
                f"Restricted comparison: {n_unsup}/{n_total} cells unsupported "
                "and excluded from Xu score."
            )
        )
        report = SwitchAwareSupportReport(
            predictions=preds,
            supported_mask=supported,
            n_total=n_total,
            n_supported=n_sup,
            n_unsupported=n_unsup,
            compatibility_rate=float(n_sup / n_total) if n_total > 0 else 0.0,
            unsupported_canonical_ids=tuple(sorted(reasons.keys())),
            unsupported_reasons=reasons,
            claim_scope_note=note,
        )
        self._last_support_report = report
        return report

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        return self.predict_with_support_report(feature_table, specs, firewall).predictions


def select_strongest_validation_baseline(
    baselines: Sequence[Predictor],
    feature_table: pd.DataFrame,
    targets: np.ndarray,
    specs: Sequence[CanonicalInterventionSpec],
    firewall: EmbargoFirewall,
    *,
    group_ids: Sequence[str] | None = None,
    equivalence_tol_nats: float = 0.01,
) -> dict[str, Any]:
    """Fit candidate baselines strictly on discovery and lock strongest with Gate 3 tie-break.

    Locked Gate 3 rule: among candidates whose grouped discovery CV MAE lies within
    equivalence_tol_nats (0.01 nats) of the minimum CV MAE, prefer the simpler / lower-cost
    model ordered by (effective_dof, unique_edited_labels, active_parameters, cv_mae, name).
    """
    if not baselines:
        raise ValueError("baselines must be non-empty")
    if equivalence_tol_nats < 0.0:
        raise ValueError(f"equivalence_tol_nats must be >= 0, got {equivalence_tol_nats}")

    summaries: dict[str, dict[str, Any]] = {}
    candidates: list[tuple[str, float, float, int, int]] = []

    for bl in baselines:
        res = bl.fit(feature_table, targets, specs, firewall, group_ids=group_ids)  # type: ignore[call-arg]
        summaries[bl.name] = res
        cv_mae = res.get("best_cv_mae")
        if cv_mae is None or not np.isfinite(cv_mae):
            continue
        cost = res.get("cost_record", {})
        dof = float(res.get("effective_dof", cost.get("effective_dof", float("inf"))))
        edited_labels = int(cost.get("unique_edited_labels", 0))
        active_params = int(cost.get("active_parameters", 0))
        candidates.append((bl.name, float(cv_mae), dof, edited_labels, active_params))

    if not candidates:
        raise RuntimeError("No candidate baseline produced a finite grouped CV MAE")

    min_mae = min(c[1] for c in candidates)
    min_mae_name = min(candidates, key=lambda c: (c[1], c[2], c[3], c[4], c[0]))[0]
    within_band = [c for c in candidates if c[1] <= min_mae + equivalence_tol_nats + 1e-12]
    chosen = min(within_band, key=lambda c: (c[2], c[3], c[4], c[1], c[0]))
    best_name, best_mae, best_dof, _, _ = chosen

    return {
        "selected_baseline_name": best_name,
        "selected_baseline_cv_mae": float(best_mae),
        "selected_baseline_effective_dof": float(best_dof),
        "min_cv_mae_nats": float(min_mae),
        "min_cv_mae_baseline_name": min_mae_name,
        "equivalence_tol_nats": float(equivalence_tol_nats),
        "candidates_within_equivalence_band": [c[0] for c in within_band],
        "simpler_model_tiebreak_applied": bool(best_name != min_mae_name),
        "individual_baselines": summaries,
    }
