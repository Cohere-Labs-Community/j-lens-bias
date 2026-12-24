"""Method C: Combined neuron and expert representations & A+B ensembles (§10).

Implements all preregistered Method C comparators, logging SVD design rank, effective DOF,
and exact per-lens reconstruction residuals for every variant:
  - c24_raw: raw 24-column ridge [A_12, B_12] (rank <= 21 due to P + N == H per lens),
  - c21_dedup: de-duplicated 21-column ridge (A_12 + [U, pos_top, neg_top] per lens),
  - a_dup_total_control: A_12 with duplicated totals [H_J, H_R, H_J++] (ridge shrinkage control),
  - a_plus_abs_mass: A_12 + unsigned absolute mass [U_J, U_R, U_J++],
  - c21_rotated_control / c24_rotated_control: capacity-matched rotated-neuron controls,
  - c_component_interactions: component-specific A x B interactions (zero-support pruned),
  - c_quadratic: regularized quadratic expansion of C21 (zero-support pruned),
  - ensemble_equal: equal-weight A+B ensemble (0.5 * A + 0.5 * B),
  - ensemble_val_weighted: val-weighted A+B ensemble tuned strictly inside grouped discovery CV.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from causal_lenses.interventions.identity import (
    AccessTier,
    CanonicalInterventionSpec,
    EmbargoFirewall,
    InspectionPurpose,
)
from causal_lenses.predictors.base import Predictor
from causal_lenses.predictors.common import (
    DEFAULT_FITTING_SEEDS,
    DEFAULT_RIDGE_GRID,
    CalibrationCostRecord,
    RidgeCVFitResult,
    extract_group_ids,
    fit_grouped_cv_ridge,
    group_weighted_mae,
    make_grouped_folds,
)
from causal_lenses.predictors.design_checks import (
    LENS_ORDER,
    MethodCComparisonReport,
    build_method_c_24_and_21,
)
from causal_lenses.predictors.method_a import MethodAPredictor, extract_method_a_design
from causal_lenses.predictors.method_b import MethodBPredictor, extract_method_b_design

METHOD_C_VARIANTS: frozenset[str] = frozenset(
    {
        "c24_raw",
        "c21_dedup",
        "a_dup_total_control",
        "a_plus_abs_mass",
        "c21_rotated_control",
        "c24_rotated_control",
        "c_component_interactions",
        "c_quadratic",
        "ensemble_equal",
        "ensemble_val_weighted",
    }
)


def build_method_c_variant_design(
    feature_table: pd.DataFrame,
    specs: Sequence[CanonicalInterventionSpec],
    *,
    variant: str,
    b_ranking_mode: str = "pooled",
    lenses: tuple[str, ...] = LENS_ORDER,
) -> tuple[np.ndarray, tuple[str, ...], MethodCComparisonReport]:
    """Construct design matrix and 24-vs-21 audit report for a linear/interaction C variant."""
    x_a12, _ = extract_method_a_design(feature_table, specs, variant="a12", lenses=lenses)
    b_variant = (
        "rotated_coordinates"
        if variant in {"c21_rotated_control", "c24_rotated_control"}
        else "b12_signed"
    )
    x_b12, _ = extract_method_b_design(
        feature_table,
        variant=b_variant,
        ranking_mode=b_ranking_mode,
        lenses=lenses,
    )
    c_report = build_method_c_24_and_21(x_a12, x_b12, lenses=lenses)

    if variant in {"c24_raw", "c24_rotated_control"}:
        cols = (
            tuple(f"ROT:{n}" for n in c_report.cols_24)
            if variant == "c24_rotated_control"
            else c_report.cols_24
        )
        return c_report.x_24, cols, c_report

    if variant in {"c21_dedup", "c21_rotated_control"}:
        cols = (
            tuple(f"ROT:{n}" for n in c_report.cols_21)
            if variant == "c21_rotated_control"
            else c_report.cols_21
        )
        return c_report.x_21, cols, c_report

    if variant == "a_dup_total_control":
        # Duplicate each lens total H_l = aG + bE + cS + abGE (same 3 linear dependencies as C24).
        dup_cols: list[np.ndarray] = []
        dup_names: list[str] = []
        for idx, lens in enumerate(lenses):
            h_l = np.sum(x_a12[:, 4 * idx : 4 * (idx + 1)], axis=1)
            dup_cols.append(h_l)
            dup_names.append(f"A_DUP:{lens}:total_H")
        a_names = c_report.cols_21[: 4 * len(lenses)]
        return (
            np.hstack([x_a12, np.column_stack(dup_cols)]),
            a_names + tuple(dup_names),
            c_report,
        )

    if variant == "a_plus_abs_mass":
        u_cols: list[np.ndarray] = []
        u_names: list[str] = []
        for idx, lens in enumerate(lenses):
            p_tot = x_b12[:, 4 * idx] + x_b12[:, 4 * idx + 1]
            n_tot = x_b12[:, 4 * idx + 2] + x_b12[:, 4 * idx + 3]
            u_cols.append(p_tot - n_tot)
            u_names.append(f"C_ABS:{lens}:abs_mass_U")
        a_names = c_report.cols_21[: 4 * len(lenses)]
        return (
            np.hstack([x_a12, np.column_stack(u_cols)]),
            a_names + tuple(u_names),
            c_report,
        )

    if variant == "c_component_interactions":
        # C21 + within-lens cross-products between A's 4 pathway terms and C21's 3 neuron summaries.
        x21 = c_report.x_21
        names21 = list(c_report.cols_21)
        inter_cols: list[np.ndarray] = [x21]
        inter_names = list(names21)
        n_a = 4 * len(lenses)
        for idx, lens in enumerate(lenses):
            a_slice = range(4 * idx, 4 * (idx + 1))
            b_slice = range(n_a + 3 * idx, n_a + 3 * (idx + 1))
            for ai in a_slice:
                for bi in b_slice:
                    inter_cols.append((x21[:, ai] * x21[:, bi])[:, None])
                    inter_names.append(f"C_INT:{lens}:{names21[ai]}x{names21[bi]}")
        return np.hstack(inter_cols), tuple(inter_names), c_report

    if variant == "c_quadratic":
        # Full regularized second-order expansion of de-duplicated C21 (zero-support pruned later).
        x21 = c_report.x_21
        names21 = list(c_report.cols_21)
        d = x21.shape[1]
        quad_cols: list[np.ndarray] = [x21]
        quad_names = list(names21)
        for i in range(d):
            for j in range(i, d):
                quad_cols.append((x21[:, i] * x21[:, j])[:, None])
                quad_names.append(f"C_QUAD:{names21[i]}*{names21[j]}")
        return np.hstack(quad_cols), tuple(quad_names), c_report

    raise ValueError(f"build_method_c_variant_design does not handle ensemble variant {variant!r}")


class MethodCPredictor(Predictor):
    """§10 Method C combined predictor (24-col, 21-col dedup, controls, and A+B ensembles)."""

    def __init__(
        self,
        *,
        variant: str = "c21_dedup",
        b_ranking_mode: str = "pooled",
        lenses: tuple[str, ...] = LENS_ORDER,
        ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        standardize: bool | None = None,
        pair_budget_arm: str = "64_pairs",
        is_dense_checkpoint: bool = False,
        predictor_name: str | None = None,
    ) -> None:
        if variant not in METHOD_C_VARIANTS:
            raise ValueError(f"Unsupported Method C variant {variant!r}")
        if b_ranking_mode not in {"pooled", "fixed_quota"}:
            raise ValueError(f"Unsupported b_ranking_mode {b_ranking_mode!r}")
        self._variant = variant
        self._b_ranking_mode = b_ranking_mode
        self._lenses = tuple(lenses)
        self._ridge_grid = tuple(float(v) for v in ridge_grid)
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._standardize = (
            variant in {"c_component_interactions", "c_quadratic"}
            if standardize is None
            else bool(standardize)
        )
        self._pair_budget_arm = str(pair_budget_arm)
        self._is_dense_checkpoint = bool(is_dense_checkpoint)
        self._name = predictor_name or f"method_{variant}"

        self._fit_result: RidgeCVFitResult | None = None
        self._c_report: MethodCComparisonReport | None = None
        self._method_a: MethodAPredictor | None = None
        self._method_b: MethodBPredictor | None = None
        self._ensemble_weight_a: float | None = None
        self._ensemble_oof_predictions: np.ndarray | None = None
        self._ensemble_cv_mae: float | None = None
        self._cost_record: CalibrationCostRecord | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER1_CLEAN_LOCAL

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def is_ensemble(self) -> bool:
        return self._variant in {"ensemble_equal", "ensemble_val_weighted"}

    @property
    def ensemble_weight_a(self) -> float | None:
        return self._ensemble_weight_a

    @property
    def comparison_report(self) -> MethodCComparisonReport | None:
        return self._c_report

    @property
    def fit_result(self) -> RidgeCVFitResult | None:
        return self._fit_result

    @property
    def cost_record(self) -> CalibrationCostRecord | None:
        return self._cost_record

    @property
    def best_cv_mae(self) -> float:
        if self.is_ensemble:
            if self._ensemble_cv_mae is None:
                raise RuntimeError(f"{self.name} has not been fitted yet")
            return float(self._ensemble_cv_mae)
        if self._fit_result is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return float(self._fit_result.best_cv_mae)

    def _fit_ensemble(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        resolved_groups: tuple[str, ...],
        t0: float,
    ) -> dict[str, Any]:
        y_vec = np.asarray(targets, dtype=np.float64).ravel()
        weight_grid = np.linspace(0.0, 1.0, 101)
        outer_folds = make_grouped_folds(
            resolved_groups, n_splits=self._n_splits, seed=int(self._fitting_seeds[0])
        )
        nested_oof = np.zeros_like(y_vec)
        nested_weights: list[float] = []

        # Strictly leak-free nested grouped CV: refit base A and B exclusively inside each
        # outer-training split and tune the blend weight only on inner OOF predictions.
        for fold_idx, (tr_idx, va_idx) in enumerate(outer_folds):
            tr_df = feature_table.iloc[tr_idx].reset_index(drop=True)
            va_df = feature_table.iloc[va_idx].reset_index(drop=True)
            tr_specs = [specs[i] for i in tr_idx.tolist()]
            va_specs = [specs[i] for i in va_idx.tolist()]
            tr_groups = [resolved_groups[i] for i in tr_idx.tolist()]
            tr_y = y_vec[tr_idx]
            inner_splits = min(self._n_splits, max(2, len(set(tr_groups))))
            inner_seed = (int(self._fitting_seeds[0]) + 100 + fold_idx,)

            inner_a = MethodAPredictor(
                variant="a12",
                lenses=self._lenses,
                ridge_grid=self._ridge_grid,
                n_splits=inner_splits,
                fitting_seeds=inner_seed,
                pair_budget_arm=self._pair_budget_arm,
            )
            inner_b = MethodBPredictor(
                variant="b12_signed",
                ranking_mode=self._b_ranking_mode,
                lenses=self._lenses,
                ridge_grid=self._ridge_grid,
                n_splits=inner_splits,
                fitting_seeds=inner_seed,
                pair_budget_arm=self._pair_budget_arm,
            )
            inner_a.fit(tr_df, tr_y, tr_specs, firewall, group_ids=tr_groups)
            inner_b.fit(tr_df, tr_y, tr_specs, firewall, group_ids=tr_groups)

            if self._variant == "ensemble_equal":
                best_w_fold = 0.5
            else:
                in_oof_a = inner_a.fit_result.oof_predictions
                in_oof_b = inner_b.fit_result.oof_predictions
                best_w_fold = 0.5
                best_mae_fold = float("inf")
                for w in weight_grid:
                    blend_in = w * in_oof_a + (1.0 - w) * in_oof_b
                    m = group_weighted_mae(tr_y, blend_in, tr_groups)
                    if m < best_mae_fold - 1e-12 or (
                        abs(m - best_mae_fold) <= 1e-12 and abs(w - 0.5) < abs(best_w_fold - 0.5)
                    ):
                        best_mae_fold = m
                        best_w_fold = float(w)
            nested_weights.append(best_w_fold)
            va_pred_a = inner_a.predict(va_df, va_specs, firewall)
            va_pred_b = inner_b.predict(va_df, va_specs, firewall)
            nested_oof[va_idx] = best_w_fold * va_pred_a + (1.0 - best_w_fold) * va_pred_b

        oof_ens = nested_oof
        ens_cv_mae = group_weighted_mae(y_vec, nested_oof, resolved_groups)

        # Final deployed base models and blend weight fitted on all discovery groups.
        method_a = MethodAPredictor(
            variant="a12",
            lenses=self._lenses,
            ridge_grid=self._ridge_grid,
            n_splits=self._n_splits,
            fitting_seeds=self._fitting_seeds,
            pair_budget_arm=self._pair_budget_arm,
        )
        method_b = MethodBPredictor(
            variant="b12_signed",
            ranking_mode=self._b_ranking_mode,
            lenses=self._lenses,
            ridge_grid=self._ridge_grid,
            n_splits=self._n_splits,
            fitting_seeds=self._fitting_seeds,
            pair_budget_arm=self._pair_budget_arm,
        )
        sum_a = method_a.fit(feature_table, y_vec, specs, firewall, group_ids=resolved_groups)
        sum_b = method_b.fit(feature_table, y_vec, specs, firewall, group_ids=resolved_groups)
        if self._variant == "ensemble_equal":
            w_a = 0.5
        else:
            oof_a_full = method_a.fit_result.oof_predictions
            oof_b_full = method_b.fit_result.oof_predictions
            best_w = 0.5
            best_mae = float("inf")
            for w in weight_grid:
                blend = w * oof_a_full + (1.0 - w) * oof_b_full
                m = group_weighted_mae(y_vec, blend, resolved_groups)
                if m < best_mae - 1e-12 or (
                    abs(m - best_mae) <= 1e-12 and abs(w - 0.5) < abs(best_w - 0.5)
                ):
                    best_mae = m
                    best_w = float(w)
            w_a = best_w

        # Also record the underlying 24-vs-21 design rank report for full comparability.
        x_a12, _ = extract_method_a_design(feature_table, specs, variant="a12", lenses=self._lenses)
        x_b12, _ = extract_method_b_design(
            feature_table,
            variant="b12_signed",
            ranking_mode=self._b_ranking_mode,
            lenses=self._lenses,
        )
        c_report = build_method_c_24_and_21(x_a12, x_b12, lenses=self._lenses)

        self._method_a = method_a
        self._method_b = method_b
        self._ensemble_weight_a = float(w_a)
        self._ensemble_oof_predictions = oof_ens
        self._ensemble_cv_mae = float(ens_cv_mae)
        self._c_report = c_report

        elapsed = time.perf_counter() - t0
        distinct_pairs = (
            int(feature_table["pair_id"].nunique())
            if "pair_id" in feature_table.columns
            else len({(s.donor_id, s.recipient_id) for s in specs})
        )
        comb_dof = (
            float(w_a) * method_a.fit_result.effective_dof
            + (1.0 - float(w_a)) * method_b.fit_result.effective_dof
            + (1.0 if self._variant == "ensemble_val_weighted" else 0.0)
        )
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=distinct_pairs,
            distinct_connected_groups=method_a.fit_result.n_groups,
            unique_edited_labels=len(specs),
            fitting_seeds=len(self._fitting_seeds),
            clean_passes_charged=2 * distinct_pairs,
            edited_passes_charged=len(specs),
            derivative_passes_charged=0,
            nominal_parameters=(
                len(method_a.fit_result.active_columns)
                + len(method_b.fit_result.active_columns)
                + (1 if self._variant == "ensemble_val_weighted" else 0)
            ),
            active_parameters=(
                len(method_a.fit_result.active_columns) + len(method_b.fit_result.active_columns)
            ),
            design_rank=c_report.rank_21.numerical_rank,
            effective_dof=comb_dof,
            fit_wall_seconds=elapsed,
            metadata={
                "variant": self._variant,
                "weight_a": float(w_a),
                "weight_b": float(1.0 - w_a),
                "nested_fold_weights_a": nested_weights,
            },
        )
        return {
            "predictor_name": self.name,
            "variant": self._variant,
            "access_tier": self.access_tier.value,
            "weight_a": float(w_a),
            "weight_b": float(1.0 - w_a),
            "nested_fold_weights_a": nested_weights,
            "best_cv_mae": float(ens_cv_mae),
            "effective_dof": float(comb_dof),
            "design_rank_24": c_report.rank_24.numerical_rank,
            "design_rank_21": c_report.rank_21.numerical_rank,
            "effective_rank_svd_21": c_report.rank_21.effective_rank_svd,
            "exact_reconstruction_passed": c_report.exact_reconstruction_passed,
            "max_write_residual_by_lens": c_report.max_write_residual_by_lens,
            "method_a_summary": sum_a,
            "method_b_summary": sum_b,
            "cost_record": self._cost_record.to_dict(),
        }

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Fit Method C strictly on admissible discovery edits under Tier 1 firewall."""
        if self._is_dense_checkpoint:
            raise RuntimeError(
                f"{self.name} is structurally unavailable on dense checkpoints (§10): "
                "router-specific combined features require a sparse MoE checkpoint."
            )
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        resolved_groups = extract_group_ids(feature_table, specs, group_ids=group_ids)

        if self.is_ensemble:
            return self._fit_ensemble(feature_table, targets, specs, firewall, resolved_groups, t0)

        x_mat, col_names, c_report = build_method_c_variant_design(
            feature_table,
            specs,
            variant=self._variant,
            b_ranking_mode=self._b_ranking_mode,
            lenses=self._lenses,
        )
        fit_res = fit_grouped_cv_ridge(
            x_mat,
            targets,
            col_names,
            resolved_groups,
            ridge_grid=self._ridge_grid,
            n_splits=self._n_splits,
            fitting_seeds=self._fitting_seeds,
            fit_intercept=False,
            standardize=self._standardize,
        )
        elapsed = time.perf_counter() - t0
        self._fit_result = fit_res
        self._c_report = c_report

        distinct_pairs = (
            int(feature_table["pair_id"].nunique())
            if "pair_id" in feature_table.columns
            else len({(s.donor_id, s.recipient_id) for s in specs})
        )
        self._cost_record = CalibrationCostRecord(
            predictor_name=self.name,
            access_tier=self.access_tier,
            pair_budget_arm=self._pair_budget_arm,
            distinct_pairs=distinct_pairs,
            distinct_connected_groups=fit_res.n_groups,
            unique_edited_labels=len(specs),
            fitting_seeds=len(self._fitting_seeds),
            clean_passes_charged=2 * distinct_pairs,
            edited_passes_charged=len(specs),
            derivative_passes_charged=0,
            nominal_parameters=len(col_names),
            active_parameters=len(fit_res.active_columns),
            design_rank=fit_res.design_rank_report.numerical_rank,
            effective_dof=fit_res.effective_dof,
            fit_wall_seconds=elapsed,
            metadata={
                "variant": self._variant,
                "b_ranking_mode": self._b_ranking_mode,
                "rank_24": c_report.rank_24.numerical_rank,
                "rank_21": c_report.rank_21.numerical_rank,
                "exact_reconstruction_passed": c_report.exact_reconstruction_passed,
            },
        )
        summary = fit_res.summary_dict()
        summary["predictor_name"] = self.name
        summary["variant"] = self._variant
        summary["access_tier"] = self.access_tier.value
        summary["rank_24"] = c_report.rank_24.numerical_rank
        summary["rank_21"] = c_report.rank_21.numerical_rank
        summary["effective_rank_svd_24"] = c_report.rank_24.effective_rank_svd
        summary["effective_rank_svd_21"] = c_report.rank_21.effective_rank_svd
        summary["max_write_residual_by_lens"] = c_report.max_write_residual_by_lens
        summary["exact_reconstruction_passed"] = c_report.exact_reconstruction_passed
        summary["cost_record"] = self._cost_record.to_dict()
        return summary

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        """Predict signed margin changes from clean Tier 1 features only."""
        if self._is_dense_checkpoint:
            raise RuntimeError(f"{self.name} is structurally unavailable on dense checkpoints")
        t0 = time.perf_counter()
        self.validate_predict_inputs(feature_table, specs, firewall)
        if self.is_ensemble:
            if self._method_a is None or self._method_b is None or self._ensemble_weight_a is None:
                raise RuntimeError(f"{self.name} has not been fitted yet")
            pa = self._method_a.predict(feature_table, specs, firewall)
            pb = self._method_b.predict(feature_table, specs, firewall)
            preds = self._ensemble_weight_a * pa + (1.0 - self._ensemble_weight_a) * pb
        else:
            if self._fit_result is None:
                raise RuntimeError(f"{self.name} has not been fitted yet")
            x_mat, col_names, _ = build_method_c_variant_design(
                feature_table,
                specs,
                variant=self._variant,
                b_ranking_mode=self._b_ranking_mode,
                lenses=self._lenses,
            )
            preds = self._fit_result.predict_matrix(x_mat, col_names)
        elapsed = time.perf_counter() - t0
        if self._cost_record is not None:
            self._cost_record = CalibrationCostRecord(
                **{
                    **self._cost_record.__dict__,
                    "predict_wall_seconds": self._cost_record.predict_wall_seconds + elapsed,
                }
            )
        return preds


def compute_oof_incremental_value(
    feature_table: pd.DataFrame,
    targets: np.ndarray,
    specs: Sequence[CanonicalInterventionSpec],
    firewall: EmbargoFirewall,
    *,
    b_ranking_mode: str = "pooled",
    group_ids: Sequence[str] | None = None,
    lenses: tuple[str, ...] = LENS_ORDER,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    n_splits: int = 5,
    fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
) -> dict[str, Any]:
    """§10 sensitivity: grouped OOF estimate of what B adds to A's residuals (and vice versa)."""
    firewall.assert_admissible(
        columns=feature_table.columns,
        specs=specs,
        access_tier=AccessTier.TIER1_CLEAN_LOCAL,
        purpose=InspectionPurpose.TRAINING_MATRIX,
    )
    y_vec = np.asarray(targets, dtype=np.float64).ravel()
    resolved_groups = extract_group_ids(feature_table, specs, group_ids=group_ids)

    x_a, cols_a = extract_method_a_design(feature_table, specs, variant="a12", lenses=lenses)
    x_b, cols_b = extract_method_b_design(
        feature_table, variant="b12_signed", ranking_mode=b_ranking_mode, lenses=lenses
    )

    # Strictly leak-free nested grouped CV: each outer fold fits base model AND residual model
    # exclusively on outer-training groups before scoring untouched outer-validation groups.
    outer_folds = make_grouped_folds(resolved_groups, n_splits=n_splits, seed=int(fitting_seeds[0]))
    oof_a = np.zeros_like(y_vec)
    oof_b = np.zeros_like(y_vec)
    oof_a_plus_b = np.zeros_like(y_vec)
    oof_b_plus_a = np.zeros_like(y_vec)
    b_res_dofs: list[float] = []
    a_res_dofs: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(outer_folds):
        tr_groups = [resolved_groups[i] for i in tr_idx.tolist()]
        tr_y = y_vec[tr_idx]
        inner_splits = min(n_splits, max(2, len(set(tr_groups))))
        inner_seed = (int(fitting_seeds[0]) + 200 + fold_idx,)

        fit_a_tr = fit_grouped_cv_ridge(
            x_a[tr_idx],
            tr_y,
            cols_a,
            tr_groups,
            ridge_grid=ridge_grid,
            n_splits=inner_splits,
            fitting_seeds=inner_seed,
            fit_intercept=False,
        )
        res_a_tr = tr_y - fit_a_tr.oof_predictions
        fit_b_res_tr = fit_grouped_cv_ridge(
            x_b[tr_idx],
            res_a_tr,
            cols_b,
            tr_groups,
            ridge_grid=ridge_grid,
            n_splits=inner_splits,
            fitting_seeds=inner_seed,
            fit_intercept=False,
        )
        va_a = fit_a_tr.predict_matrix(x_a[va_idx], cols_a)
        oof_a[va_idx] = va_a
        oof_a_plus_b[va_idx] = va_a + fit_b_res_tr.predict_matrix(x_b[va_idx], cols_b)
        b_res_dofs.append(float(fit_b_res_tr.effective_dof))

        fit_b_tr = fit_grouped_cv_ridge(
            x_b[tr_idx],
            tr_y,
            cols_b,
            tr_groups,
            ridge_grid=ridge_grid,
            n_splits=inner_splits,
            fitting_seeds=inner_seed,
            fit_intercept=False,
        )
        res_b_tr = tr_y - fit_b_tr.oof_predictions
        fit_a_res_tr = fit_grouped_cv_ridge(
            x_a[tr_idx],
            res_b_tr,
            cols_a,
            tr_groups,
            ridge_grid=ridge_grid,
            n_splits=inner_splits,
            fitting_seeds=inner_seed,
            fit_intercept=False,
        )
        va_b = fit_b_tr.predict_matrix(x_b[va_idx], cols_b)
        oof_b[va_idx] = va_b
        oof_b_plus_a[va_idx] = va_b + fit_a_res_tr.predict_matrix(x_a[va_idx], cols_a)
        a_res_dofs.append(float(fit_a_res_tr.effective_dof))

    mae_a = group_weighted_mae(y_vec, oof_a, resolved_groups)
    mae_b = group_weighted_mae(y_vec, oof_b, resolved_groups)
    mae_a_plus_b = group_weighted_mae(y_vec, oof_a_plus_b, resolved_groups)
    mae_b_plus_a = group_weighted_mae(y_vec, oof_b_plus_a, resolved_groups)
    return {
        "oof_mae_a": float(mae_a),
        "oof_mae_b": float(mae_b),
        "oof_mae_a_plus_b_residual": float(mae_a_plus_b),
        "oof_mae_b_plus_a_residual": float(mae_b_plus_a),
        "incremental_gain_b_over_a_nats": float(mae_a - mae_a_plus_b),
        "incremental_gain_a_over_b_nats": float(mae_b - mae_b_plus_a),
        "b_on_a_residual_dof": float(np.mean(b_res_dofs)),
        "a_on_b_residual_dof": float(np.mean(a_res_dofs)),
        "nested_outer_folds": len(outer_folds),
    }
