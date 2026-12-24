"""Method A: Router and expert intervention prediction (§10, §10.2).

Implements:
  - 12-feature zero-intercept ridge (aG, bE, cS, abGE across J, R, J++),
  - 39-coefficient nested comparator (12 linear + 27 cross-lens pair products G-E, G-S, E-S),
  - Automatic zero-support column pruning (dropping abc and pair-only columns in singles-only arms),
  - Strict EmbargoFirewall enforcement (Tier 1 clean local inputs only),
  - Blind conditional increment prediction by differencing clean predictions.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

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
)
from causal_lenses.predictors.design_checks import (
    LENS_ORDER,
    build_method_a_12_features,
    build_method_a_39_features,
)

METHOD_A_12_COLUMNS: tuple[str, ...] = tuple(
    f"A:{lens}:{comp}" for lens in LENS_ORDER for comp in ("aG", "bE", "cS", "abGE")
)


def extract_method_a_design(
    feature_table: pd.DataFrame,
    specs: Sequence[CanonicalInterventionSpec],
    *,
    variant: str = "a12",
    lenses: tuple[str, ...] = LENS_ORDER,
    include_unsupported_abc: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build Method A 12-col or 39-col design matrix from clean-run feature_table.

    Accepts either:
      1. Unmasked component projections 'proj_{lens}_{G|E|S|GE}' (or '{lens}_{G|E|S|GE}')
         together with cell bits (from 'cell_bits', 'bit_a/b/c', or specs), or
      2. Pre-masked Method A columns 'A:{lens}:{aG|bE|cS|abGE}'.
    """
    if variant not in {"a12", "a39"}:
        raise ValueError(f"Unsupported Method A variant {variant!r}; expected 'a12' or 'a39'")

    expected_a12 = tuple(
        f"A:{lens}:{comp}" for lens in lenses for comp in ("aG", "bE", "cS", "abGE")
    )
    has_unmasked_prefixed = all(
        f"proj_{lens}_{comp}" in feature_table.columns
        for lens in lenses
        for comp in ("G", "E", "S", "GE")
    )
    has_unmasked_short = all(
        f"{lens}_{comp}" in feature_table.columns
        for lens in lenses
        for comp in ("G", "E", "S", "GE")
    )

    if has_unmasked_prefixed or has_unmasked_short:
        prefix = "proj_" if has_unmasked_prefixed else ""
        bits = extract_cell_bits(feature_table, specs)
        projected: dict[str, dict[str, np.ndarray]] = {}
        for lens in lenses:
            projected[lens] = {
                comp: feature_table[f"{prefix}{lens}_{comp}"].to_numpy(dtype=np.float64)
                for comp in ("G", "E", "S", "GE")
            }
        if variant == "a12" and not include_unsupported_abc:
            return build_method_a_12_features(bits, projected, lenses=lenses)
        x39, names39 = build_method_a_39_features(
            bits,
            projected,
            lenses=lenses,
            include_unsupported_abc=include_unsupported_abc,
        )
        if variant == "a12":
            abc_cols = [i for i, n in enumerate(names39) if n.startswith("A_ABC:")]
            keep = list(range(len(expected_a12))) + abc_cols
            return x39[:, keep], tuple(names39[i] for i in keep)
        return x39, names39

    if all(col in feature_table.columns for col in expected_a12):
        x12 = feature_table[list(expected_a12)].to_numpy(dtype=np.float64)
        if variant == "a12" and not include_unsupported_abc:
            return x12, expected_a12
        idx_map = {name: i for i, name in enumerate(expected_a12)}
        cols = [x12]
        names = list(expected_a12)
        if variant == "a39":
            for pair_tag, left_suffix, right_suffix in (
                ("ab_GxE", "aG", "bE"),
                ("ac_GxS", "aG", "cS"),
                ("bc_ExS", "bE", "cS"),
            ):
                for l1 in lenses:
                    for l2 in lenses:
                        v1 = x12[:, idx_map[f"A:{l1}:{left_suffix}"]]
                        v2 = x12[:, idx_map[f"A:{l2}:{right_suffix}"]]
                        cols.append((v1 * v2)[:, None])
                        names.append(f"A39:{pair_tag}:{l1}x{l2}")
        if include_unsupported_abc:
            for l1 in lenses:
                for l2 in lenses:
                    v1 = x12[:, idx_map[f"A:{l1}:abGE"]]
                    v2 = x12[:, idx_map[f"A:{l2}:cS"]]
                    cols.append((v1 * v2)[:, None])
                    names.append(f"A_ABC:abc_GExS:{l1}x{l2}")
        return np.hstack(cols), tuple(names)

    raise KeyError(
        "Method A requires either pre-masked columns 'A:{lens}:{aG,bE,cS,abGE}' "
        "or unmasked projections 'proj_{lens}_{G,E,S,GE}'."
    )


class MethodAPredictor(Predictor):
    """§10 Method A router/expert zero-intercept ridge predictor (12-col or 39-col nested)."""

    def __init__(
        self,
        *,
        variant: str = "a12",
        lenses: tuple[str, ...] = LENS_ORDER,
        ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        standardize: bool | None = None,
        include_unsupported_abc: bool = False,
        pair_budget_arm: str = "64_pairs",
        is_dense_checkpoint: bool = False,
        predictor_name: str | None = None,
    ) -> None:
        if variant not in {"a12", "a39"}:
            raise ValueError(f"variant must be 'a12' or 'a39', got {variant!r}")
        self._variant = variant
        self._lenses = tuple(lenses)
        self._ridge_grid = tuple(float(v) for v in ridge_grid)
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._standardize = (variant == "a39") if standardize is None else bool(standardize)
        self._include_unsupported_abc = bool(include_unsupported_abc)
        self._pair_budget_arm = str(pair_budget_arm)
        self._is_dense_checkpoint = bool(is_dense_checkpoint)
        self._name = predictor_name or f"method_{variant}"
        self._fit_result: RidgeCVFitResult | None = None
        self._full_columns: tuple[str, ...] = ()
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
    def is_fitted(self) -> bool:
        return self._fit_result is not None

    @property
    def fit_result(self) -> RidgeCVFitResult:
        if self._fit_result is None:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return self._fit_result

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
        """Fit Method A strictly on admissible discovery edits under Tier 1 firewall."""
        if self._is_dense_checkpoint:
            raise RuntimeError(
                f"{self.name} is structurally unavailable on dense checkpoints (§10): "
                "router/expert decomposition requires a sparse MoE checkpoint."
            )
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        resolved_groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        x_mat, col_names = extract_method_a_design(
            feature_table,
            specs,
            variant=self._variant,
            lenses=self._lenses,
            include_unsupported_abc=self._include_unsupported_abc,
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
        self._full_columns = col_names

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
            metadata={"variant": self._variant, "lenses": list(self._lenses)},
        )
        summary = fit_res.summary_dict()
        summary["predictor_name"] = self.name
        summary["variant"] = self._variant
        summary["access_tier"] = self.access_tier.value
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
        fit_res = self.fit_result
        t0 = time.perf_counter()
        self.validate_predict_inputs(feature_table, specs, firewall)
        x_mat, col_names = extract_method_a_design(
            feature_table,
            specs,
            variant=self._variant,
            lenses=self._lenses,
            include_unsupported_abc=self._include_unsupported_abc,
        )
        preds = fit_res.predict_matrix(x_mat, col_names)
        elapsed = time.perf_counter() - t0
        if self._cost_record is not None:
            self._cost_record = CalibrationCostRecord(
                **{
                    **self._cost_record.__dict__,
                    "predict_wall_seconds": self._cost_record.predict_wall_seconds + elapsed,
                }
            )
        return preds

    def predict_conditional_increments(
        self,
        cell_tables: Mapping[str, tuple[pd.DataFrame, Sequence[CanonicalInterventionSpec]]],
        firewall: EmbargoFirewall,
    ) -> dict[str, np.ndarray]:
        """Compute D_full, D_G, D_E, D_S by differencing blind clean-run predictions (§10.2)."""
        required = ("111", "011", "101", "110")
        missing = [c for c in required if c not in cell_tables]
        if missing:
            raise KeyError(f"Missing required cell tables for conditional increments: {missing}")
        p111 = self.predict(cell_tables["111"][0], cell_tables["111"][1], firewall)
        p011 = self.predict(cell_tables["011"][0], cell_tables["011"][1], firewall)
        p101 = self.predict(cell_tables["101"][0], cell_tables["101"][1], firewall)
        p110 = self.predict(cell_tables["110"][0], cell_tables["110"][1], firewall)
        return {
            "D_full": p111,
            "D_G": p111 - p011,
            "D_E": p111 - p101,
            "D_S": p111 - p110,
        }
