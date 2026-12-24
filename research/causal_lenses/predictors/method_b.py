"""Method B: Signed neuron intervention prediction and coordinate controls (§9, §10).

Implements:
  - 12-feature signed neuron zero-intercept ridge (pos_top, pos_rem, neg_top, neg_rem x 3 lenses),
  - Both pooled global top-8 AND fixed per-path quota variants (with discovery-CV quota tuning),
  - Expanded variant (cancellation, N_eff, gate openness, lens-share statistics),
  - Unsigned-mass control, matched-random-group control, and 200-rotation coordinate control runner
    preserving exact post-activation total write invariance (a' = Q a, W' = W Q^T).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from causal_lenses.interventions.identity import (
    AccessTier,
    CanonicalInterventionSpec,
    EmbargoFirewall,
)
from causal_lenses.neurons.metrics import compute_signed_distribution_stats
from causal_lenses.predictors.base import Predictor
from causal_lenses.predictors.common import (
    DEFAULT_FITTING_SEEDS,
    DEFAULT_RIDGE_GRID,
    CalibrationCostRecord,
    RidgeCVFitResult,
    extract_group_ids,
    fit_grouped_cv_ridge,
    group_weighted_mae,
    sample_haar_orthogonal,
)
from causal_lenses.predictors.design_checks import (
    LENS_ORDER,
    build_method_b_fixed_quota_features,
    build_method_b_pooled_features,
)

METHOD_B_12_COLUMNS: tuple[str, ...] = tuple(
    f"B:{lens}:{slot}"
    for lens in LENS_ORDER
    for slot in ("pos_top", "pos_rem", "neg_top", "neg_rem")
)

DEFAULT_CANDIDATE_QUOTAS: tuple[tuple[int, int], ...] = (
    (8, 0),
    (7, 1),
    (6, 2),
    (5, 3),
    (4, 4),
)

METHOD_B_VARIANTS: frozenset[str] = frozenset(
    {
        "b12_signed",
        "b_expanded",
        "unsigned_mass",
        "matched_random_group",
        "rotated_coordinates",
    }
)


@dataclass(frozen=True)
class MethodBControlDistribution:
    """Empirical null distribution for Method B matched-random-group or 200-rotation controls."""

    control_family: str
    ranking_mode: str
    n_draws: int
    meets_confirmatory_floor: bool
    native_mae: float
    null_maes: tuple[float, ...]
    null_mean_mae: float
    null_std_mae: float
    null_q05_mae: float
    null_median_mae: float
    null_q95_mae: float
    empirical_one_sided_pvalue: float
    max_write_invariance_err: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_family": self.control_family,
            "ranking_mode": self.ranking_mode,
            "n_draws": int(self.n_draws),
            "meets_confirmatory_floor": bool(self.meets_confirmatory_floor),
            "native_mae": float(self.native_mae),
            "null_maes": [float(x) for x in self.null_maes],
            "null_mean_mae": float(self.null_mean_mae),
            "null_std_mae": float(self.null_std_mae),
            "null_q05_mae": float(self.null_q05_mae),
            "null_median_mae": float(self.null_median_mae),
            "null_q95_mae": float(self.null_q95_mae),
            "empirical_one_sided_pvalue": float(self.empirical_one_sided_pvalue),
            "max_write_invariance_err": float(self.max_write_invariance_err),
            "metadata": dict(self.metadata),
        }


def _vectorized_signed_topk_bins(
    scores: np.ndarray,
    *,
    k: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact extraction of (pos_top, pos_rem, neg_top, neg_rem) along last axis."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_rows, n_neurons), got shape {arr.shape}")
    n_rows, n_neurons = arr.shape
    pos = np.where(arr > 0.0, arr, 0.0)
    neg = np.where(arr < 0.0, arr, 0.0)
    pos_total = np.sum(pos, axis=1)
    neg_total = np.sum(neg, axis=1)

    if k <= 0 or n_neurons == 0:
        zeros = np.zeros(n_rows, dtype=np.float64)
        return zeros, pos_total, zeros, neg_total

    k_eff = min(k, n_neurons)
    if k_eff == n_neurons:
        pos_top = pos_total.copy()
        neg_top = neg_total.copy()
    else:
        pos_part = np.partition(pos, n_neurons - k_eff, axis=1)[:, n_neurons - k_eff :]
        pos_top = np.sum(pos_part, axis=1)
        neg_part = np.partition(neg, k_eff - 1, axis=1)[:, :k_eff]
        neg_top = np.sum(neg_part, axis=1)

    pos_rem = pos_total - pos_top
    neg_rem = neg_total - neg_top
    return pos_top, pos_rem, neg_top, neg_rem


def _vectorized_random_group_bins(
    scores: np.ndarray,
    *,
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Size- and sign-matched random K-unit group summary per row (zero-padded if < K eligible)."""
    arr = np.asarray(scores, dtype=np.float64)
    n_rows = arr.shape[0]
    pos_top = np.zeros(n_rows, dtype=np.float64)
    pos_rem = np.zeros(n_rows, dtype=np.float64)
    neg_top = np.zeros(n_rows, dtype=np.float64)
    neg_rem = np.zeros(n_rows, dtype=np.float64)

    for i in range(n_rows):
        row = arr[i]
        p_vals = row[row > 0.0]
        n_vals = row[row < 0.0]
        if p_vals.size > 0:
            take = min(k, p_vals.size)
            idx = rng.choice(p_vals.size, size=take, replace=False)
            p_sel = float(np.sum(p_vals[idx]))
            pos_top[i] = p_sel
            pos_rem[i] = float(np.sum(p_vals)) - p_sel
        if n_vals.size > 0:
            take = min(k, n_vals.size)
            idx = rng.choice(n_vals.size, size=take, replace=False)
            n_sel = float(np.sum(n_vals[idx]))
            neg_top[i] = n_sel
            neg_rem[i] = float(np.sum(n_vals)) - n_sel
    return pos_top, pos_rem, neg_top, neg_rem


def build_method_b_matrix_from_neuron_scores(
    neuron_scores_by_lens: Mapping[str, np.ndarray],
    path_labels: Sequence[str],
    neuron_ids: Sequence[str],
    *,
    ranking_mode: str = "pooled",
    k: int = 8,
    routed_pos_quota: int = 6,
    shared_pos_quota: int = 2,
    routed_neg_quota: int = 6,
    shared_neg_quota: int = 2,
    lenses: tuple[str, ...] = LENS_ORDER,
    random_group_seed: int | None = None,
    use_exact_scalar_extractor: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Construct Method B 12-column feature matrix directly from per-neuron signed delta scores.

    Args:
        neuron_scores_by_lens: dict mapping each lens name -> array of shape (n_rows, n_neurons).
        path_labels: sequence of 'routed' or 'shared' of length n_neurons.
        neuron_ids: unique neuron IDs of length n_neurons.
        ranking_mode: 'pooled' or 'fixed_quota'.
        random_group_seed: if set, uses size/sign-matched random K-unit groups instead of top-K.
    """
    if ranking_mode not in {"pooled", "fixed_quota"}:
        raise ValueError(f"Unsupported ranking_mode {ranking_mode!r}")
    paths = np.asarray([str(p) for p in path_labels], dtype=object)
    routed_mask = paths == "routed"
    shared_mask = paths == "shared"
    if ranking_mode == "fixed_quota" and not np.all(routed_mask | shared_mask):
        raise ValueError("fixed_quota mode requires all path_labels to be 'routed' or 'shared'")

    rng = np.random.default_rng(random_group_seed) if random_group_seed is not None else None
    if random_group_seed is not None:
        prefix = "B_rand_quota" if ranking_mode == "fixed_quota" else "B_rand"
    else:
        prefix = "B_quota" if ranking_mode == "fixed_quota" else "B"

    cols: list[np.ndarray] = []
    names: list[str] = []
    for lens in lenses:
        mat = np.asarray(neuron_scores_by_lens[lens], dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != len(path_labels):
            raise ValueError(
                f"Expected shape (n_rows, {len(path_labels)}) for lens {lens!r}, got {mat.shape}"
            )
        if random_group_seed is not None:
            assert rng is not None
            if ranking_mode == "fixed_quota":
                r_mat = mat[:, routed_mask]
                s_mat = mat[:, shared_mask]
                rp_t, rp_r, _, _ = _vectorized_random_group_bins(r_mat, k=routed_pos_quota, rng=rng)
                sp_t, sp_r, _, _ = _vectorized_random_group_bins(s_mat, k=shared_pos_quota, rng=rng)
                _, _, rn_t, rn_r = _vectorized_random_group_bins(r_mat, k=routed_neg_quota, rng=rng)
                _, _, sn_t, sn_r = _vectorized_random_group_bins(s_mat, k=shared_neg_quota, rng=rng)
                pt = rp_t + sp_t
                pr = rp_r + sp_r
                nt = rn_t + sn_t
                nr = rn_r + sn_r
            else:
                pt, pr, nt, nr = _vectorized_random_group_bins(mat, k=k, rng=rng)
        elif use_exact_scalar_extractor:
            n_rows = mat.shape[0]
            pt = np.zeros(n_rows, dtype=np.float64)
            pr = np.zeros(n_rows, dtype=np.float64)
            nt = np.zeros(n_rows, dtype=np.float64)
            nr = np.zeros(n_rows, dtype=np.float64)
            for i in range(n_rows):
                if ranking_mode == "pooled":
                    res = build_method_b_pooled_features(mat[i], path_labels, neuron_ids, k=k)
                else:
                    res = build_method_b_fixed_quota_features(
                        mat[i],
                        path_labels,
                        neuron_ids,
                        routed_pos_quota=routed_pos_quota,
                        shared_pos_quota=shared_pos_quota,
                        routed_neg_quota=routed_neg_quota,
                        shared_neg_quota=shared_neg_quota,
                    )
                pt[i], pr[i], nt[i], nr[i] = (
                    res.pos_top_sum,
                    res.pos_rem_sum,
                    res.neg_top_sum,
                    res.neg_rem_sum,
                )
        elif ranking_mode == "pooled":
            pt, pr, nt, nr = _vectorized_signed_topk_bins(mat, k=k)
        else:
            r_mat = mat[:, routed_mask]
            s_mat = mat[:, shared_mask]
            rp_t, rp_r, _, _ = _vectorized_signed_topk_bins(r_mat, k=routed_pos_quota)
            sp_t, sp_r, _, _ = _vectorized_signed_topk_bins(s_mat, k=shared_pos_quota)
            _, _, rn_t, rn_r = _vectorized_signed_topk_bins(r_mat, k=routed_neg_quota)
            _, _, sn_t, sn_r = _vectorized_signed_topk_bins(s_mat, k=shared_neg_quota)
            pt = rp_t + sp_t
            pr = rp_r + sp_r
            nt = rn_t + sn_t
            nr = rn_r + sn_r

        cols.extend([pt, pr, nt, nr])
        names.extend(
            [
                f"{prefix}:{lens}:pos_top",
                f"{prefix}:{lens}:pos_rem",
                f"{prefix}:{lens}:neg_top",
                f"{prefix}:{lens}:neg_rem",
            ]
        )

    return np.column_stack(cols), tuple(names)


def compute_expanded_neuron_columns(
    neuron_scores_by_lens: Mapping[str, np.ndarray],
    *,
    gate_openness: np.ndarray | None = None,
    lens_shares: Mapping[str, np.ndarray] | None = None,
    lenses: tuple[str, ...] = LENS_ORDER,
) -> pd.DataFrame:
    """Compute §9.4/§10 expanded Method B columns (cancellation, N_eff, gate openness, shares)."""
    data: dict[str, np.ndarray] = {}
    n_rows: int | None = None
    for lens in lenses:
        mat = np.asarray(neuron_scores_by_lens[lens], dtype=np.float64)
        n_rows = mat.shape[0]
        canc = np.zeros(n_rows, dtype=np.float64)
        neff = np.zeros(n_rows, dtype=np.float64)
        for i in range(n_rows):
            st = compute_signed_distribution_stats(mat[i])
            canc[i] = 0.0 if st.cancellation is None else float(st.cancellation)
            neff[i] = 0.0 if st.n_eff is None else float(st.n_eff)
        data[f"B_exp:{lens}:cancellation"] = canc
        data[f"B_exp:{lens}:n_eff"] = neff
        if lens_shares is not None and lens in lens_shares:
            data[f"B_exp:{lens}:lens_share"] = np.asarray(lens_shares[lens], dtype=np.float64)
    if gate_openness is not None:
        data["B_exp:gate_openness"] = np.asarray(gate_openness, dtype=np.float64)
    return pd.DataFrame(data)


def extract_method_b_design(
    feature_table: pd.DataFrame,
    *,
    variant: str = "b12_signed",
    ranking_mode: str = "pooled",
    lenses: tuple[str, ...] = LENS_ORDER,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Extract Method B design matrix from clean Tier 1 feature_table columns."""
    if variant not in METHOD_B_VARIANTS:
        raise ValueError(f"Unsupported Method B variant {variant!r}")
    if ranking_mode not in {"pooled", "fixed_quota"}:
        raise ValueError(f"Unsupported ranking_mode {ranking_mode!r}")

    if variant == "rotated_coordinates":
        prefix_candidates = ("B_rot_quota",) if ranking_mode == "fixed_quota" else ("B_rot",)
    elif variant == "matched_random_group":
        prefix_candidates = ("B_rand_quota",) if ranking_mode == "fixed_quota" else ("B_rand",)
    elif ranking_mode == "fixed_quota":
        prefix_candidates = ("B_quota",)
    else:
        prefix_candidates = ("B",)

    selected_prefix: str | None = None
    for cand in prefix_candidates:
        req = [
            f"{cand}:{lens}:{slot}"
            for lens in lenses
            for slot in ("pos_top", "pos_rem", "neg_top", "neg_rem")
        ]
        if all(col in feature_table.columns for col in req):
            selected_prefix = cand
            break

    if selected_prefix is None:
        raise KeyError(
            f"Method B ({variant}, {ranking_mode}) requires columns with prefix in "
            f"{prefix_candidates}: '{{prefix}}:{{lens}}:{{pos_top,pos_rem,neg_top,neg_rem}}'."
        )

    b12_cols = tuple(
        f"{selected_prefix}:{lens}:{slot}"
        for lens in lenses
        for slot in ("pos_top", "pos_rem", "neg_top", "neg_rem")
    )
    b12 = feature_table[list(b12_cols)].to_numpy(dtype=np.float64)

    if variant == "unsigned_mass":
        cols: list[np.ndarray] = []
        names: list[str] = []
        for idx, lens in enumerate(lenses):
            p_tot = b12[:, 4 * idx] + b12[:, 4 * idx + 1]
            n_tot = b12[:, 4 * idx + 2] + b12[:, 4 * idx + 3]
            u_mass = p_tot - n_tot
            h_tot = p_tot + n_tot
            cols.extend([u_mass, h_tot])
            names.extend([f"B_unsigned:{lens}:abs_mass_U", f"B_unsigned:{lens}:signed_total_H"])
        return np.column_stack(cols), tuple(names)

    if variant == "b_expanded":
        extra_cols: list[str] = []
        for lens in lenses:
            for suffix in ("cancellation", "n_eff", "lens_share", "j_share"):
                c_name = f"B_exp:{lens}:{suffix}"
                if c_name in feature_table.columns:
                    extra_cols.append(c_name)
        for global_col in (
            "B_exp:gate_openness",
            "gate_openness",
            "j_share",
            "r_share",
            "jpp_share",
        ):
            if global_col in feature_table.columns and global_col not in extra_cols:
                extra_cols.append(global_col)
        if not extra_cols:
            raise KeyError(
                "Method B expanded variant requires at least one expanded column "
                "(e.g. 'B_exp:{lens}:cancellation', 'B_exp:{lens}:n_eff', 'B_exp:gate_openness')."
            )
        x_extra = feature_table[extra_cols].to_numpy(dtype=np.float64)
        return np.hstack([b12, x_extra]), b12_cols + tuple(extra_cols)

    return b12, b12_cols


class MethodBPredictor(Predictor):
    """§10 Method B signed-neuron zero-intercept ridge predictor (MoE and dense compatible)."""

    def __init__(
        self,
        *,
        variant: str = "b12_signed",
        ranking_mode: str = "pooled",
        lenses: tuple[str, ...] = LENS_ORDER,
        ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
        n_splits: int = 5,
        fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
        standardize: bool | None = None,
        pair_budget_arm: str = "64_pairs",
        quota_spec: tuple[int, int] | None = None,
        predictor_name: str | None = None,
    ) -> None:
        if variant not in METHOD_B_VARIANTS:
            raise ValueError(
                f"Unsupported variant {variant!r}; expected one of {METHOD_B_VARIANTS}"
            )
        if ranking_mode not in {"pooled", "fixed_quota"}:
            raise ValueError(f"Unsupported ranking_mode {ranking_mode!r}")
        self._variant = variant
        self._ranking_mode = ranking_mode
        self._lenses = tuple(lenses)
        self._ridge_grid = tuple(float(v) for v in ridge_grid)
        self._n_splits = int(n_splits)
        self._fitting_seeds = tuple(int(s) for s in fitting_seeds)
        self._standardize = (variant == "b_expanded") if standardize is None else bool(standardize)
        self._pair_budget_arm = str(pair_budget_arm)
        self._quota_spec = quota_spec
        if predictor_name is not None:
            self._name = predictor_name
        elif variant == "b12_signed":
            self._name = f"method_b_{ranking_mode}"
        else:
            self._name = f"method_b_{variant}_{ranking_mode}"
        self._fit_result: RidgeCVFitResult | None = None
        self._full_columns: tuple[str, ...] = ()
        self._cost_record: CalibrationCostRecord | None = None
        self._tuned_quota: tuple[int, int] | None = quota_spec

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
    def ranking_mode(self) -> str:
        return self._ranking_mode

    @property
    def tuned_quota(self) -> tuple[int, int] | None:
        return self._tuned_quota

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
        """Fit Method B strictly on admissible discovery edits under Tier 1 firewall."""
        t0 = time.perf_counter()
        self.validate_fit_inputs(feature_table, specs, firewall)
        resolved_groups = extract_group_ids(feature_table, specs, group_ids=group_ids)
        x_mat, col_names = extract_method_b_design(
            feature_table,
            variant=self._variant,
            ranking_mode=self._ranking_mode,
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
            metadata={
                "variant": self._variant,
                "ranking_mode": self._ranking_mode,
                "quota_spec": list(self._tuned_quota) if self._tuned_quota is not None else None,
            },
        )
        summary = fit_res.summary_dict()
        summary["predictor_name"] = self.name
        summary["variant"] = self._variant
        summary["ranking_mode"] = self._ranking_mode
        summary["access_tier"] = self.access_tier.value
        summary["cost_record"] = self._cost_record.to_dict()
        return summary

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        """Predict signed margin changes from clean Tier 1 neuron features only."""
        fit_res = self.fit_result
        t0 = time.perf_counter()
        self.validate_predict_inputs(feature_table, specs, firewall)
        x_mat, col_names = extract_method_b_design(
            feature_table,
            variant=self._variant,
            ranking_mode=self._ranking_mode,
            lenses=self._lenses,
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


def tune_fixed_quota_on_discovery(
    train_neuron_scores: Mapping[str, np.ndarray],
    train_targets: np.ndarray,
    train_group_ids: Sequence[str],
    path_labels: Sequence[str],
    neuron_ids: Sequence[str],
    *,
    candidate_quotas: Sequence[tuple[int, int]] = DEFAULT_CANDIDATE_QUOTAS,
    lenses: tuple[str, ...] = LENS_ORDER,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    n_splits: int = 5,
    fitting_seeds: Sequence[int] = DEFAULT_FITTING_SEEDS,
) -> tuple[tuple[int, int], dict[str, float]]:
    """Select fixed per-path (routed, shared) quota summing to 8 strictly inside discovery CV."""
    mae_by_quota: dict[str, float] = {}
    best_quota = candidate_quotas[0]
    best_mae = float("inf")
    for r_q, s_q in candidate_quotas:
        x_q, cols_q = build_method_b_matrix_from_neuron_scores(
            train_neuron_scores,
            path_labels,
            neuron_ids,
            ranking_mode="fixed_quota",
            k=r_q + s_q,
            routed_pos_quota=r_q,
            shared_pos_quota=s_q,
            routed_neg_quota=r_q,
            shared_neg_quota=s_q,
            lenses=lenses,
        )
        res = fit_grouped_cv_ridge(
            x_q,
            train_targets,
            cols_q,
            train_group_ids,
            ridge_grid=ridge_grid,
            n_splits=n_splits,
            fitting_seeds=fitting_seeds,
            fit_intercept=False,
        )
        key = f"routed{r_q}_shared{s_q}"
        mae_by_quota[key] = float(res.best_cv_mae)
        if res.best_cv_mae < best_mae - 1e-12:
            best_mae = float(res.best_cv_mae)
            best_quota = (int(r_q), int(s_q))
    return best_quota, mae_by_quota


def run_method_b_rotation_controls(
    *,
    train_delta_activations: Mapping[str, np.ndarray],
    eval_delta_activations: Mapping[str, np.ndarray],
    projected_down_by_lens: Mapping[str, Mapping[str, np.ndarray]],
    block_path_labels: Mapping[str, str],
    train_targets: np.ndarray,
    eval_targets: np.ndarray,
    train_group_ids: Sequence[str],
    eval_group_ids: Sequence[str],
    n_rotations: int = 200,
    ranking_mode: str = "pooled",
    k: int = 8,
    quota: tuple[int, int] = (6, 2),
    lenses: tuple[str, ...] = LENS_ORDER,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    n_splits: int = 5,
    fitting_seeds: Sequence[int] = (0,),
    seed: int = 2027,
) -> MethodBControlDistribution:
    """Run §9.7 / §10 independent per-expert Haar orthogonal rotation control distribution.

    Each block (expert or shared path) b has post-activation delta b_act of shape (n, d_b)
    and lens-projected down-projection vector v_{l, b} = (u^T A_l W_{down, b}) of shape (d_b,).
    Under an independent orthogonal matrix Q_b in O(d_b):
        b_act' = b_act @ Q_b^T,    v'_{l, b} = Q_b @ v_{l, b}
    so the per-neuron signed scores are s'_i = b_act'_i * v'_{l,b,i}, while the sum
    sum_i s'_i == b_act' . v' == b_act . v == sum_i s_i is preserved identically (zero write error).
    """
    if n_rotations <= 0:
        raise ValueError(f"n_rotations must be positive, got {n_rotations}")
    block_names = sorted(block_path_labels.keys())
    if not block_names:
        raise ValueError("block_path_labels must be non-empty")

    path_labels: list[str] = []
    neuron_ids: list[str] = []
    for blk in block_names:
        d_b = int(np.asarray(train_delta_activations[blk]).shape[1])
        p_lbl = str(block_path_labels[blk])
        for j in range(d_b):
            path_labels.append(p_lbl)
            neuron_ids.append(f"{blk}::n{j}")

    def _scores_from_blocks(
        acts: Mapping[str, np.ndarray],
        proj_vecs: Mapping[str, Mapping[str, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for lens in lenses:
            chunks = [
                np.asarray(acts[blk], dtype=np.float64)
                * np.asarray(proj_vecs[lens][blk], dtype=np.float64)[None, :]
                for blk in block_names
            ]
            out[lens] = np.hstack(chunks)
        return out

    def _fit_and_eval(
        tr_scores: Mapping[str, np.ndarray],
        ev_scores: Mapping[str, np.ndarray],
    ) -> float:
        x_tr, cols = build_method_b_matrix_from_neuron_scores(
            tr_scores,
            path_labels,
            neuron_ids,
            ranking_mode=ranking_mode,
            k=k,
            routed_pos_quota=quota[0],
            shared_pos_quota=quota[1],
            routed_neg_quota=quota[0],
            shared_neg_quota=quota[1],
            lenses=lenses,
        )
        x_ev, _ = build_method_b_matrix_from_neuron_scores(
            ev_scores,
            path_labels,
            neuron_ids,
            ranking_mode=ranking_mode,
            k=k,
            routed_pos_quota=quota[0],
            shared_pos_quota=quota[1],
            routed_neg_quota=quota[0],
            shared_neg_quota=quota[1],
            lenses=lenses,
        )
        fit_res = fit_grouped_cv_ridge(
            x_tr,
            train_targets,
            cols,
            train_group_ids,
            ridge_grid=ridge_grid,
            n_splits=n_splits,
            fitting_seeds=fitting_seeds,
            fit_intercept=False,
        )
        preds = fit_res.predict_matrix(x_ev, cols)
        return group_weighted_mae(eval_targets, preds, eval_group_ids)

    native_tr_scores = _scores_from_blocks(train_delta_activations, projected_down_by_lens)
    native_ev_scores = _scores_from_blocks(eval_delta_activations, projected_down_by_lens)
    native_tr_totals = {lens: np.sum(native_tr_scores[lens], axis=1) for lens in lenses}
    native_mae = _fit_and_eval(native_tr_scores, native_ev_scores)

    rng = np.random.default_rng(int(seed))
    null_maes: list[float] = []
    max_write_err = 0.0

    for _ in range(n_rotations):
        q_by_block = {
            blk: sample_haar_orthogonal(int(np.asarray(train_delta_activations[blk]).shape[1]), rng)
            for blk in block_names
        }
        rot_tr_acts = {
            blk: np.asarray(train_delta_activations[blk], dtype=np.float64) @ q_by_block[blk].T
            for blk in block_names
        }
        rot_ev_acts = {
            blk: np.asarray(eval_delta_activations[blk], dtype=np.float64) @ q_by_block[blk].T
            for blk in block_names
        }
        rot_proj: dict[str, dict[str, np.ndarray]] = {
            lens: {
                blk: q_by_block[blk]
                @ np.asarray(projected_down_by_lens[lens][blk], dtype=np.float64)
                for blk in block_names
            }
            for lens in lenses
        }
        rot_tr_scores = _scores_from_blocks(rot_tr_acts, rot_proj)
        rot_ev_scores = _scores_from_blocks(rot_ev_acts, rot_proj)
        for lens in lenses:
            err = float(
                np.max(np.abs(np.sum(rot_tr_scores[lens], axis=1) - native_tr_totals[lens]))
            )
            if err > max_write_err:
                max_write_err = err
        null_maes.append(_fit_and_eval(rot_tr_scores, rot_ev_scores))

    null_arr = np.asarray(null_maes, dtype=np.float64)
    n_at_least_as_good = int(np.sum(null_arr <= native_mae + 1e-15))
    emp_p = float((1 + n_at_least_as_good) / (1 + n_rotations))
    return MethodBControlDistribution(
        control_family="rotated_coordinates",
        ranking_mode=ranking_mode,
        n_draws=n_rotations,
        meets_confirmatory_floor=n_rotations >= 200,
        native_mae=float(native_mae),
        null_maes=tuple(float(v) for v in null_maes),
        null_mean_mae=float(np.mean(null_arr)),
        null_std_mae=float(np.std(null_arr, ddof=1)) if n_rotations > 1 else 0.0,
        null_q05_mae=float(np.quantile(null_arr, 0.05)),
        null_median_mae=float(np.quantile(null_arr, 0.50)),
        null_q95_mae=float(np.quantile(null_arr, 0.95)),
        empirical_one_sided_pvalue=emp_p,
        max_write_invariance_err=float(max_write_err),
        metadata={"blocks": block_names, "k": k, "quota": list(quota), "seed": seed},
    )


def run_method_b_random_group_controls(
    *,
    train_neuron_scores: Mapping[str, np.ndarray],
    eval_neuron_scores: Mapping[str, np.ndarray],
    path_labels: Sequence[str],
    neuron_ids: Sequence[str],
    train_targets: np.ndarray,
    eval_targets: np.ndarray,
    train_group_ids: Sequence[str],
    eval_group_ids: Sequence[str],
    n_draws: int = 200,
    ranking_mode: str = "pooled",
    k: int = 8,
    quota: tuple[int, int] = (6, 2),
    lenses: tuple[str, ...] = LENS_ORDER,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    n_splits: int = 5,
    fitting_seeds: Sequence[int] = (0,),
    seed: int = 3027,
) -> MethodBControlDistribution:
    """Run §10 size- and sign-matched random neuron group control distribution."""
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws}")

    x_tr_nat, cols_nat = build_method_b_matrix_from_neuron_scores(
        train_neuron_scores,
        path_labels,
        neuron_ids,
        ranking_mode=ranking_mode,
        k=k,
        routed_pos_quota=quota[0],
        shared_pos_quota=quota[1],
        routed_neg_quota=quota[0],
        shared_neg_quota=quota[1],
        lenses=lenses,
    )
    x_ev_nat, _ = build_method_b_matrix_from_neuron_scores(
        eval_neuron_scores,
        path_labels,
        neuron_ids,
        ranking_mode=ranking_mode,
        k=k,
        routed_pos_quota=quota[0],
        shared_pos_quota=quota[1],
        routed_neg_quota=quota[0],
        shared_neg_quota=quota[1],
        lenses=lenses,
    )
    nat_fit = fit_grouped_cv_ridge(
        x_tr_nat,
        train_targets,
        cols_nat,
        train_group_ids,
        ridge_grid=ridge_grid,
        n_splits=n_splits,
        fitting_seeds=fitting_seeds,
        fit_intercept=False,
    )
    native_mae = group_weighted_mae(
        eval_targets, nat_fit.predict_matrix(x_ev_nat, cols_nat), eval_group_ids
    )

    null_maes: list[float] = []
    for draw_idx in range(n_draws):
        x_tr_r, cols_r = build_method_b_matrix_from_neuron_scores(
            train_neuron_scores,
            path_labels,
            neuron_ids,
            ranking_mode=ranking_mode,
            k=k,
            routed_pos_quota=quota[0],
            shared_pos_quota=quota[1],
            routed_neg_quota=quota[0],
            shared_neg_quota=quota[1],
            lenses=lenses,
            random_group_seed=int(seed) + 2 * draw_idx,
        )
        x_ev_r, _ = build_method_b_matrix_from_neuron_scores(
            eval_neuron_scores,
            path_labels,
            neuron_ids,
            ranking_mode=ranking_mode,
            k=k,
            routed_pos_quota=quota[0],
            shared_pos_quota=quota[1],
            routed_neg_quota=quota[0],
            shared_neg_quota=quota[1],
            lenses=lenses,
            random_group_seed=int(seed) + 2 * draw_idx + 1,
        )
        fit_r = fit_grouped_cv_ridge(
            x_tr_r,
            train_targets,
            cols_r,
            train_group_ids,
            ridge_grid=ridge_grid,
            n_splits=n_splits,
            fitting_seeds=fitting_seeds,
            fit_intercept=False,
        )
        preds_r = fit_r.predict_matrix(x_ev_r, cols_r)
        null_maes.append(group_weighted_mae(eval_targets, preds_r, eval_group_ids))

    null_arr = np.asarray(null_maes, dtype=np.float64)
    n_at_least_as_good = int(np.sum(null_arr <= native_mae + 1e-15))
    emp_p = float((1 + n_at_least_as_good) / (1 + n_draws))
    return MethodBControlDistribution(
        control_family="matched_random_group",
        ranking_mode=ranking_mode,
        n_draws=n_draws,
        meets_confirmatory_floor=n_draws >= 200,
        native_mae=float(native_mae),
        null_maes=tuple(float(v) for v in null_maes),
        null_mean_mae=float(np.mean(null_arr)),
        null_std_mae=float(np.std(null_arr, ddof=1)) if n_draws > 1 else 0.0,
        null_q05_mae=float(np.quantile(null_arr, 0.05)),
        null_median_mae=float(np.quantile(null_arr, 0.50)),
        null_q95_mae=float(np.quantile(null_arr, 0.95)),
        empirical_one_sided_pvalue=emp_p,
        max_write_invariance_err=0.0,
        metadata={"k": k, "quota": list(quota), "seed": seed},
    )
