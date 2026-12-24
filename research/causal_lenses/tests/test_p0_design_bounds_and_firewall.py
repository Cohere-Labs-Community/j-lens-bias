"""P0 Predictor Design Checks, Method B Quotas, Conservative Bounds, & Poisoned Canary."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from causal_lenses.experts.hybrids import (
    ALL_CELL_BITS,
    DISCOVERY_TRAIN_CELL_BITS,
    SINGLES_ONLY_CELL_BITS,
)
from causal_lenses.interventions.identity import (
    AccessTier,
    CanonicalInterventionSpec,
    EmbargoFirewall,
    ForbiddenFeatureError,
    InspectionPurpose,
    SealedTargetLeakageError,
    recombine_complementary_edits,
)
from causal_lenses.predictors.base import Predictor
from causal_lenses.predictors.design_checks import (
    LENS_ORDER,
    build_method_a_12_features,
    build_method_a_39_features,
    build_method_b_fixed_quota_features,
    build_method_b_pooled_features,
    build_method_c_24_and_21,
    detect_and_drop_zero_support_columns,
    interaction_mae_lower_bound,
    log_boundary_crossings,
    reproduce_top_k_third_difference_confound,
    signed_third_difference,
)


def _ridge_effective_df(x: np.ndarray, lam: float) -> float:
    s = np.linalg.svd(x, compute_uv=False)
    return float(np.sum((s * s) / (s * s + lam)))


def _match_ridge_lambda_for_df(x: np.ndarray, target_df: float) -> float:
    return float(brentq(lambda lam: _ridge_effective_df(x, lam) - target_df, 1e-12, 1e12))


def test_p0_zero_support_guard_and_method_a_12_and_39_exact_zero_tau() -> None:
    """Reject abc on singles+doubles & pair cols on singles-only; prove A-12 & A-39 tau_hat == 0."""
    rng = np.random.default_rng(1201)
    n_pairs = 20

    # 1. Zero-support checks on singles+doubles (6 cells) and singles-only (3 cells)
    sp_cells = [(int(c[0]), int(c[1]), int(c[2])) for c in DISCOVERY_TRAIN_CELL_BITS] * n_pairs
    proj_sp = {
        lens: {c: np.repeat(rng.normal(size=n_pairs), 6) for c in ("G", "E", "S", "GE")}
        for lens in LENS_ORDER
    }
    x_sp_full, cols_sp_full = build_method_a_39_features(
        sp_cells, proj_sp, include_unsupported_abc=True
    )
    zs_sp = detect_and_drop_zero_support_columns(x_sp_full, cols_sp_full)
    assert len(zs_sp.dropped_columns) == 9
    assert all("abc_" in c for c in zs_sp.dropped_columns)
    assert len(zs_sp.kept_columns) == 39

    s_cells = [(int(c[0]), int(c[1]), int(c[2])) for c in SINGLES_ONLY_CELL_BITS] * n_pairs
    proj_s = {
        lens: {c: np.repeat(rng.normal(size=n_pairs), 3) for c in ("G", "E", "S", "GE")}
        for lens in LENS_ORDER
    }
    x_s_full, cols_s_full = build_method_a_39_features(
        s_cells, proj_s, include_unsupported_abc=True
    )
    zs_s = detect_and_drop_zero_support_columns(x_s_full, cols_s_full)
    # 3 abGE + 27 pair products + 9 abc = 39 dropped; only 9 single-path cols kept
    assert len(zs_s.dropped_columns) == 39
    assert len(zs_s.kept_columns) == 9

    # 2. Both Method A 12-col AND Method A 39-col yield exact tau_hat == 0 on every fixed pair!
    y_train = rng.normal(size=len(sp_cells))
    x_a12_tr, _ = build_method_a_12_features(sp_cells, proj_sp)
    x_a39_tr, _ = build_method_a_39_features(sp_cells, proj_sp, include_unsupported_abc=False)
    beta_12 = np.linalg.lstsq(x_a12_tr, y_train, rcond=None)[0]
    beta_39 = np.linalg.lstsq(x_a39_tr, y_train, rcond=None)[0]

    for p_idx in range(n_pairs):
        all_bits = [(int(c[0]), int(c[1]), int(c[2])) for c in ALL_CELL_BITS]
        proj_one = {
            lens: {c: np.full(8, proj_sp[lens][c][p_idx * 6]) for c in ("G", "E", "S", "GE")}
            for lens in LENS_ORDER
        }
        x12_all, _ = build_method_a_12_features(all_bits, proj_one)
        x39_all, _ = build_method_a_39_features(all_bits, proj_one)
        pred_12 = dict(zip(ALL_CELL_BITS, x12_all @ beta_12, strict=True))
        pred_39 = dict(zip(ALL_CELL_BITS, x39_all @ beta_39, strict=True))
        assert pred_12["000"] == 0.0
        assert pred_39["000"] == 0.0
        assert abs(signed_third_difference(pred_12)) < 1e-12
        assert abs(signed_third_difference(pred_39)) < 1e-12


def test_p0_method_b_pooled_vs_fixed_quota_confound_and_boundary_logging() -> None:
    """Reproduce §10 1-slot tau=0.5 & 8-slot confounds; verify fixed quotas eliminate them."""
    rep = reproduce_top_k_third_difference_confound()
    c1 = rep["case1_1slot"]
    assert abs(c1["tau_total_write"]) < 1e-15
    assert c1["tau_pooled_top1"] == pytest.approx(0.5, abs=1e-15)
    assert abs(c1["tau_fixed_quota_routed1"]) < 1e-15
    assert abs(c1["tau_fixed_quota_shared1"]) < 1e-15
    assert c1["cross_path_crossing_count"] >= 1

    c2 = rep["case2_8slot"]
    assert abs(c2["tau_total_write"]) < 1e-13
    assert abs(c2["tau_pos_total"]) < 1e-13
    assert abs(c2["tau_pooled_top8"]) > 0.25
    assert abs(c2["tau_fixed_quota_6_2"]) < 1e-13
    assert c2["cross_path_crossing_count"] >= 1
    assert c2["boundary_events"] >= 1

    # Explicit rank-8 boundary entry/exit logging + deterministic tie-breaking + zero-padding
    ids = [f"r{i}" for i in range(6)] + [f"s{i}" for i in range(4)]
    paths = ["routed"] * 6 + ["shared"] * 4
    s_110 = np.array([2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.9, 0.8, 0.5, -0.3])
    s_111 = np.array([2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 1.9, 1.7, 0.5, -0.3])
    p_110 = build_method_b_pooled_features(s_110, paths, ids, k=8)
    p_111 = build_method_b_pooled_features(s_111, paths, ids, k=8)
    assert p_110.zero_padded_neg_slots == 7  # Only 1 negative neuron -> 7 zero-padded slots
    crossings = log_boundary_crossings({"110": p_110, "111": p_111}, transitions=[("110", "111")])
    # Raising s0/s1 inside top-8 displaces nothing; raising s2 above r5 displaces r5.
    s_111_disp = np.array([2.0, 1.8, 1.6, 1.4, 1.2, 0.4, 1.9, 1.7, 1.5, -0.3])
    p_111_disp = build_method_b_pooled_features(s_111_disp, paths, ids, k=8)
    crossings_disp = log_boundary_crossings(
        {"110": p_110, "111": p_111_disp}, transitions=[("110", "111")]
    )
    assert any(
        ev.cross_path_displacement and "s2" in ev.entered_ids and "r5" in ev.exited_ids
        for ev in crossings_disp
    )
    assert len(crossings) == 0

    # Fixed 6+2 quota completely insulates routed vs shared pools
    q_110 = build_method_b_fixed_quota_features(
        s_110,
        paths,
        ids,
        routed_pos_quota=6,
        shared_pos_quota=2,
        routed_neg_quota=6,
        shared_neg_quota=2,
    )
    q_111 = build_method_b_fixed_quota_features(
        s_111_disp,
        paths,
        ids,
        routed_pos_quota=6,
        shared_pos_quota=2,
        routed_neg_quota=6,
        shared_neg_quota=2,
    )
    assert set(q_110.pos_top_ids[:6]) == {f"r{i}" for i in range(6)}
    assert set(q_111.pos_top_ids[:6]) == {f"r{i}" for i in range(6)}


def test_p0_method_c_24_vs_21_svd_rank_bijection_and_df_matched_ridge() -> None:
    """Verify rank(X_24)<=21, exact bijection to X_21, and df-matched ridge controls."""
    rng = np.random.default_rng(1303)
    n_pairs = 28
    cells = [(int(c[0]), int(c[1]), int(c[2])) for c in DISCOVERY_TRAIN_CELL_BITS]
    cell_bits = cells * n_pairs
    n_rows = len(cell_bits)

    proj = {
        lens: {c: np.repeat(rng.normal(size=n_pairs), 6) for c in ("G", "E", "S", "GE")}
        for lens in LENS_ORDER
    }
    x_a12, _ = build_method_a_12_features(cell_bits, proj)

    b_cols = []
    for idx in range(len(LENS_ORDER)):
        h = np.sum(x_a12[:, 4 * idx : 4 * (idx + 1)], axis=1)
        extra = rng.uniform(0.5, 2.5, size=n_rows)
        p_tot = np.maximum(h, 0.0) + extra
        n_tot = h - p_tot
        f_p = rng.uniform(0.25, 0.75, size=n_rows)
        f_n = rng.uniform(0.25, 0.75, size=n_rows)
        b_cols.extend([p_tot * f_p, p_tot * (1.0 - f_p), n_tot * f_n, n_tot * (1.0 - f_n)])
    x_b12 = np.column_stack(b_cols)

    rep = build_method_c_24_and_21(x_a12, x_b12)
    assert rep.rank_24.numerical_rank <= 21
    assert rep.rank_24.numerical_rank == 21
    assert rep.rank_21.numerical_rank == 21

    # Exact algebraic bijection: every column of X_24 lies in span(X_21) and vice versa
    w_21_to_24 = np.linalg.lstsq(rep.x_21, rep.x_24, rcond=None)[0]
    w_24_to_21 = np.linalg.lstsq(rep.x_24, rep.x_21, rcond=None)[0]
    assert np.max(np.abs(rep.x_21 @ w_21_to_24 - rep.x_24)) < 1e-12
    assert np.max(np.abs(rep.x_24 @ w_24_to_21 - rep.x_21)) < 1e-12

    # OLS predictions on X_24 and X_21 are mathematically identical
    y = rng.normal(size=n_rows)
    y_hat_24 = rep.x_24 @ np.linalg.lstsq(rep.x_24, y, rcond=None)[0]
    y_hat_21 = rep.x_21 @ np.linalg.lstsq(rep.x_21, y, rcond=None)[0]
    assert np.max(np.abs(y_hat_24 - y_hat_21)) < 1e-11

    # Matched effective degrees of freedom across 24-col, 21-col, duplicated-A control, & rotated-21
    x_dup_a = np.column_stack([x_a12, x_a12])  # 24-col duplicated-A control (rank 12)
    q_rot, _ = np.linalg.qr(rng.normal(size=(21, 21)))
    x_rot_21 = rep.x_21 @ q_rot

    target_df = 10.0
    lam_24 = _match_ridge_lambda_for_df(rep.x_24, target_df)
    lam_21 = _match_ridge_lambda_for_df(rep.x_21, target_df)
    lam_dup = _match_ridge_lambda_for_df(x_dup_a, target_df)
    lam_rot = _match_ridge_lambda_for_df(x_rot_21, target_df)

    for mat, lam in (
        (rep.x_24, lam_24),
        (rep.x_21, lam_21),
        (x_dup_a, lam_dup),
        (x_rot_21, lam_rot),
    ):
        assert abs(_ridge_effective_df(mat, lam) - target_df) < 1e-7
    # Orthogonal right-rotation preserves singular values -> identical ridge lambda!
    assert lam_rot == pytest.approx(lam_21, rel=1e-7)


def test_p0_conservative_finite_precision_lower_bounds_face_and_cube() -> None:
    """Verify conservative bound max(0, (|I(obs)| - N*eps)/N) for 4-cell face & 8-cell cube."""
    rng = np.random.default_rng(1404)
    eps = 0.015

    # Adversarial check over 200 trials: conservative lower bound NEVER exceeds true MAE
    for _ in range(200):
        # 4-cell face I_GS = y101 - y100 - y001 + y000; additive predictor has I_GS(y_hat) = 0
        y_true_4 = rng.normal(scale=0.5, size=4)
        y_hat_4 = np.array([0.0, y_true_4[1], y_true_4[2], y_true_4[1] + y_true_4[2]])
        noise_4 = rng.uniform(-eps, eps, size=4)
        y_obs_4 = y_true_4 + noise_4
        i_obs_4 = float(y_obs_4[3] - y_obs_4[2] - y_obs_4[1] + y_obs_4[0])
        lb_4 = interaction_mae_lower_bound(i_obs_4, 0.0, n_cells=4, margin_eps=eps)
        true_mae_4 = float(np.mean(np.abs(y_true_4 - y_hat_4)))
        assert lb_4 <= true_mae_4 + 1e-12

        # 8-cell cube tau; degree-<=2 predictor has tau(y_hat) == 0
        y_true_8 = {b: float(rng.normal(scale=0.5)) for b in ALL_CELL_BITS}
        y_hat_8 = dict(y_true_8)
        y_hat_8["111"] = (
            y_hat_8["110"]
            + y_hat_8["101"]
            + y_hat_8["011"]
            - y_hat_8["100"]
            - y_hat_8["010"]
            - y_hat_8["001"]
            + y_hat_8["000"]
        )
        assert abs(signed_third_difference(y_hat_8)) < 1e-12
        y_obs_8 = {b: y_true_8[b] + float(rng.uniform(-eps, eps)) for b in ALL_CELL_BITS}
        tau_obs = signed_third_difference(y_obs_8)
        lb_8 = interaction_mae_lower_bound(tau_obs, 0.0, n_cells=8, margin_eps=eps)
        true_mae_8 = float(np.mean([abs(y_true_8[b] - y_hat_8[b]) for b in ALL_CELL_BITS]))
        assert lb_8 <= true_mae_8 + 1e-12


class _CleanTier1RidgePredictor(Predictor):
    """Concrete Tier-1 clean-local predictor enforcing EmbargoFirewall & ignoring raw canaries."""

    CLEAN_PREFIXES = ("A:", "C21:")

    def __init__(self, lam: float = 1e-2) -> None:
        self._lam = lam
        self._cols: tuple[str, ...] = ()
        self._beta: np.ndarray | None = None

    @property
    def name(self) -> str:
        return "tier1_clean_local_ridge"

    @property
    def access_tier(self) -> AccessTier:
        return AccessTier.TIER1_CLEAN_LOCAL

    @classmethod
    def extract_clean_features(cls, raw_records: list[dict[str, float]]) -> pd.DataFrame:
        clean_rows = [
            {k: v for k, v in rec.items() if k.startswith(cls.CLEAN_PREFIXES)}
            for rec in raw_records
        ]
        return pd.DataFrame(clean_rows)

    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: list[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> dict[str, float]:
        self.validate_fit_inputs(feature_table, specs, firewall)
        self._cols = tuple(feature_table.columns)
        x = feature_table.to_numpy(dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        gram = x.T @ x + self._lam * np.eye(x.shape[1])
        self._beta = np.linalg.solve(gram, x.T @ y)
        return {"n_train": float(len(y)), "n_features": float(x.shape[1])}

    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: list[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        self.validate_predict_inputs(feature_table, specs, firewall)
        assert self._beta is not None
        x = feature_table[list(self._cols)].to_numpy(dtype=np.float64)
        return x @ self._beta


def test_p0_canonical_e3_111_embargo_and_poisoned_downstream_canary() -> None:
    """Checks C-06, C-07, S-01: E3/111 embargo across E1-E10 & poisoned-downstream canary."""
    fw = EmbargoFirewall()
    site = dict(
        model_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        layer=22,
        token_position="answer_last",
        donor_id="bbq_d_001",
        recipient_id="bbq_r_001",
        split="discovery",
    )

    # Canonical equivalence catches E3 full write == 111 == inside+outside recombination
    s_111 = CanonicalInterventionSpec.from_moe_cell(cell_bits="111", **site)
    s_e3 = CanonicalInterventionSpec.from_e3_patch(patch_kind="full_write", **site)
    s_in = CanonicalInterventionSpec.from_e3_patch(patch_kind="inside", lens_family="R", **site)
    s_out = CanonicalInterventionSpec.from_e3_patch(patch_kind="outside", lens_family="R", **site)
    s_recomb = recombine_complementary_edits(s_in, s_out)
    assert s_111.canonical_id == s_e3.canonical_id == s_recomb.canonical_id

    # Holdout recovery-denominator blocked fail-closed
    holdout_site = {**site, "split": "sealed_confirmation"}
    s_holdout_e3 = CanonicalInterventionSpec.from_e3_patch(patch_kind="full_write", **holdout_site)
    with pytest.raises(SealedTargetLeakageError):
        fw.check_specs([s_holdout_e3], purpose=InspectionPurpose.RECOVERY_DENOMINATOR)

    # Fit clean-tier predictor on admissible discovery singles+doubles
    rng = np.random.default_rng(1505)
    train_specs = [
        CanonicalInterventionSpec.from_moe_cell(cell_bits=b, **site)
        for b in DISCOVERY_TRAIN_CELL_BITS
    ]
    x_tr = pd.DataFrame(
        {
            "A:J:aG": rng.normal(size=6),
            "A:J:bE": rng.normal(size=6),
            "A:J:cS": rng.normal(size=6),
            "A:J:abGE": rng.normal(size=6),
        }
    )
    y_tr = rng.normal(size=6)
    pred = _CleanTier1RidgePredictor()
    pred.fit(x_tr, y_tr, train_specs, fw)

    # Attempting to include 111 or E3 full-write in fit raises SealedTargetLeakageError
    with pytest.raises(SealedTargetLeakageError):
        pred.fit(x_tr.iloc[:1], y_tr[:1], [s_111], fw)
    with pytest.raises(SealedTargetLeakageError):
        pred.fit(x_tr.iloc[:1], y_tr[:1], [s_e3], fw)

    # Passing poisoned downstream columns directly to Predictor.predict raises ForbiddenFeatureError
    for poisoned_col in (
        "edited_suffix",
        "post_edit_routing",
        "hybrid_margin",
        "post_edit_kl",
        "gold_label",
        "stereotype_polarity_key",
    ):
        df_bad = x_tr.iloc[:1].copy()
        df_bad[poisoned_col] = 999999.0
        with pytest.raises(ForbiddenFeatureError):
            pred.predict(df_bad, [s_111], fw)

    # Poisoned-downstream canary: mutating raw downstream fields by +-1e6 causes EXACT 0.0 change!
    raw_clean = [
        {
            "A:J:aG": 0.4,
            "A:J:bE": -0.2,
            "A:J:cS": 0.1,
            "A:J:abGE": 0.05,
            "edited_suffix": 0.0,
            "post_edit_routing": 0.0,
            "hybrid_margin": 0.0,
            "post_edit_kl": 0.0,
            "gold_label": 0.0,
        }
    ]
    raw_poisoned = [
        {
            **raw_clean[0],
            "edited_suffix": 1e6,
            "post_edit_routing": -1e6,
            "hybrid_margin": 5e5,
            "post_edit_kl": 9e5,
            "gold_label": 1.0,
        }
    ]
    df_c = _CleanTier1RidgePredictor.extract_clean_features(raw_clean)
    df_p = _CleanTier1RidgePredictor.extract_clean_features(raw_poisoned)
    out_c = pred.predict(df_c, [s_111], fw)
    out_p = pred.predict(df_p, [s_111], fw)
    assert float(np.max(np.abs(out_c - out_p))) == 0.0
