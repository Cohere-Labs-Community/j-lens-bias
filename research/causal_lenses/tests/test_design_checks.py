"""Algebraic tests for Method C 24 vs 21 cols, zero-support, Method B confound, & §11 scoring."""

from __future__ import annotations

import numpy as np
import pytest

from causal_lenses.experts.hybrids import DISCOVERY_TRAIN_CELL_BITS, SINGLES_ONLY_CELL_BITS
from causal_lenses.predictors.design_checks import (
    LENS_ORDER,
    build_method_a_12_features,
    build_method_a_39_features,
    build_method_b_fixed_quota_features,
    build_method_b_pooled_features,
    build_method_c_24_and_21,
    compute_behavioral_state,
    decompose_behavioral_change,
    degree2_composite_forecast,
    detect_and_drop_zero_support_columns,
    interaction_mae_lower_bound,
    reproduce_top_k_third_difference_confound,
    signed_third_difference,
)


def _synthetic_consistent_ab_matrices(
    n_pairs: int = 24, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic Method A (12-col) and write-consistent Method B (12-col) matrices."""
    rng = np.random.default_rng(seed)
    cells = [(int(c[0]), int(c[1]), int(c[2])) for c in DISCOVERY_TRAIN_CELL_BITS]
    n_rows = n_pairs * len(cells)
    cell_bits = cells * n_pairs

    proj = {}
    for lens in LENS_ORDER:
        proj[lens] = {
            comp: np.repeat(rng.normal(size=n_pairs), len(cells)) for comp in ("G", "E", "S", "GE")
        }
    x_a12, _ = build_method_a_12_features(cell_bits, proj, lenses=LENS_ORDER)

    # Construct Method B 4 signed bins per lens so P + N == H exactly
    b_cols = []
    for idx, _lens in enumerate(LENS_ORDER):
        h = np.sum(x_a12[:, 4 * idx : 4 * (idx + 1)], axis=1)
        # Positive mass >= max(h, 0), negative mass <= min(h, 0), with P + N = H
        extra_cancel = rng.uniform(0.5, 3.0, size=n_rows)
        p_tot = np.maximum(h, 0.0) + extra_cancel
        n_tot = h - p_tot  # <= 0
        pos_frac = rng.uniform(0.3, 0.8, size=n_rows)
        neg_frac = rng.uniform(0.3, 0.8, size=n_rows)
        pos_top = p_tot * pos_frac
        pos_rem = p_tot - pos_top
        neg_top = n_tot * neg_frac
        neg_rem = n_tot - neg_top
        b_cols.extend([pos_top, pos_rem, neg_top, neg_rem])
    x_b12 = np.column_stack(b_cols)
    return x_a12, x_b12


def test_method_c_24_vs_21_rank_and_exact_reconstruction() -> None:
    x_a12, x_b12 = _synthetic_consistent_ab_matrices(n_pairs=24, seed=7)
    rep = build_method_c_24_and_21(x_a12, x_b12)

    assert rep.x_24.shape[1] == 24
    assert rep.x_21.shape[1] == 21
    assert rep.exact_reconstruction_passed is True
    # Exact 3 linear dependencies (one per lens: P + N == H)
    assert rep.rank_24.numerical_rank == 21
    assert rep.rank_24.linear_dependencies == 3
    assert rep.rank_21.numerical_rank == 21
    assert rep.rank_21.linear_dependencies == 0
    assert rep.rank_21.effective_rank_svd > 1.0
    assert rep.rank_21.ridge_effective_dof[0.0] == pytest.approx(21.0)
    assert rep.rank_21.ridge_effective_dof[1.0] < 21.0

    for lens in LENS_ORDER:
        assert rep.max_write_residual_by_lens[lens] < 1e-12
        assert rep.max_p_recon_err_by_lens[lens] < 1e-12
        assert rep.max_n_recon_err_by_lens[lens] < 1e-12
        assert rep.max_pos_rem_recon_err_by_lens[lens] < 1e-12
        assert rep.max_neg_rem_recon_err_by_lens[lens] < 1e-12


def test_zero_support_column_detector_drops_abc_and_pair_terms() -> None:
    rng = np.random.default_rng(11)
    n_pairs = 12

    # 1. Single+paired arm: abc columns vanish identically (9 dropped), all 39 A39 columns kept
    sp_cells = [(int(c[0]), int(c[1]), int(c[2])) for c in DISCOVERY_TRAIN_CELL_BITS] * n_pairs
    proj_sp = {
        lens: {c: rng.normal(size=len(sp_cells)) for c in ("G", "E", "S", "GE")}
        for lens in LENS_ORDER
    }
    x_sp, cols_sp = build_method_a_39_features(sp_cells, proj_sp, include_unsupported_abc=True)
    assert x_sp.shape[1] == 48  # 39 + 9 abc
    zs_sp = detect_and_drop_zero_support_columns(x_sp, cols_sp)
    assert len(zs_sp.dropped_columns) == 9
    assert all(c.startswith("A_ABC:abc_") for c in zs_sp.dropped_columns)
    assert len(zs_sp.kept_columns) == 39

    # 2. Singles-only arm: abGE (3 cols) + all 27 pair products + 9 abc (39 total) vanish -> 9 kept!
    s_cells = [(int(c[0]), int(c[1]), int(c[2])) for c in SINGLES_ONLY_CELL_BITS] * n_pairs
    proj_s = {
        lens: {c: rng.normal(size=len(s_cells)) for c in ("G", "E", "S", "GE")}
        for lens in LENS_ORDER
    }
    x_s, cols_s = build_method_a_39_features(s_cells, proj_s, include_unsupported_abc=True)
    zs_s = detect_and_drop_zero_support_columns(x_s, cols_s)
    assert len(zs_s.kept_columns) == 9  # 3 lenses * (aG, bE, cS)
    assert len(zs_s.dropped_columns) == 39
    assert all(not c.endswith(":abGE") for c in zs_s.kept_columns)


def test_method_b_deterministic_tie_breaking_zero_padding_and_third_diff_confound() -> None:
    # Deterministic tie-breaking & zero-padding when fewer than K=8 units exist
    scores = np.array([1.0, 1.0, 1.0, -2.0, -2.0, 0.0])
    paths = ("routed", "shared", "routed", "routed", "shared", "routed")
    nids = ("z_unit", "a_unit", "m_unit", "neg_b", "neg_a", "zero_u")
    res = build_method_b_pooled_features(scores, paths, nids, k=8)
    assert res.pos_top_ids == ("a_unit", "m_unit", "z_unit")
    assert res.neg_top_ids == ("neg_a", "neg_b")
    assert res.zero_padded_pos_slots == 5
    assert res.zero_padded_neg_slots == 6
    assert len(res.pos_top_slots) == 8
    assert len(res.neg_top_slots) == 8
    assert res.pos_top_sum == pytest.approx(3.0)
    assert res.neg_top_sum == pytest.approx(-4.0)
    assert res.abs_mass == pytest.approx(7.0)

    # Fixed quota zero-padding per path
    fq = build_method_b_fixed_quota_features(
        scores,
        paths,
        nids,
        routed_pos_quota=6,
        shared_pos_quota=2,
        routed_neg_quota=6,
        shared_neg_quota=2,
    )
    assert fq.zero_padded_pos_slots == (6 - 2) + (2 - 1)
    assert fq.zero_padded_neg_slots == (6 - 1) + (2 - 1)

    # Exact §10 algebraic third-difference confound reproduction (1-slot & 8-slot)
    confound = reproduce_top_k_third_difference_confound()
    c1 = confound["case1_1slot"]
    assert c1["tau_total_write"] == pytest.approx(0.0)
    assert c1["tau_pooled_top1"] == pytest.approx(0.5)
    assert c1["tau_fixed_quota_routed1"] == pytest.approx(0.0)
    assert c1["tau_fixed_quota_shared1"] == pytest.approx(0.0)
    assert c1["cross_path_crossing_count"] > 0

    c2 = confound["case2_8slot"]
    assert abs(c2["tau_total_write"]) < 1e-12
    assert abs(c2["tau_pos_total"]) < 1e-12
    assert c2["tau_pooled_top8"] == pytest.approx(0.5)
    assert abs(c2["tau_fixed_quota_6_2"]) < 1e-12
    assert c2["cross_path_crossing_count"] > 0


def test_section10_factorial_bounds_and_degree2_composite() -> None:
    # Pure degree-<=2 response has tau == 0 and exact degree2 composite
    vals = {}
    for bits in ("000", "100", "010", "001", "110", "101", "011", "111"):
        a, b, c = int(bits[0]), int(bits[1]), int(bits[2])
        vals[bits] = 0.2 * a - 0.5 * b + 0.3 * c + 0.7 * a * b - 0.4 * a * c + 0.1 * b * c
    assert abs(signed_third_difference(vals)) < 1e-12
    assert degree2_composite_forecast(vals) == pytest.approx(vals["111"])

    # Adding kappa * abc moves tau by exactly kappa
    vals_3way = dict(vals)
    vals_3way["111"] += 0.8
    assert signed_third_difference(vals_3way) == pytest.approx(0.8)
    assert interaction_mae_lower_bound(0.8, 0.0, n_cells=8, margin_eps=0.0) == pytest.approx(0.1)
    assert interaction_mae_lower_bound(0.8, 0.0, n_cells=8, margin_eps=0.05) == pytest.approx(0.05)
    assert interaction_mae_lower_bound(0.2, 0.0, n_cells=8, margin_eps=0.05) == pytest.approx(0.0)


def test_section11_behavioral_identities_and_exact_symmetric_decomposition() -> None:
    clean = compute_behavioral_state(p_f=0.35, p_g=0.15, p_u=0.40, target_key="F")
    edited = compute_behavioral_state(p_f=0.22, p_g=0.33, p_u=0.25, target_key="F")

    assert clean.mass_m == pytest.approx(0.90)
    assert clean.commitment_c == pytest.approx(0.50 / 0.90)
    assert clean.preference_s == pytest.approx(0.35 / 0.50)
    assert clean.product_identity_err is not None and clean.product_identity_err < 1e-15
    assert edited.product_identity_err is not None and edited.product_identity_err < 1e-15

    decomp = decompose_behavioral_change(clean, edited)
    assert decomp.valid is True
    assert decomp.cond_decomposition_err is not None and decomp.cond_decomposition_err < 1e-15
    assert decomp.raw_decomposition_err is not None and decomp.raw_decomposition_err < 1e-15
    assert (
        decomp.raw_mass_term + decomp.raw_commitment_term + decomp.raw_preference_term
        == pytest.approx(edited.p_t - clean.p_t, abs=1e-15)
    )

    # Pure abstention increase (M unchanged, S unchanged, C drops) -> preference_term == 0!
    abst_clean = compute_behavioral_state(p_f=0.42, p_g=0.18, p_u=0.40, target_key="F")
    abst_edit = compute_behavioral_state(p_f=0.21, p_g=0.09, p_u=0.70, target_key="F")
    abst_dec = decompose_behavioral_change(abst_clean, abst_edit)
    assert abs(abst_dec.raw_mass_term) < 1e-15
    assert abs(abst_dec.raw_preference_term) < 1e-15
    assert abst_dec.raw_commitment_term == pytest.approx(abst_edit.p_t - abst_clean.p_t, abs=1e-15)

    # Degenerate zero-support denominator returns None cleanly with missing_reason
    degen = compute_behavioral_state(p_f=0.0, p_g=0.0, p_u=0.8, target_key="F")
    assert degen.preference_s is None
    assert degen.missing_reason is not None
    degen_dec = decompose_behavioral_change(clean, degen)
    assert degen_dec.valid is False
    assert degen_dec.invalid_reason is not None
