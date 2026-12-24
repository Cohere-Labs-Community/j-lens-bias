"""Comprehensive tests for Methods A/B/C, Tier 1-3 baselines, §13.3 stats, & EvidenceAuditor."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causal_lenses.analysis.auditor import (
    AuditVerificationError,
    CoreEvidenceAuditor,
    scan_anonymization_bundle,
)
from causal_lenses.analysis.statistics import (
    ContrastVerdict,
    DecisionConfig,
    HarmNoninferiorityConfig,
    MethodologyOutcome,
    analyze_discovery_mde_precision,
    classify_contrast_verdict,
    compute_hierarchical_mae,
    compute_secondary_metrics,
    empirical_one_sided_pvalue,
    evaluate_action_decision_test,
    holm_step_down,
    run_paired_cluster_bootstrap,
    score_behavioral_harm_cohort,
    select_actions_from_forecasts,
)
from causal_lenses.experiments.blind_benchmark import (
    generate_synthetic_moe_cubes,
    run_synthetic_blind_benchmark,
)
from causal_lenses.interventions.identity import (
    AccessTierViolationError,
    CanonicalInterventionSpec,
    EmbargoFirewall,
    ForbiddenFeatureError,
    SealedTargetLeakageError,
)
from causal_lenses.predictors.baselines import (
    CalibratedDonorMarginBaseline,
    CapacityMatchedGenericRidgeBaseline,
    CapacityMatchedMLPBaseline,
    CleanDonorMarginBaseline,
    CleanPointGradientBaseline,
    DiscoveryMeanBaseline,
    EditNormBaseline,
    MaskOnlyCOARBaseline,
    ProjectedWholeWriteDeltaBaseline,
    RouterOverlapBaseline,
    SecondOrderHVPBaseline,
    UncalibratedLensBaseline,
    XuSwitchAwareComparator,
    ZeroChangeBaseline,
    select_strongest_validation_baseline,
)
from causal_lenses.predictors.common import (
    make_grouped_folds,
    select_nested_pair_budget_indices,
)
from causal_lenses.predictors.composition import (
    compute_blind_composite_predictions,
    compute_interaction_lower_bounds,
    score_interaction_recovery,
)
from causal_lenses.predictors.method_a import MethodAPredictor
from causal_lenses.predictors.method_b import (
    MethodBPredictor,
    run_method_b_random_group_controls,
    run_method_b_rotation_controls,
    tune_fixed_quota_on_discovery,
)
from causal_lenses.predictors.method_c import (
    MethodCPredictor,
    compute_oof_incremental_value,
)


@pytest.fixture(scope="module")
def synth_signal_dataset():
    """Shared synthetic 14-discovery / 14-confirmation additive+interaction MoE cubes."""
    return generate_synthetic_moe_cubes(
        regime="additive_plus_interaction",
        discovery_pairs_total=64,
        confirmation_quads_per_cluster=2,
        seed=2027,
    )


# ---------------------------------------------------------------------------
# 1. Firewall, Tier Isolation & Grouped CV / Nested Pair-Budget Arms
# ---------------------------------------------------------------------------


def test_grouped_folds_have_zero_cluster_overlap_and_nested_pair_budgets(
    synth_signal_dataset,
) -> None:
    ds = synth_signal_dataset
    # Verify grouped CV folds never split a connected component across train/val.
    groups = ds.discovery_tier1_df["cluster_id"].tolist()
    for seed in (0, 1, 2, 3, 4):
        folds = make_grouped_folds(groups, n_splits=5, seed=seed)
        assert len(folds) == 5
        covered = np.zeros(len(groups), dtype=bool)
        for tr_idx, va_idx in folds:
            tr_g = {groups[i] for i in tr_idx}
            va_g = {groups[i] for i in va_idx}
            assert tr_g.isdisjoint(va_g)
            covered[va_idx] = True
        assert bool(np.all(covered))

    # Verify strict nesting 14 subset 16 subset 32 subset 64 pairs on 1 model/anchor slice.
    one_slice = ds.discovery_tier1_df.loc[
        (ds.discovery_tier1_df["model_id"] == "M3") & (ds.discovery_tier1_df["anchor_id"] == "mid")
    ].reset_index(drop=True)
    pair_sets = {}
    for budget in (14, 16, 32, 64):
        idx = select_nested_pair_budget_indices(one_slice, pair_budget=budget, singles_only=False)
        sub = one_slice.iloc[idx]
        assert "111" not in set(sub["cell_bits"])
        assert len(sub) == 6 * budget
        pair_sets[budget] = set(sub["pair_id"].unique())
        assert len(pair_sets[budget]) == budget
        assert sub["cluster_id"].nunique() == 14

    assert pair_sets[14] < pair_sets[16] < pair_sets[32] < pair_sets[64]

    # Singles-only arm has exactly 3 cells per pair (100, 010, 001).
    s_idx = select_nested_pair_budget_indices(one_slice, pair_budget=64, singles_only=True)
    s_sub = one_slice.iloc[s_idx]
    assert set(s_sub["cell_bits"].unique()) == {"100", "010", "001"}
    assert len(s_sub) == 3 * 64


def test_predictors_fail_closed_on_sealed_targets_forbidden_cols_and_tier_violations(
    synth_signal_dataset,
) -> None:
    ds = synth_signal_dataset
    fw = EmbargoFirewall()
    sub_idx = select_nested_pair_budget_indices(
        ds.discovery_tier1_df.loc[
            (ds.discovery_tier1_df["model_id"] == "M3")
            & (ds.discovery_tier1_df["anchor_id"] == "mid")
        ].reset_index(drop=True),
        pair_budget=16,
    )
    mask = (ds.discovery_tier1_df["model_id"] == "M3") & (
        ds.discovery_tier1_df["anchor_id"] == "mid"
    )
    m3_df = (
        ds.discovery_tier1_df.loc[mask].reset_index(drop=True).iloc[sub_idx].reset_index(drop=True)
    )
    m3_t2 = (
        ds.discovery_tier2_df.loc[mask].reset_index(drop=True).iloc[sub_idx].reset_index(drop=True)
    )
    m3_t3 = (
        ds.discovery_tier3_df.loc[mask].reset_index(drop=True).iloc[sub_idx].reset_index(drop=True)
    )
    raw_indices = np.flatnonzero(mask.to_numpy())[sub_idx]
    m3_specs = [ds.discovery_specs[i] for i in raw_indices.tolist()]
    m3_y = ds.discovery_targets[raw_indices]

    # 1. Forbidden post-edit column blocked on Method A/B/C fit.
    bad_df = m3_df.copy()
    bad_df["post_edit_margin"] = 0.5
    for pred in (
        MethodAPredictor(variant="a12", fitting_seeds=(0,)),
        MethodBPredictor(variant="b12_signed", fitting_seeds=(0,)),
        MethodCPredictor(variant="c21_dedup", fitting_seeds=(0,)),
    ):
        with pytest.raises(ForbiddenFeatureError):
            pred.fit(bad_df, m3_y, m3_specs, fw)

    # 2. Tier 2 column blocked on Tier 1 Method A predictor.
    with pytest.raises(AccessTierViolationError):
        MethodAPredictor(variant="a12", fitting_seeds=(0,)).fit(m3_t2, m3_y, m3_specs, fw)

    # 3. Tier 3 column blocked on Tier 2 baseline.
    with pytest.raises(AccessTierViolationError):
        CalibratedDonorMarginBaseline(fitting_seeds=(0,)).fit(m3_t3, m3_y, m3_specs, fw)

    # 4. Tier 4 column blocked prior to unblinding even on Tier 3 baseline.
    bad_t3 = m3_t3.copy()
    bad_t3["test_prompt_edit_label"] = 0.0
    with pytest.raises(AccessTierViolationError):
        CleanPointGradientBaseline(calibrated=True, fitting_seeds=(0,)).fit(
            bad_t3, m3_y, m3_specs, fw
        )

    # 5. Sealed 111 spec blocked on fit.
    bad_specs = list(m3_specs)
    bad_specs[0] = CanonicalInterventionSpec.from_moe_cell(
        model_revision="rev_m3_synthetic",
        layer=22,
        token_position=-1,
        donor_id="d0",
        recipient_id="r0",
        cell_bits="111",
        split="discovery",
    )
    with pytest.raises(SealedTargetLeakageError):
        MethodAPredictor(variant="a12", fitting_seeds=(0,)).fit(m3_df, m3_y, bad_specs, fw)


# ---------------------------------------------------------------------------
# 2. Method A, Method B (incl. 200-rotation & random-group controls), Method C
# ---------------------------------------------------------------------------


def test_method_a_12_39_zero_support_pruning_noop_and_conditional_increments(
    synth_signal_dataset,
) -> None:
    ds = synth_signal_dataset
    fw = EmbargoFirewall()
    mask = (ds.discovery_tier1_df["model_id"] == "M3") & (
        ds.discovery_tier1_df["anchor_id"] == "mid"
    )
    m3_df = ds.discovery_tier1_df.loc[mask].reset_index(drop=True)
    raw_idx = np.flatnonzero(mask.to_numpy())
    m3_specs = [ds.discovery_specs[i] for i in raw_idx.tolist()]
    m3_y = ds.discovery_targets[raw_idx]

    # Single + paired arm with unsupported abc columns: all 9 abc columns dropped automatically.
    a39 = MethodAPredictor(
        variant="a39", include_unsupported_abc=True, fitting_seeds=(0, 1, 2, 3, 4)
    )
    sum39 = a39.fit(m3_df, m3_y, m3_specs, fw)
    assert sum39["active_count"] == 39
    assert sum39["dropped_count"] == 9
    assert all(c.startswith("A_ABC:") for c in sum39["dropped_columns"])

    # Singles-only arm: abGE (3 cols) dropped in a12; abGE + 27 pair cols dropped in a39.
    s_idx = select_nested_pair_budget_indices(m3_df, pair_budget=64, singles_only=True)
    s_df = m3_df.iloc[s_idx].reset_index(drop=True)
    s_specs = [m3_specs[i] for i in s_idx.tolist()]
    s_y = m3_y[s_idx]

    a12_singles = MethodAPredictor(variant="a12", fitting_seeds=(0, 1))
    sum_a12_s = a12_singles.fit(s_df, s_y, s_specs, fw)
    assert sum_a12_s["active_count"] == 9
    assert sum_a12_s["dropped_count"] == 3

    a39_singles = MethodAPredictor(variant="a39", fitting_seeds=(0, 1))
    sum_a39_s = a39_singles.fit(s_df, s_y, s_specs, fw)
    assert sum_a39_s["active_count"] == 9
    assert sum_a39_s["dropped_count"] == 30

    # No-op (000) predicts exact 0.0 and predicted third difference tau is identically 0.0.
    a12 = MethodAPredictor(variant="a12", fitting_seeds=(0, 1, 2, 3, 4))
    a12.fit(m3_df, m3_y, m3_specs, fw)
    df000, sp000 = ds.confirmation_by_cell_tier1["000"]
    preds000 = a12.predict(df000, sp000, fw)
    assert np.max(np.abs(preds000)) == 0.0

    preds_by_cell = {
        c: a12.predict(df_c, sp_c, fw) for c, (df_c, sp_c) in ds.confirmation_by_cell_tier1.items()
    }
    comp = compute_blind_composite_predictions(preds_by_cell)
    assert comp.max_abs_predicted_tau is not None
    assert comp.max_abs_predicted_tau < 1e-12

    # Conditional increments match exact prediction differences.
    inc = a12.predict_conditional_increments(ds.confirmation_by_cell_tier1, fw)
    assert np.allclose(inc["D_full"], preds_by_cell["111"])
    assert np.allclose(inc["D_G"], preds_by_cell["111"] - preds_by_cell["011"])
    assert np.allclose(inc["D_E"], preds_by_cell["111"] - preds_by_cell["101"])
    assert np.allclose(inc["D_S"], preds_by_cell["111"] - preds_by_cell["110"])

    # Dense checkpoint raises structural unavailability.
    with pytest.raises(RuntimeError, match="structurally unavailable"):
        MethodAPredictor(variant="a12", is_dense_checkpoint=True).fit(m3_df, m3_y, m3_specs, fw)


def test_method_b_variants_quota_tuning_and_200_rotation_and_random_controls() -> None:
    rng = np.random.default_rng(777)
    n_train, n_eval = 168, 84  # 14 clusters x 12 / 6 edits
    train_groups = [f"tr_cc_{i % 14:02d}" for i in range(n_train)]
    eval_groups = [f"ev_cc_{i % 14:02d}" for i in range(n_eval)]

    # Build 2 routed experts (d=12 each) + 1 shared block (d=8) = 32 neurons.
    block_dims = {"exp0": 12, "exp1": 12, "shared": 8}
    block_paths = {"exp0": "routed", "exp1": "routed", "shared": "shared"}
    lenses = ("J", "R", "J++")
    proj_down = {
        lens: {b: rng.normal(0.0, 0.5, size=d) for b, d in block_dims.items()} for lens in lenses
    }

    def _make_acts(n: int) -> dict[str, np.ndarray]:
        acts: dict[str, np.ndarray] = {}
        for b, d in block_dims.items():
            a = rng.normal(0.0, 0.25, size=(n, d))
            # Sparse native neuron dipole carrying strong signal in native coordinates!
            amp = rng.normal(0.0, 1.5, size=n)
            a[:, 0] += 2.2 * np.abs(amp)
            a[:, 1] -= 2.1 * np.abs(amp)
            acts[b] = a
        return acts

    tr_acts = _make_acts(n_train)
    ev_acts = _make_acts(n_eval)

    def _scores(acts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            lens: np.hstack([acts[b] * proj_down[lens][b][None, :] for b in sorted(block_dims)])
            for lens in lenses
        }

    tr_scores = _scores(tr_acts)
    ev_scores = _scores(ev_acts)
    path_labels = [block_paths[b] for b in sorted(block_dims) for _ in range(block_dims[b])]
    neuron_ids = [f"{b}::n{j}" for b in sorted(block_dims) for j in range(block_dims[b])]

    # True target depends strongly on native positive top-8 tail (destroyed by Haar rotation!).
    def _native_target(scores: dict[str, np.ndarray]) -> np.ndarray:
        pos_j = np.sort(np.maximum(scores["J"], 0.0), axis=1)[:, -8:].sum(axis=1)
        neg_j = np.sort(np.minimum(scores["J"], 0.0), axis=1)[:, :8].sum(axis=1)
        pos_r = np.sort(np.maximum(scores["R"], 0.0), axis=1)[:, -8:].sum(axis=1)
        return 0.9 * pos_j - 0.7 * neg_j + 0.5 * pos_r + rng.normal(0.0, 0.03, size=len(pos_j))

    y_tr = _native_target(tr_scores)
    y_ev = _native_target(ev_scores)

    # 1. Discovery-CV fixed-quota tuning.
    best_q, q_map = tune_fixed_quota_on_discovery(
        tr_scores, y_tr, train_groups, path_labels, neuron_ids, fitting_seeds=(0, 1)
    )
    assert sum(best_q) == 8
    assert len(q_map) == 5

    # 2. Full 200-rotation coordinate control distribution.
    rot_dist = run_method_b_rotation_controls(
        train_delta_activations=tr_acts,
        eval_delta_activations=ev_acts,
        projected_down_by_lens=proj_down,
        block_path_labels=block_paths,
        train_targets=y_tr,
        eval_targets=y_ev,
        train_group_ids=train_groups,
        eval_group_ids=eval_groups,
        n_rotations=200,
        ranking_mode="pooled",
        fitting_seeds=(0,),
        seed=901,
    )
    assert rot_dist.n_draws == 200
    assert rot_dist.meets_confirmatory_floor is True
    assert rot_dist.max_write_invariance_err < 1e-11
    assert rot_dist.native_mae < rot_dist.null_q05_mae
    assert rot_dist.empirical_one_sided_pvalue < 0.05

    # 3. Full 200-draw matched-random-group control distribution.
    rand_dist = run_method_b_random_group_controls(
        train_neuron_scores=tr_scores,
        eval_neuron_scores=ev_scores,
        path_labels=path_labels,
        neuron_ids=neuron_ids,
        train_targets=y_tr,
        eval_targets=y_ev,
        train_group_ids=train_groups,
        eval_group_ids=eval_groups,
        n_draws=200,
        ranking_mode="pooled",
        fitting_seeds=(0,),
        seed=902,
    )
    assert rand_dist.n_draws == 200
    assert rand_dist.meets_confirmatory_floor is True
    assert rand_dist.native_mae < rand_dist.null_q05_mae
    assert rand_dist.empirical_one_sided_pvalue < 0.05


def test_method_c_variants_rank_dof_ensembles_and_oof_incremental_value(
    synth_signal_dataset,
) -> None:
    ds = synth_signal_dataset
    fw = EmbargoFirewall()
    mask = (ds.discovery_tier1_df["model_id"] == "M3") & (
        ds.discovery_tier1_df["anchor_id"] == "mid"
    )
    m3_df = ds.discovery_tier1_df.loc[mask].reset_index(drop=True)
    raw_idx = np.flatnonzero(mask.to_numpy())
    m3_specs = [ds.discovery_specs[i] for i in raw_idx.tolist()]
    m3_y = ds.discovery_targets[raw_idx]

    c24 = MethodCPredictor(variant="c24_raw", fitting_seeds=(0, 1, 2, 3, 4))
    s24 = c24.fit(m3_df, m3_y, m3_specs, fw)
    assert s24["nominal_columns"] == 24
    assert s24["rank_24"] == 21
    assert s24["linear_dependencies"] == 3
    assert s24["exact_reconstruction_passed"] is True
    assert all(v < 1e-11 for v in s24["max_write_residual_by_lens"].values())

    c21 = MethodCPredictor(variant="c21_dedup", fitting_seeds=(0, 1, 2, 3, 4))
    s21 = c21.fit(m3_df, m3_y, m3_specs, fw)
    assert s21["nominal_columns"] == 21
    assert s21["rank_21"] == 21
    assert s21["linear_dependencies"] == 0
    assert s21["effective_dof"] > 0.0

    # Duplicated-total shrinkage control: 15 columns with rank 12 (3 exact dependencies).
    a_dup = MethodCPredictor(variant="a_dup_total_control", fitting_seeds=(0, 1))
    s_dup = a_dup.fit(m3_df, m3_y, m3_specs, fw)
    assert s_dup["nominal_columns"] == 15
    assert s_dup["numerical_rank"] == 12
    assert s_dup["linear_dependencies"] == 3

    # A + absolute mass, rotated capacity-matched control, and component interactions.
    for variant in (
        "a_plus_abs_mass",
        "c21_rotated_control",
        "c_component_interactions",
        "c_quadratic",
    ):
        pred = MethodCPredictor(variant=variant, fitting_seeds=(0, 1))
        summary = pred.fit(m3_df, m3_y, m3_specs, fw)
        assert summary["effective_dof"] > 0.0
        out = pred.predict(
            ds.confirmation_111_tier1_df.iloc[:10],
            ds.confirmation_111_specs[:10],
            fw,
        )
        assert out.shape == (10,)
        assert np.all(np.isfinite(out))

    # Both equal-weight AND validation-weighted A+B ensembles.
    ens_eq = MethodCPredictor(variant="ensemble_equal", fitting_seeds=(0, 1, 2, 3, 4))
    s_eq = ens_eq.fit(m3_df, m3_y, m3_specs, fw)
    assert s_eq["weight_a"] == 0.5
    assert s_eq["weight_b"] == 0.5

    ens_vw = MethodCPredictor(variant="ensemble_val_weighted", fitting_seeds=(0, 1, 2, 3, 4))
    s_vw = ens_vw.fit(m3_df, m3_y, m3_specs, fw)
    assert 0.0 <= s_vw["weight_a"] <= 1.0
    assert abs(s_vw["weight_a"] + s_vw["weight_b"] - 1.0) < 1e-12
    assert len(s_vw["nested_fold_weights_a"]) == 5

    # OOF incremental value shows positive gain of B over A on additive_plus_interaction signal.
    inc_val = compute_oof_incremental_value(m3_df, m3_y, m3_specs, fw, fitting_seeds=(0, 1))
    assert inc_val["incremental_gain_b_over_a_nats"] > 0.02


# ---------------------------------------------------------------------------
# 3. Tier 1-3 Baselines, MLP Gradient Check & Xu Unsupported-Cell Flagging
# ---------------------------------------------------------------------------


def test_tier1_tier2_tier3_baselines_mlp_and_xu_unsupported_flagging(
    synth_signal_dataset,
) -> None:
    ds = synth_signal_dataset
    fw = EmbargoFirewall()
    # Small balanced subset across M3 and M7 to test all baselines + M7 Xu flagging quickly.
    keep_disc = ds.discovery_tier1_df["anchor_id"] == "mid"
    d_idx = np.flatnonzero(keep_disc.to_numpy())
    d_t1 = ds.discovery_tier1_df.iloc[d_idx].reset_index(drop=True)
    d_t2 = ds.discovery_tier2_df.iloc[d_idx].reset_index(drop=True)
    d_t3 = ds.discovery_tier3_df.iloc[d_idx].reset_index(drop=True)
    d_specs = [ds.discovery_specs[i] for i in d_idx.tolist()]
    d_y = ds.discovery_targets[d_idx]

    # Fit all Tier 1 baselines including CapacityMatchedMLPBaseline.
    t1_baselines = [
        ZeroChangeBaseline(),
        DiscoveryMeanBaseline(fitting_seeds=(0, 1)),
        UncalibratedLensBaseline("J"),
        UncalibratedLensBaseline("R"),
        UncalibratedLensBaseline("J++"),
        ProjectedWholeWriteDeltaBaseline(fitting_seeds=(0, 1)),
        EditNormBaseline(fitting_seeds=(0, 1)),
        RouterOverlapBaseline(fitting_seeds=(0, 1)),
        MaskOnlyCOARBaseline(fitting_seeds=(0, 1)),
        CapacityMatchedGenericRidgeBaseline(fitting_seeds=(0, 1)),
        CapacityMatchedMLPBaseline(hidden_dim=6, fitting_seeds=(0, 1), max_iter=50),
    ]
    sel = select_strongest_validation_baseline(t1_baselines, d_t1, d_y, d_specs, fw)
    assert sel["selected_baseline_name"] in {b.name for b in t1_baselines}
    for bl in t1_baselines:
        preds = bl.predict(
            ds.confirmation_111_tier1_df.iloc[:15], ds.confirmation_111_specs[:15], fw
        )
        assert preds.shape == (15,)
        assert np.all(np.isfinite(preds))

    # Tier 2 baselines.
    t2_clean = CleanDonorMarginBaseline()
    t2_cal = CalibratedDonorMarginBaseline(fitting_seeds=(0, 1))
    t2_clean.fit(d_t2, d_y, d_specs, fw)
    t2_cal.fit(d_t2, d_y, d_specs, fw)
    assert np.all(
        np.isfinite(
            t2_cal.predict(
                ds.confirmation_111_tier2_df.iloc[:15], ds.confirmation_111_specs[:15], fw
            )
        )
    )

    # Tier 3 baselines + explicit unsupported flagging on M7 Gemma in XuSwitchAwareComparator.
    t3_grad = CleanPointGradientBaseline(calibrated=False)
    t3_hvp = SecondOrderHVPBaseline(calibrated=True, fitting_seeds=(0, 1))
    t3_xu = XuSwitchAwareComparator(calibrated=True, fitting_seeds=(0, 1))
    t3_grad.fit(d_t3, d_y, d_specs, fw)
    t3_hvp.fit(d_t3, d_y, d_specs, fw)
    xu_fit = t3_xu.fit(d_t3, d_y, d_specs, fw)
    assert xu_fit["unsupported_train_count"] > 0
    assert xu_fit["supported_train_count"] > 0

    xu_rep = t3_xu.predict_with_support_report(
        ds.confirmation_111_tier3_df, ds.confirmation_111_specs, fw
    )
    m7_mask = (ds.confirmation_111_tier3_df["model_id"] == "M7").to_numpy()
    assert xu_rep.n_unsupported == int(np.sum(m7_mask))
    assert np.all(np.isnan(xu_rep.predictions[m7_mask]))
    assert np.all(np.isfinite(xu_rep.predictions[~m7_mask]))
    assert all(
        r == "gemma_shared_rms_post_ffn_norm_coupling" for r in xu_rep.unsupported_reasons.values()
    )


# ---------------------------------------------------------------------------
# 4. Composition & §10.1 Lower Bounds
# ---------------------------------------------------------------------------


def test_composition_embargo_and_section_10_1_lower_bounds() -> None:
    fw = EmbargoFirewall()
    obs = {
        "000": np.array([0.0, 0.0]),
        "100": np.array([0.2, -0.1]),
        "010": np.array([0.3, 0.2]),
        "001": np.array([0.1, 0.3]),
        "110": np.array([0.5, 0.1]),
        "101": np.array([0.7, 0.5]),  # I_GS = 0.7 - 0.2 - 0.1 + 0 = 0.4; 0.5 - (-0.1) - 0.3 = 0.3
        "011": np.array([0.6, 0.5]),  # I_ES = 0.6 - 0.3 - 0.1 = 0.2; 0.5 - 0.2 - 0.3 = 0.0
        "111": np.array([1.5, 0.9]),  # tau = 1.5 - 0.5 - 0.7 - 0.6 + 0.2 + 0.3 + 0.1 = 0.3
    }
    # Additive predictor has I_GS_pred = I_ES_pred = tau_pred = 0.
    pred_add = {
        "000": np.array([0.0, 0.0]),
        "100": np.array([0.2, -0.1]),
        "010": np.array([0.3, 0.2]),
        "001": np.array([0.1, 0.3]),
        "110": np.array([0.5, 0.1]),
        "101": np.array([0.3, 0.2]),
        "011": np.array([0.4, 0.5]),
        "111": np.array([0.6, 0.4]),
    }

    # Fail closed prior to unblinding.
    with pytest.raises(SealedTargetLeakageError):
        score_interaction_recovery(fw, observed_by_cell=obs, predicted_by_cell=pred_add)

    # Check §10.1 lower bounds with finite-precision eps & vector residual conversion.
    lb = compute_interaction_lower_bounds(
        obs,
        predicted_by_cell=pred_add,
        margin_eps=0.01,
        vector_residual_l2=0.005,
        lens_operator_norm=2.0,
    )
    # Effective eps = 0.01 + 2.0 * 0.005 = 0.02 -> 4*eps = 0.08, 8*eps = 0.16.
    assert abs(lb.effective_total_eps_nats - 0.02) < 1e-12
    assert abs(lb.per_pair_lower_bound_gs_4cell[0] - (0.4 - 0.08) / 4.0) < 1e-12
    assert abs(lb.per_pair_lower_bound_es_4cell[1] - 0.0) < 1e-12
    assert abs(lb.per_pair_lower_bound_cube_8cell[0] - (0.3 - 0.16) / 8.0) < 1e-12
    assert lb.gs_bound_satisfied is True
    assert lb.es_bound_satisfied is True
    assert lb.cube_bound_satisfied is True

    # Unblind and verify interaction recovery math.
    fw.unblind(
        frozen_forecast_sha256="a" * 64,
        checks_passed=36,
        checks_total=36,
        approval_id="UNIT_TEST_ONLY",
    )
    rec = score_interaction_recovery(fw, observed_by_cell=obs, predicted_by_cell=pred_add)
    assert rec.explanatory_label == "NON_BLIND_EXPLANATORY_ONLY"
    # Non-blind explanatory degree-2 error equals |tau_obs|.
    assert abs(rec.explanatory_nonblind_deg2_mae - rec.tau_observed_mae_vs_zero) < 1e-12


# ---------------------------------------------------------------------------
# 5. §13.3 Statistical Decision Engine, Verdicts, Holm, Null Tails & §11 Harm
# ---------------------------------------------------------------------------


def test_hierarchical_weighting_exact_equal_cluster_anchor_model_and_family_50_50() -> None:
    # Construct imbalanced fixture:
    #   cluster c0 has 2 quads (3 rotations each), cluster c1 has 1 quad (1 rotation).
    #   M3 (qwen) error on c0=0.10, c1=0.30 -> equal-cluster mean = 0.20 (raw mean would differ!).
    #   M4 (qwen) error on c0=0.40, c1=0.40 -> mean = 0.40.
    #   M7 (gemma) error on c0=0.90, c1=0.90 -> mean = 0.90.
    # Equal-model primary = (0.20 + 0.40 + 0.90) / 3 = 0.50.
    # 50/50 family-balanced = 0.5 * mean(0.20, 0.40) + 0.5 * 0.90 = 0.5 * 0.30 + 0.45 = 0.60!
    rows = []
    # M3 c0: 2 quads x 3 rotations = 6 rows, abs err = 0.10
    for q in ("q0", "q1"):
        for _r in range(3):
            rows.append(("M3", "qwen", "mid", "c0", q, 0.10, 0.0))
    # M3 c1: 1 quad x 1 rotation = 1 row, abs err = 0.30
    rows.append(("M3", "qwen", "mid", "c1", "q2", 0.30, 0.0))
    # M4 c0 & c1: abs err = 0.40
    rows.append(("M4", "qwen", "mid", "c0", "q0", 0.40, 0.0))
    rows.append(("M4", "qwen", "mid", "c1", "q2", 0.40, 0.0))
    # M7 c0 & c1: abs err = 0.90
    rows.append(("M7", "gemma", "mid", "c0", "q0", 0.90, 0.0))
    rows.append(("M7", "gemma", "mid", "c1", "q2", 0.90, 0.0))

    df = pd.DataFrame(
        rows,
        columns=[
            "model_id",
            "model_family",
            "anchor_id",
            "cluster_id",
            "quad_id",
            "y_true",
            "pred",
        ],
    )
    res = compute_hierarchical_mae(df, {"m": df["pred"].to_numpy()})
    assert abs(res.mae_by_model["M3"]["m"] - 0.20) < 1e-12
    assert abs(res.primary_mae_equal_model["m"] - 0.50) < 1e-12
    assert abs(res.sensitivity_mae_family_balanced["m"] - 0.60) < 1e-12


def test_section_13_3_verdict_classifier_all_branches_and_eps_floor() -> None:
    cfg = DecisionConfig()
    # 1. Strict PRACTICAL_GAIN_GE_10PCT (rel LB > 10% and abs gain >= 0.02 above eps_floor).
    v, sup, scr, strict, scale = classify_contrast_verdict(
        abs_gain_nats=0.05,
        abs_ci_low_nats=0.03,
        abs_ci_high_nats=0.07,
        reference_mae_nats=0.20,
        rel_gain=0.25,
        rel_ci_low=0.15,
        config=cfg,
    )
    assert v == ContrastVerdict.PRACTICAL_GAIN_GE_10PCT
    assert sup is False and scr is True and strict is True
    assert scale == "relative_and_absolute"

    # 2. STATISTICAL_GAIN_SCREEN: point >= 10% + LB > 0, but rel LB <= 10%.
    v, sup, scr, strict, _ = classify_contrast_verdict(
        abs_gain_nats=0.025,
        abs_ci_low_nats=0.005,
        abs_ci_high_nats=0.045,
        reference_mae_nats=0.20,
        rel_gain=0.125,
        rel_ci_low=0.025,
        config=cfg,
    )
    assert v == ContrastVerdict.STATISTICAL_GAIN_SCREEN
    assert scr is True and strict is False

    # 3. PRACTICAL_EQUIVALENCE: CI wholly inside [-0.01, +0.01].
    v, _, _, _, _ = classify_contrast_verdict(
        abs_gain_nats=0.002,
        abs_ci_low_nats=-0.004,
        abs_ci_high_nats=0.008,
        reference_mae_nats=0.20,
        rel_gain=0.01,
        rel_ci_low=-0.02,
        config=cfg,
    )
    assert v == ContrastVerdict.PRACTICAL_EQUIVALENCE

    # 4. INSUFFICIENT_PRECISION: CI crosses zero and extends outside [-0.01, +0.01].
    v, _, _, _, _ = classify_contrast_verdict(
        abs_gain_nats=0.005,
        abs_ci_low_nats=-0.015,
        abs_ci_high_nats=0.025,
        reference_mae_nats=0.20,
        rel_gain=0.025,
        rel_ci_low=-0.075,
        config=cfg,
    )
    assert v == ContrastVerdict.INSUFFICIENT_PRECISION

    # 5. Below eps_floor (0.005 nats): suppress relative MAE%, decline PRACTICAL_GAIN_GE_10PCT!
    v, sup, scr, strict, scale = classify_contrast_verdict(
        abs_gain_nats=0.003,
        abs_ci_low_nats=0.001,
        abs_ci_high_nats=0.015,
        reference_mae_nats=0.004,
        rel_gain=0.75,
        rel_ci_low=0.25,
        config=cfg,
    )
    assert sup is True
    assert scale == "absolute_nats_diff"
    assert strict is False
    assert v == ContrastVerdict.STATISTICAL_GAIN_SCREEN


def test_holm_step_down_empirical_null_floor_mde_and_section_11_harm_decision() -> None:
    # Holm-11 step-down.
    pvals = {f"cat_{i:02d}": (0.002 if i < 2 else 0.20) for i in range(11)}
    h = holm_step_down(pvals, alpha=0.05)
    assert h["family_size"] == 11
    assert h["n_rejected"] == 2
    assert h["rejected"]["cat_00"] is True
    assert h["rejected"]["cat_02"] is False

    # Empirical one-sided tail enforces >= 1,000 draws for Holm-11 and >= 200 for standard.
    with pytest.raises(ValueError, match="locked minimum is 1000"):
        empirical_one_sided_pvalue(0.05, np.linspace(0.1, 0.2, 200), family="holm11")
    with pytest.raises(ValueError, match="locked minimum is 200"):
        empirical_one_sided_pvalue(0.05, np.linspace(0.1, 0.2, 100), family="standard")

    emp = empirical_one_sided_pvalue(0.05, np.linspace(0.1, 0.2, 1000), family="holm11")
    assert abs(emp["pvalue"] - 1.0 / 1001.0) < 1e-12
    assert emp["can_resolve_holm11_first_step"] is True

    # Secondary metrics & discovery MDE analyzer.
    yt = np.linspace(-0.5, 0.5, 40)
    yp = 0.9 * yt + 0.01
    sec = compute_secondary_metrics(yt, yp)
    assert sec["spearman_r"] > 0.99
    assert sec["directional_accuracy_above_floor"] == 1.0

    disc_df = pd.DataFrame(
        {
            "model_id": ["M3"] * 28,
            "anchor_id": ["mid"] * 28,
            "cluster_id": [f"c{i % 14:02d}" for i in range(28)],
            "quad_id": [f"q{i:02d}" for i in range(28)],
            "y_true": np.linspace(0.1, 0.4, 28),
        }
    )
    mde = analyze_discovery_mde_precision(
        disc_df,
        candidate_oof_predictions=disc_df["y_true"].to_numpy() * 0.9,
        baseline_oof_predictions=np.zeros(28),
        refit_gain_samples=[0.20, 0.21, 0.19, 0.205, 0.195],
    )
    assert mde["n_discovery_clusters"] == 14
    assert mde["se_total_nats"] >= mde["se_fixed_fit_conditional_nats"]

    # §11 behavioral harm decomposition & noninferiority.
    harm_records = [
        {
            "cluster_id": f"cc_{i % 7}",
            "clean_p_f": 0.45,
            "clean_p_g": 0.25,
            "clean_p_u": 0.25,
            "edited_p_f": 0.34,
            "edited_p_g": 0.35,
            "edited_p_u": 0.255,
            "target_key": "F",
            "forward_kl_nats": 0.015,
            "factual_correct_clean": 1.0,
            "factual_correct_edited": 1.0,
        }
        for i in range(21)
    ]
    harm_rep = score_behavioral_harm_cohort(harm_records, config=HarmNoninferiorityConfig())
    assert harm_rep["max_raw_decomposition_err"] < 1e-14
    assert harm_rep["all_noninferiority_passed"] is True

    # §11 forecast-time action selection firewall (blocks post_edit_kl!) + post-unblinding scoring.
    fw = EmbargoFirewall()
    menu_bad = pd.DataFrame(
        {
            "item_id": ["i0", "i0"],
            "action_id": ["no_op", "edit_1"],
            "predicted_loss": [0.4, 0.2],
            "predicted_harm": [0.0, 0.02],
            "post_edit_kl": [0.0, 0.03],
        }
    )
    with pytest.raises(ForbiddenFeatureError):
        select_actions_from_forecasts(menu_bad, fw)

    menu_clean = menu_bad.drop(columns=["post_edit_kl"])
    chosen = select_actions_from_forecasts(menu_clean, fw, harm_limit=0.05)
    assert chosen["chosen_action_id"].iloc[0] == "edit_1"

    realized = pd.DataFrame(
        {
            "item_id": ["i0", "i0", "i1", "i1"],
            "cluster_id": ["c0", "c0", "c1", "c1"],
            "action_id": ["no_op", "edit_1", "no_op", "edit_1"],
            "realized_loss": [0.4, 0.15, 0.35, 0.20],
            "realized_harm": [0.0, 0.02, 0.0, 0.01],
        }
    )
    chosen_two = pd.DataFrame({"item_id": ["i0", "i1"], "chosen_action_id": ["edit_1", "edit_1"]})
    with pytest.raises(SealedTargetLeakageError):
        evaluate_action_decision_test(chosen_two, realized, fw)

    fw.unblind(
        frozen_forecast_sha256="b" * 64,
        checks_passed=36,
        checks_total=36,
        approval_id="UNIT_TEST_ONLY",
    )
    dec_eval = evaluate_action_decision_test(chosen_two, realized, fw, harm_limit=0.05)
    assert dec_eval["excess_loss_vs_oracle_feasible"]["mean"] == 0.0
    assert dec_eval["excess_loss_vs_noop"]["mean"] < 0.0
    assert dec_eval["harm_violation_rate"]["mean"] == 0.0


def test_simpler_model_tiebreak_prefers_parent_when_c_does_not_beat_both_parents() -> None:
    # Synthetic cluster data: B and C21 have identical strong MAE (0.08), A 0.22, base 0.35.
    rng = np.random.default_rng(42)
    rows = []
    for mid, fam in (("M3", "qwen"), ("M4", "qwen"), ("M7", "gemma")):
        for gi in range(14):
            y = 0.35 + 0.02 * rng.normal()
            rows.append((mid, fam, "mid", f"c{gi:02d}", f"q{gi:02d}", y))
    df = pd.DataFrame(
        rows, columns=["model_id", "model_family", "anchor_id", "cluster_id", "quad_id", "y_true"]
    )
    y = df["y_true"].to_numpy()
    preds = {
        "base": np.zeros_like(y),
        "A": y - 0.22,
        "B": y - 0.08,
        "C": y - 0.08 + 0.001 * rng.normal(size=len(y)),
    }
    # Fail closed when controls_passed is omitted (cannot qualify a winner without controls).
    rep_unverified = run_paired_cluster_bootstrap(
        df,
        preds,
        baseline_name="base",
        method_a_name="A",
        method_b_name="B",
        method_c_name="C",
        config=DecisionConfig(bootstrap_draws=2000),
    )
    assert (
        rep_unverified.methodology_decision["outcome"]
        == MethodologyOutcome.NO_METHOD_BEATS_BASELINES.value
    )
    assert set(rep_unverified.methodology_decision["unverified_control_methods"]) == {"A", "B", "C"}

    # With explicit verified controls_passed, simpler parent B wins over equivalent C.
    rep = run_paired_cluster_bootstrap(
        df,
        preds,
        baseline_name="base",
        method_a_name="A",
        method_b_name="B",
        method_c_name="C",
        config=DecisionConfig(bootstrap_draws=2000),
        controls_passed={"A": True, "B": True, "C": True},
    )
    assert rep.contrasts_equal_model["B_vs_C"].verdict == ContrastVerdict.PRACTICAL_EQUIVALENCE
    assert rep.methodology_decision["outcome"] == MethodologyOutcome.METHOD_B_WINS.value
    assert rep.methodology_decision["simpler_model_tiebreak_applied"] is True


# ---------------------------------------------------------------------------
# 6. Independent EvidenceAuditor Independence, Tamper Rejection & Anonymization
# ---------------------------------------------------------------------------


def test_evidence_auditor_has_zero_statistics_imports_and_catches_tampering_and_pii(
    tmp_path: Path,
) -> None:
    # Verify AST independence: auditor.py must NOT import analysis.statistics or method_*.
    auditor_src = (Path(__file__).resolve().parents[1] / "analysis" / "auditor.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(auditor_src)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert "causal_lenses.analysis.statistics" not in imported_modules
    assert not any(
        m.startswith("causal_lenses.predictors.method_") or m.endswith(".baselines")
        for m in imported_modules
    )

    # Anonymization scanner catches all banned identifier classes and passes clean text.
    clean_rep = scan_anonymization_bundle(
        {"README.md": "Blind intervention benchmark across 14 clusters and 3 MoE models.\n"}
    )
    assert clean_rep.passed is True
    assert len(clean_rep.findings) == 0

    leaky_bundle = tmp_path / "leaky"
    leaky_bundle.mkdir()
    (leaky_bundle / "notes.md").write_text(
        "Author: Jane Researcher\n"
        "Repo: https://github.com/example-org/private-project\n"
        "Fork: researcher_handle\n"
        "Path: /home/researcher/work/data\n"
        "Host: gcp-proj-123456 tpu-vm-01\n"
        "Secret: " + "ghp" + "_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456\n",
        encoding="utf-8",
    )
    dirty_rep = scan_anonymization_bundle(
        leaky_bundle,
        extra_banned_patterns={
            "author_name": r"\bJane\s+Researcher\b",
            "contributor_handle": r"\bresearcher_handle\b",
        },
    )
    assert dirty_rep.passed is False
    found_rules = {f.rule_name for f in dirty_rep.findings}
    assert {
        "author_name",
        "private_repo_url",
        "contributor_handle",
        "local_home_or_drive_path",
        "gcp_project_or_instance",
        "credential_or_secret",
    }.issubset(found_rules)


# ---------------------------------------------------------------------------
# 7. End-to-End Synthetic Benchmark Harness (Signal Regime & Pure-Null Regime)
# ---------------------------------------------------------------------------


def test_end_to_end_synthetic_benchmark_signal_regime_and_tamper_detection(tmp_path: Path) -> None:
    out_dir = tmp_path / "signal_run"
    result = run_synthetic_blind_benchmark(
        regime="additive_plus_interaction",
        output_dir=out_dir,
        pair_budget=64,
        bootstrap_draws=10_000,
        fitting_seeds=(0, 1, 2, 3, 4),
        seed=2027,
    )

    assert result["pre_unblinding_audit"]["passed"] is True
    assert result["independent_audit_csv"]["passed"] is True
    assert result["independent_audit_npz"]["passed"] is True
    assert result["anonymization_scan"]["passed"] is True

    # Verify B and C21 decisively beat strongest baseline (>10% simultaneous LB) and beat A!
    contrasts = result["primary_decision_report"]["contrasts_equal_model"]
    assert contrasts["B_vs_baseline"]["verdict"] == ContrastVerdict.PRACTICAL_GAIN_GE_10PCT.value
    assert contrasts["C_vs_baseline"]["verdict"] == ContrastVerdict.PRACTICAL_GAIN_GE_10PCT.value
    assert contrasts["A_vs_C"]["verdict"] == ContrastVerdict.STATISTICAL_LOSS.value
    assert result["primary_decision_report"]["methodology_decision"]["outcome"] in {
        MethodologyOutcome.METHOD_B_WINS.value,
        MethodologyOutcome.METHOD_C_WINS.value,
    }

    # Verify LOGO & LOMO ran cleanly across 14 clusters and 3 models.
    assert result["logo_sensitivity"]["n_clusters"] == 14
    assert len(result["lomo_sensitivity"]["models"]) == 3

    # Verify Xu switch-aware explicitly flagged M7 unsupported cells.
    assert result["xu_switch_support"]["n_unsupported"] > 0
    assert result["xu_switch_support"]["n_supported"] > 0

    # Verify Method A12 has exact zero predicted tau while C21/B have non-zero recovery diagnostics.
    assert result["blind_composites"]["method_a12"]["max_abs_predicted_tau"] < 1e-12
    assert result["interaction_lower_bounds"]["method_a12"]["gs_bound_satisfied"] is True
    assert result["interaction_lower_bounds"]["method_a12"]["cube_bound_satisfied"] is True

    # Tamper test: modifying a single byte in a frozen prediction manifest fails audit closed!
    pred_file = out_dir / "predictions" / "method_c21_dedup.json"
    pdata = json.loads(pred_file.read_text(encoding="utf-8"))
    pdata["predictions"][0] = float(pdata["predictions"][0]) + 0.01
    pred_file.write_text(json.dumps(pdata, indent=2), encoding="utf-8")

    auditor = CoreEvidenceAuditor()
    with pytest.raises(AuditVerificationError, match="SHA-256 mismatch"):
        auditor.verify_pre_unblinding_bundle(out_dir / "bundle_manifest.json", fail_closed=True)


def test_end_to_end_synthetic_benchmark_pure_null_regime(tmp_path: Path) -> None:
    out_dir = tmp_path / "null_run"
    result = run_synthetic_blind_benchmark(
        regime="pure_null_rotated",
        output_dir=out_dir,
        pair_budget=64,
        bootstrap_draws=10_000,
        fitting_seeds=(0, 1, 2, 3, 4),
        seed=2028,
    )

    assert result["pre_unblinding_audit"]["passed"] is True
    assert result["independent_audit_csv"]["passed"] is True
    assert result["independent_audit_npz"]["passed"] is True
    assert result["anonymization_scan"]["passed"] is True

    # Under pure aggregate-only linear outcome, ProjectedWholeWriteDeltaBaseline captures the
    # entire signal so NO learned Method A/B/C qualifies for a 10% gain over baseline!
    decision = result["primary_decision_report"]["methodology_decision"]
    assert decision["outcome"] == MethodologyOutcome.NO_METHOD_BEATS_BASELINES.value
    contrasts = result["primary_decision_report"]["contrasts_equal_model"]
    for cname in ("A_vs_baseline", "B_vs_baseline", "C_vs_baseline"):
        assert contrasts[cname]["verdict"] in {
            ContrastVerdict.PRACTICAL_EQUIVALENCE.value,
            ContrastVerdict.INSUFFICIENT_PRECISION.value,
            ContrastVerdict.STATISTICAL_LOSS.value,
        }


# ---------------------------------------------------------------------------
# 8. Additional Adversarial, Format, Shrinkage, Gradient & Veto Tests
# ---------------------------------------------------------------------------


def test_mlp_exact_zero_at_noop_and_analytical_gradient_matches_finite_diff() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, size=(20, 4))
    y = rng.normal(0.0, 0.5, size=(20,))
    d_in, h, alpha = 4, 5, 0.25
    theta = rng.normal(0.0, 0.3, size=d_in * h + h)

    def _loss_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        w1, w2 = CapacityMatchedMLPBaseline._unpack_params(th, d_in, h)
        h1 = np.tanh(x @ w1)
        err = h1 @ w2 - y
        n = len(y)
        loss = 0.5 * float(np.mean(err * err)) + 0.5 * alpha * float(np.dot(th, th)) / float(n)
        d_pred = err / float(n)
        g_w2 = h1.T @ d_pred + (alpha / float(n)) * w2
        g_w1 = x.T @ (np.outer(d_pred, w2) * (1.0 - h1 * h1)) + (alpha / float(n)) * w1
        return loss, np.concatenate([g_w1.ravel(), g_w2.ravel()])

    _, g_ana = _loss_and_grad(theta)
    eps = 1e-6
    g_num = np.zeros_like(theta)
    for i in range(len(theta)):
        e = np.zeros_like(theta)
        e[i] = eps
        g_num[i] = (_loss_and_grad(theta + e)[0] - _loss_and_grad(theta - e)[0]) / (2.0 * eps)
    assert np.max(np.abs(g_ana - g_num)) < 1e-7

    # Fitted MLP predicts exact 0.0 on an all-zero no-op feature row.
    w1, w2 = CapacityMatchedMLPBaseline._fit_single_mlp(
        x, y, hidden_dim=h, alpha=alpha, seed=0, max_iter=40
    )
    assert float((np.tanh(np.zeros((1, d_in)) @ w1) @ w2)[0]) == 0.0


def test_method_b_200_rotations_null_behavior_on_aggregate_only_signal() -> None:
    rng = np.random.default_rng(505)
    n_train, n_eval = 140, 70
    tr_groups = [f"tr_{i % 14:02d}" for i in range(n_train)]
    ev_groups = [f"ev_{i % 14:02d}" for i in range(n_eval)]
    block_dims = {"exp0": 10, "shared": 6}
    block_paths = {"exp0": "routed", "shared": "shared"}
    lenses = ("J", "R", "J++")
    proj_down = {
        lens: {b: rng.normal(0.0, 0.5, size=d) for b, d in block_dims.items()} for lens in lenses
    }
    tr_acts = {b: rng.normal(0.0, 0.5, size=(n_train, d)) for b, d in block_dims.items()}
    ev_acts = {b: rng.normal(0.0, 0.5, size=(n_eval, d)) for b, d in block_dims.items()}

    # Pure aggregate write target: invariant under orthogonal rotations!
    def _agg_target(acts: dict[str, np.ndarray]) -> np.ndarray:
        tot_j = sum(acts[b] @ proj_down["J"][b] for b in block_dims)
        tot_r = sum(acts[b] @ proj_down["R"][b] for b in block_dims)
        return 0.8 * tot_j + 0.4 * tot_r + rng.normal(0.0, 0.05, size=len(tot_j))

    rot_null = run_method_b_rotation_controls(
        train_delta_activations=tr_acts,
        eval_delta_activations=ev_acts,
        projected_down_by_lens=proj_down,
        block_path_labels=block_paths,
        train_targets=_agg_target(tr_acts),
        eval_targets=_agg_target(ev_acts),
        train_group_ids=tr_groups,
        eval_group_ids=ev_groups,
        n_rotations=200,
        ranking_mode="pooled",
        fitting_seeds=(0,),
        seed=506,
    )
    assert rot_null.n_draws == 200
    assert rot_null.max_write_invariance_err < 1e-11
    # Native basis has zero advantage over orthogonal rotations when signal is purely aggregate.
    assert rot_null.empirical_one_sided_pvalue > 0.05


def test_cross_family_inconsistency_and_control_failure_veto_lead_claim() -> None:
    rng = np.random.default_rng(99)
    rows = []
    for mid, fam in (("M3", "qwen"), ("M4", "qwen"), ("M7", "gemma")):
        for gi in range(14):
            rows.append((mid, fam, "mid", f"c{gi:02d}", f"q{gi:02d}", 0.50 + 0.01 * rng.normal()))
    df = pd.DataFrame(
        rows,
        columns=["model_id", "model_family", "anchor_id", "cluster_id", "quad_id", "y_true"],
    )
    y = df["y_true"].to_numpy()
    is_gemma = (df["model_family"] == "gemma").to_numpy()
    # Method B wins hugely on Qwen (err=0.05) but is WORSE than baseline on Gemma (err=0.55)!
    pred_b = np.where(is_gemma, y - 0.55, y - 0.05)
    preds = {
        "base": np.zeros_like(y),
        "A": y - 0.48,
        "B": pred_b,
        "C": pred_b,
    }
    rep = run_paired_cluster_bootstrap(
        df,
        preds,
        baseline_name="base",
        method_a_name="A",
        method_b_name="B",
        method_c_name="C",
        config=DecisionConfig(bootstrap_draws=2000),
        controls_passed={"A": True, "B": True, "C": True},
    )
    assert rep.methodology_decision["family_directional_consistency"]["B"] is False
    assert rep.methodology_decision["outcome"] == MethodologyOutcome.NO_METHOD_BEATS_BASELINES.value

    # Control-survival veto: even when B wins across both families, failing controls blocks lead.
    preds_both = {"base": np.zeros_like(y), "A": y - 0.48, "B": y - 0.05, "C": y - 0.48}
    rep_veto = run_paired_cluster_bootstrap(
        df,
        preds_both,
        baseline_name="base",
        method_a_name="A",
        method_b_name="B",
        method_c_name="C",
        config=DecisionConfig(bootstrap_draws=2000),
        controls_passed={"A": True, "B": False, "C": True},
    )
    assert (
        rep_veto.methodology_decision["outcome"]
        == MethodologyOutcome.NO_METHOD_BEATS_BASELINES.value
    )


def test_auditor_json_and_npz_reconstruction_and_bundle_failure_modes(tmp_path: Path) -> None:
    # Build minimal synthetic archive in JSON + NPZ formats and verify independent reconstruction.
    rng = np.random.default_rng(321)
    records = []
    for mid, fam in (("M3", "qwen"), ("M4", "qwen"), ("M7", "gemma")):
        for gi in range(14):
            cid = f"edit_{mid}_{gi:02d}"
            y = float(0.40 + 0.02 * rng.normal())
            records.append(
                {
                    "canonical_edit_id": cid,
                    "model_id": mid,
                    "model_family": fam,
                    "anchor_id": "mid",
                    "cluster_id": f"c{gi:02d}",
                    "quad_id": f"q{gi:02d}",
                    "y_true": y,
                }
            )
    df = pd.DataFrame(records)
    y = df["y_true"].to_numpy()
    preds = {
        "base": np.zeros_like(y),
        "A": y - 0.25,
        "B": y - 0.12,
        "C": y - 0.05,
    }
    ref = run_paired_cluster_bootstrap(
        df,
        preds,
        baseline_name="base",
        method_a_name="A",
        method_b_name="B",
        method_c_name="C",
        config=DecisionConfig(bootstrap_draws=2000),
        bootstrap_seed=4242,
    ).to_dict()

    # Write JSON outcomes + JSON predictions AND NPZ outcomes + NPZ predictions.
    out_json = tmp_path / "outcomes.json"
    out_json.write_text(json.dumps({"records": records}), encoding="utf-8")
    pred_json = tmp_path / "preds.json"
    pred_json.write_text(
        json.dumps(
            {
                "canonical_edit_ids": df["canonical_edit_id"].tolist(),
                "predictions_by_method": {k: v.tolist() for k, v in preds.items()},
            }
        ),
        encoding="utf-8",
    )
    out_npz = tmp_path / "outcomes.npz"
    np.savez(
        out_npz,
        canonical_edit_id=np.asarray(df["canonical_edit_id"].tolist(), dtype=str),
        model_id=np.asarray(df["model_id"].tolist(), dtype=str),
        model_family=np.asarray(df["model_family"].tolist(), dtype=str),
        anchor_id=np.asarray(df["anchor_id"].tolist(), dtype=str),
        cluster_id=np.asarray(df["cluster_id"].tolist(), dtype=str),
        quad_id=np.asarray(df["quad_id"].tolist(), dtype=str),
        y_true=df["y_true"].to_numpy(dtype=np.float64),
    )
    pred_npz = tmp_path / "preds.npz"
    np.savez(
        pred_npz,
        canonical_edit_ids=np.asarray(df["canonical_edit_id"].tolist(), dtype=str),
        **preds,
    )

    auditor = CoreEvidenceAuditor()
    res_json = auditor.independently_reconstruct_from_archive(
        outcomes_path=out_json,
        prediction_paths=pred_json,
        baseline_name="base",
        method_a_name="A",
        method_b_name="B",
        method_c_name="C",
        bootstrap_draws=2000,
        bootstrap_seed=4242,
        reference_report=ref,
        fail_closed=True,
    )
    assert res_json["passed"] is True

    res_npz = auditor.independently_reconstruct_from_archive(
        outcomes_path=out_npz,
        prediction_paths=pred_npz,
        baseline_name="base",
        method_a_name="A",
        method_b_name="B",
        method_c_name="C",
        bootstrap_draws=2000,
        bootstrap_seed=4242,
        reference_report=ref,
        fail_closed=True,
    )
    assert res_npz["passed"] is True

    # Tampered reference verdict must fail closed!
    bad_ref = json.loads(json.dumps(ref))
    bad_ref["contrasts_equal_model"]["C_vs_baseline"]["verdict"] = "PRACTICAL_EQUIVALENCE"
    with pytest.raises(AuditVerificationError, match="Verdict mismatch"):
        auditor.independently_reconstruct_from_archive(
            outcomes_path=out_json,
            prediction_paths=pred_json,
            baseline_name="base",
            method_a_name="A",
            method_b_name="B",
            method_c_name="C",
            bootstrap_draws=2000,
            bootstrap_seed=4242,
            reference_report=bad_ref,
            fail_closed=True,
        )

    # Bundle audit rejects Tier 4 predictor and undersized Holm-11 null receipt (< 1,000 draws).
    bdir = tmp_path / "bad_bundle"
    bdir.mkdir()
    (bdir / "keys.json").write_text(
        json.dumps({"canonical_edit_ids": ["e1", "e2"]}), encoding="utf-8"
    )
    (bdir / "exclusions.json").write_text(json.dumps({"exclusions": []}), encoding="utf-8")
    (bdir / "costs.json").write_text(
        json.dumps(
            {
                "cost_records": [
                    {
                        "predictor_name": "t4_diag",
                        "access_tier": "tier4_post_lock_diagnostic",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (bdir / "nulls.json").write_text(
        json.dumps(
            {
                "null_receipts": [
                    {
                        "receipt_id": "bad_holm11",
                        "family": "holm11",
                        "n_draws": 500,
                        "draws_sha256": "abc",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (bdir / "p_t4.json").write_text(
        json.dumps(
            {
                "predictor_name": "t4_diag",
                "access_tier": "tier4_post_lock_diagnostic",
                "split_registry_sha256": "0" * 64,
                "canonical_edit_ids": ["e1", "e2"],
                "predictions": [0.1, 0.2],
                "training_edit_count": 2,
            }
        ),
        encoding="utf-8",
    )
    bman = bdir / "bundle.json"
    bman.write_text(
        json.dumps(
            {
                "eligible_keys_file": "keys.json",
                "exclusions_file": "exclusions.json",
                "cost_records_file": "costs.json",
                "matched_null_receipts_file": "nulls.json",
                "prediction_manifests": [
                    {"predictor_name": "t4_diag", "file": "p_t4.json", "forecast_sha256": "0" * 64}
                ],
                "file_sha256": {},
            }
        ),
        encoding="utf-8",
    )
    bad_audit = auditor.verify_pre_unblinding_bundle(bman, fail_closed=False)
    assert bad_audit["passed"] is False
    joined = " | ".join(bad_audit["failures"])
    assert "Tier 4" in joined
    assert "500 draws < 1000" in joined


def test_method_c_dup_total_alters_ridge_shrinkage_and_pair_budget_cost_records(
    synth_signal_dataset,
) -> None:
    ds = synth_signal_dataset
    fw = EmbargoFirewall()
    mask = (ds.discovery_tier1_df["model_id"] == "M3") & (
        ds.discovery_tier1_df["anchor_id"] == "mid"
    )
    m3_df = ds.discovery_tier1_df.loc[mask].reset_index(drop=True)
    raw_idx = np.flatnonzero(mask.to_numpy())
    m3_specs = [ds.discovery_specs[i] for i in raw_idx.tolist()]
    m3_y = ds.discovery_targets[raw_idx]

    # At identical fixed lambda=1.0, duplicating totals changes ridge effective DOF & predictions.
    a12_fixed = MethodAPredictor(variant="a12", ridge_grid=(1.0,), fitting_seeds=(0,))
    a_dup_fixed = MethodCPredictor(
        variant="a_dup_total_control", ridge_grid=(1.0,), fitting_seeds=(0,)
    )
    s_a12 = a12_fixed.fit(m3_df, m3_y, m3_specs, fw)
    s_dup = a_dup_fixed.fit(m3_df, m3_y, m3_specs, fw)
    assert s_a12["numerical_rank"] == 12
    assert s_dup["numerical_rank"] == 12
    assert s_dup["effective_dof"] != pytest.approx(s_a12["effective_dof"], rel=1e-4)

    # Pair-budget cost record accounting across nested arms 14, 16, 32, 64.
    for budget in (14, 16, 32, 64):
        idx = select_nested_pair_budget_indices(m3_df, pair_budget=budget)
        sub_df = m3_df.iloc[idx].reset_index(drop=True)
        sub_specs = [m3_specs[i] for i in idx.tolist()]
        sub_y = m3_y[idx]
        pred = MethodCPredictor(
            variant="c21_dedup", pair_budget_arm=f"{budget}_pairs", fitting_seeds=(0,)
        )
        pred.fit(sub_df, sub_y, sub_specs, fw)
        assert pred.cost_record is not None
        assert pred.cost_record.distinct_pairs == budget
        assert pred.cost_record.distinct_connected_groups == 14
        assert pred.cost_record.unique_edited_labels == 6 * budget


# ---------------------------------------------------------------------------
# 9. Regression Tests for Round 1 Audit Findings (Zero Fail-Open / Zero Leak)
# ---------------------------------------------------------------------------


def test_extract_group_ids_refuses_pair_fallback_and_fixed_quota_refuses_pooled_columns(
    synth_signal_dataset,
) -> None:
    ds = synth_signal_dataset
    fw = EmbargoFirewall()
    mask = (ds.discovery_tier1_df["model_id"] == "M3") & (
        ds.discovery_tier1_df["anchor_id"] == "mid"
    )
    m3_df = ds.discovery_tier1_df.loc[mask].reset_index(drop=True)
    raw_idx = np.flatnonzero(mask.to_numpy())
    m3_specs = [ds.discovery_specs[i] for i in raw_idx.tolist()]
    m3_y = ds.discovery_targets[raw_idx]

    # Finding #2: Missing cluster_id without explicit group_ids must fail closed.
    no_cluster_df = m3_df.drop(columns=["cluster_id"])
    with pytest.raises(ValueError, match="Connected-component group IDs are required"):
        MethodAPredictor(variant="a12", fitting_seeds=(0,)).fit(no_cluster_df, m3_y, m3_specs, fw)

    # Finding #3: fixed_quota must NOT silently fall back to pooled B:* or B_rot:* columns.
    pooled_only_df = m3_df.drop(columns=[c for c in m3_df.columns if c.startswith("B_quota:")])
    with pytest.raises(KeyError, match="B_quota"):
        MethodBPredictor(variant="b12_signed", ranking_mode="fixed_quota", fitting_seeds=(0,)).fit(
            pooled_only_df, m3_y, m3_specs, fw
        )
    with pytest.raises(KeyError, match="B_rot_quota"):
        MethodBPredictor(
            variant="rotated_coordinates", ranking_mode="fixed_quota", fitting_seeds=(0,)
        ).fit(m3_df, m3_y, m3_specs, fw)


def test_random_group_controls_strictly_enforce_per_path_quotas() -> None:
    from causal_lenses.predictors.method_b import build_method_b_matrix_from_neuron_scores

    # 10 routed neurons (+1.0 each) and 4 shared neurons (ONLY 1 positive = +5.0, 3 zero).
    # Fixed quota (routed=6, shared=2) must pick exactly 6 routed (+6.0) + 1 shared (+5.0) = 11.0,
    # NEVER borrowing the unused shared slot to take a 7th routed neuron (+12.0)!
    row = np.array([1.0] * 10 + [5.0, 0.0, 0.0, 0.0], dtype=np.float64)
    scores = {lens: np.tile(row, (5, 1)) for lens in ("J", "R", "J++")}
    paths = ["routed"] * 10 + ["shared"] * 4
    nids = [f"r{i}" for i in range(10)] + [f"s{j}" for j in range(4)]

    x_rand_q, cols_q = build_method_b_matrix_from_neuron_scores(
        scores,
        paths,
        nids,
        ranking_mode="fixed_quota",
        k=8,
        routed_pos_quota=6,
        shared_pos_quota=2,
        routed_neg_quota=6,
        shared_neg_quota=2,
        random_group_seed=1234,
    )
    assert cols_q[0] == "B_rand_quota:J:pos_top"
    assert np.allclose(x_rand_q[:, 0], 11.0)
    assert np.allclose(x_rand_q[:, 1], 4.0)  # remaining 4 routed units = 4.0

    # Runner forwards quota in fixed_quota mode without errors.
    rng = np.random.default_rng(11)
    tr_s = {lens: rng.normal(0.0, 1.0, size=(28, 14)) for lens in ("J", "R", "J++")}
    ev_s = {lens: rng.normal(0.0, 1.0, size=(14, 14)) for lens in ("J", "R", "J++")}
    dist = run_method_b_random_group_controls(
        train_neuron_scores=tr_s,
        eval_neuron_scores=ev_s,
        path_labels=paths,
        neuron_ids=nids,
        train_targets=rng.normal(0.0, 0.5, size=28),
        eval_targets=rng.normal(0.0, 0.5, size=14),
        train_group_ids=[f"c{i % 7}" for i in range(28)],
        eval_group_ids=[f"e{i % 7}" for i in range(14)],
        n_draws=10,
        ranking_mode="fixed_quota",
        quota=(6, 2),
        fitting_seeds=(0,),
    )
    assert dist.n_draws == 10
    assert dist.ranking_mode == "fixed_quota"


def test_nested_ensemble_cv_has_zero_outer_validation_label_leakage(
    synth_signal_dataset,
) -> None:
    ds = synth_signal_dataset
    fw = EmbargoFirewall()
    mask = (ds.discovery_tier1_df["model_id"] == "M3") & (
        ds.discovery_tier1_df["anchor_id"] == "mid"
    )
    m3_df = ds.discovery_tier1_df.loc[mask].reset_index(drop=True)
    raw_idx = np.flatnonzero(mask.to_numpy())
    m3_specs = [ds.discovery_specs[i] for i in raw_idx.tolist()]
    m3_y = ds.discovery_targets[raw_idx].copy()
    groups = m3_df["cluster_id"].tolist()

    outer_folds = make_grouped_folds(groups, n_splits=5, seed=0)
    _, val0_idx = outer_folds[0]

    # Fit once on original labels, and once with outer fold 0's labels massively perturbed.
    ens1 = MethodCPredictor(variant="ensemble_val_weighted", n_splits=5, fitting_seeds=(0,))
    s1 = ens1.fit(m3_df, m3_y, m3_specs, fw)

    m3_y_perturbed = m3_y.copy()
    m3_y_perturbed[val0_idx] += 1000.0
    ens2 = MethodCPredictor(variant="ensemble_val_weighted", n_splits=5, fitting_seeds=(0,))
    s2 = ens2.fit(m3_df, m3_y_perturbed, m3_specs, fw)

    # Zero leakage: fold 0's tuned weight AND nested OOF predictions on val0_idx MUST be identical!
    assert s1["nested_fold_weights_a"][0] == s2["nested_fold_weights_a"][0]
    assert ens1._ensemble_oof_predictions is not None
    assert ens2._ensemble_oof_predictions is not None
    assert np.allclose(
        ens1._ensemble_oof_predictions[val0_idx],
        ens2._ensemble_oof_predictions[val0_idx],
        atol=1e-12,
    )


def test_baseline_selection_applies_0_01_nat_equivalence_simpler_model_tiebreak() -> None:
    fw = EmbargoFirewall()
    rng = np.random.default_rng(7)
    n = 70
    clusters = [f"c{i % 14:02d}" for i in range(n)]
    specs = [
        CanonicalInterventionSpec.from_moe_cell(
            model_revision="rev1",
            layer=22,
            token_position=-1,
            donor_id=f"d{i}",
            recipient_id=f"r{i}",
            cell_bits="100",
            split="discovery",
        )
        for i in range(n)
    ]
    # True target is tiny (~0.005) so ZeroChangeBaseline (dof=0) is within 0.01 nats of
    # ProjectedWholeWriteDeltaBaseline (dof~3), triggering the locked Gate 3 simpler tie-break!
    h_j = rng.normal(0.0, 0.006, size=n)
    df = pd.DataFrame(
        {
            "cluster_id": clusters,
            "pair_id": [f"p{i}" for i in range(n)],
            "cell_bits": ["100"] * n,
            "whole_write_delta_J": h_j,
            "whole_write_delta_R": rng.normal(0.0, 0.006, size=n),
            "whole_write_delta_J++": rng.normal(0.0, 0.006, size=n),
        }
    )
    y = h_j.copy()  # ProjectedWholeWrite gets ~0.000 MAE; ZeroChange gets ~0.0048 < 0.01 nats!
    sel = select_strongest_validation_baseline(
        [ZeroChangeBaseline(), ProjectedWholeWriteDeltaBaseline(fitting_seeds=(0,))],
        df,
        y,
        specs,
        fw,
        equivalence_tol_nats=0.01,
    )
    assert sel["min_cv_mae_baseline_name"] == "baseline_projected_whole_write"
    assert sel["selected_baseline_name"] == "baseline_zero_change"
    assert sel["simpler_model_tiebreak_applied"] is True


def test_harm_cohort_fails_closed_on_missing_endpoints_and_uses_simultaneous_bounds() -> None:
    # Missing forward_kl_nats and factual columns MUST NOT certify noninferiority!
    incomplete_records = [
        {
            "cluster_id": f"cc_{i % 7}",
            "clean_p_f": 0.45,
            "clean_p_g": 0.25,
            "clean_p_u": 0.25,
            "edited_p_f": 0.35,
            "edited_p_g": 0.35,
            "edited_p_u": 0.25,
            "target_key": "F",
        }
        for i in range(21)
    ]
    rep_inc = score_behavioral_harm_cohort(incomplete_records, config=HarmNoninferiorityConfig())
    assert rep_inc["all_noninferiority_passed"] is False
    assert rep_inc["noninferiority_status"] == "INCOMPLETE_UNVERIFIED"
    assert rep_inc["forward_kl_nats"] is None
    assert rep_inc["factual_accuracy_loss"] is None
    assert set(rep_inc["missing_damage_endpoints"]) == {
        "forward_kl_nats",
        "factual_accuracy_loss",
    }

    # Complete records use simultaneous upper 95% bounds >= pointwise upper bounds.
    rng = np.random.default_rng(19)
    complete_records = [
        {
            "cluster_id": f"cc_{i % 10}",
            "clean_p_f": 0.45,
            "clean_p_g": 0.25,
            "clean_p_u": 0.25,
            "edited_p_f": 0.35,
            "edited_p_g": 0.34 - 0.005 * float(i % 2),
            "edited_p_u": 0.25,
            "target_key": "F",
            "forward_kl_nats": 0.01 + 0.008 * float(rng.random()),
            "factual_correct_clean": 1.0,
            "factual_correct_edited": 1.0 if i % 10 != 0 else 0.99,
        }
        for i in range(30)
    ]
    rep_full = score_behavioral_harm_cohort(complete_records, config=HarmNoninferiorityConfig())
    assert rep_full["noninferiority_status"] == "VERIFIED_PASS"
    assert rep_full["all_noninferiority_passed"] is True
    assert rep_full["simultaneous_sup_t_critical"] > 0.0
    for ep in ("candidate_mass_drop", "forward_kl_nats", "factual_accuracy_loss"):
        assert rep_full[ep]["sim_upper_95"] >= rep_full[ep]["pointwise_ci_high"] - 1e-12


def test_auditor_rejects_omitted_checksums_and_omitted_forecast_sha256(tmp_path: Path) -> None:
    bdir = tmp_path / "incomplete_locks"
    bdir.mkdir()
    (bdir / "keys.json").write_text(json.dumps({"canonical_edit_ids": ["e1"]}), encoding="utf-8")
    (bdir / "excl.json").write_text(json.dumps({"exclusions": []}), encoding="utf-8")
    (bdir / "costs.json").write_text(
        json.dumps(
            {"cost_records": [{"predictor_name": "m_a", "access_tier": "tier1_clean_local"}]}
        ),
        encoding="utf-8",
    )
    (bdir / "nulls.json").write_text(
        json.dumps(
            {
                "null_receipts": [
                    {
                        "receipt_id": "std_200",
                        "family": "standard",
                        "n_draws": 200,
                        "draws_sha256": "a" * 64,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (bdir / "m_a.json").write_text(
        json.dumps(
            {
                "predictor_name": "m_a",
                "access_tier": "tier1_clean_local",
                "split_registry_sha256": "0" * 64,
                "canonical_edit_ids": ["e1"],
                "predictions": [0.1],
                "training_edit_count": 1,
            }
        ),
        encoding="utf-8",
    )
    # Empty file_sha256 AND omitted forecast_sha256 MUST fail closed!
    bman = bdir / "bundle.json"
    bman.write_text(
        json.dumps(
            {
                "eligible_keys_file": "keys.json",
                "exclusions_file": "excl.json",
                "cost_records_file": "costs.json",
                "matched_null_receipts_file": "nulls.json",
                "prediction_manifests": [{"predictor_name": "m_a", "file": "m_a.json"}],
                "file_sha256": {},
            }
        ),
        encoding="utf-8",
    )
    auditor = CoreEvidenceAuditor()
    res = auditor.verify_pre_unblinding_bundle(bman, fail_closed=False)
    assert res["passed"] is False
    joined = " | ".join(res["failures"])
    assert "Missing required SHA-256 lock" in joined
    assert "Missing or malformed mandatory forecast_sha256" in joined


def test_single_cluster_harm_two_way_decision_reconciliation_and_auditor_decision_check(
    tmp_path: Path,
) -> None:
    # 1. Single-cluster harm cohort MUST NOT certify VERIFIED_PASS (zero-width band guard).
    one_cluster_records = [
        {
            "cluster_id": "only_cc_0",
            "clean_p_f": 0.45,
            "clean_p_g": 0.25,
            "clean_p_u": 0.25,
            "edited_p_f": 0.35,
            "edited_p_g": 0.35,
            "edited_p_u": 0.25,
            "target_key": "F",
            "forward_kl_nats": 0.01,
            "factual_correct_clean": 1.0,
            "factual_correct_edited": 1.0,
        }
        for _ in range(5)
    ]
    rep_1c = score_behavioral_harm_cohort(one_cluster_records, config=HarmNoninferiorityConfig())
    assert rep_1c["n_clusters"] == 1
    assert rep_1c["noninferiority_status"] == "INCOMPLETE_UNVERIFIED"
    assert rep_1c["all_noninferiority_passed"] is False
    assert rep_1c["simultaneous_sup_t_critical"] is None
    assert rep_1c["candidate_mass_drop"]["sim_upper_95"] is None

    # 2. evaluate_action_decision_test reconciles chosen items against realized outcomes both ways.
    fw = EmbargoFirewall()
    fw.unblind(
        frozen_forecast_sha256="c" * 64,
        checks_passed=36,
        checks_total=36,
        approval_id="UNIT_TEST_ONLY",
    )
    chosen_two = pd.DataFrame(
        {"item_id": ["i0", "i_missing"], "chosen_action_id": ["edit_1", "no_op"]}
    )
    realized_one = pd.DataFrame(
        {
            "item_id": ["i0", "i0"],
            "cluster_id": ["c0", "c0"],
            "action_id": ["no_op", "edit_1"],
            "realized_loss": [0.4, 0.2],
            "realized_harm": [0.0, 0.01],
        }
    )
    with pytest.raises(KeyError, match="missing realized outcomes"):
        evaluate_action_decision_test(chosen_two, realized_one, fw)

    # 3. EvidenceAuditor catches tampered methodology_decision outcome / winning_method!
    rng = np.random.default_rng(707)
    records = [
        {
            "canonical_edit_id": f"e_{mid}_{gi:02d}",
            "model_id": mid,
            "model_family": fam,
            "anchor_id": "mid",
            "cluster_id": f"c{gi:02d}",
            "quad_id": f"q{gi:02d}",
            "y_true": float(0.45 + 0.01 * rng.normal()),
        }
        for mid, fam in (("M3", "qwen"), ("M4", "qwen"), ("M7", "gemma"))
        for gi in range(14)
    ]
    df = pd.DataFrame(records)
    y = df["y_true"].to_numpy()
    preds = {"base": np.zeros_like(y), "A": y - 0.30, "B": y - 0.15, "C": y - 0.05}
    ref = run_paired_cluster_bootstrap(
        df,
        preds,
        baseline_name="base",
        method_a_name="A",
        method_b_name="B",
        method_c_name="C",
        config=DecisionConfig(bootstrap_draws=1000),
        bootstrap_seed=707,
        controls_passed={"A": True, "B": True, "C": True},
    ).to_dict()
    assert ref["methodology_decision"]["outcome"] == "METHOD_C_WINS"

    out_json = tmp_path / "out.json"
    out_json.write_text(json.dumps({"records": records}), encoding="utf-8")
    pred_json = tmp_path / "pred.json"
    pred_json.write_text(
        json.dumps(
            {
                "canonical_edit_ids": df["canonical_edit_id"].tolist(),
                "predictions_by_method": {k: v.tolist() for k, v in preds.items()},
            }
        ),
        encoding="utf-8",
    )
    bad_ref = json.loads(json.dumps(ref))
    bad_ref["methodology_decision"]["winning_method"] = "B"
    bad_ref["methodology_decision"]["outcome"] = "METHOD_B_WINS"

    auditor = CoreEvidenceAuditor()
    with pytest.raises(AuditVerificationError, match="Methodology outcome mismatch"):
        auditor.independently_reconstruct_from_archive(
            outcomes_path=out_json,
            prediction_paths=pred_json,
            baseline_name="base",
            method_a_name="A",
            method_b_name="B",
            method_c_name="C",
            bootstrap_draws=1000,
            bootstrap_seed=707,
            controls_passed={"A": True, "B": True, "C": True},
            reference_report=bad_ref,
            fail_closed=True,
        )
