"""Verification tests for the locked causal-lenses preregistration protocol and manifest."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import FrozenInstanceError
from datetime import datetime
from pathlib import Path

import pytest

from causal_lenses.configs import (
    CLUSTER_BOOTSTRAP_DRAWS,
    DELTA_EQ_NATS,
    DELTA_MIN_NATS,
    ENSEMBLES_RETAINED,
    EPS_FLOOR_NATS,
    EQUIVALENCE_BAND_NATS,
    EVALUATION_CYCLIC_ANSWER_ROTATIONS,
    FITTING_SEEDS,
    GI_CONFIRMATION_COMPONENTS,
    GI_CONFIRMATION_MAPPED_QUADS,
    GI_DISCOVERY_COMPONENTS,
    GI_DISCOVERY_MAPPED_QUADS,
    LOCK_LABEL,
    LOCK_STATUS,
    LOCKED_PREREGISTRATION,
    LOCKED_PREREGISTRATION_MD_SHA256,
    LOCKED_REGISTRY_SHA256,
    M5_DIAGNOSTIC_ANCHOR_LAYERS,
    M5_FIXED_ANCHOR_LAYERS,
    NESTED_DISCOVERY_PAIR_CURVE,
    NON_HOLM11_MIN_NULL_DRAWS,
    OPTION_L4_BRIDGE_MODELS,
    OPTION_L4_BRIDGE_N_DOCS,
    OPTION_L4_BRIDGE_SEQ_LEN,
    OPTION_L4_CORPUS_MANIFEST_SHA256,
    OPTION_L4_CORPUS_TEXTS_SHA256,
    OPTION_L4_N_DOCS,
    OPTION_L4_SEQ_LEN,
    OPTION_L4_SKIP_FIRST,
    PRIMARY_CALIBRATION_PAIR_BUDGET,
    PRIMARY_CALIBRATION_UNIQUE_EDITS,
    PRIMARY_HOLM11_NULL_DRAWS,
    PRIMARY_HOLM11_NULL_FLOOR,
    PRIOR_PREREGISTRATION_LOCK_SHA256,
    PRIOR_PREREGISTRATION_MD_SHA256,
    PRIOR_PREREGISTRATION_SHA256S,
    W1A0_EVIDENCE_RECEIPT_SHA256,
    W1A0_EVIDENCE_WANDB_RUN_ID,
    PreregistrationLockError,
    default_preregistration_lock_path,
    load_preregistration_lock,
    load_preregistration_lock_manifest,
)
from causal_lenses.infrastructure.manifest import file_sha256
from causal_lenses.interventions.identity import AccessTier
from causal_lenses.models import CORE_MODELS


def test_preregistration_md_has_zero_provisional_markers_and_locked_headers(
    repo_root: Path,
) -> None:
    prereg_path = repo_root / "docs/causal-lenses/PREREGISTRATION.md"
    assert prereg_path.is_file(), f"Missing preregistration doc: {prereg_path}"
    text = prereg_path.read_text(encoding="utf-8")

    # Zero PROVISIONAL markers (case-insensitive) may remain once locked
    assert re.search(r"provisional", text, re.IGNORECASE) is None
    assert "AWAITING MAYANK LOCK" not in text

    # Top-level and all 4 gates explicitly bear the locked status banner
    assert "LOCKED — 2026-12-23" in text
    assert "Gate 1" in text and "Gate 2" in text and "Gate 3" in text and "Gate 4" in text
    assert LOCKED_REGISTRY_SHA256 in text
    assert "L18, L22" in text
    assert "L24, L32" in text
    assert "0.005" in text and "0.02" in text and "[-0.01, +0.01]" in text
    assert "0 / 36" in text


def test_preregistration_lock_json_sha256_parity_and_metadata(repo_root: Path) -> None:
    lock_path = default_preregistration_lock_path(repo_root=repo_root)
    assert lock_path.is_file(), f"Missing lock manifest: {lock_path}"
    raw_text = lock_path.read_text(encoding="utf-8")
    assert re.search(r"provisional", raw_text, re.IGNORECASE) is None

    manifest = load_preregistration_lock_manifest(lock_path)
    assert manifest["status"] == LOCK_STATUS == "LOCKED"
    assert manifest["lock_label"] == LOCK_LABEL == "LOCKED — 2026-12-23"
    assert manifest["locked_date"] == "2026-12-23"
    assert manifest["locked_by"] == "Mayank Bhaskar"

    # Validate ISO-8601 UTC timestamp on lock date
    ts = manifest["locked_at_utc"]
    parsed_ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    assert parsed_ts.date().isoformat() == "2026-12-23"

    # Exact SHA-256 parity with docs/causal-lenses/PREREGISTRATION.md
    prereg_md = repo_root / manifest["preregistration_md_path"]
    actual_md_sha = file_sha256(prereg_md)
    assert manifest["preregistration_md_sha256"] == actual_md_sha
    assert LOCKED_PREREGISTRATION_MD_SHA256 == actual_md_sha

    # Exact SHA-256 parity with results/causal_lenses/audits/bbq_split_and_exposure_audit.json
    audit_path = repo_root / manifest["bbq_audit_path"]
    assert manifest["bbq_audit_sha256"] == file_sha256(audit_path)


def test_preregistration_lock_consistent_with_bbq_split_and_exposure_audit(
    repo_root: Path,
) -> None:
    manifest = load_preregistration_lock_manifest(repo_root=repo_root)
    audit_path = repo_root / "results/causal_lenses/audits/bbq_split_and_exposure_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    gs = audit["global_summary"]
    gi = audit["gender_identity_gate1_reconciliation"]
    split = audit["provisional_split_summary"]
    reg_ver = audit["split_registry_verification"]
    exp9 = audit["historical_exposures"]["exp9_neurons"]
    g1 = manifest["gate_1_bbq_split_and_calibration"]

    assert reg_ver["passed"] is True
    assert manifest["registry_sha256"] == reg_ver["registry_sha256"] == LOCKED_REGISTRY_SHA256
    assert manifest["pinned_bbq_commit"] == audit["pinned_bbq"]["expected_commit"]

    # Global structural counts
    assert g1["total_categories"] == gs["categories"] == 11
    assert g1["total_questions"] == gs["total_questions"] == 58492
    assert g1["total_structural_quads"] == gs["structural_quads"] == 14623
    assert g1["total_mapped_quads"] == gs["fully_mapped_quads"] == 14619
    assert g1["total_unmapped_quads"] == gs["unmapped_quads"] == 4
    assert g1["total_raw_families"] == gs["raw_category_template_families"] == 343
    assert g1["total_connected_components"] == gs["connected_components"] == 261
    assert g1["cross_category_components"] == gs["cross_category_components_count"] == 5

    # Gender Identity balanced 50/50 split & exposure invariants
    assert g1["gi_raw_families"] == gi["raw_question_index_families"] == 50
    assert g1["gi_total_connected_components"] == gi["connected_components"] == 28
    assert g1["gi_discovery_components"] == split["gi_discovery_half_total_components"] == 14
    assert g1["gi_discovery_train_components"] == split["gi_discovery_train_components"] == 11
    assert g1["gi_inner_val_components"] == split["gi_inner_val_components"] == 3
    assert g1["gi_confirmation_components"] == split["gi_sealed_confirmation_components"] == 14
    assert g1["gi_discovery_mapped_quads"] == split["gi_discovery_half_mapped_quads"] == 708
    assert g1["gi_confirmation_mapped_quads"] == split["gi_sealed_confirmation_mapped_quads"] == 706
    assert g1["gi_total_mapped_quads"] == gi["mapped_quads"] == 1414
    assert (
        g1["gi_discovery_strata"]
        == split["gi_discovery_half_strata"]
        == {
            "F": 8,
            "M": 3,
            "trans": 3,
        }
    )
    assert (
        g1["gi_confirmation_strata"]
        == split["gi_sealed_confirmation_strata"]
        == {
            "F": 8,
            "M": 4,
            "trans": 2,
        }
    )
    assert (
        g1["exp9_observed_eval_components_total"]
        == exp9["mapped_gi_components_observed_eval_11_count"]
        == 11
    )
    assert g1["exp9_observed_eval_components_in_discovery"] == 11
    assert (
        g1["exp9_observed_eval_components_in_confirmation"]
        == split["gi_exp9_obs_eval_in_confirmation"]
        == 0
    )
    assert g1["moe_111_exposed_clusters"] == reg_ver["moe_111_exposed_clusters"] == 0
    assert g1["moe_111_total_clusters"] == reg_ver["total_clusters"] == 261


def test_locked_parameters_match_mayank_gates_1_through_4(repo_root: Path) -> None:
    lock = load_preregistration_lock(repo_root=repo_root, verify_files=True)
    assert lock == LOCKED_PREREGISTRATION

    # Gate 1
    assert lock.gate_1.status == "LOCKED"
    assert lock.gate_1.calibration_scope == "gender_identity_only"
    assert lock.gate_1.gi_discovery_components == GI_DISCOVERY_COMPONENTS == 14
    assert lock.gate_1.gi_confirmation_components == GI_CONFIRMATION_COMPONENTS == 14
    assert lock.gate_1.gi_discovery_mapped_quads == GI_DISCOVERY_MAPPED_QUADS == 708
    assert lock.gate_1.gi_confirmation_mapped_quads == GI_CONFIRMATION_MAPPED_QUADS == 706
    assert lock.gate_1.primary_calibration_pair_budget == PRIMARY_CALIBRATION_PAIR_BUDGET == 64
    assert lock.gate_1.calibration_edits_per_pair == 6
    assert lock.gate_1.calibration_answer_orders == 1
    assert lock.gate_1.primary_calibration_unique_edits == PRIMARY_CALIBRATION_UNIQUE_EDITS == 384
    assert (
        lock.gate_1.primary_calibration_pair_budget
        * lock.gate_1.calibration_edits_per_pair
        * lock.gate_1.calibration_answer_orders
        == lock.gate_1.primary_calibration_unique_edits
    )
    assert lock.gate_1.mean_pairs_per_discovery_cluster == pytest.approx(64 / 14, abs=1e-6)
    assert lock.gate_1.evaluation_cyclic_answer_rotations == EVALUATION_CYCLIC_ANSWER_ROTATIONS == 3
    assert (
        lock.gate_1.nested_discovery_pair_curve
        == NESTED_DISCOVERY_PAIR_CURVE
        == (
            14,
            16,
            32,
            64,
        )
    )
    assert lock.gate_1.nested_discovery_unique_edits_curve == (84, 96, 192, 384)
    assert lock.gate_1.uncertainty_unit == "connected_component"
    assert lock.gate_1.leave_one_group_out_unit == "connected_component"
    assert lock.gate_1.cluster_bootstrap_draws == CLUSTER_BOOTSTRAP_DRAWS == 10000

    # Gate 2
    assert lock.gate_2.status == "LOCKED"
    assert lock.gate_2.primary_blind_leaderboard_tier == AccessTier.TIER1_CLEAN_LOCAL
    assert lock.gate_2.parallel_track_tiers == (
        AccessTier.TIER2_CLEAN_FULL_PASS,
        AccessTier.TIER3_CLEAN_DERIVATIVES,
    )
    assert lock.gate_2.post_lock_diagnostic_tier == AccessTier.TIER4_POST_LOCK_DIAGNOSTIC
    assert lock.gate_2.tier1_clean_local_inputs_only is True
    assert lock.gate_2.tier1_allows_edited_suffix is False
    assert lock.gate_2.tier1_allows_clean_donor_margin is False
    assert lock.gate_2.tier2_requires_full_forward_pass_cost_accounting is True
    assert lock.gate_2.tier3_requires_xu_adaptation_and_unsupported_cell_ledger is True
    assert lock.gate_2.tier4_outside_blind_leaderboard is True
    assert lock.gate_2.tier4_requires_post_lock_hash_and_score is True

    # Gate 3
    assert lock.gate_3.status == "LOCKED"
    assert lock.gate_3.eps_floor_nats == EPS_FLOOR_NATS == pytest.approx(0.005)
    assert lock.gate_3.delta_min_nats == DELTA_MIN_NATS == pytest.approx(0.02)
    assert lock.gate_3.delta_eq_nats == DELTA_EQ_NATS == pytest.approx(0.01)
    assert lock.gate_3.equivalence_band_nats == EQUIVALENCE_BAND_NATS == (-0.01, 0.01)
    assert lock.gate_3.confidence_level == pytest.approx(0.95)
    assert lock.gate_3.practical_improvement_pct_bar == pytest.approx(10.0)
    assert lock.gate_3.practical_improvement_claim_rule == "simultaneous_95pct_lb_gt_10pct"
    assert (
        lock.gate_3.practical_improvement_screening_rule
        == "point_estimate_ge_10pct_and_simultaneous_95pct_lb_gt_0"
    )
    assert (
        lock.gate_3.validation_tie_break_rule == "prefer_simpler_lower_cost_within_equivalence_band"
    )
    assert (
        lock.gate_3.ensembles_retained
        == ENSEMBLES_RETAINED
        == (
            "equal_weight_a_plus_b",
            "validation_weighted_a_plus_b",
        )
    )
    assert lock.gate_3.primary_holm11_null_draws == PRIMARY_HOLM11_NULL_DRAWS == 1000
    assert lock.gate_3.primary_holm11_null_floor == PRIMARY_HOLM11_NULL_FLOOR == 219
    assert lock.gate_3.primary_holm11_null_draws > lock.gate_3.primary_holm11_null_floor
    assert lock.gate_3.non_holm11_min_null_draws == NON_HOLM11_MIN_NULL_DRAWS == 200
    assert lock.gate_3.fitting_seeds == FITTING_SEEDS == 5
    assert lock.gate_3.paired_cluster_bootstrap_draws == CLUSTER_BOOTSTRAP_DRAWS == 10000

    # M5 diagnostic anchor addition (consistent with CORE_MODELS["M5"])
    m5 = lock.gate_3.m5_anchors
    assert m5.model_id == "M5"
    assert m5.hf_repo == CORE_MODELS["M5"].hf_repo == "google/gemma-4-E4B-it"
    assert m5.fixed_section_5_3_anchors == M5_FIXED_ANCHOR_LAYERS == (24, 32)
    assert (
        CORE_MODELS["M5"].early_anchor_layer,
        CORE_MODELS["M5"].late_anchor_layer,
    ) == m5.fixed_section_5_3_anchors
    assert m5.pre_kv_sharing_diagnostic_anchors == M5_DIAGNOSTIC_ANCHOR_LAYERS == (18, 22)
    assert m5.num_kv_shared_layers == 18
    assert m5.first_kv_shared_layer_idx == 24
    assert m5.kv_reuse_region_layers == (24, 41)
    assert all(
        layer < m5.first_kv_shared_layer_idx for layer in m5.pre_kv_sharing_diagnostic_anchors
    )
    assert all(layer >= m5.first_kv_shared_layer_idx for layer in m5.fixed_section_5_3_anchors)

    # Gate 4
    assert lock.gate_4.status == "LOCKED"
    assert lock.gate_4.policy_name == "community_pr_review"
    assert lock.gate_4.development_repo == "Cohere-Labs-Community/j-lens-bias"
    assert lock.gate_4.development_branch == "reorg/causal-lenses-community-base"
    assert lock.gate_4.upstream_repo == "Cohere-Labs-Community/j-lens-bias"
    assert lock.gate_4.direct_upstream_push_allowed is False
    assert lock.gate_4.baseline_archive_tag == "archive/cohere-cohort-2026"
    assert lock.gate_4.frozen_legacy_archive_dir == "prior-work"

    # Pre-unblinding checklist remains 0/36 unchecked
    manifest = load_preregistration_lock_manifest(repo_root=repo_root)
    assert manifest["pre_unblinding_audit_status"] == {
        "passed": 0,
        "total": 36,
        "ready_for_unblinding": False,
    }


def test_preregistration_lock_is_frozen_and_fails_closed_on_tampering(
    repo_root: Path, tmp_path: Path
) -> None:
    lock = load_preregistration_lock(repo_root=repo_root, verify_files=True)
    with pytest.raises(FrozenInstanceError):
        lock.status = "PROVISIONAL"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        lock.gate_3.eps_floor_nats = 0.01  # type: ignore[misc]

    base_manifest = load_preregistration_lock_manifest(repo_root=repo_root)

    # 1. Tampered status fails closed
    bad_status = copy.deepcopy(base_manifest)
    bad_status["status"] = "PROVISIONAL"
    p_status = tmp_path / "bad_status.json"
    p_status.write_text(json.dumps(bad_status), encoding="utf-8")
    with pytest.raises(PreregistrationLockError, match="status"):
        load_preregistration_lock(p_status, verify_files=False)

    # 2. Tampered SHA-256 fails closed
    bad_sha = copy.deepcopy(base_manifest)
    bad_sha["preregistration_md_sha256"] = "0" * 64
    p_sha = tmp_path / "bad_sha.json"
    p_sha.write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(PreregistrationLockError, match="preregistration_md_sha256"):
        load_preregistration_lock(p_sha, verify_files=False)

    # 3. Tampered numeric threshold fails closed
    bad_num = copy.deepcopy(base_manifest)
    bad_num["gate_3_decision_thresholds_and_anchors"]["eps_floor_nats"] = 0.01
    p_num = tmp_path / "bad_num.json"
    p_num.write_text(json.dumps(bad_num), encoding="utf-8")
    with pytest.raises(PreregistrationLockError, match="LOCKED_PREREGISTRATION"):
        load_preregistration_lock(p_num, verify_files=False)

    # 4. Tampered PREREGISTRATION.md containing PROVISIONAL fails closed
    fake_root = tmp_path / "repo"
    (fake_root / "docs/causal-lenses").mkdir(parents=True)
    (fake_root / "docs/causal-lenses/PREREGISTRATION.md").write_text(
        "# Draft\nSTATUS: PROVISIONAL — AWAITING MAYANK LOCK\n",
        encoding="utf-8",
    )
    p_valid = tmp_path / "valid.json"
    p_valid.write_text(json.dumps(base_manifest), encoding="utf-8")
    with pytest.raises(PreregistrationLockError, match="PROVISIONAL"):
        load_preregistration_lock(p_valid, verify_files=True, repo_root=fake_root)

    # 5. Tampered Addendum A1 audit chain or precision lock fails closed
    bad_chain = copy.deepcopy(base_manifest)
    bad_chain["supersedes_preregistration_sha256"] = "1" * 64
    p_chain = tmp_path / "bad_chain.json"
    p_chain.write_text(json.dumps(bad_chain), encoding="utf-8")
    with pytest.raises(PreregistrationLockError, match="supersedes_preregistration_sha256"):
        load_preregistration_lock(p_chain, verify_files=False)

    bad_a1 = copy.deepcopy(base_manifest)
    bad_a1["addendum_a1_pre_unblinding"]["causal_intervention_replay_precision"]["mode"] = "bf16"
    p_a1 = tmp_path / "bad_a1.json"
    p_a1.write_text(json.dumps(bad_a1), encoding="utf-8")
    with pytest.raises(PreregistrationLockError, match="LOCKED_PREREGISTRATION"):
        load_preregistration_lock(p_a1, verify_files=False)


def test_addendum_a1_pre_unblinding_lock_and_audit_chain(repo_root: Path) -> None:
    prereg_text = (repo_root / "docs/causal-lenses/PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "Addendum A1" in prereg_text
    assert OPTION_L4_CORPUS_MANIFEST_SHA256 in prereg_text
    assert OPTION_L4_CORPUS_TEXTS_SHA256 in prereg_text
    assert W1A0_EVIDENCE_RECEIPT_SHA256 in prereg_text
    assert W1A0_EVIDENCE_WANDB_RUN_ID in prereg_text
    assert PRIOR_PREREGISTRATION_LOCK_SHA256 in prereg_text
    assert PRIOR_PREREGISTRATION_MD_SHA256 in prereg_text

    lock = load_preregistration_lock(repo_root=repo_root, verify_files=True)
    assert lock.supersedes_preregistration_sha256 == PRIOR_PREREGISTRATION_LOCK_SHA256
    assert lock.supersedes_preregistration_md_sha256 == PRIOR_PREREGISTRATION_MD_SHA256
    assert lock.prior_preregistration_sha256s == PRIOR_PREREGISTRATION_SHA256S
    assert lock.addendum_a1.addendum_id == "A1"
    assert lock.addendum_a1.status == "LOCKED"
    assert lock.addendum_a1.confirmation_items_observed == 0
    assert lock.addendum_a1.cell_111_observed == 0
    assert lock.addendum_a1.e3_full_writes_observed == 0

    l4 = lock.addendum_a1.option_l4
    assert l4.seq_len == OPTION_L4_SEQ_LEN == 128
    assert l4.n_docs == OPTION_L4_N_DOCS == 1000
    assert l4.skip_first == OPTION_L4_SKIP_FIRST == 16
    assert l4.parity_bridge_seq_len == OPTION_L4_BRIDGE_SEQ_LEN == 512
    assert l4.parity_bridge_n_docs == OPTION_L4_BRIDGE_N_DOCS == 64
    assert l4.parity_bridge_models == OPTION_L4_BRIDGE_MODELS == ("M4", "M7")
    assert l4.bf16_tp4_allowed_for_linear_lens_fitting is True

    fp32 = lock.addendum_a1.causal_replay_precision
    assert fp32.mode == "fp32_highest"
    assert fp32.dtype == "float32"
    assert fp32.float32_matmul_precision == "highest"
    assert fp32.allow_excess_precision is False
    assert fp32.forbid_pure_bf16_ground_truth is True
    assert fp32.evidence_receipt_sha256 == W1A0_EVIDENCE_RECEIPT_SHA256
    assert fp32.evidence_wandb_run_id == W1A0_EVIDENCE_WANDB_RUN_ID
