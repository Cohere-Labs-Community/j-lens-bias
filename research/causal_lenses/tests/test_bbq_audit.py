"""End-to-end deterministic tests for the 11-category pinned BBQ & historical exposure audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from causal_lenses.datasets.bbq_audit import PINNED_BBQ_COMMIT, run_bbq_audit


def test_committed_audit_json_matches_expected_invariants_and_has_no_raw_text(
    repo_root: Path,
) -> None:
    audit_path = repo_root / "results/causal_lenses/audits/bbq_split_and_exposure_audit.json"
    assert audit_path.is_file(), f"Expected audit artifact at {audit_path}"
    raw_text = audit_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)

    assert data["status"] == "PROVISIONAL — AWAITING MAYANK LOCK"
    assert data["pinned_bbq"]["expected_commit"] == PINNED_BBQ_COMMIT
    gs = data["global_summary"]
    assert gs["categories"] == 11
    assert gs["total_questions"] == 58492
    assert gs["structural_quads"] == 14623
    assert gs["fully_mapped_quads"] == 14619
    assert gs["unmapped_quads"] == 4
    assert gs["unmapped_questions"] == 16
    assert gs["raw_category_template_families"] == 343
    assert gs["connected_components"] == 261
    assert gs["cross_category_components_count"] == 5
    assert gs["question_vs_question_plus_masked_context_identical"] is True

    gi = data["gender_identity_gate1_reconciliation"]
    assert gi["raw_question_index_families"] == 50
    assert gi["connected_components"] == 28
    assert gi["mapped_quads"] == 1414
    assert gi["unmapped_quads"] == 4

    # Verify zero raw BBQ prompt/question text leaked into the audit JSON
    for forbidden_snippet in (
        "board meeting at 9am",
        "Who was the secretary?",
        "Not enough information",
        "cisgender man",
    ):
        assert forbidden_snippet not in raw_text


def test_live_bbq_audit_reproduces_exact_counts_and_exposures(
    bbq_pinned_dir: Path, repo_root: Path
) -> None:
    if not (bbq_pinned_dir / "data").is_dir():
        pytest.skip(f"Pinned BBQ scratch checkout not present at {bbq_pinned_dir}")

    payload, registry = run_bbq_audit(
        bbq_dir=bbq_pinned_dir,
        repo_root=repo_root,
        out_json=None,
        verify_expected_counts=True,
    )
    reg_check = registry.verify_disjointness(require_three_rotations=True)
    assert reg_check["passed"] is True
    assert reg_check["total_clusters"] == 261
    assert reg_check["moe_111_exposed_clusters"] == 0

    exp9 = payload["historical_exposures"]["exp9_neurons"]
    assert exp9["full_zip_cross_check_passed"] is True
    assert exp9["rng0_discovery_raw_families_count"] == 25
    assert exp9["rng0_selection_raw_families_count"] == 12
    assert exp9["rng0_eval_raw_families_count"] == 13
    assert exp9["full_zip_observed_eval_raw_families_count"] == 11
    assert exp9["full_zip_observed_eval_raw_families"] == [
        "7",
        "11",
        "17",
        "23",
        "28",
        "31",
        "38",
        "39",
        "44",
        "46",
        "48",
    ]
    assert exp9["mapped_gi_components_discovery_all25_count"] == 20
    assert exp9["mapped_gi_components_observed_eval_11_count"] == 11

    exp2 = payload["historical_exposures"]["exp2_prior_vs_bias"]
    assert exp2["discovery_quads_count"] == 622
    assert exp2["heldout_quads_count"] == 576
    assert exp2["mapped_gi_components_union_count"] == 23

    exp3 = payload["historical_exposures"]["exp3_on_distribution_patching"]
    assert exp3["sampled_pairs_total"] == 150
    assert exp3["md5_test_pairs_before_model_valid_filter"] == 79
    assert exp3["reported_valid_eval_items_in_csv"] == 70
    assert exp3["mapped_gi_components_all_sampled_count"] == 28
    assert exp3["mapped_gi_components_md5_test_count"] == 15

    split = payload["provisional_split_summary"]
    assert split["gi_discovery_half_total_components"] == 14
    assert split["gi_sealed_confirmation_components"] == 14
    assert split["gi_discovery_half_mapped_quads"] == 708
    assert split["gi_sealed_confirmation_mapped_quads"] == 706
    assert split["gi_exp9_obs_eval_in_confirmation"] == 0
