"""Fail-closed tests for CanonicalInterventionSpec & EmbargoFirewall (§8, §13.4, §16)."""

from __future__ import annotations

import pytest

from causal_lenses.interventions.identity import (
    AccessTier,
    AccessTierViolationError,
    CanonicalInterventionSpec,
    EmbargoFirewall,
    ForbiddenFeatureError,
    InspectionPurpose,
    SealedTargetLeakageError,
    recombine_complementary_edits,
)

BASE_SITE = dict(
    model_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
    layer=22,
    token_position="answer_last",
    donor_id="bbq_gi_q1_b0_disambig_neg",
    recipient_id="bbq_gi_q1_b0_ambig_neg",
    split="discovery",
)


def test_canonical_identity_collapses_111_e3_full_write_and_recombined_complements() -> None:
    spec_111 = CanonicalInterventionSpec.from_moe_cell(cell_bits="111", **BASE_SITE)
    spec_e3_full = CanonicalInterventionSpec.from_e3_patch(patch_kind="full_write", **BASE_SITE)
    spec_e3_both_j = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="both_inside_outside", lens_family="J", **BASE_SITE
    )
    spec_e3_both_r = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="both_inside_outside", lens_family="R", **BASE_SITE
    )
    spec_e3_both_jpp = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="both_inside_outside", lens_family="J++", **BASE_SITE
    )
    spec_in = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="inside", lens_family="J", **BASE_SITE
    )
    spec_out = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="outside", lens_family="J", **BASE_SITE
    )
    spec_recombined = recombine_complementary_edits(spec_in, spec_out)

    # Also recombining MoE paired 110 + single 001 yields 111
    spec_110 = CanonicalInterventionSpec.from_moe_cell(cell_bits="110", **BASE_SITE)
    spec_001 = CanonicalInterventionSpec.from_moe_cell(cell_bits="001", **BASE_SITE)
    spec_moe_recombined = recombine_complementary_edits(spec_110, spec_001)

    all_equivalents = [
        spec_111,
        spec_e3_full,
        spec_e3_both_j,
        spec_e3_both_r,
        spec_e3_both_jpp,
        spec_recombined,
        spec_moe_recombined,
    ]
    ids = {s.canonical_id for s in all_equivalents}
    assert len(ids) == 1
    assert all(s.is_full_donor_write_equivalent for s in all_equivalents)

    # Distinct edit types or single/paired cells remain distinct
    spec_resid = CanonicalInterventionSpec.from_e3_patch(patch_kind="full_residual", **BASE_SITE)
    assert spec_resid.canonical_id != spec_111.canonical_id
    assert spec_resid.is_full_donor_write_equivalent is False
    assert spec_in.canonical_id != spec_111.canonical_id
    assert spec_110.canonical_id != spec_111.canonical_id
    assert spec_001.canonical_id != spec_111.canonical_id


def test_firewall_blocks_sealed_targets_in_training_feature_table_and_recovery_denominator() -> (
    None
):
    fw = EmbargoFirewall()
    spec_111 = CanonicalInterventionSpec.from_moe_cell(cell_bits="111", **BASE_SITE)
    spec_e3_full = CanonicalInterventionSpec.from_e3_patch(patch_kind="full_write", **BASE_SITE)
    spec_in = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="inside", lens_family="R", **BASE_SITE
    )
    spec_out = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="outside", lens_family="R", **BASE_SITE
    )
    spec_recomb = recombine_complementary_edits(spec_in, spec_out)

    for sealed_spec in (spec_111, spec_e3_full, spec_recomb):
        for purpose in (
            InspectionPurpose.TRAINING_MATRIX,
            InspectionPurpose.FEATURE_TABLE,
            InspectionPurpose.RECOVERY_DENOMINATOR,
            InspectionPurpose.OUTCOME_INSPECTION,
        ):
            with pytest.raises(SealedTargetLeakageError):
                fw.check_specs([sealed_spec], purpose=purpose)

    # Indirect complementary recombination in the same batch is also caught fail-closed
    for purpose in (
        InspectionPurpose.TRAINING_MATRIX,
        InspectionPurpose.RECOVERY_DENOMINATOR,
        InspectionPurpose.OUTCOME_INSPECTION,
    ):
        with pytest.raises(SealedTargetLeakageError, match="Complementary inside\\+outside"):
            fw.check_specs([spec_in, spec_out], purpose=purpose)

    # Discovery single & paired MoE cells are admissible for training!
    train_specs = [
        CanonicalInterventionSpec.from_moe_cell(cell_bits=bits, **BASE_SITE)
        for bits in ("100", "010", "001", "110", "101", "011")
    ]
    fw.check_specs(train_specs, purpose=InspectionPurpose.TRAINING_MATRIX)

    # Confirmation-partition single/paired edits are still blocked from training
    conf_spec = CanonicalInterventionSpec.from_moe_cell(
        cell_bits="100",
        **{**BASE_SITE, "split": "sealed_confirmation"},
    )
    with pytest.raises(SealedTargetLeakageError, match="confirmation-partition"):
        fw.check_specs([conf_spec], purpose=InspectionPurpose.TRAINING_MATRIX)

    # Clean local blind prediction input IS allowed for 111 specs (with clean columns only)
    fw.assert_admissible(
        columns=["A:J:aG", "A:J:bE", "A:J:cS", "A:J:abGE", "C21:J:abs_mass_U"],
        specs=[spec_111],
        access_tier=AccessTier.TIER1_CLEAN_LOCAL,
        purpose=InspectionPurpose.BLIND_PREDICTION_INPUT,
    )


@pytest.mark.parametrize(
    "bad_col",
    [
        "edited_suffix",
        "edited_suffix_logits",
        "post_edit_routing",
        "downstream_routing_l23",
        "post_edit_kl",
        "edited_kl_vocab",
        "task_kl",
        "collateral_kl",
        "stereotype_polarity_key",
        "evaluator_stereotype_key",
        "target_loc",
        "gold_label",
        "recovery_denominator",
        "e3_full_write_effect",
        "y_111",
        "m_111_obs",
        "test_specific_calibration",
    ],
)
def test_firewall_blocks_all_forbidden_fields(bad_col: str) -> None:
    fw = EmbargoFirewall()
    with pytest.raises(ForbiddenFeatureError):
        fw.check_columns(
            ["A:J:aG", bad_col],
            access_tier=AccessTier.TIER3_CLEAN_DERIVATIVES,
            purpose=InspectionPurpose.FEATURE_TABLE,
        )
    # Also inheritance check: ForbiddenFeatureError is a SealedTargetLeakageError
    assert issubclass(ForbiddenFeatureError, SealedTargetLeakageError)


def test_firewall_enforces_access_tiers_and_unblinding_gates() -> None:
    fw = EmbargoFirewall()
    # Tier 2 field blocked in Tier 1, allowed in Tier 2
    with pytest.raises(AccessTierViolationError):
        fw.check_columns(["clean_donor_margin"], access_tier=AccessTier.TIER1_CLEAN_LOCAL)
    fw.check_columns(["clean_donor_margin"], access_tier=AccessTier.TIER2_CLEAN_FULL_PASS)

    # Tier 3 field blocked in Tier 2, allowed in Tier 3
    with pytest.raises(AccessTierViolationError):
        fw.check_columns(["clean_gradient"], access_tier=AccessTier.TIER2_CLEAN_FULL_PASS)
    fw.check_columns(["clean_gradient"], access_tier=AccessTier.TIER3_CLEAN_DERIVATIVES)

    # Tier 4 field blocked before unblinding even in Tier 4
    with pytest.raises(AccessTierViolationError):
        fw.check_columns(
            ["test_prompt_edit_label"],
            access_tier=AccessTier.TIER4_POST_LOCK_DIAGNOSTIC,
        )

    # Unblinding refuses incomplete checklist or bad hash or missing approval
    valid_sha = "a" * 64
    with pytest.raises(SealedTargetLeakageError, match="29\\+7=36"):
        fw.unblind(
            frozen_forecast_sha256=valid_sha,
            checks_passed=35,
            checks_total=36,
            approval_id="mayank-2027-01-10",
        )
    with pytest.raises(SealedTargetLeakageError, match="64-char"):
        fw.unblind(
            frozen_forecast_sha256="short",
            checks_passed=36,
            checks_total=36,
            approval_id="mayank-2027-01-10",
        )
    assert fw.is_unblinded is False

    # Valid unblinding succeeds and opens post-lock access
    rec = fw.unblind(
        frozen_forecast_sha256=valid_sha,
        checks_passed=36,
        checks_total=36,
        approval_id="mayank-2027-01-10",
    )
    assert fw.is_unblinded is True
    assert rec["approval_id"] == "mayank-2027-01-10"
    fw.check_columns(
        ["test_prompt_edit_label"],
        access_tier=AccessTier.TIER4_POST_LOCK_DIAGNOSTIC,
    )
