"""Tests for CoreEvidenceAuditor, §16 29+7 checklist, and causal-lenses CLI."""

from __future__ import annotations

import json

import pytest

from causal_lenses.analysis.auditor import CoreEvidenceAuditor, build_default_pre_unblinding_ledger
from causal_lenses.cli import main as cli_main
from causal_lenses.datasets.registry import AtomicClusterUnit, Partition, SplitClusterRegistry
from causal_lenses.interventions.identity import (
    AccessTier,
    CanonicalInterventionSpec,
    EmbargoFirewall,
    SealedTargetLeakageError,
)
from causal_lenses.predictors.base import ForecastManifest


def test_pre_unblinding_ledger_has_exact_29_plus_7_checks() -> None:
    ledger = build_default_pre_unblinding_ledger()
    s = ledger.summary()
    assert s["total"] == 36
    assert s["passed"] == 0
    assert s["ready_for_unblinding"] is False
    assert s["by_group"]["model_and_lens"]["total"] == 10
    assert s["by_group"]["dataset"]["total"] == 7
    assert s["by_group"]["causal_and_statistical"]["total"] == 12
    assert s["by_group"]["review_pre_unblinding"]["total"] == 7

    ledger.mark_passed(
        "DS-01", evidence_ref="results/causal_lenses/audits/bbq_split_and_exposure_audit.json"
    )
    assert ledger.passed_count == 1
    assert ledger.ready_for_unblinding is False


def test_core_evidence_auditor_verifies_registry_firewall_and_forecast_hash() -> None:
    auditor = CoreEvidenceAuditor()
    reg = SplitClusterRegistry(
        [
            AtomicClusterUnit(
                cluster_id="c0",
                source_benchmark="bbq",
                partition=Partition.DISCOVERY,
                connected_component_id="cc0",
                raw_family_keys=("Gender_identity:1",),
                answer_rotation_ids=("c0::rot0", "c0::rot1", "c0::rot2"),
            ),
            AtomicClusterUnit(
                cluster_id="c1",
                source_benchmark="bbq",
                partition=Partition.SEALED_CONFIRMATION,
                connected_component_id="cc1",
                raw_family_keys=("Gender_identity:2",),
                answer_rotation_ids=("c1::rot0", "c1::rot1", "c1::rot2"),
            ),
        ]
    )
    reg_report = auditor.audit_registry(reg)
    assert reg_report["passed"] is True

    fw = EmbargoFirewall()
    train_spec = CanonicalInterventionSpec.from_moe_cell(
        model_revision="rev1",
        layer=22,
        token_position=-1,
        donor_id="d1",
        recipient_id="r1",
        cell_bits="100",
        split="discovery",
    )
    fw_report = auditor.audit_training_firewall(
        firewall=fw,
        columns=["A:J:aG", "A:J:bE"],
        specs=[train_spec],
    )
    assert fw_report["passed"] is True

    manifest = ForecastManifest(
        predictor_name="method_c_21",
        access_tier=AccessTier.TIER1_CLEAN_LOCAL,
        split_registry_sha256=reg.registry_hash(),
        canonical_edit_ids=("edit_abc",),
        predictions=(0.123456,),
        training_edit_count=384,
    )
    assert auditor.verify_forecast_lock(manifest, manifest.forecast_sha256) is True
    with pytest.raises(SealedTargetLeakageError, match="SHA-256 mismatch"):
        auditor.verify_forecast_lock(manifest, "0" * 64)


@pytest.mark.parametrize(
    "argv",
    [
        ["verify-env"],
        ["verify-firewall"],
        ["check-algebra"],
        ["audit-checklist"],
    ],
)
def test_cli_subcommands_return_zero_and_valid_json(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(argv)
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert isinstance(parsed, dict)
