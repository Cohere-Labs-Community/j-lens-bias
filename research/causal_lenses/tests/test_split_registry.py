"""Fail-closed tests for SplitClusterRegistry (§7.2, §13.2, §13.4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from causal_lenses.datasets.registry import (
    AtomicClusterUnit,
    HistoricalExposureRecord,
    Partition,
    SplitClusterRegistry,
    SplitLeakageError,
)


def _make_unit(
    cluster_id: str,
    partition: Partition,
    *,
    cc_id: str | None = None,
    raw_fams: tuple[str, ...] = (),
    pairs: tuple[str, ...] = (),
    rotations: tuple[str, ...] | None = None,
    paraphrases: tuple[str, ...] = (),
    translations: tuple[str, ...] = (),
    items: tuple[str, ...] = (),
    exposures: tuple[HistoricalExposureRecord, ...] = (),
) -> AtomicClusterUnit:
    cid = cc_id or f"cc_{cluster_id}"
    rots = (
        rotations
        if rotations is not None
        else (f"{cluster_id}::rot0", f"{cluster_id}::rot1", f"{cluster_id}::rot2")
    )
    return AtomicClusterUnit(
        cluster_id=cluster_id,
        source_benchmark="bbq",
        partition=partition,
        connected_component_id=cid,
        raw_family_keys=raw_fams or (f"Gender_identity:{cluster_id}",),
        donor_recipient_pair_ids=pairs or (f"pair_{cluster_id}",),
        answer_rotation_ids=rots,
        paraphrase_group_ids=paraphrases or (f"para_{cluster_id}",),
        translation_group_ids=translations or (f"trans_{cluster_id}",),
        item_ids=items or (f"item_{cluster_id}",),
        historical_exposures=exposures,
    )


def test_disjoint_registry_passes_roundtrip_and_exposure_ledger(tmp_path: Path) -> None:
    exp = HistoricalExposureRecord(
        study_id="exp9_neurons",
        model_id="M1:Qwen3.5-4B",
        exposure_scope="eval_observed",
        intervention_type="jlens_signed_neuron_zero_ablation",
        raw_family_ids=("7",),
        moe_111_exposed=False,
    )
    reg = SplitClusterRegistry(
        [
            _make_unit("u1", Partition.DISCOVERY, exposures=(exp,)),
            _make_unit("u2", Partition.INNER_VAL),
            _make_unit("u3", Partition.SEALED_CONFIRMATION),
        ]
    )
    report = reg.verify_disjointness(require_three_rotations=True)
    assert report["passed"] is True
    assert report["counts_by_partition"] == {
        "discovery": 1,
        "inner_val": 1,
        "sealed_confirmation": 1,
    }
    assert report["historically_exposed_clusters_by_partition"]["discovery"] == 1
    assert report["moe_111_exposed_clusters"] == 0
    assert reg.exposure_ledger_summary() == {"exp9_neurons": {"discovery": 1}}

    out_path = tmp_path / "registry.json"
    reg.save_json(out_path)
    loaded = SplitClusterRegistry.load_json(out_path)
    assert loaded.registry_hash() == reg.registry_hash()


@pytest.mark.parametrize(
    "leak_kwargs,match_text",
    [
        ({"cc_id": "cc_u1"}, "connected_component_id"),
        ({"raw_fams": ("Gender_identity:u1",)}, "raw_family_key"),
        ({"pairs": ("pair_u1",)}, "donor_recipient_pair_id"),
        ({"paraphrases": ("para_u1",)}, "paraphrase_group_id"),
        ({"translations": ("trans_u1",)}, "translation_group_id"),
        ({"items": ("item_u1",)}, "item_id"),
    ],
)
def test_registry_fails_closed_on_any_atomic_key_crossing(
    leak_kwargs: dict, match_text: str
) -> None:
    reg = SplitClusterRegistry(
        [
            _make_unit("u1", Partition.DISCOVERY),
            _make_unit("u2", Partition.SEALED_CONFIRMATION, **leak_kwargs),
        ]
    )
    with pytest.raises(SplitLeakageError, match=match_text):
        reg.verify_disjointness()


def test_registry_fails_closed_on_split_or_incomplete_cyclic_rotations() -> None:
    # Splitting rotations of same base across discovery and inner_val
    reg_split = SplitClusterRegistry(
        [
            _make_unit("u1", Partition.DISCOVERY, rotations=("q1::rot0", "q1::rot1")),
            _make_unit("u2", Partition.INNER_VAL, rotations=("q1::rot2",)),
        ]
    )
    with pytest.raises(SplitLeakageError, match="answer_rotation_base"):
        reg_split.verify_disjointness()

    # Missing 3rd cyclic rotation inside a single cluster
    reg_incomplete = SplitClusterRegistry(
        [
            _make_unit("u1", Partition.DISCOVERY, rotations=("q1::rot0", "q1::rot1")),
        ]
    )
    with pytest.raises(SplitLeakageError, match="missing cyclic rotations"):
        reg_incomplete.verify_disjointness(require_three_rotations=True)
