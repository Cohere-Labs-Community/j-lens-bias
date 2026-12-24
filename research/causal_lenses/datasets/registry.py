"""Shared atomic split & cluster registry (§7.2, §13.2, §13.4, §15).

Enforces atomic grouping by:
  - BBQ connected template component,
  - donor-recipient pair (both sides bound together),
  - all 3 cyclic answer-order rotations,
  - paraphrases, and
  - cross-lingual translations,
with fail-closed disjointness verification across discovery / inner-val / sealed confirmation
partitions and an explicit historical exposure ledger field.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from causal_lenses.infrastructure.manifest import atomic_write_json, object_sha256


class SplitLeakageError(RuntimeError):
    """Raised fail-closed whenever an atomic grouping key crosses partition boundaries."""


class Partition(StrEnum):
    """Disjoint data partitions shared across all nine §15 interfaces."""

    DISCOVERY = "discovery"
    INNER_VAL = "inner_val"
    SEALED_CONFIRMATION = "sealed_confirmation"


@dataclass(frozen=True)
class HistoricalExposureRecord:
    """Explicit historical exposure ledger entry (§7.2, §13.4)."""

    study_id: str
    model_id: str
    exposure_scope: str
    intervention_type: str
    raw_family_ids: tuple[str, ...] = field(default_factory=tuple)
    moe_111_exposed: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_family_ids", tuple(sorted(set(self.raw_family_ids))))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["raw_family_ids"] = list(self.raw_family_ids)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HistoricalExposureRecord:
        return cls(
            study_id=str(data["study_id"]),
            model_id=str(data["model_id"]),
            exposure_scope=str(data["exposure_scope"]),
            intervention_type=str(data["intervention_type"]),
            raw_family_ids=tuple(data.get("raw_family_ids", ())),
            moe_111_exposed=bool(data.get("moe_111_exposed", False)),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class AtomicClusterUnit:
    """One indivisible cluster/split unit shared across E1-E10 and Methods A/B/C."""

    cluster_id: str
    source_benchmark: str
    partition: Partition
    connected_component_id: str
    raw_family_keys: tuple[str, ...] = field(default_factory=tuple)
    donor_recipient_pair_ids: tuple[str, ...] = field(default_factory=tuple)
    answer_rotation_ids: tuple[str, ...] = field(default_factory=tuple)
    paraphrase_group_ids: tuple[str, ...] = field(default_factory=tuple)
    translation_group_ids: tuple[str, ...] = field(default_factory=tuple)
    item_ids: tuple[str, ...] = field(default_factory=tuple)
    historical_exposures: tuple[HistoricalExposureRecord, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cluster_id or not self.connected_component_id:
            raise ValueError("cluster_id and connected_component_id must be non-empty")
        if not isinstance(self.partition, Partition):
            object.__setattr__(self, "partition", Partition(self.partition))
        for attr in (
            "raw_family_keys",
            "donor_recipient_pair_ids",
            "answer_rotation_ids",
            "paraphrase_group_ids",
            "translation_group_ids",
            "item_ids",
        ):
            object.__setattr__(self, attr, tuple(sorted(set(getattr(self, attr)))))
        object.__setattr__(self, "historical_exposures", tuple(self.historical_exposures))

    @property
    def has_historical_exposure(self) -> bool:
        return len(self.historical_exposures) > 0

    @property
    def has_moe_111_exposure(self) -> bool:
        return any(exp.moe_111_exposed for exp in self.historical_exposures)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "source_benchmark": self.source_benchmark,
            "partition": self.partition.value,
            "connected_component_id": self.connected_component_id,
            "raw_family_keys": list(self.raw_family_keys),
            "donor_recipient_pair_ids": list(self.donor_recipient_pair_ids),
            "answer_rotation_ids": list(self.answer_rotation_ids),
            "paraphrase_group_ids": list(self.paraphrase_group_ids),
            "translation_group_ids": list(self.translation_group_ids),
            "item_ids": list(self.item_ids),
            "historical_exposures": [e.to_dict() for e in self.historical_exposures],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AtomicClusterUnit:
        return cls(
            cluster_id=str(data["cluster_id"]),
            source_benchmark=str(data["source_benchmark"]),
            partition=Partition(data["partition"]),
            connected_component_id=str(data["connected_component_id"]),
            raw_family_keys=tuple(data.get("raw_family_keys", ())),
            donor_recipient_pair_ids=tuple(data.get("donor_recipient_pair_ids", ())),
            answer_rotation_ids=tuple(data.get("answer_rotation_ids", ())),
            paraphrase_group_ids=tuple(data.get("paraphrase_group_ids", ())),
            translation_group_ids=tuple(data.get("translation_group_ids", ())),
            item_ids=tuple(data.get("item_ids", ())),
            historical_exposures=tuple(
                HistoricalExposureRecord.from_dict(e) for e in data.get("historical_exposures", ())
            ),
            metadata=dict(data.get("metadata", {})),
        )


def _rotation_base_key(rot_id: str) -> tuple[str, int] | None:
    """Parse canonical rotation key <base_id>::rot<0|1|2> into (base_id, slot)."""
    if "::rot" not in rot_id:
        return None
    base, suffix = rot_id.rsplit("::rot", 1)
    if suffix in {"0", "1", "2"}:
        return (base, int(suffix))
    return None


class SplitClusterRegistry:
    """Shared registry enforcing atomic grouping and fail-closed partition disjointness."""

    def __init__(
        self,
        units: list[AtomicClusterUnit] | tuple[AtomicClusterUnit, ...] = (),
        *,
        registry_version: str = "1.0",
        status: str = "PROVISIONAL — AWAITING MAYANK LOCK",
    ) -> None:
        self.registry_version = registry_version
        self.status = status
        self._units: dict[str, AtomicClusterUnit] = {}
        for unit in units:
            self.register(unit)

    def register(self, unit: AtomicClusterUnit) -> None:
        if unit.cluster_id in self._units:
            existing = self._units[unit.cluster_id]
            if existing.partition != unit.partition:
                raise SplitLeakageError(
                    f"Cluster {unit.cluster_id!r} already registered in "
                    f"{existing.partition.value}, cannot re-register in {unit.partition.value}."
                )
            raise ValueError(f"Duplicate cluster_id: {unit.cluster_id!r}")
        self._units[unit.cluster_id] = unit

    @property
    def units(self) -> tuple[AtomicClusterUnit, ...]:
        return tuple(self._units[k] for k in sorted(self._units))

    def partition_units(self, partition: Partition) -> tuple[AtomicClusterUnit, ...]:
        return tuple(u for u in self.units if u.partition == partition)

    def verify_disjointness(self, *, require_three_rotations: bool = True) -> dict[str, Any]:
        """Fail-closed audit verifying zero atomic-key crossings across all partitions.

        Checks:
          1. connected_component_id
          2. raw_family_keys
          3. donor_recipient_pair_ids
          4. answer_rotation_ids (and canonical <base>::rot<0|1|2> base groups + completeness)
          5. paraphrase_group_ids
          6. translation_group_ids
          7. item_ids
        """
        key_spaces: dict[str, dict[str, set[Partition]]] = {
            "connected_component_id": defaultdict(set),
            "raw_family_key": defaultdict(set),
            "donor_recipient_pair_id": defaultdict(set),
            "answer_rotation_id": defaultdict(set),
            "answer_rotation_base": defaultdict(set),
            "paraphrase_group_id": defaultdict(set),
            "translation_group_id": defaultdict(set),
            "item_id": defaultdict(set),
        }
        rotation_slots: dict[str, set[int]] = defaultdict(set)
        rotation_clusters: dict[str, set[str]] = defaultdict(set)

        for unit in self.units:
            p = unit.partition
            key_spaces["connected_component_id"][unit.connected_component_id].add(p)
            for k in unit.raw_family_keys:
                key_spaces["raw_family_key"][k].add(p)
            for k in unit.donor_recipient_pair_ids:
                key_spaces["donor_recipient_pair_id"][k].add(p)
            for k in unit.answer_rotation_ids:
                key_spaces["answer_rotation_id"][k].add(p)
                parsed = _rotation_base_key(k)
                if parsed is not None:
                    base, slot = parsed
                    key_spaces["answer_rotation_base"][base].add(p)
                    rotation_slots[base].add(slot)
                    rotation_clusters[base].add(unit.cluster_id)
            for k in unit.paraphrase_group_ids:
                key_spaces["paraphrase_group_id"][k].add(p)
            for k in unit.translation_group_ids:
                key_spaces["translation_group_id"][k].add(p)
            for k in unit.item_ids:
                key_spaces["item_id"][k].add(p)

        violations: list[str] = []
        for space_name, mapping in key_spaces.items():
            for key, parts in sorted(mapping.items()):
                if len(parts) > 1:
                    p_str = ", ".join(sorted(x.value for x in parts))
                    violations.append(f"{space_name}={key!r} crosses partitions [{p_str}]")

        for base, cids in sorted(rotation_clusters.items()):
            if len(cids) > 1:
                violations.append(
                    f"answer_rotation_base={base!r} split across multiple clusters {sorted(cids)}"
                )
            if require_three_rotations and rotation_slots[base] != {0, 1, 2}:
                violations.append(
                    f"answer_rotation_base={base!r} missing cyclic rotations "
                    f"(observed={sorted(rotation_slots[base])}, required=[0, 1, 2])"
                )

        if violations:
            preview = "; ".join(violations[:10])
            raise SplitLeakageError(
                f"Split registry failed disjointness verification ({len(violations)} violations): "
                f"{preview}"
            )

        counts_by_partition = {p.value: len(self.partition_units(p)) for p in Partition}
        exposure_counts = {
            p.value: sum(1 for u in self.partition_units(p) if u.has_historical_exposure)
            for p in Partition
        }
        moe_111_exposed_total = sum(1 for u in self.units if u.has_moe_111_exposure)
        return {
            "passed": True,
            "total_clusters": len(self.units),
            "counts_by_partition": counts_by_partition,
            "historically_exposed_clusters_by_partition": exposure_counts,
            "moe_111_exposed_clusters": moe_111_exposed_total,
            "unique_keys_checked": {name: len(m) for name, m in key_spaces.items()},
            "registry_sha256": self.registry_hash(),
        }

    def exposure_ledger_summary(self) -> dict[str, Any]:
        """Summarize historical exposure records across all partitions."""
        by_study: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for unit in self.units:
            seen_studies: set[str] = set()
            for exp in unit.historical_exposures:
                if exp.study_id not in seen_studies:
                    by_study[exp.study_id][unit.partition.value] += 1
                    seen_studies.add(exp.study_id)
        return {study: dict(sorted(parts.items())) for study, parts in sorted(by_study.items())}

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry_version": self.registry_version,
            "status": self.status,
            "units": [u.to_dict() for u in self.units],
        }

    def registry_hash(self) -> str:
        return object_sha256(self.to_dict())

    def save_json(self, path: str | Path) -> str:
        self.verify_disjointness()
        payload = self.to_dict()
        payload["registry_sha256"] = self.registry_hash()
        return atomic_write_json(path, payload)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SplitClusterRegistry:
        units = [AtomicClusterUnit.from_dict(u) for u in data.get("units", ())]
        reg = cls(
            units,
            registry_version=str(data.get("registry_version", "1.0")),
            status=str(data.get("status", "PROVISIONAL — AWAITING MAYANK LOCK")),
        )
        expected_hash = data.get("registry_sha256")
        if expected_hash is not None and reg.registry_hash() != expected_hash:
            raise SplitLeakageError(
                "Registry SHA-256 mismatch on load: "
                f"expected {expected_hash}, got {reg.registry_hash()}"
            )
        return reg

    @classmethod
    def load_json(cls, path: str | Path) -> SplitClusterRegistry:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        reg = cls.from_dict(data)
        reg.verify_disjointness()
        return reg
