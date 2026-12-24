"""Core ExperimentRunner interface (§4.3, §15)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from causal_lenses.datasets.registry import SplitClusterRegistry
from causal_lenses.interventions.identity import EmbargoFirewall


@dataclass(frozen=True)
class ExecutionManifest:
    """Immutable run manifest capturing all §4.3 reproducibility invariants."""

    experiment_id: str
    model_id: str
    model_revision: str
    tokenizer_revision: str
    lens_revisions: dict[str, str]
    dataset_revision: str
    split_registry_sha256: str
    source_git_commit: str
    lockfile_sha256: str
    random_seeds: tuple[int, ...]
    expected_record_count: int
    status: str = "PROVISIONAL — AWAITING MAYANK LOCK"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShardReceipt:
    """Atomic completion receipt for a measurement or feature shard."""

    shard_id: str
    path: str
    sha256: str
    record_count: int
    contains_sealed_outcomes: bool


class ExperimentRunner(ABC):
    """Interface #8 (§15): distributed execution, atomic shard recovery, and firewall routing."""

    @property
    @abstractmethod
    def firewall(self) -> EmbargoFirewall:
        """Shared embargo firewall separating clean feature shards from sealed outcome shards."""

    @property
    @abstractmethod
    def split_registry(self) -> SplitClusterRegistry:
        """Shared atomic split and cluster registry."""

    @abstractmethod
    def plan_manifest(self) -> ExecutionManifest:
        """Build and freeze the execution manifest before running any measurement."""

    @abstractmethod
    def execute_shard(self, shard_id: str) -> ShardReceipt:
        """Run one atomic shard and return its checksummed receipt."""
