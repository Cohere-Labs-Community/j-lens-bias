"""Core Intervention interface (§15)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from causal_lenses.infrastructure.torchtpu_runtime import (
    DEFAULT_CAUSAL_REPLAY_CONFIG,
    CausalReplayPrecisionConfig,
)
from causal_lenses.interventions.identity import CanonicalInterventionSpec


@dataclass(frozen=True)
class InterventionReplayConfig:
    """Addendum A1 default configuration for ground-truth causal intervention suffix replay."""

    precision: CausalReplayPrecisionConfig = DEFAULT_CAUSAL_REPLAY_CONFIG
    use_cached_suffix: bool = True
    require_explicit_spec: bool = True

    @property
    def allow_diagnostic_bf16(self) -> bool:
        return self.precision.allow_diagnostic_bf16


DEFAULT_INTERVENTION_REPLAY_CONFIG = InterventionReplayConfig()


@dataclass(frozen=True)
class InterventionResult:
    """Result container for a local intervention edit (write-site only, no suffix outcomes)."""

    spec: CanonicalInterventionSpec
    edited_write: np.ndarray
    realized_displacement_l2: float
    metadata: dict[str, Any]


class Intervention(ABC):
    """Interface #4 (§15): ablation, steering, evidence patching, and path-specific edits."""

    @abstractmethod
    def canonical_spec(self) -> CanonicalInterventionSpec:
        """Return the canonical identity spec shared with the embargo firewall."""

    def is_sealed_equivalent(self) -> bool:
        """Return True iff this edit is algebraically equivalent to the sealed 111 target."""
        return self.canonical_spec().is_full_donor_write_equivalent

    @abstractmethod
    def apply_local_write(
        self,
        recipient_write: np.ndarray,
        donor_write: np.ndarray | None = None,
        *,
        strength: float = 1.0,
    ) -> InterventionResult:
        """Apply the local intervention at the declared write site."""

    def validate_zero_strength_noop(
        self,
        recipient_write: np.ndarray,
        donor_write: np.ndarray | None = None,
        *,
        atol: float = 1e-7,
    ) -> float:
        """Verify §16 zero-strength no-op invariant; return max absolute deviation."""
        result = self.apply_local_write(recipient_write, donor_write, strength=0.0)
        max_err = float(np.max(np.abs(result.edited_write - recipient_write)))
        if max_err > atol:
            raise AssertionError(
                "Zero-strength intervention failed no-op parity: "
                f"max_err={max_err:.3e} > {atol:.3e}"
            )
        return max_err
