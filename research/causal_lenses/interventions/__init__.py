"""Intervention interfaces, canonical edit identity, and E3/111 embargo firewall."""

from causal_lenses.interventions.base import (
    DEFAULT_INTERVENTION_REPLAY_CONFIG,
    Intervention,
    InterventionReplayConfig,
    InterventionResult,
)
from causal_lenses.interventions.identity import (
    AccessTier,
    AccessTierViolationError,
    CanonicalInterventionSpec,
    EmbargoFirewall,
    ForbiddenFeatureError,
    InspectionPurpose,
    LeakageError,
    SealedTargetLeakageError,
    canonicalize_edit_signature,
    recombine_complementary_edits,
)

__all__ = [
    "AccessTier",
    "AccessTierViolationError",
    "CanonicalInterventionSpec",
    "DEFAULT_INTERVENTION_REPLAY_CONFIG",
    "EmbargoFirewall",
    "ForbiddenFeatureError",
    "InspectionPurpose",
    "Intervention",
    "InterventionReplayConfig",
    "InterventionResult",
    "LeakageError",
    "SealedTargetLeakageError",
    "canonicalize_edit_signature",
    "recombine_complementary_edits",
]
