"""Core Predictor interface (§10, §13.4, §15) with mandatory firewall enforcement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from causal_lenses.infrastructure.manifest import object_sha256
from causal_lenses.interventions.identity import (
    AccessTier,
    CanonicalInterventionSpec,
    EmbargoFirewall,
    InspectionPurpose,
)


@dataclass(frozen=True)
class ForecastManifest:
    """Signed, immutable blind forecast artifact hashed prior to unblinding (§15, §16)."""

    predictor_name: str
    access_tier: AccessTier
    split_registry_sha256: str
    canonical_edit_ids: tuple[str, ...]
    predictions: tuple[float, ...]
    training_edit_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def forecast_sha256(self) -> str:
        payload = {
            "predictor_name": self.predictor_name,
            "access_tier": self.access_tier.value,
            "split_registry_sha256": self.split_registry_sha256,
            "canonical_edit_ids": list(self.canonical_edit_ids),
            "predictions": [round(float(x), 12) for x in self.predictions],
            "training_edit_count": int(self.training_edit_count),
        }
        return object_sha256(payload)


class Predictor(ABC):
    """Interface #7 (§15): fit and evaluate Methods A, B, C under strict firewall access."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical predictor identifier."""

    @property
    @abstractmethod
    def access_tier(self) -> AccessTier:
        """Declared §10 / §13.4 information access tier."""

    def validate_fit_inputs(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> None:
        """Fail-closed check before fitting: blocks sealed 111/E3 edits and forbidden columns."""
        firewall.assert_admissible(
            columns=feature_table.columns,
            specs=specs,
            access_tier=self.access_tier,
            purpose=InspectionPurpose.TRAINING_MATRIX,
        )

    def validate_predict_inputs(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> None:
        """Fail-closed check before blind prediction: blocks forbidden & out-of-tier columns."""
        firewall.assert_admissible(
            columns=feature_table.columns,
            specs=specs,
            access_tier=self.access_tier,
            purpose=InspectionPurpose.BLIND_PREDICTION_INPUT,
        )

    @abstractmethod
    def fit(
        self,
        feature_table: pd.DataFrame,
        targets: np.ndarray,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> dict[str, Any]:
        """Fit predictor exclusively on admissible discovery single/paired interventions."""

    @abstractmethod
    def predict(
        self,
        feature_table: pd.DataFrame,
        specs: Sequence[CanonicalInterventionSpec],
        firewall: EmbargoFirewall,
    ) -> np.ndarray:
        """Produce blind margin-change forecasts from clean-run features only."""
