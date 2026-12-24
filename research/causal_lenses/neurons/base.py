"""Core NeuronRecorder interface (§9, §15)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NeuronSignTriple:
    """Preserves the three distinct signs mandated in §9.2."""

    gated_activation_sign: int
    answer_projection_sign: int
    edited_minus_clean_sign: int


@dataclass(frozen=True)
class NeuronContributionSummary:
    """Clean local signed neuron contribution summary (zero post-edit suffix fields)."""

    model_id: str
    layer: int
    lens_family: str
    signed_scores: np.ndarray
    path_labels: tuple[str, ...]
    neuron_ids: tuple[str, ...]
    reconstruction_max_abs_err: float
    cancellation: float
    concentration: float
    n_eff: float
    metadata: dict[str, Any]


class NeuronRecorder(ABC):
    """Interface #5 (§15): signed activation and output-contribution summaries (local only)."""

    @abstractmethod
    def record_local_contributions(
        self,
        *,
        pre_activations: np.ndarray,
        down_proj_weight: np.ndarray,
        routing_weights: np.ndarray | None,
        lens_answer_vector: np.ndarray,
        path_labels: tuple[str, ...],
        neuron_ids: tuple[str, ...],
        outer_norm_scale: np.ndarray | None = None,
        layer_scalar: float | None = None,
        bias_offset: np.ndarray | None = None,
    ) -> NeuronContributionSummary:
        """Compute local signed neuron contributions s_{e,n}^A = p_e a_{e,n} (u^T A_L w_{e,n})."""
