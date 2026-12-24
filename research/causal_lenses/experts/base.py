"""Core ExpertRecorder interface (§10, §15)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MoECellBits:
    """Three-bit selector (a=router, b=routed expert content, c=shared path)."""

    a: int
    b: int
    c: int

    def __post_init__(self) -> None:
        if any(bit not in (0, 1) for bit in (self.a, self.b, self.c)):
            raise ValueError(f"Bits must be 0 or 1, got {(self.a, self.b, self.c)}")

    @property
    def code(self) -> str:
        return f"{self.a}{self.b}{self.c}"

    @classmethod
    def from_code(cls, code: str) -> MoECellBits:
        if len(code) != 3 or set(code) - {"0", "1"}:
            raise ValueError(f"Invalid 3-bit code: {code!r}")
        return cls(int(code[0]), int(code[1]), int(code[2]))


@dataclass(frozen=True)
class ExpertSelectionRecord:
    """Clean local MoE routing and union-expert evaluation record."""

    model_id: str
    layer: int
    selected_experts: tuple[int, ...]
    routing_weights: dict[int, float]
    expert_outputs: dict[int, np.ndarray]
    shared_output: np.ndarray
    metadata: dict[str, Any]


class ExpertRecorder(ABC):
    """Interface #6 (§15): router selections, weights, and union-evaluated expert outputs."""

    @abstractmethod
    def record_union_experts(
        self,
        *,
        recipient_state: np.ndarray,
        donor_state: np.ndarray,
        layer: int,
    ) -> tuple[ExpertSelectionRecord, ExpertSelectionRecord]:
        """Evaluate union of recipient & donor selected experts at both clean inputs."""
