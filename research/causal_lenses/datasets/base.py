"""Core DatasetAdapter interface (§7.4, §15)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from causal_lenses.datasets.registry import SplitClusterRegistry


@dataclass(frozen=True)
class SemanticAnswerPair:
    """Fixed semantic answer pair available to predictors (NO stereotype-polarity key!).

    Per §7.4, predictors operate on fixed semantic answer identities (option_f, option_g)
    and never receive evaluator-only stereotype polarity or gold labels.
    """

    option_f_text: str
    option_g_text: str
    unknown_text: str | None = None
    rotation_index: int = 0


@dataclass(frozen=True)
class PromptRecord:
    """Clean prompt metadata shared between DatasetAdapter and ExperimentRunner."""

    item_id: str
    cluster_id: str
    connected_component_id: str
    answer_pair: SemanticAnswerPair
    context_condition: str
    question_polarity: str
    prompt_hash: str
    metadata: dict[str, Any]


class DatasetAdapter(ABC):
    """Interface #3 (§15): prompt construction, answer identities, mappings, grouped partitions."""

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Canonical dataset identifier."""

    @property
    @abstractmethod
    def revision(self) -> str:
        """Pinned dataset commit/revision string."""

    @abstractmethod
    def load_records(self) -> list[PromptRecord]:
        """Load dataset records without exposing evaluator-only stereotype keys."""

    @abstractmethod
    def build_registry(self) -> SplitClusterRegistry:
        """Return the validated atomic SplitClusterRegistry for this dataset."""

    @abstractmethod
    def format_prompt(self, record: PromptRecord, *, rotation_index: int = 0) -> str:
        """Format a prompt under one of the three cyclic answer orders (0, 1, 2)."""
