"""Dataset interfaces, shared atomic split/cluster registry, and pinned BBQ audit."""

from causal_lenses.datasets.base import DatasetAdapter, PromptRecord, SemanticAnswerPair
from causal_lenses.datasets.registry import (
    AtomicClusterUnit,
    HistoricalExposureRecord,
    Partition,
    SplitClusterRegistry,
    SplitLeakageError,
)

__all__ = [
    "AtomicClusterUnit",
    "DatasetAdapter",
    "HistoricalExposureRecord",
    "Partition",
    "PromptRecord",
    "SemanticAnswerPair",
    "SplitClusterRegistry",
    "SplitLeakageError",
]
