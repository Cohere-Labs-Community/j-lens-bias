"""Canonical export of all nine §15 software interfaces for causal_lenses."""

from causal_lenses.analysis.auditor import EvidenceAuditor
from causal_lenses.datasets.base import DatasetAdapter
from causal_lenses.experiments.base import ExperimentRunner
from causal_lenses.experts.base import ExpertRecorder
from causal_lenses.interventions.base import Intervention
from causal_lenses.lenses.base import LensAdapter
from causal_lenses.models.base import ModelAdapter
from causal_lenses.neurons.base import NeuronRecorder
from causal_lenses.predictors.base import Predictor

CORE_INTERFACES = (
    ModelAdapter,
    LensAdapter,
    DatasetAdapter,
    Intervention,
    NeuronRecorder,
    ExpertRecorder,
    Predictor,
    ExperimentRunner,
    EvidenceAuditor,
)

__all__ = [
    "CORE_INTERFACES",
    "DatasetAdapter",
    "EvidenceAuditor",
    "ExperimentRunner",
    "ExpertRecorder",
    "Intervention",
    "LensAdapter",
    "ModelAdapter",
    "NeuronRecorder",
    "Predictor",
]
