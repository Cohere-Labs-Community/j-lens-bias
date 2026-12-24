"""Signed neuron recorder interface, §9.1-9.4 recorder, and §9.7 200-seed rotation engine."""

from causal_lenses.neurons.base import (
    NeuronContributionSummary,
    NeuronRecorder,
    NeuronSignTriple,
)
from causal_lenses.neurons.metrics import (
    RotationInvarianceReport,
    SignedDistributionStats,
    apply_orthogonal_neuron_rotation,
    compute_signed_distribution_stats,
    verify_neuron_write_reconstruction,
    verify_rotation_output_invariance,
)
from causal_lenses.neurons.recorder import (
    DTYPE_RECONSTRUCTION_TOLS,
    LocalNeuronRecorder,
    NeuronReconstructionError,
    compute_m7_outer_residual_decomposition,
)
from causal_lenses.neurons.rotation import (
    DEFAULT_NUM_ROTATION_SEEDS,
    MultiSeedRotationAudit,
    OrthogonalRotationEngine,
    RotatedSeedResult,
    fast_walsh_hadamard_transform,
    haar_orthogonal_matrix,
    is_power_of_two,
    randomized_hadamard_matrix,
    sample_orthogonal_basis,
)

__all__ = [
    "DEFAULT_NUM_ROTATION_SEEDS",
    "DTYPE_RECONSTRUCTION_TOLS",
    "LocalNeuronRecorder",
    "MultiSeedRotationAudit",
    "NeuronContributionSummary",
    "NeuronReconstructionError",
    "NeuronRecorder",
    "NeuronSignTriple",
    "OrthogonalRotationEngine",
    "RotatedSeedResult",
    "RotationInvarianceReport",
    "SignedDistributionStats",
    "apply_orthogonal_neuron_rotation",
    "compute_m7_outer_residual_decomposition",
    "compute_signed_distribution_stats",
    "fast_walsh_hadamard_transform",
    "haar_orthogonal_matrix",
    "is_power_of_two",
    "randomized_hadamard_matrix",
    "sample_orthogonal_basis",
    "verify_neuron_write_reconstruction",
    "verify_rotation_output_invariance",
]
