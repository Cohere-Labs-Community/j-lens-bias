"""Workspace lens adapter interface, primal-linearization VJP fitter, and strict loader (§6)."""

from causal_lenses.lenses.base import (
    DEFAULT_OPTION_L4_LENS_FITTING_CONFIG,
    LensAdapter,
    LensCompatibilityError,
    LensFamily,
    LensFittingConfig,
    LensSpec,
)

__all__ = [
    "DEFAULT_OPTION_L4_LENS_FITTING_CONFIG",
    "LensAdapter",
    "LensCompatibilityError",
    "LensFamily",
    "LensFittingConfig",
    "LensSpec",
]

try:
    from causal_lenses.lenses.fitter import (
        ActivationKMeansModel,
        PrimalLinearizationLensFitter,
        SinglePassJResult,
        SinglePassRJppResult,
        fit_activation_kmeans,
    )
    from causal_lenses.lenses.loader import (
        TRACK1_PRETRAINED_LENS_CATALOG,
        LensVerificationError,
        PretrainedLensMetadata,
        compose_qwen4_residual_lens_with_injection,
        load_validated_pretrained_lens,
        validate_pretrained_lens_attachment,
        verify_finite_difference_jacobian,
        verify_lens_orientation,
        verify_relp_conservation_and_consistency,
    )
    from causal_lenses.lenses.primal_vjp import (
        PrimalLinearizationCache,
        PrimalLinearizationEngine,
    )

    __all__ += [
        "ActivationKMeansModel",
        "LensVerificationError",
        "PretrainedLensMetadata",
        "PrimalLinearizationCache",
        "PrimalLinearizationEngine",
        "PrimalLinearizationLensFitter",
        "SinglePassJResult",
        "SinglePassRJppResult",
        "TRACK1_PRETRAINED_LENS_CATALOG",
        "compose_qwen4_residual_lens_with_injection",
        "fit_activation_kmeans",
        "load_validated_pretrained_lens",
        "validate_pretrained_lens_attachment",
        "verify_finite_difference_jacobian",
        "verify_lens_orientation",
        "verify_relp_conservation_and_consistency",
    ]
except ImportError:
    pass
