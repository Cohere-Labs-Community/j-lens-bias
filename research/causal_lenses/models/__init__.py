"""ModelAdapter interface, §3 / §5.2 / §5.3 checkpoint registry, and Wave 1 adapters."""

from causal_lenses.models.base import InterventionSiteSpec, ModelAdapter, ModelSpec
from causal_lenses.models.registry import (
    ALL_MODELS,
    BASE_MODELS,
    CORE_MODELS,
    M5_PRE_KV_SHARING_DIAGNOSTIC_ANCHORS,
    map_relative_layer,
)

__all__ = [
    "ALL_MODELS",
    "BASE_MODELS",
    "CORE_MODELS",
    "InterventionSiteSpec",
    "M5_PRE_KV_SHARING_DIAGNOSTIC_ANCHORS",
    "ModelAdapter",
    "ModelSpec",
    "map_relative_layer",
]

try:
    from causal_lenses.models.adapters import (
        BaseTorchModelAdapter,
        Gemma4DenseAdapter,
        Gemma4MoEAdapter,
        Qwen4MoEAdapter,
        Qwen35DenseAdapter,
        Qwen35MoEAdapter,
        build_qwen35_mrope_position_ids,
        build_synthetic_spec,
        get_per_layer_num_key_value_heads,
    )
    from causal_lenses.models.components import (
        GatedDeltaNet,
        GatedMLP,
        Gemma4Attention,
        Gemma4RMSNorm,
        Gemma4Router,
        HostNgrams,
        MappedEmbedding,
        ParallelExperts,
        Qwen4GroupedRMSNorm,
        Qwen4HyperConnection,
        Qwen4Layer1PLE,
        Qwen35RMSNorm,
        Qwen35RMSNormGated,
        QwenFullAttention,
        QwenSparseMoEBlock,
        apply_logit_softcap,
    )

    __all__ += [
        "BaseTorchModelAdapter",
        "GatedDeltaNet",
        "GatedMLP",
        "Gemma4Attention",
        "Gemma4DenseAdapter",
        "Gemma4MoEAdapter",
        "Gemma4RMSNorm",
        "Gemma4Router",
        "HostNgrams",
        "MappedEmbedding",
        "ParallelExperts",
        "Qwen4GroupedRMSNorm",
        "Qwen4HyperConnection",
        "Qwen4Layer1PLE",
        "Qwen4MoEAdapter",
        "Qwen35DenseAdapter",
        "Qwen35MoEAdapter",
        "Qwen35RMSNorm",
        "Qwen35RMSNormGated",
        "QwenFullAttention",
        "QwenSparseMoEBlock",
        "apply_logit_softcap",
        "build_qwen35_mrope_position_ids",
        "build_synthetic_spec",
        "get_per_layer_num_key_value_heads",
    ]
except ImportError:
    pass
