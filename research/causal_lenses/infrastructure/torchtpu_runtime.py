"""TorchTPU 0.3.0 startup guard, precision/memory helpers, disk staging, and atomic shards.

Implements all Track 3 compatibility locks for a 4-chip TPU v6e host (4 x v6e, TorchTPU 0.3.0,
transformers==5.27.1) while remaining 100% CPU-testable with zero TPU/GPU hardware required:
  1. torch.tpu.allow_excess_precision = False (when TorchTPU available)
  2. torch.set_float32_matmul_precision("high") default ("highest" parity context; rejects "medium")
  3. torch._dynamo.config.recompile_limit = 64 (prevents silent eager fallback after 8 shapes)
  4. attn_implementation="eager", use_cache=False (avoids DynamicCache #7616 & FlashAttn #7350)
  5. M4 (Qwen4-35B-A3B) torch.autocast hard-off guard & post-L1 PLE BF16 dtype check (HF #51928)
  6. Peak memory helper using torch.accelerator.max_memory_allocated() with CPU rusage fallback
  7. 3-stage boot-disk staging planner (1A M1+M7, 1B M3+M4, 2 M2+M5+M6) with HF cache eviction
  8. Atomic .npz shard + SHA-256 completion receipt writer/verifier
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import resource
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from causal_lenses.infrastructure.manifest import atomic_write_json, file_sha256

ALLOWED_FP32_MATMUL_PRECISIONS: frozenset[str] = frozenset({"high", "highest"})
FORBIDDEN_FP32_MATMUL_PRECISIONS: frozenset[str] = frozenset({"medium"})
ALLOWED_MOE_BACKENDS: frozenset[str] = frozenset({"grouped_mm", "parallel_experts"})

# §13.4 Addendum A1 (2026-12-23): Ground-truth causal intervention cached-suffix replay locks.
# W1A-0 verified BF16 RED on M1 (median 0.0506, p95 0.1437 nats) and M7 (median 0.1402,
# p95 0.7678, max 1.0731 nats; 31/32 pairs router-flip-affected; +61% |I_GS| inflation),
# whereas TPU FP32 (highest) matched CPU FP32 to 4e-6 nats median at ~1.19x runtime.
CAUSAL_REPLAY_PRECISION_MODE: str = "fp32_highest"
CAUSAL_REPLAY_DIAGNOSTIC_BF16_MODE: str = "diagnostic_bf16"
CAUSAL_REPLAY_MATMUL_PRECISION: str = "highest"
CAUSAL_REPLAY_ALLOWED_DTYPE_NAMES: frozenset[str] = frozenset({"float32"})
CAUSAL_REPLAY_DIAGNOSTIC_DTYPE_NAMES: frozenset[str] = frozenset({"bfloat16"})

# Live Gate 0-1 empirical verdicts from 4-chip TPU v6e (torch-tpu==0.3.0, 2026-12-23):
# - F.grouped_mm PASSED fwd + grad_input + grad_weight with forced empty bins on both
#   E=128 (M7) and E=256 (M3/M4) under eager and torch.compile(backend="tpu", fullgraph=True)
#   (6.03 ms warm fwd+bwd, zero NaNs).
# - torch.linalg.solve_triangular PASSED fwd + grad_rhs + grad_ut (<=3.81e-5, 95.2 MiB).
# - Usable HBM / chip = 31.24 GiB (31.19 GiB clean before OOM); #7796 dist.all_reduce
#   2.0x buffer confirmed; #7618 recompile_limit=64 compiles 13/13 buckets [8..256].
MOE_BACKEND_RECOMMENDATION: str = "grouped_mm"
SOLVE_TRIANGULAR_NATIVE_PASS: bool = True
USABLE_HBM_GIB_PER_CHIP: float = 31.24
TORCHTPU_DISTRIBUTED_EXPORT_SNIPPET: str = (
    'set -a; eval "$(python -m torch.tpu.distributed)"; set +a'
)
# Live Stage 1A Phase 2 verdicts from 4-chip TPU v6e (M1 + M7 pilot, 2026-12-23):
# - 4-rank distributed backend is dist.init_process_group(backend="tpu_dist").
# - Zero-resort F.grouped_mm batched VJP with contiguous offs*kc micro-chunking
#   (moe_k_chunk=16, K=128) peaks at 28.01 GiB/chip on M7 TP4 (within 31.24 GiB).
# - aten::median is unimplemented on torch-tpu==0.3.0 -> compute medians on CPU.
# - #7616 BS=1 vs BS=4/8 drifts 0.125-0.478 nats -> enforce fixed static batch size.
TORCHTPU_DISTRIBUTED_BACKEND: str = "tpu_dist"
DEFAULT_MOE_K_CHUNK: int = 16
STAGE1A_M7_TP4_K128_PEAK_HBM_GIB: float = 28.01
ATEN_MEDIAN_CPU_FALLBACK_REQUIRED: bool = True
STAGE1A_BS_DRIFT_NATS_RANGE: tuple[float, float] = (0.125, 0.478)

# Byte-exact safetensors disk footprints (GiB) verified in Track 1 / Track 3 (2026-12-23)
MODEL_DISK_GIB: dict[str, float] = {
    "M1": 8.6798,
    "M2": 51.7471,
    "M3": 66.9657,
    "M4": 105.8418,
    "M5": 14.8943,
    "M6": 58.2508,
    "M7": 48.0674,
}

# Loaded text-only TPU HBM footprint (GiB); M4 excludes 38.148 GiB L1 PLE hosted on CPU RAM
MODEL_TEXT_TPU_GIB: dict[str, float] = {
    "M1": 7.83,
    "M2": 50.10,
    "M3": 64.56,
    "M4": 65.26,
    "M5": 13.90,
    "M6": 57.18,
    "M7": 47.00,
}

MODEL_HF_REPOS: dict[str, str] = {
    "M1": "Qwen/Qwen3.5-4B",
    "M2": "Qwen/Qwen3.5-27B",
    "M3": "Qwen/Qwen3.5-35B-A3B",
    "M4": "Qwen/Qwen4-35B-A3B",
    "M5": "google/gemma-4-E4B-it",
    "M6": "google/gemma-4-31B-it",
    "M7": "google/gemma-4-26B-A4B-it",
}

RECOMMENDED_V6E4_LAYOUT: dict[str, str] = {
    "M1": "1-chip (DP=4)",
    "M2": "Full TP4 (rep embed/lm_head)",
    "M3": "MoE-TP4 (ParallelExperts /4)",
    "M4": "MoE-TP4 + Host PLE mmap",
    "M5": "1-chip (DP=4) or CPU-offload PLE",
    "M6": "Full TP4 (rep embed)",
    "M7": "MoE-TP4 (experts 704->176/chip)",
}

DEFAULT_BOOT_DISK_FREE_GIB: float = 284.43


class RuntimeGuardError(RuntimeError):
    """Raised when a mandatory TorchTPU / numerical precision lock is violated."""


class CausalReplayPrecisionError(RuntimeGuardError):
    """Raised fail-closed when ground-truth causal replay violates Addendum A1 FP32 (highest)."""


class AutocastGuardError(RuntimeGuardError):
    """Raised when torch.autocast is active on M4 (HF #51928 L1 PLE upcast hazard)."""


class DiskBudgetError(RuntimeError):
    """Raised when a staging plan exceeds available boot disk budget."""


class ShardIntegrityError(RuntimeError):
    """Raised when an atomic shard or its SHA-256 completion receipt fails verification."""


def _import_torch(torch_module: Any | None = None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for TorchTPU runtime helpers; install causal-lenses[ml]."
        ) from exc
    return torch


@dataclass(frozen=True)
class TorchTPURuntimeConfig:
    """Declarative Track 3 + Gate 0-1 runtime locks enforced at process startup."""

    float32_matmul_precision: str = "high"
    allow_excess_precision: bool = False
    recompile_limit: int = 64
    attn_implementation: str = "eager"
    use_cache: bool = False
    disable_autocast_for_m4: bool = True
    moe_backend: str = MOE_BACKEND_RECOMMENDATION
    usable_hbm_gib_per_chip: float = USABLE_HBM_GIB_PER_CHIP
    distributed_backend: str = TORCHTPU_DISTRIBUTED_BACKEND
    moe_k_chunk: int = DEFAULT_MOE_K_CHUNK
    fixed_batch_size: int | None = None

    def __post_init__(self) -> None:
        if self.float32_matmul_precision in FORBIDDEN_FP32_MATMUL_PRECISIONS:
            raise ValueError(
                "float32_matmul_precision='medium' is forbidden on TorchTPU 0.3.0 "
                "(silently truncates FP32 matmuls to 1-pass BF16 MXU); use 'high' or 'highest'."
            )
        if self.float32_matmul_precision not in ALLOWED_FP32_MATMUL_PRECISIONS:
            raise ValueError(
                f"Unsupported float32_matmul_precision={self.float32_matmul_precision!r}; "
                f"expected one of {sorted(ALLOWED_FP32_MATMUL_PRECISIONS)}."
            )
        if self.allow_excess_precision is not False:
            raise ValueError("allow_excess_precision must be locked to False (Track 3 Gate 0).")
        if self.recompile_limit < 64:
            raise ValueError(
                f"recompile_limit must be >= 64 to prevent silent eager fallback (#7618), "
                f"got {self.recompile_limit}."
            )
        if self.attn_implementation != "eager":
            raise ValueError(
                f"attn_implementation must be 'eager' to avoid splash-SDPA backward bugs (#7350), "
                f"got {self.attn_implementation!r}."
            )
        if self.use_cache is not False:
            raise ValueError(
                "use_cache must be False to avoid DynamicCache BF16 batch variance (#7616)."
            )
        if self.moe_backend not in ALLOWED_MOE_BACKENDS:
            raise ValueError(
                f"Unsupported moe_backend={self.moe_backend!r}; "
                f"expected one of {sorted(ALLOWED_MOE_BACKENDS)}."
            )
        if self.usable_hbm_gib_per_chip <= 0.0:
            raise ValueError(
                f"usable_hbm_gib_per_chip must be positive, got {self.usable_hbm_gib_per_chip}"
            )
        if not self.distributed_backend:
            raise ValueError("distributed_backend must be a non-empty backend name.")
        if self.moe_k_chunk < 1:
            raise ValueError(f"moe_k_chunk must be >= 1, got {self.moe_k_chunk}")
        if self.fixed_batch_size is not None and self.fixed_batch_size < 1:
            raise ValueError(f"fixed_batch_size must be >= 1 when set, got {self.fixed_batch_size}")

    def model_load_kwargs(self) -> dict[str, Any]:
        """Return canonical model-loading kwargs enforced across M1-M7."""
        return {
            "attn_implementation": self.attn_implementation,
            "use_cache": self.use_cache,
        }

    def forward_kwargs(self) -> dict[str, Any]:
        """Return canonical forward-pass kwargs enforced across M1-M7."""
        return {"use_cache": self.use_cache}

    @classmethod
    def for_causal_replay(cls, **kwargs: Any) -> TorchTPURuntimeConfig:
        """Return Addendum A1 startup config locked to FP32 highest for causal replay."""
        kwargs.setdefault("float32_matmul_precision", CAUSAL_REPLAY_MATMUL_PRECISION)
        kwargs.setdefault("allow_excess_precision", False)
        if kwargs["float32_matmul_precision"] != CAUSAL_REPLAY_MATMUL_PRECISION:
            raise CausalReplayPrecisionError(
                "Addendum A1 mandates float32_matmul_precision='highest' for causal replay, "
                f"got {kwargs['float32_matmul_precision']!r}."
            )
        return cls(**kwargs)


@dataclass(frozen=True)
class TorchTPURuntimeReceipt:
    """Audit receipt emitted after applying Track 3 + Gate 0-1 startup locks."""

    torch_version: str
    torch_tpu_version: str | None
    tpu_available: bool
    allow_excess_precision: bool
    float32_matmul_precision_before: str | None
    float32_matmul_precision_after: str
    recompile_limit_before: int | None
    recompile_limit_after: int
    attn_implementation: str
    use_cache: bool
    disable_autocast_for_m4: bool
    moe_backend: str
    usable_hbm_gib_per_chip: float
    solve_triangular_native_pass: bool
    initialized_utc: str
    distributed_backend: str = TORCHTPU_DISTRIBUTED_BACKEND
    moe_k_chunk: int = DEFAULT_MOE_K_CHUNK
    fixed_batch_size: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_torchtpu_version(
    *,
    torch_tpu_module: Any | None = None,
    metadata_version_fn: Callable[[str], str] | None = None,
) -> str | None:
    """Return installed torch-tpu package version safely.

    TorchTPU 0.3.0 API gotcha #1: torch_tpu has NO __version__ attribute, so
    version queries MUST use importlib.metadata.version("torch-tpu") first.
    """
    ver_fn = metadata_version_fn or importlib.metadata.version
    try:
        return str(ver_fn("torch-tpu"))
    except importlib.metadata.PackageNotFoundError:
        pass
    if torch_tpu_module is not None:
        raw = getattr(torch_tpu_module, "__version__", None)
        if raw is not None:
            return str(raw)
    return None


def synchronize_accelerator(*, torch_module: Any | None = None) -> str:
    """Synchronize accelerator streams safely without calling torch.tpu.synchronize().

    TorchTPU 0.3.0 API gotcha #2: torch.tpu.synchronize() raises RuntimeError;
    always synchronize via torch.accelerator.synchronize().
    """
    torch = _import_torch(torch_module)
    accel = getattr(torch, "accelerator", None)
    if accel is not None and bool(accel.is_available()) and hasattr(accel, "synchronize"):
        accel.synchronize()
        return "accelerator"
    return "cpu_noop"


def build_torchtpu_distributed_launch_cmd(
    command: str,
    *,
    python_executable: str = "python",
) -> str:
    """Wrap a multi-chip command with exported TorchTPU distributed env vars.

    TorchTPU 0.3.0 API gotcha #3: python -m torch.tpu.distributed prints bare
    VAR=VAL lines without export; wrapping with set -a; eval ...; set +a
    ensures child workers inherit all distributed ranks and coordinator settings.
    """
    cmd = command.strip()
    if not cmd:
        raise ValueError("command must be a non-empty shell command")
    return f'set -a; eval "$({python_executable} -m torch.tpu.distributed)"; set +a && {cmd}'


def inspect_compiled_graph_count(
    *,
    torch_module: Any | None = None,
    tpu_backend: Any | None = None,
) -> dict[str, Any]:
    """Read compiled graph counts cleanly under PyTorch 2.15 + TorchTPU 0.3.0.

    TorchTPU 0.3.0 API gotcha #4: PyTorch 2.15 Dynamo leaves counters["frames"] empty
    under fullgraph=True; inspect counters["stats"]["unique_graphs"] and
    TpuBackend._num_compiled_executables instead.
    """
    torch = _import_torch(torch_module)
    dynamo_utils = getattr(getattr(torch, "_dynamo", None), "utils", None)
    counters = getattr(dynamo_utils, "counters", None) or {}
    stats = counters.get("stats", {}) if isinstance(counters, Mapping) else {}
    unique_graphs = int(stats.get("unique_graphs", 0)) if isinstance(stats, Mapping) else 0
    frames = counters.get("frames", {}) if isinstance(counters, Mapping) else {}
    backend_executables = (
        int(getattr(tpu_backend, "_num_compiled_executables", 0))
        if tpu_backend is not None and hasattr(tpu_backend, "_num_compiled_executables")
        else None
    )
    effective_count = backend_executables if backend_executables is not None else unique_graphs
    return {
        "unique_graphs": unique_graphs,
        "tpu_backend_compiled_executables": backend_executables,
        "effective_compiled_graphs": effective_count,
        "frames_counter_empty_known_215_behavior": len(frames) == 0,
    }


def safe_tensor_median(
    tensor: Any,
    *,
    dim: int | None = None,
    keepdim: bool = False,
    torch_module: Any | None = None,
) -> Any:
    """Compute tensor median strictly on CPU.

    Live Stage 1A verdict (torch-tpu==0.3.0): aten::median is unimplemented on
    TPU devices. Always move the detached tensor to CPU before invoking torch.median.
    """
    torch = _import_torch(torch_module)
    cpu_tensor = (
        tensor.detach().to("cpu")
        if hasattr(tensor, "detach")
        else torch.as_tensor(tensor, device="cpu")
    )
    if dim is None:
        return torch.median(cpu_tensor)
    return torch.median(cpu_tensor, dim=dim, keepdim=keepdim)


def init_torchtpu_distributed_group(
    *,
    backend: str = TORCHTPU_DISTRIBUTED_BACKEND,
    torch_module: Any | None = None,
    dist_module: Any | None = None,
) -> tuple[int, int, bool]:
    """Initialize the 4-rank TorchTPU distributed process group with backend="tpu_dist".

    Returns (rank, world_size, created_new_group).
    """
    if not backend:
        raise ValueError("backend must be a non-empty distributed backend name")
    dist = dist_module
    if dist is None:
        torch = _import_torch(torch_module)
        dist = getattr(torch, "distributed", None)
    if dist is None or not bool(dist.is_available()):
        raise RuntimeGuardError("torch.distributed is not available in this PyTorch build.")
    created = False
    if not bool(dist.is_initialized()):
        dist.init_process_group(backend=backend)
        created = True
    return int(dist.get_rank()), int(dist.get_world_size()), created


def _infer_embed_scale_value(
    module: Any, *, mod_name: str = "", root_model: Any | None = None
) -> float | None:
    # 1. Exact scalar_embed_scale attribute set by HF Gemma4TextScaledWordEmbedding
    #    (correct for BOTH main embed_tokens and stacked embed_tokens_per_layer).
    scalar_scale = getattr(module, "scalar_embed_scale", None)
    if scalar_scale is not None:
        return float(scalar_scale)
    # 2. Per-layer embedding tables stack (num_hidden_layers * hidden_size_per_layer_input)
    #    along weight.shape[-1]; NEVER infer sqrt(weight.shape[-1]) for PLE modules.
    if "per_layer" in mod_name.lower():
        for owner in (module, root_model):
            if owner is None:
                continue
            cfg = getattr(owner, "config", None)
            text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
            for c in (text_cfg, cfg):
                if c is None:
                    continue
                ple_dim = getattr(c, "hidden_size_per_layer_input", None)
                if ple_dim is not None:
                    return math.sqrt(float(ple_dim))
        return None
    # 3. Main word-embedding fallback (weight width equals hidden_size).
    weight = getattr(module, "weight", None)
    if weight is not None and getattr(weight, "ndim", 0) >= 2:
        return math.sqrt(float(weight.shape[-1]))
    embed_tokens = getattr(module, "embed_tokens", None)
    if embed_tokens is not None:
        em_scalar = getattr(embed_tokens, "scalar_embed_scale", None)
        if em_scalar is not None:
            return float(em_scalar)
        ew = getattr(embed_tokens, "weight", None)
        if ew is not None and getattr(ew, "ndim", 0) >= 2:
            return math.sqrt(float(ew.shape[-1]))
    for attr in ("embedding_dim", "hidden_size"):
        val = getattr(module, attr, None)
        if val is not None:
            return math.sqrt(float(val))
    cfg = getattr(module, "config", None)
    if cfg is not None:
        hs = getattr(cfg, "hidden_size", None)
        if hs is not None:
            return math.sqrt(float(hs))
    return None


def _compute_rotary_inv_freq(module: Any, buf: Any, *, device: Any, torch: Any) -> Any:
    rope_init_fn = getattr(module, "rope_init_fn", None)
    cfg = getattr(module, "config", None)
    if callable(rope_init_fn) and cfg is not None:
        try:
            res = rope_init_fn(cfg, device=device)
        except TypeError:
            res = rope_init_fn(cfg, device)
        inv_freq = res[0] if isinstance(res, tuple) else res
        if isinstance(res, tuple) and len(res) >= 2 and hasattr(module, "attention_scaling"):
            module.attention_scaling = res[1]
        return inv_freq.to(device=device, dtype=buf.dtype)
    dim = int(buf.numel()) * 2
    theta: float | None = None
    for owner in (module, cfg):
        if owner is None:
            continue
        for attr in ("base", "rope_theta", "theta"):
            val = getattr(owner, attr, None)
            if val is not None:
                theta = float(val)
                break
        if theta is not None:
            break
    if theta is None:
        theta = 10000.0
    idx = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (idx / float(dim)))
    return inv_freq.to(device=device, dtype=buf.dtype)


def materialize_meta_buffers(
    model: Any,
    *,
    device: Any = "cpu",
    dtype: Any | None = None,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Materialize non-persistent meta buffers left by load_state_dict(..., assign=True).

    Live Stage 1A verdict (transformers==5.27.1): loading checkpoints with
    load_state_dict(..., assign=True) onto meta-initialized models leaves
    non-persistent buffers (notably embed_scale and rotary_emb inv_freq /
    original_inv_freq) on device='meta'. Explicitly recompute and materialize
    them on `device`, failing closed if any meta buffer remains unresolved.
    """
    torch = _import_torch(torch_module)
    target_device = torch.device(device)
    materialized: list[str] = []
    unresolved: list[str] = []

    for mod_name, mod in model.named_modules():
        local_buffers = list(mod.named_buffers(recurse=False))
        for buf_name, buf in local_buffers:
            if buf is None or buf.device.type != "meta":
                continue
            full_name = f"{mod_name}.{buf_name}" if mod_name else buf_name
            persistent = buf_name not in getattr(mod, "_non_persistent_buffers_set", set())
            if buf_name == "embed_scale":
                scale_val = _infer_embed_scale_value(mod, mod_name=mod_name, root_model=model)
                if scale_val is None and "per_layer" not in mod_name.lower():
                    scale_val = _infer_embed_scale_value(model)
                if scale_val is None:
                    unresolved.append(full_name)
                    continue
                new_buf = torch.tensor(
                    scale_val, device=target_device, dtype=dtype or buf.dtype
                ).reshape(buf.shape)
                mod.register_buffer(buf_name, new_buf, persistent=persistent)
                materialized.append(full_name)
            elif buf_name in {"inv_freq", "original_inv_freq"}:
                new_buf = _compute_rotary_inv_freq(mod, buf, device=target_device, torch=torch)
                mod.register_buffer(buf_name, new_buf, persistent=persistent)
                materialized.append(full_name)
            elif callable(getattr(mod, "materialize_buffers", None)):
                mod.materialize_buffers(target_device)
                refreshed = mod._buffers.get(buf_name)
                if refreshed is not None and refreshed.device.type != "meta":
                    materialized.append(full_name)
                else:
                    unresolved.append(full_name)
            else:
                unresolved.append(full_name)

    remaining = [
        name for name, buf in model.named_buffers() if buf is not None and buf.device.type == "meta"
    ]
    if remaining or unresolved:
        bad = sorted(set(remaining) | set(unresolved))
        raise RuntimeGuardError(
            f"Unresolved meta buffers remain after load_state_dict(assign=True): {bad}"
        )
    return {
        "materialized": sorted(materialized),
        "remaining_meta_buffers": 0,
        "device": str(target_device),
    }


def assert_fixed_batch_size(
    batch_or_size: Any,
    expected_batch_size: int,
    *,
    context: str = "",
) -> int:
    """Fail closed if a runtime batch deviates from the locked static batch size.

    Live Stage 1A verdict (#7616): BS=1 vs BS=4/8 drifts 0.125-0.478 nats in BF16.
    Every clean, edited, and paired pass within a measurement must share one static
    batch size.
    """
    if expected_batch_size < 1:
        raise ValueError(f"expected_batch_size must be >= 1, got {expected_batch_size}")
    if isinstance(batch_or_size, int) and not isinstance(batch_or_size, bool):
        actual = int(batch_or_size)
    elif hasattr(batch_or_size, "shape") and len(batch_or_size.shape) >= 1:
        actual = int(batch_or_size.shape[0])
    else:
        actual = int(len(batch_or_size))
    if actual != int(expected_batch_size):
        ctx = f" ({context})" if context else ""
        raise RuntimeGuardError(
            f"Static batch size violation{ctx}: got batch_size={actual}, "
            f"expected fixed batch_size={expected_batch_size} "
            "(TorchTPU #7616 causes 0.125-0.478 nat BF16 drift across batch sizes)."
        )
    return actual


class StaticBatchSizeGuard:
    """Stateful lock enforcing one static batch size across an evaluation run (#7616)."""

    def __init__(self, fixed_batch_size: int | None = None) -> None:
        if fixed_batch_size is not None and fixed_batch_size < 1:
            raise ValueError(f"fixed_batch_size must be >= 1, got {fixed_batch_size}")
        self._fixed_batch_size: int | None = (
            int(fixed_batch_size) if fixed_batch_size is not None else None
        )
        self.checks_passed: int = 0

    @property
    def batch_size(self) -> int | None:
        return self._fixed_batch_size

    def check(self, batch_or_size: Any, *, context: str = "") -> int:
        if isinstance(batch_or_size, int) and not isinstance(batch_or_size, bool):
            actual = int(batch_or_size)
        elif hasattr(batch_or_size, "shape") and len(batch_or_size.shape) >= 1:
            actual = int(batch_or_size.shape[0])
        else:
            actual = int(len(batch_or_size))
        if actual < 1:
            raise RuntimeGuardError(f"Batch size must be >= 1, got {actual}")
        if self._fixed_batch_size is None:
            self._fixed_batch_size = actual
        else:
            assert_fixed_batch_size(actual, self._fixed_batch_size, context=context)
        self.checks_passed += 1
        return actual


def initialize_torchtpu_runtime(
    config: TorchTPURuntimeConfig | None = None,
    *,
    torch_module: Any | None = None,
    tpu_module: Any | None = None,
    metadata_version_fn: Callable[[str], str] | None = None,
) -> TorchTPURuntimeReceipt:
    """Apply all Track 3 + Gate 0-1 deterministic runtime locks before compilation."""
    cfg = config or TorchTPURuntimeConfig()
    torch = _import_torch(torch_module)

    # 1. Lock torch.tpu.allow_excess_precision = False whenever TorchTPU is available
    tpu = tpu_module if tpu_module is not None else getattr(torch, "tpu", None)
    tpu_available = tpu is not None
    if tpu_available:
        tpu.allow_excess_precision = cfg.allow_excess_precision

    # 2. Lock FP32 matmul precision ("high" default, never "medium")
    prec_before: str | None = None
    if hasattr(torch, "get_float32_matmul_precision"):
        prec_before = str(torch.get_float32_matmul_precision())
    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)
    prec_after = (
        str(torch.get_float32_matmul_precision())
        if hasattr(torch, "get_float32_matmul_precision")
        else cfg.float32_matmul_precision
    )
    if prec_after != cfg.float32_matmul_precision:
        raise RuntimeGuardError(
            f"Failed to lock float32_matmul_precision={cfg.float32_matmul_precision!r}; "
            f"observed {prec_after!r}."
        )

    # 3. Raise Dynamo recompile_limit to >= 64 to prevent silent eager fallback (#7618)
    dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
    limit_before: int | None = None
    if dynamo_cfg is not None:
        limit_before = getattr(dynamo_cfg, "recompile_limit", None)
        dynamo_cfg.recompile_limit = cfg.recompile_limit
        limit_after = int(dynamo_cfg.recompile_limit)
    else:
        limit_after = cfg.recompile_limit

    torch_tpu_ver = get_torchtpu_version(
        torch_tpu_module=tpu, metadata_version_fn=metadata_version_fn
    )

    return TorchTPURuntimeReceipt(
        torch_version=str(getattr(torch, "__version__", "unknown")),
        torch_tpu_version=torch_tpu_ver,
        tpu_available=tpu_available,
        allow_excess_precision=cfg.allow_excess_precision,
        float32_matmul_precision_before=prec_before,
        float32_matmul_precision_after=prec_after,
        recompile_limit_before=int(limit_before) if limit_before is not None else None,
        recompile_limit_after=limit_after,
        attn_implementation=cfg.attn_implementation,
        use_cache=cfg.use_cache,
        disable_autocast_for_m4=cfg.disable_autocast_for_m4,
        moe_backend=cfg.moe_backend,
        usable_hbm_gib_per_chip=cfg.usable_hbm_gib_per_chip,
        solve_triangular_native_pass=SOLVE_TRIANGULAR_NATIVE_PASS,
        initialized_utc=datetime.now(UTC).isoformat(),
        distributed_backend=cfg.distributed_backend,
        moe_k_chunk=cfg.moe_k_chunk,
        fixed_batch_size=cfg.fixed_batch_size,
    )


@contextmanager
def fp32_matmul_precision_context(
    precision: str = "highest",
    *,
    torch_module: Any | None = None,
) -> Iterator[str]:
    """Temporarily set FP32 matmul precision (e.g. 'highest' for reference parity checks).

    Explicitly rejects 'medium' and always restores the previous setting on exit.
    """
    if precision not in ALLOWED_FP32_MATMUL_PRECISIONS:
        raise ValueError(
            f"precision must be in {sorted(ALLOWED_FP32_MATMUL_PRECISIONS)} "
            f"(never 'medium'), got {precision!r}."
        )
    torch = _import_torch(torch_module)
    previous = (
        str(torch.get_float32_matmul_precision())
        if hasattr(torch, "get_float32_matmul_precision")
        else "high"
    )
    torch.set_float32_matmul_precision(precision)
    try:
        yield precision
    finally:
        # Restore only if valid or fall back safely to 'high'
        restore = previous if previous in ALLOWED_FP32_MATMUL_PRECISIONS else "high"
        torch.set_float32_matmul_precision(restore)


def _normalize_dtype_name(dtype_or_name: Any) -> str:
    """Normalize a torch.dtype or string name to canonical lowercase form (e.g. 'float32')."""
    raw = str(dtype_or_name).strip().lower()
    if raw.startswith("torch."):
        raw = raw[len("torch.") :]
    aliases = {
        "fp32": "float32",
        "f32": "float32",
        "bf16": "bfloat16",
        "fp16": "float16",
        "f16": "float16",
        "fp64": "float64",
        "f64": "float64",
    }
    return aliases.get(raw, raw)


@dataclass(frozen=True)
class CausalReplayPrecisionConfig:
    """Addendum A1 precision lock for ground-truth causal intervention cached-suffix replay.

    Mandates FP32 (torch.float32, float32_matmul_precision='highest',
    allow_excess_precision=False) for all ground-truth causal interventions (E1-E10,
    7-cell discovery calibration, §16 checks, and post-approval blind 111/E3 evaluation).
    Fails closed on pure BF16 unless allow_diagnostic_bf16=True is set explicitly
    (e.g. for W1A-0 precision diagnostics).
    """

    mode: str | None = None
    dtype: str = "float32"
    float32_matmul_precision: str = CAUSAL_REPLAY_MATMUL_PRECISION
    allow_excess_precision: bool = False
    allow_diagnostic_bf16: bool = False

    def __post_init__(self) -> None:
        norm_dtype = _normalize_dtype_name(self.dtype)
        object.__setattr__(self, "dtype", norm_dtype)

        resolved_mode = (
            self.mode
            if self.mode is not None
            else (
                CAUSAL_REPLAY_DIAGNOSTIC_BF16_MODE
                if norm_dtype == "bfloat16"
                else CAUSAL_REPLAY_PRECISION_MODE
            )
        )
        object.__setattr__(self, "mode", resolved_mode)

        if self.allow_excess_precision is not False:
            raise CausalReplayPrecisionError(
                "Addendum A1 requires allow_excess_precision=False for all causal replays."
            )
        if self.float32_matmul_precision != CAUSAL_REPLAY_MATMUL_PRECISION:
            raise CausalReplayPrecisionError(
                "Addendum A1 requires float32_matmul_precision='highest' for causal replay "
                f"(never 'high' or 'medium'), got {self.float32_matmul_precision!r}."
            )
        allowed_modes = {CAUSAL_REPLAY_PRECISION_MODE, CAUSAL_REPLAY_DIAGNOSTIC_BF16_MODE}
        if resolved_mode not in allowed_modes:
            raise CausalReplayPrecisionError(
                f"Unsupported causal replay precision mode={resolved_mode!r}; "
                f"expected one of {sorted(allowed_modes)}."
            )
        if norm_dtype == "bfloat16":
            if not self.allow_diagnostic_bf16:
                raise CausalReplayPrecisionError(
                    "Addendum A1 forbids pure BF16 ground-truth causal intervention replay "
                    "(W1A-0 RED verdict: M1 median eps_delta=0.0506 nats, M7 median=0.1402 nats, "
                    "31/32 pairs router-flip-affected, +61% |I_GS| inflation). Execute causal "
                    "suffix replay in FP32 ('fp32_highest') or pass allow_diagnostic_bf16=True "
                    "explicitly for diagnostic runs such as W1A-0."
                )
            if resolved_mode != CAUSAL_REPLAY_DIAGNOSTIC_BF16_MODE:
                raise CausalReplayPrecisionError(
                    f"Contradictory CausalReplayPrecisionConfig: mode={resolved_mode!r} cannot "
                    "be paired with dtype='bfloat16'; use mode='diagnostic_bf16'."
                )
        elif norm_dtype == "float32":
            if resolved_mode != CAUSAL_REPLAY_PRECISION_MODE:
                raise CausalReplayPrecisionError(
                    f"Contradictory CausalReplayPrecisionConfig: mode={resolved_mode!r} cannot "
                    "be paired with dtype='float32'; use mode='fp32_highest'."
                )
        else:
            raise CausalReplayPrecisionError(
                f"Unsupported causal replay dtype={norm_dtype!r}; Addendum A1 mandates "
                "'float32' (or 'bfloat16' strictly with allow_diagnostic_bf16=True)."
            )

    @classmethod
    def fp32_highest(cls) -> CausalReplayPrecisionConfig:
        """Canonical Addendum A1 ground-truth FP32 (highest) causal replay config."""
        return cls(
            mode=CAUSAL_REPLAY_PRECISION_MODE,
            dtype="float32",
            float32_matmul_precision=CAUSAL_REPLAY_MATMUL_PRECISION,
            allow_excess_precision=False,
            allow_diagnostic_bf16=False,
        )

    @classmethod
    def diagnostic_bf16(cls) -> CausalReplayPrecisionConfig:
        """Explicit opt-in diagnostic BF16 config (strictly for W1A-0-style audits)."""
        return cls(
            mode=CAUSAL_REPLAY_DIAGNOSTIC_BF16_MODE,
            dtype="bfloat16",
            float32_matmul_precision=CAUSAL_REPLAY_MATMUL_PRECISION,
            allow_excess_precision=False,
            allow_diagnostic_bf16=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CAUSAL_REPLAY_CONFIG = CausalReplayPrecisionConfig.fp32_highest()


def _active_autocast_entries(torch: Any) -> tuple[tuple[str, Any], ...]:
    active: list[tuple[str, Any]] = []
    if hasattr(torch, "is_autocast_enabled"):
        for dev in ("cpu", "cuda", "tpu", "xla"):
            try:
                if bool(torch.is_autocast_enabled(dev)):
                    ac_dtype: Any = None
                    if hasattr(torch, "get_autocast_dtype"):
                        try:
                            ac_dtype = torch.get_autocast_dtype(dev)
                        except (TypeError, RuntimeError, ValueError):
                            ac_dtype = None
                    active.append((dev, ac_dtype))
            except (TypeError, RuntimeError, ValueError):
                continue
        if not active:
            try:
                if bool(torch.is_autocast_enabled()):
                    active.append(("default", None))
            except (TypeError, RuntimeError, ValueError):
                pass
    return tuple(active)


def _is_any_autocast_enabled(torch: Any) -> tuple[bool, tuple[str, ...]]:
    entries = _active_autocast_entries(torch)
    return bool(entries), tuple(dev for dev, _ in entries)


def validate_causal_replay_precision(
    dtype: Any,
    *,
    config: CausalReplayPrecisionConfig | None = None,
    allow_diagnostic_bf16: bool = False,
    torch_module: Any | None = None,
    tpu_module: Any | None = None,
    require_active_matmul_highest: bool = False,
    check_live_tpu_excess_precision: bool = True,
    check_live_autocast: bool = True,
) -> CausalReplayPrecisionConfig:
    """Validate Addendum A1 causal replay precision fail-closed before executing suffix replay."""
    cfg = config if config is not None else DEFAULT_CAUSAL_REPLAY_CONFIG
    norm_dtype = _normalize_dtype_name(dtype)
    diag_allowed = bool(allow_diagnostic_bf16 or cfg.allow_diagnostic_bf16)

    need_torch = (
        torch_module is not None
        or require_active_matmul_highest
        or check_live_autocast
        or (check_live_tpu_excess_precision and tpu_module is None)
    )
    torch = _import_torch(torch_module) if need_torch else None

    effective_dtype = norm_dtype
    if check_live_autocast and torch is not None:
        active_ac = _active_autocast_entries(torch)
        if active_ac:
            active_devs = [dev for dev, _ in active_ac]
            if not diag_allowed:
                raise CausalReplayPrecisionError(
                    f"Active torch.autocast on {active_devs} is forbidden during Addendum A1 "
                    "ground-truth FP32 ('highest') causal intervention replay; disable autocast "
                    "or pass allow_diagnostic_bf16=True exclusively for diagnostic runs."
                )
            for dev, ac_dtype in active_ac:
                if ac_dtype is None:
                    effective_dtype = "bfloat16"
                    continue
                norm_ac = _normalize_dtype_name(ac_dtype)
                if norm_ac not in {"bfloat16", "float32"}:
                    raise CausalReplayPrecisionError(
                        f"Active torch.autocast on {dev!r} uses unsupported dtype={norm_ac!r}; "
                        "only 'bfloat16' is permitted when allow_diagnostic_bf16=True."
                    )
                if norm_ac == "bfloat16":
                    effective_dtype = "bfloat16"

    effective = CausalReplayPrecisionConfig(
        dtype=effective_dtype,
        float32_matmul_precision=cfg.float32_matmul_precision,
        allow_excess_precision=cfg.allow_excess_precision,
        allow_diagnostic_bf16=diag_allowed,
    )

    if check_live_tpu_excess_precision:
        tpu = (
            tpu_module
            if tpu_module is not None
            else (getattr(torch, "tpu", None) if torch is not None else None)
        )
        if tpu is not None and bool(getattr(tpu, "allow_excess_precision", False)):
            raise CausalReplayPrecisionError(
                "torch.tpu.allow_excess_precision is True; Addendum A1 requires "
                "allow_excess_precision=False for all causal intervention replays."
            )
    if (
        require_active_matmul_highest
        and torch is not None
        and hasattr(torch, "get_float32_matmul_precision")
    ):
        active = str(torch.get_float32_matmul_precision())
        if active != CAUSAL_REPLAY_MATMUL_PRECISION:
            raise CausalReplayPrecisionError(
                f"Active float32_matmul_precision={active!r}; Addendum A1 requires "
                "'highest' during ground-truth causal intervention replay."
            )
    return effective


@contextmanager
def causal_replay_precision_context(
    dtype: Any,
    *,
    config: CausalReplayPrecisionConfig | None = None,
    allow_diagnostic_bf16: bool = False,
    torch_module: Any | None = None,
    tpu_module: Any | None = None,
) -> Iterator[CausalReplayPrecisionConfig]:
    """Enforce Addendum A1 FP32 (highest) & allow_excess_precision=False during suffix replay.

    Fails closed on BF16 and on active torch.autocast unless allow_diagnostic_bf16=True
    (or config.allow_diagnostic_bf16=True). Restores prior matmul precision and
    allow_excess_precision on exit.
    """
    torch = _import_torch(torch_module)
    effective = validate_causal_replay_precision(
        dtype,
        config=config,
        allow_diagnostic_bf16=allow_diagnostic_bf16,
        torch_module=torch,
        require_active_matmul_highest=False,
        check_live_tpu_excess_precision=False,
        check_live_autocast=True,
    )
    tpu = tpu_module if tpu_module is not None else getattr(torch, "tpu", None)
    had_tpu_attr = tpu is not None and hasattr(tpu, "allow_excess_precision")
    prev_excess = bool(getattr(tpu, "allow_excess_precision", False)) if tpu is not None else False
    if tpu is not None:
        tpu.allow_excess_precision = False
        if bool(getattr(tpu, "allow_excess_precision", False)):
            raise CausalReplayPrecisionError(
                "Failed to lock torch.tpu.allow_excess_precision=False for causal replay."
            )
    try:
        with ExitStack() as stack:
            stack.enter_context(
                fp32_matmul_precision_context(CAUSAL_REPLAY_MATMUL_PRECISION, torch_module=torch)
            )
            if not effective.allow_diagnostic_bf16 and callable(getattr(torch, "autocast", None)):
                for dev in ("cpu", "cuda"):
                    if dev == "cuda":
                        cuda_mod = getattr(torch, "cuda", None)
                        if cuda_mod is None or not callable(
                            getattr(cuda_mod, "is_available", None)
                        ):
                            continue
                        if not cuda_mod.is_available():
                            continue
                    try:
                        stack.enter_context(torch.autocast(device_type=dev, enabled=False))
                    except (TypeError, RuntimeError, ValueError):
                        continue
            if hasattr(torch, "get_float32_matmul_precision"):
                active = str(torch.get_float32_matmul_precision())
                if active != CAUSAL_REPLAY_MATMUL_PRECISION:
                    raise CausalReplayPrecisionError(
                        f"Failed to lock float32_matmul_precision='highest'; observed {active!r}."
                    )
            yield effective
    finally:
        if tpu is not None and had_tpu_attr:
            tpu.allow_excess_precision = prev_excess


def assert_m4_autocast_disabled(
    model_id: str = "M4",
    *,
    torch_module: Any | None = None,
) -> None:
    """Fail-closed guard blocking torch.autocast on M4 Qwen4-35B-A3B (HF #51928 L1 PLE bug)."""
    if model_id.upper() not in {"M4", "QWEN4", "QWEN/QWEN4-35B-A3B"}:
        return
    torch = _import_torch(torch_module)
    enabled, active_devs = _is_any_autocast_enabled(torch)
    if enabled:
        raise AutocastGuardError(
            f"torch.autocast is active on {list(active_devs)} for {model_id}. "
            "Autocast MUST be explicitly disabled for Qwen4-35B-A3B under transformers==5.27.1 "
            "to prevent Layer-1 PLE silent BF16->FP32 residual stream promotion (HF #51928)."
        )


@contextmanager
def disable_m4_autocast(
    device_type: str = "cpu",
    *,
    torch_module: Any | None = None,
) -> Iterator[None]:
    """Context manager explicitly disabling torch.autocast for M4 forward/replay calls."""
    torch = _import_torch(torch_module)
    if hasattr(torch, "autocast"):
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    else:
        yield


def assert_m4_post_ple_dtype(
    hidden_states: Any,
    *,
    expected_dtype: Any | None = None,
    torch_module: Any | None = None,
) -> None:
    """Verify M4 residual stream dtype immediately after Layer-1 PLE did not silently upcast."""
    torch = _import_torch(torch_module)
    target_dtype = expected_dtype if expected_dtype is not None else torch.bfloat16
    actual_dtype = getattr(hidden_states, "dtype", None)
    if actual_dtype != target_dtype:
        raise AutocastGuardError(
            f"M4 Layer-1 PLE dtype mismatch (HF #51928 guard): expected {target_dtype}, "
            f"got {actual_dtype}. Check that torch.autocast is disabled."
        )


@dataclass(frozen=True)
class PeakMemoryStats:
    """Unified accelerator/CPU peak memory telemetry."""

    backend: str
    accelerator_available: bool
    current_allocated_bytes: int
    peak_allocated_bytes: int

    @property
    def current_allocated_gib(self) -> float:
        return float(self.current_allocated_bytes) / float(1024**3)

    @property
    def peak_allocated_gib(self) -> float:
        return float(self.peak_allocated_bytes) / float(1024**3)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "current_allocated_gib": self.current_allocated_gib,
            "peak_allocated_gib": self.peak_allocated_gib,
        }


def _cpu_max_rss_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # On Linux ru_maxrss is in KiB; on macOS (darwin) it is already in bytes.
    return rss if sys.platform == "darwin" else rss * 1024


def get_peak_memory_stats(*, torch_module: Any | None = None) -> PeakMemoryStats:
    """Query torch.accelerator.max_memory_allocated() with clean CPU rusage fallback.

    Follows Track 3 / TorchTPU #4413: never calls missing torch.tpu.memory_allocated().
    """
    torch = _import_torch(torch_module)
    accel = getattr(torch, "accelerator", None)
    if accel is not None and bool(accel.is_available()):
        current = int(accel.memory_allocated())
        peak = int(accel.max_memory_allocated())
        backend = "torch.accelerator"
        if hasattr(accel, "current_accelerator"):
            try:
                cur_acc = accel.current_accelerator()
                if cur_acc is not None:
                    backend = f"torch.accelerator:{cur_acc}"
            except Exception:
                pass
        return PeakMemoryStats(
            backend=backend,
            accelerator_available=True,
            current_allocated_bytes=current,
            peak_allocated_bytes=peak,
        )

    peak_rss = _cpu_max_rss_bytes()
    return PeakMemoryStats(
        backend="cpu_rusage",
        accelerator_available=False,
        current_allocated_bytes=0,
        peak_allocated_bytes=peak_rss,
    )


def reset_peak_memory_stats(*, torch_module: Any | None = None) -> bool:
    """Reset peak memory counters on torch.accelerator when available (no-op on CPU)."""
    torch = _import_torch(torch_module)
    accel = getattr(torch, "accelerator", None)
    if (
        accel is not None
        and bool(accel.is_available())
        and hasattr(accel, "reset_peak_memory_stats")
    ):
        accel.reset_peak_memory_stats()
        return True
    return False


# ---------------------------------------------------------------------------
# Track 3 3-Stage Disk-Staging Manifest Helper (1A M1+M7, 1B M3+M4, 2 M2+M5+M6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiskStageSpec:
    """One boot-disk-safe execution stage from Track 3's 3-stage plan."""

    stage_id: str
    models: tuple[str, ...]
    evict_before: tuple[str, ...]
    evict_after: tuple[str, ...]
    notes: str

    @property
    def stage_disk_gib(self) -> float:
        return round(sum(MODEL_DISK_GIB[m] for m in self.models), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "models": list(self.models),
            "stage_disk_gib": self.stage_disk_gib,
            "evict_before": list(self.evict_before),
            "evict_after": list(self.evict_after),
            "recommended_layouts": {m: RECOMMENDED_V6E4_LAYOUT[m] for m in self.models},
            "notes": self.notes,
        }


DISK_STAGING_STAGES: dict[str, DiskStageSpec] = {
    "1A": DiskStageSpec(
        stage_id="1A",
        models=("M1", "M7"),
        evict_before=(),
        evict_after=("M7",),
        notes=(
            "Wave 1 fast start (M1 8.68 GiB + M7 48.07 GiB = 56.75 GiB); "
            "validates 1-chip dense Qwen + 4-chip MoE Gemma. Evict M7 after persisting artifacts."
        ),
    ),
    "1B": DiskStageSpec(
        stage_id="1B",
        models=("M3", "M4"),
        evict_before=("M7",),
        evict_after=("M3", "M4"),
        notes=(
            "Wave 1 Qwen MoE pair (M3 66.97 GiB + M4 105.84 GiB = 172.81 GiB); "
            "M4 requires HostNgrams mmap on disk. Evict M3+M4 after persisting artifacts."
        ),
    ),
    "2": DiskStageSpec(
        stage_id="2",
        models=("M2", "M5", "M6"),
        evict_before=("M3", "M4"),
        evict_after=(),
        notes=(
            "Wave 2 remaining core checkpoints (M2 51.75 GiB + M5 14.89 GiB + M6 58.25 GiB "
            "= 124.89 GiB)."
        ),
    ),
}

STAGE_EXECUTION_ORDER: tuple[str, ...] = ("1A", "1B", "2")


@dataclass(frozen=True)
class StageTransitionPlan:
    """Verified staging transition plan checking boot-disk headroom & mandatory HF evictions."""

    target_stage: str
    target_models: tuple[str, ...]
    currently_cached_models: tuple[str, ...]
    models_to_evict: tuple[str, ...]
    models_to_download: tuple[str, ...]
    kept_cached_models: tuple[str, ...]
    free_disk_gib_before: float
    reclaimed_disk_gib: float
    download_disk_gib: float
    projected_free_disk_gib: float
    min_headroom_gib: float
    fits_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HFCacheEvictionReport:
    """Verification report checking HF cache eviction state on disk."""

    cache_dir: str
    evicted_confirmed: tuple[str, ...]
    still_present_unexpected: tuple[str, ...]
    present_confirmed: tuple[str, ...]
    missing_expected: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hf_cache_dir_name(hf_repo: str) -> str:
    """Convert 'org/repo' into standard Hugging Face Hub cache folder 'models--org--repo'."""
    return "models--" + hf_repo.replace("/", "--")


class DiskStagingManager:
    """Implements Track 3's 3-stage boot-disk staging & HF cache eviction guards."""

    def __init__(
        self,
        *,
        stages: Mapping[str, DiskStageSpec] | None = None,
        min_headroom_gib: float = 25.0,
    ) -> None:
        self.stages: dict[str, DiskStageSpec] = dict(stages or DISK_STAGING_STAGES)
        if min_headroom_gib < 0.0:
            raise ValueError(f"min_headroom_gib must be >= 0, got {min_headroom_gib}")
        self.min_headroom_gib = float(min_headroom_gib)

    def get_stage(self, stage_id: str) -> DiskStageSpec:
        if stage_id not in self.stages:
            raise KeyError(
                f"Unknown staging wave {stage_id!r}; expected one of {sorted(self.stages)}."
            )
        return self.stages[stage_id]

    def total_core_disk_gib(self) -> float:
        return round(sum(MODEL_DISK_GIB.values()), 4)

    def plan_transition(
        self,
        target_stage: str,
        *,
        currently_cached_models: Sequence[str] = (),
        free_disk_gib: float | None = None,
        disk_path: str | Path | None = None,
    ) -> StageTransitionPlan:
        """Compute mandatory HF cache evictions and verify boot-disk budget for target_stage."""
        stage = self.get_stage(target_stage)
        cached_set = set(currently_cached_models)
        unknown = cached_set - set(MODEL_DISK_GIB)
        if unknown:
            raise ValueError(f"Unknown model IDs in currently_cached_models: {sorted(unknown)}")

        if free_disk_gib is None:
            if disk_path is not None:
                usage = shutil.disk_usage(Path(disk_path))
                avail_gib = float(usage.free) / float(1024**3)
            else:
                avail_gib = DEFAULT_BOOT_DISK_FREE_GIB - sum(MODEL_DISK_GIB[m] for m in cached_set)
        else:
            avail_gib = float(free_disk_gib)

        target_set = set(stage.models)
        mandatory_evicts = set(stage.evict_before) & cached_set
        to_download = tuple(m for m in stage.models if m not in cached_set)
        download_gib = round(sum(MODEL_DISK_GIB[m] for m in to_download), 4)

        reclaimed_gib = round(sum(MODEL_DISK_GIB[m] for m in mandatory_evicts), 4)
        evict_set = set(mandatory_evicts)

        # If headroom is still insufficient, evict additional non-target cached models
        # (largest first).
        projected_free = avail_gib + reclaimed_gib - download_gib
        if projected_free < self.min_headroom_gib:
            candidates = sorted(
                (m for m in cached_set if m not in target_set and m not in evict_set),
                key=lambda m: (-MODEL_DISK_GIB[m], m),
            )
            for cand in candidates:
                evict_set.add(cand)
                reclaimed_gib = round(sum(MODEL_DISK_GIB[m] for m in evict_set), 4)
                projected_free = avail_gib + reclaimed_gib - download_gib
                if projected_free >= self.min_headroom_gib:
                    break

        fits = projected_free >= self.min_headroom_gib
        kept = tuple(sorted(cached_set - evict_set))
        plan = StageTransitionPlan(
            target_stage=target_stage,
            target_models=stage.models,
            currently_cached_models=tuple(sorted(cached_set)),
            models_to_evict=tuple(sorted(evict_set)),
            models_to_download=to_download,
            kept_cached_models=kept,
            free_disk_gib_before=round(avail_gib, 4),
            reclaimed_disk_gib=reclaimed_gib,
            download_disk_gib=download_gib,
            projected_free_disk_gib=round(projected_free, 4),
            min_headroom_gib=self.min_headroom_gib,
            fits_budget=fits,
        )
        if not fits:
            raise DiskBudgetError(
                f"Stage {target_stage} ({list(stage.models)}) cannot fit on disk: "
                f"projected_free={plan.projected_free_disk_gib:.2f} GiB < "
                f"min_headroom={self.min_headroom_gib:.2f} GiB "
                f"(free_before={plan.free_disk_gib_before:.2f}, "
                f"reclaimed={plan.reclaimed_disk_gib:.2f}, "
                f"download={plan.download_disk_gib:.2f})."
            )
        return plan

    def verify_hf_cache_eviction(
        self,
        hf_cache_dir: str | Path,
        *,
        must_be_evicted: Sequence[str],
        expected_present: Sequence[str] = (),
    ) -> HFCacheEvictionReport:
        """Inspect a Hugging Face hub cache directory to verify evicted checkpoints are absent."""
        root = Path(hf_cache_dir)
        evicted_ok: list[str] = []
        still_present: list[str] = []
        for mid in must_be_evicted:
            repo = MODEL_HF_REPOS[mid]
            model_dir = root / hf_cache_dir_name(repo)
            if model_dir.exists():
                still_present.append(mid)
            else:
                evicted_ok.append(mid)

        present_ok: list[str] = []
        missing_exp: list[str] = []
        for mid in expected_present:
            repo = MODEL_HF_REPOS[mid]
            model_dir = root / hf_cache_dir_name(repo)
            if model_dir.exists():
                present_ok.append(mid)
            else:
                missing_exp.append(mid)

        passed = not still_present and not missing_exp
        return HFCacheEvictionReport(
            cache_dir=str(root),
            evicted_confirmed=tuple(evicted_ok),
            still_present_unexpected=tuple(still_present),
            present_confirmed=tuple(present_ok),
            missing_expected=tuple(missing_exp),
            passed=passed,
        )

    def write_staging_manifest(
        self,
        out_path: str | Path,
        *,
        active_stage: str,
        transition_plan: StageTransitionPlan,
        protocol_sha256: str | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Atomically write the disk-staging manifest JSON + SHA-256 sidecar."""
        payload: dict[str, Any] = {
            "active_stage": active_stage,
            "stage_order": list(STAGE_EXECUTION_ORDER),
            "stages": {sid: self.stages[sid].to_dict() for sid in STAGE_EXECUTION_ORDER},
            "total_core_disk_gib": self.total_core_disk_gib(),
            "transition_plan": transition_plan.to_dict(),
            "protocol_sha256": protocol_sha256,
            "created_utc": datetime.now(UTC).isoformat(),
            "metadata": dict(extra_metadata or {}),
        }
        digest = atomic_write_json(out_path, payload, write_sha256_sidecar=True)
        return payload, digest


# ---------------------------------------------------------------------------
# Atomic Shard + SHA-256 Completion Receipt Writer (mirrors exp_qwen4/shards.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShardReceipt:
    """Atomic completion receipt attesting shard SHA-256, protocol hash, and array shapes."""

    shard_filename: str
    protocol_sha256: str
    shard_sha256: str
    arrays: dict[str, dict[str, Any]]
    created_utc: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def receipt_path_for_shard(shard_path: str | Path) -> Path:
    """Return canonical sidecar completion receipt path '<stem>.receipt.json'."""
    p = Path(shard_path)
    return p.with_suffix(".receipt.json")


def write_atomic_npz_shard(
    shard_path: str | Path,
    arrays: Mapping[str, np.ndarray],
    *,
    protocol_sha256: str,
    metadata: Mapping[str, Any] | None = None,
    compressed: bool = True,
) -> ShardReceipt:
    """Atomically write a finite-checked .npz shard and its SHA-256 completion receipt.

    Refuses non-finite values fail-closed before touching disk. Writes to a temporary file
    and uses atomic rename before emitting the companion .receipt.json.
    """
    if not protocol_sha256 or not protocol_sha256.strip():
        raise ValueError("protocol_sha256 must be non-empty")
    if not arrays:
        raise ValueError("arrays mapping must contain at least one array")

    checked: dict[str, np.ndarray] = {}
    arrays_meta: dict[str, dict[str, Any]] = {}
    for name, arr in arrays.items():
        np_arr = np.asarray(arr)
        if np.issubdtype(np_arr.dtype, np.floating) or np.issubdtype(
            np_arr.dtype, np.complexfloating
        ):
            if not np.isfinite(np_arr).all():
                raise ShardIntegrityError(
                    f"Refusing to commit shard {shard_path}: array {name!r} contains NaN/Inf."
                )
        checked[name] = np_arr
        arrays_meta[name] = {
            "shape": list(np_arr.shape),
            "dtype": str(np_arr.dtype),
        }

    target = Path(shard_path)
    if target.suffix != ".npz":
        raise ValueError(f"shard_path must end with '.npz', got {target!s}")
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp = target.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        if compressed:
            np.savez_compressed(stream, **checked)
        else:
            np.savez(stream, **checked)
    tmp.replace(target)

    shard_digest = file_sha256(target)
    receipt = ShardReceipt(
        shard_filename=target.name,
        protocol_sha256=protocol_sha256.strip(),
        shard_sha256=shard_digest,
        arrays=arrays_meta,
        created_utc=datetime.now(UTC).isoformat(),
        metadata=dict(metadata or {}),
    )
    atomic_write_json(receipt_path_for_shard(target), receipt.to_dict(), write_sha256_sidecar=True)
    return receipt


def verify_shard_receipt(
    shard_path: str | Path,
    *,
    expected_protocol_sha256: str,
) -> ShardReceipt:
    """Verify a shard exists, matches expected protocol_sha256, and matches its SHA-256 receipt."""
    target = Path(shard_path)
    rcpt_path = receipt_path_for_shard(target)
    if not target.is_file():
        raise ShardIntegrityError(f"Shard file missing: {target}")
    if not rcpt_path.is_file():
        raise ShardIntegrityError(f"Shard completion receipt missing: {rcpt_path}")

    raw = json.loads(rcpt_path.read_text(encoding="utf-8"))
    if raw.get("protocol_sha256") != expected_protocol_sha256:
        raise ShardIntegrityError(
            f"Protocol mismatch for {target.name}: receipt has {raw.get('protocol_sha256')!r}, "
            f"expected {expected_protocol_sha256!r}."
        )
    actual_sha = file_sha256(target)
    if actual_sha != raw.get("shard_sha256"):
        raise ShardIntegrityError(
            f"SHA-256 mismatch for {target.name}: expected {raw.get('shard_sha256')!r}, "
            f"computed {actual_sha!r}."
        )
    return ShardReceipt(
        shard_filename=str(raw["shard_filename"]),
        protocol_sha256=str(raw["protocol_sha256"]),
        shard_sha256=str(raw["shard_sha256"]),
        arrays=dict(raw["arrays"]),
        created_utc=str(raw["created_utc"]),
        metadata=dict(raw.get("metadata", {})),
    )


def load_verified_npz_shard(
    shard_path: str | Path,
    *,
    expected_protocol_sha256: str,
) -> tuple[dict[str, np.ndarray], ShardReceipt]:
    """Verify receipt & SHA-256, then load all arrays checking recorded shapes and finiteness."""
    receipt = verify_shard_receipt(shard_path, expected_protocol_sha256=expected_protocol_sha256)
    out: dict[str, np.ndarray] = {}
    with np.load(Path(shard_path), allow_pickle=False) as z:
        for name, spec in receipt.arrays.items():
            if name not in z.files:
                raise ShardIntegrityError(f"Array {name!r} missing from shard {shard_path}")
            arr = z[name]
            if list(arr.shape) != spec["shape"]:
                raise ShardIntegrityError(
                    f"Shape mismatch for {name!r} in {shard_path}: "
                    f"expected {spec['shape']}, got {list(arr.shape)}"
                )
            if (
                np.issubdtype(arr.dtype, np.floating)
                or np.issubdtype(arr.dtype, np.complexfloating)
            ) and not np.isfinite(arr).all():
                raise ShardIntegrityError(f"Non-finite values in {name!r} of {shard_path}")
            out[name] = arr
    return out, receipt
