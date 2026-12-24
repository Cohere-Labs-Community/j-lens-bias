"""Push-button P3 Gate 0-4 TorchTPU 0.3.0 smoke & 28-quad parity/timing pilot harness.

Runs cleanly in two modes:
  1. --device cpu --mock : Pure CPU PyTorch verification exercising every Gate 0-4 code path,
     disk-staging guard, operator fallback trigger, synthetic M1-M7 parity/replay check,
     primal-linearization VJP/RelP check, and 28-quad manifest + SHA-256 receipt writer.
  2. --device tpu        : Live push-button execution on a 4-chip TPU v6e host (ct6e-standard-4t,
     4 x v6e, TORCH_TPU_TOPOLOGY=2,2,1, torch==2.15.0+cpu, torch-tpu==0.3.0,
     transformers==5.27.1, libtpu==0.0.54, zero jax/wandb).

Live 4-rank TorchTPU launch (python -m torch.tpu.distributed prints VAR=VAL without export):
  set -a && eval "$(python -m torch.tpu.distributed)" && set +a && \
    torchrun --standalone --nproc-per-node=4 -m causal_lenses.infrastructure.tpu_pilot_gates \
      --device tpu --gates 0,1 --wave stage_1a --mode parity
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from causal_lenses.infrastructure.manifest import atomic_write_json, object_sha256
from causal_lenses.infrastructure.synthetic_reference import (
    STATIC_BUCKET_WIDTHS,
    Gemma4RMSNorm,
    TinyGemma4Layer,
    TinyQwen4Layer,
    TinyReferenceLM,
    patched_autograd_relp_single_layer,
    relp_primal_vjp_single_layer,
    run_parallel_experts_4rank,
)
from causal_lenses.models.registry import CORE_MODELS

PINNED_TPU_STACK: dict[str, str] = {
    "torch": "2.15.0+cpu",
    "torch_tpu": "0.3.0",
    "transformers": "5.27.1",
    "libtpu": "0.0.54",
    "TORCH_TPU_TOPOLOGY": "2,2,1",
    "world_size": "4",
}

FORBIDDEN_TPU_VENV_PACKAGES: tuple[str, ...] = ("jax", "jaxlib", "wandb")

_DIST_NAME_BY_MODULE: dict[str, str] = {
    "torch_tpu": "torch-tpu",
    "transformers": "transformers",
    "libtpu": "libtpu",
}

TORCHTPU_LAUNCH_CMD_TEMPLATE = (
    'set -a && eval "$(python -m torch.tpu.distributed)" && set +a && '
    "torchrun --standalone --nproc-per-node=4 -m causal_lenses.infrastructure.tpu_pilot_gates "
    "--device tpu --gates 0,1 --wave {wave} --mode {mode}"
)

V6E_CHIPS_PER_HOST = 4
V6E_HBM_CAPACITY_GIB_PER_CHIP = 32.0
V6E_ESTIMATED_USABLE_HBM_GIB_PER_CHIP = 29.0
BOOT_DISK_FREE_BASELINE_GIB = 284.43
ALL_SEVEN_CORE_DISK_GIB = 354.45

# Track 3 §3.1 verified disk-safe staging waves on 4-chip TPU v6e (284.43 GiB free boot disk)
DISK_STAGING_WAVES: dict[str, dict[str, Any]] = {
    "stage_1a": {
        "models": ("M1", "M7"),
        "disk_gib": 56.75,
        "description": "Wave 1 fast start: M1 (8.68 GiB) + M7 (48.07 GiB)",
    },
    "stage_1b": {
        "models": ("M3", "M4"),
        "disk_gib": 172.81,
        "description": "Wave 1 Qwen MoE pair: M3 (66.97 GiB) + M4 (105.84 GiB, HostNgrams mmap)",
    },
    "stage_2": {
        "models": ("M2", "M5", "M6"),
        "disk_gib": 124.89,
        "description": "Wave 2 remaining core: M2 (51.75 GiB) + M5 (14.89 GiB) + M6 (58.25 GiB)",
    },
}

# Track 3 §3.1 verified per-chip weight HBM (GiB) under recommended v6e-4 layout
RECOMMENDED_CHIP_WEIGHT_HBM_GIB: dict[str, float] = {
    "M1": 7.83,
    "M2": 16.08,
    "M3": 19.56,
    "M4": 20.26,
    "M5": 13.90,
    "M6": 16.26,
    "M7": 15.10,
}

NON_TEXT_WEIGHT_PREFIXES: tuple[str, ...] = (
    "model.visual.",
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.embed_audio.",
    "mtp.",
)


class DiskStagingBudgetError(RuntimeError):
    """Raised fail-closed when staging checkpoints would violate boot-disk headroom."""


class EnvironmentLockError(RuntimeError):
    """Raised fail-closed when TorchTPU 0.3.0 environment or precision locks are violated."""


class LiveCheckpointRequiredError(RuntimeError):
    """Raised fail-closed when live (mock=False) Gates 2-4 lack real checkpoint/device adapters."""


def format_torchtpu_launch_command(
    *,
    wave_name: str = "stage_1a",
    mode: str = "parity",
    out_dir: str | Path | None = None,
) -> str:
    """Emit the exact 4-rank TorchTPU 0.3.0 launch command exporting torch.tpu.distributed vars."""
    cmd = TORCHTPU_LAUNCH_CMD_TEMPLATE.format(wave=wave_name, mode=mode)
    if out_dir is not None:
        cmd = f"{cmd} --out-dir {out_dir}"
    return cmd


def get_installed_package_version(module_name: str, *, mock: bool = False) -> str:
    """Resolve installed package version, using importlib.metadata for torch-tpu.

    torch_tpu==0.3.0 has no torch_tpu.__version__ attribute; read its version via
    importlib.metadata.version("torch-tpu"), falling back gracefully only in CPU mock mode.
    """
    dist_name = _DIST_NAME_BY_MODULE.get(module_name, module_name)
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return "NOT_INSTALLED"

    if module_name == "torch_tpu":
        try:
            return str(importlib.metadata.version(dist_name))
        except importlib.metadata.PackageNotFoundError:
            if mock:
                return str(getattr(mod, "__version__", "NOT_INSTALLED"))
            raise EnvironmentLockError(
                "torch_tpu imported, but importlib.metadata.version('torch-tpu') failed; "
                "refusing unverified live TorchTPU version."
            ) from None

    mod_ver = getattr(mod, "__version__", None)
    if mod_ver is not None:
        return str(mod_ver)
    try:
        return str(importlib.metadata.version(dist_name))
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED" if mock else "unknown"


def synchronize_device(*, device: str = "cpu", mock: bool = False) -> bool:
    """Synchronize accelerator ops via torch.accelerator.synchronize().

    torch.tpu.synchronize() raises RuntimeError on torch-tpu==0.3.0 (internal API);
    always use torch.accelerator.synchronize() whenever synchronizing TPU operations.
    """
    if mock or device == "cpu":
        return False
    if not (hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize")):
        raise EnvironmentLockError(
            "torch.accelerator.synchronize() is unavailable; refusing broken "
            "torch.tpu.synchronize() on torch-tpu==0.3.0."
        )
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()
        return True
    return False


def ensure_tpu_distributed_group(
    *,
    mock: bool,
    backend: str = "tpu_dist",
    expected_world_size: int = V6E_CHIPS_PER_HOST,
    auto_init: bool = False,
) -> tuple[int, int, bool]:
    """Validate (and optionally initialize) the live 4-rank TorchTPU distributed process group.

    Returns (rank, world_size, initialized_by_caller). Fails closed when mock=False and no
    distributed process group is active, preventing silent CPU shard simulation fallback.
    """
    if mock:
        return 0, 1, False
    if not torch.distributed.is_available():
        raise EnvironmentLockError(
            "torch.distributed is unavailable; cannot run live 4-rank TorchTPU collectives."
        )
    created = False
    if not torch.distributed.is_initialized():
        if auto_init:
            torch.distributed.init_process_group(backend)
            created = True
        else:
            raise EnvironmentLockError(
                f"Live TPU execution requires an initialized {expected_world_size}-rank "
                f"torch.distributed group (backend={backend!r}); refusing silent CPU fallback. "
                f"Launch via: {format_torchtpu_launch_command()}"
            )
    world = int(torch.distributed.get_world_size())
    rank = int(torch.distributed.get_rank())
    if world != expected_world_size:
        raise EnvironmentLockError(
            f"Expected {expected_world_size}-rank TorchTPU world_size, got world_size={world}."
        )
    return rank, world, created


def _publish_rank0_json_receipt(
    out_path: Path,
    payload: Mapping[str, Any],
    *,
    rank: int,
    mock: bool,
) -> dict[str, Any]:
    """Rank-0 sole atomic JSON + .sha256 writer synchronized across workers via dist.barrier."""
    sidecar = out_path.with_suffix(out_path.suffix + ".sha256")
    if rank == 0:
        sha = atomic_write_json(out_path, payload, write_sha256_sidecar=True)
    else:
        sha = ""
    if not mock and torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    if rank != 0 and sidecar.is_file():
        sha = sidecar.read_text(encoding="utf-8").strip().split()[0]
    return {
        "path": str(out_path),
        "sha256": sha,
        "sha256_sidecar": str(sidecar),
        "written_by_rank": 0,
        "observer_rank": int(rank),
    }


@dataclass(frozen=True)
class PrecisionLockState:
    """Recorded TorchTPU 0.3.0 numerical precision & dynamo locks."""

    allow_excess_precision: bool
    float32_matmul_precision: str
    dynamo_recompile_limit: int
    m4_autocast_disabled: bool
    mode: str


def check_disk_staging_budget(
    wave_name: str,
    *,
    free_disk_gib: float,
    min_headroom_gib: float = 25.0,
    models_override: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed boot-disk staging guard enforcing Stage 1A / 1B / 2 wave budgets."""
    if models_override is not None:
        unknown = [m for m in models_override if m not in CORE_MODELS]
        if unknown:
            raise ValueError(f"Unknown core model IDs: {unknown}")
        required_gib = round(sum(float(CORE_MODELS[m].disk_gib or 0.0) for m in models_override), 2)
        models = tuple(models_override)
    else:
        if wave_name not in DISK_STAGING_WAVES:
            raise ValueError(
                f"Unknown wave_name={wave_name!r}; expected one of {sorted(DISK_STAGING_WAVES)}"
            )
        wave = DISK_STAGING_WAVES[wave_name]
        required_gib = float(wave["disk_gib"])
        models = tuple(wave["models"])

    remaining_gib = round(float(free_disk_gib) - required_gib, 2)
    if remaining_gib < min_headroom_gib:
        raise DiskStagingBudgetError(
            f"Disk staging refused for {wave_name!r} ({models}): requires {required_gib:.2f} GiB "
            f"+ {min_headroom_gib:.2f} GiB headroom, but free disk is {free_disk_gib:.2f} GiB "
            f"(remaining={remaining_gib:.2f} GiB). Evict prior HF cache before downloading."
        )
    return {
        "passed": True,
        "wave": wave_name,
        "models": list(models),
        "required_disk_gib": required_gib,
        "free_disk_gib": round(float(free_disk_gib), 2),
        "remaining_headroom_gib": remaining_gib,
        "min_headroom_gib": float(min_headroom_gib),
    }


def apply_torchtpu_precision_locks(
    *,
    mode: str = "parity",
    recompile_limit: int = 64,
    mock: bool = False,
) -> PrecisionLockState:
    """Apply mandatory TorchTPU 0.3.0 locks (parity/causal_replay='highest', prod_vjp='high')."""
    if mode not in {"parity", "causal_replay", "production_vjp"}:
        raise ValueError(
            f"mode must be 'parity', 'causal_replay', or 'production_vjp', got {mode!r}"
        )
    matmul_prec = "highest" if mode in {"parity", "causal_replay"} else "high"
    torch.set_float32_matmul_precision(matmul_prec)
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.recompile_limit = int(recompile_limit)

    allow_excess = False
    if hasattr(torch, "tpu") and not mock:
        torch.tpu.allow_excess_precision = False
        allow_excess = bool(getattr(torch.tpu, "allow_excess_precision", False))

    if torch.is_autocast_enabled("cpu"):
        raise EnvironmentLockError("torch.autocast must be OFF for M4 (#51928 guard).")

    return PrecisionLockState(
        allow_excess_precision=allow_excess,
        float32_matmul_precision=matmul_prec,
        dynamo_recompile_limit=int(recompile_limit),
        m4_autocast_disabled=not torch.is_autocast_enabled("cpu"),
        mode=mode,
    )


def query_hbm_telemetry(*, mock: bool = False, mock_allocated_gib: float = 0.0) -> dict[str, Any]:
    """Query HBM via torch.accelerator API (never missing torch.tpu.memory_allocated)."""
    has_accel_api = hasattr(torch, "accelerator") and all(
        hasattr(torch.accelerator, fn)
        for fn in ("memory_allocated", "max_memory_allocated", "reset_peak_memory_stats")
    )
    if mock or not (has_accel_api and torch.accelerator.is_available()):
        peak_gib = round(float(mock_allocated_gib), 4)
        headroom_pct = round(
            100.0
            * max(0.0, V6E_HBM_CAPACITY_GIB_PER_CHIP - peak_gib)
            / V6E_HBM_CAPACITY_GIB_PER_CHIP,
            2,
        )
        return {
            "api": "torch.accelerator (mock_cpu_fallback)",
            "torch_accelerator_api_present": has_accel_api,
            "uses_deprecated_torch_tpu_memory_allocated": False,
            "allocated_gib": peak_gib,
            "max_allocated_gib": peak_gib,
            "capacity_gib_per_chip": V6E_HBM_CAPACITY_GIB_PER_CHIP,
            "estimated_usable_gib_per_chip": V6E_ESTIMATED_USABLE_HBM_GIB_PER_CHIP,
            "headroom_pct": headroom_pct,
        }

    alloc_bytes = int(torch.accelerator.memory_allocated())
    peak_bytes = int(torch.accelerator.max_memory_allocated())
    alloc_gib = alloc_bytes / (1024**3)
    peak_gib = peak_bytes / (1024**3)
    headroom_pct = round(
        100.0 * max(0.0, V6E_HBM_CAPACITY_GIB_PER_CHIP - peak_gib) / V6E_HBM_CAPACITY_GIB_PER_CHIP,
        2,
    )
    return {
        "api": "torch.accelerator",
        "torch_accelerator_api_present": True,
        "uses_deprecated_torch_tpu_memory_allocated": False,
        "allocated_gib": round(alloc_gib, 4),
        "max_allocated_gib": round(peak_gib, 4),
        "capacity_gib_per_chip": V6E_HBM_CAPACITY_GIB_PER_CHIP,
        "estimated_usable_gib_per_chip": V6E_ESTIMATED_USABLE_HBM_GIB_PER_CHIP,
        "headroom_pct": headroom_pct,
    }


def reset_hbm_peak_stats(*, mock: bool = False) -> None:
    """Reset peak accelerator memory stats using torch.accelerator.reset_peak_memory_stats()."""
    if not mock and hasattr(torch, "accelerator") and torch.accelerator.is_available():
        torch.accelerator.reset_peak_memory_stats()


def run_gate0_env_and_locks(
    *,
    device: str = "cpu",
    mock: bool = True,
    wave_name: str = "stage_1a",
    mode: str = "parity",
    free_disk_gib: float | None = None,
    simulated_env: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Gate 0: verify pinned TorchTPU 0.3.0 env, zero jax/wandb, precision locks, HBM, disk."""
    detected_forbidden: list[str] = []
    if simulated_env is not None:
        versions = dict(simulated_env.get("versions", {}))
        topology = str(simulated_env.get("TORCH_TPU_TOPOLOGY", ""))
        world_size = int(simulated_env.get("world_size", 0))
        detected_forbidden = [
            p for p in FORBIDDEN_TPU_VENV_PACKAGES if p in set(simulated_env.get("installed", ()))
        ]
    else:
        versions = {"torch": torch.__version__}
        for pkg in ("torch_tpu", "transformers", "libtpu"):
            versions[pkg] = get_installed_package_version(pkg, mock=mock)
        for pkg in FORBIDDEN_TPU_VENV_PACKAGES:
            try:
                importlib.import_module(pkg)
                detected_forbidden.append(pkg)
            except ImportError:
                pass
        topology = os.environ.get("TORCH_TPU_TOPOLOGY", "2,2,1" if mock else "")
        world_size = int(os.environ.get("WORLD_SIZE", "4" if mock else "1"))

    if detected_forbidden:
        raise EnvironmentLockError(
            f"Forbidden packages present in model venv: {detected_forbidden} "
            "(keep jax/jaxlib/wandb strictly isolated from TorchTPU venvs)."
        )

    version_mismatches: dict[str, dict[str, str]] = {}
    if not mock or simulated_env is not None:
        for pkg in ("torch", "torch_tpu", "transformers", "libtpu"):
            expected = PINNED_TPU_STACK[pkg]
            got = versions.get(pkg, "MISSING")
            if got != expected:
                version_mismatches[pkg] = {"expected": expected, "got": got}
        if topology != PINNED_TPU_STACK["TORCH_TPU_TOPOLOGY"]:
            version_mismatches["TORCH_TPU_TOPOLOGY"] = {
                "expected": PINNED_TPU_STACK["TORCH_TPU_TOPOLOGY"],
                "got": topology,
            }
        if str(world_size) != PINNED_TPU_STACK["world_size"]:
            version_mismatches["world_size"] = {
                "expected": PINNED_TPU_STACK["world_size"],
                "got": str(world_size),
            }
        if version_mismatches:
            raise EnvironmentLockError(
                f"Pinned TorchTPU 0.3.0 stack mismatch: {version_mismatches}"
            )
    else:
        # In pure CPU mock mode without simulated_env, verify torch==2.15.0+cpu strictly
        if versions["torch"] != PINNED_TPU_STACK["torch"]:
            raise EnvironmentLockError(
                f"Expected torch=={PINNED_TPU_STACK['torch']}, got {versions['torch']!r}"
            )

    lock_state = apply_torchtpu_precision_locks(mode=mode, recompile_limit=64, mock=mock)
    reset_hbm_peak_stats(mock=mock)
    hbm = query_hbm_telemetry(mock=mock, mock_allocated_gib=0.0)

    if free_disk_gib is None:
        if mock:
            free_disk_gib = BOOT_DISK_FREE_BASELINE_GIB
        else:
            usage = shutil.disk_usage("/")
            free_disk_gib = usage.free / (1024**3)
    disk_report = check_disk_staging_budget(wave_name, free_disk_gib=free_disk_gib)

    return {
        "gate": "gate_0_env_locks_hbm_disk",
        "passed": True,
        "device": device,
        "mock": mock,
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
        "versions": versions,
        "topology": topology,
        "world_size": world_size,
        "forbidden_packages_detected": detected_forbidden,
        "precision_locks": asdict(lock_state),
        "sync_api": "torch.accelerator.synchronize",
        "uses_deprecated_torch_tpu_synchronize": False,
        "live_launch_command": format_torchtpu_launch_command(wave_name=wave_name, mode=mode),
        "hbm_watermark": hbm,
        "disk_staging": disk_report,
    }


def _reference_grouped_mm_loop(
    x_sorted: torch.Tensor,
    weights: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Reference per-expert matmul supporting empty bins (group_size == 0) in fwd & bwd."""
    # x_sorted: (N, D_in), weights: (E, D_out, D_in), offs: (E,) int32 cumsum
    pieces: list[torch.Tensor] = []
    start = 0
    for e_idx in range(weights.shape[0]):
        end = int(offs[e_idx].item())
        if end > start:
            pieces.append(F.linear(x_sorted[start:end], weights[e_idx]))
        start = end
    if not pieces:
        return x_sorted.new_empty((0, weights.shape[1]))
    return torch.cat(pieces, dim=0)


def _try_grouped_mm_with_empty_bins(
    num_experts: int,
    *,
    d_in: int = 32,
    d_out: int = 32,
    n_tokens: int = 40,
    top_k: int = 4,
    device: str = "cpu",
    simulate_failure: bool = False,
) -> dict[str, Any]:
    """Micro-test F.grouped_mm (or fallback) with deliberately empty expert bins (group_size==0)."""
    gen = torch.Generator().manual_seed(100 + num_experts)
    # Deliberately restrict active experts to <= 40% of num_experts to force many empty bins
    active_pool = max(4, num_experts // 3)
    expert_ids = torch.randint(
        0, active_pool, (n_tokens * top_k,), generator=gen, dtype=torch.int32
    )
    counts = torch.histc(expert_ids.float(), bins=num_experts, min=0, max=num_experts - 1).to(
        torch.int32
    )
    empty_bins = int((counts == 0).sum().item())
    assert empty_bins > 0, "Test must force empty expert bins (group_size == 0)"

    order = torch.argsort(expert_ids, stable=True)
    offs = counts.cumsum(dim=0).to(torch.int32)

    dtype = torch.bfloat16
    x_cpu = torch.randn(n_tokens * top_k, d_in, generator=gen, dtype=dtype)[order]
    w_cpu = (torch.randn(num_experts, d_out, d_in, generator=gen) * 0.1).to(dtype)

    x_ref = x_cpu.clone().detach().requires_grad_(True)
    w_ref = w_cpu.clone().detach().requires_grad_(True)
    y_ref = _reference_grouped_mm_loop(x_ref, w_ref, offs)
    grad_out = torch.randn(y_ref.shape, generator=gen, dtype=dtype)
    (gx_ref,) = torch.autograd.grad(y_ref, x_ref, grad_outputs=grad_out)

    if simulate_failure:
        return {
            "num_experts": num_experts,
            "empty_bins": empty_bins,
            "fwd_passed": False,
            "bwd_passed": False,
            "error": "Simulated TorchTPU 0.3.0 #7266 empty-bin / backward grouped_mm failure",
        }

    grouped_mm_fn = getattr(F, "grouped_mm", None)
    if grouped_mm_fn is None:
        return {
            "num_experts": num_experts,
            "empty_bins": empty_bins,
            "fwd_passed": False,
            "bwd_passed": False,
            "error": "torch.nn.functional.grouped_mm unavailable in this PyTorch build",
        }

    try:
        x_dev = x_cpu.to(device).detach().requires_grad_(True)
        w_dev = w_cpu.transpose(-1, -2).contiguous().to(device).detach().requires_grad_(True)
        offs_dev = offs.to(device)
        y_dev = grouped_mm_fn(x_dev, w_dev, offs=offs_dev)
        (gx_dev,) = torch.autograd.grad(y_dev, x_dev, grad_outputs=grad_out.to(device))
        synchronize_device(device=device, mock=(device == "cpu"))
        fwd_err = float((y_dev.cpu().float() - y_ref.float()).abs().max().item())
        bwd_err = float((gx_dev.cpu().float() - gx_ref.float()).abs().max().item())
        finite_ok = bool(torch.isfinite(y_dev).all().item() and torch.isfinite(gx_dev).all().item())
        fwd_ok = finite_ok and fwd_err <= 5e-2
        bwd_ok = finite_ok and bwd_err <= 5e-2
        return {
            "num_experts": num_experts,
            "empty_bins": empty_bins,
            "fwd_max_abs_err": fwd_err,
            "bwd_max_abs_err": bwd_err,
            "fwd_passed": fwd_ok,
            "bwd_passed": bwd_ok,
            "error": None if (fwd_ok and bwd_ok) else "Tolerance exceeded",
        }
    except Exception as exc:
        # On CPU, F.grouped_mm may lack bf16/empty-bin support; surface fallback trigger cleanly.
        return {
            "num_experts": num_experts,
            "empty_bins": empty_bins,
            "fwd_passed": False,
            "bwd_passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _get_tpu_compiled_executables_count() -> int | None:
    """Read TpuBackend._num_compiled_executables when the 'tpu' Dynamo backend is registered."""
    try:
        from torch._dynamo.backends import registry as dynamo_registry

        backend = dynamo_registry.lookup_backend("tpu")
    except Exception:
        return None
    count = getattr(backend, "_num_compiled_executables", None)
    return int(count) if count is not None else None


def verify_static_bucket_compilation(
    *,
    device: str = "cpu",
    mock: bool = True,
    recompile_limit: int = 64,
    compile_backend: str | None = None,
    fullgraph: bool = True,
) -> dict[str, Any]:
    """Exercise real torch.compile across all 13 static bucket widths (#7618).

    PyTorch 2.15 leaves counters['frames'] empty under fullgraph=True, so compilation and
    pass-2 zero-recompile invariance are verified via counters['stats']['unique_graphs']
    and (on TPU when present) TpuBackend._num_compiled_executables.
    """
    bucket_widths = list(STATIC_BUCKET_WIDTHS)
    backend = compile_backend or ("tpu" if (device == "tpu" and not mock) else "aot_eager")

    torch._dynamo.reset()
    torch._dynamo.config.recompile_limit = int(recompile_limit)
    torch._dynamo.utils.counters.clear()

    def _bucket_kernel(x: torch.Tensor) -> torch.Tensor:
        return (x * 2.0 + 1.0).sum()

    compiled_kernel = torch.compile(
        _bucket_kernel,
        backend=backend,
        fullgraph=fullgraph,
        dynamic=False,
    )

    check_tpu_execs = backend == "tpu"
    tpu_exec_before = _get_tpu_compiled_executables_count() if check_tpu_execs else None
    compile_error: str | None = None
    pass1_outputs_ok = True
    pass2_outputs_ok = True

    # Pass 1: cold compile across all 13 static bucket widths [8..256]
    try:
        for w in bucket_widths:
            t = torch.ones((1, w, 8), dtype=torch.float32, device=device)
            out = compiled_kernel(t)
            if abs(float(out.cpu().item()) - float(3 * w * 8)) > 1e-4:
                pass1_outputs_ok = False
        synchronize_device(device=device, mock=mock)
    except Exception as exc:
        compile_error = f"{type(exc).__name__}: {exc}"
        pass1_outputs_ok = False

    pass1_unique_graphs = int(torch._dynamo.utils.counters["stats"].get("unique_graphs", 0))
    pass1_graph_breaks = dict(torch._dynamo.utils.counters.get("graph_break", {}))
    pass1_unimplemented = dict(torch._dynamo.utils.counters.get("unimplemented", {}))
    tpu_exec_after_p1 = _get_tpu_compiled_executables_count() if check_tpu_execs else None

    # Pass 2: warm cache-hit sweep across all 13 widths (MUST produce 0 recompiles!)
    if compile_error is None:
        try:
            for w in bucket_widths:
                t = torch.ones((1, w, 8), dtype=torch.float32, device=device)
                out = compiled_kernel(t)
                if abs(float(out.cpu().item()) - float(3 * w * 8)) > 1e-4:
                    pass2_outputs_ok = False
            synchronize_device(device=device, mock=mock)
        except Exception as exc:
            compile_error = f"{type(exc).__name__}: {exc}"
            pass2_outputs_ok = False
    else:
        pass2_outputs_ok = False

    pass2_unique_graphs = int(torch._dynamo.utils.counters["stats"].get("unique_graphs", 0))
    pass2_unique_graphs_delta = pass2_unique_graphs - pass1_unique_graphs
    tpu_exec_after_p2 = _get_tpu_compiled_executables_count() if check_tpu_execs else None

    tpu_exec_checked = (
        tpu_exec_before is not None
        and tpu_exec_after_p1 is not None
        and tpu_exec_after_p2 is not None
    )
    if tpu_exec_checked:
        assert tpu_exec_before is not None
        assert tpu_exec_after_p1 is not None
        assert tpu_exec_after_p2 is not None
        tpu_exec_pass1_delta: int | None = tpu_exec_after_p1 - tpu_exec_before
        tpu_exec_pass2_delta: int | None = tpu_exec_after_p2 - tpu_exec_after_p1
        tpu_exec_ok = (tpu_exec_pass1_delta == len(bucket_widths)) and (tpu_exec_pass2_delta == 0)
    else:
        tpu_exec_pass1_delta = None
        tpu_exec_pass2_delta = None
        tpu_exec_ok = True

    all_13_compiled = compile_error is None and pass1_unique_graphs == len(bucket_widths)
    pass2_zero_recompiles = compile_error is None and pass2_unique_graphs_delta == 0
    zero_graph_breaks = (len(pass1_graph_breaks) == 0) and (len(pass1_unimplemented) == 0)
    actual_limit = int(getattr(torch._dynamo.config, "recompile_limit", 8))
    prevents_issue_7618 = (
        actual_limit >= len(bucket_widths)
        and actual_limit >= 64
        and all_13_compiled
        and pass2_zero_recompiles
        and zero_graph_breaks
        and tpu_exec_ok
    )
    return {
        "bucket_count": len(bucket_widths),
        "bucket_widths": bucket_widths,
        "compile_backend": backend,
        "fullgraph": bool(fullgraph),
        "dynamo_recompile_limit": actual_limit,
        "pass1_unique_graphs": pass1_unique_graphs,
        "pass2_unique_graphs": pass2_unique_graphs,
        "pass2_unique_graphs_delta": pass2_unique_graphs_delta,
        "pass2_zero_recompiles": pass2_zero_recompiles,
        "graph_break_count": sum(pass1_graph_breaks.values()),
        "unimplemented_count": sum(pass1_unimplemented.values()),
        "tpu_backend_executables_checked": tpu_exec_checked,
        "tpu_exec_pass1_delta": tpu_exec_pass1_delta,
        "tpu_exec_pass2_delta": tpu_exec_pass2_delta,
        "compile_error": compile_error,
        "dynamo_counters_note": (
            "PyTorch 2.15 leaves counters['frames'] empty under fullgraph=True; "
            "verified via counters['stats']['unique_graphs'] and "
            "TpuBackend._num_compiled_executables when present."
        ),
        "prevents_issue_7618_silent_eager_fallback": prevents_issue_7618,
        "passed": pass1_outputs_ok and pass2_outputs_ok and prevents_issue_7618,
    }


def run_gate1_operator_microtests(
    *,
    device: str = "cpu",
    mock: bool = True,
    simulate_grouped_mm_failure: bool = False,
) -> dict[str, Any]:
    """Gate 1: TorchTPU 0.3.0 synthetic operator micro-tests (zero checkpoint download)."""
    torch.manual_seed(2027)

    # 1. torch.linalg.solve_triangular (fp32 fwd + bwd VJP w.r.t. RHS and ut_system)
    c_size = 16 if mock else 64
    heads = 4 if mock else 32
    chunks = 2 if mock else 8
    d_head = 16 if mock else 128
    strict_lower = torch.tril(torch.ones(c_size, c_size, dtype=torch.float32), diagonal=-1)
    eye = torch.eye(c_size, dtype=torch.float32)
    raw_l = torch.randn(1, heads, chunks, c_size, c_size, dtype=torch.float32) * 0.05
    ut_cpu = (eye + strict_lower * raw_l).detach()
    rhs_cpu = torch.randn(1, heads, chunks, c_size, d_head, dtype=torch.float32)
    cot_cpu = torch.randn(1, heads, chunks, c_size, d_head, dtype=torch.float32)

    # FP64 reference
    ut_ref64 = ut_cpu.double().requires_grad_(True)
    rhs_ref64 = rhs_cpu.double().requires_grad_(True)
    sol_ref64 = torch.linalg.solve_triangular(ut_ref64, rhs_ref64, upper=False, unitriangular=True)
    g_ut_ref64, g_rhs_ref64 = torch.autograd.grad(
        sol_ref64, (ut_ref64, rhs_ref64), grad_outputs=cot_cpu.double()
    )

    ut_dev = ut_cpu.to(device).detach().requires_grad_(True)
    rhs_dev = rhs_cpu.to(device).detach().requires_grad_(True)
    sol_dev = torch.linalg.solve_triangular(ut_dev, rhs_dev, upper=False, unitriangular=True)
    g_ut_dev, g_rhs_dev = torch.autograd.grad(
        sol_dev, (ut_dev, rhs_dev), grad_outputs=cot_cpu.to(device)
    )
    synchronize_device(device=device, mock=mock)
    solve_fwd_err = float((sol_dev.cpu().double() - sol_ref64).abs().max().item())
    solve_bwd_rhs_err = float((g_rhs_dev.cpu().double() - g_rhs_ref64).abs().max().item())
    solve_bwd_ut_err = float((g_ut_dev.cpu().double() - g_ut_ref64).abs().max().item())
    solve_passed = solve_fwd_err <= 1e-4 and solve_bwd_rhs_err <= 1e-4 and solve_bwd_ut_err <= 1e-4

    # 2. F.grouped_mm with forced empty expert bins (E=128 and E=256)
    gmm_128 = _try_grouped_mm_with_empty_bins(
        128, device=device, simulate_failure=simulate_grouped_mm_failure
    )
    gmm_256 = _try_grouped_mm_with_empty_bins(
        256, device=device, simulate_failure=simulate_grouped_mm_failure
    )
    grouped_mm_ok = bool(
        gmm_128["fwd_passed"]
        and gmm_128["bwd_passed"]
        and gmm_256["fwd_passed"]
        and gmm_256["bwd_passed"]
    )
    moe_backend_recommendation = "grouped_mm" if grouped_mm_ok else "parallel_experts_fallback"

    # 3. torch.histc (int32 on TPU; float32 fallback on CPU) and torch.searchsorted exact parity
    ids_i32 = torch.randint(0, 256, (512,), dtype=torch.int32)
    hist_ref = torch.bincount(ids_i32.long(), minlength=256).to(torch.int32)
    hist_in = ids_i32.to(device) if device == "tpu" else ids_i32.to(device).float()
    hist_dev = torch.histc(hist_in, bins=256, min=0, max=255).to(torch.int32).cpu()
    histc_exact = bool(torch.equal(hist_ref, hist_dev))

    sorted_seq = torch.linspace(-5.0, 5.0, 256)
    queries = torch.randn(32)
    ss_ref = torch.searchsorted(sorted_seq, queries)
    ss_dev = torch.searchsorted(sorted_seq.to(device), queries.to(device)).cpu()
    searchsorted_exact = bool(torch.equal(ss_ref, ss_dev))

    # 4. Differentiable functional collective vs @torch.no_grad() dist.all_reduce (#7796)
    if not mock:
        import torch.distributed._functional_collectives as funcol

        rank, world, _ = ensure_tpu_distributed_group(mock=False, auto_init=False)
        local_t = (torch.ones(8, 16, device=device) * float(rank + 1)).detach().requires_grad_(True)
        cot_dev = torch.ones(8, 16, device=device)
        reduced = funcol.wait_tensor(funcol.all_reduce(local_t, "sum", group=list(range(world))))
        (grad_local,) = torch.autograd.grad(reduced, local_t, grad_outputs=cot_dev)
        synchronize_device(device=device, mock=mock)
        expected_val = float(world * (world + 1) // 2)
        diff_collective_grad_err = float((grad_local.cpu() - float(world)).abs().max().item())
        with torch.no_grad():
            buf = torch.ones(8, 16, device=device) * float(rank + 1)
            torch.distributed.all_reduce(buf)
            synchronize_device(device=device, mock=mock)
        coll_fwd_err = float((reduced.detach().cpu() - buf.cpu()).abs().max().item())
        coll_fwd_err = max(coll_fwd_err, float((buf.cpu() - expected_val).abs().max().item()))
    else:
        shard_inputs = [torch.randn(8, 16, requires_grad=True) for _ in range(V6E_CHIPS_PER_HOST)]
        diff_sum = torch.stack(shard_inputs, dim=0).sum(dim=0)
        cot_coll = torch.randn(8, 16)
        grads = torch.autograd.grad(diff_sum, shard_inputs, grad_outputs=cot_coll)
        diff_collective_grad_err = max(float((g - cot_coll).abs().max().item()) for g in grads)
        with torch.no_grad():
            nograd_sum = sum(
                (t.detach().clone() for t in shard_inputs[1:]), shard_inputs[0].detach().clone()
            )
        coll_fwd_err = float((diff_sum.detach() - nograd_sum).abs().max().item())
    # #7796: in-place dist.all_reduce on TorchTPU 0.3.0 allocates a 2x temporary buffer
    collective_report = {
        "differentiable_grad_max_abs_err": diff_collective_grad_err,
        "nograd_vs_differentiable_fwd_err": coll_fwd_err,
        "inplace_allreduce_buffer_multiplier_issue_7796": 2.0,
        "recommendation": (
            "Use @torch.no_grad() primal-linearization VJP + dist.all_reduce or "
            "torch.distributed._functional_collectives.all_reduce for autograd"
        ),
        "passed": diff_collective_grad_err <= 1e-6 and coll_fwd_err <= 1e-6,
    }

    # 5. Real torch.compile across all 13 static bucket widths (#7618)
    effective_recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 64)))
    compile_bucket_report = verify_static_bucket_compilation(
        device=device,
        mock=mock,
        recompile_limit=effective_recompile_limit,
        fullgraph=True,
    )

    gate_passed = (
        solve_passed
        and histc_exact
        and searchsorted_exact
        and collective_report["passed"]
        and compile_bucket_report["passed"]
    )
    return {
        "gate": "gate_1_operator_microtests",
        "passed": gate_passed,
        "solve_triangular": {
            "fwd_max_abs_err": solve_fwd_err,
            "bwd_rhs_max_abs_err": solve_bwd_rhs_err,
            "bwd_ut_max_abs_err": solve_bwd_ut_err,
            "passed": solve_passed,
        },
        "grouped_mm_empty_bins": {
            "E128": gmm_128,
            "E256": gmm_256,
            "all_passed": grouped_mm_ok,
        },
        "moe_backend_recommendation": moe_backend_recommendation,
        "histc_int32_exact": histc_exact,
        "searchsorted_exact": searchsorted_exact,
        "collectives_issue_7796": collective_report,
        "static_buckets_issue_7618": compile_bucket_report,
    }


def filter_text_only_keys(weight_keys: Iterable[str]) -> tuple[list[str], list[str]]:
    """Filter safetensors keys to language-model text backbone only (dropping vision/audio/MTP)."""
    kept: list[str] = []
    dropped: list[str] = []
    for k in weight_keys:
        if any(k.startswith(prefix) for prefix in NON_TEXT_WEIGHT_PREFIXES):
            dropped.append(k)
        else:
            kept.append(k)
    return kept, dropped


def expected_m5_dead_kv_keys() -> list[str]:
    """Return the exact 54 dead KV weight keys in google/gemma-4-E4B-it (L24..L41)."""
    keys: list[str] = []
    for layer_idx in range(24, 42):
        for suffix in ("k_proj.weight", "v_proj.weight", "k_norm.weight"):
            keys.append(f"model.language_model.layers.{layer_idx}.self_attn.{suffix}")
    return keys


def run_gate2_checkpoint_and_anatomy(
    *,
    models: Sequence[str] = ("M1", "M2", "M3", "M4", "M5", "M6", "M7"),
    mock: bool = True,
) -> dict[str, Any]:
    """Gate 2: text-only weight filter, HBM budget, M5 54 dead KV keys, M6/M7 k_eq_v, M4 #51928."""
    if not mock:
        raise LiveCheckpointRequiredError(
            "Gate 2 live execution (mock=False) requires real Wave 1 checkpoint loaders on TPU; "
            "refusing to run CPU TinyReferenceLM fixtures under mock=False. Pass --mock on CPU "
            "or run --device tpu --gates 0,1 for zero-checkpoint live TPU hardware verification."
        )
    # Verify text-only filter strips vision/audio/MTP cleanly
    synthetic_keys = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.visual.blocks.0.norm1.weight",
        "model.vision_tower.encoder.weight",
        "model.embed_vision.proj.weight",
        "model.audio_tower.conv.weight",
        "model.embed_audio.proj.weight",
        "mtp.layers.0.mlp.experts.down_proj",
    ]
    kept_keys, dropped_keys = filter_text_only_keys(synthetic_keys)
    filter_ok = len(kept_keys) == 2 and len(dropped_keys) == 6

    per_model_checks: dict[str, dict[str, Any]] = {}
    all_ok = filter_ok

    for mid in models:
        spec = CORE_MODELS[mid]
        chip_hbm = RECOMMENDED_CHIP_WEIGHT_HBM_GIB[mid]
        hbm_fits = chip_hbm < V6E_ESTIMATED_USABLE_HBM_GIB_PER_CHIP
        tiny = TinyReferenceLM(mid, seed=7, dtype=torch.bfloat16 if mid == "M4" else torch.float32)

        entry: dict[str, Any] = {
            "hf_repo": spec.hf_repo,
            "pinned_revision": spec.pinned_revision,
            "recommended_sharding": spec.recommended_sharding,
            "estimated_chip_weight_hbm_gib": chip_hbm,
            "hbm_fits_within_29gib_usable": hbm_fits,
            "early_anchor_layer": spec.early_anchor_layer,
            "late_anchor_layer": spec.late_anchor_layer,
            "diagnostic_anchor_layers": list(spec.diagnostic_anchor_layers),
        }

        if mid == "M4":
            l1 = tiny.layers[1]
            assert isinstance(l1, TinyQwen4Layer) and l1.ple_ngrams is not None
            ple_accel_bytes = l1.ple_ngrams.accelerator_bytes()
            ids = torch.randint(0, 32, (1, 6))
            cache = tiny.forward_full(ids, strict_autocast_guard=True)
            post_l1_dtype = cache.layer_extras[1]["post_layer_dtype"]
            m4_ok = (
                ple_accel_bytes == 0
                and tiny.norm is None
                and post_l1_dtype == "torch.bfloat16"
                and not torch.is_autocast_enabled("cpu")
            )
            entry.update(
                {
                    "host_ngrams_accelerator_bytes": ple_accel_bytes,
                    "has_final_model_norm": tiny.norm is not None,
                    "post_l1_hidden_dtype": post_l1_dtype,
                    "autocast_disabled_issue_51928": not torch.is_autocast_enabled("cpu"),
                    "passed": hbm_fits and m4_ok,
                }
            )
        elif mid == "M5":
            dead_keys = expected_m5_dead_kv_keys()
            scalars = [float(ly.layer_scalar.item()) for ly in tiny.layers]
            reuse_have_no_kv = all(
                ly.self_attn.k_proj is None and ly.self_attn.v_proj is None
                for ly in tiny.layers[tiny.kv_shared_start :]
            )
            m5_ok = (
                len(dead_keys) == 54
                and reuse_have_no_kv
                and tiny.softcap == 30.0
                and all(ly.self_attn.scaling == 1.0 for ly in tiny.layers)
                and spec.diagnostic_anchor_layers == (18, 22)
            )
            entry.update(
                {
                    "expected_dead_kv_keys": len(dead_keys),
                    "reuse_layers_omit_kv_projections": reuse_have_no_kv,
                    "layer_scalar_min_max": [min(scalars), max(scalars)],
                    "final_logit_softcapping": tiny.softcap,
                    "passed": hbm_fits and m5_ok,
                }
            )
        elif mid in {"M6", "M7"}:
            full_layers = [
                ly
                for ly in tiny.layers
                if isinstance(ly, TinyGemma4Layer) and ly.layer_type == "full_attention"
            ]
            v_proj_none_on_full = all(ly.self_attn.v_proj is None for ly in full_layers)
            scaling_one = all(ly.self_attn.scaling == 1.0 for ly in tiny.layers)
            scalars = [float(ly.layer_scalar.item()) for ly in tiny.layers]
            m67_ok = v_proj_none_on_full and scaling_one and tiny.softcap == 30.0
            entry.update(
                {
                    "v_proj_is_none_on_full_attention": v_proj_none_on_full,
                    "attention_scaling_is_1_0": scaling_one,
                    "final_logit_softcapping": tiny.softcap,
                    "layer_scalar_min_max": [min(scalars), max(scalars)],
                }
            )
            if mid == "M7":
                scales = torch.cat(
                    [
                        ly.router.per_expert_scale.detach().float()
                        for ly in tiny.layers
                        if ly.router is not None
                    ]
                )
                entry["router_per_expert_scale_min_max"] = [
                    round(float(scales.min().item()), 4),
                    round(float(scales.max().item()), 4),
                ]
            entry["passed"] = hbm_fits and m67_ok
        else:
            entry["passed"] = hbm_fits

        all_ok = all_ok and bool(entry["passed"])
        per_model_checks[mid] = entry

    return {
        "gate": "gate_2_checkpoint_and_anatomy",
        "passed": all_ok,
        "mock": mock,
        "text_only_filter": {
            "passed": filter_ok,
            "kept_sample": len(kept_keys),
            "dropped_non_text_sample": len(dropped_keys),
        },
        "models": per_model_checks,
    }


def run_gate3_parity_and_replay(
    *,
    models: Sequence[str] = ("M1", "M2", "M3", "M4", "M5", "M6", "M7"),
    mock: bool = True,
) -> dict[str, Any]:
    """Gate 3: right-padding invariance, BS=1 vs BS=2 BF16 diff, cached-suffix replay & 4-rank."""
    if not mock:
        raise LiveCheckpointRequiredError(
            "Gate 3 live execution (mock=False) requires real Wave 1 checkpoint adapters on TPU; "
            "refusing to run CPU TinyReferenceLM fixtures under mock=False."
        )
    per_model: dict[str, dict[str, Any]] = {}
    all_ok = True

    for idx, mid in enumerate(models):
        tiny = TinyReferenceLM(mid, seed=20 + idx, dtype=torch.float32)
        gen = torch.Generator().manual_seed(300 + idx)

        # 1. Right-padding invariance at fixed static bucket width (width=12)
        valid_len = 6
        width = 12
        prefix = torch.randint(1, 50, (2, valid_len), generator=gen)
        pad_a = torch.full((2, width - valid_len), 0, dtype=torch.long)
        pad_b = torch.full((2, width - valid_len), 17, dtype=torch.long)
        ids_a = torch.cat([prefix, pad_a], dim=1)
        ids_b = torch.cat([prefix, pad_b], dim=1)
        out_a = tiny.forward_full(ids_a, lengths=[valid_len, valid_len]).logits[:, valid_len - 1]
        out_b = tiny.forward_full(ids_b, lengths=[valid_len, valid_len]).logits[:, valid_len - 1]
        pad_max_abs = float((out_a - out_b).abs().max().item())
        pad_ok = pad_max_abs <= 1e-5

        # 2. BS=1 vs BS=2 BF16 sensitivity logging (#7616)
        tiny_bf16 = TinyReferenceLM(mid, seed=20 + idx, dtype=torch.bfloat16)
        p1 = prefix[:1]
        p2 = prefix[:1].repeat(2, 1)
        l_bs1 = tiny_bf16.forward_full(p1).logits[0, -1].float()
        l_bs2 = tiny_bf16.forward_full(p2).logits[0, -1].float()
        bs_logit_diff = float((l_bs1 - l_bs2).abs().max().item())
        bs_prob_diff = float((l_bs1.softmax(-1) - l_bs2.softmax(-1)).abs().max().item())

        # 3. Zero-perturbation cached-suffix replay parity
        cache = tiny.forward_full(prefix)
        anchor = tiny.anchor_layer
        replayed = tiny.replay_suffix(
            cache, layer_idx=anchor, edited_write=cache.layer_writes[anchor]
        )
        assert isinstance(replayed, torch.Tensor)
        replay_max_abs = float((replayed - cache.logits).abs().max().item())
        replay_ok = replay_max_abs <= 1e-5

        model_entry: dict[str, Any] = {
            "right_padding_max_abs": pad_max_abs,
            "right_padding_passed": pad_ok,
            "bs1_vs_bs2_bf16_logit_max_abs": bs_logit_diff,
            "bs1_vs_bs2_bf16_prob_max_abs": bs_prob_diff,
            "zero_perturb_replay_max_abs": replay_max_abs,
            "zero_perturb_replay_passed": replay_ok,
        }

        if mid == "M5":
            # Perturb token t < T inside KV-reuse zone (anchor=4) -> EXACT 0.0 delta at T!
            z_mod = cache.layer_writes[anchor].clone()
            z_mod[:, 0, :] += 2.5
            rep_reuse = tiny.replay_suffix(cache, layer_idx=anchor, edited_write=z_mod)
            assert isinstance(rep_reuse, torch.Tensor)
            cross_pos_reuse_delta = float(
                (rep_reuse[:, -1] - cache.logits[:, -1]).abs().max().item()
            )

            # Perturb token t < T at pre-KV-sharing diagnostic anchor (L1) -> NON-ZERO delta at T!
            z_pre = cache.layer_writes[1].clone()
            z_pre[:, 0, :] += 2.5
            rep_pre = tiny.replay_suffix(cache, layer_idx=1, edited_write=z_pre)
            assert isinstance(rep_pre, torch.Tensor)
            cross_pos_pre_delta = float((rep_pre[:, -1] - cache.logits[:, -1]).abs().max().item())

            m5_extra_ok = cross_pos_reuse_delta == 0.0 and cross_pos_pre_delta > 1e-6
            model_entry.update(
                {
                    "m5_kv_reuse_cross_pos_delta": cross_pos_reuse_delta,
                    "m5_pre_kv_sharing_diagnostic_cross_pos_delta": cross_pos_pre_delta,
                    "m5_shared_kv_and_ple_replay_verified": m5_extra_ok,
                }
            )
            replay_ok = replay_ok and m5_extra_ok

        if mid == "M7":
            h1 = cache.layer_extras[anchor]["h_1"]
            h2 = cache.layer_extras[anchor]["h_2"]
            sum_err = float(((h1 + h2) - cache.layer_writes[anchor]).abs().max().item())
            # Measure outer-RMS cross-path coupling on hybrid edits
            dh1 = torch.randn_like(h1) * 0.5
            dh2 = torch.randn_like(h2) * 0.5
            layer_m7 = tiny.layers[anchor]
            assert isinstance(layer_m7, TinyGemma4Layer)
            f00 = layer_m7.post_feedforward_layernorm(h1 + h2)
            f10 = layer_m7.post_feedforward_layernorm(h1 + dh1 + h2)
            f01 = layer_m7.post_feedforward_layernorm(h1 + h2 + dh2)
            f11 = layer_m7.post_feedforward_layernorm(h1 + dh1 + h2 + dh2)
            coupling = float((f11 - f10 - f01 + f00).abs().max().item())
            model_entry.update(
                {
                    "m7_h1_plus_h2_parity_max_abs": sum_err,
                    "m7_outer_norm_cross_path_coupling_max_abs": coupling,
                }
            )
            replay_ok = replay_ok and sum_err == 0.0

        if mid == "M4":
            # Verify BF16 direct 4-stream combine replay parity == 0.0
            cache_bf16 = tiny_bf16.forward_full(prefix)
            rep_bf16 = tiny_bf16.replay_suffix(
                cache_bf16,
                layer_idx=tiny_bf16.anchor_layer,
                edited_write=cache_bf16.layer_writes[tiny_bf16.anchor_layer],
            )
            assert isinstance(rep_bf16, torch.Tensor)
            m4_bf16_err = float((rep_bf16.float() - cache_bf16.logits.float()).abs().max().item())
            model_entry["m4_bf16_combine_replay_max_abs"] = m4_bf16_err
            replay_ok = replay_ok and m4_bf16_err == 0.0

        passed = pad_ok and replay_ok
        model_entry["passed"] = passed
        all_ok = all_ok and passed
        per_model[mid] = model_entry

    # 4. 4-chip cross-rank determinism (ParallelExperts 4-way shard + repeat determinism)
    gen4 = torch.Generator().manual_seed(444)
    gu = torch.randn(8, 32, 16, generator=gen4) * 0.1
    dp = torch.randn(8, 16, 16, generator=gen4) * 0.1
    x_4 = torch.randn(10, 16, generator=gen4)
    idx_4 = torch.randint(0, 8, (10, 2), generator=gen4)
    w_4 = F.softmax(torch.randn(10, 2, generator=gen4), dim=-1)
    out_r1, _ = run_parallel_experts_4rank(gu, dp, x_4, idx_4, w_4, world=4)
    out_r2, _ = run_parallel_experts_4rank(gu, dp, x_4, idx_4, w_4, world=4)
    repeat_exact = bool(torch.equal(out_r1, out_r2))
    all_ok = all_ok and repeat_exact

    return {
        "gate": "gate_3_parity_and_replay",
        "passed": all_ok,
        "mock": mock,
        "models": per_model,
        "four_chip_repeat_determinism_exact": repeat_exact,
    }


def compute_break_even_candidate_count(
    *,
    sunk_setup_host_hours: float,
    exact_replay_ms_per_edit: float,
    predictor_marginal_ms_per_edit: float,
) -> int | None:
    """Compute break-even candidate edit count K* where predictor beats exact suffix replay."""
    savings_ms = float(exact_replay_ms_per_edit) - float(predictor_marginal_ms_per_edit)
    if savings_ms <= 0.0:
        return None
    sunk_ms = float(sunk_setup_host_hours) * 3600.0 * 1000.0
    return int(math.ceil(sunk_ms / savings_ms))


def run_gate4_vjp_and_pilot_manifest(
    *,
    wave_name: str = "stage_1a",
    n_quads: int = 28,
    mock: bool = True,
    out_dir: str | Path | None = None,
    rank: int | None = None,
) -> dict[str, Any]:
    """Gate 4: primal-linearization VJP/RelP check, M4 H_39 vs H_40 hook, & 28-quad manifest."""
    if not mock:
        raise LiveCheckpointRequiredError(
            "Gate 4 live execution (mock=False) requires real Wave 1 checkpoint adapters & VJP "
            "harness on TPU; refusing to benchmark CPU TinyReferenceLM fixtures under mock=False."
        )
    effective_rank = 0 if rank is None else int(rank)
    # 1. rules="true" VJP vs central finite-difference directional derivative (cos > 0.999)
    tiny_m6 = TinyReferenceLM("M6", seed=61, dtype=torch.float64)
    ids = torch.randint(1, 50, (2, 6), generator=torch.Generator().manual_seed(61))
    cache = tiny_m6.forward_full(ids)
    anchor = tiny_m6.anchor_layer
    z0 = cache.layer_writes[anchor].detach().clone()
    v_dir = torch.randn_like(z0, generator=torch.Generator().manual_seed(62))
    v_dir = v_dir / (v_dir.norm() + 1e-12)
    u_cot = torch.randn_like(cache.final_hidden, generator=torch.Generator().manual_seed(63))

    eps = 1e-5
    _, h_plus = tiny_m6.replay_suffix(
        cache, layer_idx=anchor, edited_write=z0 + eps * v_dir, return_final_hidden=True
    )
    _, h_minus = tiny_m6.replay_suffix(
        cache, layer_idx=anchor, edited_write=z0 - eps * v_dir, return_final_hidden=True
    )
    fd_directional = float(((h_plus - h_minus) / (2.0 * eps) * u_cot).sum().item())

    z_req = z0.clone().requires_grad_(True)
    _, h_var = tiny_m6.replay_suffix(
        cache, layer_idx=anchor, edited_write=z_req, return_final_hidden=True
    )
    (vjp_true,) = torch.autograd.grad((h_var * u_cot).sum(), z_req)
    vjp_directional = float((vjp_true * v_dir).sum().item())

    # Vector cosine over random directions to verify full directional agreement
    vjp_proj_list: list[float] = []
    fd_proj_list: list[float] = []
    gen_fd = torch.Generator().manual_seed(64)
    for _ in range(8):
        d_vec = torch.randn(z0.shape, dtype=torch.float64, generator=gen_fd)
        d_vec = d_vec / (d_vec.norm() + 1e-12)
        _, hp = tiny_m6.replay_suffix(
            cache, layer_idx=anchor, edited_write=z0 + eps * d_vec, return_final_hidden=True
        )
        _, hm = tiny_m6.replay_suffix(
            cache, layer_idx=anchor, edited_write=z0 - eps * d_vec, return_final_hidden=True
        )
        fd_proj_list.append(float(((hp - hm) / (2.0 * eps) * u_cot).sum().item()))
        vjp_proj_list.append(float((vjp_true * d_vec).sum().item()))
    vjp_arr = np.asarray(vjp_proj_list, dtype=np.float64)
    fd_arr = np.asarray(fd_proj_list, dtype=np.float64)
    true_vjp_fd_cos = float(
        np.dot(vjp_arr, fd_arr) / (np.linalg.norm(vjp_arr) * np.linalg.norm(fd_arr) + 1e-15)
    )

    # 2. @torch.no_grad() primal-linearization RelP vs patched autograd RelP across M1, M4, M5, M7
    relp_max_abs_by_model: dict[str, float] = {}
    for mid in ("M1", "M4", "M5", "M7"):
        tm = TinyReferenceLM(mid, seed=70 + ord(mid[-1]), dtype=torch.float32)
        t_ids = torch.randint(1, 50, (2, 6), generator=torch.Generator().manual_seed(77))
        t_cache = tm.forward_full(t_ids)
        ly_idx = tm.anchor_layer
        ly = tm.layers[ly_idx]
        res = t_cache.layer_residuals[ly_idx]
        zw = t_cache.layer_writes[ly_idx]
        out_shape = res.shape
        cot = torch.randn(out_shape, generator=torch.Generator().manual_seed(78))
        w_inj = t_cache.layer_extras[ly_idx].get("injection_weights")
        pli = (
            t_cache.per_layer_inputs[:, :, ly_idx, :]
            if t_cache.per_layer_inputs is not None
            else None
        )

        g_primal = relp_primal_vjp_single_layer(
            ly, res, zw, cot, injection_weights=w_inj, per_layer_input=pli
        )
        g_auto = patched_autograd_relp_single_layer(
            ly, res, zw, cot, injection_weights=w_inj, per_layer_input=pli
        )
        relp_max_abs_by_model[mid] = float((g_primal - g_auto).abs().max().item())
        # Confirm Gemma4RMSNorm uses variance_epsilon (no self.eps attribute)
        if isinstance(ly, TinyGemma4Layer):
            assert isinstance(ly.post_feedforward_layernorm, Gemma4RMSNorm)
            assert hasattr(ly.post_feedforward_layernorm, "variance_epsilon")
            assert not hasattr(ly.post_feedforward_layernorm, "eps")

    relp_ok = all(err < 1e-3 for err in relp_max_abs_by_model.values())

    # 3. M4 lyraaaa@0f135a32 (penultimate H_39) vs harmonized final-mixer (H_40) delta hook
    tiny_m4 = TinyReferenceLM("M4", seed=84, dtype=torch.float32)
    m4_ids = torch.randint(1, 50, (4, 6), generator=torch.Generator().manual_seed(85))
    m4_cache = tiny_m4.forward_full(m4_ids)
    assert tiny_m4.hyper_connection_mixer is not None
    h39_mixed, _ = tiny_m4.hyper_connection_mixer.select(m4_cache.penultimate_hidden)
    h40_mixed = m4_cache.final_hidden
    v39 = h39_mixed[:, -1].detach().float()
    v40 = h40_mixed[:, -1].detach().float()
    m4_h39_vs_h40_cos = float(F.cosine_similarity(v39, v40, dim=-1).mean().item())
    m4_h39_vs_h40_mae = float((v39 - v40).abs().mean().item())

    # 4. 28-quad timing / HBM / host-vs-chip-hour / break-even pilot manifest
    t_compile_start = time.perf_counter()
    pilot_model = TinyReferenceLM("M7", seed=99, dtype=torch.float32)
    warmup_ids = torch.randint(1, 50, (2, 8), generator=torch.Generator().manual_seed(99))
    _ = pilot_model.forward_full(warmup_ids)
    xla_compile_seconds = max(1e-6, time.perf_counter() - t_compile_start)

    n_examples = n_quads * 4  # 4 conditions per BBQ structural quad
    t_run_start = time.perf_counter()
    intervention_elapsed = 0.0
    for q_idx in range(n_quads):
        q_ids = torch.randint(1, 50, (4, 8), generator=torch.Generator().manual_seed(1000 + q_idx))
        c_q = pilot_model.forward_full(q_ids)
        t_iv = time.perf_counter()
        edited = c_q.layer_writes[pilot_model.anchor_layer] * 0.95
        _ = pilot_model.replay_suffix(c_q, layer_idx=pilot_model.anchor_layer, edited_write=edited)
        intervention_elapsed += time.perf_counter() - t_iv
    steady_state_seconds = max(1e-6, time.perf_counter() - t_run_start)

    examples_per_sec = float(n_examples / steady_state_seconds)
    per_layer_intervention_ms = float(1000.0 * intervention_elapsed / n_examples)
    total_wall_seconds = xla_compile_seconds + steady_state_seconds
    host_hours = total_wall_seconds / 3600.0
    chip_hours = float(V6E_CHIPS_PER_HOST) * host_hours

    peak_mock_gib = RECOMMENDED_CHIP_WEIGHT_HBM_GIB["M7"] + 1.27
    hbm_stats = query_hbm_telemetry(mock=mock, mock_allocated_gib=peak_mock_gib)

    # Break-even candidate count K* vs exact suffix replay (sunk setup vs marginal cost)
    k_star = compute_break_even_candidate_count(
        sunk_setup_host_hours=0.25,
        exact_replay_ms_per_edit=max(per_layer_intervention_ms, 5.0),
        predictor_marginal_ms_per_edit=0.05,
    )

    manifest: dict[str, Any] = {
        "gate": "gate_4_vjp_and_pilot_manifest",
        "passed": true_vjp_fd_cos > 0.999 and relp_ok,
        "mock": mock,
        "wave": wave_name,
        "vjp_checks": {
            "rules_true_vjp_vs_central_fd_cosine": true_vjp_fd_cos,
            "rules_true_single_dir_vjp": vjp_directional,
            "rules_true_single_dir_fd": fd_directional,
            "relp_primal_vs_patched_autograd_max_abs": relp_max_abs_by_model,
            "relp_parity_passed": relp_ok,
        },
        "m4_lyraaaa_h39_vs_final_h40_hook": {
            "penultimate_asset": "lyraaaa/qwen4-rs-lenses@0f135a32ebef0648c67e27a196bbfc778ae971ee",
            "final_endpoint": "hyper_connection_mixer(H_40)",
            "mean_cosine_similarity": m4_h39_vs_h40_cos,
            "mean_abs_delta": m4_h39_vs_h40_mae,
        },
        "pilot_28_quad_benchmark": {
            "quads_evaluated": int(n_quads),
            "examples_evaluated": int(n_examples),
            "examples_per_sec": round(examples_per_sec, 3),
            "per_layer_intervention_ms": round(per_layer_intervention_ms, 4),
            "xla_compile_seconds": round(xla_compile_seconds, 6),
            "steady_state_runtime_seconds": round(steady_state_seconds, 6),
            "peak_hbm_gib_per_chip": hbm_stats["max_allocated_gib"],
            "hbm_capacity_gib_per_chip": hbm_stats["capacity_gib_per_chip"],
            "hbm_headroom_pct": hbm_stats["headroom_pct"],
            "chips_per_host": V6E_CHIPS_PER_HOST,
            "host_hours": host_hours,
            "chip_hours": chip_hours,
            "break_even_candidate_count_k_star": k_star,
            "backup_target_hint": os.environ.get("CAUSAL_LENSES_MIRROR", "./mirror/causal_lenses/"),
        },
    }

    if out_dir is not None:
        out_path = Path(out_dir) / f"pilot_manifest_{wave_name}.json"
        pub = _publish_rank0_json_receipt(out_path, manifest, rank=effective_rank, mock=mock)
        manifest["receipt"] = {
            "manifest_path": pub["path"],
            "sha256": pub["sha256"],
            "sha256_sidecar": pub["sha256_sidecar"],
            "written_by_rank": pub["written_by_rank"],
            "observer_rank": pub["observer_rank"],
        }
    else:
        manifest["receipt"] = {"manifest_path": None, "sha256": object_sha256(manifest)}

    return manifest


def parse_gates_arg(raw: str | Sequence[int] | None, *, mock: bool) -> tuple[int, ...]:
    """Parse gate selector ('0,1' or (0, 1, 2, 3, 4)); defaults to (0, 1) live, (0..4) mock."""
    if raw is None:
        return (0, 1, 2, 3, 4) if mock else (0, 1)
    if isinstance(raw, str):
        parsed = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    else:
        parsed = tuple(int(x) for x in raw)
    valid = {0, 1, 2, 3, 4}
    if not parsed or any(g not in valid for g in parsed):
        raise ValueError(f"Invalid gates selection: {raw!r}; expected subset of {sorted(valid)}")
    return tuple(sorted(set(parsed)))


def run_all_pilot_gates(
    *,
    device: str = "cpu",
    mock: bool = True,
    wave_name: str = "stage_1a",
    mode: str = "parity",
    free_disk_gib: float | None = None,
    n_quads: int = 28,
    out_dir: str | Path | None = None,
    gates: str | Sequence[int] | None = None,
    auto_init_dist: bool = False,
    rank: int | None = None,
) -> dict[str, Any]:
    """Run selected pilot gates sequentially and publish rank-0 atomic SHA-256 receipts."""
    selected = parse_gates_arg(gates, mock=mock)
    created_dist = False
    effective_rank = 0 if rank is None else int(rank)

    if not mock:
        if any(g in (2, 3, 4) for g in selected):
            raise LiveCheckpointRequiredError(
                f"Live TPU run (mock=False) requested gates {selected}, but Gates 2-4 require "
                "real Wave 1 checkpoint adapters on TPU. Run --device tpu --gates 0,1 for "
                "zero-checkpoint live hardware verification, or pass --mock on CPU."
            )
        if 1 in selected or out_dir is not None:
            effective_rank, _, created_dist = ensure_tpu_distributed_group(
                mock=False, auto_init=auto_init_dist
            )

    try:
        gate_results: dict[str, dict[str, Any]] = {}
        if 0 in selected:
            gate_results["gate_0"] = run_gate0_env_and_locks(
                device=device,
                mock=mock,
                wave_name=wave_name,
                mode=mode,
                free_disk_gib=free_disk_gib,
            )
        if 1 in selected:
            gate_results["gate_1"] = run_gate1_operator_microtests(device=device, mock=mock)
        if 2 in selected:
            gate_results["gate_2"] = run_gate2_checkpoint_and_anatomy(mock=mock)
        if 3 in selected:
            gate_results["gate_3"] = run_gate3_parity_and_replay(mock=mock)
        if 4 in selected:
            gate_results["gate_4"] = run_gate4_vjp_and_pilot_manifest(
                wave_name=wave_name,
                n_quads=n_quads,
                mock=mock,
                out_dir=out_dir,
                rank=effective_rank,
            )

        overall_passed = all(g["passed"] for g in gate_results.values())
        summary: dict[str, Any] = {
            "passed": overall_passed,
            "device": device,
            "mock": mock,
            "wave": wave_name,
            "selected_gates": list(selected),
            "rank": effective_rank,
            "live_launch_command": format_torchtpu_launch_command(
                wave_name=wave_name, mode=mode, out_dir=out_dir
            ),
            "moe_backend_recommendation": (
                gate_results["gate_1"]["moe_backend_recommendation"]
                if "gate_1" in gate_results
                else None
            ),
            "gates": gate_results,
        }
        if out_dir is not None:
            bundle_path = Path(out_dir) / f"tpu_pilot_gates_{wave_name}.json"
            summary["bundle_receipt"] = _publish_rank0_json_receipt(
                bundle_path, summary, rank=effective_rank, mock=mock
            )
        return summary
    finally:
        if created_dist and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tpu-pilot-gates",
        description="Push-button P3 Gate 0-4 TorchTPU 0.3.0 smoke + 28-quad parity/timing harness.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Live 4-rank TorchTPU 0.3.0 launch "
            "(python -m torch.tpu.distributed prints VAR=VAL without export):\n"
            f"  {format_torchtpu_launch_command()}\n"
        ),
    )
    parser.add_argument("--device", choices=("cpu", "tpu"), default="cpu")
    parser.add_argument("--mock", action="store_true", help="Run synthetic CPU mock mode.")
    parser.add_argument(
        "--wave",
        choices=tuple(DISK_STAGING_WAVES.keys()),
        default="stage_1a",
        help="Disk staging wave to validate against boot-disk headroom.",
    )
    parser.add_argument(
        "--mode", choices=("parity", "causal_replay", "production_vjp"), default="parity"
    )
    parser.add_argument(
        "--gates",
        type=str,
        default=None,
        help="Comma-separated gate numbers (default: 0,1 on live TPU; 0,1,2,3,4 in mock mode).",
    )
    parser.add_argument("--free-disk-gib", type=float, default=None)
    parser.add_argument("--quads", type=int, default=28)
    parser.add_argument("--out-dir", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    is_mock = bool(args.mock or args.device == "cpu")
    report = run_all_pilot_gates(
        device=args.device,
        mock=is_mock,
        wave_name=args.wave,
        mode=args.mode,
        free_disk_gib=args.free_disk_gib,
        n_quads=args.quads,
        out_dir=args.out_dir,
        gates=args.gates,
        auto_init_dist=not is_mock,
    )
    if report.get("rank", 0) == 0:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
