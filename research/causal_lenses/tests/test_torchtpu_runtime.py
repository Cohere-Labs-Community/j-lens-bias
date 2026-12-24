"""CPU tests for TorchTPU 0.3.0 startup guards, precision locks, disk staging & atomic shards."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from causal_lenses.infrastructure.torchtpu_runtime import (
    ATEN_MEDIAN_CPU_FALLBACK_REQUIRED,
    CAUSAL_REPLAY_DIAGNOSTIC_BF16_MODE,
    CAUSAL_REPLAY_MATMUL_PRECISION,
    CAUSAL_REPLAY_PRECISION_MODE,
    DEFAULT_CAUSAL_REPLAY_CONFIG,
    DEFAULT_MOE_K_CHUNK,
    DISK_STAGING_STAGES,
    MODEL_DISK_GIB,
    MODEL_HF_REPOS,
    MOE_BACKEND_RECOMMENDATION,
    SOLVE_TRIANGULAR_NATIVE_PASS,
    STAGE1A_BS_DRIFT_NATS_RANGE,
    STAGE1A_M7_TP4_K128_PEAK_HBM_GIB,
    TORCHTPU_DISTRIBUTED_BACKEND,
    TORCHTPU_DISTRIBUTED_EXPORT_SNIPPET,
    USABLE_HBM_GIB_PER_CHIP,
    AutocastGuardError,
    CausalReplayPrecisionConfig,
    CausalReplayPrecisionError,
    DiskBudgetError,
    DiskStagingManager,
    RuntimeGuardError,
    ShardIntegrityError,
    StaticBatchSizeGuard,
    TorchTPURuntimeConfig,
    assert_fixed_batch_size,
    assert_m4_autocast_disabled,
    assert_m4_post_ple_dtype,
    build_torchtpu_distributed_launch_cmd,
    causal_replay_precision_context,
    disable_m4_autocast,
    fp32_matmul_precision_context,
    get_peak_memory_stats,
    get_torchtpu_version,
    hf_cache_dir_name,
    init_torchtpu_distributed_group,
    initialize_torchtpu_runtime,
    inspect_compiled_graph_count,
    load_verified_npz_shard,
    materialize_meta_buffers,
    reset_peak_memory_stats,
    safe_tensor_median,
    synchronize_accelerator,
    validate_causal_replay_precision,
    verify_shard_receipt,
    write_atomic_npz_shard,
)


def test_runtime_config_enforces_track3_locks_and_rejects_medium_precision() -> None:
    cfg = TorchTPURuntimeConfig()
    assert cfg.float32_matmul_precision == "high"
    assert cfg.allow_excess_precision is False
    assert cfg.recompile_limit == 64
    assert cfg.model_load_kwargs() == {"attn_implementation": "eager", "use_cache": False}
    assert cfg.forward_kwargs() == {"use_cache": False}

    with pytest.raises(ValueError, match="medium"):
        TorchTPURuntimeConfig(float32_matmul_precision="medium")
    with pytest.raises(ValueError, match="allow_excess_precision"):
        TorchTPURuntimeConfig(allow_excess_precision=True)
    with pytest.raises(ValueError, match="recompile_limit"):
        TorchTPURuntimeConfig(recompile_limit=8)
    with pytest.raises(ValueError, match="eager"):
        TorchTPURuntimeConfig(attn_implementation="sdpa")
    with pytest.raises(ValueError, match="use_cache"):
        TorchTPURuntimeConfig(use_cache=True)


def test_initialize_torchtpu_runtime_and_precision_parity_context() -> None:
    fake_tpu = SimpleNamespace(allow_excess_precision=True)
    receipt = initialize_torchtpu_runtime(tpu_module=fake_tpu)

    assert receipt.tpu_available is True
    assert fake_tpu.allow_excess_precision is False
    assert receipt.float32_matmul_precision_after == "high"
    assert torch.get_float32_matmul_precision() == "high"
    assert receipt.recompile_limit_after == 64
    assert torch._dynamo.config.recompile_limit == 64

    with fp32_matmul_precision_context("highest") as active:
        assert active == "highest"
        assert torch.get_float32_matmul_precision() == "highest"
    assert torch.get_float32_matmul_precision() == "high"

    with pytest.raises(ValueError, match="never 'medium'"):
        with fp32_matmul_precision_context("medium"):
            pass


def test_m4_autocast_hard_off_guard_and_post_ple_dtype_check() -> None:
    assert_m4_autocast_disabled("M4")

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        with pytest.raises(AutocastGuardError, match="HF #51928"):
            assert_m4_autocast_disabled("M4")
        # Non-M4 models are not blocked by M4's specific guard
        assert_m4_autocast_disabled("M1")
        with disable_m4_autocast("cpu"):
            assert_m4_autocast_disabled("M4")

    # Post-L1 PLE dtype check (HF #51928 silent BF16->FP32 promotion guard)
    bf16_h = torch.zeros((1, 4, 64), dtype=torch.bfloat16)
    fp32_h = torch.zeros((1, 4, 64), dtype=torch.float32)
    assert_m4_post_ple_dtype(bf16_h, expected_dtype=torch.bfloat16)
    with pytest.raises(AutocastGuardError, match="HF #51928"):
        assert_m4_post_ple_dtype(fp32_h, expected_dtype=torch.bfloat16)


def test_peak_memory_helper_cpu_fallback_and_mocked_accelerator() -> None:
    cpu_stats = get_peak_memory_stats()
    assert cpu_stats.accelerator_available is False
    assert cpu_stats.backend == "cpu_rusage"
    assert cpu_stats.peak_allocated_bytes > 0
    assert reset_peak_memory_stats() is False

    # Mock torch.accelerator (simulating TorchTPU 0.3.0 / PyTorch 2.15 accelerator API)
    state = {"reset_called": False}

    class FakeAccelerator:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_accelerator() -> str:
            return "tpu"

        @staticmethod
        def memory_allocated() -> int:
            return 15 * (1024**3)

        @staticmethod
        def max_memory_allocated() -> int:
            return 22 * (1024**3)

        @staticmethod
        def reset_peak_memory_stats() -> None:
            state["reset_called"] = True

    fake_torch = SimpleNamespace(accelerator=FakeAccelerator)
    acc_stats = get_peak_memory_stats(torch_module=fake_torch)
    assert acc_stats.accelerator_available is True
    assert acc_stats.backend == "torch.accelerator:tpu"
    assert acc_stats.current_allocated_gib == pytest.approx(15.0)
    assert acc_stats.peak_allocated_gib == pytest.approx(22.0)
    assert reset_peak_memory_stats(torch_module=fake_torch) is True
    assert state["reset_called"] is True


def test_three_stage_disk_staging_plan_and_hf_cache_eviction(tmp_path: Path) -> None:
    mgr = DiskStagingManager(min_headroom_gib=25.0)
    assert set(DISK_STAGING_STAGES.keys()) == {"1A", "1B", "2"}
    assert DISK_STAGING_STAGES["1A"].models == ("M1", "M7")
    assert DISK_STAGING_STAGES["1B"].models == ("M3", "M4")
    assert DISK_STAGING_STAGES["2"].models == ("M2", "M5", "M6")
    assert mgr.total_core_disk_gib() == pytest.approx(sum(MODEL_DISK_GIB.values()), abs=1e-3)
    assert mgr.total_core_disk_gib() > 284.43  # exceeds v6e-4 boot disk without staging

    # Stage 1A from clean 284.43 GiB boot disk
    p1a = mgr.plan_transition("1A", currently_cached_models=(), free_disk_gib=284.43)
    assert p1a.fits_budget is True
    assert p1a.models_to_evict == ()
    assert p1a.models_to_download == ("M1", "M7")
    assert p1a.projected_free_disk_gib > 220.0

    # Stage 1B after 1A: must evict M7 (keeping M1 fits easily!)
    free_after_1a = p1a.projected_free_disk_gib
    p1b = mgr.plan_transition(
        "1B", currently_cached_models=("M1", "M7"), free_disk_gib=free_after_1a
    )
    assert p1b.fits_budget is True
    assert "M7" in p1b.models_to_evict
    assert p1b.models_to_download == ("M3", "M4")
    assert p1b.projected_free_disk_gib > 95.0

    # Stage 2 after 1B: must evict M3 + M4
    p2 = mgr.plan_transition(
        "2", currently_cached_models=("M1", "M3", "M4"), free_disk_gib=p1b.projected_free_disk_gib
    )
    assert p2.fits_budget is True
    assert set(p2.models_to_evict) >= {"M3", "M4"}

    # Fail-closed when disk truly cannot fit stage 1B
    with pytest.raises(DiskBudgetError, match="cannot fit"):
        mgr.plan_transition("1B", currently_cached_models=(), free_disk_gib=150.0)

    # Verify HF cache eviction directory check & staging manifest writer
    hf_cache = tmp_path / "hf_hub"
    hf_cache.mkdir()
    (hf_cache / hf_cache_dir_name(MODEL_HF_REPOS["M1"])).mkdir()
    (hf_cache / hf_cache_dir_name(MODEL_HF_REPOS["M7"])).mkdir()
    rep_before = mgr.verify_hf_cache_eviction(
        hf_cache, must_be_evicted=("M7",), expected_present=("M1",)
    )
    assert rep_before.passed is False
    assert rep_before.still_present_unexpected == ("M7",)

    (hf_cache / hf_cache_dir_name(MODEL_HF_REPOS["M7"])).rmdir()
    rep_after = mgr.verify_hf_cache_eviction(
        hf_cache, must_be_evicted=("M7",), expected_present=("M1",)
    )
    assert rep_after.passed is True
    assert rep_after.evicted_confirmed == ("M7",)

    manifest_path = tmp_path / "staging_manifest.json"
    payload, digest = mgr.write_staging_manifest(
        manifest_path, active_stage="1B", transition_plan=p1b, protocol_sha256="a" * 64
    )
    assert len(digest) == 64
    assert manifest_path.is_file()
    assert manifest_path.with_suffix(".json.sha256").is_file()
    assert payload["active_stage"] == "1B"


def test_atomic_npz_shard_and_sha256_completion_receipt(tmp_path: Path) -> None:
    shard_path = tmp_path / "shards" / "batch_00001.npz"
    proto = "f" * 64
    arrs = {
        "writes": np.arange(24, dtype=np.float32).reshape(3, 8),
        "margins": np.array([0.1, -0.2, 0.3], dtype=np.float64),
    }

    receipt = write_atomic_npz_shard(
        shard_path, arrs, protocol_sha256=proto, metadata={"stage": "1A", "model": "M7"}
    )
    assert shard_path.is_file()
    assert len(receipt.shard_sha256) == 64

    verified = verify_shard_receipt(shard_path, expected_protocol_sha256=proto)
    assert verified.shard_sha256 == receipt.shard_sha256

    loaded, _ = load_verified_npz_shard(shard_path, expected_protocol_sha256=proto)
    assert np.array_equal(loaded["writes"], arrs["writes"])
    assert np.array_equal(loaded["margins"], arrs["margins"])

    # Protocol mismatch rejected fail-closed
    with pytest.raises(ShardIntegrityError, match="Protocol mismatch"):
        verify_shard_receipt(shard_path, expected_protocol_sha256="0" * 64)

    # Non-finite values refused before writing
    with pytest.raises(ShardIntegrityError, match="NaN/Inf"):
        write_atomic_npz_shard(
            tmp_path / "bad.npz",
            {"x": np.array([1.0, float("nan")])},
            protocol_sha256=proto,
        )

    # Tampered shard detected by SHA-256 receipt
    shard_path.write_bytes(shard_path.read_bytes() + b"corrupt")
    with pytest.raises(ShardIntegrityError, match="SHA-256 mismatch"):
        load_verified_npz_shard(shard_path, expected_protocol_sha256=proto)


def test_gate0_1_verdicts_and_four_torchtpu_030_api_gotchas() -> None:
    # Gate 0-1 empirical defaults
    assert MOE_BACKEND_RECOMMENDATION == "grouped_mm"
    assert SOLVE_TRIANGULAR_NATIVE_PASS is True
    assert USABLE_HBM_GIB_PER_CHIP == pytest.approx(31.24)
    cfg = TorchTPURuntimeConfig()
    assert cfg.moe_backend == "grouped_mm"
    assert cfg.usable_hbm_gib_per_chip == pytest.approx(31.24)
    assert TorchTPURuntimeConfig(moe_backend="parallel_experts").moe_backend == "parallel_experts"
    with pytest.raises(ValueError, match="moe_backend"):
        TorchTPURuntimeConfig(moe_backend="invalid_backend")

    # Gotcha #1: torch_tpu has NO __version__ -> use importlib.metadata.version('torch-tpu')
    fake_tpu = SimpleNamespace(allow_excess_precision=True)
    assert not hasattr(fake_tpu, "__version__")
    ver = get_torchtpu_version(
        torch_tpu_module=fake_tpu,
        metadata_version_fn=lambda pkg: "0.3.0" if pkg == "torch-tpu" else "",
    )
    assert ver == "0.3.0"
    receipt = initialize_torchtpu_runtime(
        tpu_module=fake_tpu,
        metadata_version_fn=lambda pkg: "0.3.0" if pkg == "torch-tpu" else "",
    )
    assert receipt.torch_tpu_version == "0.3.0"
    assert receipt.moe_backend == "grouped_mm"
    assert receipt.usable_hbm_gib_per_chip == pytest.approx(31.24)
    assert receipt.solve_triangular_native_pass is True

    # Gotcha #2: torch.tpu.synchronize() raises RuntimeError -> use torch.accelerator.synchronize()
    sync_calls: list[str] = []

    def _bad_tpu_sync() -> None:
        raise RuntimeError("torch.tpu.synchronize() is broken on torch-tpu 0.3.0")

    fake_torch = SimpleNamespace(
        tpu=SimpleNamespace(synchronize=_bad_tpu_sync),
        accelerator=SimpleNamespace(
            is_available=lambda: True,
            synchronize=lambda: sync_calls.append("accelerator"),
        ),
    )
    assert synchronize_accelerator(torch_module=fake_torch) == "accelerator"
    assert sync_calls == ["accelerator"]
    assert synchronize_accelerator() == "cpu_noop"

    # Gotcha #3: python -m torch.tpu.distributed prints VAR=VAL without export
    assert "set -a" in TORCHTPU_DISTRIBUTED_EXPORT_SNIPPET
    wrapped = build_torchtpu_distributed_launch_cmd("uv run causal-lenses tpu-pilot-gates")
    assert wrapped.startswith('set -a; eval "$(python -m torch.tpu.distributed)"; set +a && ')
    assert wrapped.endswith("uv run causal-lenses tpu-pilot-gates")

    # Gotcha #4: PyTorch 2.15 Dynamo leaves counters['frames'] empty under fullgraph=True
    fake_dynamo_torch = SimpleNamespace(
        _dynamo=SimpleNamespace(
            utils=SimpleNamespace(counters={"frames": {}, "stats": {"unique_graphs": 13}})
        )
    )
    fake_backend = SimpleNamespace(_num_compiled_executables=13)
    stats = inspect_compiled_graph_count(torch_module=fake_dynamo_torch, tpu_backend=fake_backend)
    assert stats["unique_graphs"] == 13
    assert stats["tpu_backend_compiled_executables"] == 13
    assert stats["effective_compiled_graphs"] == 13
    assert stats["frames_counter_empty_known_215_behavior"] is True


def test_stage1a_phase2_live_gotchas_median_tpu_dist_meta_buffers_and_static_bs() -> None:
    assert TORCHTPU_DISTRIBUTED_BACKEND == "tpu_dist"
    assert DEFAULT_MOE_K_CHUNK == 16
    assert STAGE1A_M7_TP4_K128_PEAK_HBM_GIB == pytest.approx(28.01)
    assert ATEN_MEDIAN_CPU_FALLBACK_REQUIRED is True
    assert STAGE1A_BS_DRIFT_NATS_RANGE == (0.125, 0.478)

    # 1. aten::median CPU fallback (never calls median on non-CPU device)
    class _FakeTpuTensor:
        def __init__(self, cpu_data: torch.Tensor) -> None:
            self._cpu = cpu_data
            self.moved_to_cpu = False

        def detach(self) -> _FakeTpuTensor:
            return self

        def to(self, device: str) -> torch.Tensor:
            assert device == "cpu"
            self.moved_to_cpu = True
            return self._cpu

    raw = torch.tensor([[3.0, 1.0, 2.0], [10.0, 20.0, 15.0]])
    fake_tpu_tensor = _FakeTpuTensor(raw)
    med_scalar = safe_tensor_median(fake_tpu_tensor)
    assert fake_tpu_tensor.moved_to_cpu is True
    assert med_scalar.device.type == "cpu"
    assert float(med_scalar.item()) == pytest.approx(3.0)
    med_dim = safe_tensor_median(raw, dim=-1)
    assert med_dim.values.device.type == "cpu"
    assert torch.allclose(med_dim.values, torch.tensor([2.0, 15.0]))

    # 2. 4-rank distributed backend defaults to tpu_dist
    init_calls: list[str] = []

    class _FakeDist:
        initialized = False

        @staticmethod
        def is_available() -> bool:
            return True

        @classmethod
        def is_initialized(cls) -> bool:
            return cls.initialized

        @classmethod
        def init_process_group(cls, backend: str) -> None:
            init_calls.append(backend)
            cls.initialized = True

        @staticmethod
        def get_rank() -> int:
            return 2

        @staticmethod
        def get_world_size() -> int:
            return 4

    rank, world, created = init_torchtpu_distributed_group(dist_module=_FakeDist)
    assert init_calls == ["tpu_dist"]
    assert (rank, world, created) == (2, 4, True)
    # Second call is idempotent
    assert init_torchtpu_distributed_group(dist_module=_FakeDist) == (2, 4, False)

    # 3a. Materialize non-persistent meta buffers left by load_state_dict(..., assign=True)
    class _FakeRotary(torch.nn.Module):
        def __init__(self, head_dim: int = 16, base: float = 10000.0) -> None:
            super().__init__()
            self.base = base
            self.register_buffer(
                "inv_freq", torch.empty(head_dim // 2, device="meta"), persistent=False
            )

    class _FakeHFModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 16)
            self.register_buffer("embed_scale", torch.empty((), device="meta"), persistent=False)
            self.rotary_emb = _FakeRotary(head_dim=16, base=10000.0)

    hf_mod = _FakeHFModel()
    assert hf_mod.embed_scale.device.type == "meta"
    assert hf_mod.rotary_emb.inv_freq.device.type == "meta"
    mat_rep = materialize_meta_buffers(hf_mod, device="cpu")
    assert mat_rep["remaining_meta_buffers"] == 0
    assert set(mat_rep["materialized"]) == {"embed_scale", "rotary_emb.inv_freq"}
    assert hf_mod.embed_scale.device.type == "cpu"
    assert float(hf_mod.embed_scale.item()) == pytest.approx(4.0)
    assert hf_mod.rotary_emb.inv_freq.device.type == "cpu"
    expected_inv = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16.0))
    assert torch.allclose(hf_mod.rotary_emb.inv_freq, expected_inv, atol=1e-6)

    # Gemma 4 PLE embed_tokens_per_layer has stacked width (L * d_ple) but scale sqrt(d_ple)!
    class _FakeScaledPLE(torch.nn.Module):
        def __init__(self, *, set_scalar: bool) -> None:
            super().__init__()
            # 42 layers x 256 per-layer dim = 10752 columns; true scale is sqrt(256)=16.0
            self.weight = torch.nn.Parameter(torch.zeros((8, 42 * 256)))
            if set_scalar:
                self.scalar_embed_scale = 16.0
            self.register_buffer("embed_scale", torch.empty((), device="meta"), persistent=False)

    class _FakeGemma4PLEModel(torch.nn.Module):
        def __init__(self, *, set_scalar: bool, with_cfg: bool) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 16)
            self.embed_tokens_per_layer = _FakeScaledPLE(set_scalar=set_scalar)
            if with_cfg:
                self.config = SimpleNamespace(hidden_size=16, hidden_size_per_layer_input=256)

    ple_scalar = _FakeGemma4PLEModel(set_scalar=True, with_cfg=False)
    materialize_meta_buffers(ple_scalar, device="cpu")
    assert float(ple_scalar.embed_tokens_per_layer.embed_scale.item()) == pytest.approx(16.0)

    ple_cfg = _FakeGemma4PLEModel(set_scalar=False, with_cfg=True)
    materialize_meta_buffers(ple_cfg, device="cpu")
    assert float(ple_cfg.embed_tokens_per_layer.embed_scale.item()) == pytest.approx(16.0)

    # Without scalar_embed_scale or hidden_size_per_layer_input, PLE fails closed
    ple_ambig = _FakeGemma4PLEModel(set_scalar=False, with_cfg=False)
    with pytest.raises(RuntimeGuardError, match="embed_tokens_per_layer.embed_scale"):
        materialize_meta_buffers(ple_ambig, device="cpu")

    # Unknown meta buffer must fail closed
    class _UnknownMeta(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mystery_buf", torch.empty(4, device="meta"), persistent=False)

    with pytest.raises(RuntimeGuardError, match="mystery_buf"):
        materialize_meta_buffers(_UnknownMeta(), device="cpu")

    # 3e. Static batch size guard prevents #7616 BS=1 vs BS=4/8 drift (0.125-0.478 nats)
    guard = StaticBatchSizeGuard(fixed_batch_size=4)
    assert guard.check(torch.zeros((4, 16)), context="clean") == 4
    assert guard.check(4, context="edited") == 4
    assert guard.checks_passed == 2
    with pytest.raises(RuntimeGuardError, match="Static batch size violation"):
        guard.check(torch.zeros((1, 16)), context="bs1_drift")
    with pytest.raises(RuntimeGuardError, match="#7616"):
        assert_fixed_batch_size(torch.zeros((8, 16)), expected_batch_size=4)


def test_addendum_a1_causal_replay_fp32_highest_guard_and_diagnostic_bf16_override() -> None:
    from causal_lenses.infrastructure.tpu_pilot_gates import apply_torchtpu_precision_locks

    # Default ground-truth causal replay config locks FP32 highest + allow_excess_precision=False
    cfg = DEFAULT_CAUSAL_REPLAY_CONFIG
    assert cfg == CausalReplayPrecisionConfig()
    assert cfg.mode == CAUSAL_REPLAY_PRECISION_MODE == "fp32_highest"
    assert cfg.dtype == "float32"
    assert cfg.float32_matmul_precision == CAUSAL_REPLAY_MATMUL_PRECISION == "highest"
    assert cfg.allow_excess_precision is False
    assert cfg.allow_diagnostic_bf16 is False

    # Pure BF16 fails closed by default (W1A-0 RED guardrail)
    with pytest.raises(CausalReplayPrecisionError, match="W1A-0 RED"):
        CausalReplayPrecisionConfig(dtype="bfloat16")
    with pytest.raises(CausalReplayPrecisionError, match="W1A-0 RED"):
        validate_causal_replay_precision(torch.bfloat16)

    # Non-highest matmul precision, excess precision, float16, and contradictory modes fail closed
    with pytest.raises(CausalReplayPrecisionError, match="highest"):
        CausalReplayPrecisionConfig(float32_matmul_precision="high")
    with pytest.raises(CausalReplayPrecisionError, match="highest"):
        CausalReplayPrecisionConfig(float32_matmul_precision="medium")
    with pytest.raises(CausalReplayPrecisionError, match="allow_excess_precision"):
        CausalReplayPrecisionConfig(allow_excess_precision=True)
    with pytest.raises(CausalReplayPrecisionError, match="Unsupported causal replay dtype"):
        CausalReplayPrecisionConfig(dtype="float16", allow_diagnostic_bf16=True)
    with pytest.raises(CausalReplayPrecisionError, match="Contradictory"):
        CausalReplayPrecisionConfig(
            mode="fp32_highest", dtype="bfloat16", allow_diagnostic_bf16=True
        )

    # Explicit diagnostic BF16 override (W1A-0) succeeds cleanly
    diag_cfg = CausalReplayPrecisionConfig.diagnostic_bf16()
    assert diag_cfg.mode == CAUSAL_REPLAY_DIAGNOSTIC_BF16_MODE == "diagnostic_bf16"
    assert diag_cfg.dtype == "bfloat16"
    assert diag_cfg.allow_diagnostic_bf16 is True
    assert diag_cfg.float32_matmul_precision == "highest"
    assert (
        validate_causal_replay_precision(torch.bfloat16, allow_diagnostic_bf16=True).mode
        == "diagnostic_bf16"
    )

    # Direct validation rejects live allow_excess_precision=True or non-highest matmul precision
    fake_tpu_bad = SimpleNamespace(allow_excess_precision=True)
    with pytest.raises(CausalReplayPrecisionError, match="allow_excess_precision"):
        validate_causal_replay_precision(torch.float32, tpu_module=fake_tpu_bad)

    torch.set_float32_matmul_precision("high")
    with pytest.raises(CausalReplayPrecisionError, match="highest"):
        validate_causal_replay_precision(torch.float32, require_active_matmul_highest=True)

    # Context manager forces highest + allow_excess_precision=False and restores previous values
    fake_tpu = SimpleNamespace(allow_excess_precision=True)
    with causal_replay_precision_context(torch.float32, tpu_module=fake_tpu) as active_cfg:
        assert active_cfg.mode == "fp32_highest"
        assert torch.get_float32_matmul_precision() == "highest"
        assert fake_tpu.allow_excess_precision is False
    assert torch.get_float32_matmul_precision() == "high"
    assert fake_tpu.allow_excess_precision is True

    # Context manager fails closed on BF16 unless allow_diagnostic_bf16=True is set
    with pytest.raises(CausalReplayPrecisionError):
        with causal_replay_precision_context(torch.bfloat16):
            pass
    with causal_replay_precision_context(torch.bfloat16, allow_diagnostic_bf16=True) as active_bf16:
        assert active_bf16.mode == "diagnostic_bf16"
        assert torch.get_float32_matmul_precision() == "highest"
    assert torch.get_float32_matmul_precision() == "high"

    # Runtime startup factory & pilot-gate causal_replay mode lock 'highest'
    replay_rt = TorchTPURuntimeConfig.for_causal_replay()
    assert replay_rt.float32_matmul_precision == "highest"
    assert replay_rt.allow_excess_precision is False
    with pytest.raises(CausalReplayPrecisionError, match="highest"):
        TorchTPURuntimeConfig.for_causal_replay(float32_matmul_precision="high")
    lock_state = apply_torchtpu_precision_locks(mode="causal_replay", mock=True)
    assert lock_state.float32_matmul_precision == "highest"
    assert lock_state.allow_excess_precision is False

    # Outer BF16 torch.autocast MUST fail closed even when weights/dtype are FP32
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        with pytest.raises(CausalReplayPrecisionError, match="autocast"):
            validate_causal_replay_precision(torch.float32)
        with pytest.raises(CausalReplayPrecisionError, match="autocast"):
            with causal_replay_precision_context(torch.float32):
                pass
        # Explicit diagnostic BF16 opt-in succeeds and reports executed diagnostic_bf16 mode
        with causal_replay_precision_context(
            torch.float32, allow_diagnostic_bf16=True
        ) as active_ac_bf16:
            assert active_ac_bf16.mode == "diagnostic_bf16"
            assert active_ac_bf16.dtype == "bfloat16"

    # Unsupported float16 autocast fails closed even with allow_diagnostic_bf16=True
    with torch.autocast(device_type="cpu", dtype=torch.float16, enabled=True):
        with pytest.raises(CausalReplayPrecisionError, match="unsupported dtype"):
            validate_causal_replay_precision(torch.float32, allow_diagnostic_bf16=True)
