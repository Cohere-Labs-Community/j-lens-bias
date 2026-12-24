"""P3 Push-Button Gate 0-4 TorchTPU 0.3.0 Smoke & 28-Quad Parity/Timing Harness CPU Tests."""

from __future__ import annotations

import importlib.metadata
import json
import sys
import types
from pathlib import Path

import pytest
import torch

from causal_lenses.cli import build_parser as build_cli_parser
from causal_lenses.cli import main as cli_main
from causal_lenses.infrastructure.manifest import file_sha256
from causal_lenses.infrastructure.tpu_pilot_gates import (
    ALL_SEVEN_CORE_DISK_GIB,
    BOOT_DISK_FREE_BASELINE_GIB,
    DISK_STAGING_WAVES,
    PINNED_TPU_STACK,
    DiskStagingBudgetError,
    EnvironmentLockError,
    LiveCheckpointRequiredError,
    apply_torchtpu_precision_locks,
    build_arg_parser,
    check_disk_staging_budget,
    compute_break_even_candidate_count,
    ensure_tpu_distributed_group,
    expected_m5_dead_kv_keys,
    filter_text_only_keys,
    format_torchtpu_launch_command,
    get_installed_package_version,
    parse_gates_arg,
    query_hbm_telemetry,
    run_all_pilot_gates,
    run_gate0_env_and_locks,
    run_gate1_operator_microtests,
    run_gate2_checkpoint_and_anatomy,
    run_gate3_parity_and_replay,
    run_gate4_vjp_and_pilot_manifest,
    synchronize_device,
    verify_static_bucket_compilation,
)


def test_p3_gate0_env_locks_hbm_api_and_disk_staging_wave_guards() -> None:
    """Verify Gate 0: pinned stack, zero jax/wandb, precision locks, torch.accelerator & disk."""
    # 1. Exact simulated live TPU v6e-4 TorchTPU 0.3.0 environment passes all 3 waves!
    valid_tpu_env = {
        "versions": {
            "torch": PINNED_TPU_STACK["torch"],
            "torch_tpu": PINNED_TPU_STACK["torch_tpu"],
            "transformers": PINNED_TPU_STACK["transformers"],
            "libtpu": PINNED_TPU_STACK["libtpu"],
        },
        "TORCH_TPU_TOPOLOGY": "2,2,1",
        "world_size": 4,
        "installed": ["torch", "torch_tpu", "transformers", "libtpu"],
    }
    for wave_name, expected_gib in (
        ("stage_1a", 56.75),
        ("stage_1b", 172.81),
        ("stage_2", 124.89),
    ):
        g0 = run_gate0_env_and_locks(
            device="cpu",
            mock=True,
            wave_name=wave_name,
            mode="parity",
            free_disk_gib=BOOT_DISK_FREE_BASELINE_GIB,
            simulated_env=valid_tpu_env,
        )
        assert g0["passed"] is True
        assert g0["disk_staging"]["required_disk_gib"] == pytest.approx(expected_gib)
        assert g0["precision_locks"]["allow_excess_precision"] is False
        assert g0["precision_locks"]["float32_matmul_precision"] == "highest"
        assert g0["precision_locks"]["dynamo_recompile_limit"] == 64
        assert g0["precision_locks"]["m4_autocast_disabled"] is True
        assert g0["hbm_watermark"]["uses_deprecated_torch_tpu_memory_allocated"] is False
        assert g0["hbm_watermark"]["torch_accelerator_api_present"] is True

    # Production VJP lock mode sets float32_matmul_precision="high"
    prod_lock = apply_torchtpu_precision_locks(mode="production_vjp", recompile_limit=64, mock=True)
    assert prod_lock.float32_matmul_precision == "high"
    # Restore parity highest lock
    apply_torchtpu_precision_locks(mode="parity", recompile_limit=64, mock=True)

    # 2. Forbidden packages (jax / wandb) inside TorchTPU venv fail closed!
    for bad_pkg in ("jax", "jaxlib", "wandb"):
        bad_env = {**valid_tpu_env, "installed": [*valid_tpu_env["installed"], bad_pkg]}
        with pytest.raises(EnvironmentLockError, match="Forbidden packages"):
            run_gate0_env_and_locks(mock=True, simulated_env=bad_env)

    # 3. Wrong TorchTPU / transformers / topology pins fail closed!
    wrong_ver = {
        **valid_tpu_env,
        "versions": {**valid_tpu_env["versions"], "transformers": "5.11.0"},
    }
    with pytest.raises(EnvironmentLockError, match="Pinned TorchTPU 0.3.0 stack mismatch"):
        run_gate0_env_and_locks(mock=True, simulated_env=wrong_ver)

    # 4. Staging all 7 core models simultaneously (354.45 GiB > 284.43 GiB) fails closed!
    assert ALL_SEVEN_CORE_DISK_GIB > BOOT_DISK_FREE_BASELINE_GIB
    with pytest.raises(DiskStagingBudgetError, match="Evict prior HF cache"):
        check_disk_staging_budget(
            "all_7",
            free_disk_gib=BOOT_DISK_FREE_BASELINE_GIB,
            models_override=("M1", "M2", "M3", "M4", "M5", "M6", "M7"),
        )
    # Insufficient disk headroom for Stage 1B (172.81 GiB on 180 GiB free < 25 GiB headroom) fails
    with pytest.raises(DiskStagingBudgetError):
        check_disk_staging_budget("stage_1b", free_disk_gib=180.0, min_headroom_gib=25.0)
    assert set(DISK_STAGING_WAVES.keys()) == {"stage_1a", "stage_1b", "stage_2"}
    assert query_hbm_telemetry(mock=True, mock_allocated_gib=16.0)["headroom_pct"] == 50.0


def test_p3_gate1_operator_microtests_and_grouped_mm_fallback_recommendation() -> None:
    """Verify Gate 1: solve_triangular, grouped_mm empty bins + fallback, histc, #7796/#7618."""
    apply_torchtpu_precision_locks(mode="parity", recompile_limit=64, mock=True)
    g1_clean = run_gate1_operator_microtests(
        device="cpu", mock=True, simulate_grouped_mm_failure=False
    )
    assert g1_clean["passed"] is True
    assert g1_clean["solve_triangular"]["passed"] is True
    assert g1_clean["solve_triangular"]["fwd_max_abs_err"] <= 1e-4
    assert g1_clean["solve_triangular"]["bwd_rhs_max_abs_err"] <= 1e-4
    assert g1_clean["solve_triangular"]["bwd_ut_max_abs_err"] <= 1e-4
    assert g1_clean["grouped_mm_empty_bins"]["E128"]["empty_bins"] > 0
    assert g1_clean["grouped_mm_empty_bins"]["E256"]["empty_bins"] > 0
    assert g1_clean["moe_backend_recommendation"] in {"grouped_mm", "parallel_experts_fallback"}
    assert g1_clean["histc_int32_exact"] is True
    assert g1_clean["searchsorted_exact"] is True
    assert g1_clean["collectives_issue_7796"]["passed"] is True
    assert (
        g1_clean["collectives_issue_7796"]["inplace_allreduce_buffer_multiplier_issue_7796"] == 2.0
    )
    buckets = g1_clean["static_buckets_issue_7618"]
    assert buckets["bucket_count"] == 13
    assert buckets["compile_backend"] == "aot_eager"
    assert buckets["fullgraph"] is True
    assert buckets["pass1_unique_graphs"] == 13
    assert buckets["pass2_unique_graphs"] == 13
    assert buckets["pass2_unique_graphs_delta"] == 0
    assert buckets["pass2_zero_recompiles"] is True
    assert buckets["graph_break_count"] == 0
    assert buckets["unimplemented_count"] == 0
    assert buckets["prevents_issue_7618_silent_eager_fallback"] is True

    # When empty-bin / backward grouped_mm fails, harness MUST recommend parallel_experts_fallback!
    g1_fail = run_gate1_operator_microtests(
        device="cpu", mock=True, simulate_grouped_mm_failure=True
    )
    assert g1_fail["grouped_mm_empty_bins"]["all_passed"] is False
    assert g1_fail["moe_backend_recommendation"] == "parallel_experts_fallback"


def test_p3_gate2_and_gate3_anatomy_padding_replay_m5_kv_reuse_and_m7_coupling() -> None:
    """Verify Gate 2 & Gate 3 across all M1-M7 models in CPU mock mode."""
    kept, dropped = filter_text_only_keys(
        [
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.vision_tower.weight",
            "model.audio_tower.weight",
            "mtp.layers.0.weight",
        ]
    )
    assert len(kept) == 1 and len(dropped) == 3
    assert len(expected_m5_dead_kv_keys()) == 54

    g2 = run_gate2_checkpoint_and_anatomy(mock=True)
    assert g2["passed"] is True
    assert g2["models"]["M4"]["host_ngrams_accelerator_bytes"] == 0
    assert g2["models"]["M4"]["has_final_model_norm"] is False
    assert g2["models"]["M4"]["post_l1_hidden_dtype"] == "torch.bfloat16"
    assert g2["models"]["M5"]["expected_dead_kv_keys"] == 54
    assert g2["models"]["M5"]["diagnostic_anchor_layers"] == [18, 22]
    assert g2["models"]["M6"]["v_proj_is_none_on_full_attention"] is True
    assert g2["models"]["M7"]["v_proj_is_none_on_full_attention"] is True
    assert g2["models"]["M7"]["attention_scaling_is_1_0"] is True

    g3 = run_gate3_parity_and_replay(mock=True)
    assert g3["passed"] is True
    assert g3["four_chip_repeat_determinism_exact"] is True
    for mid in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"):
        assert g3["models"][mid]["right_padding_max_abs"] <= 1e-5
        assert g3["models"][mid]["zero_perturb_replay_passed"] is True
    assert g3["models"]["M4"]["m4_bf16_combine_replay_max_abs"] == 0.0
    assert g3["models"]["M5"]["m5_kv_reuse_cross_pos_delta"] == 0.0
    assert g3["models"]["M5"]["m5_pre_kv_sharing_diagnostic_cross_pos_delta"] > 1e-6
    assert g3["models"]["M7"]["m7_h1_plus_h2_parity_max_abs"] == 0.0
    assert g3["models"]["M7"]["m7_outer_norm_cross_path_coupling_max_abs"] > 1e-5


def test_p3_gate4_vjp_28quad_pilot_manifest_receipt_and_cli_e2e(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify Gate 4 VJP/RelP, M4 H_39 vs H_40 hook, 28-quad host/chip hours, K*, & CLI."""
    assert (
        compute_break_even_candidate_count(
            sunk_setup_host_hours=1.0,
            exact_replay_ms_per_edit=10.0,
            predictor_marginal_ms_per_edit=1.0,
        )
        == 400_000
    )
    assert (
        compute_break_even_candidate_count(
            sunk_setup_host_hours=1.0,
            exact_replay_ms_per_edit=1.0,
            predictor_marginal_ms_per_edit=2.0,
        )
        is None
    )

    g4 = run_gate4_vjp_and_pilot_manifest(
        wave_name="stage_1a", n_quads=28, mock=True, out_dir=tmp_path
    )
    assert g4["passed"] is True
    assert g4["vjp_checks"]["rules_true_vjp_vs_central_fd_cosine"] > 0.999
    assert g4["vjp_checks"]["relp_parity_passed"] is True
    for err in g4["vjp_checks"]["relp_primal_vs_patched_autograd_max_abs"].values():
        assert err < 1e-3
    assert -1.0 <= g4["m4_lyraaaa_h39_vs_final_h40_hook"]["mean_cosine_similarity"] <= 1.0

    bench = g4["pilot_28_quad_benchmark"]
    assert bench["quads_evaluated"] == 28
    assert bench["examples_evaluated"] == 112
    assert bench["examples_per_sec"] > 0.0
    assert bench["xla_compile_seconds"] > 0.0
    assert bench["steady_state_runtime_seconds"] > 0.0
    assert bench["chips_per_host"] == 4
    assert bench["chip_hours"] == pytest.approx(4.0 * bench["host_hours"], rel=1e-12)
    assert bench["break_even_candidate_count_k_star"] is not None
    assert bench["hbm_headroom_pct"] > 0.0

    # Verify atomic JSON + .sha256 sidecar receipt on disk
    m_path = Path(g4["receipt"]["manifest_path"])
    s_path = Path(g4["receipt"]["sha256_sidecar"])
    assert m_path.is_file() and s_path.is_file()
    assert file_sha256(m_path) == g4["receipt"]["sha256"]
    assert s_path.read_text(encoding="utf-8").startswith(g4["receipt"]["sha256"])

    # Full push-button CLI end-to-end check (--device cpu --mock)
    cli_out = tmp_path / "cli_run"
    rc = cli_main(
        [
            "tpu-pilot-gates",
            "--device",
            "cpu",
            "--mock",
            "--wave",
            "stage_1a",
            "--quads",
            "28",
            "--out-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["passed"] is True
    bundle_path = Path(parsed["bundle_receipt"]["path"])
    assert bundle_path.is_file()
    assert file_sha256(bundle_path) == parsed["bundle_receipt"]["sha256"]

    # Also verify direct Python API run_all_pilot_gates on stage_1b
    direct = run_all_pilot_gates(device="cpu", mock=True, wave_name="stage_1b", n_quads=4)
    assert direct["passed"] is True
    assert direct["gates"]["gate_0"]["disk_staging"]["required_disk_gib"] == pytest.approx(172.81)


def test_p3_live_mode_rejects_cpu_fixtures_and_uninitialized_collectives() -> None:
    """Fail-closed checks for live mode: reject CPU Gates 2-4 and uninitialized collectives."""
    assert parse_gates_arg(None, mock=False) == (0, 1)
    assert parse_gates_arg(None, mock=True) == (0, 1, 2, 3, 4)

    # 1. Live mode (mock=False) refuses CPU TinyReferenceLM fixtures in Gates 2, 3, 4 & bundle!
    with pytest.raises(LiveCheckpointRequiredError, match="Gate 2 live execution"):
        run_gate2_checkpoint_and_anatomy(mock=False)
    with pytest.raises(LiveCheckpointRequiredError, match="Gate 3 live execution"):
        run_gate3_parity_and_replay(mock=False)
    with pytest.raises(LiveCheckpointRequiredError, match="Gate 4 live execution"):
        run_gate4_vjp_and_pilot_manifest(mock=False)
    with pytest.raises(LiveCheckpointRequiredError, match="Gates 2-4 require"):
        run_all_pilot_gates(device="tpu", mock=False, gates="0,1,2,3,4")

    # 2. Live collectives (mock=False) fail closed when torch.distributed is uninitialized!
    with pytest.raises(EnvironmentLockError, match="refusing silent CPU fallback"):
        ensure_tpu_distributed_group(mock=False, auto_init=False)
    with pytest.raises(EnvironmentLockError, match="refusing silent CPU fallback"):
        run_gate1_operator_microtests(device="cpu", mock=False)


def test_p3_rank0_sole_manifest_writer_prevents_multi_rank_race(tmp_path: Path) -> None:
    """Verify only rank 0 writes manifest & bundle receipts; non-zero ranks never race on disk."""
    non_zero_dir = tmp_path / "rank2_alone"
    r2 = run_all_pilot_gates(
        device="cpu", mock=True, wave_name="stage_1a", n_quads=4, out_dir=non_zero_dir, rank=2
    )
    assert r2["passed"] is True
    assert r2["rank"] == 2
    assert r2["bundle_receipt"]["written_by_rank"] == 0
    assert r2["bundle_receipt"]["observer_rank"] == 2
    # Rank 2 MUST NOT create or touch manifest files on disk!
    assert not non_zero_dir.exists()

    # Rank 0 writes atomically, then rank 1 observes the exact published rank-0 SHA-256 receipt!
    shared_dir = tmp_path / "shared_ranks"
    r0 = run_all_pilot_gates(
        device="cpu", mock=True, wave_name="stage_1a", n_quads=4, out_dir=shared_dir, rank=0
    )
    r1 = run_all_pilot_gates(
        device="cpu", mock=True, wave_name="stage_1a", n_quads=4, out_dir=shared_dir, rank=1
    )
    assert (shared_dir / "tpu_pilot_gates_stage_1a.json").is_file()
    assert (shared_dir / "pilot_manifest_stage_1a.json").is_file()
    assert r1["bundle_receipt"]["sha256"] == r0["bundle_receipt"]["sha256"]
    assert r1["gates"]["gate_4"]["receipt"]["sha256"] == r0["gates"]["gate_4"]["receipt"]["sha256"]


def test_p3_torch_tpu_metadata_version_and_accelerator_synchronize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify torch_tpu version uses importlib.metadata and sync uses torch.accelerator."""
    # 1. Fake torch_tpu module with NO __version__ attribute (matches torch-tpu==0.3.0)
    fake_torch_tpu = types.ModuleType("torch_tpu")
    assert not hasattr(fake_torch_tpu, "__version__")
    monkeypatch.setitem(sys.modules, "torch_tpu", fake_torch_tpu)

    orig_meta_version = importlib.metadata.version

    def _fake_version(dist_name: str) -> str:
        if dist_name == "torch-tpu":
            return "0.3.0"
        return orig_meta_version(dist_name)

    monkeypatch.setattr(importlib.metadata, "version", _fake_version)
    assert get_installed_package_version("torch_tpu", mock=False) == "0.3.0"

    # Missing distribution metadata fails closed in live mode, degrades gracefully only in mock mode
    def _missing_version(dist_name: str) -> str:
        if dist_name == "torch-tpu":
            raise importlib.metadata.PackageNotFoundError(dist_name)
        return orig_meta_version(dist_name)

    monkeypatch.setattr(importlib.metadata, "version", _missing_version)
    assert get_installed_package_version("torch_tpu", mock=True) == "NOT_INSTALLED"
    with pytest.raises(EnvironmentLockError, match="importlib.metadata.version"):
        get_installed_package_version("torch_tpu", mock=False)

    # 2. synchronize_device MUST use torch.accelerator.synchronize() (never torch.tpu.synchronize)
    sync_calls: list[str] = []

    def _broken_tpu_sync() -> None:
        raise RuntimeError("torch.tpu.synchronize() is internal to TorchTPU 0.3.0")

    fake_tpu_ns = types.SimpleNamespace(synchronize=_broken_tpu_sync)
    monkeypatch.setattr(torch, "tpu", fake_tpu_ns, raising=False)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.accelerator,
        "synchronize",
        lambda *_a, **_kw: sync_calls.append("accelerator.synchronize"),
    )

    assert synchronize_device(device="cpu", mock=True) is False
    assert sync_calls == []
    assert synchronize_device(device="tpu", mock=False) is True
    assert sync_calls == ["accelerator.synchronize"]


def test_p3_compiled_13_buckets_negative_control_and_tpu_backend_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real torch.compile 13-bucket checks, #7618 negative control, and TpuBackend count."""
    try:
        # 1. Negative control (#7618): recompile_limit=8 fails under BOTH fullgraph=True and False
        fail_fg = verify_static_bucket_compilation(
            device="cpu", mock=True, recompile_limit=8, fullgraph=True
        )
        assert fail_fg["passed"] is False
        assert fail_fg["prevents_issue_7618_silent_eager_fallback"] is False
        assert fail_fg["pass1_unique_graphs"] == 8
        assert fail_fg["compile_error"] is not None

        fail_eager = verify_static_bucket_compilation(
            device="cpu", mock=True, recompile_limit=8, fullgraph=False
        )
        assert fail_eager["passed"] is False
        assert fail_eager["prevents_issue_7618_silent_eager_fallback"] is False
        assert fail_eager["pass1_unique_graphs"] == 8

        # 2. Fake TpuBackend exposing _num_compiled_executables passes 13-bucket + 0 pass-2 check
        from torch._dynamo.backends import registry as dynamo_registry

        class _FakeTpuBackend:
            def __init__(self) -> None:
                self._num_compiled_executables = 0

            def __call__(self, gm, example_inputs):
                self._num_compiled_executables += 1
                return gm.forward

        fake_backend = _FakeTpuBackend()
        orig_lookup = dynamo_registry.lookup_backend

        def _patched_lookup(compiler_fn):
            if compiler_fn == "tpu":
                return fake_backend
            return orig_lookup(compiler_fn)

        monkeypatch.setattr(dynamo_registry, "lookup_backend", _patched_lookup)
        monkeypatch.setitem(dynamo_registry._BACKENDS, "tpu", fake_backend)

        tpu_sim = verify_static_bucket_compilation(
            device="cpu", mock=True, recompile_limit=64, compile_backend="tpu", fullgraph=True
        )
        assert tpu_sim["passed"] is True
        assert tpu_sim["pass1_unique_graphs"] == 13
        assert tpu_sim["pass2_unique_graphs_delta"] == 0
        assert tpu_sim["tpu_backend_executables_checked"] is True
        assert tpu_sim["tpu_exec_pass1_delta"] == 13
        assert tpu_sim["tpu_exec_pass2_delta"] == 0
    finally:
        torch._dynamo.config.recompile_limit = 64


def test_p3_torchtpu_launcher_snippet_and_cli_help() -> None:
    """Verify TorchTPU launcher exports torch.tpu.distributed vars before torchrun."""
    expected_prefix = (
        'set -a && eval "$(python -m torch.tpu.distributed)" && set +a && '
        "torchrun --standalone --nproc-per-node=4"
    )
    cmd = format_torchtpu_launch_command(wave_name="stage_1a", mode="parity")
    assert expected_prefix in cmd

    pilot_help = build_arg_parser().format_help()
    assert expected_prefix in pilot_help

    cli_parser = build_cli_parser()
    # Inspect the tpu-pilot-gates subparser help directly
    subparsers_actions = [
        a
        for a in cli_parser._actions
        if getattr(a, "choices", None) and "tpu-pilot-gates" in a.choices
    ]
    assert len(subparsers_actions) == 1
    sub_help = subparsers_actions[0].choices["tpu-pilot-gates"].format_help()
    assert expected_prefix in sub_help

    g0 = run_gate0_env_and_locks(device="cpu", mock=True, wave_name="stage_1a")
    assert g0["sync_api"] == "torch.accelerator.synchronize"
    assert g0["uses_deprecated_torch_tpu_synchronize"] is False
    assert expected_prefix in g0["live_launch_command"]

    # Both tpu_pilot_gates.build_arg_parser() and CLI parser accept --mode causal_replay
    replay_cmd = format_torchtpu_launch_command(wave_name="stage_1a", mode="causal_replay")
    assert "--mode causal_replay" in replay_cmd
    parsed_direct = build_arg_parser().parse_args(
        ["--device", "cpu", "--mock", "--mode", "causal_replay"]
    )
    assert parsed_direct.mode == "causal_replay"
    parsed_cli = cli_parser.parse_args(
        ["tpu-pilot-gates", "--device", "cpu", "--mock", "--mode", "causal_replay"]
    )
    assert parsed_cli.mode == "causal_replay"
