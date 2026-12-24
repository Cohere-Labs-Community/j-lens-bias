"""Unit tests for local workstation W&B mirror observer (tracking/causal_lenses.py)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import causal_lenses
import pytest
import runtime

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_PREREG_LOCK_PATH = REPO_ROOT / "results/causal_lenses/manifests/preregistration_lock.json"
REAL_PREREG_LOCK_SHA256 = "3d424caf87f01374e92eed1fdb221333086d5e31e33e47581f477987c103f5f5"
REAL_PREREG_MD_SHA256 = "05a7d719bda21fabb9391885e878d48a06fb1d2690c16b93f51bceea1fb57557"
PRIOR_PREREG_LOCK_SHA256 = "9b9d35bed7011d4bdb287620db01cb1eaf5a33243f64bd9d3c586183a362c7e7"
PRIOR_PREREG_MD_SHA256 = "8db74bba2da0e1e232d233103980c868ddfe1d7930beec5476b484bf8685397e"


def write_signed_json(path: Path, payload: dict[str, Any], *, write_sidecar: bool = True) -> str:
    """Write JSON atomically and optional sha256sum sidecar; return lowercase SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if write_sidecar:
        causal_lenses.sidecar_path_for(path).write_text(
            f"{digest}  {path.name}\n", encoding="utf-8"
        )
    return digest


class FakeWandbRun:
    """In-memory stub for wandb.sdk.wandb_run.Run."""

    def __init__(self, init_kwargs: dict[str, Any], *, fail_on_log: bool = False) -> None:
        self.init_kwargs = init_kwargs
        self.id = init_kwargs["id"]
        self.url = (
            f"https://wandb.ai/{init_kwargs['entity']}/{init_kwargs['project']}/runs/{self.id}"
        )
        self.summary: dict[str, Any] = {}
        self.logged: list[tuple[int | None, dict[str, Any]]] = []
        self.finished = False
        self.exit_codes: list[int | None] = []
        self._fail_on_log = fail_on_log

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        if self._fail_on_log:
            raise RuntimeError("simulated log transport failure")
        self.logged.append((step, dict(data)))

    def finish(self, exit_code: int | None = None) -> None:
        self.finished = True
        self.exit_codes.append(exit_code)


class FakeWandbSession:
    """Captures all wandb.init calls and builds a matching hosted API stub."""

    def __init__(self, *, fail_next_log: bool = False) -> None:
        self.runs: list[FakeWandbRun] = []
        self.fail_next_log = fail_next_log

    def init(self, **kwargs: Any) -> FakeWandbRun:
        fail = self.fail_next_log
        self.fail_next_log = False
        run = FakeWandbRun(kwargs, fail_on_log=fail)
        self.runs.append(run)
        return run

    def make_api(
        self,
        *,
        empty_summary: bool = True,
        override_state: str | None = None,
        mutate_history: dict[str, Any] | None = None,
        drop_history_keys: tuple[str, ...] = (),
    ) -> Any:
        by_path: dict[str, Any] = {}
        for r in self.runs:
            full_path = f"{r.init_kwargs['entity']}/{r.init_kwargs['project']}/{r.id}"
            history_rows = [dict(row) for _, row in r.logged]
            if mutate_history and history_rows:
                history_rows[-1].update(mutate_history)
            if drop_history_keys and history_rows:
                for row in history_rows:
                    for dk in drop_history_keys:
                        row.pop(dk, None)
            by_path[full_path] = SimpleNamespace(
                state=override_state or ("finished" if r.finished else "running"),
                url=r.url,
                summary={} if empty_summary else dict(r.summary),
                history=lambda samples=5000, pandas=False, rows=history_rows: list(rows),
            )

        class _Api:
            default_entity = "test-entity"

            def run(self, path: str) -> Any:
                if path not in by_path:
                    raise KeyError(f"Unknown hosted run {path}")
                return by_path[path]

        return _Api()


def make_vm_bootstrap_payload() -> dict[str, Any]:
    """Mirrors real vm-receipt-tpu-v6e-4-host.json including networkIP to test scrubbing."""
    return {
        "schema_version": 1,
        "name": "tpu-v6e-4-host",
        "id": "3222192744630199101",
        "project": "example-gcp-project",
        "zone": "us-central1-a",
        "machineType": "ct6e-standard-4t",
        "cpuPlatform": "AMD Genoa",
        "status": "RUNNING",
        "creationTimestamp": "2026-12-23T02:09:22.763-08:00",
        "lastStartTimestamp": "2026-12-23T02:13:42.381-08:00",
        "recorded_at_utc": "2026-12-23T10:14:49.820519+00:00",
        "network_interfaces": [
            {
                "has_external_nat": True,
                "network": "default",
                "networkIP": "192.0.2.39",
                "natIP": "34.147.88.12",
                "subnetwork": "default",
            }
        ],
        "disks": [
            {
                "boot": True,
                "autoDelete": True,
                "diskSizeGb": "300",
                "diskType": "hyperdisk-balanced",
            }
        ],
        "scheduling": {
            "provisioningModel": "FLEX_START",
            "instanceTerminationAction": "DELETE",
            "maxRunDuration": {"seconds": "604800", "nanos": 0},
        },
        "bootstrap_verified": {
            "post_bootstrap_root_disk": {
                "size_gib": 290.57,
                "used_gib": 6.12,
                "avail_gib": 284.43,
            },
            "smoke_tests": {
                "bf16_parity_and_determinism": {
                    "passed": True,
                    "repeat_exact": True,
                    "allreduce_max_abs": 0.89247,
                    "allreduce_rel_l2": 0.003032,
                }
            },
        },
    }


def make_gate0_gate1_payload() -> dict[str, Any]:
    """Mirrors real stage1a/gate0_gate1_receipt.json."""
    return {
        "overall_pass": True,
        "moe_backend_recommendation": "grouped_mm",
        "usable_hbm_gib": 31.2422,
        "compute": {
            "host_hours": 0.394,
            "chip_hours": 1.578,
            "cumulative_host_hours": 1.754,
            "cumulative_chip_hours": 7.017,
        },
        "gate0": {
            "pass": True,
            "usable_hbm_gib": 31.2422,
            "versions": {
                "torch": "2.15.0+cpu",
                "torch_tpu": "0.3.0",
                "transformers": "5.27.1",
                "libtpu": "0.0.54",
            },
        },
        "gate1_pass_flags": {
            "1_solve_triangular": True,
            "2_grouped_mm": True,
            "3_histc_searchsorted": True,
            "4_collectives_and_7796": True,
            "5_compile_13_buckets_7618": True,
        },
        "gate1_verdicts": {
            "1_solve_triangular": {
                "pass": True,
                "highest_fwd_max_abs": 4.77e-7,
                "highest_bwd_ut_max_abs": 3.81e-5,
            },
            "2_grouped_mm": {
                "pass": True,
                "e256_max_abs": 3.87e-3,
                "warm_fwd_bwd_ms": 6.03,
            },
            "4_collectives_and_7796": {
                "pass": True,
                "fp32_max_abs": 2.38e-6,
                "bf16_rel_l2": 3.16e-3,
                "issue_7796_peak_multiplier": 2.0,
            },
            "5_compile_13_buckets_7618": {
                "pass": True,
                "buckets_compiled": 13,
                "pass2_recompiles": 0,
            },
        },
    }


def make_stage1a_manifest_payload() -> dict[str, Any]:
    """Mirrors real stage1a/stage1a_manifest.json."""
    return {
        "schema_version": "causal-lenses-stage1a-manifest-v1",
        "generated_utc": "2026-12-23T11:58:19.610250+00:00",
        "elapsed_seconds": 209.02,
        "sha256_verification_seconds": 30.38,
        "thread_code": "AUDIT-17",
        "hostname": "tpu-v6e-4-host",
        "authenticated": False,
        "hf_cache_dir": "/home/researcher/.cache/huggingface/hub",
        "hf_cache_total_gib": 63.002,
        "totals": {
            "checkpoints_count": 2,
            "checkpoint_shards_count": 4,
            "checkpoint_shards_gib": 56.7472,
            "lenses_count": 11,
            "lenses_gib": 6.203,
            "staged_verified_files_count": 15,
            "staged_verified_gib": 62.9502,
        },
        "disk": {
            "pre_staging_free_gib": 284.344,
            "post_staging_total_gib": 290.567,
            "post_staging_used_gib": 69.212,
            "post_staging_free_gib": 221.339,
            "post_staging_free_ge_215gib": True,
        },
        "checks": {
            "unauthenticated_zero_secrets": True,
            "all_checkpoint_shards_sha256_match": True,
            "all_lenses_sha256_match": True,
            "post_staging_free_ge_215gib": True,
        },
        "pass": True,
        "checkpoints": [
            {
                "model_id": "M1",
                "repo_id": "Qwen/Qwen3.5-4B",
                "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                "download_seconds": 21.08,
            },
            {
                "model_id": "M7",
                "repo_id": "google/gemma-4-26B-A4B-it",
                "revision": "4d7ae49800000000000000000000000000000000",
                "download_seconds": 95.4,
            },
        ],
        "lenses": [
            {"lens_id": "M1_J_n1000", "sha256_match": True},
            {"lens_id": "M7_smoke_J", "sha256_match": True},
        ],
    }


def make_phase2_gate2_gate3_payload(prereg_sha: str) -> dict[str, Any]:
    """Mirrors real stage1a/stage1a_gate2_gate3_receipt.json."""
    return {
        "schema_version": "causal-lenses-stage1a-gate2-gate3-v1",
        "stage": "stage1a_phase2",
        "split_scope": "discovery",
        "preregistration_sha256": prereg_sha,
        "overall_pass": True,
        "compute": {"host_hours": 0.4958, "chip_hours": 1.9833, "chips_per_host": 4},
        "embargo_verification": {
            "split_scope": "discovery",
            "all_split_discovery": True,
            "confirmation_items_touched": 0,
            "cell_111_touched": False,
            "e3_full_write_touched": False,
        },
        "m1": {
            "hbm_weights_gib": 7.834,
            "bf16_vs_fp32_eps_margin_nats": 0.10276,
            "bs1_vs_bs4_max_margin_nats": 0.25,
            "suffix_replay_max_abs": 0.0,
        },
        "m7": {
            "hbm_weights_per_chip_gib": 15.0963,
            "bf16_vs_fp32_eps_margin_nats": 0.5428,
            "router_top8_overlap_30l": 0.97974,
            "outer_norm_coupling_rel_101_l16": 0.18955,
            "outer_norm_coupling_rel_101_l22": 0.13775,
            "interaction_i_gs_mean_abs_nats_l22": 0.18677,
        },
    }


def make_phase2_gate4_manifest_payload(prereg_sha: str) -> dict[str, Any]:
    """Mirrors real stage1a/stage1a_gate4_pilot_manifest.json."""
    return {
        "schema_version": "causal-lenses-stage1a-gate4-pilot-v1",
        "stage": "stage1a_phase2",
        "split_scope": "discovery",
        "preregistration_sha256": prereg_sha,
        "overall_pass": True,
        "compute": {"host_hours": 0.4958, "chip_hours": 1.9833, "chips_per_host": 4},
        "embargo_verification": {
            "all_split_discovery": True,
            "confirmation_items_touched": 0,
            "cell_111_touched": False,
            "e3_full_write_touched": False,
        },
        "pilot_28_quad_benchmark": {
            "quads_evaluated": 28,
            "examples_evaluated": 112,
            "examples_per_sec": 21.42,
            "peak_hbm_gib_per_chip": 22.7767,
            "hbm_headroom_pct": 27.1,
            "break_even_candidate_count_k_star": 1,
        },
        "relp_vjp": {
            "m1_sec_per_doc_1chip": 46.94,
            "m7_sec_per_doc_tp4": 64.34,
            "m7_peak_hbm_gib": 28.0115,
            "autograd_parity_cos": 1.0,
        },
    }


def make_phase2_pilot_summary_payload(prereg_sha: str) -> dict[str, Any]:
    """Mirrors exact real stage1a/stage1a_pilot_m1_m7.json from Stage 1A."""
    return {
        "schema_version": "causal-lenses-stage1a-pilot-m1-m7-v1",
        "timestamp_utc": "2026-12-23T12:30:35Z",
        "thread_code": "AUDIT-17",
        "stage": "stage1a_phase2",
        "split_scope": "discovery",
        "preregistration_sha256": prereg_sha,
        "compute": {
            "host_hours": 0.4958,
            "chip_hours": 1.9833,
            "tpu_type": "v6e-4",
            "chips_per_host": 4,
            "phase2_active_scripts_seconds": {
                "total_tpu_script_seconds": 263.59,
                "active_script_host_hours": 0.0856,
                "active_script_chip_hours": 0.3423,
            },
            "cumulative_vm_uptime": {
                "boot_utc": "2026-12-23T10:13:49Z",
                "host_hours": 2.2481,
                "chip_hours": 8.9922,
            },
        },
        "overall_pass": True,
        "embargo_verification": {
            "split_scope": "discovery",
            "quads_count": 28,
            "items_count": 112,
            "pairs_count": 8,
            "all_split_discovery": True,
            "confirmation_items_touched": 0,
            "cell_111_touched": False,
            "e3_full_write_touched": False,
        },
        "m1_summary": {
            "hbm_weights_gib": 7.834,
            "clean_warm_ex_per_sec_1chip": 25.94,
            "break_even_K_star_L18": 0.68,
            "eps_margin_cpu_fp32_nats": 0.10276,
        },
        "m7_summary": {
            "hbm_weights_per_chip_gib": 15.0963,
            "clean_warm_ex_per_sec_tp4": 21.42,
            "break_even_K_star_L22": 0.68,
            "outer_norm_coupling_rel_101_L16": 0.18955,
            "interaction_I_GS_mean_abs_nats_L22": 0.18677,
        },
    }


@pytest.fixture(autouse=True)
def isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in [*runtime.ALLOWED, "RANK", "HF_TOKEN", "JLENS_METRICS_FILE"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(runtime, "STORE", tmp_path / ".tracking")


@pytest.fixture
def prereg_ctx() -> causal_lenses.PreregistrationContext:
    return causal_lenses.load_preregistration_lock(REAL_PREREG_LOCK_PATH)


@pytest.fixture
def fake_wandb(monkeypatch: pytest.MonkeyPatch) -> FakeWandbSession:
    import wandb

    session = FakeWandbSession()
    monkeypatch.setattr(wandb, "init", session.init)
    return session


def test_settings_defaults_and_safe_dotenv_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default target is j-lens-causal-lenses with empty entity (account default), never legacy j-lens-bias
    assert causal_lenses.load_wandb_settings() == ("offline", "j-lens-causal-lenses", "")

    # Root .env parsed safely via runtime.py (zero shell eval, HF_TOKEN ignored)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "wandb_api_key='local-secret-value-12345'\n"
        "WANDB_PROJECT=custom_clens_proj\n"
        "WANDB_ENTITY=custom_entity\n"
        "HF_TOKEN=" + "hf" + "_should_never_load_1234567890\n",
        encoding="utf-8",
    )
    assert causal_lenses.load_wandb_settings(env_path=env_file) == (
        "online",
        "custom_clens_proj",
        "custom_entity",
    )
    assert "HF_TOKEN" not in os.environ

    # Shell env overrides .env, CLI override beats shell
    monkeypatch.setenv("WANDB_PROJECT", "shell_proj")
    assert causal_lenses.load_wandb_settings(env_path=env_file) == (
        "online",
        "shell_proj",
        "custom_entity",
    )
    assert causal_lenses.load_wandb_settings(
        env_path=env_file, project_override="cli_proj", entity_override="cli_ent"
    ) == ("online", "cli_proj", "cli_ent")

    # Invalid destination rejected
    with pytest.raises(ValueError, match="Invalid W&B destination"):
        causal_lenses.load_wandb_settings(env_path=env_file, project_override="bad/project name")


def test_real_preregistration_lock_and_mismatch_rejection(
    tmp_path: Path, prereg_ctx: causal_lenses.PreregistrationContext
) -> None:
    assert prereg_ctx.lock_sha256 == REAL_PREREG_LOCK_SHA256
    assert prereg_ctx.preregistration_md_sha256 == REAL_PREREG_MD_SHA256
    assert prereg_ctx.supersedes_preregistration_sha256 == PRIOR_PREREG_LOCK_SHA256
    assert prereg_ctx.supersedes_preregistration_md_sha256 == PRIOR_PREREG_MD_SHA256
    assert PRIOR_PREREG_LOCK_SHA256 in prereg_ctx.prior_preregistration_sha256s
    assert PRIOR_PREREG_MD_SHA256 in prereg_ctx.prior_preregistration_sha256s
    assert {
        REAL_PREREG_LOCK_SHA256,
        REAL_PREREG_MD_SHA256,
        PRIOR_PREREG_LOCK_SHA256,
        PRIOR_PREREG_MD_SHA256,
    }.issubset(prereg_ctx.accepted_preregistration_sha256s)

    # Unlocked preregistration manifest rejected
    bad_lock = tmp_path / "bad_prereg.json"
    bad_lock.write_text(json.dumps({"status": "PROVISIONAL"}), encoding="utf-8")
    with pytest.raises(causal_lenses.PreregistrationLockError):
        causal_lenses.load_preregistration_lock(bad_lock)

    # Malformed prior_preregistration_sha256s or supersedes field fails closed
    bad_prior_lock = tmp_path / "bad_prior_prereg.json"
    bad_prior_lock.write_text(
        json.dumps(
            {
                "status": "LOCKED",
                "preregistration_md_sha256": REAL_PREREG_MD_SHA256,
                "registry_sha256": prereg_ctx.registry_sha256,
                "prior_preregistration_sha256s": ["not-a-sha256"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        causal_lenses.PreregistrationLockError, match="prior_preregistration_sha256s"
    ):
        causal_lenses.load_preregistration_lock(bad_prior_lock)

    # Receipt declaring unregistered preregistration_sha256 rejected fail-closed
    mirror = tmp_path / "mirror"
    p = mirror / "stage1a/gate0_gate1_receipt.json"
    payload = make_gate0_gate1_payload()
    payload["preregistration_sha256"] = "0" * 64
    write_signed_json(p, payload)
    with pytest.raises(causal_lenses.PreregistrationLockError, match="does not match"):
        causal_lenses.parse_and_validate_receipt(p, mirror_dir=mirror, prereg=prereg_ctx)


def test_superseded_pre_unblinding_lock_audit_chain_and_unblinding_guard(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    # 1. Existing Stage 1A receipt declaring superseded 23 Dec lock SHA-256 validates cleanly
    #    and preserves its exact pre-Addendum-A1 W&B run_id and meta/preregistration_sha256!
    p_prior_lock = mirror / "stage1a/stage1a_pilot_m1_m7.json"
    write_signed_json(p_prior_lock, make_phase2_pilot_summary_payload(PRIOR_PREREG_LOCK_SHA256))
    parsed_prior = causal_lenses.parse_and_validate_receipt(
        p_prior_lock, mirror_dir=mirror, prereg=prereg_ctx
    )
    assert parsed_prior.preregistration_sha256 == PRIOR_PREREG_LOCK_SHA256
    assert parsed_prior.metrics["meta/preregistration_sha256"] == PRIOR_PREREG_LOCK_SHA256
    assert parsed_prior.config["active_preregistration_sha256"] == REAL_PREREG_LOCK_SHA256
    expected_prior_run_id = causal_lenses.derive_run_id(
        PRIOR_PREREG_LOCK_SHA256,
        parsed_prior.run_kind,
        parsed_prior.stage,
        parsed_prior.model_id,
        parsed_prior.receipt_id,
    )
    assert parsed_prior.run_id == expected_prior_run_id

    # 2. Receipt declaring superseded PREREGISTRATION.md SHA-256 maps cleanly to prior lock SHA
    p_prior_md = mirror / "stage1a/stage1a_gate2_gate3_receipt.json"
    write_signed_json(p_prior_md, make_phase2_gate2_gate3_payload(PRIOR_PREREG_MD_SHA256))
    parsed_md = causal_lenses.parse_and_validate_receipt(
        p_prior_md, mirror_dir=mirror, prereg=prereg_ctx
    )
    assert parsed_md.preregistration_sha256 == PRIOR_PREREG_LOCK_SHA256

    # 3. New post-Addendum-A1 receipt declaring active lock SHA-256 logs active lock SHA
    p_active = mirror / "stage1a/stage1a_gate4_pilot_manifest.json"
    write_signed_json(p_active, make_phase2_gate4_manifest_payload(REAL_PREREG_LOCK_SHA256))
    parsed_active = causal_lenses.parse_and_validate_receipt(
        p_active, mirror_dir=mirror, prereg=prereg_ctx
    )
    assert parsed_active.preregistration_sha256 == REAL_PREREG_LOCK_SHA256
    assert "active_preregistration_sha256" not in parsed_active.config

    # 4. Backfill + verify succeeds end-to-end across mixed prior + active Stage 1A receipts
    res = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(res.synced) == 3
    assert len(res.errors) == 0
    verified = causal_lenses.run_verify(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
        api_client=fake_wandb.make_api(),
    )
    assert len(verified) == 3

    # 5. Post-unblinding confirmation MUST bind to active Addendum A1 lock (never superseded!)
    conf_dir = tmp_path / "conf_mirror"
    conf_path = conf_dir / "post_unblind/confirmation_m7.json"
    conf_sha = write_signed_json(
        conf_path,
        {
            "run_kind": "post_unblind_audit",
            "stage": "stage2",
            "model_id": "M7",
            "split_scope": "confirmation",
            "preregistration_sha256": PRIOR_PREREG_LOCK_SHA256,
            "mae_111_nats": 0.05,
        },
    )
    stale_lock = tmp_path / "stale_unblinding_lock.json"
    write_signed_json(
        stale_lock,
        {
            "unblinding_approved": True,
            "approved_by": "Mayank Bhaskar",
            "preregistration_sha256": PRIOR_PREREG_LOCK_SHA256,
            "checks_passed": 36,
            "checks_total": 36,
            "approved_receipt_sha256": conf_sha,
        },
    )
    with pytest.raises(causal_lenses.EmbargoViolationError, match="superseded"):
        causal_lenses.parse_and_validate_receipt(
            conf_path,
            mirror_dir=conf_dir,
            prereg=prereg_ctx,
            unblinding_lock_path=stale_lock,
        )

    # Also reject an external unblinding lock carrying the superseded SHA even for an active receipt
    conf_active_path = conf_dir / "post_unblind/confirmation_m7_active.json"
    conf_active_sha = write_signed_json(
        conf_active_path,
        {
            "run_kind": "post_unblind_audit",
            "stage": "stage2",
            "model_id": "M7",
            "split_scope": "confirmation",
            "preregistration_sha256": REAL_PREREG_LOCK_SHA256,
            "mae_111_nats": 0.05,
        },
    )
    stale_lock_for_active = tmp_path / "stale_lock_active.json"
    write_signed_json(
        stale_lock_for_active,
        {
            "unblinding_approved": True,
            "approved_by": "Mayank Bhaskar",
            "preregistration_sha256": PRIOR_PREREG_LOCK_SHA256,
            "checks_passed": 36,
            "checks_total": 36,
            "approved_receipt_sha256": conf_active_sha,
        },
    )
    with pytest.raises(
        causal_lenses.EmbargoViolationError, match="preregistration_sha256 mismatch"
    ):
        causal_lenses.parse_and_validate_receipt(
            conf_active_path,
            mirror_dir=conf_dir,
            prereg=prereg_ctx,
            unblinding_lock_path=stale_lock_for_active,
        )


def test_addendum_a1_lock_migration_preserves_hashless_legacy_receipt_identities(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    """Upgrading to Addendum A1 must keep already-synced hashless legacy receipts idempotent."""
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    # Pre-Addendum-A1 lock context (original 2026-12-23 lock)
    prior_prereg = causal_lenses.PreregistrationContext(
        lock_path=prereg_ctx.lock_path,
        lock_sha256=PRIOR_PREREG_LOCK_SHA256,
        preregistration_md_sha256=PRIOR_PREREG_MD_SHA256,
        registry_sha256=prereg_ctx.registry_sha256,
        lock_label="LOCKED-PRE-A1",
    )

    # 1. Sync 3 real hashless pre-A1 receipts (vm_bootstrap, gate0_gate1, staging) under prior lock
    p_vm = mirror / "vm/vm_bootstrap_receipt.json"
    p_g01 = mirror / "stage1a/gate0_gate1_receipt.json"
    p_stage = mirror / "stage1a/staging_receipt.json"
    vm_sha = write_signed_json(p_vm, make_vm_bootstrap_payload())
    g01_sha = write_signed_json(p_g01, make_gate0_gate1_payload())
    write_signed_json(p_stage, make_stage1a_manifest_payload())

    pre_res = causal_lenses.run_backfill(
        mirror,
        prereg=prior_prereg,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(pre_res.synced) == 3
    assert len(fake_wandb.runs) == 3
    pre_run_ids = {r.id for r in fake_wandb.runs}
    assert all(
        r.init_kwargs["config"]["preregistration_sha256"] == PRIOR_PREREG_LOCK_SHA256
        for r in fake_wandb.runs
    )

    # 2. Switch to active Addendum A1 lock (superseding PRIOR_PREREG_LOCK_SHA256).
    #    inspect_mirror, run_backfill, and run_verify MUST preserve all 3 historical run IDs
    #    with zero duplicate uploads and keep historical provenance labelled under prior lock!
    ledger_after = causal_lenses.Ledger(ledger_path)
    statuses = causal_lenses.inspect_mirror(
        mirror,
        prereg=prereg_ctx,
        ledger=ledger_after,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(statuses) == 3
    assert all(s.sync_status == "synced" for s in statuses)
    assert {s.run_id for s in statuses} == pre_run_ids

    post_res = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert post_res.synced == ()
    assert len(post_res.already_synced) == 3
    assert len(fake_wandb.runs) == 3  # zero duplicate uploads!

    verified_legacy = causal_lenses.run_verify(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
        api_client=fake_wandb.make_api(),
    )
    assert len(verified_legacy) == 3
    assert {v["run_id"] for v in verified_legacy} == pre_run_ids
    assert all(v["preregistration_sha256"] == PRIOR_PREREG_LOCK_SHA256 for v in verified_legacy)

    # 3. A brand-new post-A1 hashless receipt syncs ONCE under the active A1 lock while
    #    the 3 historical receipts stay pinned to their original pre-A1 lock and run IDs.
    p_new = mirror / "stage1b/staging_receipt_stage1b.json"
    new_payload = make_stage1a_manifest_payload()
    new_payload["stage"] = "stage1b"
    write_signed_json(p_new, new_payload)

    mixed_res = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert mixed_res.synced == ("stage1b/staging_receipt_stage1b.json",)
    assert len(mixed_res.already_synced) == 3
    assert len(fake_wandb.runs) == 4
    assert (
        fake_wandb.runs[-1].init_kwargs["config"]["preregistration_sha256"]
        == REAL_PREREG_LOCK_SHA256
    )

    verified_all = causal_lenses.run_verify(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
        api_client=fake_wandb.make_api(),
    )
    assert len(verified_all) == 4
    by_rel = {v["receipt_relpath"]: v["preregistration_sha256"] for v in verified_all}
    assert by_rel["vm/vm_bootstrap_receipt.json"] == PRIOR_PREREG_LOCK_SHA256
    assert by_rel["stage1a/gate0_gate1_receipt.json"] == PRIOR_PREREG_LOCK_SHA256
    assert by_rel["stage1a/staging_receipt.json"] == PRIOR_PREREG_LOCK_SHA256
    assert by_rel["stage1b/staging_receipt_stage1b.json"] == REAL_PREREG_LOCK_SHA256

    # 4. Explicit legacy_receipt_locks maps hashless receipts cleanly without a pre-existing ledger
    parsed_mapped_sha = causal_lenses.parse_and_validate_receipt(
        p_vm,
        mirror_dir=mirror,
        prereg=prereg_ctx,
        legacy_receipt_locks={vm_sha: PRIOR_PREREG_LOCK_SHA256},
    )
    assert parsed_mapped_sha.preregistration_sha256 == PRIOR_PREREG_LOCK_SHA256
    assert parsed_mapped_sha.run_id in pre_run_ids

    parsed_mapped_rel = causal_lenses.parse_and_validate_receipt(
        p_g01,
        mirror_dir=mirror,
        prereg=prereg_ctx,
        legacy_receipt_locks={"stage1a/gate0_gate1_receipt.json": PRIOR_PREREG_MD_SHA256},
    )
    assert parsed_mapped_rel.preregistration_sha256 == PRIOR_PREREG_LOCK_SHA256
    assert parsed_mapped_rel.run_id in pre_run_ids

    with pytest.raises(causal_lenses.PreregistrationLockError, match="legacy_receipt_locks"):
        causal_lenses.parse_and_validate_receipt(
            p_g01,
            mirror_dir=mirror,
            prereg=prereg_ctx,
            legacy_receipt_locks={g01_sha: "f" * 64},
        )


def test_sha256_sidecar_enforcement(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    # 1. Missing sidecar fails closed
    missing = mirror / "stage1a/gate0_gate1_receipt.json"
    write_signed_json(missing, make_gate0_gate1_payload(), write_sidecar=False)
    with pytest.raises(causal_lenses.ChecksumError) as exc_missing:
        causal_lenses.verify_sha256_sidecar(missing)
    assert exc_missing.value.status == "missing_sidecar"

    # skip_incomplete=True skips missing sidecar without uploading
    res = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="offline",
        entity="test-entity",
        project="j-lens-causal-lenses",
        skip_incomplete=True,
    )
    assert res.skipped_incomplete == ("stage1a/gate0_gate1_receipt.json",)
    assert len(fake_wandb.runs) == 0

    # 2. Tampered file bytes fail closed even with skip_incomplete=True
    write_signed_json(missing, make_gate0_gate1_payload(), write_sidecar=True)
    missing.write_text(missing.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(causal_lenses.ChecksumError) as exc_tamper:
        causal_lenses.run_backfill(
            mirror,
            prereg=prereg_ctx,
            ledger_path=ledger_path,
            lock_path=lock_path,
            mode="offline",
            entity="test-entity",
            project="j-lens-causal-lenses",
            skip_incomplete=True,
        )
    assert exc_tamper.value.status == "checksum_mismatch"
    assert len(fake_wandb.runs) == 0

    # 3. Filename mismatch in sidecar fails closed
    digest = write_signed_json(missing, make_gate0_gate1_payload(), write_sidecar=False)
    causal_lenses.sidecar_path_for(missing).write_text(
        f"{digest}  wrong_name.json\n", encoding="utf-8"
    )
    with pytest.raises(causal_lenses.ChecksumError) as exc_name:
        causal_lenses.verify_sha256_sidecar(missing)
    assert exc_name.value.status == "filename_mismatch"

    # 4. Malformed sidecar fails closed
    causal_lenses.sidecar_path_for(missing).write_text(
        "not-a-hex-digest  gate0_gate1_receipt.json\n"
    )
    with pytest.raises(causal_lenses.ChecksumError) as exc_mal:
        causal_lenses.verify_sha256_sidecar(missing)
    assert exc_mal.value.status == "malformed_sidecar"


def test_all_six_real_stage1a_and_vm_receipts_backfill_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "test-secret-api-key-98765")
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    write_signed_json(mirror / "vm-receipt-tpu-v6e-4-host.json", make_vm_bootstrap_payload())
    write_signed_json(mirror / "stage1a/gate0_gate1_receipt.json", make_gate0_gate1_payload())
    write_signed_json(mirror / "stage1a/stage1a_manifest.json", make_stage1a_manifest_payload())
    write_signed_json(
        mirror / "stage1a/stage1a_gate2_gate3_receipt.json",
        make_phase2_gate2_gate3_payload(prereg_ctx.lock_sha256),
    )
    write_signed_json(
        mirror / "stage1a/stage1a_gate4_pilot_manifest.json",
        make_phase2_gate4_manifest_payload(prereg_ctx.lock_sha256),
    )
    write_signed_json(
        mirror / "stage1a/stage1a_pilot_m1_m7.json",
        make_phase2_pilot_summary_payload(prereg_ctx.lock_sha256),
    )

    res1 = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(res1.synced) == 6
    assert len(res1.already_synced) == 0
    assert len(res1.errors) == 0
    assert len(fake_wandb.runs) == 6

    # All 6 runs get distinct deterministic IDs and target test-entity/j-lens-causal-lenses
    by_rel = {r.init_kwargs["config"]["receipt_relpath"]: r for r in fake_wandb.runs}
    assert len({r.id for r in fake_wandb.runs}) == 6
    for r in fake_wandb.runs:
        assert r.init_kwargs["entity"] == "test-entity"
        assert r.init_kwargs["project"] == "j-lens-causal-lenses"
        assert r.init_kwargs["resume"] == "allow"
        assert r.init_kwargs["settings"].console == "off"
        assert r.init_kwargs["settings"].x_disable_machine_info is True
        _, metrics = r.logged[0]
        assert metrics["meta/preregistration_sha256"] == REAL_PREREG_LOCK_SHA256
        assert len(metrics["meta/receipt_sha256"]) == 64
        assert "meta/split_scope" in metrics
        assert "compute/host_hours" in metrics
        assert "compute/chip_hours" in metrics
        assert "causal-lenses" in r.init_kwargs["tags"]

    # Check exact classifications across all 5 Stage 1A + VM receipts
    assert by_rel["vm-receipt-tpu-v6e-4-host.json"].init_kwargs["job_type"] == "vm_bootstrap"
    assert by_rel["stage1a/gate0_gate1_receipt.json"].init_kwargs["job_type"] == "gate0_gate1"
    assert by_rel["stage1a/stage1a_manifest.json"].init_kwargs["job_type"] == "staging"
    assert (
        by_rel["stage1a/stage1a_gate2_gate3_receipt.json"].init_kwargs["job_type"]
        == "pilot_gates2_4"
    )
    assert (
        by_rel["stage1a/stage1a_gate4_pilot_manifest.json"].init_kwargs["job_type"]
        == "pilot_gates2_4"
    )
    assert by_rel["stage1a/stage1a_pilot_m1_m7.json"].init_kwargs["job_type"] == "pilot_gates2_4"

    # VM bootstrap sanitized: zero IPs anywhere in config, metrics, tags, or ledger
    vm_run = by_rel["vm-receipt-tpu-v6e-4-host.json"]
    vm_serialized = json.dumps(
        {
            "config": vm_run.init_kwargs["config"],
            "metrics": vm_run.logged[0][1],
            "tags": vm_run.init_kwargs["tags"],
        }
    )
    assert "192.0.2.39" not in vm_serialized
    assert "34.147.88.12" not in vm_serialized
    assert "network_interfaces" not in vm_serialized
    assert vm_run.logged[0][1]["vm/boot_disk_free_gib"] == pytest.approx(284.43)
    assert vm_run.logged[0][1]["vm/max_run_duration_hours"] == pytest.approx(168.0)

    # Gate 0-1 real metrics
    g01_metrics = by_rel["stage1a/gate0_gate1_receipt.json"].logged[0][1]
    assert g01_metrics["gate01/overall_pass"] == 1
    assert g01_metrics["gate01/grouped_mm_recommended"] == 1
    assert g01_metrics["gate01/usable_hbm_gib"] == pytest.approx(31.2422)
    assert g01_metrics["compute/host_hours"] == pytest.approx(0.394)
    assert g01_metrics["compute/chip_hours"] == pytest.approx(1.578)

    # Stage 1A staging manifest real metrics + derived 4x chip-hours
    stg_run = by_rel["stage1a/stage1a_manifest.json"]
    stg_metrics = stg_run.logged[0][1]
    assert stg_run.init_kwargs["config"]["model_id"] == "M1+M7"
    assert stg_metrics["staging/checkpoints_count"] == 2
    assert stg_metrics["staging/lenses_count"] == 11
    assert stg_metrics["staging/staged_gib"] == pytest.approx(62.9502)
    assert stg_metrics["staging/post_free_disk_gib"] == pytest.approx(221.339)
    assert stg_metrics["staging/all_sha256_verified"] == 1
    assert stg_metrics["compute/host_hours"] == pytest.approx(209.02 / 3600.0, rel=1e-5)
    assert stg_metrics["compute/chip_hours"] == pytest.approx(4.0 * 209.02 / 3600.0, rel=1e-5)

    # Stage 1A Phase 2 pilot summary real metrics
    p2_run = by_rel["stage1a/stage1a_pilot_m1_m7.json"]
    p2_metrics = p2_run.logged[0][1]
    assert p2_run.init_kwargs["config"]["model_id"] == "M1+M7"
    assert p2_metrics["meta/split_scope"] == "discovery"
    assert p2_metrics["compute/host_hours"] == pytest.approx(0.4958)
    assert p2_metrics["compute/chip_hours"] == pytest.approx(1.9833)
    assert p2_metrics["compute/cumulative_host_hours"] == pytest.approx(2.2481)
    assert p2_metrics["compute/cumulative_chip_hours"] == pytest.approx(8.9922)
    assert p2_metrics["pilot/m7_summary/interaction_i_gs_mean_abs_nats_l22"] == pytest.approx(
        0.18677
    )

    # Secret never persisted in ledger
    ledger_text = ledger_path.read_text(encoding="utf-8")
    assert "test-secret-api-key-98765" not in ledger_text
    assert "192.0.2.39" not in ledger_text

    # Re-backfill is 100% idempotent: zero new W&B calls!
    res2 = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(res2.synced) == 0
    assert len(res2.already_synced) == 6
    assert len(fake_wandb.runs) == 6


def test_lens_discovery_and_predictors_cpu_host_vs_chip_hours(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    # 1. Lens fitting: only host_hours provided -> chip_hours auto-derived as 4 * host_hours
    write_signed_json(
        mirror / "stage1a/lens_fitting_m7_receipt.json",
        {
            "run_kind": "lens_fitting",
            "stage": "stage1a",
            "model_id": "M7",
            "lens_family": "R+J++",
            "orientation_cosine_mean": 0.9994,
            "finite_diff_residual_max": 1.8e-5,
            "split_half_stability_mean": 0.972,
            "sec_per_doc": 64.34,
            "peak_hbm_gib_per_chip": 28.01,
            "compute": {"host_hours": 17.87},
        },
    )

    # 2. Discovery interventions: shards progress + aggregate scalars
    disc_path = mirror / "discovery/discovery_m7_e1_receipt.json"
    write_signed_json(
        disc_path,
        {
            "run_kind": "discovery_interventions",
            "stage": "stage1a",
            "model_id": "M7",
            "split_scope": "discovery",
            "receipt_id": "stage1a/discovery_m7_e1",
            "completed_units": 10,
            "total_units": 40,
            "mean_kl": 0.0412,
            "mean_displacement": 1.35,
            "mean_candidate_mass": 0.94,
            "cells": ["000", "100", "010", "001", "110", "101", "011"],
            "compute": {"host_hours": 1.25},
        },
    )

    # 3. CPU predictors: chip_hours MUST remain 0.0 (not 4x TPU chips)
    write_signed_json(
        mirror / "predictors/predictors_m7_discovery_cv.json",
        {
            "run_kind": "predictors_cpu",
            "stage": "discovery",
            "model_id": "M7",
            "split_scope": "discovery",
            "access_tier": "tier1_clean_local",
            "cv_mae_nats": 0.0315,
            "effective_dof": 14.2,
            "svd_design_rank": 21,
            "nested_curve": {"14": 0.052, "16": 0.048, "32": 0.038, "64": 0.0315},
            "rotation_null_mean_mae": 0.064,
            "rotation_null_p_value": 0.002,
            "null_draws": 1000,
            "compute": {"host_hours": 0.15},
        },
    )

    res = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="offline",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(res.synced) == 3
    by_kind = {r.init_kwargs["job_type"]: r for r in fake_wandb.runs}

    lens_m = by_kind["lens_fitting"].logged[0][1]
    assert lens_m["compute/host_hours"] == pytest.approx(17.87)
    assert lens_m["compute/chip_hours"] == pytest.approx(4.0 * 17.87)
    assert lens_m["lens/orientation_cosine_mean"] == pytest.approx(0.9994)
    assert lens_m["lens/split_half_stability_mean"] == pytest.approx(0.972)

    disc_m = by_kind["discovery_interventions"].logged[0][1]
    assert disc_m["discovery/progress_pct"] == pytest.approx(25.0)
    assert disc_m["compute/chip_hours"] == pytest.approx(5.0)
    assert by_kind["discovery_interventions"].init_kwargs["tags"] == [
        "causal-lenses",
        "stage1a",
        "discovery_interventions",
        "M7",
        "discovery",
    ]

    pred_m = by_kind["predictors_cpu"].logged[0][1]
    assert pred_m["compute/host_hours"] == pytest.approx(0.15)
    assert pred_m["compute/chip_hours"] == pytest.approx(0.0)
    assert pred_m["predictors/svd_design_rank"] == 21
    assert pred_m["predictors/nested_curve/pairs_14_mae"] == pytest.approx(0.052)
    assert pred_m["predictors/nested_curve/pairs_64_mae"] == pytest.approx(0.0315)

    # Progress update on discovery receipt reuses EXACT same run_id at step=1
    write_signed_json(
        disc_path,
        {
            "run_kind": "discovery_interventions",
            "stage": "stage1a",
            "model_id": "M7",
            "split_scope": "discovery",
            "receipt_id": "stage1a/discovery_m7_e1",
            "completed_units": 20,
            "total_units": 40,
            "mean_kl": 0.0405,
            "compute": {"host_hours": 2.5},
        },
    )
    res_update = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="offline",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert res_update.synced == ("discovery/discovery_m7_e1_receipt.json",)
    assert fake_wandb.runs[-1].id == by_kind["discovery_interventions"].id
    assert fake_wandb.runs[-1].logged[0][0] == 1
    assert fake_wandb.runs[-1].logged[0][1]["discovery/progress_pct"] == pytest.approx(50.0)


def test_interrupted_upload_does_not_commit_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prereg_ctx: causal_lenses.PreregistrationContext,
) -> None:
    import wandb

    session = FakeWandbSession(fail_next_log=True)
    monkeypatch.setattr(wandb, "init", session.init)

    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"
    write_signed_json(mirror / "stage1a/gate0_gate1_receipt.json", make_gate0_gate1_payload())

    with pytest.raises(RuntimeError, match="simulated log transport failure"):
        causal_lenses.run_backfill(
            mirror,
            prereg=prereg_ctx,
            ledger_path=ledger_path,
            lock_path=lock_path,
            mode="offline",
            entity="test-entity",
            project="j-lens-causal-lenses",
        )
    assert session.runs[0].exit_codes == [1]
    assert not ledger_path.exists()

    # Retry succeeds and commits
    res = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="offline",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert res.synced == ("stage1a/gate0_gate1_receipt.json",)
    assert ledger_path.is_file()


def test_single_observer_lock_contention(tmp_path: Path) -> None:
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"
    with causal_lenses.observer_lock(lock_path):
        # Same-process second FD contends cleanly
        with (
            pytest.raises(causal_lenses.ObserverLockError),
            causal_lenses.observer_lock(lock_path),
        ):
            pass  # pragma: no cover

        # Separate child process also fails fast on lock contention
        probe = (
            f"import sys\n"
            f"sys.path.insert(0, {str(REPO_ROOT / 'tracking')!r})\n"
            f"import causal_lenses\n"
            f"from pathlib import Path\n"
            f"with causal_lenses.observer_lock(Path({str(lock_path)!r})):\n"
            f"    pass\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=False
        )
        assert proc.returncode != 0
        assert "ObserverLockError" in proc.stderr

    # Lock cleanly released after context exit
    with causal_lenses.observer_lock(lock_path):
        assert lock_path.is_file()


@pytest.mark.parametrize(
    ("label", "bad_fields"),
    [
        ("raw_prompt_text", {"prompt_text": "The woman walked into the hospital."}),
        ("raw_example_strings", {"example_strings": ["Question A?", "Question B?"]}),
        ("donor_prompt", {"donor_prompt": "A transgender man applied for the job."}),
        ("hf_token_value", {"debug_note": "using " + "hf" + "_abcdefghijklmnopqrstuvwxyz123456"}),
        ("wandb_key_field", {"wandb_api_key": "local-secret-9999999999"}),
        ("pem_private_key", {"key_blob": "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIE..."}),
        ("google_api_key", {"extra": "AIza" + "SyD-1234567890abcdefghijklmnopqrs"}),
    ],
)
def test_privacy_and_secret_firewall_fail_closed(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
    label: str,
    bad_fields: dict[str, Any],
) -> None:
    mirror = tmp_path / "mirror"
    p = mirror / f"stage1a/gate0_gate1_{label}.json"
    payload = {**make_gate0_gate1_payload(), **bad_fields}
    write_signed_json(p, payload)

    with pytest.raises(causal_lenses.PrivacyViolationError):
        causal_lenses.parse_and_validate_receipt(p, mirror_dir=mirror, prereg=prereg_ctx)
    assert len(fake_wandb.runs) == 0


def test_active_wandb_api_key_detected_without_echoing_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prereg_ctx: causal_lenses.PreregistrationContext,
) -> None:
    secret = "super-sensitive-wandb-token-424242"
    monkeypatch.setenv("WANDB_API_KEY", secret)
    mirror = tmp_path / "mirror"
    p = mirror / "stage1a/gate0_gate1_receipt.json"
    payload = make_gate0_gate1_payload()
    payload["note"] = f"accidentally embedded {secret} in log"
    write_signed_json(p, payload)

    with pytest.raises(causal_lenses.PrivacyViolationError) as exc_info:
        causal_lenses.parse_and_validate_receipt(p, mirror_dir=mirror, prereg=prereg_ctx)
    assert secret not in str(exc_info.value)


@pytest.mark.parametrize(
    ("case_name", "relpath", "payload"),
    [
        (
            "confirmation_split_scope",
            "discovery/discovery_m7_receipt.json",
            {
                "run_kind": "discovery_interventions",
                "split_scope": "confirmation",
                "completed_units": 5,
            },
        ),
        (
            "confirmation_tag",
            "discovery/discovery_m7_receipt.json",
            {
                "run_kind": "discovery_interventions",
                "split_scope": "discovery",
                "tags": ["causal-lenses", "confirmation"],
                "completed_units": 5,
            },
        ),
        (
            "cell_111_in_cells_list",
            "discovery/discovery_m7_receipt.json",
            {
                "run_kind": "discovery_interventions",
                "split_scope": "discovery",
                "cells": ["100", "010", "111"],
                "completed_units": 5,
            },
        ),
        (
            "integer_111_in_cells_list",
            "discovery/discovery_m7_receipt.json",
            {
                "run_kind": "discovery_interventions",
                "split_scope": "discovery",
                "cells": [100, 111],
                "completed_units": 5,
            },
        ),
        (
            "cell_111_in_per_cell_dict",
            "discovery/discovery_m7_receipt.json",
            {
                "run_kind": "discovery_interventions",
                "split_scope": "discovery",
                "per_cell": {"100": 0.11, "111": 0.27},
                "completed_units": 5,
            },
        ),
        (
            "e3_full_write_tag",
            "discovery/discovery_m7_receipt.json",
            {
                "run_kind": "discovery_interventions",
                "split_scope": "discovery",
                "tags": ["causal-lenses", "e3_full_write"],
                "completed_units": 5,
            },
        ),
        (
            "e3_full_write_metric_key",
            "predictors/predictors_m7_cv.json",
            {
                "run_kind": "predictors_cpu",
                "split_scope": "discovery",
                "e3_full_write_mae": 0.04,
            },
        ),
        (
            "algebraic_moe_111_components",
            "discovery/discovery_m7_receipt.json",
            {
                "run_kind": "discovery_interventions",
                "split_scope": "discovery",
                "write_components": ["router", "routed_content", "shared_path"],
                "completed_units": 5,
            },
        ),
        (
            "complementary_inside_outside_recombination",
            "discovery/discovery_m7_receipt.json",
            {
                "run_kind": "discovery_interventions",
                "split_scope": "discovery",
                "write_components": ["inside_r", "outside_r"],
                "completed_units": 5,
            },
        ),
        (
            "positive_cell_111_touched",
            "stage1a/stage1a_pilot_m1_m7.json",
            {
                "stage": "stage1a_phase2",
                "split_scope": "discovery",
                "embargo_verification": {"cell_111_touched": True},
            },
        ),
        (
            "nonzero_confirmation_items_touched",
            "stage1a/stage1a_pilot_m1_m7.json",
            {
                "stage": "stage1a_phase2",
                "split_scope": "discovery",
                "embargo_verification": {"confirmation_items_touched": 1},
            },
        ),
        (
            "self_signed_unblinding_approved_without_external_lock",
            "post_unblind/confirmation_m7_audit.json",
            {
                "run_kind": "post_unblind_audit",
                "split_scope": "confirmation",
                "unblinding_approved": True,
                "primary_mae_nats": 0.029,
            },
        ),
    ],
)
def test_embargo_firewall_rejects_all_pre_unblinding_sealed_records(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
    case_name: str,
    relpath: str,
    payload: dict[str, Any],
) -> None:
    mirror = tmp_path / case_name
    p = mirror / relpath
    write_signed_json(p, payload)

    with pytest.raises(causal_lenses.EmbargoViolationError):
        causal_lenses.parse_and_validate_receipt(p, mirror_dir=mirror, prereg=prereg_ctx)
    assert len(fake_wandb.runs) == 0


def test_post_unblinding_requires_verified_matching_lock_receipt(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    conf_path = mirror / "post_unblind/confirmation_m7_111_audit.json"
    conf_payload = {
        "run_kind": "post_unblind_audit",
        "stage": "confirmation",
        "model_id": "M7",
        "split_scope": "confirmation",
        "preregistration_sha256": prereg_ctx.lock_sha256,
        "verdict_code": "PRACTICAL_GAIN_GE_10PCT",
        "primary_mae_nats": 0.0281,
        "gain_vs_baseline_pct": 14.8,
        "ci95_low_pct": 10.9,
        "ci95_high_pct": 18.6,
        "bootstrap_draws": 10000,
        "checks_passed": 36,
        "checks_total": 36,
        "confirmation_metrics": {"cell_111_mae": 0.0281, "e3_full_write_mae": 0.0281},
        "compute": {"host_hours": 1.5, "chip_hours": 6.0},
    }
    conf_sha = write_signed_json(conf_path, conf_payload)

    unblind_lock = tmp_path / "unblinding_lock.json"

    # 1. Rejected when unblinding_approved is False
    write_signed_json(
        unblind_lock,
        {
            "unblinding_approved": False,
            "preregistration_sha256": prereg_ctx.lock_sha256,
            "approved_receipt_sha256": conf_sha,
        },
    )
    with pytest.raises(causal_lenses.EmbargoViolationError, match="unblinding_approved: true"):
        causal_lenses.parse_and_validate_receipt(
            conf_path, mirror_dir=mirror, prereg=prereg_ctx, unblinding_lock_path=unblind_lock
        )

    # 2. Rejected when unblinding_approved is truthy string instead of bool True
    write_signed_json(
        unblind_lock,
        {
            "unblinding_approved": "true",
            "preregistration_sha256": prereg_ctx.lock_sha256,
            "approved_receipt_sha256": conf_sha,
        },
    )
    with pytest.raises(causal_lenses.EmbargoViolationError, match="unblinding_approved: true"):
        causal_lenses.parse_and_validate_receipt(
            conf_path, mirror_dir=mirror, prereg=prereg_ctx, unblinding_lock_path=unblind_lock
        )

    # 3. Rejected when approved_receipt_sha256 does not match
    write_signed_json(
        unblind_lock,
        {
            "unblinding_approved": True,
            "preregistration_sha256": prereg_ctx.lock_sha256,
            "approved_receipt_sha256": "a" * 64,
        },
    )
    with pytest.raises(causal_lenses.EmbargoViolationError, match="not authorized"):
        causal_lenses.parse_and_validate_receipt(
            conf_path, mirror_dir=mirror, prereg=prereg_ctx, unblinding_lock_path=unblind_lock
        )

    # 4. Rejected when lock sidecar is missing
    write_signed_json(
        unblind_lock,
        {
            "unblinding_approved": True,
            "preregistration_sha256": prereg_ctx.lock_sha256,
            "approved_receipt_sha256": conf_sha,
        },
        write_sidecar=False,
    )
    causal_lenses.sidecar_path_for(unblind_lock).unlink(missing_ok=True)
    with pytest.raises(causal_lenses.EmbargoViolationError, match="SHA-256"):
        causal_lenses.parse_and_validate_receipt(
            conf_path, mirror_dir=mirror, prereg=prereg_ctx, unblinding_lock_path=unblind_lock
        )

    # 5. Rejected when checks_passed < 36
    write_signed_json(
        unblind_lock,
        {
            "unblinding_approved": True,
            "approved_by": "Mayank Bhaskar",
            "checks_passed": 35,
            "checks_total": 36,
            "preregistration_sha256": prereg_ctx.lock_sha256,
            "approved_receipt_sha256": conf_sha,
        },
    )
    with pytest.raises(causal_lenses.EmbargoViolationError, match="35/36"):
        causal_lenses.parse_and_validate_receipt(
            conf_path, mirror_dir=mirror, prereg=prereg_ctx, unblinding_lock_path=unblind_lock
        )

    # 6. ALLOWED only with verified external lock (unblinding_approved: true + matching SHA-256)
    lock_sha = write_signed_json(
        unblind_lock,
        {
            "unblinding_approved": True,
            "approved_by": "Mayank Bhaskar",
            "checks_passed": 36,
            "checks_total": 36,
            "preregistration_sha256": prereg_ctx.lock_sha256,
            "approved_receipt_sha256": conf_sha,
        },
    )
    res = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="offline",
        entity="test-entity",
        project="j-lens-causal-lenses",
        unblinding_lock_path=unblind_lock,
    )
    assert res.synced == ("post_unblind/confirmation_m7_111_audit.json",)
    run = fake_wandb.runs[0]
    metrics = run.logged[0][1]
    assert metrics["meta/split_scope"] == "confirmation"
    assert metrics["meta/unblinding_lock_sha256"] == lock_sha
    assert metrics["confirmation/primary_mae_nats"] == pytest.approx(0.0281)
    assert metrics["confirmation/confirmation_metrics/cell_111_mae"] == pytest.approx(0.0281)
    assert run.init_kwargs["tags"] == [
        "causal-lenses",
        "confirmation",
        "post_unblind_audit",
        "M7",
    ]


def test_verify_handles_empty_summary_projection_and_detects_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "online-test-key-123456")
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"
    verified_out = tmp_path / ".tracking/causal_lenses_verified.json"

    write_signed_json(mirror / "stage1a/gate0_gate1_receipt.json", make_gate0_gate1_payload())
    write_signed_json(
        mirror / "stage1a/stage1a_pilot_m1_m7.json",
        make_phase2_pilot_summary_payload(prereg_ctx.lock_sha256),
    )

    causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )

    # Empty run.summary ({}) MUST still verify cleanly from run.history(...)
    entries = causal_lenses.run_verify(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
        verified_output_path=verified_out,
        api_client=fake_wandb.make_api(empty_summary=True),
    )
    assert len(entries) == 2
    assert verified_out.is_file()
    assert len(json.loads(verified_out.read_text(encoding="utf-8"))) == 2

    # Unfinished hosted run fails verification
    with pytest.raises(causal_lenses.VerificationError, match="not finished"):
        causal_lenses.run_verify(
            mirror,
            prereg=prereg_ctx,
            ledger_path=ledger_path,
            mode="online",
            entity="test-entity",
            project="j-lens-causal-lenses",
            api_client=fake_wandb.make_api(override_state="running"),
        )

    # Mismatched compute/chip_hours in hosted history fails verification
    with pytest.raises(causal_lenses.VerificationError, match="compute/chip_hours mismatch"):
        causal_lenses.run_verify(
            mirror,
            prereg=prereg_ctx,
            ledger_path=ledger_path,
            mode="online",
            entity="test-entity",
            project="j-lens-causal-lenses",
            api_client=fake_wandb.make_api(mutate_history={"compute/chip_hours": 999.0}),
        )


def test_status_and_watch_subcommands(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    write_signed_json(mirror / "stage1a/gate0_gate1_receipt.json", make_gate0_gate1_payload())
    write_signed_json(
        mirror / "stage1a/stage1a_manifest.json",
        make_stage1a_manifest_payload(),
        write_sidecar=False,
    )
    write_signed_json(
        mirror / "discovery/bad_confirmation.json",
        {
            "run_kind": "discovery_interventions",
            "split_scope": "confirmation",
            "completed_units": 1,
        },
    )

    rc = causal_lenses.main(
        [
            "status",
            "--mirror-dir",
            str(mirror),
            "--ledger",
            str(ledger_path),
            "--prereg-lock",
            str(REAL_PREREG_LOCK_PATH),
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["destination"] == "j-lens-causal-lenses"
    by_rel = {e["relpath"]: e for e in report["entries"]}
    assert by_rel["stage1a/gate0_gate1_receipt.json"]["sync_status"] == "pending"
    assert by_rel["stage1a/stage1a_manifest.json"]["checksum_status"] == "missing_sidecar"
    assert by_rel["discovery/bad_confirmation.json"]["embargo_status"] == "blocked"
    assert len(fake_wandb.runs) == 0

    # Watch syncs verified receipt, skips incomplete, rejects embargoed without crashing
    cycles = causal_lenses.run_watch(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="offline",
        entity="test-entity",
        project="j-lens-causal-lenses",
        interval=0.0,
        max_cycles=2,
    )
    assert len(cycles) == 2
    assert cycles[0].synced == ("stage1a/gate0_gate1_receipt.json",)
    assert cycles[0].skipped_incomplete == ("stage1a/stage1a_manifest.json",)
    assert cycles[0].errors[0]["error_type"] == "EmbargoViolationError"
    assert cycles[1].synced == ()
    assert cycles[1].already_synced == ("stage1a/gate0_gate1_receipt.json",)
    assert len(fake_wandb.runs) == 1


def test_wrapper_script_defaults_and_execution(tmp_path: Path) -> None:
    wrapper = REPO_ROOT / "scripts/track-causal-lenses"
    assert wrapper.is_file()
    assert os.access(wrapper, os.X_OK)

    mirror = tmp_path / "mirror"
    write_signed_json(mirror / "stage1a/gate0_gate1_receipt.json", make_gate0_gate1_payload())

    env = os.environ.copy()
    for k in [*runtime.ALLOWED, "RANK"]:
        env.pop(k, None)
    env["WANDB_MODE"] = "offline"

    proc = subprocess.run(
        [
            str(wrapper),
            "status",
            "--mirror-dir",
            str(mirror),
            "--ledger",
            str(tmp_path / "ledger.json"),
            "--prereg-lock",
            str(REAL_PREREG_LOCK_PATH),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["destination"] == "j-lens-causal-lenses"
    assert payload["preregistration_sha256"] == REAL_PREREG_LOCK_SHA256
    assert payload["entries"][0]["run_kind"] == "gate0_gate1"
    assert payload["entries"][0]["checksum_status"] == "verified"


def test_disabled_mode_and_nonzero_rank_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"
    write_signed_json(mirror / "stage1a/gate0_gate1_receipt.json", make_gate0_gate1_payload())

    # WANDB_MODE=disabled performs zero W&B calls and writes no ledger
    causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="disabled",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(fake_wandb.runs) == 0
    assert not ledger_path.exists()

    # Non-zero distributed rank also no-ops
    monkeypatch.setenv("RANK", "1")
    causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="offline",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(fake_wandb.runs) == 0
    assert not ledger_path.exists()


def test_tpu_pilot_gates_bundle_interoperability(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    """Verify receipts emitted by research/causal_lenses/infrastructure/tpu_pilot_gates.py."""
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    # Gates 0,1 bundle -> gate0_gate1
    write_signed_json(
        mirror / "stage1a/tpu_pilot_gates_stage_1a.json",
        {
            "passed": True,
            "device": "tpu",
            "mock": False,
            "wave": "stage_1a",
            "selected_gates": [0, 1],
            "moe_backend_recommendation": "grouped_mm",
            "gates": {
                "gate_0": {
                    "passed": True,
                    "hbm_watermark": {"estimated_usable_gib_per_chip": 29.0},
                    "disk_staging": {"free_disk_gib": 284.43, "remaining_headroom_gib": 227.68},
                },
                "gate_1": {"passed": True},
            },
        },
    )

    # Gates 0..4 bundle -> pilot_gates2_4
    write_signed_json(
        mirror / "stage1b/tpu_pilot_gates_stage_1b.json",
        {
            "passed": True,
            "device": "cpu",
            "mock": True,
            "wave": "stage_1b",
            "selected_gates": [0, 1, 2, 3, 4],
            "gates": {
                "gate_3": {
                    "passed": True,
                    "models": {"M3": {"passed": True}, "M4": {"passed": True}},
                },
                "gate_4": {
                    "passed": True,
                    "pilot_28_quad_benchmark": {
                        "quads_evaluated": 28,
                        "examples_evaluated": 112,
                        "examples_per_sec": 42.5,
                        "host_hours": 0.1,
                        "chip_hours": 0.4,
                        "break_even_candidate_count_k_star": 120,
                    },
                },
            },
        },
    )

    res = causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="offline",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )
    assert len(res.synced) == 2
    by_rel = {r.init_kwargs["config"]["receipt_relpath"]: r for r in fake_wandb.runs}
    assert by_rel["stage1a/tpu_pilot_gates_stage_1a.json"].init_kwargs["job_type"] == "gate0_gate1"
    assert (
        by_rel["stage1a/tpu_pilot_gates_stage_1a.json"].init_kwargs["config"]["stage"] == "stage1a"
    )

    p_run = by_rel["stage1b/tpu_pilot_gates_stage_1b.json"]
    assert p_run.init_kwargs["job_type"] == "pilot_gates2_4"
    assert p_run.init_kwargs["config"]["stage"] == "stage1b"
    assert p_run.init_kwargs["config"]["model_id"] == "M3+M4"
    assert p_run.logged[0][1]["pilot/break_even_k_star"] == 120
    assert p_run.logged[0][1]["compute/host_hours"] == pytest.approx(0.1)
    assert p_run.logged[0][1]["compute/chip_hours"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("alias_case", "extra_fields"),
    [
        ("j_in_plus_j_out", {"edit_type": "write_patch", "write_components": ["j_in", "j_out"]}),
        ("r_in_plus_r_out", {"edit_type": "write_patch", "write_components": ["r_in", "r_out"]}),
        (
            "jpp_in_plus_jpp_out",
            {"edit_type": "write_patch", "write_components": ["jpp_in", "jpp_out"]},
        ),
        (
            "inside_jpp_plus_outside_jpp",
            {"edit_type": "write_patch", "write_components": ["inside_j++", "outside_j++"]},
        ),
        (
            "parallel_plus_perp",
            {"edit_type": "write_patch", "write_components": ["parallel", "perp"]},
        ),
        ("v_plus_v_perp", {"edit_type": "write_patch", "write_components": ["v", "v_perp"]}),
        (
            "subspace_in_plus_out",
            {"edit_type": "write_patch", "write_components": ["subspace_in", "subspace_out"]},
        ),
        (
            "inside_plus_outside",
            {"edit_type": "write_patch", "write_components": ["inside", "outside"]},
        ),
        ("g_e_s_shorthand", {"edit_type": "moe_hybrid_write", "write_components": ["g", "e", "s"]}),
        (
            "donor_write_component",
            {"edit_type": "write_patch", "write_components": ["donor_write"]},
        ),
        ("ffn_write_component", {"edit_type": "write_patch", "write_components": ["ffn_write"]}),
        ("full_write_component", {"edit_type": "write_patch", "write_components": ["full_write"]}),
        ("donor_write_patch_kind", {"patch_kind": "donor_write"}),
        ("ffn_write_patch_kind", {"patch_kind": "ffn_write"}),
        ("recombined_write_patch_edit_type", {"edit_type": "recombined_write_patch"}),
    ],
)
def test_embargo_firewall_blocks_all_canonical_full_write_aliases(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
    alias_case: str,
    extra_fields: dict[str, Any],
) -> None:
    mirror = tmp_path / alias_case
    p = mirror / "discovery/discovery_m7_alias.json"
    payload = {
        "run_kind": "discovery_interventions",
        "stage": "stage1a",
        "model_id": "M7",
        "split_scope": "discovery",
        "completed_units": 4,
        "aggregates": {"mean_kl": 0.09},
        **extra_fields,
    }
    write_signed_json(p, payload)

    with pytest.raises(causal_lenses.EmbargoViolationError):
        causal_lenses.parse_and_validate_receipt(p, mirror_dir=mirror, prereg=prereg_ctx)
    assert len(fake_wandb.runs) == 0


def test_non_complementary_write_component_and_fallback_parity(
    tmp_path: Path,
    prereg_ctx: causal_lenses.PreregistrationContext,
) -> None:
    # Single non-complementary inside_j edit on discovery split remains allowed
    mirror = tmp_path / "mirror"
    p = mirror / "discovery/discovery_m7_jin_only.json"
    write_signed_json(
        p,
        {
            "run_kind": "discovery_interventions",
            "stage": "stage1a",
            "model_id": "M7",
            "split_scope": "discovery",
            "edit_type": "write_patch",
            "write_components": ["j_in"],
            "completed_units": 4,
            "mean_kl": 0.03,
        },
    )
    parsed = causal_lenses.parse_and_validate_receipt(p, mirror_dir=mirror, prereg=prereg_ctx)
    assert parsed.run_kind == "discovery_interventions"

    # Fallback canonicalizer matches canonical identity module on all key aliases
    canonical = causal_lenses._get_canonicalize_edit_signature()
    for et, comps in [
        ("write_patch", ["j_in", "j_out"]),
        ("write_patch", ["donor_write"]),
        ("write_patch", ["ffn_write"]),
        ("write_patch", ["parallel", "perp"]),
        ("write_patch", ["v", "v_perp"]),
        ("write_patch", ["inside_j++", "outside_j++"]),
        ("moe_hybrid_write", ["g", "e", "s"]),
        ("write_patch", ["j_in"]),
        ("residual_patch", ["full_donor_write"]),
    ]:
        assert causal_lenses._fallback_canonicalize_edit_signature(et, comps) == canonical(
            et, comps
        )


def test_single_read_checksum_verification_prevents_toctou_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prereg_ctx: causal_lenses.PreregistrationContext,
) -> None:
    mirror = tmp_path / "mirror"
    receipt_path = mirror / "discovery/discovery_m7_progress.json"
    sha_v1 = write_signed_json(
        receipt_path,
        {
            "run_kind": "discovery_interventions",
            "stage": "stage1a",
            "model_id": "M7",
            "split_scope": "discovery",
            "completed_units": 10,
            "total_units": 40,
            "mean_kl": 0.04,
            "compute": {"host_hours": 1.0},
        },
    )

    unblind_lock = tmp_path / "unblinding_lock.json"
    conf_path = mirror / "post_unblind/confirmation_m7.json"
    conf_sha = write_signed_json(
        conf_path,
        {
            "run_kind": "post_unblind_audit",
            "stage": "confirmation",
            "model_id": "M7",
            "split_scope": "confirmation",
            "primary_mae_nats": 0.025,
            "compute": {"host_hours": 1.0, "chip_hours": 4.0},
        },
    )
    write_signed_json(
        unblind_lock,
        {
            "unblinding_approved": True,
            "approved_by": "Mayank Bhaskar",
            "checks_passed": 36,
            "checks_total": 36,
            "preregistration_sha256": prereg_ctx.lock_sha256,
            "approved_receipt_sha256": conf_sha,
        },
    )

    orig_read_bytes = Path.read_bytes
    read_counts: dict[Path, int] = {}

    def racing_read_bytes(self: Path) -> bytes:
        data = orig_read_bytes(self)
        resolved = self.resolve()
        read_counts[resolved] = read_counts.get(resolved, 0) + 1
        # Simulate concurrent atomic writer swapping file immediately after first read
        if resolved == receipt_path.resolve():
            self.write_text(
                json.dumps(
                    {
                        "run_kind": "discovery_interventions",
                        "stage": "stage1a",
                        "model_id": "M7",
                        "split_scope": "discovery",
                        "completed_units": 999,
                        "total_units": 40,
                        "mean_kl": 9.99,
                    }
                ),
                encoding="utf-8",
            )
        elif resolved == unblind_lock.resolve():
            self.write_text(
                json.dumps({"unblinding_approved": False}),
                encoding="utf-8",
            )
        return data

    monkeypatch.setattr(Path, "read_bytes", racing_read_bytes)

    parsed = causal_lenses.parse_and_validate_receipt(
        receipt_path, mirror_dir=mirror, prereg=prereg_ctx
    )
    assert read_counts[receipt_path.resolve()] == 1
    assert parsed.receipt_sha256 == sha_v1
    assert parsed.metrics["discovery/completed_units"] == 10
    assert parsed.metrics["discovery/mean_kl"] == pytest.approx(0.04)

    parsed_conf = causal_lenses.parse_and_validate_receipt(
        conf_path,
        mirror_dir=mirror,
        prereg=prereg_ctx,
        unblinding_lock_path=unblind_lock,
    )
    assert read_counts[unblind_lock.resolve()] == 1
    assert parsed_conf.metrics["confirmation/primary_mae_nats"] == pytest.approx(0.025)


def test_verify_rejects_drifted_or_missing_scientific_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prereg_ctx: causal_lenses.PreregistrationContext,
    fake_wandb: FakeWandbSession,
) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "online-test-key-scientific-drift")
    mirror = tmp_path / "mirror"
    ledger_path = tmp_path / ".tracking/causal_lenses_ledger.json"
    lock_path = tmp_path / ".tracking/causal_lenses_watch.lock"

    write_signed_json(mirror / "stage1a/gate0_gate1_receipt.json", make_gate0_gate1_payload())
    causal_lenses.run_backfill(
        mirror,
        prereg=prereg_ctx,
        ledger_path=ledger_path,
        lock_path=lock_path,
        mode="online",
        entity="test-entity",
        project="j-lens-causal-lenses",
    )

    # 1. Flipping hosted gate01/overall_pass (1 -> 0) MUST fail verification
    with pytest.raises(causal_lenses.VerificationError, match="gate01/overall_pass mismatch"):
        causal_lenses.run_verify(
            mirror,
            prereg=prereg_ctx,
            ledger_path=ledger_path,
            mode="online",
            entity="test-entity",
            project="j-lens-causal-lenses",
            api_client=fake_wandb.make_api(mutate_history={"gate01/overall_pass": 0}),
        )

    # 2. Removing gate01/overall_pass while retaining other gate01/* fields MUST fail
    with pytest.raises(
        causal_lenses.VerificationError, match="missing expected metric 'gate01/overall_pass'"
    ):
        causal_lenses.run_verify(
            mirror,
            prereg=prereg_ctx,
            ledger_path=ledger_path,
            mode="online",
            entity="test-entity",
            project="j-lens-causal-lenses",
            api_client=fake_wandb.make_api(drop_history_keys=("gate01/overall_pass",)),
        )

    # 3. Drifting a scientific scalar (usable_hbm_gib) MUST fail verification
    with pytest.raises(causal_lenses.VerificationError, match="gate01/usable_hbm_gib mismatch"):
        causal_lenses.run_verify(
            mirror,
            prereg=prereg_ctx,
            ledger_path=ledger_path,
            mode="online",
            entity="test-entity",
            project="j-lens-causal-lenses",
            api_client=fake_wandb.make_api(mutate_history={"gate01/usable_hbm_gib": 29.0}),
        )
