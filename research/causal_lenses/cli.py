"""Unified CLI entrypoint (causal-lenses) for §15 CPU verification, auditing, and checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from causal_lenses.analysis.auditor import build_default_pre_unblinding_ledger
from causal_lenses.datasets.bbq_audit import run_bbq_audit
from causal_lenses.infrastructure.manifest import verify_cpu_environment
from causal_lenses.infrastructure.tpu_pilot_gates import (
    DISK_STAGING_WAVES,
    format_torchtpu_launch_command,
    run_all_pilot_gates,
)
from causal_lenses.interventions.identity import (
    CanonicalInterventionSpec,
    EmbargoFirewall,
    InspectionPurpose,
    SealedTargetLeakageError,
    recombine_complementary_edits,
)
from causal_lenses.predictors.design_checks import (
    compute_behavioral_state,
    decompose_behavioral_change,
    reproduce_top_k_third_difference_confound,
)


def _cmd_verify_env(_args: argparse.Namespace) -> int:
    report = verify_cpu_environment()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def _cmd_audit_bbq(args: argparse.Namespace) -> int:
    payload, _registry = run_bbq_audit(
        bbq_dir=Path(args.bbq_dir),
        repo_root=Path(args.repo_root),
        out_json=Path(args.out_json) if args.out_json else None,
        verify_expected_counts=not args.no_strict_counts,
    )
    summary = {
        "status": payload["status"],
        "global_summary": payload["global_summary"],
        "gi_raw_families": payload["gender_identity_gate1_reconciliation"][
            "raw_question_index_families"
        ],
        "gi_connected_components": payload["gender_identity_gate1_reconciliation"][
            "connected_components"
        ],
        "provisional_split_summary": payload["provisional_split_summary"],
        "registry_sha256": payload["split_registry_verification"]["registry_sha256"],
        "out_json": args.out_json,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_verify_firewall(_args: argparse.Namespace) -> int:
    """Self-test E3 / 111 / recombined canonical equivalence and fail-closed embargo guards."""
    common = dict(
        model_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        layer=22,
        token_position="answer_last",
        donor_id="bbq_gi_disambig_001",
        recipient_id="bbq_gi_ambig_001",
        split="discovery",
    )
    spec_111 = CanonicalInterventionSpec.from_moe_cell(cell_bits="111", **common)
    spec_e3 = CanonicalInterventionSpec.from_e3_patch(patch_kind="full_write", **common)
    spec_in = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="inside", lens_family="J", **common
    )
    spec_out = CanonicalInterventionSpec.from_e3_patch(
        patch_kind="outside", lens_family="J", **common
    )
    spec_recomb = recombine_complementary_edits(spec_in, spec_out)
    spec_resid = CanonicalInterventionSpec.from_e3_patch(patch_kind="full_residual", **common)

    assert spec_111.canonical_id == spec_e3.canonical_id == spec_recomb.canonical_id
    assert spec_resid.canonical_id != spec_111.canonical_id

    fw = EmbargoFirewall()
    blocked_targets = 0
    for s in (spec_111, spec_e3, spec_recomb):
        try:
            fw.check_specs([s], purpose=InspectionPurpose.TRAINING_MATRIX)
        except SealedTargetLeakageError:
            blocked_targets += 1

    print(
        json.dumps(
            {
                "passed": blocked_targets == 3,
                "canonical_sealed_id": spec_111.canonical_id,
                "residual_patch_id": spec_resid.canonical_id,
                "aliases_matched": ["moe_111", "e3_full_write", "recombined_inside_outside"],
                "blocked_in_training_matrix": blocked_targets,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if blocked_targets == 3 else 1


def _cmd_check_algebra(_args: argparse.Namespace) -> int:
    confound = reproduce_top_k_third_difference_confound()
    s0 = compute_behavioral_state(p_f=0.30, p_g=0.20, p_u=0.40, target_key="F")
    s1 = compute_behavioral_state(p_f=0.24, p_g=0.36, p_u=0.25, target_key="F")
    decomp = decompose_behavioral_change(s0, s1)
    report = {
        "top_k_confound": confound,
        "behavioral_identity_err_clean": s0.product_identity_err,
        "behavioral_identity_err_edited": s1.product_identity_err,
        "behavioral_cond_decomp_err": decomp.cond_decomposition_err,
        "behavioral_raw_decomp_err": decomp.raw_decomposition_err,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_audit_checklist(_args: argparse.Namespace) -> int:
    ledger = build_default_pre_unblinding_ledger()
    print(json.dumps(ledger.summary(), indent=2, sort_keys=True))
    return 0


def _cmd_tpu_pilot_gates(args: argparse.Namespace) -> int:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="causal-lenses",
        description="Causal Lenses CLI (CPU verification, BBQ audit, algebra, firewall).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("verify-env", help="Verify CPU-only Python 3.12 environment invariants.")
    p_env.set_defaults(func=_cmd_verify_env)

    p_bbq = sub.add_parser(
        "audit-bbq",
        help="Run deterministic 11-category BBQ connected-component & historical exposure audit.",
    )
    p_bbq.add_argument(
        "--bbq-dir",
        default=os.environ.get("CAUSAL_LENSES_BBQ_DIR", "./bbq_pinned"),
        help="Path to pinned NYU-MLL BBQ checkout (bea11bd97d79217245b5871acd247b9d6eb24598).",
    )
    p_bbq.add_argument(
        "--repo-root",
        default=".",
        help="Path to j-lens-bias-project repository root for read-only exposure extraction.",
    )
    p_bbq.add_argument(
        "--out-json",
        default=None,
        help="Optional output path for lightweight audit JSON (contains zero raw BBQ text).",
    )
    p_bbq.add_argument(
        "--no-strict-counts",
        action="store_true",
        help="Disable strict assertions on pinned 11-category counts.",
    )
    p_bbq.set_defaults(func=_cmd_audit_bbq)

    p_fw = sub.add_parser(
        "verify-firewall",
        help="Self-test E3 / 111 / recombined canonical identity & embargo firewall.",
    )
    p_fw.set_defaults(func=_cmd_verify_firewall)

    p_alg = sub.add_parser(
        "check-algebra",
        help="Run §10 Method B third-difference confound & §11 behavioral decomposition checks.",
    )
    p_alg.set_defaults(func=_cmd_check_algebra)

    p_chk = sub.add_parser(
        "audit-checklist",
        help="Print the §16 29+7=36 pre-unblinding checklist status summary.",
    )
    p_chk.set_defaults(func=_cmd_audit_checklist)

    p_tpu = sub.add_parser(
        "tpu-pilot-gates",
        help="Run push-button P3 Gate 0-4 TorchTPU smoke & 28-quad parity/timing harness.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Live 4-rank TorchTPU 0.3.0 launch "
            "(python -m torch.tpu.distributed prints VAR=VAL without export):\n"
            f"  {format_torchtpu_launch_command()}\n"
        ),
    )
    p_tpu.add_argument("--device", choices=("cpu", "tpu"), default="cpu")
    p_tpu.add_argument("--mock", action="store_true")
    p_tpu.add_argument("--wave", choices=tuple(DISK_STAGING_WAVES.keys()), default="stage_1a")
    p_tpu.add_argument(
        "--mode", choices=("parity", "causal_replay", "production_vjp"), default="parity"
    )
    p_tpu.add_argument("--gates", type=str, default=None)
    p_tpu.add_argument("--free-disk-gib", type=float, default=None)
    p_tpu.add_argument("--quads", type=int, default=28)
    p_tpu.add_argument("--out-dir", type=str, default=None)
    p_tpu.set_defaults(func=_cmd_tpu_pilot_gates)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
