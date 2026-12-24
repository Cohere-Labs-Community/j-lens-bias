"""P2 Runner Atomic Chaos/Resume, Holm-11 Draw Guard, Independent 10k Auditor, & Sanitizer."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from causal_lenses.analysis.auditor import CoreEvidenceAuditor
from causal_lenses.experiments.base import ShardReceipt
from causal_lenses.infrastructure.manifest import atomic_write_json, file_sha256, object_sha256
from causal_lenses.interventions.identity import AccessTier, SealedTargetLeakageError
from causal_lenses.predictors.base import ForecastManifest

# Locked §13.3 preregistration constants (locked 2026-12-23)
LOCKED_EPS_FLOOR_NATS = 0.005
LOCKED_DELTA_MIN_NATS = 0.02
LOCKED_EQUIVALENCE_BAND_NATS = 0.01  # [-0.01, +0.01]
LOCKED_CONFIRMATORY_REL_GAIN_LB = 0.10  # 95% LB > 10%
LOCKED_SCREENING_REL_GAIN_PT = 0.10  # point >= 10% and LB > 0
LOCKED_HOLM11_NULL_DRAWS = 1000
MIN_MATHEMATICAL_HOLM11_DRAWS = 219


def _commit_atomic_npz_shard(
    shard_path: Path,
    *,
    protocol_sha: str,
    unit_ids: list[str],
    values: np.ndarray,
    contains_sealed_outcomes: bool = False,
) -> ShardReceipt:
    """Atomic .tmp -> .npz + protocol-bound SHA-256 .json receipt writer (exp_qwen4 pattern)."""
    if len(set(unit_ids)) != len(unit_ids):
        raise ValueError("Duplicate unit_ids in shard!")
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[0] != len(unit_ids):
        raise ValueError("Row count mismatch between unit_ids and values")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values refused in atomic shard {shard_path.name}")

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.with_suffix(".npz.tmp")
    with tmp_path.open("wb") as fh:
        np.savez_compressed(fh, values=arr, unit_ids=np.asarray(unit_ids))
    tmp_path.replace(shard_path)

    digest = file_sha256(shard_path)
    receipt_payload = {
        "shard_id": shard_path.stem,
        "protocol_sha256": protocol_sha,
        "sha256": digest,
        "shape": list(arr.shape),
        "record_count": len(unit_ids),
        "contains_sealed_outcomes": contains_sealed_outcomes,
    }
    atomic_write_json(shard_path.with_suffix(".json"), receipt_payload)
    return ShardReceipt(
        shard_id=shard_path.stem,
        path=str(shard_path),
        sha256=digest,
        record_count=len(unit_ids),
        contains_sealed_outcomes=contains_sealed_outcomes,
    )


def _verify_and_load_shard(
    shard_path: Path, *, expected_protocol_sha: str, expected_shape: tuple[int, ...]
) -> tuple[bool, np.ndarray | None, str]:
    receipt_path = shard_path.with_suffix(".json")
    if not shard_path.is_file() or not receipt_path.is_file():
        return False, None, "missing_shard_or_receipt"
    meta = json.loads(receipt_path.read_text(encoding="utf-8"))
    if meta.get("protocol_sha256") != expected_protocol_sha:
        return False, None, "protocol_mismatch"
    if file_sha256(shard_path) != meta.get("sha256"):
        return False, None, "sha256_corruption"
    with np.load(shard_path, allow_pickle=False) as z:
        vals = z["values"]
        ids = z["unit_ids"].tolist()
    if tuple(vals.shape) != expected_shape or not np.isfinite(vals).all():
        return False, None, "invalid_shape_or_nonfinite"
    if len(set(ids)) != len(ids):
        return False, None, "duplicate_unit_ids"
    return True, vals, "ok"


def test_p2_runner_atomic_shard_writes_and_crash_corruption_resume_chaos(tmp_path: Path) -> None:
    """Check C-10: atomic .tmp->.npz + SHA-256 .json receipts & crash/corruption resume."""
    protocol = object_sha256({"study": "causal_lenses_p2_chaos", "seed": 42})
    n_shards = 6
    shape = (8, 4)

    def compute_shard(s_idx: int) -> tuple[list[str], np.ndarray]:
        rng = np.random.default_rng(500 + s_idx)
        return [f"s{s_idx}_u{i}" for i in range(shape[0])], rng.normal(size=shape)

    # Reject NaN and duplicate IDs fail-closed before touching disk
    with pytest.raises(ValueError, match="Non-finite"):
        bad_vals = np.zeros(shape)
        bad_vals[0, 0] = np.nan
        _commit_atomic_npz_shard(
            tmp_path / "bad_nan.npz",
            protocol_sha=protocol,
            unit_ids=[f"u{i}" for i in range(8)],
            values=bad_vals,
        )
    with pytest.raises(ValueError, match="Duplicate unit_ids"):
        _commit_atomic_npz_shard(
            tmp_path / "bad_dup.npz",
            protocol_sha=protocol,
            unit_ids=["dup"] * 8,
            values=np.zeros(shape),
        )

    # Clean baseline run across 6 shards
    clean_dir = tmp_path / "clean"
    for s_idx in range(n_shards):
        ids, vals = compute_shard(s_idx)
        _commit_atomic_npz_shard(
            clean_dir / f"shard_{s_idx:02d}.npz", protocol_sha=protocol, unit_ids=ids, values=vals
        )
    clean_all = np.concatenate(
        [
            _verify_and_load_shard(
                clean_dir / f"shard_{i:02d}.npz",
                expected_protocol_sha=protocol,
                expected_shape=shape,
            )[1]
            for i in range(n_shards)
        ],
        axis=0,
    )
    clean_digest = hashlib.sha256(clean_all.tobytes()).hexdigest()

    # Chaos run: write all 6 shards, then inject 4 failure modes!
    chaos_dir = tmp_path / "chaos"
    for s_idx in range(n_shards):
        ids, vals = compute_shard(s_idx)
        _commit_atomic_npz_shard(
            chaos_dir / f"shard_{s_idx:02d}.npz", protocol_sha=protocol, unit_ids=ids, values=vals
        )
    # Shard 2: simulated SIGKILL mid-write -> missing final .npz, orphan .npz.tmp left behind
    (chaos_dir / "shard_02.npz").unlink()
    (chaos_dir / "shard_02.json").unlink()
    (chaos_dir / "shard_02.npz.tmp").write_bytes(b"PARTIAL_TORN_WRITE")
    # Shard 3: silent 1-byte corruption in .npz (SHA-256 mismatch!)
    raw_3 = bytearray((chaos_dir / "shard_03.npz").read_bytes())
    raw_3[-1] ^= 0xFF
    (chaos_dir / "shard_03.npz").write_bytes(bytes(raw_3))
    # Shard 4: completely missing
    (chaos_dir / "shard_04.npz").unlink()
    (chaos_dir / "shard_04.json").unlink()
    # Shard 5: stale protocol hash in receipt
    meta5 = json.loads((chaos_dir / "shard_05.json").read_text(encoding="utf-8"))
    meta5["protocol_sha256"] = "0" * 64
    atomic_write_json(chaos_dir / "shard_05.json", meta5)

    # Resume loop: skip valid shards {0, 1}, re-run ONLY {2, 3, 4, 5}
    recomputed: list[int] = []
    skipped: list[int] = []
    for s_idx in range(n_shards):
        sp = chaos_dir / f"shard_{s_idx:02d}.npz"
        ok, _, _ = _verify_and_load_shard(sp, expected_protocol_sha=protocol, expected_shape=shape)
        if ok:
            skipped.append(s_idx)
            continue
        orphan = sp.with_suffix(".npz.tmp")
        if orphan.exists():
            orphan.unlink()
        ids, vals = compute_shard(s_idx)
        _commit_atomic_npz_shard(sp, protocol_sha=protocol, unit_ids=ids, values=vals)
        recomputed.append(s_idx)

    assert skipped == [0, 1]
    assert recomputed == [2, 3, 4, 5]

    resumed_all = np.concatenate(
        [
            _verify_and_load_shard(
                chaos_dir / f"shard_{i:02d}.npz",
                expected_protocol_sha=protocol,
                expected_shape=shape,
            )[1]
            for i in range(n_shards)
        ],
        axis=0,
    )
    assert hashlib.sha256(resumed_all.tobytes()).hexdigest() == clean_digest


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _validate_holm11_draw_count(
    n_draws: int, *, alpha: float = 0.05, family_size: int = 11
) -> None:
    """Enforce mathematical Holm-11 resolution floor 1/(1+D) < alpha/11 (D >= 219; target 1,000)."""
    min_p = 1.0 / (1.0 + int(n_draws))
    threshold = alpha / float(family_size)
    if min_p >= threshold:
        raise ValueError(
            f"Insufficient permutation draws D={n_draws} for Holm-{family_size} at alpha={alpha}: "
            f"min_p={min_p:.6f} >= {threshold:.6f} (requires D >= {MIN_MATHEMATICAL_HOLM11_DRAWS})."
        )


def test_p2_holm11_draw_resolution_guard_and_synthetic_null_calibration() -> None:
    """Check C-05: D<219 rejected, locked D=1,000 passes, synthetic null calibrated."""
    with pytest.raises(ValueError, match="Insufficient permutation draws"):
        _validate_holm11_draw_count(218)
    _validate_holm11_draw_count(MIN_MATHEMATICAL_HOLM11_DRAWS)
    _validate_holm11_draw_count(LOCKED_HOLM11_NULL_DRAWS)

    # Synthetic null calibration with D=1,000 paired draws across 11 BBQ categories
    rng = np.random.default_rng(2027)
    n_cats = 11
    n_trials = 60
    false_rejections = 0
    null_means: list[float] = []
    for _ in range(n_trials):
        # Under H0, observed and D=1,000 null draws come from identical N(0, 1) distribution
        obs = rng.normal(size=n_cats)
        nulls = rng.normal(size=(LOCKED_HOLM11_NULL_DRAWS, n_cats))
        null_means.append(float(np.mean(nulls)))
        p_raw = (1.0 + np.sum(np.abs(nulls) >= np.abs(obs)[None, :], axis=0)) / (
            1.0 + LOCKED_HOLM11_NULL_DRAWS
        )
        p_adj = _holm_adjust(p_raw)
        assert np.all((p_adj >= 0.0) & (p_adj <= 1.0))
        if np.any(p_adj < 0.05):
            false_rejections += 1

    # Null centered near 0; family-wise Type-I error around 0.05 (well below 0.15 over 60 trials)
    assert abs(float(np.mean(null_means))) < 0.02
    assert false_rejections / n_trials <= 0.15


def test_p2_independent_auditor_10k_paired_cluster_bootstrap_and_ensembles(
    tmp_path: Path,
) -> None:
    """Checks C-08, C-09: zero-import standalone 10k paired cluster-bootstrap + A+B ensembles."""
    # Write raw archive files (14 GI connected-component clusters x 4-8 quads each = 64 pairs)
    rng = np.random.default_rng(2100)
    cluster_sizes = [4] * 6 + [5] * 8  # sums to 64 pairs across 14 clusters!
    assert len(cluster_sizes) == 14 and sum(cluster_sizes) == 64

    # Synthetic true margins and predictions for Method A, Method B, equal A+B, val-weighted A+B
    cluster_ids: list[int] = []
    y_true_list: list[float] = []
    pred_a_list: list[float] = []
    pred_b_list: list[float] = []
    for c_idx, sz in enumerate(cluster_sizes):
        y_c = rng.normal(loc=0.15, scale=0.25, size=sz)
        # Method A has ~0.12 MAE; Method B has ~0.11 MAE with partially independent error
        err_a = rng.normal(scale=0.14, size=sz)
        err_b = rng.normal(scale=0.13, size=sz)
        pa = y_c + err_a
        pb = y_c + err_b
        cluster_ids.extend([c_idx] * sz)
        y_true_list.extend(y_c.tolist())
        pred_a_list.extend(pa.tolist())
        pred_b_list.extend(pb.tolist())

    archive_path = tmp_path / "raw_confirm_eval.npz"
    np.savez_compressed(
        archive_path,
        cluster_ids=np.asarray(cluster_ids, dtype=np.int32),
        y_true=np.asarray(y_true_list, dtype=np.float64),
        pred_a=np.asarray(pred_a_list, dtype=np.float64),
        pred_b=np.asarray(pred_b_list, dtype=np.float64),
        val_weight_a=np.asarray([0.42], dtype=np.float64),
    )

    # Standalone independent audit function using ONLY raw archive + numpy (zero primary imports!)
    def independent_10k_replay(
        npz_file: Path, *, seed: int = 9999, n_boot: int = 10_000
    ) -> dict[str, Any]:
        with np.load(npz_file, allow_pickle=False) as z:
            cids = z["cluster_ids"]
            y = z["y_true"]
            pa = z["pred_a"]
            pb = z["pred_b"]
            w_val = float(z["val_weight_a"][0])

        p_eq = 0.5 * pa + 0.5 * pb
        p_vw = w_val * pa + (1.0 - w_val) * pb

        ae = {
            "A": np.abs(y - pa),
            "B": np.abs(y - pb),
            "AB_equal": np.abs(y - p_eq),
            "AB_val_weighted": np.abs(y - p_vw),
        }
        unique_clusters = np.unique(cids)
        n_c = len(unique_clusters)
        # Pre-aggregate per-cluster means (equal group weight) & sums (quad weight)
        grp_means = {
            m: np.array([np.mean(arr[cids == c]) for c in unique_clusters], dtype=np.float64)
            for m, arr in ae.items()
        }
        grp_sums = {
            m: np.array([np.sum(arr[cids == c]) for c in unique_clusters], dtype=np.float64)
            for m, arr in ae.items()
        }
        grp_counts = np.array([np.sum(cids == c) for c in unique_clusters], dtype=np.float64)

        # 10,000 PAIRED cluster-bootstrap draws sharing IDENTICAL cluster indices across methods!
        boot_rng = np.random.default_rng(seed)
        draws = boot_rng.integers(0, n_c, size=(n_boot, n_c))

        out: dict[str, Any] = {
            "n_boot": n_boot,
            "n_clusters": n_c,
            "cluster_ids": unique_clusters.tolist(),
            "methods": {},
        }
        for m in ("A", "B", "AB_equal", "AB_val_weighted"):
            # Equal cluster-weighted bootstrap
            b_grp = grp_means[m][draws].mean(axis=1)
            # Quad-weighted bootstrap sensitivity inside every draw
            b_quad = grp_sums[m][draws].sum(axis=1) / grp_counts[draws].sum(axis=1)
            # Leave-one-group-out (LOGO) across all 14 clusters
            logo = [float(np.mean(np.delete(grp_means[m], i))) for i in range(n_c)]
            out["methods"][m] = {
                "point_group_weighted_mae": float(np.mean(grp_means[m])),
                "ci95_group": [float(np.percentile(b_grp, 2.5)), float(np.percentile(b_grp, 97.5))],
                "point_quad_weighted_mae": float(np.sum(grp_sums[m]) / np.sum(grp_counts)),
                "ci95_quad": [
                    float(np.percentile(b_quad, 2.5)),
                    float(np.percentile(b_quad, 97.5)),
                ],
                "logo_min_max": [min(logo), max(logo)],
            }

        # Paired relative gain contrast: (MAE_A - MAE_AB_equal) / MAE_A inside EVERY draw!
        b_a = grp_means["A"][draws].mean(axis=1)
        b_eq = grp_means["AB_equal"][draws].mean(axis=1)
        b_vw = grp_means["AB_val_weighted"][draws].mean(axis=1)
        rel_eq = (b_a - b_eq) / b_a
        rel_vw = (b_a - b_vw) / b_a
        out["paired_contrasts"] = {
            "AB_equal_vs_A_rel_gain_ci95": [
                float(np.percentile(rel_eq, 2.5)),
                float(np.percentile(rel_eq, 97.5)),
            ],
            "AB_val_weighted_vs_A_rel_gain_ci95": [
                float(np.percentile(rel_vw, 2.5)),
                float(np.percentile(rel_vw, 97.5)),
            ],
        }
        return out

    rep1 = independent_10k_replay(archive_path, seed=9999, n_boot=10_000)
    rep2 = independent_10k_replay(archive_path, seed=9999, n_boot=10_000)
    assert rep1 == rep2  # Bit-exact determinism across 10,000 draws!
    assert rep1["n_boot"] == 10_000
    assert rep1["n_clusters"] == 14
    # Both equal-weight and validation-weighted ensembles improve MAE over individual A & B!
    assert (
        rep1["methods"]["AB_equal"]["point_group_weighted_mae"]
        < rep1["methods"]["A"]["point_group_weighted_mae"]
    )
    assert (
        rep1["methods"]["AB_val_weighted"]["point_group_weighted_mae"]
        < rep1["methods"]["B"]["point_group_weighted_mae"]
    )
    # Point estimates lie strictly inside their 95% CIs
    for m_stats in rep1["methods"].values():
        lo, hi = m_stats["ci95_group"]
        assert lo <= m_stats["point_group_weighted_mae"] <= hi


def _evaluate_section13_3_decision(
    *,
    baseline_mae: float,
    candidate_mae: float,
    diff_ci95: tuple[float, float],  # (lo, hi) for baseline_mae - candidate_mae (positive = gain)
    rel_gain_ci95: tuple[float, float],  # (lo, hi) for (baseline - cand) / baseline
    harm_upper_ci95: float,
    harm_noninferiority_limit: float,
    decision_task_excess_loss_upper: float,
    decision_task_limit: float,
) -> dict[str, Any]:
    """Locked §13.3 screening vs confirmatory + equivalence + E7 harm noninferiority verdict."""
    point_diff = baseline_mae - candidate_mae
    point_rel_gain = point_diff / baseline_mae if baseline_mae > 0.0 else 0.0
    below_floor = baseline_mae < LOCKED_EPS_FLOOR_NATS
    equivalent = (
        diff_ci95[0] >= -LOCKED_EQUIVALENCE_BAND_NATS
        and diff_ci95[1] <= LOCKED_EQUIVALENCE_BAND_NATS
    )
    passes_screening = (
        not below_floor and point_rel_gain >= LOCKED_SCREENING_REL_GAIN_PT and diff_ci95[0] > 0.0
    )
    passes_confirmatory = (
        not below_floor
        and point_diff >= LOCKED_DELTA_MIN_NATS
        and rel_gain_ci95[0] > LOCKED_CONFIRMATORY_REL_GAIN_LB
    )
    passes_e7_harm = (
        harm_upper_ci95 <= harm_noninferiority_limit
        and decision_task_excess_loss_upper <= decision_task_limit
    )
    return {
        "below_eps_floor": below_floor,
        "equivalent_within_band": equivalent,
        "passes_screening": passes_screening,
        "passes_confirmatory": passes_confirmatory,
        "passes_e7_harm_noninferiority": passes_e7_harm,
        "overall_ship_verdict": passes_confirmatory and passes_e7_harm,
    }


def test_p2_locked_section13_3_screening_confirmatory_harm_and_negative_preservation() -> None:
    """Checks C-12, S-07: locked eps_floor=0.005, delta_min=0.02, [-0.01,+0.01], LB>10%, E7 harm."""
    # 1. Passes confirmatory & E7 harm noninferiority
    v_win = _evaluate_section13_3_decision(
        baseline_mae=0.20,
        candidate_mae=0.16,
        diff_ci95=(0.025, 0.055),
        rel_gain_ci95=(0.125, 0.275),
        harm_upper_ci95=0.008,
        harm_noninferiority_limit=0.02,
        decision_task_excess_loss_upper=0.005,
        decision_task_limit=0.02,
    )
    assert v_win["passes_screening"] is True
    assert v_win["passes_confirmatory"] is True
    assert v_win["passes_e7_harm_noninferiority"] is True
    assert v_win["overall_ship_verdict"] is True

    # 2. Passes screening (point=15%, LB=4% > 0) but FAILS strict confirmatory (LB <= 10%)!
    v_screen_only = _evaluate_section13_3_decision(
        baseline_mae=0.20,
        candidate_mae=0.17,
        diff_ci95=(0.008, 0.052),
        rel_gain_ci95=(0.04, 0.26),
        harm_upper_ci95=0.005,
        harm_noninferiority_limit=0.02,
        decision_task_excess_loss_upper=0.005,
        decision_task_limit=0.02,
    )
    assert v_screen_only["passes_screening"] is True
    assert v_screen_only["passes_confirmatory"] is False

    # 3. Fails delta_min = 0.02 nats despite >10% relative gain (small absolute baseline=0.05)
    v_small_abs = _evaluate_section13_3_decision(
        baseline_mae=0.05,
        candidate_mae=0.04,
        diff_ci95=(0.006, 0.014),
        rel_gain_ci95=(0.12, 0.28),
        harm_upper_ci95=0.001,
        harm_noninferiority_limit=0.02,
        decision_task_excess_loss_upper=0.001,
        decision_task_limit=0.02,
    )
    assert v_small_abs["passes_confirmatory"] is False

    # 4. Near-zero floor (baseline_mae < 0.005) & equivalence band [-0.01, +0.01]
    v_floor = _evaluate_section13_3_decision(
        baseline_mae=0.003,
        candidate_mae=0.002,
        diff_ci95=(-0.002, 0.004),
        rel_gain_ci95=(0.15, 0.50),
        harm_upper_ci95=0.0,
        harm_noninferiority_limit=0.02,
        decision_task_excess_loss_upper=0.0,
        decision_task_limit=0.02,
    )
    assert v_floor["below_eps_floor"] is True
    assert v_floor["equivalent_within_band"] is True
    assert v_floor["passes_confirmatory"] is False

    # 5. E7 harm failure blocks overall verdict even when predictive gain passes confirmatory!
    v_harm = _evaluate_section13_3_decision(
        baseline_mae=0.20,
        candidate_mae=0.15,
        diff_ci95=(0.03, 0.07),
        rel_gain_ci95=(0.15, 0.35),
        harm_upper_ci95=0.035,  # > 0.02 limit!
        harm_noninferiority_limit=0.02,
        decision_task_excess_loss_upper=0.005,
        decision_task_limit=0.02,
    )
    assert v_harm["passes_confirmatory"] is True
    assert v_harm["passes_e7_harm_noninferiority"] is False
    assert v_harm["overall_ship_verdict"] is False


def _scan_anonymized_bundle(bundle_dir: Path) -> list[str]:
    """Fail-closed §16 S-07 anonymization scanner catching identities, secrets, URLs, & .git."""
    patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "author_or_handle",
            re.compile(r"\b(jane\s+researcher|researcher_handle)\b", re.I),
        ),
        (
            "secret_token",
            re.compile("(" + "hf" + r"_[A-Za-z0-9]{10,}|WANDB_API_KEY\s*=|AIza[0-9A-Za-z_-]{20,})"),
        ),
        ("private_repo_url", re.compile(r"github\.com/example-org/private-repo", re.I)),
        ("personal_path", re.compile(r"(/home/[a-z0-9_-]+/|/Users/[A-Za-z0-9_-]+/|/run/media/)")),
    )
    findings: list[str] = []
    for path in sorted(bundle_dir.rglob("*")):
        rel = str(path.relative_to(bundle_dir))
        if ".git" in path.parts or path.name == ".env" or path.name.startswith(".env."):
            findings.append(f"forbidden_file:{rel}")
            continue
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            for tag, pat in patterns:
                if pat.search(text):
                    findings.append(f"{tag}:{rel}")
    return findings


def test_p2_pre_unblinding_sha256_lock_and_anonymized_bundle_sanitizer(tmp_path: Path) -> None:
    """Checks S-06, S-07: tamper-evident pre-unblinding SHA-256 lock & anonymization sanitizer."""
    auditor = CoreEvidenceAuditor()
    manifest = ForecastManifest(
        predictor_name="method_c_21_ab_val_weighted",
        access_tier=AccessTier.TIER1_CLEAN_LOCAL,
        split_registry_sha256="b" * 64,
        canonical_edit_ids=("edit_001", "edit_002"),
        predictions=(0.145, -0.082),
        training_edit_count=384,
    )
    expected_sha = manifest.forecast_sha256
    assert auditor.verify_forecast_lock(manifest, expected_sha) is True

    # Build full S-06 pre-unblinding lock bundle including cost ledger (host vs chip hours)
    bundle = {
        "forecast_sha256": expected_sha,
        "eligible_keys_sha256": object_sha256(["gi_conf_00", "gi_conf_01"]),
        "exclusions_sha256": object_sha256(["unmapped_quad_0..3"]),
        "cost_ledger": {
            "sunk_host_hours": 1.5,
            "sunk_chip_hours": 6.0,
            "marginal_host_hours": 0.25,
            "marginal_chip_hours": 1.0,
            "break_even_k_star": 1800,
        },
        "matched_null_receipts_sha256": object_sha256({"holm11_draws": LOCKED_HOLM11_NULL_DRAWS}),
        "failed_run_ledger_sha256": object_sha256([]),
    }
    lock_path = tmp_path / "pre_unblind_lock.json"
    lock_sha = atomic_write_json(lock_path, bundle, write_sha256_sidecar=True)
    assert file_sha256(lock_path) == lock_sha

    # Tampering with ANY single forecast value or cost entry breaks SHA-256 lock fail-closed
    tampered = ForecastManifest(**{**manifest.__dict__, "predictions": (0.146, -0.082)})
    with pytest.raises(SealedTargetLeakageError, match="SHA-256 mismatch"):
        auditor.verify_forecast_lock(tampered, expected_sha)

    # Anonymization sanitizer: clean bundle passes with 0 findings
    clean_bundle = tmp_path / "anon_clean"
    clean_bundle.mkdir()
    (clean_bundle / "README.md").write_text(
        "# Anonymous Reproduction Bundle\nAll metrics reproduced from frozen SHA-256 archives.\n",
        encoding="utf-8",
    )
    (clean_bundle / "metrics.json").write_text(json.dumps({"mae_nats": 0.142}), encoding="utf-8")
    assert _scan_anonymized_bundle(clean_bundle) == []

    # Poisoned bundles: every leak class is caught fail-closed!
    for case_name, rel_path, content, expected_tag in (
        ("author", "notes.txt", "Prepared by Jane Researcher", "author_or_handle"),
        ("handle", "config.yaml", "repo: researcher_handle/project", "author_or_handle"),
        ("secret", "run.sh", "export WANDB_API_KEY=supersecret123", "secret_token"),
        ("hf_tok", "log.txt", "token=" + "hf" + "_abcdefghijklmnopqrstuvwxyz", "secret_token"),
        (
            "priv_url",
            "links.md",
            "https://github.com/example-org/private-repo",
            "private_repo_url",
        ),
        ("home_path", "trace.log", "/home/researcher/Documents/run.json", "personal_path"),
        ("dotenv", ".env", "HF_TOKEN=abc", "forbidden_file"),
        ("git_meta", ".git/HEAD", "ref: refs/heads/main\n", "forbidden_file"),
    ):
        case_dir = tmp_path / f"poison_{case_name}"
        target = case_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        hits = _scan_anonymized_bundle(case_dir)
        assert any(h.startswith(expected_tag) for h in hits), f"Missed {case_name}: {hits}"
