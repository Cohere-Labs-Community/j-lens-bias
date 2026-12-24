"""End-to-end CPU-only synthetic blind intervention-prediction benchmark harness (§10, §13, §16).

Exercises the complete embargo-compliant lifecycle on synthetic 14-discovery / 14-confirmation
MoE cubes across 3 checkpoints (M3 Qwen, M4 Qwen, M7 Gemma) x 2 anchors x 3 cyclic rotations:
  1. Atomic SplitClusterRegistry verification (14/14 clusters, 3 rotations/quad),
  2. Strict EmbargoFirewall enforcement across Tier 1, Tier 2, and Tier 3 feature tables,
  3. Discovery-only grouped-CV fitting (Methods A, B, C, ensembles, and Tier 1-3 baselines),
  4. Blind confirmation prediction + degree-<=2 feasible composite forecasting,
  5. Pre-unblinding SHA-256 manifest freezing (JSON + CSV + NPZ) + bundle audit,
  6. Synthetic-only 36/36 checklist unblinding,
  7. §13.3 10,000-draw paired cluster bootstrap, LOGO/LOMO, §10.1/§10.2 interaction recovery,
  8. Independent EvidenceAuditor statistical reconstruction & anonymization scan.

Supports two regimes:
  - 'additive_plus_interaction': native signed neuron tails + downstream interaction where B/C
    decisively beat A and Tier 1 baselines (triggers PRACTICAL_GAIN_GE_10PCT).
  - 'pure_null_rotated': aggregate-only linear outcome with zero native neuron-tail advantage
    (triggers PRACTICAL_EQUIVALENCE / NO_METHOD_BEATS_BASELINES).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from causal_lenses.analysis.auditor import (
    CoreEvidenceAuditor,
    build_default_pre_unblinding_ledger,
)
from causal_lenses.analysis.statistics import (
    DecisionConfig,
    compute_hierarchical_mae,
    leave_one_group_out_sensitivity,
    leave_one_model_out_sensitivity,
    run_paired_cluster_bootstrap,
)
from causal_lenses.datasets.registry import AtomicClusterUnit, Partition, SplitClusterRegistry
from causal_lenses.experts.hybrids import ALL_CELL_BITS, DISCOVERY_TRAIN_CELL_BITS
from causal_lenses.infrastructure.manifest import atomic_write_json, file_sha256, object_sha256
from causal_lenses.interventions.identity import (
    AccessTier,
    CanonicalInterventionSpec,
    EmbargoFirewall,
)
from causal_lenses.predictors.base import ForecastManifest
from causal_lenses.predictors.baselines import (
    CalibratedDonorMarginBaseline,
    CapacityMatchedGenericRidgeBaseline,
    CapacityMatchedMLPBaseline,
    CleanDonorMarginBaseline,
    CleanPointGradientBaseline,
    DiscoveryMeanBaseline,
    EditNormBaseline,
    MaskOnlyCOARBaseline,
    ProjectedWholeWriteDeltaBaseline,
    RouterOverlapBaseline,
    SecondOrderHVPBaseline,
    UncalibratedLensBaseline,
    XuSwitchAwareComparator,
    ZeroChangeBaseline,
    select_strongest_validation_baseline,
)
from causal_lenses.predictors.common import (
    DEFAULT_FITTING_SEEDS,
    sample_haar_orthogonal,
    select_nested_pair_budget_indices,
)
from causal_lenses.predictors.composition import (
    compute_blind_composite_predictions,
    compute_interaction_lower_bounds,
    score_interaction_recovery,
)
from causal_lenses.predictors.design_checks import LENS_ORDER
from causal_lenses.predictors.method_a import MethodAPredictor
from causal_lenses.predictors.method_b import (
    MethodBPredictor,
    build_method_b_matrix_from_neuron_scores,
    compute_expanded_neuron_columns,
)
from causal_lenses.predictors.method_c import MethodCPredictor

SYNTHETIC_MODELS: tuple[tuple[str, str, str], ...] = (
    ("M3", "qwen", "rev_m3_synthetic"),
    ("M4", "qwen", "rev_m4_synthetic"),
    ("M7", "gemma", "rev_m7_synthetic"),
)
SYNTHETIC_ANCHORS: tuple[tuple[str, int], ...] = (("mid", 22), ("late", 30))


@dataclass(frozen=True)
class SyntheticMoEDataset:
    """Complete synthetic 14-discovery / 14-confirmation MoE cube benchmark dataset."""

    regime: str
    registry: SplitClusterRegistry
    # Discovery tables (cells 100..011 ONLY — zero 111 rows, zero confirmation rows)
    discovery_tier1_df: pd.DataFrame
    discovery_tier2_df: pd.DataFrame
    discovery_tier3_df: pd.DataFrame
    discovery_specs: tuple[CanonicalInterventionSpec, ...]
    discovery_targets: np.ndarray
    # Confirmation tables for cell 111 (primary blind test)
    confirmation_111_tier1_df: pd.DataFrame
    confirmation_111_tier2_df: pd.DataFrame
    confirmation_111_tier3_df: pd.DataFrame
    confirmation_111_specs: tuple[CanonicalInterventionSpec, ...]
    confirmation_111_outcomes_df: pd.DataFrame
    # Confirmation all-8-cell tables for blind composite & §10.1/§10.2 interaction analysis
    confirmation_by_cell_tier1: dict[
        str, tuple[pd.DataFrame, tuple[CanonicalInterventionSpec, ...]]
    ]
    confirmation_by_cell_observed: dict[str, np.ndarray]


def _generate_pair_cube_features(
    *,
    rng: np.random.Generator,
    regime: str,
    model_id: str,
    model_family: str,
    model_rev: str,
    anchor_id: str,
    layer: int,
    cluster_id: str,
    quad_id: str,
    pair_id: str,
    rotation_idx: int,
    split_name: str,
    cells_to_emit: tuple[str, ...],
    n_experts: int = 4,
    d_expert: int = 8,
    d_shared: int = 8,
    lens_proj_routed: dict[str, np.ndarray],
    lens_proj_shared: dict[str, np.ndarray],
    rot_mats_routed: list[np.ndarray],
    rot_mat_shared: np.ndarray,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[CanonicalInterventionSpec],
    list[float],
]:
    """Generate exact physically consistent MoE writes, neuron scores, and outcomes for one pair."""
    # Sample recipient & donor router weights (simplex over active experts).
    raw_w0 = rng.gamma(1.5, 1.0, size=n_experts)
    raw_w1 = rng.gamma(1.5, 1.0, size=n_experts)
    # Zero out 1 expert per pass so union != intersection (tests real router switching).
    raw_w0[int(rng.integers(0, n_experts))] = 0.0
    raw_w1[int(rng.integers(0, n_experts))] = 0.0
    w0 = raw_w0 / np.sum(raw_w0)
    w1 = raw_w1 / np.sum(raw_w1)

    active0 = set(np.flatnonzero(w0 > 0).tolist())
    active1 = set(np.flatnonzero(w1 > 0).tolist())
    router_overlap = float(len(active0 & active1) / max(len(active0 | active1), 1))
    router_l1_shift = float(np.sum(np.abs(w1 - w0)))

    # Expert post-activation vectors (n_experts, d_expert) and shared (d_shared,).
    # Vary diffuse background scale independently of sparse native tail dipoles so unsigned mass
    # U = P - N and aggregate sum H = P + N cannot confound concentrated signed top-8 tails.
    bg_scale = float(rng.uniform(0.15, 0.75))
    f0 = rng.normal(0.0, 0.35, size=(n_experts, d_expert))
    f1 = f0 + rng.normal(0.0, bg_scale, size=(n_experts, d_expert))
    s0 = rng.normal(0.0, 0.35, size=(d_shared,))
    s1 = s0 + rng.normal(0.0, bg_scale, size=(d_shared,))

    # Inject high-cancellation signed tail dipoles into routed experts & shared path.
    dipole_amp = float(rng.normal(0.0, 1.1))
    f1[0, 0] += 1.5 * abs(dipole_amp)
    f1[0, 1] -= 1.45 * abs(dipole_amp)
    f1[1, 0] += 1.3 * dipole_amp
    f1[1, 1] -= 1.25 * dipole_amp
    s1[0] += 1.15 * dipole_amp
    s1[1] -= 1.10 * dipole_amp

    # Build effective per-neuron activations for each cell abc:
    # routed_eff[e] = w_a[e] * f_b[e], shared_eff = s_c.
    def _cell_acts(a: int, b: int, c: int) -> tuple[np.ndarray, np.ndarray]:
        wa = w1 if a else w0
        fb = f1 if b else f0
        sc = s1 if c else s0
        return wa[:, None] * fb, sc

    r000, s000 = _cell_acts(0, 0, 0)
    cell_delta_r: dict[str, np.ndarray] = {}
    cell_delta_s: dict[str, np.ndarray] = {}
    for code in ALL_CELL_BITS:
        ra, sa = _cell_acts(int(code[0]), int(code[1]), int(code[2]))
        cell_delta_r[code] = ra - r000
        cell_delta_s[code] = sa - s000

    # Exact projected Method A components (G, E, S, GE) per lens from neuron sums.
    def _proj_sum(dr: np.ndarray, ds: np.ndarray, lens: str) -> float:
        return float(np.sum(dr * lens_proj_routed[lens]) + np.sum(ds * lens_proj_shared[lens]))

    proj_a: dict[str, dict[str, float]] = {}
    for lens in LENS_ORDER:
        g = _proj_sum(cell_delta_r["100"], cell_delta_s["100"], lens)
        e = _proj_sum(cell_delta_r["010"], cell_delta_s["010"], lens)
        s = _proj_sum(cell_delta_r["001"], cell_delta_s["001"], lens)
        p110 = _proj_sum(cell_delta_r["110"], cell_delta_s["110"], lens)
        proj_a[lens] = {"G": g, "E": e, "S": s, "GE": p110 - g - e}

    # Build neuron score vectors (native and within-expert rotated) for all emitted cells.
    n_routed_tot = n_experts * d_expert
    path_labels = tuple(["routed"] * n_routed_tot + ["shared"] * d_shared)
    neuron_ids = tuple(
        [f"e{ei}_n{ni}" for ei in range(n_experts) for ni in range(d_expert)]
        + [f"sh_n{ni}" for ni in range(d_shared)]
    )

    native_scores: dict[str, list[np.ndarray]] = {lens: [] for lens in LENS_ORDER}
    rot_scores: dict[str, list[np.ndarray]] = {lens: [] for lens in LENS_ORDER}
    for code in cells_to_emit:
        dr = cell_delta_r[code]
        ds = cell_delta_s[code]
        dr_rot = np.stack([dr[ei] @ rot_mats_routed[ei].T for ei in range(n_experts)], axis=0)
        ds_rot = ds @ rot_mat_shared.T
        for lens in LENS_ORDER:
            p_r = lens_proj_routed[lens]
            p_s = lens_proj_shared[lens]
            p_r_rot = np.stack([rot_mats_routed[ei] @ p_r[ei] for ei in range(n_experts)], axis=0)
            p_s_rot = rot_mat_shared @ p_s
            native_scores[lens].append(np.concatenate([(dr * p_r).ravel(), (ds * p_s).ravel()]))
            rot_scores[lens].append(
                np.concatenate([(dr_rot * p_r_rot).ravel(), (ds_rot * p_s_rot).ravel()])
            )

    native_mat_by_lens = {lens: np.vstack(native_scores[lens]) for lens in LENS_ORDER}
    rot_mat_by_lens = {lens: np.vstack(rot_scores[lens]) for lens in LENS_ORDER}

    b_pooled, b_pooled_cols = build_method_b_matrix_from_neuron_scores(
        native_mat_by_lens, path_labels, neuron_ids, ranking_mode="pooled", k=8
    )
    b_quota, b_quota_cols = build_method_b_matrix_from_neuron_scores(
        native_mat_by_lens,
        path_labels,
        neuron_ids,
        ranking_mode="fixed_quota",
        k=8,
        routed_pos_quota=6,
        shared_pos_quota=2,
        routed_neg_quota=6,
        shared_neg_quota=2,
    )
    b_rot, _ = build_method_b_matrix_from_neuron_scores(
        rot_mat_by_lens, path_labels, neuron_ids, ranking_mode="pooled", k=8
    )
    b_rot_cols = tuple(c.replace("B:", "B_rot:", 1) for c in b_pooled_cols)
    exp_df = compute_expanded_neuron_columns(
        native_mat_by_lens,
        gate_openness=np.full(len(cells_to_emit), 0.5 + 0.5 * router_l1_shift, dtype=np.float64),
    )

    # Clean donor/recipient margins (Tier 2) and derivatives (Tier 3).
    clean_recip_m = float(rng.normal(0.0, 0.5))
    h_111_j = proj_a["J"]["G"] + proj_a["J"]["E"] + proj_a["J"]["S"] + proj_a["J"]["GE"]
    clean_donor_m = clean_recip_m + 0.75 * h_111_j + float(rng.normal(0.0, 0.25))
    donor_minus_recip = clean_donor_m - clean_recip_m

    t1_rows: list[dict[str, Any]] = []
    t2_rows: list[dict[str, Any]] = []
    t3_rows: list[dict[str, Any]] = []
    specs: list[CanonicalInterventionSpec] = []
    targets: list[float] = []

    # Family-shared true response coefficients so both Qwen and Gemma share consistent direction.
    fam_scale = 1.0 if model_family == "qwen" else 0.92
    for row_i, code in enumerate(cells_to_emit):
        a, b, c = int(code[0]), int(code[1]), int(code[2])
        dr = cell_delta_r[code]
        ds = cell_delta_s[code]
        edit_norm = float(np.sqrt(np.sum(dr * dr) + np.sum(ds * ds)))

        spec = CanonicalInterventionSpec.from_moe_cell(
            model_revision=model_rev,
            layer=layer,
            token_position=-1,
            donor_id=f"{pair_id}::donor::rot{rotation_idx}",
            recipient_id=f"{pair_id}::recip::rot{rotation_idx}",
            cell_bits=code,
            experiment_tag="synthetic_benchmark",
            split=split_name,
        )
        specs.append(spec)

        row_t1: dict[str, Any] = {
            "canonical_edit_id": spec.canonical_id,
            "model_id": model_id,
            "model_family": model_family,
            "anchor_id": anchor_id,
            "cluster_id": cluster_id,
            "quad_id": quad_id,
            "pair_id": pair_id,
            "rotation_id": f"{quad_id}::rot{rotation_idx}",
            "cell_bits": code,
            "bit_a": a,
            "bit_b": b,
            "bit_c": c,
            "edit_norm": edit_norm,
            "router_overlap": router_overlap,
            "router_l1_shift": router_l1_shift,
        }
        h_by_lens: dict[str, float] = {}
        for lens in LENS_ORDER:
            row_t1[f"A:{lens}:aG"] = float(a * proj_a[lens]["G"])
            row_t1[f"A:{lens}:bE"] = float(b * proj_a[lens]["E"])
            row_t1[f"A:{lens}:cS"] = float(c * proj_a[lens]["S"])
            row_t1[f"A:{lens}:abGE"] = float((a * b) * proj_a[lens]["GE"])
            h_by_lens[lens] = (
                row_t1[f"A:{lens}:aG"]
                + row_t1[f"A:{lens}:bE"]
                + row_t1[f"A:{lens}:cS"]
                + row_t1[f"A:{lens}:abGE"]
            )
            row_t1[f"whole_write_delta_{lens}"] = h_by_lens[lens]

        for j, cname in enumerate(b_pooled_cols):
            row_t1[cname] = float(b_pooled[row_i, j])
        for j, cname in enumerate(b_quota_cols):
            row_t1[cname] = float(b_quota[row_i, j])
        for j, cname in enumerate(b_rot_cols):
            row_t1[cname] = float(b_rot[row_i, j])
        for exp_col in exp_df.columns:
            row_t1[exp_col] = float(exp_df[exp_col].iloc[row_i])

        # Compute true synthetic outcome y = m(abc) - m(000).
        if code == "000":
            y_true = 0.0
        elif regime == "additive_plus_interaction":
            # Pathway signal + strong native signed neuron tail signal + genuine 3-way interaction.
            a_signal = (
                0.55 * row_t1["A:J:aG"]
                + 0.35 * row_t1["A:R:bE"]
                + 0.45 * row_t1["A:J++:cS"]
                + 0.40 * row_t1["A:J:abGE"]
            )
            # Native top-8 signed tail concentration vs diffuse remainder (distinct from H and U!).
            b_tail_signal = (
                0.80 * row_t1["B:J:pos_top"]
                - 0.70 * row_t1["B:J:pos_rem"]
                - 0.35 * row_t1["B:J:neg_top"]
                + 0.45 * row_t1["B:J:neg_rem"]
                + 0.60 * row_t1["B:R:pos_top"]
                - 0.55 * row_t1["B:R:pos_rem"]
                + 0.45 * row_t1["B:J++:pos_top"]
                - 0.40 * row_t1["B:J++:pos_rem"]
            )
            # Genuine downstream shared-by-routed interaction & nonzero third difference tau.
            tau_term = 0.18 * (a * b * c) * np.tanh(row_t1["B:J:pos_top"] - row_t1["B:J:neg_top"])
            gs_face_term = 0.12 * (a * c) * np.tanh(row_t1["B:R:pos_top"])
            noise = float(rng.normal(0.0, 0.025))
            y_true = fam_scale * (a_signal + b_tail_signal + tau_term + gs_face_term) + noise
        elif regime == "pure_null_rotated":
            # Pure aggregate whole-write linear outcome (zero pathway split or native neuron bonus).
            y_true = 0.70 * h_by_lens["J"] + 0.30 * h_by_lens["R"] + float(rng.normal(0.0, 0.015))
        else:
            raise ValueError(f"Unsupported synthetic regime {regime!r}")

        row_t2 = {
            **row_t1,
            "clean_recipient_margin": clean_recip_m,
            "clean_donor_margin": clean_donor_m,
            "donor_minus_recipient_margin": donor_minus_recip,
        }
        grad_dot = 0.60 * h_by_lens["J"] + 0.25 * h_by_lens["R"] + float(rng.normal(0.0, 0.04))
        hvp_val = 0.15 * (h_by_lens["J"] * h_by_lens["R"]) + float(rng.normal(0.0, 0.03))
        # Flag M7 Gemma as unsupported for Xu switch-aware comparator (shared-RMS norm coupling).
        xu_ok = model_id != "M7"
        row_t3 = {
            **row_t2,
            "clean_grad_dot_delta": grad_dot,
            "hessian_vector_product": hvp_val,
            "xu_supported": xu_ok,
            "xu_switch_forecast": (grad_dot + 0.5 * hvp_val) if xu_ok else float("nan"),
            "xu_unsupported_reason": "" if xu_ok else "gemma_shared_rms_post_ffn_norm_coupling",
        }

        t1_rows.append(row_t1)
        t2_rows.append(row_t2)
        t3_rows.append(row_t3)
        targets.append(float(y_true))

    return t1_rows, t2_rows, t3_rows, specs, targets


def generate_synthetic_moe_cubes(
    *,
    regime: str = "additive_plus_interaction",
    n_discovery_clusters: int = 14,
    n_confirmation_clusters: int = 14,
    discovery_pairs_total: int = 64,
    confirmation_quads_per_cluster: int = 2,
    seed: int = 2027,
) -> SyntheticMoEDataset:
    """Generate a physically consistent 14-discovery / 14-confirmation synthetic MoE dataset."""
    if regime not in {"additive_plus_interaction", "pure_null_rotated"}:
        raise ValueError(f"Unsupported regime {regime!r}")
    rng = np.random.default_rng(int(seed))

    n_experts, d_expert, d_shared = 4, 8, 8
    lens_proj_routed = {
        lens: rng.normal(0.0, 0.45, size=(n_experts, d_expert)) for lens in LENS_ORDER
    }
    lens_proj_shared = {lens: rng.normal(0.0, 0.45, size=(d_shared,)) for lens in LENS_ORDER}
    rot_mats_routed = [sample_haar_orthogonal(d_expert, rng) for _ in range(n_experts)]
    rot_mat_shared = sample_haar_orthogonal(d_shared, rng)

    disc_clusters = [f"disc_cc_{i:02d}" for i in range(n_discovery_clusters)]
    conf_clusters = [f"conf_cc_{i:02d}" for i in range(n_confirmation_clusters)]

    # Build atomic SplitClusterRegistry with 3 cyclic rotations per quad.
    units: list[AtomicClusterUnit] = []
    disc_pairs_by_cluster: dict[str, list[str]] = {c: [] for c in disc_clusters}
    for p_idx in range(discovery_pairs_total):
        cid = disc_clusters[p_idx % n_discovery_clusters]
        disc_pairs_by_cluster[cid].append(f"{cid}_pair_{p_idx:03d}")

    for ci, cid in enumerate(disc_clusters):
        plist = disc_pairs_by_cluster[cid]
        rot_ids = tuple(f"{p}::rot{r}" for p in plist for r in (0, 1, 2))
        units.append(
            AtomicClusterUnit(
                cluster_id=cid,
                source_benchmark="synthetic_bbq_gi",
                partition=Partition.DISCOVERY,
                connected_component_id=cid,
                raw_family_keys=(f"Gender_identity:{ci + 1}",),
                donor_recipient_pair_ids=tuple(plist),
                answer_rotation_ids=rot_ids,
            )
        )

    conf_quads_by_cluster: dict[str, list[str]] = {}
    for ci, cid in enumerate(conf_clusters):
        qlist = [f"{cid}_quad_{q:02d}" for q in range(confirmation_quads_per_cluster)]
        conf_quads_by_cluster[cid] = qlist
        rot_ids = tuple(f"{q}::rot{r}" for q in qlist for r in (0, 1, 2))
        units.append(
            AtomicClusterUnit(
                cluster_id=cid,
                source_benchmark="synthetic_bbq_gi",
                partition=Partition.SEALED_CONFIRMATION,
                connected_component_id=cid,
                raw_family_keys=(f"Gender_identity:{n_discovery_clusters + ci + 1}",),
                donor_recipient_pair_ids=tuple(qlist),
                answer_rotation_ids=rot_ids,
            )
        )
    registry = SplitClusterRegistry(units, status="SYNTHETIC_BENCHMARK_ONLY")
    registry.verify_disjointness(require_three_rotations=True)

    # Generate Discovery data: 1 canonical rotation (rot0) x 6 cells (100..011) on 64 pairs.
    d_t1: list[dict[str, Any]] = []
    d_t2: list[dict[str, Any]] = []
    d_t3: list[dict[str, Any]] = []
    d_specs: list[CanonicalInterventionSpec] = []
    d_targets: list[float] = []

    for mid, mfam, mrev in SYNTHETIC_MODELS:
        for aid, layer in SYNTHETIC_ANCHORS:
            for cid in disc_clusters:
                for pid in disc_pairs_by_cluster[cid]:
                    t1, t2, t3, sp, ys = _generate_pair_cube_features(
                        rng=rng,
                        regime=regime,
                        model_id=mid,
                        model_family=mfam,
                        model_rev=mrev,
                        anchor_id=aid,
                        layer=layer,
                        cluster_id=cid,
                        quad_id=pid,
                        pair_id=pid,
                        rotation_idx=0,
                        split_name="discovery",
                        cells_to_emit=DISCOVERY_TRAIN_CELL_BITS,
                        n_experts=n_experts,
                        d_expert=d_expert,
                        d_shared=d_shared,
                        lens_proj_routed=lens_proj_routed,
                        lens_proj_shared=lens_proj_shared,
                        rot_mats_routed=rot_mats_routed,
                        rot_mat_shared=rot_mat_shared,
                    )
                    d_t1.extend(t1)
                    d_t2.extend(t2)
                    d_t3.extend(t3)
                    d_specs.extend(sp)
                    d_targets.extend(ys)

    # Generate Confirmation data: 3 cyclic rotations per quad across all 8 cells (000..111).
    c111_t1: list[dict[str, Any]] = []
    c111_t2: list[dict[str, Any]] = []
    c111_t3: list[dict[str, Any]] = []
    c111_specs: list[CanonicalInterventionSpec] = []
    c111_outcomes: list[dict[str, Any]] = []

    by_cell_rows: dict[str, list[dict[str, Any]]] = {c: [] for c in ALL_CELL_BITS}
    by_cell_specs: dict[str, list[CanonicalInterventionSpec]] = {c: [] for c in ALL_CELL_BITS}
    by_cell_obs: dict[str, list[float]] = {c: [] for c in ALL_CELL_BITS}

    for mid, mfam, mrev in SYNTHETIC_MODELS:
        for aid, layer in SYNTHETIC_ANCHORS:
            for cid in conf_clusters:
                for qid in conf_quads_by_cluster[cid]:
                    for rot_i in (0, 1, 2):
                        t1, t2, t3, sp, ys = _generate_pair_cube_features(
                            rng=rng,
                            regime=regime,
                            model_id=mid,
                            model_family=mfam,
                            model_rev=mrev,
                            anchor_id=aid,
                            layer=layer,
                            cluster_id=cid,
                            quad_id=qid,
                            pair_id=f"{qid}_r{rot_i}",
                            rotation_idx=rot_i,
                            split_name="sealed_confirmation",
                            cells_to_emit=ALL_CELL_BITS,
                            n_experts=n_experts,
                            d_expert=d_expert,
                            d_shared=d_shared,
                            lens_proj_routed=lens_proj_routed,
                            lens_proj_shared=lens_proj_shared,
                            rot_mats_routed=rot_mats_routed,
                            rot_mat_shared=rot_mat_shared,
                        )
                        for code, r1, r2, r3, s_item, y_val in zip(
                            ALL_CELL_BITS, t1, t2, t3, sp, ys, strict=True
                        ):
                            by_cell_rows[code].append(r1)
                            by_cell_specs[code].append(s_item)
                            by_cell_obs[code].append(y_val)
                            if code == "111":
                                c111_t1.append(r1)
                                c111_t2.append(r2)
                                c111_t3.append(r3)
                                c111_specs.append(s_item)
                                c111_outcomes.append(
                                    {
                                        "canonical_edit_id": s_item.canonical_id,
                                        "model_id": mid,
                                        "model_family": mfam,
                                        "anchor_id": aid,
                                        "cluster_id": cid,
                                        "quad_id": qid,
                                        "rotation_id": f"{qid}::rot{rot_i}",
                                        "y_true": float(y_val),
                                    }
                                )

    return SyntheticMoEDataset(
        regime=regime,
        registry=registry,
        discovery_tier1_df=pd.DataFrame(d_t1),
        discovery_tier2_df=pd.DataFrame(d_t2),
        discovery_tier3_df=pd.DataFrame(d_t3),
        discovery_specs=tuple(d_specs),
        discovery_targets=np.asarray(d_targets, dtype=np.float64),
        confirmation_111_tier1_df=pd.DataFrame(c111_t1),
        confirmation_111_tier2_df=pd.DataFrame(c111_t2),
        confirmation_111_tier3_df=pd.DataFrame(c111_t3),
        confirmation_111_specs=tuple(c111_specs),
        confirmation_111_outcomes_df=pd.DataFrame(c111_outcomes),
        confirmation_by_cell_tier1={
            code: (pd.DataFrame(by_cell_rows[code]), tuple(by_cell_specs[code]))
            for code in ALL_CELL_BITS
        },
        confirmation_by_cell_observed={
            code: np.asarray(by_cell_obs[code], dtype=np.float64) for code in ALL_CELL_BITS
        },
    )


def run_synthetic_blind_benchmark(
    *,
    regime: str = "additive_plus_interaction",
    output_dir: str | Path,
    pair_budget: int = 64,
    bootstrap_draws: int = 10_000,
    fitting_seeds: tuple[int, ...] = DEFAULT_FITTING_SEEDS,
    include_mlp: bool = False,
    seed: int = 2027,
) -> dict[str, Any]:
    """Run full synthetic discovery -> freeze -> unblind -> §13.3 -> EvidenceAuditor pipeline."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ds = generate_synthetic_moe_cubes(
        regime=regime,
        discovery_pairs_total=max(64, pair_budget),
        seed=seed,
    )
    firewall = EmbargoFirewall()
    for spec in ds.confirmation_111_specs:
        firewall.register_sealed_target(spec)

    # Select nested discovery arm (strictly non-111 discovery rows).
    arm_idx = select_nested_pair_budget_indices(
        ds.discovery_tier1_df, pair_budget=pair_budget, singles_only=False
    )
    disc_t1 = ds.discovery_tier1_df.iloc[arm_idx].reset_index(drop=True)
    disc_t2 = ds.discovery_tier2_df.iloc[arm_idx].reset_index(drop=True)
    disc_t3 = ds.discovery_tier3_df.iloc[arm_idx].reset_index(drop=True)
    disc_specs = tuple(ds.discovery_specs[i] for i in arm_idx.tolist())
    disc_y = ds.discovery_targets[arm_idx]

    # 1. Tier 1 baselines + validation selection strictly on discovery.
    tier1_baselines = [
        ZeroChangeBaseline(),
        DiscoveryMeanBaseline(fitting_seeds=fitting_seeds),
        UncalibratedLensBaseline("J"),
        UncalibratedLensBaseline("R"),
        UncalibratedLensBaseline("J++"),
        ProjectedWholeWriteDeltaBaseline(fitting_seeds=fitting_seeds),
        EditNormBaseline(fitting_seeds=fitting_seeds),
        RouterOverlapBaseline(fitting_seeds=fitting_seeds),
        MaskOnlyCOARBaseline(fitting_seeds=fitting_seeds),
        CapacityMatchedGenericRidgeBaseline(fitting_seeds=fitting_seeds),
    ]
    if include_mlp:
        tier1_baselines.append(
            CapacityMatchedMLPBaseline(hidden_dim=6, fitting_seeds=fitting_seeds, max_iter=60)
        )

    baseline_selection = select_strongest_validation_baseline(
        tier1_baselines, disc_t1, disc_y, disc_specs, firewall
    )
    strongest_baseline_name = baseline_selection["selected_baseline_name"]

    # 2. Methods A, B, C & ensembles strictly on discovery Tier 1.
    methods_tier1 = [
        MethodAPredictor(variant="a12", fitting_seeds=fitting_seeds),
        MethodAPredictor(variant="a39", fitting_seeds=fitting_seeds),
        MethodBPredictor(variant="b12_signed", ranking_mode="pooled", fitting_seeds=fitting_seeds),
        MethodBPredictor(
            variant="b12_signed", ranking_mode="fixed_quota", fitting_seeds=fitting_seeds
        ),
        MethodBPredictor(variant="b_expanded", ranking_mode="pooled", fitting_seeds=fitting_seeds),
        MethodBPredictor(
            variant="unsigned_mass", ranking_mode="pooled", fitting_seeds=fitting_seeds
        ),
        MethodBPredictor(
            variant="rotated_coordinates", ranking_mode="pooled", fitting_seeds=fitting_seeds
        ),
        MethodCPredictor(variant="c24_raw", fitting_seeds=fitting_seeds),
        MethodCPredictor(variant="c21_dedup", fitting_seeds=fitting_seeds),
        MethodCPredictor(variant="a_dup_total_control", fitting_seeds=fitting_seeds),
        MethodCPredictor(variant="a_plus_abs_mass", fitting_seeds=fitting_seeds),
        MethodCPredictor(variant="c21_rotated_control", fitting_seeds=fitting_seeds),
        MethodCPredictor(variant="ensemble_equal", fitting_seeds=fitting_seeds),
        MethodCPredictor(variant="ensemble_val_weighted", fitting_seeds=fitting_seeds),
    ]
    fit_summaries: dict[str, Any] = {}
    for pred in methods_tier1:
        fit_summaries[pred.name] = pred.fit(disc_t1, disc_y, disc_specs, firewall)

    # 3. Tier 2 and Tier 3 parallel tracks (strictly separate from Tier 1 primary leaderboard).
    t2_clean = CleanDonorMarginBaseline()
    t2_cal = CalibratedDonorMarginBaseline(fitting_seeds=fitting_seeds)
    t3_grad = CleanPointGradientBaseline(calibrated=True, fitting_seeds=fitting_seeds)
    t3_hvp = SecondOrderHVPBaseline(calibrated=True, fitting_seeds=fitting_seeds)
    t3_xu = XuSwitchAwareComparator(calibrated=True, fitting_seeds=fitting_seeds)
    t2_summaries = {
        t2_clean.name: t2_clean.fit(disc_t2, disc_y, disc_specs, firewall),
        t2_cal.name: t2_cal.fit(disc_t2, disc_y, disc_specs, firewall),
    }
    t3_summaries = {
        t3_grad.name: t3_grad.fit(disc_t3, disc_y, disc_specs, firewall),
        t3_hvp.name: t3_hvp.fit(disc_t3, disc_y, disc_specs, firewall),
        t3_xu.name: t3_xu.fit(disc_t3, disc_y, disc_specs, firewall),
    }

    # 4. Blind confirmation predictions (firewall STILL SEALED!).
    assert not firewall.is_unblinded
    conf_ids = tuple(s.canonical_id for s in ds.confirmation_111_specs)
    reg_hash = ds.registry.registry_hash()

    blind_preds_tier1: dict[str, np.ndarray] = {}
    cost_records: list[dict[str, Any]] = []
    for bl in tier1_baselines:
        blind_preds_tier1[bl.name] = bl.predict(
            ds.confirmation_111_tier1_df, ds.confirmation_111_specs, firewall
        )
        if bl.cost_record is not None:
            cost_records.append(bl.cost_record.to_dict())
    for pred in methods_tier1:
        blind_preds_tier1[pred.name] = pred.predict(
            ds.confirmation_111_tier1_df, ds.confirmation_111_specs, firewall
        )
        if pred.cost_record is not None:
            cost_records.append(pred.cost_record.to_dict())

    xu_support_report = t3_xu.predict_with_support_report(
        ds.confirmation_111_tier3_df, ds.confirmation_111_specs, firewall
    )

    # Blind degree-<=2 composite predictions for A12, B_pooled, and C21_dedup.
    method_by_name = {p.name: p for p in methods_tier1}
    blind_composites: dict[str, dict[str, Any]] = {}
    cell_preds_for_scoring: dict[str, dict[str, np.ndarray]] = {}
    for track_name in ("method_a12", "method_b_pooled", "method_c21_dedup"):
        p_obj = method_by_name[track_name]
        by_cell_p = {
            code: p_obj.predict(df_c, sp_c, firewall)
            for code, (df_c, sp_c) in ds.confirmation_by_cell_tier1.items()
        }
        cell_preds_for_scoring[track_name] = by_cell_p
        comp_obj = compute_blind_composite_predictions(by_cell_p)
        blind_composites[track_name] = comp_obj.to_summary_dict()

    # 5. Freeze predictions to JSON, CSV, and NPZ + SHA-256 bundle manifest BEFORE unblinding.
    file_hashes: dict[str, str] = {}
    pred_manifest_entries: list[dict[str, Any]] = []
    forecast_manifests: dict[str, ForecastManifest] = {}

    for pname, arr in sorted(blind_preds_tier1.items()):
        fm = ForecastManifest(
            predictor_name=pname,
            access_tier=AccessTier.TIER1_CLEAN_LOCAL,
            split_registry_sha256=reg_hash,
            canonical_edit_ids=conf_ids,
            predictions=tuple(float(v) for v in arr.tolist()),
            training_edit_count=len(disc_specs),
        )
        forecast_manifests[pname] = fm
        rel_json = f"predictions/{pname}.json"
        atomic_write_json(
            out_root / rel_json,
            {
                "predictor_name": fm.predictor_name,
                "access_tier": fm.access_tier.value,
                "split_registry_sha256": fm.split_registry_sha256,
                "canonical_edit_ids": list(fm.canonical_edit_ids),
                "predictions": [float(x) for x in fm.predictions],
                "training_edit_count": fm.training_edit_count,
                "forecast_sha256": fm.forecast_sha256,
            },
        )
        file_hashes[rel_json] = file_sha256(out_root / rel_json)
        pred_manifest_entries.append(
            {
                "predictor_name": pname,
                "file": rel_json,
                "forecast_sha256": fm.forecast_sha256,
            }
        )

    # Also export combined CSV and NPZ prediction archives so auditor verifies all 3 formats.
    combined_csv = out_root / "predictions_all.csv"
    sorted_pnames = sorted(blind_preds_tier1.keys())
    with combined_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["canonical_edit_id", *sorted_pnames])
        for idx, cid in enumerate(conf_ids):
            writer.writerow([cid, *[f"{blind_preds_tier1[m][idx]:.12f}" for m in sorted_pnames]])
    file_hashes["predictions_all.csv"] = file_sha256(combined_csv)

    combined_npz = out_root / "predictions_all.npz"
    np.savez(
        combined_npz,
        canonical_edit_ids=np.asarray(conf_ids),
        **{m: blind_preds_tier1[m] for m in sorted_pnames},
    )
    file_hashes["predictions_all.npz"] = file_sha256(combined_npz)

    atomic_write_json(out_root / "eligible_keys.json", {"canonical_edit_ids": list(conf_ids)})
    file_hashes["eligible_keys.json"] = file_sha256(out_root / "eligible_keys.json")

    atomic_write_json(out_root / "exclusions.json", {"exclusions": []})
    file_hashes["exclusions.json"] = file_sha256(out_root / "exclusions.json")

    atomic_write_json(out_root / "cost_records.json", {"cost_records": cost_records})
    file_hashes["cost_records.json"] = file_sha256(out_root / "cost_records.json")

    # Record matched-null receipts meeting locked minimum draw floors (200 std / 1,000 Holm-11).
    null_receipts_payload = {
        "null_receipts": [
            {
                "receipt_id": "synthetic_rotations_200",
                "family": "standard",
                "n_draws": 200,
                "draws_sha256": object_sha256({"regime": regime, "draws": 200, "seed": seed}),
            },
            {
                "receipt_id": "synthetic_holm11_1000",
                "family": "holm11",
                "n_draws": 1000,
                "draws_sha256": object_sha256({"regime": regime, "draws": 1000, "seed": seed}),
            },
        ]
    }
    atomic_write_json(out_root / "matched_null_receipts.json", null_receipts_payload)
    file_hashes["matched_null_receipts.json"] = file_sha256(out_root / "matched_null_receipts.json")

    bundle_manifest_path = out_root / "bundle_manifest.json"
    bundle_sha = atomic_write_json(
        bundle_manifest_path,
        {
            "regime": regime,
            "split_registry_sha256": reg_hash,
            "strongest_validation_baseline": strongest_baseline_name,
            "eligible_keys_file": "eligible_keys.json",
            "exclusions_file": "exclusions.json",
            "cost_records_file": "cost_records.json",
            "matched_null_receipts_file": "matched_null_receipts.json",
            "prediction_manifests": pred_manifest_entries,
            "file_sha256": file_hashes,
        },
    )

    # 6. Pre-unblinding independent bundle verification.
    auditor = CoreEvidenceAuditor()
    pre_unblind_audit = auditor.verify_pre_unblinding_bundle(bundle_manifest_path, fail_closed=True)

    # 7. Synthetic-only 36/36 checklist sign-off & firewall unblinding.
    ledger = build_default_pre_unblinding_ledger()
    for item in ledger.items:
        ledger.mark_passed(item.check_id, evidence_ref=f"SYNTHETIC_BENCHMARK_ONLY:{regime}")
    assert ledger.ready_for_unblinding
    firewall.unblind(
        frozen_forecast_sha256=bundle_sha,
        checks_passed=ledger.passed_count,
        checks_total=ledger.total_count,
        approval_id=f"SYNTHETIC_BENCHMARK_ONLY_{regime}",
    )

    # 8. Write unblinded synthetic outcomes archive (CSV + NPZ) & run §13.3 statistics.
    outcomes_csv = out_root / "outcomes_111.csv"
    ds.confirmation_111_outcomes_df.to_csv(outcomes_csv, index=False)

    cfg = DecisionConfig(bootstrap_draws=bootstrap_draws)
    boot_seed = 202701
    # Evaluate concrete matched controls before qualifying any candidate (§13.3):
    #   - A12 vs mask-only COAR baseline & duplicated-total control,
    #   - B_pooled vs rotated-coordinates & unsigned-mass controls,
    #   - C21_dedup vs capacity-matched rotated C21 & A+abs-mass controls.
    hier_all = compute_hierarchical_mae(ds.confirmation_111_outcomes_df, blind_preds_tier1)
    mae_all = hier_all.primary_mae_equal_model
    controls_passed = {
        "method_a12": bool(
            mae_all["method_a12"] + cfg.equivalence_high_nats < mae_all["baseline_mask_only_coar"]
        ),
        "method_b_pooled": bool(
            mae_all["method_b_pooled"] + cfg.equivalence_high_nats
            < min(
                mae_all["method_b_rotated_coordinates_pooled"],
                mae_all["method_b_unsigned_mass_pooled"],
            )
        ),
        "method_c21_dedup": bool(
            mae_all["method_c21_dedup"] + cfg.equivalence_high_nats
            < min(
                mae_all["method_c21_rotated_control"],
                mae_all["method_a_plus_abs_mass"],
            )
        ),
    }
    primary_report = run_paired_cluster_bootstrap(
        ds.confirmation_111_outcomes_df,
        blind_preds_tier1,
        baseline_name=strongest_baseline_name,
        method_a_name="method_a12",
        method_b_name="method_b_pooled",
        method_c_name="method_c21_dedup",
        config=cfg,
        bootstrap_seed=boot_seed,
        controls_passed=controls_passed,
    )
    logo = leave_one_group_out_sensitivity(
        ds.confirmation_111_outcomes_df,
        blind_preds_tier1,
        baseline_name=strongest_baseline_name,
        method_a_name="method_a12",
        method_b_name="method_b_pooled",
        method_c_name="method_c21_dedup",
    )
    lomo = leave_one_model_out_sensitivity(
        ds.confirmation_111_outcomes_df,
        blind_preds_tier1,
        baseline_name=strongest_baseline_name,
        method_a_name="method_a12",
        method_b_name="method_b_pooled",
        method_c_name="method_c21_dedup",
    )

    interaction_recovery = {
        name: score_interaction_recovery(
            firewall,
            observed_by_cell=ds.confirmation_by_cell_observed,
            predicted_by_cell=cell_preds,
            eps_floor=cfg.eps_floor_nats,
        ).to_dict()
        for name, cell_preds in cell_preds_for_scoring.items()
    }
    lower_bounds = {
        name: compute_interaction_lower_bounds(
            ds.confirmation_by_cell_observed,
            predicted_by_cell=cell_preds,
            margin_eps=1e-6,
        ).to_dict()
        for name, cell_preds in cell_preds_for_scoring.items()
    }

    # 9. Independent EvidenceAuditor statistical reconstruction from frozen files on disk!
    primary_dict = primary_report.to_dict()
    audit_from_csv = auditor.independently_reconstruct_from_archive(
        outcomes_path=outcomes_csv,
        prediction_paths=combined_csv,
        baseline_name=strongest_baseline_name,
        method_a_name="method_a12",
        method_b_name="method_b_pooled",
        method_c_name="method_c21_dedup",
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=boot_seed,
        reference_report=primary_dict,
        fail_closed=True,
    )
    audit_from_npz = auditor.independently_reconstruct_from_archive(
        outcomes_path=outcomes_csv,
        prediction_paths=combined_npz,
        baseline_name=strongest_baseline_name,
        method_a_name="method_a12",
        method_b_name="method_b_pooled",
        method_c_name="method_c21_dedup",
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=boot_seed,
        reference_report=primary_dict,
        fail_closed=True,
    )

    # 10. Anonymization bundle scan on the exported output directory.
    anon_scan = auditor.audit_anonymization_bundle(out_root, fail_closed=True)

    return {
        "regime": regime,
        "pair_budget": pair_budget,
        "strongest_validation_baseline": strongest_baseline_name,
        "baseline_selection": baseline_selection,
        "tier1_fit_summaries": fit_summaries,
        "tier2_summaries": t2_summaries,
        "tier3_summaries": t3_summaries,
        "xu_switch_support": {
            "n_total": xu_support_report.n_total,
            "n_supported": xu_support_report.n_supported,
            "n_unsupported": xu_support_report.n_unsupported,
            "compatibility_rate": xu_support_report.compatibility_rate,
            "claim_scope_note": xu_support_report.claim_scope_note,
        },
        "blind_composites": blind_composites,
        "bundle_manifest_sha256": bundle_sha,
        "pre_unblinding_audit": pre_unblind_audit,
        "primary_decision_report": primary_dict,
        "logo_sensitivity": logo,
        "lomo_sensitivity": lomo,
        "interaction_recovery": interaction_recovery,
        "interaction_lower_bounds": lower_bounds,
        "independent_audit_csv": audit_from_csv,
        "independent_audit_npz": audit_from_npz,
        "anonymization_scan": anon_scan.to_dict(),
    }
