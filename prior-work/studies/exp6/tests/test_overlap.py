"""Offline tests for :mod:`bbq_jpp.overlap` (Exp-6 frame overlap).

Small-``d`` exact identities (identical / orthogonal / contained spans,
pinv-vs-QR projector, known spectra, cone capture = 1 inside the
positive cone) plus the Haar-null Monte Carlo checked against the
analytic ``k/d`` mean and ``Var(S)`` theory (w1-10 §4/§5) at ``d=512``.
No model weights or network access required.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp.overlap import (  # noqa: E402
    aggregate_overlap,
    cone_capture_2atom,
    haar_null_recall,
    j_spectrum_report,
    orthonormalize_atoms,
    shared_haar_null,
    subspace_overlap,
    validate_frame_dtype,
)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _eye_cols(d: int, idx) -> np.ndarray:
    out = np.zeros((d, len(idx)))
    for j, i in enumerate(idx):
        out[i, j] = 1.0
    return out


def _random_frame(d: int, r: int, rng: np.random.Generator) -> np.ndarray:
    q_frame, _ = np.linalg.qr(rng.standard_normal((d, r)), mode="reduced")
    return q_frame


def _grid_nnls_capture(u_col: np.ndarray, v: np.ndarray) -> float:
    """Brute-force grid NNLS capture: min over a dense a>=0 grid of resid^2."""
    axis = np.linspace(0.0, 2.5, 1001)  # step 0.0025
    a1, a2 = np.meshgrid(axis, axis, indexing="ij")
    a_grid = np.column_stack([a1.ravel(), a2.ravel()])  # [G, 2]
    gram = v.T @ v
    b_vec = v.T @ u_col
    resid_sq = (
        float(u_col @ u_col)
        - 2.0 * (a_grid @ b_vec)
        + np.sum((a_grid @ gram) * a_grid, axis=1)
    )
    best = float(np.min(resid_sq))
    return float(np.clip(1.0 - best / float(u_col @ u_col), 0.0, 1.0))


# ---------------------------------------------------------------------------
# orthonormalize_atoms
# ---------------------------------------------------------------------------


def test_orthonormalize_atoms_rank2_orthonormal() -> None:
    atoms = np.column_stack([_unit([1.0, 0.2, 0, 0, 0, 0, 0, 0]),
                             _unit([0.3, 1.0, 0.1, 0, 0, 0, 0, 0])])
    qv, r_eff = orthonormalize_atoms(atoms)
    assert qv.shape == (8, 2)
    assert r_eff == 2
    assert qv.dtype == np.float64
    assert np.allclose(qv.T @ qv, np.eye(2), atol=1e-12)


def test_pinv_qr_projector_equivalence() -> None:
    # w1-10 §7 demo: unit atoms with cos = 0.6.
    v1 = _eye_cols(6, [0])[:, 0]
    v2 = _unit([0.6, 0.8, 0, 0, 0, 0])
    assert float(v1 @ v2) == pytest.approx(0.6)
    atoms = np.column_stack([v1, v2])
    qv, r_eff = orthonormalize_atoms(atoms)
    assert r_eff == 2
    proj_qr = qv @ qv.T
    proj_pinv = atoms @ np.linalg.pinv(atoms)
    assert np.max(np.abs(proj_qr - proj_pinv)) < 1e-10


def test_near_parallel_exact_duplicate_dropped() -> None:
    a1 = _eye_cols(8, [0])[:, 0]
    atoms = np.column_stack([a1, a1.copy()])
    qv, r_eff = orthonormalize_atoms(atoms)
    assert r_eff == 1
    assert qv.shape == (8, 1)
    # Projector is still the projector onto span(a1) == pinv projector.
    assert np.allclose(qv @ qv.T, atoms @ np.linalg.pinv(atoms), atol=1e-12)


def test_near_parallel_within_tol_dropped() -> None:
    a1 = _eye_cols(8, [0])[:, 0]
    a2 = _unit(a1 + 1e-9 * _eye_cols(8, [1])[:, 0])
    atoms = np.column_stack([a1, a2])
    qv, r_eff = orthonormalize_atoms(atoms, tol=1e-6)
    assert r_eff == 1
    assert qv.shape == (8, 1)


def test_moderately_near_parallel_kept_at_default_tol() -> None:
    # |cos| = 0.999 -> |R22| = sqrt(1-0.999^2) ~= 0.045 >> default tol.
    a1 = _eye_cols(8, [0])[:, 0]
    a2 = _unit([0.999, np.sqrt(1.0 - 0.999**2), 0, 0, 0, 0, 0, 0])
    qv, r_eff = orthonormalize_atoms(np.column_stack([a1, a2]))
    assert r_eff == 2
    assert qv.shape == (8, 2)


def test_orthonormalize_atoms_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="2-D"):
        orthonormalize_atoms(np.ones(8))
    bad = _eye_cols(4, [0, 1]).copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        orthonormalize_atoms(bad)
    with pytest.raises(ValueError, match="tol"):
        orthonormalize_atoms(_eye_cols(4, [0, 1]), tol=-1e-3)


def test_validate_frame_dtype_accepts_fp16_fp32_warning_free() -> None:
    for dtype in (np.float16, np.float32, np.float64):
        frame = np.eye(4, dtype=dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = validate_frame_dtype(frame)
        assert got == np.dtype(dtype)


def test_validate_frame_dtype_rejects_nonfloating() -> None:
    with pytest.raises(TypeError, match="floating"):
        validate_frame_dtype(np.eye(4, dtype=np.int64))
    with pytest.raises(TypeError, match="floating"):
        validate_frame_dtype(np.eye(4, dtype=np.complex128))


def test_fp16_inputs_compute_in_float64_warning_free() -> None:
    q16 = _eye_cols(8, [0, 1]).astype(np.float16)
    v16 = _eye_cols(8, [0, 1]).astype(np.float16)
    atoms16 = np.column_stack([q16[:, 0], q16[:, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = subspace_overlap(q16, v16)
        assert out["cosines"].dtype == np.float64
        assert out["S"] == pytest.approx(2.0, abs=1e-12)
        qv, r_eff = orthonormalize_atoms(atoms16)
        assert r_eff == 2 and qv.dtype == np.float64
        assert cone_capture_2atom(q16, v16) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# subspace_overlap
# ---------------------------------------------------------------------------


def test_overlap_identical_span_rotated_basis() -> None:
    d = 8
    q_learned = _eye_cols(d, [0, 1])
    theta = 0.37
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    qv = q_learned @ rot  # same span, different basis
    out = subspace_overlap(q_learned, qv)
    assert out["S"] == pytest.approx(2.0, abs=1e-12)
    assert out["recall"] == pytest.approx(1.0, abs=1e-12)
    assert out["precision"] == pytest.approx(1.0, abs=1e-12)
    assert out["cosines"] == pytest.approx([1.0, 1.0], abs=1e-12)
    assert (out["k"], out["r"]) == (2, 2)


def test_overlap_contained_recall_one_precision_fraction() -> None:
    # span(V) (r=2) strictly inside learned span (k=4): S = min(k, r) = 2.
    q_learned = _eye_cols(8, [0, 1, 2, 3])
    qv = _eye_cols(8, [0, 1]) @ np.array([[0.6, -0.8], [0.8, 0.6]])
    out = subspace_overlap(q_learned, qv)
    assert out["S"] == pytest.approx(2.0, abs=1e-12)
    assert out["recall"] == pytest.approx(1.0, abs=1e-12)
    assert out["precision"] == pytest.approx(0.5, abs=1e-12)


def test_overlap_k1_caps_recall_at_half() -> None:
    q_learned = _eye_cols(8, [0])
    qv = _eye_cols(8, [0, 1])
    out = subspace_overlap(q_learned, qv)
    assert out["S"] == pytest.approx(1.0, abs=1e-12)
    assert out["recall"] == pytest.approx(0.5, abs=1e-12)  # S/r, r=2
    assert out["precision"] == pytest.approx(1.0, abs=1e-12)
    assert out["A"] == pytest.approx(1.0, abs=1e-12)  # S/min(k, r)


def test_overlap_orthogonal_is_zero() -> None:
    q_learned = _eye_cols(8, [0, 1])
    qv = _eye_cols(8, [2, 3])
    out = subspace_overlap(q_learned, qv)
    assert out["S"] == pytest.approx(0.0, abs=1e-12)
    assert out["recall"] == pytest.approx(0.0, abs=1e-12)
    assert out["precision"] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(out["cosines"], 0.0, atol=1e-12)


def test_overlap_partial_known_angle() -> None:
    # 45 degrees between the learned direction and the atom: S = cos^2 = 1/2.
    q_learned = _eye_cols(8, [0])
    qv = (_eye_cols(8, [0])[:, 0] + _eye_cols(8, [2])[:, 0]).reshape(8, 1)
    qv = qv / np.linalg.norm(qv)
    out = subspace_overlap(q_learned, qv)
    assert out["S"] == pytest.approx(0.5, abs=1e-12)
    assert out["recall"] == pytest.approx(0.5, abs=1e-12)
    assert out["precision"] == pytest.approx(0.5, abs=1e-12)
    assert out["cosines"][0] == pytest.approx(np.sqrt(0.5), abs=1e-12)


def test_overlap_float64_compute_from_float32() -> None:
    q_learned = _eye_cols(8, [0, 1]).astype(np.float32)
    qv = _eye_cols(8, [0, 1]).astype(np.float32)
    out = subspace_overlap(q_learned, qv)
    assert out["cosines"].dtype == np.float64
    assert out["S"] == pytest.approx(2.0, abs=1e-12)


def test_overlap_rejects_mismatch_empty_nonfinite() -> None:
    with pytest.raises(ValueError, match="share d"):
        subspace_overlap(_eye_cols(8, [0]), _eye_cols(4, [0]))
    with pytest.raises(ValueError, match=">= 1 column"):
        subspace_overlap(np.empty((8, 0)), _eye_cols(8, [0]))
    bad = _eye_cols(8, [0]).copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        subspace_overlap(bad, _eye_cols(8, [0]))


def test_orthonormalize_then_overlap_end_to_end() -> None:
    atoms = np.column_stack([_unit([1.0, 0.5, 0, 0, 0, 0, 0, 0]),
                             _unit([0.2, 1.0, 0.3, 0, 0, 0, 0, 0])])
    qv, r_eff = orthonormalize_atoms(atoms)
    assert r_eff == 2
    learned_atoms = _unit([1.0, 0.5, 0, 0, 0, 0, 0, 0])
    q_learned, _ = orthonormalize_atoms(
        np.column_stack([learned_atoms, _unit([0, 0, 1.0, 0, 0, 0, 0, 0])])
    )
    out = subspace_overlap(q_learned, qv)
    # First atom lies in both spans; second atom's plane is not contained.
    assert out["recall"] == pytest.approx(out["S"] / 2.0)
    assert 0.0 < out["recall"] < 1.0
    assert out["cosines"][0] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# haar_null_recall
# ---------------------------------------------------------------------------


def test_haar_null_mean_matches_k_over_d_d512() -> None:
    d, k, r, B = 512, 8, 2, 2000
    out = haar_null_recall(d, k, r, B=B, seed=20261209)
    var_s = 2 * k * r * (d - k) * (d - r) / (d**2 * (d - 1) * (d + 2))
    se_mean = np.sqrt(var_s / r**2 / B)
    assert out["mean_theory"] == pytest.approx(k / d)
    # 6 MC standard errors: deterministic seed, generous but principled.
    assert abs(out["mean"] - k / d) < 6.0 * se_mean
    # Empirical variance within 30% of theory (B=2000; skewed, so loose).
    assert out["var"] == pytest.approx(var_s / r**2, rel=0.30)


def test_haar_var_theory_formula_and_percentiles() -> None:
    d, k, r = 256, 4, 2
    out = haar_null_recall(d, k, r, B=500, seed=7)
    expected_var_s = 2 * k * r * (d - k) * (d - r) / (d**2 * (d - 1) * (d + 2))
    assert out["var_theory"] == pytest.approx(expected_var_s)
    assert out["var_recall_theory"] == pytest.approx(expected_var_s / r**2)
    pct = out["percentiles"]
    assert set(pct) == {2.5, 50.0, 95.0, 97.5}
    assert pct[2.5] <= pct[50.0] <= pct[95.0] <= pct[97.5]
    assert pct[2.5] >= 0.0
    assert (out["d"], out["k"], out["r"], out["B"]) == (d, k, r, 500)


def test_haar_reproducible_same_seed() -> None:
    a = haar_null_recall(64, 4, 2, B=200, seed=123)
    b = haar_null_recall(64, 4, 2, B=200, seed=123)
    assert a["mean"] == b["mean"]
    assert a["percentiles"] == b["percentiles"]


def test_haar_chunked_small_chunk_same_summary_shape() -> None:
    out = haar_null_recall(128, 8, 2, B=137, seed=5, chunk_size=7)
    assert out["B"] == 137
    assert out["mean_theory"] == pytest.approx(8 / 128)
    assert 0.0 <= out["mean"] <= 1.0


def test_haar_full_rank_recall_is_one() -> None:
    out = haar_null_recall(16, 16, 2, B=50, seed=3)
    assert out["mean"] == pytest.approx(1.0)
    assert out["var_theory"] == pytest.approx(0.0)
    assert out["percentiles"][97.5] == pytest.approx(1.0)


def test_haar_rejects_bad_args() -> None:
    with pytest.raises(ValueError, match="k must be <= d"):
        haar_null_recall(8, 16, 2, B=10, seed=0)
    with pytest.raises(ValueError, match="r must be <= d"):
        haar_null_recall(8, 2, 16, B=10, seed=0)
    with pytest.raises(ValueError, match=r"B must be >= 1"):
        haar_null_recall(8, 2, 2, B=0, seed=0)
    with pytest.raises(ValueError, match=r"d must be >= 2"):
        haar_null_recall(1, 1, 1, B=10, seed=0)
    with pytest.raises(TypeError, match="seed"):
        haar_null_recall(8, 2, 2, B=10, seed=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# shared_haar_null
# ---------------------------------------------------------------------------


def _var_s_theory(d: int, k: int, r: int) -> float:
    return 2 * k * r * (d - k) * (d - r) / (d**2 * (d - 1) * (d + 2))


def test_shared_haar_mean_matches_k_over_d() -> None:
    d, k, r, B = 64, 4, 2, 3000
    rng = np.random.default_rng(20261209)
    pairs = [_random_frame(d, r, rng) for _ in range(3)]
    out = shared_haar_null(pairs, d, k, B=B, seed=99)
    var_recall = _var_s_theory(d, k, r) / r**2
    # Var(mean draw) <= Var(single recall) (correlations <= 1), so the
    # single-frame SE is a conservative bound for the MC error of `mean`.
    se_bound = np.sqrt(var_recall / B)
    assert out["mean_theory"] == pytest.approx(k / d)
    assert abs(out["mean"] - k / d) < 6.0 * se_bound
    assert out["mean_recalls"].shape == (B,)
    assert float(np.mean(out["mean_recalls"])) == pytest.approx(out["mean"])
    assert (out["d"], out["k"], out["r"], out["B"]) == (d, k, r, B)
    assert out["n_pairs"] == 3 and out["n_distinct_frames"] == 3
    pct = out["percentiles"]
    assert set(pct) == {2.5, 50.0, 95.0, 97.5}
    assert pct[2.5] <= pct[50.0] <= pct[95.0] <= pct[97.5]
    assert 0.0 <= pct[2.5] and pct[97.5] <= 1.0
    assert np.all((out["mean_recalls"] >= 0.0) & (out["mean_recalls"] <= 1.0))


def test_shared_haar_identical_frames_variance_trap() -> None:
    # N identical frames under ONE shared draw: Var(mean R) == Var(R),
    # NOT Var(R)/N (and > Var(S)/N). This is the w1-10 §4.3 trap.
    d, k, r, B, n_identical = 128, 8, 2, 4000, 16
    rng = np.random.default_rng(7)
    qv = _random_frame(d, r, rng)
    out = shared_haar_null([qv] * n_identical, d, k, B=B, seed=5)
    var_s = _var_s_theory(d, k, r)
    var_recall = var_s / r**2
    naive_var = var_recall / n_identical
    assert out["n_pairs"] == n_identical
    assert out["n_distinct_frames"] == 1
    assert out["var"] > var_s / n_identical  # literal trap comparison
    assert out["var"] > 0.5 * n_identical * naive_var  # ~N x the naive value
    assert out["var"] == pytest.approx(var_recall, rel=0.35)


def test_shared_haar_reproducible_and_chunk_invariant() -> None:
    rng = np.random.default_rng(3)
    pairs = [_random_frame(32, 2, rng), _random_frame(32, 2, rng)]
    a = shared_haar_null(pairs, 32, 4, B=300, seed=42)
    b = shared_haar_null(pairs, 32, 4, B=300, seed=42, chunk_size=7)
    assert a["mean"] == pytest.approx(b["mean"], abs=1e-15)
    assert a["percentiles"] == b["percentiles"]
    assert np.allclose(a["mean_recalls"], b["mean_recalls"], atol=0.0)


def test_shared_haar_mixed_r_and_inferred_d() -> None:
    rng = np.random.default_rng(11)
    pairs = [_random_frame(48, 1, rng), _random_frame(48, 2, rng)]
    out = shared_haar_null(pairs, k=4, B=500, seed=1)  # d inferred
    assert out["d"] == 48 and out["r"] is None
    assert out["mean_theory"] == pytest.approx(4 / 48)


def test_shared_haar_rejects_bad_args() -> None:
    rng = np.random.default_rng(0)
    qv = _random_frame(16, 2, rng)
    with pytest.raises(ValueError, match="empty"):
        shared_haar_null([], 16, 4, B=10, seed=0)
    with pytest.raises(ValueError, match="k must be <= d"):
        shared_haar_null([qv], 16, 32, B=10, seed=0)
    with pytest.raises(ValueError, match="does not match"):
        shared_haar_null([qv], 32, 4, B=10, seed=0)
    with pytest.raises(TypeError, match="k is required"):
        shared_haar_null([qv], 16, B=10, seed=0)
    with pytest.raises(ValueError, match="share the same d"):
        shared_haar_null([qv, _random_frame(8, 2, rng)], 16, 4, B=10, seed=0)


# ---------------------------------------------------------------------------
# aggregate_overlap
# ---------------------------------------------------------------------------


def test_aggregate_mean_and_distinct_frame_sensitivity() -> None:
    records = [
        {"recall": 1.0, "precision": 0.5, "atom_pair": ("x", "y")},
        {"recall": 1.0, "precision": 0.5, "atom_pair": ("y", "x")},  # same frame
        {"recall": 0.0, "precision": 0.0, "atom_pair": ("z", "w")},
    ]
    out = aggregate_overlap(records)
    assert out["n"] == 3 and out["n_pairs"] == 3
    assert out["mean_recall"] == pytest.approx(2.0 / 3.0)
    assert out["mean_precision"] == pytest.approx(1.0 / 3.0)
    assert out["n_distinct_frames"] == 2
    assert out["n_distinct_atom_pairs"] == 2
    assert out["distinct_mean_recall"] == pytest.approx(0.5)
    assert out["distinct_mean_precision"] == pytest.approx(0.25)
    assert out["distinct_frame_counts"] == {("x", "y"): 2, ("w", "z"): 1}


def test_aggregate_derives_from_S_k_r() -> None:
    records = [
        {"S": 1.0, "r": 2, "k": 4, "atom_pair": ("a", "b")},
        {"S": 0.0, "r": 2, "k": 4, "atom_pair": ("c", "d")},
    ]
    out = aggregate_overlap(records)
    assert out["mean_recall"] == pytest.approx(0.25)
    assert out["mean_precision"] == pytest.approx(0.125)
    assert out["mean_S"] == pytest.approx(0.5)
    assert out["distinct_mean_recall"] == pytest.approx(0.25)


def test_aggregate_without_atom_pair_each_record_distinct() -> None:
    records = [{"recall": 0.2, "precision": 0.1}, {"recall": 0.4, "precision": 0.3}]
    out = aggregate_overlap(records)
    assert out["n_distinct_frames"] == 2
    assert out["distinct_mean_recall"] == pytest.approx(out["mean_recall"])


def test_aggregate_from_subspace_overlap_outputs() -> None:
    # Real pipeline: overlap dicts enriched with atom-pair identity.
    q_learned = _eye_cols(8, [0, 1, 2, 3])
    recs = []
    for pair, cols in [(("t1", "t2"), [0, 1]), (("t3", "t4"), [4, 5])]:
        qv, _ = orthonormalize_atoms(_eye_cols(8, cols))
        rec = subspace_overlap(q_learned, qv)
        rec = dict(rec)
        rec["atom_pair"] = pair
        recs.append(rec)
    out = aggregate_overlap(recs)
    assert out["mean_recall"] == pytest.approx(0.5)
    assert out["n_distinct_frames"] == 2


def test_aggregate_rejects_empty_and_missing() -> None:
    with pytest.raises(ValueError, match="empty"):
        aggregate_overlap([])
    with pytest.raises(ValueError, match="recall"):
        aggregate_overlap([{"precision": 0.1}])
    with pytest.raises(ValueError, match="finite"):
        aggregate_overlap([{"recall": float("nan"), "precision": 0.1}])
    with pytest.raises(TypeError, match="iterable of records"):
        aggregate_overlap({"recall": 0.1, "precision": 0.2})  # type: ignore[arg-type]


def test_aggregate_default_has_no_shared_null_key() -> None:
    out = aggregate_overlap([{"recall": 0.2, "precision": 0.1}])
    assert "shared_null" not in out


def test_aggregate_shared_null_precomputed_dict() -> None:
    rng = np.random.default_rng(21)
    d, k = 64, 4
    pairs = [_random_frame(d, 2, rng) for _ in range(2)]
    null = shared_haar_null(pairs, d, k, B=800, seed=3)
    records = [
        {"recall": 0.9, "precision": 0.2, "atom_pair": ("a", "b")},
        {"recall": 0.7, "precision": 0.1, "atom_pair": ("c", "d")},
    ]
    out = aggregate_overlap(records, shared_null=null)
    assert out["mean_recall"] == pytest.approx(0.8)
    assert out["shared_null_mean"] == pytest.approx(null["mean"])
    assert out["shared_null_var"] == pytest.approx(null["var"])
    assert out["shared_null_percentiles"] == null["percentiles"]
    assert "mean_recalls" not in out["shared_null"]  # draws stripped
    expected_p = (1.0 + float(np.sum(null["mean_recalls"] >= 0.8))) / (800 + 1.0)
    assert out["shared_null_p_value"] == pytest.approx(expected_p)
    assert 0.0 < out["shared_null_p_value"] <= 1.0


def test_aggregate_shared_null_computed_from_pairs() -> None:
    rng = np.random.default_rng(33)
    d = 64
    pairs = [_random_frame(d, 2, rng) for _ in range(3)]
    q_learned = _eye_cols(d, list(range(8)))
    records = []
    for i, qv in enumerate(pairs):
        rec = dict(subspace_overlap(q_learned, qv))
        rec["atom_pair"] = (f"t{i}a", f"t{i}b")
        records.append(rec)
    # k inferred from the records (all carry k=8).
    out = aggregate_overlap(records, pairs_Qv=pairs, B=600, seed=9)
    assert out["shared_null"]["k"] == 8
    assert out["shared_null"]["d"] == d
    assert out["shared_null_mean"] == pytest.approx(8 / d, abs=0.02)
    assert 0.0 < out["shared_null_p_value"] <= 1.0


def test_aggregate_shared_null_true_uses_record_frames() -> None:
    rng = np.random.default_rng(44)
    d = 48
    pairs = [_random_frame(d, 2, rng) for _ in range(2)]
    records = [
        {"recall": 0.5, "precision": 0.125, "S": 1.0, "k": 8, "r": 2, "Qv": pairs[0]},
        {"recall": 0.0, "precision": 0.0, "S": 0.0, "k": 8, "r": 2, "Qv": pairs[1]},
    ]
    out = aggregate_overlap(records, shared_null=True, B=300, seed=2)
    assert out["shared_null"]["n_pairs"] == 2
    assert out["shared_null_mean"] == pytest.approx(8 / d, abs=0.03)


# ---------------------------------------------------------------------------
# j_spectrum_report
# ---------------------------------------------------------------------------


def test_spectrum_identity_effective_rank_d() -> None:
    out = j_spectrum_report(np.eye(8, dtype=np.float32))
    assert out["effective_rank"] == pytest.approx(8.0)
    assert out["frac_energy_top16"] == pytest.approx(1.0)
    assert out["frac_energy_top128"] == pytest.approx(1.0)
    assert out["condition"] == pytest.approx(1.0)
    assert out["singular_values_top10"] == pytest.approx([1.0] * 8)
    assert out["singular_values_bottom10"] == pytest.approx([1.0] * 8)


def test_spectrum_rank1_effective_rank_one() -> None:
    mat = np.zeros((8, 8))
    mat[2, 5] = 3.0
    out = j_spectrum_report(mat)
    assert out["effective_rank"] == pytest.approx(1.0)
    assert out["sigma_max"] == pytest.approx(3.0)
    assert out["sigma_min"] == pytest.approx(0.0, abs=1e-12)
    assert out["condition"] == float("inf")
    assert out["frac_energy_top16"] == pytest.approx(1.0)


def test_spectrum_known_diag() -> None:
    sigma = np.linspace(4.0, 0.5, 32)
    out = j_spectrum_report(np.diag(sigma))
    expected_eff = float(sigma.sum() ** 2 / np.sum(sigma**2))
    assert out["effective_rank"] == pytest.approx(expected_eff)
    assert out["frac_energy_top16"] == pytest.approx(
        float(np.sum(sigma[:16] ** 2) / np.sum(sigma**2))
    )
    assert out["frac_energy_top128"] == pytest.approx(1.0)  # d=32 < 128
    assert out["condition"] == pytest.approx(sigma[0] / sigma[-1])
    got = np.asarray(out["singular_values"])
    assert got == pytest.approx(sigma)


def test_spectrum_fp32_input() -> None:
    mat = np.diag([1.0, 2.0]).astype(np.float32)
    out = j_spectrum_report(mat)
    # (1+2)^2 / (1+4) = 9/5
    assert out["effective_rank"] == pytest.approx(1.8)
    assert out["condition"] == pytest.approx(2.0)


def test_spectrum_energy_rank_90_and_participation_alias() -> None:
    # Two dominant directions carry >=90% of the energy.
    sigma = np.array([10.0, 9.0] + [0.1] * 30)
    out = j_spectrum_report(np.diag(sigma))
    cumulative = np.cumsum(sigma**2)
    expected_r = int(np.argmax(cumulative >= 0.90 * float(np.sum(sigma**2))) + 1)
    assert out["energy_rank_90"] == expected_r == 2
    assert out["energy_rank"] == 2
    assert out["participation_ratio"] == pytest.approx(out["effective_rank"])


def test_spectrum_energy_rank_identity_and_rank1_and_zero() -> None:
    ident = j_spectrum_report(np.eye(8))
    assert ident["energy_rank_90"] == 8  # need 8/8 of the energy for >=90%
    rank1 = j_spectrum_report(np.diag([3.0] + [0.0] * 7))
    assert rank1["energy_rank_90"] == 1
    zero = j_spectrum_report(np.zeros((4, 4)))
    assert zero["effective_rank"] == 0.0
    assert zero["energy_rank_90"] == 0


def test_spectrum_rejects_nonsquare_and_nonfinite() -> None:
    with pytest.raises(ValueError, match="square"):
        j_spectrum_report(np.ones((4, 5)))
    bad = np.eye(4)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        j_spectrum_report(bad)


# ---------------------------------------------------------------------------
# cone_capture_2atom
# ---------------------------------------------------------------------------


def test_cone_capture_inside_positive_cone_is_one() -> None:
    v = _eye_cols(8, [0, 1])
    mid = _unit(_eye_cols(8, [0])[:, 0] + _eye_cols(8, [1])[:, 0])
    u = np.column_stack([_eye_cols(8, [0])[:, 0], mid, _eye_cols(8, [1])[:, 0]])
    assert cone_capture_2atom(u, v) == pytest.approx(1.0, abs=1e-12)


def test_cone_capture_flipped_sign_below_one() -> None:
    v = _eye_cols(8, [0, 1])
    u = _eye_cols(8, [0])
    flipped = -u
    assert cone_capture_2atom(u, v) == pytest.approx(1.0, abs=1e-12)
    assert cone_capture_2atom(flipped, v) == pytest.approx(0.0, abs=1e-12)
    assert cone_capture_2atom(flipped, v) < 1.0


def test_cone_capture_mixed_sign_known_value() -> None:
    # U = e0 - e1: coords (1, -1), relu recon = e0, ||recon||^2/||U||^2 = 1/2.
    v = _eye_cols(8, [0, 1])
    u = (_eye_cols(8, [0])[:, 0] - _eye_cols(8, [1])[:, 0]).reshape(8, 1)
    assert cone_capture_2atom(u, v) == pytest.approx(0.5, abs=1e-12)


def test_cone_capture_outside_span_is_zero() -> None:
    v = _eye_cols(8, [0, 1])
    u = _eye_cols(8, [3])
    assert cone_capture_2atom(u, v) == pytest.approx(0.0, abs=1e-12)


def test_cone_capture_nonorthogonal_atoms_in_cone_is_one() -> None:
    v1 = _eye_cols(8, [0])[:, 0]
    v2 = _unit([0.6, 0.8, 0, 0, 0, 0, 0, 0])
    v = np.column_stack([v1, v2])
    # v1 + v2 has NNLS coords (1, 1) >= 0 and reconstructs exactly.
    u = (v1 + v2).reshape(8, 1)
    assert cone_capture_2atom(u, v) == pytest.approx(1.0, abs=1e-12)
    # The atom itself: coords (0, 1) on the {2} active set.
    assert cone_capture_2atom(v2.reshape(8, 1), v) == pytest.approx(1.0, abs=1e-12)


def test_cone_capture_rejects_bad_input() -> None:
    v = _eye_cols(8, [0, 1])
    with pytest.raises(ValueError, match="exactly 2"):
        cone_capture_2atom(_eye_cols(8, [0]), _eye_cols(8, [0, 1, 2]))
    with pytest.raises(ValueError, match="share d"):
        cone_capture_2atom(_eye_cols(4, [0]), v)
    with pytest.raises(ValueError, match="nonzero"):
        cone_capture_2atom(np.zeros((8, 1)), v)


def test_cone_capture_c5_counterexample_exact_nnls_is_zero() -> None:
    # r3-c5 regression: cos(v1, v2) = 0.999, q ∝ v1 - 1.5 v2 (unit).
    # Clipped-pinV coordinates give ~3.95 (impossible for a capture
    # fraction); exact NNLS has a* = (0, 0) and capture ~0.
    d = 8
    v1 = _eye_cols(d, [0])[:, 0]
    v2 = _unit([0.999, np.sqrt(1.0 - 0.999**2), 0, 0, 0, 0, 0, 0])
    v = np.column_stack([v1, v2])
    q = _unit(v1 - 1.5 * v2).reshape(d, 1)
    # The old clipped-coordinate proxy really does exceed 1 here.
    clipped = v @ np.maximum(np.linalg.pinv(v) @ q, 0.0)
    assert float(np.sum(clipped**2)) > 3.0
    got = cone_capture_2atom(q, v)
    assert got == pytest.approx(0.0, abs=1e-12)
    assert got <= 1.0


def test_cone_capture_flipped_atoms_basis_is_zero() -> None:
    v1 = _eye_cols(8, [0])[:, 0]
    v2 = _unit([0.6, 0.8, 0, 0, 0, 0, 0, 0])
    v = np.column_stack([v1, v2])
    flipped_basis = -v  # both basis columns flipped vs the atoms
    assert cone_capture_2atom(flipped_basis, v) == pytest.approx(0.0, abs=1e-12)


def test_cone_capture_single_atom_basis_is_one() -> None:
    v1 = _eye_cols(8, [0])[:, 0]
    v2 = _unit([0.6, 0.8, 0, 0, 0, 0, 0, 0])
    v = np.column_stack([v1, v2])
    # Each atom as a basis column lies on its own cone ray.
    assert cone_capture_2atom(v.copy(), v) == pytest.approx(1.0, abs=1e-12)
    assert cone_capture_2atom(v1.reshape(8, 1), v) == pytest.approx(1.0, abs=1e-12)


def test_cone_capture_matches_brute_force_grid_nnls() -> None:
    v1 = _eye_cols(8, [0])[:, 0]
    v2 = _unit([0.6, 0.8, 0, 0, 0, 0, 0, 0])
    v = np.column_stack([v1, v2])
    candidates = [
        _unit(v1 + v2),          # inside cone -> 1
        _unit(0.3 * v1 + 1.7 * v2),  # inside cone -> 1
        v1.copy(),               # single atom -> 1
        v2.copy(),               # single atom -> 1
        -v1.copy(),              # flipped atom -> 0
        _unit(v1 - 1.5 * v2),    # outside cone, near v1 ray
        _unit(2.0 * v1 - 0.5 * v2),  # outside cone, near v1 ray
        _eye_cols(8, [3])[:, 0].copy(),  # orthogonal to span -> 0
    ]
    for u_col in candidates:
        grid_expected = _grid_nnls_capture(u_col, v)
        got = cone_capture_2atom(u_col.reshape(8, 1), v)
        # Grid step 0.0025 in a-space bounds the capture error ~5e-3.
        assert got == pytest.approx(grid_expected, abs=1e-2)
        assert 0.0 <= got <= 1.0


def test_cone_capture_zero_columns_skipped_and_counted() -> None:
    v = _eye_cols(8, [0, 1])
    u = np.column_stack([
        _eye_cols(8, [0])[:, 0],
        np.zeros(8),
        _eye_cols(8, [1])[:, 0],
    ])
    assert cone_capture_2atom(u, v) == pytest.approx(1.0, abs=1e-12)
    mean_capture, n_zero = cone_capture_2atom(u, v, return_zero_count=True)
    assert mean_capture == pytest.approx(1.0, abs=1e-12)
    assert n_zero == 1


def test_cone_capture_bounds_fuzz_random() -> None:
    rng = np.random.default_rng(20261209)
    for _ in range(150):
        d = 16
        v = np.column_stack([
            _unit(rng.standard_normal(d)),
            _unit(rng.standard_normal(d)),
        ])
        u = rng.standard_normal((d, 5))
        for j in range(u.shape[1]):  # unit-norm columns, mixed signs
            u[:, j] = _unit(u[:, j])
        got = cone_capture_2atom(u, v)
        assert 0.0 <= got <= 1.0


def test_cone_capture_bounds_fuzz_near_parallel_atoms() -> None:
    # Near-parallel atoms are where clipped coordinates exceed 1.
    rng = np.random.default_rng(777)
    d = 16
    for _ in range(60):
        basis = _random_frame(d, 2, rng)
        v1 = basis[:, 0]
        v2 = 0.999 * basis[:, 0] + np.sqrt(1.0 - 0.999**2) * basis[:, 1]
        v = np.column_stack([v1, v2])
        u = np.column_stack([_unit(rng.standard_normal(d)) for _ in range(4)])
        got = cone_capture_2atom(u, v)
        assert 0.0 <= got <= 1.0


# ---------------------------------------------------------------------------
# orthonormalize_atoms greedy zero/dependent columns (audit-07 M1)
# ---------------------------------------------------------------------------

def _projector_error(atoms: np.ndarray, qv: np.ndarray) -> float:
    return float(np.linalg.norm(qv @ qv.T - atoms @ np.linalg.pinv(atoms), ord="fro"))


def test_orthonormalize_atoms_zero_first_column_keeps_later_direction() -> None:
    # Audit-07 M1 repro: unpivoted QR returned r_eff=0 here.
    atoms = np.array([[0.0, 1.0], [0.0, 0.0]])
    qv, r_eff = orthonormalize_atoms(atoms)
    assert r_eff == 1
    assert qv.shape == (2, 1)
    assert np.allclose(qv.T @ qv, np.eye(1), atol=1e-12)
    assert np.allclose(qv @ qv.T, np.diag([1.0, 0.0]), atol=1e-12)
    assert _projector_error(atoms, qv) < 1e-12


def test_orthonormalize_atoms_zero_intermediate_column() -> None:
    # Audit-07 M1 repro: unpivoted QR returned r_eff=1 here.
    atoms = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    qv, r_eff = orthonormalize_atoms(atoms)
    assert r_eff == 2
    assert qv.shape == (2, 2)
    assert np.allclose(qv.T @ qv, np.eye(2), atol=1e-12)
    assert _projector_error(atoms, qv) < 1e-12


def test_orthonormalize_atoms_zero_and_duplicate_columns_mixed() -> None:
    e1 = _eye_cols(6, [0])[:, 0]
    e2 = _eye_cols(6, [1])[:, 0]
    e3 = _eye_cols(6, [3])[:, 0]
    atoms = np.column_stack([
        np.zeros(6), e1, e1.copy(), np.zeros(6), e2, 2.0 * e1, e3, e2.copy(),
    ])
    qv, r_eff = orthonormalize_atoms(atoms)
    assert r_eff == 3
    assert qv.shape == (6, 3)
    assert qv.dtype == np.float64
    assert np.allclose(qv.T @ qv, np.eye(3), atol=1e-12)
    assert _projector_error(atoms, qv) < 1e-12
    # Accepted directions appear in original column order (e1, e2, e3).
    assert np.allclose(np.abs(qv.T @ np.column_stack([e1, e2, e3])), np.eye(3), atol=1e-12)


def test_orthonormalize_atoms_all_zero_and_rank_capped_at_d() -> None:
    qv, r_eff = orthonormalize_atoms(np.zeros((4, 3)))
    assert r_eff == 0
    assert qv.shape == (4, 0)
    assert qv.dtype == np.float64
    # More columns than rows: rank saturates at d, extras are dependent.
    atoms = np.eye(3, 5)
    qv, r_eff = orthonormalize_atoms(atoms)
    assert r_eff == 3
    assert qv.shape == (3, 3)
    assert _projector_error(atoms, qv) < 1e-12
