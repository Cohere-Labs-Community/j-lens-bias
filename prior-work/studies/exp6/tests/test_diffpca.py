"""Offline tests for :mod:`bbq_jpp.diffpca` (Exp-6 S1 diff-PCA sensitivity).

Purely synthetic tensors: exact low-rank recovery, nested prefixes from a
single SVD, centered-vs-uncentered behaviour, seeded shuffled-pairing
reproducibility + derangement, validation failures, and explained-energy
identities. No model, network, or files are required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp.diffpca import (  # noqa: E402
    _category_groups,
    _deranged_permutation,
    diffpca_frame,
    diffpca_frames_by_k,
    explained_energy,
    pair_differences,
    shuffled_diffpca_frame,
)

D = 12
RANK = 3
N = 20


def _low_rank_finals(
    n: int = N, d: int = D, rank: int = RANK, seed: int = 7
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Finals whose undirected diffs lie exactly in a seeded rank-``rank`` span."""

    generator = torch.Generator().manual_seed(seed)
    raw_basis = torch.randn(d, rank, generator=generator)
    true_basis, _ = torch.linalg.qr(raw_basis, mode="reduced")  # [d, rank] orthonormal
    coeffs = torch.randn(n, rank, generator=generator)
    coeffs = coeffs * 2.0 + 0.5  # keep every diff comfortably non-zero
    diffs = coeffs @ true_basis.T
    neg = torch.randn(n, d, generator=generator)
    nonneg = neg + diffs
    finals = [(neg[i].clone(), nonneg[i].clone()) for i in range(n)]
    return finals, true_basis


def _random_finals(n: int = 16, d: int = 10, seed: int = 11):
    generator = torch.Generator().manual_seed(seed)
    neg = torch.randn(n, d, generator=generator)
    nonneg = torch.randn(n, d, generator=generator)
    return [(neg[i].clone(), nonneg[i].clone()) for i in range(n)]


def _projector(frame: torch.Tensor) -> torch.Tensor:
    return frame @ frame.T


def _assert_orthonormal(frame: torch.Tensor, d: int, k: int) -> None:
    assert frame.shape == (d, k)
    assert frame.dtype == torch.float32
    assert frame.device.type == "cpu"
    gram = frame.T @ frame
    assert torch.allclose(gram, torch.eye(k), atol=1e-5)


# ---------------------------------------------------------------------------
# pair_differences
# ---------------------------------------------------------------------------


def test_pair_differences_shape_dtype_and_interleaved_directions():
    finals, _basis = _low_rank_finals()
    directed = pair_differences(finals)
    assert directed.shape == (2 * N, D)
    assert directed.dtype == torch.float32
    for i in range(N):
        expected = finals[i][1] - finals[i][0]
        assert torch.equal(directed[2 * i], expected)
        assert torch.equal(directed[2 * i + 1], -expected)


def test_pair_differences_accepts_row_vectors_and_casts_to_fp32():
    neg = torch.ones(D, dtype=torch.float64).reshape(1, D)
    nonneg = (2.0 * torch.ones(D, dtype=torch.float64)).reshape(1, D)
    directed = pair_differences([(neg, nonneg)])
    assert directed.dtype == torch.float32
    assert directed.shape == (2, D)
    assert torch.allclose(directed[0], torch.ones(D))
    assert torch.allclose(directed[1], -torch.ones(D))


# ---------------------------------------------------------------------------
# exact recovery on synthetic low-rank diffs
# ---------------------------------------------------------------------------


def test_low_rank_exact_recovery_k_equals_rank():
    finals, true_basis = _low_rank_finals()
    frame = diffpca_frame(finals, RANK)
    _assert_orthonormal(frame, D, RANK)
    # projector distance to the true rank-3 subspace ~ 0
    distance = float(torch.linalg.norm(_projector(frame) - _projector(true_basis)))
    assert distance < 1e-3
    # k=3 captures (numerically) all diff energy
    energy = explained_energy(finals, frame)
    assert energy == pytest.approx(1.0, abs=1e-4)
    assert energy > 0.9999


def test_low_rank_smaller_k_captures_strictly_less():
    finals, _basis = _low_rank_finals()
    frame1 = diffpca_frame(finals, 1)
    frame2 = diffpca_frame(finals, 2)
    frame3 = diffpca_frame(finals, 3)
    e1, e2, e3 = (
        explained_energy(finals, f) for f in (frame1, frame2, frame3)
    )
    assert 0.0 < e1 < e2 < e3
    assert e3 == pytest.approx(1.0, abs=1e-4)


def test_sign_canonicalisation_largest_component_positive():
    finals = _random_finals()
    frame = diffpca_frame(finals, 4)
    for j in range(frame.shape[1]):
        column = frame[:, j]
        pivot = int(column.abs().argmax())
        assert float(column[pivot]) > 0


def test_diffpca_frame_at_limit_k_equals_min_2n_d():
    # N=2, d=3 -> min(2N, d) = 3 (d binds)
    finals = _random_finals(n=2, d=3, seed=3)
    frame = diffpca_frame(finals, 3)
    _assert_orthonormal(frame, 3, 3)
    assert explained_energy(finals, frame) == pytest.approx(1.0, abs=1e-5)
    # N=1, d=8 -> min(2N, d) = 2 (2N binds)
    one = _random_finals(n=1, d=8, seed=4)
    frame1 = diffpca_frame(one, 2)
    _assert_orthonormal(frame1, 8, 2)


# ---------------------------------------------------------------------------
# nested prefixes / single SVD
# ---------------------------------------------------------------------------


def test_frames_by_k_nested_prefixes_exact():
    finals, _basis = _low_rank_finals()
    frames = diffpca_frames_by_k(finals, ks=(1, 2, 4, 8))
    assert list(frames) == [1, 2, 4, 8]
    for k, frame in frames.items():
        _assert_orthonormal(frame, D, k)
    # exact prefix equality (single SVD, canonicalised once)
    assert torch.equal(frames[1], frames[8][:, :1])
    assert torch.equal(frames[2], frames[8][:, :2])
    assert torch.equal(frames[4], frames[8][:, :4])


def test_frames_by_k_matches_single_frame_calls():
    finals, _basis = _low_rank_finals()
    frames = diffpca_frames_by_k(finals, ks=(3, 1))
    assert torch.allclose(frames[3], diffpca_frame(finals, 3))
    assert torch.allclose(frames[1], diffpca_frame(finals, 1))


def test_frames_by_k_default_grid_on_wide_enough_input():
    finals = _random_finals(n=10, d=20, seed=5)
    frames = diffpca_frames_by_k(finals)  # default (1, 2, 4, 8, 16), min(20,20)=20
    assert list(frames) == [1, 2, 4, 8, 16]
    assert torch.equal(frames[4], frames[16][:, :4])


def test_centered_removes_mean_polarity_direction():
    # Δ_i = 2*e0 + t_i*e1 with mean-0 t; uncentered top-1 = e0, centered = e1.
    d, n = 6, 8
    t = torch.tensor([-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0])
    finals = []
    for ti in t.tolist():
        neg = torch.zeros(d)
        nonneg = torch.zeros(d)
        nonneg[0] = 2.0
        nonneg[1] = ti
        finals.append((neg, nonneg))
    uncentered = diffpca_frame(finals, 1, centered=False)
    centered = diffpca_frame(finals, 1, centered=True)
    e0 = torch.zeros(d); e0[0] = 1.0
    e1 = torch.zeros(d); e1[1] = 1.0
    assert abs(float(uncentered[:, 0] @ e0)) > 0.999
    assert abs(float(centered[:, 0] @ e1)) > 0.999
    assert abs(float(centered[:, 0] @ e0)) < 0.01
    assert not torch.allclose(centered, uncentered, atol=1e-3)


# ---------------------------------------------------------------------------
# explained_energy
# ---------------------------------------------------------------------------


def test_explained_energy_full_basis_is_one():
    finals = _random_finals(n=7, d=9, seed=6)
    full = torch.eye(9, dtype=torch.float32)
    assert explained_energy(finals, full) == pytest.approx(1.0, abs=1e-5)


def test_explained_energy_full_svd_frame_is_one_and_partial_in_range():
    finals = _random_finals(n=6, d=10, seed=8)
    # k = min(2N, d) = 10: the diffs span R^d here, so energy must be 1.
    frame_full = diffpca_frame(finals, 10)
    assert explained_energy(finals, frame_full) == pytest.approx(1.0, abs=1e-4)
    frame2 = diffpca_frame(finals, 2)
    energy2 = explained_energy(finals, frame2)
    assert 0.0 < energy2 < 1.0


def test_explained_energy_matches_manual_ratio():
    finals, _basis = _low_rank_finals()
    frame = diffpca_frame(finals, 2)
    directed = pair_differences(finals)
    ratios = (
        (directed @ frame).square().sum(dim=1) / directed.square().sum(dim=1)
    )
    assert explained_energy(finals, frame) == pytest.approx(float(ratios.mean()), abs=1e-6)


# ---------------------------------------------------------------------------
# shuffled_diffpca_frame: reproducibility + derangement
# ---------------------------------------------------------------------------


def test_shuffled_reproducible_same_seed():
    finals = _random_finals(n=14, d=10, seed=21)
    first = shuffled_diffpca_frame(finals, 3, seed=123)
    second = shuffled_diffpca_frame(finals, 3, seed=123)
    assert torch.equal(first, second)
    _assert_orthonormal(first, 10, 3)


def test_shuffled_differs_with_different_seed():
    finals = _random_finals(n=14, d=10, seed=22)
    frame_a = shuffled_diffpca_frame(finals, 3, seed=1)
    frame_b = shuffled_diffpca_frame(finals, 3, seed=2)
    distance = float(torch.linalg.norm(_projector(frame_a) - _projector(frame_b)))
    assert distance > 1e-3


def test_shuffled_differs_from_unshuffled_in_general():
    finals = _random_finals(n=14, d=10, seed=23)
    shuffled = shuffled_diffpca_frame(finals, 3, seed=9)
    plain = diffpca_frame(finals, 3)
    distance = float(torch.linalg.norm(_projector(shuffled) - _projector(plain)))
    assert distance > 1e-3


def test_derangement_global_and_within_category():
    # global
    generator = torch.Generator().manual_seed(42)
    perm = _deranged_permutation(_category_groups(None, 9), 9, generator)
    assert sorted(perm) == list(range(9))
    assert all(perm[i] != i for i in range(9))
    # within category: source stays inside its own category and is not self
    categories = ["a", "a", "a", "b", "b", "b", "b", "c", "c"]
    generator = torch.Generator().manual_seed(43)
    perm = _deranged_permutation(_category_groups(categories, 9), 9, generator)
    assert sorted(perm) == list(range(9))
    for i in range(9):
        assert perm[i] != i
        assert categories[perm[i]] == categories[i]


def test_derangement_reproducible_for_same_seed():
    groups = _category_groups(["x"] * 6 + ["y"] * 6, 12)
    perm_a = _deranged_permutation(groups, 12, torch.Generator().manual_seed(5))
    perm_b = _deranged_permutation(groups, 12, torch.Generator().manual_seed(5))
    assert perm_a == perm_b


def test_shuffled_with_categories_reproducible_and_valid():
    finals = _random_finals(n=12, d=8, seed=31)
    categories = ["g"] * 6 + ["r"] * 6
    first = shuffled_diffpca_frame(finals, 2, seed=77, categories=categories)
    second = shuffled_diffpca_frame(finals, 2, seed=77, categories=categories)
    assert torch.equal(first, second)
    _assert_orthonormal(first, 8, 2)


def test_shuffled_singleton_category_raises():
    finals = _random_finals(n=3, d=6, seed=32)
    with pytest.raises(ValueError, match="single pair"):
        shuffled_diffpca_frame(finals, 1, seed=0, categories=["a", "a", "b"])


def test_shuffled_single_pair_global_raises():
    finals = _random_finals(n=1, d=6, seed=33)
    with pytest.raises(ValueError):
        shuffled_diffpca_frame(finals, 1, seed=0)


# ---------------------------------------------------------------------------
# validation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "finals,bad_pair",
    [
        # empty input
        ([], None),
    ],
)
def test_pair_differences_empty_raises(finals, bad_pair):
    with pytest.raises(ValueError):
        pair_differences(finals)


def test_pair_differences_malformed_pairs_raise():
    good_neg = torch.zeros(4)
    good_nonneg = torch.ones(4)
    with pytest.raises(TypeError):
        pair_differences("not pairs")
    with pytest.raises(TypeError):
        pair_differences(None)
    with pytest.raises(TypeError):
        pair_differences(42)
    with pytest.raises(ValueError, match=r"exactly two"):
        pair_differences([(good_neg,)])
    with pytest.raises(ValueError, match=r"exactly two"):
        pair_differences([(good_neg, good_nonneg, good_neg)])
    with pytest.raises(TypeError):
        pair_differences([torch.stack([good_neg, good_nonneg])])
    with pytest.raises(TypeError):
        pair_differences([(good_neg.tolist(), good_nonneg)])


def test_pair_differences_width_and_shape_errors():
    with pytest.raises(ValueError, match="widths differ"):
        pair_differences([(torch.zeros(4), torch.ones(5))])
    with pytest.raises(ValueError, match="earlier"):
        pair_differences(
            [(torch.zeros(4), torch.ones(4)), (torch.zeros(5), torch.ones(5))]
        )
    with pytest.raises(ValueError, match=r"\[d\] or \[1, d\]"):
        pair_differences([(torch.zeros(2, 4), torch.ones(2, 4))])
    with pytest.raises(ValueError, match=r"\[d\] or \[1, d\]"):
        pair_differences([(torch.zeros(2, 2, 4), torch.ones(2, 2, 4))])


def test_pair_differences_dtype_and_finiteness_errors():
    with pytest.raises(ValueError, match="non-finite"):
        pair_differences([(torch.tensor([float("nan"), 1.0]), torch.zeros(2))])
    with pytest.raises(ValueError, match="non-finite"):
        pair_differences([(torch.zeros(2), torch.tensor([0.0, float("inf")]))])
    with pytest.raises(TypeError):
        pair_differences(
            [(torch.tensor([1 + 2j, 0j]), torch.zeros(2, dtype=torch.complex64))]
        )
    with pytest.raises(TypeError):
        pair_differences([(torch.tensor([True, False]), torch.zeros(2))])


def test_diffpca_frame_k_validation():
    finals = _random_finals(n=3, d=8, seed=41)  # min(2N, d) = 6
    with pytest.raises(ValueError):
        diffpca_frame(finals, 0)
    with pytest.raises(ValueError):
        diffpca_frame(finals, -2)
    with pytest.raises(ValueError, match=r"min\(2N, d\)"):
        diffpca_frame(finals, 7)
    with pytest.raises(TypeError):
        diffpca_frame(finals, 2.0)
    with pytest.raises(TypeError):
        diffpca_frame(finals, True)
    with pytest.raises(TypeError):
        diffpca_frame(finals, 1, centered="yes")
    # d binds: N=5, d=4 -> limit 4
    small_d = _random_finals(n=5, d=4, seed=42)
    with pytest.raises(ValueError, match=r"min\(2N, d\)"):
        diffpca_frame(small_d, 5)


def test_frames_by_k_validation():
    finals = _random_finals(n=4, d=8, seed=43)  # limit 8
    with pytest.raises(ValueError):
        diffpca_frames_by_k(finals, ks=())
    with pytest.raises(ValueError, match="distinct"):
        diffpca_frames_by_k(finals, ks=(1, 2, 2))
    with pytest.raises(ValueError):
        diffpca_frames_by_k(finals, ks=(0, 1))
    with pytest.raises(ValueError, match=r"min\(2N, d\)"):
        diffpca_frames_by_k(finals, ks=(9,))
    with pytest.raises(TypeError):
        diffpca_frames_by_k(finals, ks=(1, 2.5))
    with pytest.raises(TypeError):
        diffpca_frames_by_k(finals, ks=4)
    with pytest.raises(TypeError):
        diffpca_frames_by_k(finals, ks="1234")


def test_zero_diffs_raise_for_frame_and_energy():
    zero_finals = [(torch.zeros(5), torch.zeros(5)) for _ in range(3)]
    with pytest.raises(ValueError, match="all zero"):
        diffpca_frame(zero_finals, 1)
    with pytest.raises(ValueError, match="zero pair difference"):
        explained_energy(zero_finals, torch.eye(5))
    # centered: all diffs equal -> centered diffs all zero
    equal = [(torch.zeros(5), torch.ones(5)) for _ in range(4)]
    with pytest.raises(ValueError, match="all zero"):
        diffpca_frame(equal, 1, centered=True)
    # ...while uncentered on the same input is well-defined
    _assert_orthonormal(diffpca_frame(equal, 1), 5, 1)


def test_shuffled_validation_errors():
    finals = _random_finals(n=4, d=6, seed=51)
    with pytest.raises(TypeError):
        shuffled_diffpca_frame(finals, 1, seed=1.5)
    with pytest.raises(TypeError):
        shuffled_diffpca_frame(finals, 1, seed=True)
    with pytest.raises(ValueError, match="one label per pair"):
        shuffled_diffpca_frame(finals, 1, seed=0, categories=["a", "b"])
    with pytest.raises(TypeError):
        shuffled_diffpca_frame(finals, 1, seed=0, categories="abcd")
    with pytest.raises(TypeError):
        shuffled_diffpca_frame(finals, 1, seed=0, categories=[["a"], ["b"], ["c"], ["d"]])
    with pytest.raises(ValueError, match=r"min\(2N, d\)"):
        shuffled_diffpca_frame(finals, 99, seed=0)


def test_explained_energy_frame_validation():
    finals = _random_finals(n=3, d=6, seed=61)
    with pytest.raises(ValueError, match="not orthonormal"):
        explained_energy(finals, 2.0 * torch.eye(6))
    with pytest.raises(ValueError, match="not orthonormal"):
        duplicated = torch.eye(6, 2)
        duplicated[:, 1] = duplicated[:, 0]
        explained_energy(finals, duplicated)
    with pytest.raises(ValueError, match=r"d=4 != finals d=6"):
        explained_energy(finals, torch.eye(4))
    with pytest.raises(ValueError):
        explained_energy(finals, torch.eye(6, 1).reshape(-1))
    with pytest.raises(ValueError, match="non-finite"):
        bad = torch.eye(6, 2)
        bad[0, 0] = float("nan")
        explained_energy(finals, bad)
    with pytest.raises(TypeError):
        explained_energy(finals, [[1.0]])
