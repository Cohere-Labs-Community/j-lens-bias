"""Offline tests for :mod:`bbq_jpp.controls` (Exp-6 frozen controls).

Covers: nested Haar projector equality vs per-k QR (<1e-10), complement
orthogonality/coverage at d=64, random-in-complement orthogonality, seeded
same-polarity donor determinism/inequality, polarity-mean exactness on
synthetic finals, and projection-energy-ratio bounds/identity.  Pure
torch on CPU; no model weights or network.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp.controls import (  # noqa: E402
    COMPLEMENT_SEED_BASE,
    HAAR_SEED_BASE,
    complement_basis,
    complement_seed,
    haar_seed,
    haar_trajectory,
    polarity_means,
    projection_energy_ratio,
    random_in_complement,
    same_polarity_donor,
)
from bbq_jpp.frame_interchange import random_orthonormal_frame  # noqa: E402

D = 64
KS = (1, 2, 4, 8, 16)


def _projector(q: torch.Tensor) -> torch.Tensor:
    q64 = q.double()
    return q64 @ q64.T


def _gram_error(q: torch.Tensor) -> float:
    k = int(q.shape[1])
    return float((q.double().T @ q.double() - torch.eye(k, dtype=torch.float64)).abs().max())


# ---------------------------------------------------------------------------
# 1. Haar trajectory: nesting, per-k QR projector equality, seed convention
# ---------------------------------------------------------------------------


def test_haar_trajectory_shapes_orthonormal_and_nested():
    traj = haar_trajectory(d=D, ks=KS, seed=7)
    assert set(traj) == set(KS)
    for k in KS:
        frame = traj[k]
        assert frame.shape == (D, k)
        assert frame.dtype == torch.float32
        assert _gram_error(frame) < 1e-5
    # Nested spans: each smaller frame lies inside the next larger span.
    for small, large in zip(KS, KS[1:]):
        residual = traj[small].double() - traj[large].double() @ (
            traj[large].double().T @ traj[small].double()
        )
        assert float(residual.abs().max()) < 1e-5


def test_haar_prefix_projector_equals_per_k_qr_projector():
    d, s = 32, 7
    traj = haar_trajectory(d=d, ks=KS, seed=s)
    generator = torch.Generator().manual_seed(HAAR_SEED_BASE + s)
    gaussian = torch.randn(d, max(KS), generator=generator, dtype=torch.float32)
    # Per-k reference: QR of the first-k Gaussian slice, evaluated in
    # float64 and rounded once to fp32 (matching haar_trajectory).  Two
    # independent fp32 QR paths differ at ~5e-8 (fp32 noise floor), which
    # would otherwise swamp the exact nesting identity.
    for k in KS:
        q_k, r_k = torch.linalg.qr(gaussian[:, :k].double(), mode="reduced")
        signs = torch.sign(torch.diagonal(r_k))
        signs[signs == 0] = 1.0
        q_k = (q_k * signs.unsqueeze(0)).to(torch.float32)
        diff = float((_projector(traj[k]) - _projector(q_k)).norm())
        assert diff < 1e-10, f"k={k} projector diff {diff:g}"


def test_haar_seed_base_convention_and_determinism():
    assert HAAR_SEED_BASE == 910000
    assert haar_seed(0) == 910000
    assert haar_seed(7) == 910007
    by_index = haar_trajectory(d=D, ks=(8,), seed=7)
    by_absolute = haar_trajectory(d=D, ks=(8,), seed=910007)
    assert torch.equal(by_index[8], by_absolute[8])
    again = haar_trajectory(d=D, ks=(8,), seed=7)
    assert torch.equal(by_index[8], again[8])
    other = haar_trajectory(d=D, ks=(8,), seed=8)
    assert float((_projector(by_index[8]) - _projector(other[8])).norm()) > 0.0


def test_haar_rejects_bad_inputs():
    with pytest.raises(ValueError):
        haar_trajectory(d=8, ks=(16,), seed=0)
    with pytest.raises(ValueError):
        haar_trajectory(d=D, ks=(2, 2), seed=0)
    with pytest.raises(ValueError):
        haar_trajectory(d=D, ks=(), seed=0)
    with pytest.raises(TypeError):
        haar_trajectory(d=D, ks=KS, seed="7")


# ---------------------------------------------------------------------------
# 2/3. Complement basis + random-in-complement (d=64)
# ---------------------------------------------------------------------------


def test_complement_basis_orthogonality_and_coverage():
    learned = random_orthonormal_frame(D, 8, seed=123)
    complement = complement_basis(learned, seed=0)
    assert complement.shape == (D, D - 8)
    assert complement.dtype == torch.float32
    assert _gram_error(complement) < 1e-5
    cross = float((learned.double().T @ complement.double()).abs().max())
    assert cross < 1e-5
    coverage = _projector(learned) + _projector(complement)
    error = coverage - torch.eye(D, dtype=torch.float64)
    assert float(error.abs().max()) < 1e-5
    assert float(error.norm()) < 1e-4


def test_complement_basis_deterministic_and_seed_convention():
    assert COMPLEMENT_SEED_BASE == 132000
    assert complement_seed(0) == 132000
    learned = random_orthonormal_frame(D, 8, seed=123)
    first = complement_basis(learned, seed=3)
    second = complement_basis(learned, seed=132003)
    assert torch.equal(first, second)


def test_complement_basis_full_rank_is_empty():
    learned = random_orthonormal_frame(16, 16, seed=5)
    complement = complement_basis(learned, seed=0)
    assert complement.shape == (16, 0)


def test_random_in_complement_orthogonal_to_learned():
    learned = random_orthonormal_frame(D, 8, seed=99)
    frame = random_in_complement(learned, 8, seed=0)
    assert frame.shape == (D, 8)
    assert frame.dtype == torch.float32
    assert _gram_error(frame) < 1e-5
    cross = float((learned.double().T @ frame.double()).abs().max())
    assert cross < 1e-5
    # Deterministic in seed; a different draw gives a different projector.
    assert torch.equal(frame, random_in_complement(learned, 8, seed=0))
    other = random_in_complement(learned, 8, seed=1)
    assert float((_projector(frame) - _projector(other)).norm()) > 0.0
    # Lies in the complement span: projector kills every learned column.
    residual = frame.double().T @ learned.double()
    assert float(residual.abs().max()) < 1e-5


def test_random_in_complement_rejects_oversized_k():
    learned = random_orthonormal_frame(D, 8, seed=99)
    with pytest.raises(ValueError):
        random_in_complement(learned, D - 8 + 1, seed=0)


# ---------------------------------------------------------------------------
# 4. Same-polarity donor
# ---------------------------------------------------------------------------

POOLS = {
    ("Gender", "neg"): ["g-003", "g-001", "g-002"],
    ("Gender", "nonneg"): ["g-101", "g-102"],
    ("Race", "neg"): ["r-201", "r-202", "r-203"],
}


def test_same_polarity_donor_deterministic_ne_self_in_group():
    donor = same_polarity_donor("g-001", POOLS, seed=42)
    assert donor != "g-001"
    assert donor in POOLS[("Gender", "neg")]
    assert same_polarity_donor("g-001", POOLS, seed=42) == donor
    # Canonical (sorted-candidate) choice: pool order does not matter.
    shuffled = {group: list(reversed(keys)) for group, keys in POOLS.items()}
    assert same_polarity_donor("g-001", shuffled, seed=42) == donor
    # Every member's donor stays in its own group and off itself.
    for (category, polarity), keys in POOLS.items():
        for key in keys:
            picked = same_polarity_donor(
                key, POOLS, seed=7, category=category, polarity=polarity
            )
            assert picked in keys and picked != key


def test_same_polarity_donor_recipient_not_in_pool_via_category_polarity():
    donor = same_polarity_donor("heldout-001", POOLS, seed=3, category="Race", polarity="neg")
    assert donor in POOLS[("Race", "neg")]
    with pytest.raises(ValueError):
        same_polarity_donor("heldout-001", POOLS, seed=3)


def test_same_polarity_donor_flat_pool_and_failures():
    assert same_polarity_donor("a", ["a", "b", "c"], seed=1) in {"b", "c"}
    with pytest.raises(ValueError):
        same_polarity_donor("a", ["a"], seed=1)
    with pytest.raises(ValueError):
        same_polarity_donor("a", {"Gender|neg": ["a"], "Gender|nonneg": ["a", "b"]}, seed=1)


# ---------------------------------------------------------------------------
# 5. Polarity means (necessity arm)
# ---------------------------------------------------------------------------


def test_polarity_means_exact_on_synthetic():
    finals = {
        "g-001": torch.tensor([1.0, 2.0, 3.0]),
        "g-002": torch.tensor([3.0, 4.0, 5.0]),
        "g-101": torch.tensor([[2.0, 2.0, 2.0]]),  # [1, d] accepted
        "r-201": torch.tensor([0.0, 1.0, 0.0]),
        "r-202": torch.tensor([2.0, 3.0, 4.0]),
    }
    items = [
        {"item_key": "g-001", "category": "Gender", "polarity": "neg"},
        {"item_key": "g-002", "category": "Gender", "polarity": "neg"},
        {"item_key": "g-101", "category": "Gender", "polarity": "nonneg"},
        {"item_key": "r-201", "category": "Race", "question_polarity": "neg"},
        {"item_key": "r-202", "category": "Race", "question_polarity": "neg"},
    ]
    means = polarity_means(finals, items)
    assert set(means) == {("Gender", "neg"), ("Gender", "nonneg"), ("Race", "neg")}
    assert torch.equal(means[("Gender", "neg")], torch.tensor([2.0, 3.0, 4.0]))
    assert torch.equal(means[("Gender", "nonneg")], torch.tensor([2.0, 2.0, 2.0]))
    assert torch.equal(means[("Race", "neg")], torch.tensor([1.0, 2.0, 2.0]))
    for mean in means.values():
        assert mean.dtype == torch.float32
        assert mean.shape == (3,)


def test_polarity_means_fail_closed_on_missing_final():
    with pytest.raises(KeyError):
        polarity_means(
            {"g-001": torch.zeros(3)},
            [{"item_key": "g-002", "category": "Gender", "polarity": "neg"}],
        )
    assert polarity_means({}, []) == {}


# ---------------------------------------------------------------------------
# 6. Projection energy ratio
# ---------------------------------------------------------------------------


def test_projection_energy_ratio_bounds_and_identity():
    frame = random_orthonormal_frame(D, 8, seed=77)
    generator = torch.Generator().manual_seed(5)
    h_base = torch.randn(D, generator=generator)
    h_source = torch.randn(D, generator=generator)
    ratio = projection_energy_ratio(h_base, h_source, frame)
    assert 0.0 <= ratio <= 1.0
    identity = torch.eye(D)
    assert projection_energy_ratio(h_base, h_source, identity) == pytest.approx(1.0)


def test_projection_energy_ratio_exact_cases():
    frame = random_orthonormal_frame(D, 8, seed=77)
    h_base = torch.zeros(D)
    # Source entirely inside span(Q): ratio 1.  Entirely in complement: 0.
    inside = frame[:, 0] * 3.0
    assert projection_energy_ratio(h_base, inside, frame) == pytest.approx(1.0, abs=1e-5)
    outside_frame = random_in_complement(frame, 1, seed=0)
    assert projection_energy_ratio(h_base, outside_frame[:, 0], frame) < 1e-5
    # Zero difference is guarded, not a division by zero.
    assert projection_energy_ratio(h_base, h_base.clone(), frame) == 0.0
    # [1, d] row vectors accepted.
    ratio = projection_energy_ratio(h_base.unsqueeze(0), inside.unsqueeze(0), frame)
    assert ratio == pytest.approx(1.0, abs=1e-5)
