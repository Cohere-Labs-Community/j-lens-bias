"""§9.7 Within-expert / dense-MLP 200-seed orthogonal coordinate rotation engine.

Transforms post-activation coordinates via:
    a' = Q a,   W'_down = W_down Q^T   =>   W'_down a' == W_down a
using:
  - Seeded randomized Walsh-Hadamard transforms where dimension d is a power of 2, and
  - Mezzadri (2007) QR Haar-distributed orthogonal matrices otherwise.

Preserves exact layer writes while probing whether native neuron coordinates carry genuine
mechanistic structure beyond random orthogonal rotations (200 seeded bases per §9.7).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from causal_lenses.neurons.metrics import (
    RotationInvarianceReport,
    compute_signed_distribution_stats,
    verify_rotation_output_invariance,
)

DEFAULT_NUM_ROTATION_SEEDS: int = 200


def is_power_of_two(n: int) -> bool:
    """Return True iff n is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def fast_walsh_hadamard_transform(x: np.ndarray) -> np.ndarray:
    """Apply normalized orthogonal Walsh-Hadamard transform H_d / sqrt(d) along the last axis."""
    arr = np.asarray(x, dtype=np.float64).copy()
    d = arr.shape[-1]
    if not is_power_of_two(d):
        raise ValueError(f"Walsh-Hadamard transform requires power-of-2 dim, got {d}")
    h = 1
    while h < d:
        reshaped = arr.reshape(*arr.shape[:-1], d // (2 * h), 2, h)
        left = reshaped[..., 0, :].copy()
        right = reshaped[..., 1, :].copy()
        reshaped[..., 0, :] = left + right
        reshaped[..., 1, :] = left - right
        h *= 2
    return arr / np.sqrt(float(d))


def randomized_hadamard_matrix(
    dim: int,
    *,
    seed: int,
    rounds: int = 3,
) -> np.ndarray:
    """Construct exact seeded orthogonal randomized Hadamard matrix Q = (H D_r)...(H D_1).

    Requires dim to be a power of 2. Guarantees Q^T Q == I_dim to machine precision.
    """
    if not is_power_of_two(dim):
        raise ValueError(f"randomized_hadamard_matrix requires power-of-2 dim, got {dim}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    rng = np.random.default_rng(seed)
    # Apply Q = (H D_r) ... (H D_1) to I_dim column-by-column via row-wise FWHT on Q^T
    q_t = np.eye(dim, dtype=np.float64)
    for _ in range(rounds):
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=dim)
        q_t = fast_walsh_hadamard_transform(q_t * signs[None, :])
    return q_t.T


def haar_orthogonal_matrix(dim: int, *, seed: int) -> np.ndarray:
    """Sample an exact Haar-uniform orthogonal matrix Q in O(dim) via Mezzadri QR."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    diag_r = np.diag(r)
    signs = np.where(diag_r >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def sample_orthogonal_basis(
    dim: int,
    *,
    seed: int,
    hadamard_rounds: int = 3,
) -> tuple[np.ndarray, str]:
    """Sample deterministic orthogonal Q in O(dim): randomized Hadamard if pow2 else QR Haar."""
    if is_power_of_two(dim):
        return randomized_hadamard_matrix(dim, seed=seed, rounds=hadamard_rounds), (
            "randomized_hadamard"
        )
    return haar_orthogonal_matrix(dim, seed=seed), "qr_haar"


@dataclass(frozen=True)
class RotatedSeedResult:
    """Single-seed orthogonal coordinate rotation result and invariance check."""

    seed: int
    basis_kind: str
    rotated_activations: np.ndarray
    rotated_down_proj: np.ndarray
    invariance: RotationInvarianceReport
    rotated_signed_scores: np.ndarray | None
    rotated_cancellation: float | None
    rotated_concentration: float | None
    rotated_n_eff: float | None


@dataclass(frozen=True)
class MultiSeedRotationAudit:
    """Aggregate §9.7 verification report across num_seeds (default 200) orthogonal bases."""

    num_seeds: int
    dim: int
    basis_kind: str
    dtype_name: str
    all_passed: bool
    worst_max_abs_write_diff: float
    worst_rel_l2_write_diff: float
    worst_orthogonality_err: float
    native_cancellation: float | None
    rotated_cancellation_mean: float | None
    native_n_eff: float | None
    rotated_n_eff_mean: float | None
    per_seed_max_abs_diffs: tuple[float, ...]


class OrthogonalRotationEngine:
    """§9.7 200-seed orthogonal rotation engine for dense MLPs and within-expert MoE blocks."""

    def __init__(
        self,
        *,
        num_seeds: int = DEFAULT_NUM_ROTATION_SEEDS,
        base_seed: int = 0,
        hadamard_rounds: int = 3,
    ) -> None:
        if num_seeds < 1:
            raise ValueError(f"num_seeds must be >= 1, got {num_seeds}")
        self.num_seeds = int(num_seeds)
        self.base_seed = int(base_seed)
        self.hadamard_rounds = int(hadamard_rounds)

    def seed_for_index(self, seed_idx: int, *, expert_id: int = 0) -> int:
        """Deterministic collision-free seed for (seed_idx, expert_id)."""
        return int(self.base_seed + seed_idx * 100003 + expert_id * 997)

    def rotate_dense(
        self,
        activations: np.ndarray,
        down_proj: np.ndarray,
        *,
        seed_idx: int,
        lens_answer_vector: np.ndarray | None = None,
        work_dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
        atol: float = 1e-5,
    ) -> RotatedSeedResult:
        """Rotate dense MLP coordinates: a' = Q a, W' = W Q^T, verifying W' a' == W a."""
        a = np.asarray(activations, dtype=work_dtype)
        w = np.asarray(down_proj, dtype=work_dtype)
        dim = a.shape[-1]
        seed = self.seed_for_index(seed_idx, expert_id=0)
        q64, basis_kind = sample_orthogonal_basis(
            dim, seed=seed, hadamard_rounds=self.hadamard_rounds
        )
        q = q64.astype(work_dtype)

        ortho_err = float(
            np.max(np.abs(q.astype(np.float64).T @ q.astype(np.float64) - np.eye(dim)))
        )
        a_rot = a @ q.T
        w_rot = w @ q.T

        orig_write = a @ w.T
        rot_write = a_rot @ w_rot.T
        diff = rot_write.astype(np.float64) - orig_write.astype(np.float64)
        max_abs = float(np.max(np.abs(diff)))
        denom = float(np.linalg.norm(orig_write.astype(np.float64)))
        rel_l2 = float(np.linalg.norm(diff) / denom) if denom > 0.0 else max_abs
        invariance = RotationInvarianceReport(
            max_abs_write_diff=max_abs,
            rel_l2_write_diff=rel_l2,
            orthogonality_err=ortho_err,
            passed=(max_abs <= atol and ortho_err <= max(atol, 1e-5)),
        )

        rot_scores: np.ndarray | None = None
        rot_cancel: float | None = None
        rot_conc: float | None = None
        rot_neff: float | None = None
        if lens_answer_vector is not None:
            u_a = np.asarray(lens_answer_vector, dtype=np.float64).ravel()
            a_vec = a_rot.astype(np.float64).ravel()
            rot_scores = a_vec * (u_a @ w_rot.astype(np.float64))
            stats = compute_signed_distribution_stats(rot_scores)
            rot_cancel = stats.cancellation
            rot_conc = stats.concentration
            rot_neff = stats.n_eff

        return RotatedSeedResult(
            seed=seed,
            basis_kind=basis_kind,
            rotated_activations=a_rot,
            rotated_down_proj=w_rot,
            invariance=invariance,
            rotated_signed_scores=rot_scores,
            rotated_cancellation=rot_cancel,
            rotated_concentration=rot_conc,
            rotated_n_eff=rot_neff,
        )

    def rotate_moe_within_experts(
        self,
        *,
        expert_activations: Mapping[int, np.ndarray],
        expert_down_projs: Mapping[int, np.ndarray],
        routing_weights: Mapping[int, float],
        seed_idx: int,
        shared_activation: np.ndarray | None = None,
        shared_down_proj: np.ndarray | None = None,
        shared_gate: float = 1.0,
        work_dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
        atol: float = 1e-5,
    ) -> dict[str, Any]:
        """Independently rotate coordinates within each expert and shared path, fixing routing."""
        rot_exp_acts: dict[int, np.ndarray] = {}
        rot_exp_downs: dict[int, np.ndarray] = {}
        basis_kinds: dict[str, str] = {}
        max_err = 0.0
        max_ortho_err = 0.0

        orig_total: np.ndarray | None = None
        rot_total: np.ndarray | None = None

        for eid in sorted(expert_activations.keys()):
            a = np.asarray(expert_activations[eid], dtype=work_dtype).ravel()
            w = np.asarray(expert_down_projs[eid], dtype=work_dtype)
            dim = a.shape[0]
            seed = self.seed_for_index(seed_idx, expert_id=eid + 1)
            q64, bkind = sample_orthogonal_basis(
                dim, seed=seed, hadamard_rounds=self.hadamard_rounds
            )
            q = q64.astype(work_dtype)
            ortho_err = float(
                np.max(np.abs(q.astype(np.float64).T @ q.astype(np.float64) - np.eye(dim)))
            )
            a_r = a @ q.T
            w_r = w @ q.T
            rot_exp_acts[eid] = a_r
            rot_exp_downs[eid] = w_r
            basis_kinds[f"expert_{eid}"] = bkind

            orig_e = (w @ a).astype(np.float64)
            rot_e = (w_r @ a_r).astype(np.float64)
            max_err = max(max_err, float(np.max(np.abs(rot_e - orig_e))))
            max_ortho_err = max(max_ortho_err, ortho_err)

            p_e = float(routing_weights.get(eid, 0.0))
            orig_total = p_e * orig_e if orig_total is None else orig_total + p_e * orig_e
            rot_total = p_e * rot_e if rot_total is None else rot_total + p_e * rot_e

        rot_shared_act: np.ndarray | None = None
        rot_shared_down: np.ndarray | None = None
        if shared_activation is not None and shared_down_proj is not None:
            a_s = np.asarray(shared_activation, dtype=work_dtype).ravel()
            w_s = np.asarray(shared_down_proj, dtype=work_dtype)
            dim_s = a_s.shape[0]
            seed_s = self.seed_for_index(seed_idx, expert_id=99991)
            q64_s, bkind_s = sample_orthogonal_basis(
                dim_s, seed=seed_s, hadamard_rounds=self.hadamard_rounds
            )
            q_s = q64_s.astype(work_dtype)
            ortho_s = float(
                np.max(np.abs(q_s.astype(np.float64).T @ q_s.astype(np.float64) - np.eye(dim_s)))
            )
            rot_shared_act = a_s @ q_s.T
            rot_shared_down = w_s @ q_s.T
            basis_kinds["shared"] = bkind_s
            orig_s = (w_s @ a_s).astype(np.float64)
            rot_s = (rot_shared_down @ rot_shared_act).astype(np.float64)
            max_err = max(max_err, float(np.max(np.abs(rot_s - orig_s))))
            max_ortho_err = max(max_ortho_err, ortho_s)
            orig_total = (
                shared_gate * orig_s if orig_total is None else orig_total + shared_gate * orig_s
            )
            rot_total = (
                shared_gate * rot_s if rot_total is None else rot_total + shared_gate * rot_s
            )

        assert orig_total is not None and rot_total is not None
        total_write_err = float(np.max(np.abs(rot_total - orig_total)))
        max_err = max(max_err, total_write_err)
        return {
            "seed_idx": seed_idx,
            "rotated_expert_activations": rot_exp_acts,
            "rotated_expert_down_projs": rot_exp_downs,
            "rotated_shared_activation": rot_shared_act,
            "rotated_shared_down_proj": rot_shared_down,
            "basis_kinds": basis_kinds,
            "max_abs_write_diff": max_err,
            "total_write_max_abs_diff": total_write_err,
            "max_orthogonality_err": max_ortho_err,
            "passed": bool(max_err <= atol and max_ortho_err <= max(atol, 1e-5)),
        }

    def run_dense_multi_seed_audit(
        self,
        activations: np.ndarray,
        down_proj: np.ndarray,
        *,
        lens_answer_vector: np.ndarray | None = None,
        work_dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
        atol: float = 1e-5,
    ) -> MultiSeedRotationAudit:
        """Run all num_seeds (default 200) orthogonal rotations and audit output invariance."""
        a = np.asarray(activations, dtype=work_dtype)
        w = np.asarray(down_proj, dtype=work_dtype)
        dim = a.shape[-1]
        basis_kind = "randomized_hadamard" if is_power_of_two(dim) else "qr_haar"

        native_cancel: float | None = None
        native_neff: float | None = None
        if lens_answer_vector is not None:
            u_a = np.asarray(lens_answer_vector, dtype=np.float64).ravel()
            native_scores = a.astype(np.float64).ravel() * (u_a @ w.astype(np.float64))
            ns = compute_signed_distribution_stats(native_scores)
            native_cancel = ns.cancellation
            native_neff = ns.n_eff

        worst_abs = 0.0
        worst_rel = 0.0
        worst_ortho = 0.0
        all_passed = True
        diffs: list[float] = []
        rot_cancels: list[float] = []
        rot_neffs: list[float] = []

        for idx in range(self.num_seeds):
            res = self.rotate_dense(
                a,
                w,
                seed_idx=idx,
                lens_answer_vector=lens_answer_vector,
                work_dtype=work_dtype,
                atol=atol,
            )
            diffs.append(res.invariance.max_abs_write_diff)
            worst_abs = max(worst_abs, res.invariance.max_abs_write_diff)
            worst_rel = max(worst_rel, res.invariance.rel_l2_write_diff)
            worst_ortho = max(worst_ortho, res.invariance.orthogonality_err)
            all_passed = all_passed and res.invariance.passed
            if res.rotated_cancellation is not None:
                rot_cancels.append(res.rotated_cancellation)
            if res.rotated_n_eff is not None:
                rot_neffs.append(res.rotated_n_eff)

        return MultiSeedRotationAudit(
            num_seeds=self.num_seeds,
            dim=dim,
            basis_kind=basis_kind,
            dtype_name=str(np.dtype(work_dtype)),
            all_passed=all_passed,
            worst_max_abs_write_diff=worst_abs,
            worst_rel_l2_write_diff=worst_rel,
            worst_orthogonality_err=worst_ortho,
            native_cancellation=native_cancel,
            rotated_cancellation_mean=(float(np.mean(rot_cancels)) if rot_cancels else None),
            native_n_eff=native_neff,
            rotated_n_eff_mean=(float(np.mean(rot_neffs)) if rot_neffs else None),
            per_seed_max_abs_diffs=tuple(diffs),
        )


__all__ = [
    "DEFAULT_NUM_ROTATION_SEEDS",
    "MultiSeedRotationAudit",
    "OrthogonalRotationEngine",
    "RotatedSeedResult",
    "fast_walsh_hadamard_transform",
    "haar_orthogonal_matrix",
    "is_power_of_two",
    "randomized_hadamard_matrix",
    "sample_orthogonal_basis",
    "verify_rotation_output_invariance",
]
