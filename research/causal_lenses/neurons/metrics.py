"""Exact §9.1-9.4 and §9.7 signed-neuron reconstruction, cancellation, and rotation checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SignedDistributionStats:
    """Cancellation, concentration, and effective count N_eff (§9.4)."""

    total_signed: float
    total_abs: float
    cancellation: float | None
    concentration: float | None
    n_eff: float | None
    positive_fraction: float | None
    is_zero_mass: bool


@dataclass(frozen=True)
class RotationInvarianceReport:
    """Verification report for post-activation orthogonal rotation a' = Qa, W' = WQ^T (§9.7)."""

    max_abs_write_diff: float
    rel_l2_write_diff: float
    orthogonality_err: float
    passed: bool


def compute_signed_distribution_stats(
    scores: np.ndarray, *, zero_tol: float = 1e-15
) -> SignedDistributionStats:
    """Compute §9.4 cancellation, concentration, and N_eff, reporting zero-mass separately."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    total_signed = float(np.sum(s))
    total_abs = float(np.sum(np.abs(s)))
    if total_abs <= zero_tol:
        return SignedDistributionStats(
            total_signed=0.0,
            total_abs=0.0,
            cancellation=None,
            concentration=None,
            n_eff=None,
            positive_fraction=None,
            is_zero_mass=True,
        )
    cancellation = float(1.0 - abs(total_signed) / total_abs)
    concentration = float(np.sum(s * s) / (total_abs * total_abs))
    n_eff = float(1.0 / concentration) if concentration > 0.0 else None
    pos_frac = float(np.sum(np.maximum(s, 0.0)) / total_abs)
    return SignedDistributionStats(
        total_signed=total_signed,
        total_abs=total_abs,
        cancellation=cancellation,
        concentration=concentration,
        n_eff=n_eff,
        positive_fraction=pos_frac,
        is_zero_mass=False,
    )


def verify_neuron_write_reconstruction(
    effective_activations: np.ndarray,
    down_proj: np.ndarray,
    native_write: np.ndarray,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> dict[str, float | bool]:
    """Verify sum_i b_i w_i == native_write (§9.1 / §16)."""
    b = np.asarray(effective_activations, dtype=np.float64).ravel()
    w = np.asarray(down_proj, dtype=np.float64)
    z = np.asarray(native_write, dtype=np.float64).ravel()
    if w.shape != (z.shape[0], b.shape[0]):
        raise ValueError(f"Expected down_proj shape {(z.shape[0], b.shape[0])}, got {w.shape}")
    reconstructed = w @ b
    diff = reconstructed - z
    max_abs = float(np.max(np.abs(diff)))
    z_norm = float(np.linalg.norm(z))
    rel_l2 = float(np.linalg.norm(diff) / z_norm) if z_norm > 0.0 else max_abs
    passed = bool(np.allclose(reconstructed, z, rtol=rtol, atol=atol))
    return {
        "max_abs_err": max_abs,
        "rel_l2_err": rel_l2,
        "passed": passed,
    }


def apply_orthogonal_neuron_rotation(
    activations: np.ndarray,
    down_proj: np.ndarray,
    ortho_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply post-activation orthogonal transform a' = Q a, W'_down = W_down Q^T (§9.7)."""
    a = np.asarray(activations, dtype=np.float64)
    w = np.asarray(down_proj, dtype=np.float64)
    q = np.asarray(ortho_matrix, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != q.shape[1] or q.shape[1] != a.shape[-1]:
        raise ValueError(
            f"Incompatible orthogonal matrix shape {q.shape} for activations {a.shape}"
        )
    if w.shape[-1] != q.shape[1]:
        raise ValueError(f"Incompatible down_proj shape {w.shape} for orthogonal matrix {q.shape}")
    a_rot = a @ q.T
    w_rot = w @ q.T
    return a_rot, w_rot


def verify_rotation_output_invariance(
    activations: np.ndarray,
    down_proj: np.ndarray,
    ortho_matrix: np.ndarray,
    *,
    atol: float = 1e-10,
) -> RotationInvarianceReport:
    """Verify W'_down a' == W_down a and Q^T Q == I (§9.7 / §16)."""
    a = np.asarray(activations, dtype=np.float64)
    w = np.asarray(down_proj, dtype=np.float64)
    q = np.asarray(ortho_matrix, dtype=np.float64)
    ortho_err = float(np.max(np.abs(q.T @ q - np.eye(q.shape[0]))))
    a_rot, w_rot = apply_orthogonal_neuron_rotation(a, w, q)
    orig_write = a @ w.T
    rot_write = a_rot @ w_rot.T
    diff = rot_write - orig_write
    max_abs = float(np.max(np.abs(diff)))
    denom = float(np.linalg.norm(orig_write))
    rel_l2 = float(np.linalg.norm(diff) / denom) if denom > 0.0 else max_abs
    passed = ortho_err <= atol and max_abs <= atol
    return RotationInvarianceReport(
        max_abs_write_diff=max_abs,
        rel_l2_write_diff=rel_l2,
        orthogonality_err=ortho_err,
        passed=passed,
    )
