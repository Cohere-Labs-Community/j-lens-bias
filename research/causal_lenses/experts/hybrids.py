"""Exact §10 Method A 8-cell MoE local hybrid writes and finite-difference decomposition."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

ALL_CELL_BITS: tuple[str, ...] = ("000", "100", "010", "001", "110", "101", "011", "111")
SINGLES_ONLY_CELL_BITS: tuple[str, ...] = ("100", "010", "001")
DISCOVERY_TRAIN_CELL_BITS: tuple[str, ...] = ("100", "010", "001", "110", "101", "011")
SEALED_CELL_BITS: str = "111"


@dataclass(frozen=True)
class MoEFactorialWrites:
    """Complete 8-cell local writes z_abc and Method A finite differences delta_G, E, S, GE."""

    writes: dict[str, np.ndarray]
    delta_g: np.ndarray
    delta_e: np.ndarray
    delta_s: np.ndarray
    delta_ge: np.ndarray
    additive_face_residual_gs: float
    additive_face_residual_es: float
    third_difference_norm: float


def build_moe_hybrid_write(
    *,
    router_weights: dict[int, float],
    expert_outputs: dict[int, np.ndarray],
    shared_output: np.ndarray,
    routed_norm_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    shared_norm_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Construct local write z_abc = norm_R(sum_e p_e(x_a) f_e(x_b)) + norm_S(s(x_c)).

    Evaluates over all active experts in router_weights; raises KeyError if any active
    expert was not evaluated on the target input (preventing intersection-only truncation).
    """
    shared = np.asarray(shared_output, dtype=np.float64)
    routed_sum = np.zeros_like(shared, dtype=np.float64)
    for expert_id, weight in router_weights.items():
        if weight == 0.0:
            continue
        if expert_id not in expert_outputs:
            raise KeyError(
                f"Active expert {expert_id} missing from union expert_outputs; "
                "all union experts must be evaluated at both inputs (§10)."
            )
        routed_sum = routed_sum + float(weight) * np.asarray(
            expert_outputs[expert_id], dtype=np.float64
        )
    if routed_norm_fn is not None:
        routed_sum = np.asarray(routed_norm_fn(routed_sum), dtype=np.float64)
    shared_term = (
        np.asarray(shared_norm_fn(shared), dtype=np.float64)
        if shared_norm_fn is not None
        else shared
    )
    return routed_sum + shared_term


def build_moe_factorial_writes(
    *,
    recipient_weights: dict[int, float],
    donor_weights: dict[int, float],
    recipient_expert_outputs: dict[int, np.ndarray],
    donor_expert_outputs: dict[int, np.ndarray],
    recipient_shared: np.ndarray,
    donor_shared: np.ndarray,
    routed_norm_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    shared_norm_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> MoEFactorialWrites:
    """Construct all 8 local hybrid writes z_000..z_111 and Method A finite differences."""
    writes: dict[str, np.ndarray] = {}
    for code in ALL_CELL_BITS:
        a, b, c = int(code[0]), int(code[1]), int(code[2])
        w = donor_weights if a else recipient_weights
        f = donor_expert_outputs if b else recipient_expert_outputs
        s = donor_shared if c else recipient_shared
        writes[code] = build_moe_hybrid_write(
            router_weights=w,
            expert_outputs=f,
            shared_output=s,
            routed_norm_fn=routed_norm_fn,
            shared_norm_fn=shared_norm_fn,
        )

    delta_g = writes["100"] - writes["000"]
    delta_e = writes["010"] - writes["000"]
    delta_s = writes["001"] - writes["000"]
    delta_ge = writes["110"] - writes["100"] - writes["010"] + writes["000"]

    gs_face = writes["101"] - writes["100"] - writes["001"] + writes["000"]
    es_face = writes["011"] - writes["010"] - writes["001"] + writes["000"]
    third_diff = (
        writes["111"]
        - writes["110"]
        - writes["101"]
        - writes["011"]
        + writes["100"]
        + writes["010"]
        + writes["001"]
        - writes["000"]
    )
    return MoEFactorialWrites(
        writes=writes,
        delta_g=delta_g,
        delta_e=delta_e,
        delta_s=delta_s,
        delta_ge=delta_ge,
        additive_face_residual_gs=float(np.linalg.norm(gs_face)),
        additive_face_residual_es=float(np.linalg.norm(es_face)),
        third_difference_norm=float(np.linalg.norm(third_diff)),
    )
