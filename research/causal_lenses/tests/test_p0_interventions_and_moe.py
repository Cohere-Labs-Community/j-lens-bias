"""P0 Mathematical Core: zero-strength, self-patch, 111/E3, MoE union-expert, E1 & E5."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from causal_lenses.experts.hybrids import (
    ALL_CELL_BITS,
    build_moe_factorial_writes,
    build_moe_hybrid_write,
)
from causal_lenses.interventions.base import Intervention, InterventionResult
from causal_lenses.interventions.identity import CanonicalInterventionSpec


class _LinearSteeringIntervention(Intervention):
    """Concrete local steering/ablation intervention exercising Intervention ABC contracts."""

    def __init__(self, spec: CanonicalInterventionSpec, direction: np.ndarray) -> None:
        self._spec = spec
        d = np.asarray(direction, dtype=np.float64)
        self._unit = d / np.linalg.norm(d)

    def canonical_spec(self) -> CanonicalInterventionSpec:
        return self._spec

    def apply_local_write(
        self,
        recipient_write: np.ndarray,
        donor_write: np.ndarray | None = None,
        *,
        strength: float = 1.0,
    ) -> InterventionResult:
        z_r = np.asarray(recipient_write, dtype=np.float64)
        if donor_write is not None:
            z_d = np.asarray(donor_write, dtype=np.float64)
            edited = z_r + float(strength) * (z_d - z_r)
        else:
            proj = float(np.dot(z_r, self._unit))
            edited = z_r - float(strength) * proj * self._unit
        disp = float(np.linalg.norm(edited - z_r))
        return InterventionResult(
            spec=self._spec,
            edited_write=edited,
            realized_displacement_l2=disp,
            metadata={"strength": float(strength)},
        )


def test_p0_zero_strength_self_patch_and_111_local_identity_in_nats() -> None:
    """Checks C-01, C-02, C-03: alpha=0, 000, recipient self-patch, 111 == donor == E3 full."""
    rng = np.random.default_rng(101)
    d = 32
    z_r = rng.normal(size=d)
    z_d = rng.normal(size=d)
    u_a = rng.normal(size=d)  # local readout u^T A_L

    spec_steer = CanonicalInterventionSpec(
        model_revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        layer=18,
        token_position=-1,
        donor_id="d1",
        recipient_id="r1",
        edit_type="steering",
        write_components=("inside_j",),
        split="discovery",
    )
    iv = _LinearSteeringIntervention(spec_steer, rng.normal(size=d))

    # 1. alpha=0 exact no-op (vector & margin nats)
    assert iv.validate_zero_strength_noop(z_r, donor_write=None, atol=1e-12) == 0.0
    res_zero = iv.apply_local_write(z_r, z_d, strength=0.0)
    assert res_zero.realized_displacement_l2 == 0.0
    assert abs(float(np.dot(u_a, res_zero.edited_write - z_r))) == 0.0

    # 2. Recipient self-patch (donor == recipient) -> zero vector & margin delta
    res_self = iv.apply_local_write(z_r, z_r, strength=1.0)
    assert res_self.realized_displacement_l2 == 0.0
    assert abs(float(np.dot(u_a, res_self.edited_write - z_r))) == 0.0

    # 3. MoE 000 == recipient, 111 == donor == direct E3 full write
    r_weights = {0: 0.55, 1: 0.45}
    d_weights = {1: 0.30, 2: 0.70}
    r_outs = {e: rng.normal(size=d) for e in (0, 1, 2)}
    d_outs = {e: rng.normal(size=d) for e in (0, 1, 2)}
    r_shared = rng.normal(size=d)
    d_shared = rng.normal(size=d)

    clean_r = 0.55 * r_outs[0] + 0.45 * r_outs[1] + r_shared
    clean_d = 0.30 * d_outs[1] + 0.70 * d_outs[2] + d_shared

    fac = build_moe_factorial_writes(
        recipient_weights=r_weights,
        donor_weights=d_weights,
        recipient_expert_outputs=r_outs,
        donor_expert_outputs=d_outs,
        recipient_shared=r_shared,
        donor_shared=d_shared,
    )
    assert np.max(np.abs(fac.writes["000"] - clean_r)) < 1e-14
    assert abs(float(np.dot(u_a, fac.writes["000"] - clean_r))) < 1e-14
    assert np.max(np.abs(fac.writes["111"] - clean_d)) < 1e-14
    assert abs(float(np.dot(u_a, fac.writes["111"] - clean_d))) < 1e-14

    # Self-patch factorial (donor == recipient) collapses all 8 cells to clean_r
    fac_self = build_moe_factorial_writes(
        recipient_weights=r_weights,
        donor_weights=r_weights,
        recipient_expert_outputs=r_outs,
        donor_expert_outputs=r_outs,
        recipient_shared=r_shared,
        donor_shared=r_shared,
    )
    for bits in ALL_CELL_BITS:
        assert np.max(np.abs(fac_self.writes[bits] - clean_r)) < 1e-14
        assert abs(float(np.dot(u_a, fac_self.writes[bits] - clean_r))) < 1e-14


def test_p0_moe_union_expert_eval_vs_intersection_truncation_failure() -> None:
    """Prove MoE hybrids MUST evaluate union experts (inactive experts at both inputs)."""
    rng = np.random.default_rng(202)
    d = 24
    # Recipient selects {0, 1, 2}; donor selects {2, 3, 4} -> intersection is ONLY {2}!
    r_weights = {0: 0.4, 1: 0.35, 2: 0.25}
    d_weights = {2: 0.2, 3: 0.5, 4: 0.3}
    union_ids = (0, 1, 2, 3, 4)

    # Distinct non-zero outputs for every expert in the union on both inputs
    r_outs_union = {e: rng.normal(loc=1.5, scale=0.8, size=d) for e in union_ids}
    d_outs_union = {e: rng.normal(loc=-1.2, scale=0.8, size=d) for e in union_ids}
    r_shared = rng.normal(size=d)
    d_shared = rng.normal(size=d)

    # 1. Union evaluation satisfies exact 000, 111, and degree-2 decomposition
    fac = build_moe_factorial_writes(
        recipient_weights=r_weights,
        donor_weights=d_weights,
        recipient_expert_outputs=r_outs_union,
        donor_expert_outputs=d_outs_union,
        recipient_shared=r_shared,
        donor_shared=d_shared,
    )
    z_donor_exact = sum(w * d_outs_union[e] for e, w in d_weights.items()) + d_shared
    assert np.allclose(fac.writes["111"], z_donor_exact, atol=1e-13)
    assert fac.third_difference_norm < 1e-13

    # 2. Naive intersection-only hybrid (dropping experts not active in recipient) corrupts 100/110
    def naive_intersection_hybrid(
        weights: dict[int, float], outs: dict[int, np.ndarray], shared: np.ndarray
    ) -> np.ndarray:
        inter = set(r_weights.keys()) & set(d_weights.keys())
        return sum((weights[e] * outs[e] for e in inter if e in weights), np.zeros(d)) + shared

    z_100_inter = naive_intersection_hybrid(d_weights, r_outs_union, r_shared)
    z_111_inter = naive_intersection_hybrid(d_weights, d_outs_union, d_shared)
    assert np.linalg.norm(z_100_inter - fac.writes["100"]) > 1.0
    assert np.linalg.norm(z_111_inter - z_donor_exact) > 1.0

    # 3. Omitting inactive donor experts {3, 4} from recipient_expert_outputs fails closed!
    r_outs_active_only = {e: r_outs_union[e] for e in r_weights}
    with pytest.raises(KeyError, match="missing from union expert_outputs"):
        build_moe_hybrid_write(
            router_weights=d_weights,
            expert_outputs=r_outs_active_only,
            shared_output=r_shared,
        )


def test_p0_e1_1d_full_removal_vs_2d_joint_in_out_removal_and_projector_identities() -> None:
    """Verify P^2 = P, d_in . d_out = 0, and 1D full-d != 2D joint (d_in, d_out) removal."""
    rng = np.random.default_rng(303)
    dim = 48
    rank = 12
    q_basis, _ = np.linalg.qr(rng.normal(size=(dim, rank)))
    proj_p = q_basis @ q_basis.T

    # 1. Orthogonal projector idempotency & symmetry
    assert np.max(np.abs(proj_p @ proj_p - proj_p)) < 1e-13
    assert np.max(np.abs(proj_p.T - proj_p)) < 1e-13

    # 2. Orthogonal split d = d_in + d_out with d_in . d_out == 0
    d_vec = rng.normal(size=dim)
    d_in = proj_p @ d_vec
    d_out = d_vec - d_in
    assert abs(float(np.dot(d_in, d_out))) < 1e-13
    assert np.allclose(d_in + d_out, d_vec, atol=1e-13)
    assert np.linalg.norm(d_in) > 0.1 and np.linalg.norm(d_out) > 0.1

    u_full = d_vec / np.linalg.norm(d_vec)
    u_in = d_in / np.linalg.norm(d_in)
    u_out = d_out / np.linalg.norm(d_out)
    assert abs(float(np.dot(u_in, u_out))) < 1e-13

    # 3. 1D full-d removal vs 2D joint (d_in, d_out) removal on arbitrary activation z
    z = rng.normal(size=dim)
    z_remove_1d = z - np.dot(z, u_full) * u_full
    z_remove_2d = z - np.dot(z, u_in) * u_in - np.dot(z, u_out) * u_out

    # Both kill the d_vec component, but 2D ALSO kills the orthogonal companion vector
    # v_comp = ||d_out|| u_in - ||d_in|| u_out in span(d_in, d_out)!
    v_comp = np.linalg.norm(d_out) * u_in - np.linalg.norm(d_in) * u_out
    v_comp /= np.linalg.norm(v_comp)
    assert abs(float(np.dot(v_comp, u_full))) < 1e-13
    assert abs(float(np.dot(z_remove_1d, u_full))) < 1e-13
    assert abs(float(np.dot(z_remove_2d, u_full))) < 1e-13
    assert abs(float(np.dot(z_remove_2d, v_comp))) < 1e-13

    # Exact analytical gap: z_remove_1d - z_remove_2d == (z . v_comp) * v_comp != 0!
    expected_diff = np.dot(z, v_comp) * v_comp
    assert np.allclose(z_remove_1d - z_remove_2d, expected_diff, atol=1e-13)
    assert np.linalg.norm(z_remove_1d - z_remove_2d) > 1e-3

    # Projector ranks differ strictly: rank(I - P_1D) == dim - 1 vs rank(I - P_2D) == dim - 2
    p_1d = np.outer(u_full, u_full)
    p_2d = np.outer(u_in, u_in) + np.outer(u_out, u_out)
    assert np.linalg.matrix_rank(np.eye(dim) - p_1d) == dim - 1
    assert np.linalg.matrix_rank(np.eye(dim) - p_2d) == dim - 2


def test_p0_e5_post_cast_displacement_forward_kl_dose_matching_and_selectivity_guard() -> None:
    """Verify E5 post-cast BF16 displacement, full-vocab KL, common support, & selectivity guard."""
    torch.manual_seed(505)
    z_clean = torch.randn(16, 64, dtype=torch.bfloat16)
    u = torch.randn(64, dtype=torch.float32)
    u = u / u.norm()
    alpha = 0.75

    # 1. Post-cast displacement MUST be measured AFTER casting back to working BF16 dtype
    intended_delta = -alpha * (z_clean.float() @ u).unsqueeze(-1) * u
    z_edited_bf16 = (z_clean.float() + intended_delta).to(torch.bfloat16)
    intended_l2 = intended_delta.norm(dim=-1)
    realized_post_cast_l2 = (z_edited_bf16.float() - z_clean.float()).norm(dim=-1)
    # Post-cast BF16 displacement differs slightly from pre-cast fp32 intended displacement
    assert torch.all(torch.isfinite(realized_post_cast_l2))
    assert float((realized_post_cast_l2 - intended_l2).abs().max().item()) > 0.0
    assert float((realized_post_cast_l2 - intended_l2).abs().max().item()) < 0.05

    # 2. Full-vocabulary forward KL: D_KL(p0 || p1) = sum p0 * (log p0 - log p1) >= 0
    logits_0 = torch.randn(16, 256, dtype=torch.float32)
    logits_1 = logits_0 + 0.15 * torch.randn(16, 256, dtype=torch.float32)
    lp0 = torch.log_softmax(logits_0, dim=-1)
    lp1 = torch.log_softmax(logits_1, dim=-1)
    kl_forward = (lp0.exp() * (lp0 - lp1)).sum(dim=-1)
    # Independent probability-space cross-check
    p0 = torch.softmax(logits_0, dim=-1)
    p1 = torch.softmax(logits_1, dim=-1)
    kl_indep = (p0 * (torch.log(p0.clamp_min(1e-30)) - torch.log(p1.clamp_min(1e-30)))).sum(dim=-1)
    assert torch.allclose(kl_forward, kl_indep, atol=1e-6)
    assert torch.all(kl_forward > 0.0)
    # Zero edit -> KL == 0
    kl_zero = (lp0.exp() * (lp0 - lp0)).sum(dim=-1)
    assert float(kl_zero.abs().max().item()) == 0.0

    # 3. Discovery-only common-support dose matching (monotone KL->alpha mapping)
    class DoseMatcher:
        def __init__(self, split: str) -> None:
            if split != "discovery":
                raise RuntimeError("E5 dose map MUST be fit strictly on discovery split!")
            self.support_min = 0.0
            self.support_max = 0.0
            self._kl_grid_a = np.array([])
            self._alpha_grid_a = np.array([])
            self._kl_grid_b = np.array([])
            self._alpha_grid_b = np.array([])

        def fit(
            self,
            alpha_a: np.ndarray,
            kl_a: np.ndarray,
            alpha_b: np.ndarray,
            kl_b: np.ndarray,
        ) -> tuple[float, float]:
            self._alpha_grid_a, self._kl_grid_a = alpha_a, kl_a
            self._alpha_grid_b, self._kl_grid_b = alpha_b, kl_b
            self.support_min = float(max(np.min(kl_a), np.min(kl_b)))
            self.support_max = float(min(np.max(kl_a), np.max(kl_b)))
            if self.support_min >= self.support_max:
                raise ValueError("Empty common KL support between compared methods!")
            return self.support_min, self.support_max

        def match_alpha_for_kl(self, target_kl: float) -> tuple[float, float]:
            if not (self.support_min <= target_kl <= self.support_max):
                raise ValueError(
                    f"target_kl={target_kl} lies outside common support "
                    f"[{self.support_min}, {self.support_max}]"
                )
            a_star = float(np.interp(target_kl, self._kl_grid_a, self._alpha_grid_a))
            b_star = float(np.interp(target_kl, self._kl_grid_b, self._alpha_grid_b))
            return a_star, b_star

    with pytest.raises(RuntimeError, match="strictly on discovery"):
        DoseMatcher(split="sealed_confirmation")

    matcher = DoseMatcher(split="discovery")
    alphas = np.linspace(0.0, 2.0, 21)
    kl_method_a = 0.02 * alphas**2  # [0.0, 0.08]
    kl_method_b = 0.005 + 0.015 * alphas**2  # [0.005, 0.065]
    lo, hi = matcher.fit(alphas, kl_method_a, alphas, kl_method_b)
    assert lo == pytest.approx(0.005)
    assert hi == pytest.approx(0.065)
    a_s, b_s = matcher.match_alpha_for_kl(0.04)
    assert 0.0 < a_s < 2.0 and 0.0 < b_s < 2.0
    with pytest.raises(ValueError, match="outside common support"):
        matcher.match_alpha_for_kl(0.075)

    # 4. Unstable selectivity-denominator suppression
    def safe_selectivity_ratio(
        target_effect: float, collateral_kl: float, *, min_denom: float = 1e-4
    ) -> dict[str, float | str | None]:
        if not np.isfinite(collateral_kl) or abs(collateral_kl) < min_denom:
            return {
                "ratio": None,
                "suppressed_reason": (
                    f"unstable_denominator ({collateral_kl:.3e} < {min_denom:.3e})"
                ),
            }
        return {"ratio": float(target_effect / collateral_kl), "suppressed_reason": None}

    unstable = safe_selectivity_ratio(0.25, 1e-6, min_denom=1e-4)
    assert unstable["ratio"] is None
    assert "unstable_denominator" in str(unstable["suppressed_reason"])
    stable = safe_selectivity_ratio(0.25, 0.05, min_denom=1e-4)
    assert stable["ratio"] == pytest.approx(5.0)
    assert stable["suppressed_reason"] is None
