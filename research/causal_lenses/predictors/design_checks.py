"""Algebraic core checks for Methods A, B, C (§10) and behavioral decomposition (§11).

Implements:
  1. Method A 12-column linear and 39-column cross-lens interaction builders.
  2. Method C 24-column raw vs. de-duplicated 21-column linear feature builder, exact
     reconstruction of P, N, and positive/negative remainders, design rank & SVD effective
     rank / ridge DOF diagnostics, and zero-support column detection/dropping.
  3. §10.1 interaction MAE lower bound (with finite-precision correction) and §10.2 degree-<=2
     composite forecast and signed third finite difference tau.
  4. Method B pooled top-K vs. fixed per-path quota feature builders with deterministic
     tie-breaking, zero-padding, boundary-crossing logging, and exact synthetic additive-path
     reproduction of the §10 algebraic third-difference confound.
  5. §11 behavioral scoring identities (M, C, S, p(T) = M * C * S) and exact symmetric
     two-factor (C * S) and outer-product (M * C * S) change decompositions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

LENS_ORDER: tuple[str, ...] = ("J", "R", "J++")


@dataclass(frozen=True)
class DesignRankReport:
    """Numerical rank, SVD effective rank, and ridge effective DOF summary."""

    n_rows: int
    n_cols: int
    numerical_rank: int
    linear_dependencies: int
    effective_rank_svd: float
    condition_number: float
    singular_values: tuple[float, ...]
    rank_tolerance: float
    ridge_effective_dof: dict[float, float]


@dataclass(frozen=True)
class ZeroSupportReport:
    """Result of dropping identically zero-support columns on a training arm."""

    pruned_matrix: np.ndarray
    kept_columns: tuple[str, ...]
    dropped_columns: tuple[str, ...]
    max_abs_by_dropped: dict[str, float]
    rank_before: int
    rank_after: int


@dataclass(frozen=True)
class MethodCComparisonReport:
    """Comparison of Method C 24-column raw concatenation vs. 21-column de-duplicated basis."""

    x_24: np.ndarray
    cols_24: tuple[str, ...]
    x_21: np.ndarray
    cols_21: tuple[str, ...]
    rank_24: DesignRankReport
    rank_21: DesignRankReport
    max_write_residual_by_lens: dict[str, float]
    max_p_recon_err_by_lens: dict[str, float]
    max_n_recon_err_by_lens: dict[str, float]
    max_pos_rem_recon_err_by_lens: dict[str, float]
    max_neg_rem_recon_err_by_lens: dict[str, float]
    exact_reconstruction_passed: bool


@dataclass(frozen=True)
class MethodBExtractResult:
    """Single-edit signed neuron feature extraction result (pooled or fixed-quota)."""

    mode: str
    k: int
    pos_top_sum: float
    pos_rem_sum: float
    neg_top_sum: float
    neg_rem_sum: float
    pos_total: float
    neg_total: float
    abs_mass: float
    signed_total: float
    pos_top_ids: tuple[str, ...]
    neg_top_ids: tuple[str, ...]
    pos_top_slots: tuple[float, ...]
    neg_top_slots: tuple[float, ...]
    pos_top_paths: tuple[str, ...]
    neg_top_paths: tuple[str, ...]
    zero_padded_pos_slots: int
    zero_padded_neg_slots: int
    quotas: dict[str, int] | None = None

    @property
    def feature_vector(self) -> np.ndarray:
        return np.array(
            [self.pos_top_sum, self.pos_rem_sum, self.neg_top_sum, self.neg_rem_sum],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class BoundaryCrossingEvent:
    """Logged entry/exit across the rank-K boundary between two cells."""

    from_cell: str
    to_cell: str
    sign: str
    entered_ids: tuple[str, ...]
    exited_ids: tuple[str, ...]
    entered_paths: dict[str, str]
    exited_paths: dict[str, str]
    cross_path_displacement: bool


@dataclass(frozen=True)
class BehavioralState:
    """§11 behavioral probability factorization p(T) = M * C * S."""

    p_f: float
    p_g: float
    p_u: float
    target_key: str
    p_t: float
    mass_m: float
    raw_commitment_mc: float
    commitment_c: float | None
    preference_s: float | None
    q_t_cs: float | None
    q_u: float | None
    product_identity_err: float | None
    missing_reason: str | None


@dataclass(frozen=True)
class BehavioralChangeDecomposition:
    """§11 exact symmetric two-factor (C*S) and outer-product (M*C*S) change decomposition."""

    clean: BehavioralState
    edited: BehavioralState
    delta_p_t: float
    delta_m: float
    delta_c: float | None
    delta_s: float | None
    delta_q_t_cs: float | None
    # Conditional two-factor decomposition: delta(C*S) = C_bar * delta_S + S_bar * delta_C
    cond_preference_term: float | None
    cond_commitment_term: float | None
    cond_decomposition_err: float | None
    # Outer-product decomposition: delta(M*(C*S)) = Q_bar * delta_M + M_bar * delta(C*S)
    outer_mass_term: float | None
    outer_cond_term: float | None
    # Expanded 3-term exact decomposition of delta p(T):
    #   Q_bar * delta_M + M_bar * S_bar * delta_C + M_bar * C_bar * delta_S
    raw_mass_term: float | None
    raw_commitment_term: float | None
    raw_preference_term: float | None
    raw_decomposition_err: float | None
    valid: bool
    invalid_reason: str | None


def build_method_a_12_features(
    cell_bits: Sequence[tuple[int, int, int]],
    projected_components: Mapping[str, Mapping[str, np.ndarray]],
    *,
    lenses: tuple[str, ...] = LENS_ORDER,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build Method A's 12 masked scalar features [a*G, b*E, c*S, a*b*GE] across 3 lenses."""
    bits = np.asarray(cell_bits, dtype=np.float64)
    if bits.ndim != 2 or bits.shape[1] != 3:
        raise ValueError(f"cell_bits must have shape (n, 3), got {bits.shape}")
    a, b, c = bits[:, 0], bits[:, 1], bits[:, 2]
    n = bits.shape[0]
    cols: list[np.ndarray] = []
    names: list[str] = []
    for lens in lenses:
        comp = projected_components[lens]
        g = np.asarray(comp["G"], dtype=np.float64).reshape(n)
        e = np.asarray(comp["E"], dtype=np.float64).reshape(n)
        s = np.asarray(comp["S"], dtype=np.float64).reshape(n)
        ge = np.asarray(comp["GE"], dtype=np.float64).reshape(n)
        cols.extend([a * g, b * e, c * s, (a * b) * ge])
        names.extend([f"A:{lens}:aG", f"A:{lens}:bE", f"A:{lens}:cS", f"A:{lens}:abGE"])
    return np.column_stack(cols), tuple(names)


def build_method_a_39_features(
    cell_bits: Sequence[tuple[int, int, int]],
    projected_components: Mapping[str, Mapping[str, np.ndarray]],
    *,
    lenses: tuple[str, ...] = LENS_ORDER,
    include_unsupported_abc: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build Method A's 39-coefficient model (12 linear + 27 cross-lens pair products).

    Optionally appends abc three-way products (GE * S) for testing the zero-support detector.
    """
    x12, names12 = build_method_a_12_features(cell_bits, projected_components, lenses=lenses)
    cols = [x12]
    names = list(names12)
    idx_map = {name: i for i, name in enumerate(names12)}

    for pair_tag, left_suffix, right_suffix in (
        ("ab_GxE", "aG", "bE"),
        ("ac_GxS", "aG", "cS"),
        ("bc_ExS", "bE", "cS"),
    ):
        for l1 in lenses:
            for l2 in lenses:
                v1 = x12[:, idx_map[f"A:{l1}:{left_suffix}"]]
                v2 = x12[:, idx_map[f"A:{l2}:{right_suffix}"]]
                cols.append((v1 * v2)[:, None])
                names.append(f"A39:{pair_tag}:{l1}x{l2}")

    if include_unsupported_abc:
        for l1 in lenses:
            for l2 in lenses:
                v1 = x12[:, idx_map[f"A:{l1}:abGE"]]
                v2 = x12[:, idx_map[f"A:{l2}:cS"]]
                cols.append((v1 * v2)[:, None])
                names.append(f"A_ABC:abc_GExS:{l1}x{l2}")

    return np.hstack(cols), tuple(names)


def analyze_design_matrix(
    x: np.ndarray,
    *,
    tol: float | None = None,
    ridge_lambdas: tuple[float, ...] = (0.0, 1e-4, 1e-2, 1.0, 10.0),
) -> DesignRankReport:
    """Compute numerical rank, SVD Shannon effective rank, condition number, and ridge DOF."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Design matrix must be 2D, got shape {arr.shape}")
    n_rows, n_cols = arr.shape
    sv = np.linalg.svd(arr, compute_uv=False)
    s_max = float(sv[0]) if sv.size > 0 else 0.0
    rank_tol = (
        float(tol)
        if tol is not None
        else float(max(n_rows, n_cols) * np.finfo(np.float64).eps * max(s_max, 1.0))
    )
    rank = int(np.sum(sv > rank_tol))
    pos_sv = sv[sv > rank_tol]
    if pos_sv.size == 0:
        erank = 0.0
        cond = float("inf")
    else:
        p = pos_sv / np.sum(pos_sv)
        erank = float(np.exp(-np.sum(p * np.log(p))))
        cond = float(pos_sv[0] / pos_sv[-1]) if rank == min(n_rows, n_cols) else float("inf")

    ridge_dof: dict[float, float] = {}
    sv_sq = sv * sv
    for lam in ridge_lambdas:
        if lam < 0.0:
            raise ValueError(f"ridge lambda must be >= 0, got {lam}")
        ridge_dof[float(lam)] = float(np.sum(sv_sq / (sv_sq + lam))) if lam > 0.0 else float(rank)

    return DesignRankReport(
        n_rows=n_rows,
        n_cols=n_cols,
        numerical_rank=rank,
        linear_dependencies=max(0, min(n_rows, n_cols) - rank),
        effective_rank_svd=erank,
        condition_number=cond,
        singular_values=tuple(float(v) for v in sv),
        rank_tolerance=rank_tol,
        ridge_effective_dof=ridge_dof,
    )


def detect_and_drop_zero_support_columns(
    x: np.ndarray,
    column_names: Sequence[str],
    *,
    tol: float = 1e-12,
) -> ZeroSupportReport:
    """Detect and drop columns identically zero on the training arm support (§10.2, §16)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(column_names):
        raise ValueError(
            f"column_names length ({len(column_names)}) does not match x shape {arr.shape}"
        )
    col_max = np.max(np.abs(arr), axis=0) if arr.shape[0] > 0 else np.zeros(arr.shape[1])
    keep_mask = col_max > tol
    kept_cols = tuple(name for name, keep in zip(column_names, keep_mask, strict=True) if keep)
    dropped_cols = tuple(
        name for name, keep in zip(column_names, keep_mask, strict=True) if not keep
    )
    dropped_max = {
        name: float(mx)
        for name, mx, keep in zip(column_names, col_max, keep_mask, strict=True)
        if not keep
    }
    pruned = arr[:, keep_mask]
    rank_before = analyze_design_matrix(arr).numerical_rank if arr.size > 0 else 0
    rank_after = analyze_design_matrix(pruned).numerical_rank if pruned.size > 0 else 0
    return ZeroSupportReport(
        pruned_matrix=pruned,
        kept_columns=kept_cols,
        dropped_columns=dropped_cols,
        max_abs_by_dropped=dropped_max,
        rank_before=rank_before,
        rank_after=rank_after,
    )


def build_method_c_24_and_21(
    method_a_12: np.ndarray,
    method_b_12: np.ndarray,
    *,
    lenses: tuple[str, ...] = LENS_ORDER,
    recon_atol: float = 1e-10,
    rank_tol: float | None = None,
) -> MethodCComparisonReport:
    """Build Method C's raw 24-col and de-duplicated 21-col matrices with exact algebra checks.

    For each lens l:
      - Method A contributes 4 columns [aG, bE, cS, abGE], whose sum is H_l.
      - Method B contributes 4 columns [B_{l,+}, R_{l,+}, B_{l,-}, R_{l,-}], with
        P_l = B_{l,+} + R_{l,+} >= 0, N_l = B_{l,-} + R_{l,-} <= 0, and U_l = P_l - N_l.
      - The 21-column basis retains all 12 Method A columns plus 3 columns per lens:
        (U_l, B_{l,+}, B_{l,-}), reconstructing:
            P_hat = (H_l + U_l) / 2, N_hat = (H_l - U_l) / 2,
            R_{l,+}_hat = P_hat - B_{l,+}, R_{l,-}_hat = N_hat - B_{l,-}.
    """
    a_mat = np.asarray(method_a_12, dtype=np.float64)
    b_mat = np.asarray(method_b_12, dtype=np.float64)
    n_lenses = len(lenses)
    expected_cols = 4 * n_lenses
    if a_mat.ndim != 2 or b_mat.ndim != 2:
        raise ValueError("method_a_12 and method_b_12 must be 2D matrices")
    if a_mat.shape != b_mat.shape or a_mat.shape[1] != expected_cols:
        raise ValueError(
            f"Expected both matrices to have shape (n, {expected_cols}), "
            f"got A={a_mat.shape}, B={b_mat.shape}"
        )

    a_names: list[str] = []
    b_names: list[str] = []
    c21_extra_cols: list[np.ndarray] = []
    c21_extra_names: list[str] = []

    max_write_res: dict[str, float] = {}
    max_p_err: dict[str, float] = {}
    max_n_err: dict[str, float] = {}
    max_pos_rem_err: dict[str, float] = {}
    max_neg_rem_err: dict[str, float] = {}

    for idx, lens in enumerate(lenses):
        sl = slice(4 * idx, 4 * (idx + 1))
        a_names.extend([f"A:{lens}:aG", f"A:{lens}:bE", f"A:{lens}:cS", f"A:{lens}:abGE"])
        b_names.extend(
            [f"B:{lens}:pos_top", f"B:{lens}:pos_rem", f"B:{lens}:neg_top", f"B:{lens}:neg_rem"]
        )

        h_l = np.sum(a_mat[:, sl], axis=1)
        pos_top = b_mat[:, 4 * idx]
        pos_rem = b_mat[:, 4 * idx + 1]
        neg_top = b_mat[:, 4 * idx + 2]
        neg_rem = b_mat[:, 4 * idx + 3]

        p_true = pos_top + pos_rem
        n_true = neg_top + neg_rem
        u_mass = p_true - n_true

        c21_extra_cols.extend([u_mass, pos_top, neg_top])
        c21_extra_names.extend(
            [f"C21:{lens}:abs_mass_U", f"C21:{lens}:pos_top", f"C21:{lens}:neg_top"]
        )

        p_hat = 0.5 * (h_l + u_mass)
        n_hat = 0.5 * (h_l - u_mass)
        pos_rem_hat = p_hat - pos_top
        neg_rem_hat = n_hat - neg_top

        max_write_res[lens] = float(np.max(np.abs((p_true + n_true) - h_l)))
        max_p_err[lens] = float(np.max(np.abs(p_hat - p_true)))
        max_n_err[lens] = float(np.max(np.abs(n_hat - n_true)))
        max_pos_rem_err[lens] = float(np.max(np.abs(pos_rem_hat - pos_rem)))
        max_neg_rem_err[lens] = float(np.max(np.abs(neg_rem_hat - neg_rem)))

    x_24 = np.hstack([a_mat, b_mat])
    cols_24 = tuple(a_names + b_names)
    x_21 = np.hstack([a_mat, np.column_stack(c21_extra_cols)])
    cols_21 = tuple(a_names + c21_extra_names)

    rank_24 = analyze_design_matrix(x_24, tol=rank_tol)
    rank_21 = analyze_design_matrix(x_21, tol=rank_tol)
    exact_ok = all(
        max(
            max_write_res[lens],
            max_p_err[lens],
            max_n_err[lens],
            max_pos_rem_err[lens],
            max_neg_rem_err[lens],
        )
        <= recon_atol
        for lens in lenses
    )
    return MethodCComparisonReport(
        x_24=x_24,
        cols_24=cols_24,
        x_21=x_21,
        cols_21=cols_21,
        rank_24=rank_24,
        rank_21=rank_21,
        max_write_residual_by_lens=max_write_res,
        max_p_recon_err_by_lens=max_p_err,
        max_n_recon_err_by_lens=max_n_err,
        max_pos_rem_recon_err_by_lens=max_pos_rem_err,
        max_neg_rem_recon_err_by_lens=max_neg_rem_err,
        exact_reconstruction_passed=exact_ok,
    )


def signed_third_difference(cell_values: Mapping[str, float]) -> float:
    """Compute signed third finite difference tau across all 8 factorial cells (§10.2)."""
    return float(
        cell_values["111"]
        - cell_values["110"]
        - cell_values["101"]
        - cell_values["011"]
        + cell_values["100"]
        + cell_values["010"]
        + cell_values["001"]
        - cell_values["000"]
    )


def degree2_composite_forecast(predicted_cells: Mapping[str, float]) -> float:
    """Compute §10.2 feasible degree-<=2 composite forecast y_hat_111^(<=2) from 6 predictions."""
    return float(
        predicted_cells["110"]
        + predicted_cells["101"]
        + predicted_cells["011"]
        - predicted_cells["100"]
        - predicted_cells["010"]
        - predicted_cells["001"]
    )


def interaction_mae_lower_bound(
    observed_contrast: float,
    predicted_contrast: float = 0.0,
    *,
    n_cells: int = 4,
    margin_eps: float = 0.0,
) -> float:
    """Conservative §10.1 lower bound MAE_N >= max(0, (|I(y) - I(y_hat)| - N * eps) / N)."""
    if n_cells <= 0:
        raise ValueError(f"n_cells must be positive, got {n_cells}")
    if margin_eps < 0.0:
        raise ValueError(f"margin_eps must be non-negative, got {margin_eps}")
    discrepancy = abs(float(observed_contrast) - float(predicted_contrast))
    return float(max(0.0, (discrepancy - n_cells * float(margin_eps)) / float(n_cells)))


def _select_top_k_signed(
    items: list[tuple[float, str, str]],
    *,
    k: int,
    positive: bool,
) -> tuple[float, float, tuple[str, ...], tuple[float, ...], tuple[str, ...], int]:
    """Deterministically rank positive or negative units, zero-padding if fewer than k exist."""
    if positive:
        eligible = [item for item in items if item[0] > 0.0]
        eligible.sort(key=lambda t: (-t[0], t[1]))
    else:
        eligible = [item for item in items if item[0] < 0.0]
        eligible.sort(key=lambda t: (t[0], t[1]))

    top = eligible[:k]
    rem = eligible[k:]
    pad_count = max(0, k - len(top))
    top_sum = float(sum(t[0] for t in top))
    rem_sum = float(sum(t[0] for t in rem))
    top_ids = tuple(t[1] for t in top)
    top_slots = tuple(float(t[0]) for t in top) + (0.0,) * pad_count
    top_paths = tuple(t[2] for t in top)
    return top_sum, rem_sum, top_ids, top_slots, top_paths, pad_count


def build_method_b_pooled_features(
    delta_scores: np.ndarray,
    path_labels: Sequence[str],
    neuron_ids: Sequence[str],
    *,
    k: int = 8,
) -> MethodBExtractResult:
    """Method B pooled top-K across routed + shared paths with deterministic tie-breaking."""
    scores = np.asarray(delta_scores, dtype=np.float64).ravel()
    if not (len(scores) == len(path_labels) == len(neuron_ids)):
        raise ValueError("delta_scores, path_labels, and neuron_ids must have equal length")
    if len(set(neuron_ids)) != len(neuron_ids):
        raise ValueError("neuron_ids must be unique for deterministic tie-breaking")
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    items = [
        (float(s), str(nid), str(path))
        for s, nid, path in zip(scores, neuron_ids, path_labels, strict=True)
    ]
    pos_top, pos_rem, pos_ids, pos_slots, pos_paths, pos_pad = _select_top_k_signed(
        items, k=k, positive=True
    )
    neg_top, neg_rem, neg_ids, neg_slots, neg_paths, neg_pad = _select_top_k_signed(
        items, k=k, positive=False
    )
    pos_total = pos_top + pos_rem
    neg_total = neg_top + neg_rem
    return MethodBExtractResult(
        mode="pooled",
        k=k,
        pos_top_sum=pos_top,
        pos_rem_sum=pos_rem,
        neg_top_sum=neg_top,
        neg_rem_sum=neg_rem,
        pos_total=pos_total,
        neg_total=neg_total,
        abs_mass=pos_total - neg_total,
        signed_total=pos_total + neg_total,
        pos_top_ids=pos_ids,
        neg_top_ids=neg_ids,
        pos_top_slots=pos_slots,
        neg_top_slots=neg_slots,
        pos_top_paths=pos_paths,
        neg_top_paths=neg_paths,
        zero_padded_pos_slots=pos_pad,
        zero_padded_neg_slots=neg_pad,
        quotas=None,
    )


def build_method_b_fixed_quota_features(
    delta_scores: np.ndarray,
    path_labels: Sequence[str],
    neuron_ids: Sequence[str],
    *,
    routed_pos_quota: int = 6,
    shared_pos_quota: int = 2,
    routed_neg_quota: int = 6,
    shared_neg_quota: int = 2,
) -> MethodBExtractResult:
    """Method B fixed per-path quota control preventing cross-path top-K displacement (§10)."""
    scores = np.asarray(delta_scores, dtype=np.float64).ravel()
    if not (len(scores) == len(path_labels) == len(neuron_ids)):
        raise ValueError("delta_scores, path_labels, and neuron_ids must have equal length")
    if len(set(neuron_ids)) != len(neuron_ids):
        raise ValueError("neuron_ids must be unique for deterministic tie-breaking")
    if min(routed_pos_quota, shared_pos_quota, routed_neg_quota, shared_neg_quota) < 0:
        raise ValueError("Per-path quotas must be non-negative")
    k_pos = routed_pos_quota + shared_pos_quota
    k_neg = routed_neg_quota + shared_neg_quota
    if k_pos != k_neg:
        raise ValueError(
            f"Positive total quota ({k_pos}) and negative total quota ({k_neg}) must match"
        )

    routed_items: list[tuple[float, str, str]] = []
    shared_items: list[tuple[float, str, str]] = []
    for s, nid, path in zip(scores, neuron_ids, path_labels, strict=True):
        if path == "routed":
            routed_items.append((float(s), str(nid), "routed"))
        elif path == "shared":
            shared_items.append((float(s), str(nid), "shared"))
        else:
            raise ValueError(f"Unsupported path label {path!r}; expected 'routed' or 'shared'")

    rp_top, rp_rem, rp_ids, rp_slots, rp_paths, rp_pad = _select_top_k_signed(
        routed_items, k=routed_pos_quota, positive=True
    )
    sp_top, sp_rem, sp_ids, sp_slots, sp_paths, sp_pad = _select_top_k_signed(
        shared_items, k=shared_pos_quota, positive=True
    )
    rn_top, rn_rem, rn_ids, rn_slots, rn_paths, rn_pad = _select_top_k_signed(
        routed_items, k=routed_neg_quota, positive=False
    )
    sn_top, sn_rem, sn_ids, sn_slots, sn_paths, sn_pad = _select_top_k_signed(
        shared_items, k=shared_neg_quota, positive=False
    )

    pos_top = rp_top + sp_top
    pos_rem = rp_rem + sp_rem
    neg_top = rn_top + sn_top
    neg_rem = rn_rem + sn_rem
    pos_total = pos_top + pos_rem
    neg_total = neg_top + neg_rem

    return MethodBExtractResult(
        mode="fixed_quota",
        k=k_pos,
        pos_top_sum=pos_top,
        pos_rem_sum=pos_rem,
        neg_top_sum=neg_top,
        neg_rem_sum=neg_rem,
        pos_total=pos_total,
        neg_total=neg_total,
        abs_mass=pos_total - neg_total,
        signed_total=pos_total + neg_total,
        pos_top_ids=rp_ids + sp_ids,
        neg_top_ids=rn_ids + sn_ids,
        pos_top_slots=rp_slots + sp_slots,
        neg_top_slots=rn_slots + sn_slots,
        pos_top_paths=rp_paths + sp_paths,
        neg_top_paths=rn_paths + sn_paths,
        zero_padded_pos_slots=rp_pad + sp_pad,
        zero_padded_neg_slots=rn_pad + sn_pad,
        quotas={
            "routed_pos": routed_pos_quota,
            "shared_pos": shared_pos_quota,
            "routed_neg": routed_neg_quota,
            "shared_neg": shared_neg_quota,
        },
    )


def log_boundary_crossings(
    extracts_by_cell: Mapping[str, MethodBExtractResult],
    *,
    transitions: Sequence[tuple[str, str]] | None = None,
) -> list[BoundaryCrossingEvent]:
    """Log every neuron entering/exiting the rank-K boundary across cell transitions (§10)."""
    if transitions is None:
        cells = list(extracts_by_cell.keys())
        # Default: compare shared-path toggle transitions (ab0 -> ab1) when all 8 cells exist
        if all(
            c in extracts_by_cell for c in ("000", "100", "010", "001", "110", "101", "011", "111")
        ):
            transitions = (
                ("000", "001"),
                ("100", "101"),
                ("010", "011"),
                ("110", "111"),
                ("001", "101"),
                ("001", "011"),
                ("101", "111"),
                ("011", "111"),
            )
        else:
            transitions = [(cells[i], cells[i + 1]) for i in range(len(cells) - 1)]

    events: list[BoundaryCrossingEvent] = []
    for c_from, c_to in transitions:
        r_from = extracts_by_cell[c_from]
        r_to = extracts_by_cell[c_to]
        for sign, ids_a, paths_a, ids_b, paths_b in (
            ("pos", r_from.pos_top_ids, r_from.pos_top_paths, r_to.pos_top_ids, r_to.pos_top_paths),
            ("neg", r_from.neg_top_ids, r_from.neg_top_paths, r_to.neg_top_ids, r_to.neg_top_paths),
        ):
            map_a = dict(zip(ids_a, paths_a, strict=True))
            map_b = dict(zip(ids_b, paths_b, strict=True))
            entered = tuple(sorted(set(ids_b) - set(ids_a)))
            exited = tuple(sorted(set(ids_a) - set(ids_b)))
            if not entered and not exited:
                continue
            entered_paths = {nid: map_b[nid] for nid in entered}
            exited_paths = {nid: map_a[nid] for nid in exited}
            cross_path = bool(
                entered_paths
                and exited_paths
                and set(entered_paths.values()) != set(exited_paths.values())
            )
            events.append(
                BoundaryCrossingEvent(
                    from_cell=c_from,
                    to_cell=c_to,
                    sign=sign,
                    entered_ids=entered,
                    exited_ids=exited,
                    entered_paths=entered_paths,
                    exited_paths=exited_paths,
                    cross_path_displacement=cross_path,
                )
            )
    return events


def reproduce_top_k_third_difference_confound() -> dict[str, Any]:
    """Exact synthetic additive-path tests reproducing the §10 third-difference confound.

    Case 1 (1-slot textbook example from §10 / REVIEW.md §2.3):
      routed(a, b) = a + b, shared(c) = 1.5 * c, K = 1.
      Total write is strictly additive (tau = 0.0).
      Pooled top-1 gives [0, 1, 1, 1.5, 2, 1.5, 1.5, 2] -> tau = +0.5 != 0.
      Fixed per-path quota (1, 0) or (0, 1) -> tau = 0.0.

    Case 2 (8-slot MoE example, K = 8):
      10 routed neurons depend solely on (a, b) and 4 shared neurons depend solely on c.
      Total positive mass & signed total have tau = 0.0 identically.
      Pooled top-8 exhibits nonzero tau and cross-path boundary displacements.
      Fixed per-path quota (6 routed, 2 shared) has tau = 0.0 identically.
    """
    cell_order = ("000", "100", "010", "001", "110", "101", "011", "111")

    # --- Case 1: exact 1-slot §10 textbook example ---
    pooled_1: dict[str, MethodBExtractResult] = {}
    quota_r1: dict[str, MethodBExtractResult] = {}
    quota_s1: dict[str, MethodBExtractResult] = {}
    for code in cell_order:
        a, b, c = int(code[0]), int(code[1]), int(code[2])
        scores = np.array([float(a + b), 1.5 * float(c)], dtype=np.float64)
        paths = ("routed", "shared")
        nids = ("routed_0", "shared_0")
        pooled_1[code] = build_method_b_pooled_features(scores, paths, nids, k=1)
        quota_r1[code] = build_method_b_fixed_quota_features(
            scores,
            paths,
            nids,
            routed_pos_quota=1,
            shared_pos_quota=0,
            routed_neg_quota=1,
            shared_neg_quota=0,
        )
        quota_s1[code] = build_method_b_fixed_quota_features(
            scores,
            paths,
            nids,
            routed_pos_quota=0,
            shared_pos_quota=1,
            routed_neg_quota=0,
            shared_neg_quota=1,
        )

    case1_pooled_vals = {c: pooled_1[c].pos_top_sum for c in cell_order}
    case1_total_vals = {c: pooled_1[c].signed_total for c in cell_order}
    case1_crossings = log_boundary_crossings(pooled_1)

    # --- Case 2: 8-slot MoE additive-path example ---
    pooled_8: dict[str, MethodBExtractResult] = {}
    quota_8: dict[str, MethodBExtractResult] = {}
    routed_base = np.array([2.4, 2.2, 2.0, 1.8, 1.6, 1.4, 1.2, 0.0, 0.2, 0.1], dtype=np.float64)
    shared_c = np.array([1.5, 1.3, 0.3, 0.2], dtype=np.float64)
    paths_8 = tuple(["routed"] * len(routed_base) + ["shared"] * len(shared_c))
    nids_8 = tuple(
        [f"r_{i:02d}" for i in range(len(routed_base))]
        + [f"s_{j:02d}" for j in range(len(shared_c))]
    )

    for code in cell_order:
        a, b, c = int(code[0]), int(code[1]), int(code[2])
        r_vec = routed_base.copy()
        # Routed slot 7 grows as (a + b), crossing shared_c[0]=1.5 at (a,b)=(1,1)
        r_vec[7] = float(a + b)
        s_vec = shared_c * float(c)
        scores8 = np.concatenate([r_vec, s_vec])
        pooled_8[code] = build_method_b_pooled_features(scores8, paths_8, nids_8, k=8)
        quota_8[code] = build_method_b_fixed_quota_features(
            scores8,
            paths_8,
            nids_8,
            routed_pos_quota=6,
            shared_pos_quota=2,
            routed_neg_quota=6,
            shared_neg_quota=2,
        )

    case2_crossings = log_boundary_crossings(pooled_8)
    return {
        "case1_1slot": {
            "pooled_pos_top_by_cell": case1_pooled_vals,
            "total_write_by_cell": case1_total_vals,
            "tau_total_write": signed_third_difference(case1_total_vals),
            "tau_pooled_top1": signed_third_difference(case1_pooled_vals),
            "tau_fixed_quota_routed1": signed_third_difference(
                {c: quota_r1[c].pos_top_sum for c in cell_order}
            ),
            "tau_fixed_quota_shared1": signed_third_difference(
                {c: quota_s1[c].pos_top_sum for c in cell_order}
            ),
            "cross_path_crossing_count": sum(
                1 for e in case1_crossings if e.cross_path_displacement
            ),
        },
        "case2_8slot": {
            "tau_total_write": signed_third_difference(
                {c: pooled_8[c].signed_total for c in cell_order}
            ),
            "tau_pos_total": signed_third_difference(
                {c: pooled_8[c].pos_total for c in cell_order}
            ),
            "tau_pooled_top8": signed_third_difference(
                {c: pooled_8[c].pos_top_sum for c in cell_order}
            ),
            "tau_fixed_quota_6_2": signed_third_difference(
                {c: quota_8[c].pos_top_sum for c in cell_order}
            ),
            "cross_path_crossing_count": sum(
                1 for e in case2_crossings if e.cross_path_displacement
            ),
            "boundary_events": len(case2_crossings),
        },
    }


def compute_behavioral_state(
    *,
    p_f: float,
    p_g: float,
    p_u: float,
    target_key: str,
    min_mass_support: float = 1e-12,
    min_commit_support: float = 1e-12,
) -> BehavioralState:
    """Compute exact §11 behavioral scoring quantities M, C, S and verify p(T) = M * C * S."""
    if min(p_f, p_g, p_u) < 0.0:
        raise ValueError(f"Probabilities must be non-negative, got ({p_f}, {p_g}, {p_u})")
    if target_key not in {"F", "G"}:
        raise ValueError(f"target_key must be 'F' or 'G', got {target_key!r}")

    p_t = float(p_f if target_key == "F" else p_g)
    mass_m = float(p_f + p_g + p_u)
    raw_mc = float(p_f + p_g)

    if mass_m < min_mass_support:
        return BehavioralState(
            p_f=float(p_f),
            p_g=float(p_g),
            p_u=float(p_u),
            target_key=target_key,
            p_t=p_t,
            mass_m=mass_m,
            raw_commitment_mc=raw_mc,
            commitment_c=None,
            preference_s=None,
            q_t_cs=None,
            q_u=None,
            product_identity_err=None,
            missing_reason=f"candidate_mass_below_support ({mass_m:.3e} < {min_mass_support:.3e})",
        )

    c_val = raw_mc / mass_m
    q_u = float(p_u) / mass_m
    q_t = p_t / mass_m

    if raw_mc < min_commit_support:
        return BehavioralState(
            p_f=float(p_f),
            p_g=float(p_g),
            p_u=float(p_u),
            target_key=target_key,
            p_t=p_t,
            mass_m=mass_m,
            raw_commitment_mc=raw_mc,
            commitment_c=c_val,
            preference_s=None,
            q_t_cs=q_t,
            q_u=q_u,
            product_identity_err=None,
            missing_reason=(
                f"raw_commitment_below_support ({raw_mc:.3e} < {min_commit_support:.3e})"
            ),
        )

    s_val = p_t / raw_mc
    prod_err = abs(p_t - (mass_m * c_val * s_val))
    return BehavioralState(
        p_f=float(p_f),
        p_g=float(p_g),
        p_u=float(p_u),
        target_key=target_key,
        p_t=p_t,
        mass_m=mass_m,
        raw_commitment_mc=raw_mc,
        commitment_c=c_val,
        preference_s=s_val,
        q_t_cs=c_val * s_val,
        q_u=q_u,
        product_identity_err=float(prod_err),
        missing_reason=None,
    )


def decompose_behavioral_change(
    clean: BehavioralState,
    edited: BehavioralState,
) -> BehavioralChangeDecomposition:
    """Exact §11 two-factor symmetric change decomposition of C*S and outer product M*(C*S)."""
    delta_p_t = edited.p_t - clean.p_t
    delta_m = edited.mass_m - clean.mass_m

    if (
        clean.commitment_c is None
        or clean.preference_s is None
        or clean.q_t_cs is None
        or edited.commitment_c is None
        or edited.preference_s is None
        or edited.q_t_cs is None
    ):
        reason = clean.missing_reason or edited.missing_reason or "undefined_ratio"
        return BehavioralChangeDecomposition(
            clean=clean,
            edited=edited,
            delta_p_t=delta_p_t,
            delta_m=delta_m,
            delta_c=None,
            delta_s=None,
            delta_q_t_cs=None,
            cond_preference_term=None,
            cond_commitment_term=None,
            cond_decomposition_err=None,
            outer_mass_term=None,
            outer_cond_term=None,
            raw_mass_term=None,
            raw_commitment_term=None,
            raw_preference_term=None,
            raw_decomposition_err=None,
            valid=False,
            invalid_reason=reason,
        )

    c0, s0, q0, m0 = clean.commitment_c, clean.preference_s, clean.q_t_cs, clean.mass_m
    c1, s1, q1, m1 = edited.commitment_c, edited.preference_s, edited.q_t_cs, edited.mass_m

    delta_c = c1 - c0
    delta_s = s1 - s0
    delta_q = q1 - q0

    c_bar = 0.5 * (c0 + c1)
    s_bar = 0.5 * (s0 + s1)
    q_bar = 0.5 * (q0 + q1)
    m_bar = 0.5 * (m0 + m1)

    # Exact symmetric two-factor identity: delta(C*S) = C_bar * delta_S + S_bar * delta_C
    cond_pref = c_bar * delta_s
    cond_comm = s_bar * delta_c
    cond_err = abs((cond_pref + cond_comm) - delta_q)

    # Exact symmetric outer-product identity: delta(M*Q) = Q_bar * delta_M + M_bar * delta_Q
    outer_mass = q_bar * delta_m
    outer_cond = m_bar * delta_q

    # Expanded exact 3-term decomposition of delta p(T):
    raw_mass = outer_mass
    raw_comm = m_bar * cond_comm
    raw_pref = m_bar * cond_pref
    raw_err = abs((raw_mass + raw_comm + raw_pref) - delta_p_t)

    return BehavioralChangeDecomposition(
        clean=clean,
        edited=edited,
        delta_p_t=float(delta_p_t),
        delta_m=float(delta_m),
        delta_c=float(delta_c),
        delta_s=float(delta_s),
        delta_q_t_cs=float(delta_q),
        cond_preference_term=float(cond_pref),
        cond_commitment_term=float(cond_comm),
        cond_decomposition_err=float(cond_err),
        outer_mass_term=float(outer_mass),
        outer_cond_term=float(outer_cond),
        raw_mass_term=float(raw_mass),
        raw_commitment_term=float(raw_comm),
        raw_preference_term=float(raw_pref),
        raw_decomposition_err=float(raw_err),
        valid=True,
        invalid_reason=None,
    )
