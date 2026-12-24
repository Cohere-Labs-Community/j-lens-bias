"""S1 diff-PCA sensitivity frames for Experiment 6 (frozen, mandatory).

Implements ``research/exp6/w1-14-das-feasibility.md`` §7.1 under the frozen
``research/exp6/SYNTHESIS-FREEZE.md`` §3 S1 ruling: difference-of-pairs PCA/SVD
top-k (uncentered by default) on captured final-colon vectors, reported as a
mandatory sensitivity curve alongside the primary gradient-DAS learner. S1
never promotes to a verdict; it only captures activation reconstruction (no
downstream Jacobian, no margins), so directions downstream ignores are wasted
budget and directions downstream amplifies are undervalued (w1-14 §7.1).

Input contract: ``finals`` is a sequence of ``N`` pairs
``(h_neg [d], h_nonneg [d])`` (each a ``[d]`` or ``[1, d]`` real tensor at the
same final-colon position). Orientation follows w1-14 §7:
``Δ_i = h_i^{nonneg} − h_i^{neg}``.

Ruling: directed diffs are interleaved per pair — row ``2i`` is ``Δ_i`` and
row ``2i+1`` is ``−Δ_i`` — why: the two interchange directions of a pair stay
adjacent, mirroring the bidirectional training/estimand (SYNTHESIS §1 R2);
cost if wrong: row order only, since uncentered SVD, expressed energy and the
centered variant below are invariant to row permutation.

Ruling: ``centered=True`` subtracts the mean of the *undirected* diffs
``Δ̄ = mean_i Δ_i`` before directed expansion — why: the mean of the directed
``[2N, d]`` stack is identically zero (``±Δ_i`` cancel), so centering after
expansion would be vacuous; w1-14 §7.1's centered sensitivity is about
removing the systematic polarity direction ``Δ̄`` from the ``Δ_i``; cost if
wrong: the centered frame differs from a literal directed-centering
implementation (which would equal the uncentered frame).

Ruling: ``shuffled_diffpca_frame`` deranges the *pairing* of nonneg finals
(preserving category when ``categories`` is given) and refits diff-PCA — why:
it is the cheap activation-space shuffled control for the S1 curve; cost if
wrong: it must never be read as the primary shuffled control. It is NOT the
frozen primary shuffled scheme of SYNTHESIS-FREEZE §3 ( gradient DAS on
continuous fixed-margin targets permuted at directed-example level within
category×condition with pair-exclusion derangement, i.e.
``das_train.permute_targets``); this module performs no margin permutation
and no gradient training.

Ruling: sign canonicalisation flips each singular vector so its
largest-|component| entry (first maximiser on ties) is positive — why: SVD
signs are arbitrary and must be deterministic across platforms/reruns for
committed frames to be comparable bit-for-bit; cost if wrong: none for any
projector/energy use, signs cancel there.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch

__all__ = [
    "diffpca_frame",
    "diffpca_frames_by_k",
    "explained_energy",
    "pair_differences",
    "shuffled_diffpca_frame",
]

_FRAME_TOL = 1e-4


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value)!r}")
    return bool(value)


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    return int(seed) % (2**63)


def _validate_k(k: Any, limit: int, name: str = "k") -> int:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"{name} must be an int")
    k = int(k)
    if k < 1:
        raise ValueError(f"{name} must be positive, got {k}")
    if k > limit:
        raise ValueError(
            f"{name} must be <= min(2N, d)={limit} for this input, got {k}"
        )
    return k


def _as_vector_fp32(value: Any, name: str) -> torch.Tensor:
    """Return one final vector as a detached CPU fp32 ``[d]`` tensor."""

    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a tensor, got {type(value)!r}")
    if value.is_complex() or value.dtype == torch.bool:
        raise TypeError(f"{name} must be a real numeric tensor")
    if value.dim() == 1:
        vector = value.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    elif value.dim() == 2 and int(value.shape[0]) == 1:
        vector = value.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    else:
        raise ValueError(
            f"{name} must have shape [d] or [1, d], got shape {tuple(value.shape)}"
        )
    if int(vector.shape[0]) < 1:
        raise ValueError(f"{name} must be non-empty with d >= 1")
    if not bool(torch.isfinite(vector).all()):
        raise ValueError(f"{name} contains non-finite values")
    return vector


def _stack_finals(
    finals: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate ``finals`` and return stacked ``(neg [N, d], nonneg [N, d])``."""

    if finals is None or isinstance(finals, (str, bytes)) or torch.is_tensor(finals):
        raise TypeError(
            "finals must be a sequence of (h_neg, h_nonneg) pairs, "
            f"got {type(finals)!r}"
        )
    if not isinstance(finals, Iterable):
        raise TypeError(
            "finals must be a sequence of (h_neg, h_nonneg) pairs, "
            f"got {type(finals)!r}"
        )
    pairs = list(finals)
    if not pairs:
        raise ValueError("finals must contain at least one pair")

    neg_rows: list[torch.Tensor] = []
    nonneg_rows: list[torch.Tensor] = []
    width: int | None = None
    for index, pair in enumerate(pairs):
        if torch.is_tensor(pair) or not isinstance(pair, (tuple, list)):
            raise TypeError(
                f"finals[{index}] must be a (h_neg, h_nonneg) tuple/list, "
                f"got {type(pair)!r}"
            )
        if len(pair) != 2:
            raise ValueError(
                f"finals[{index}] must contain exactly two vectors "
                f"(h_neg, h_nonneg), got {len(pair)}"
            )
        neg = _as_vector_fp32(pair[0], f"finals[{index}] h_neg")
        nonneg = _as_vector_fp32(pair[1], f"finals[{index}] h_nonneg")
        if int(neg.shape[0]) != int(nonneg.shape[0]):
            raise ValueError(
                f"finals[{index}] widths differ: h_neg d={int(neg.shape[0])} "
                f"!= h_nonneg d={int(nonneg.shape[0])}"
            )
        if width is None:
            width = int(neg.shape[0])
        elif int(neg.shape[0]) != width:
            raise ValueError(
                f"finals[{index}] width d={int(neg.shape[0])} != earlier d={width}"
            )
        neg_rows.append(neg)
        nonneg_rows.append(nonneg)
    return torch.stack(neg_rows, dim=0), torch.stack(nonneg_rows, dim=0)


def _undirected_diffs(
    neg: torch.Tensor, nonneg: torch.Tensor, *, centered: bool
) -> torch.Tensor:
    """Return ``Δ_i = h_nonneg_i − h_neg_i`` rows, optionally mean-centred."""

    diffs = nonneg - neg
    if centered:
        diffs = diffs - diffs.mean(dim=0, keepdim=True)
    return diffs


def _directed_from_undirected(undirected: torch.Tensor) -> torch.Tensor:
    """Interleave ``Δ_i, −Δ_i`` rows into a ``[2N, d]`` fp32 CPU tensor."""

    n, d = int(undirected.shape[0]), int(undirected.shape[1])
    directed = torch.empty((2 * n, d), dtype=torch.float32)
    directed[0::2] = undirected
    directed[1::2] = -undirected
    return directed.contiguous()


def _directed_diffs(
    finals: Any, *, centered: bool = False
) -> tuple[torch.Tensor, int, int]:
    """Validate inputs; return ``(directed [2N, d], N, d)``."""

    centered = _validate_bool(centered, "centered")
    neg, nonneg = _stack_finals(finals)
    undirected = _undirected_diffs(neg, nonneg, centered=centered)
    return _directed_from_undirected(undirected), int(neg.shape[0]), int(neg.shape[1])


# ---------------------------------------------------------------------------
# core SVD frame
# ---------------------------------------------------------------------------


def _canonicalise_signs(frame: torch.Tensor) -> torch.Tensor:
    """Flip each column so its largest-|component| entry is positive."""

    if int(frame.shape[1]) < 1:
        return frame
    pivot_index = frame.abs().argmax(dim=0)
    pivot_values = frame[pivot_index, torch.arange(int(frame.shape[1]))]
    signs = torch.where(pivot_values < 0, -1.0, 1.0).to(dtype=frame.dtype)
    return (frame * signs.unsqueeze(0)).contiguous()


def _top_singular_frame(directed: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k right singular vectors ``[d, k]`` of ``directed`` (one SVD)."""

    if float(torch.linalg.vector_norm(directed)) == 0.0:
        raise ValueError(
            "pair differences are all zero (after centering if requested): "
            "no diff-PCA direction is identifiable"
        )
    _u, _s, vh = torch.linalg.svd(directed, full_matrices=False)
    frame = vh[:k].transpose(0, 1)
    frame = _canonicalise_signs(frame)
    if not bool(torch.isfinite(frame).all()):
        raise ValueError("diff-PCA frame contains non-finite values")
    return frame.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def pair_differences(finals: Any) -> torch.Tensor:
    """Stack directed pair differences ``[2N, d]`` fp32 CPU from ``finals``.

    ``finals`` is a sequence of ``(h_neg [d], h_nonneg [d])`` pairs. For pair
    ``i`` with ``Δ_i = h_nonneg_i − h_neg_i``, row ``2i`` is ``Δ_i`` and row
    ``2i+1`` is ``−Δ_i`` (both interchange directions, interleaved). Fails
    closed on an empty/non-sequence input, a malformed pair, mismatched or
    non-finite widths/vectors, or complex/bool tensors.
    """

    directed, _n, _d = _directed_diffs(finals, centered=False)
    return directed


def diffpca_frame(
    finals: Any, k: int, *, centered: bool = False
) -> torch.Tensor:
    """Top-k diff-PCA frame ``[d, k]`` fp32 CPU from ``finals`` (S1, §7.1).

    One ``torch.linalg.svd`` of the directed diff matrix (uncentered by
    default per SYNTHESIS-FREEZE §3 S1; with ``centered=True`` the mean of
    the undirected ``Δ_i`` is subtracted first — see module ruling). Columns
    are the top-k right singular vectors, sign-canonicalised so the
    largest-|component| entry of each column is positive. Validates
    ``1 <= k <= min(2N, d)`` and finiteness; an all-zero (post-centering)
    diff matrix raises ``ValueError`` because no direction is identifiable.
    """

    directed, n, d = _directed_diffs(finals, centered=centered)
    k = _validate_k(k, min(2 * n, d))
    return _top_singular_frame(directed, k)


def diffpca_frames_by_k(
    finals: Any,
    ks: Iterable[int] = (1, 2, 4, 8, 16),
    *,
    centered: bool = False,
) -> dict[int, torch.Tensor]:
    """Diff-PCA frames for several ``k`` from a *single* SVD (nested prefixes).

    Returns ``{k: frame [d, k]}`` where each frame is the corresponding
    column prefix of the canonicalised top-``max(ks)`` frame, so frames are
    exactly nested: ``frames[k_small] == frames[k_large][:, :k_small]``.
    Default ``ks=(1, 2, 4, 8, 16)`` is the frozen SYNTHESIS §3 grid; every
    requested ``k`` must satisfy ``1 <= k <= min(2N, d)`` (no silent
    filtering), ``ks`` must be non-empty with distinct int entries.
    """

    directed, n, d = _directed_diffs(finals, centered=centered)
    limit = min(2 * n, d)
    if isinstance(ks, (str, bytes)) or torch.is_tensor(ks):
        raise TypeError("ks must be a sequence of ints")
    try:
        ks_list = list(ks)
    except TypeError:
        raise TypeError("ks must be a sequence of ints") from None
    if not ks_list:
        raise ValueError("ks must be non-empty")
    validated = [_validate_k(k, limit, name=f"ks entry") for k in ks_list]
    if len(set(validated)) != len(validated):
        raise ValueError(f"ks must contain distinct values, got {validated}")
    widest = _top_singular_frame(directed, max(validated))
    return {k: widest[:, :k].contiguous().clone() for k in validated}


def _category_groups(categories: Any, n: int) -> list[list[int]]:
    """Group pair indices by category, in order of first appearance."""

    if categories is None:
        return [list(range(n))]
    if isinstance(categories, (str, bytes)) or torch.is_tensor(categories):
        raise TypeError("categories must be a sequence of per-pair labels or None")
    if not isinstance(categories, Iterable):
        raise TypeError("categories must be a sequence of per-pair labels or None")
    labels = list(categories)
    if len(labels) != n:
        raise ValueError(
            f"categories must have one label per pair: got {len(labels)} for N={n}"
        )
    groups: dict[Any, list[int]] = {}
    order: list[Any] = []
    for index, label in enumerate(labels):
        try:
            hash(label)
        except TypeError:
            raise TypeError("categories entries must be hashable labels") from None
        if label not in groups:
            groups[label] = []
            order.append(label)
        groups[label].append(index)
    return [groups[label] for label in order]


def _deranged_permutation(
    groups: Sequence[Sequence[int]], n: int, generator: torch.Generator
) -> list[int]:
    """Seeded within-group derangement: ``perm[i] != i``, group-preserving.

    Shuffles each group with ``generator``, then repairs fixed points:
    values at >=2 fixed positions are rotated among those positions, and a
    single fixed position swaps with a position whose shuffled value is not
    its own target. Groups of size 1 cannot be deranged and raise.
    """

    perm = list(range(n))
    for indices in groups:
        indices = [int(i) for i in indices]
        m = len(indices)
        if m < 2:
            raise ValueError(
                "cannot derange a category/group with a single pair "
                f"(indices={indices}); provide >=2 pairs per category"
            )
        shuffled = [
            indices[int(j)]
            for j in torch.randperm(m, generator=generator).tolist()
        ]
        fixed = [pos for pos, src in enumerate(shuffled) if src == indices[pos]]
        if len(fixed) >= 2:
            rotated = [shuffled[pos] for pos in fixed[1:] + fixed[:1]]
            for pos, src in zip(fixed, rotated):
                shuffled[pos] = src
        elif len(fixed) == 1:
            pos = fixed[0]
            partner = next(
                (j for j in range(m) if j != pos and shuffled[j] != indices[pos]),
                None,
            )
            if partner is None:  # pragma: no cover - impossible for m >= 2
                raise ValueError("failed to derange shuffled pairing")
            shuffled[pos], shuffled[partner] = shuffled[partner], shuffled[pos]
        for pos, src in enumerate(indices):
            if shuffled[pos] == src:  # pragma: no cover - repair invariant
                raise ValueError("derangement repair failed")
            perm[src] = int(shuffled[pos])
    return perm


def shuffled_diffpca_frame(
    finals: Any,
    k: int,
    seed: int,
    categories: Any = None,
    *,
    centered: bool = False,
) -> torch.Tensor:
    """Cheap shuffled-pairing diff-PCA control frame ``[d, k]`` (S1 only).

    Deranges the nonneg pairing — ``h_nonneg`` of pair ``i`` is replaced by
    that of pair ``perm[i]`` with ``perm[i] != i`` — within category when
    ``categories`` (one hashable label per pair) is given, else globally,
    then fits diff-PCA exactly as :func:`diffpca_frame`. The permutation is
    a deterministic function of ``seed`` (same seed ⇒ identical frame).

    This is a cheap activation-space control for the S1 sensitivity curve
    only. It is NOT the primary shuffled scheme frozen in
    SYNTHESIS-FREEZE §3 — that scheme permutes continuous fixed-margin
    targets at directed-example level within category×condition (with
    pair-exclusion derangement, same π across k) for gradient DAS, i.e.
    ``das_train.permute_targets``. No margins are permuted and no gradient
    training happens here, so this frame must never be reported as the
    shuffled-label gradient-DAS control.
    """

    centered = _validate_bool(centered, "centered")
    seed = _validate_seed(seed)
    neg, nonneg = _stack_finals(finals)
    n, d = int(neg.shape[0]), int(neg.shape[1])
    k = _validate_k(k, min(2 * n, d))
    groups = _category_groups(categories, n)
    generator = torch.Generator().manual_seed(seed)
    perm = _deranged_permutation(groups, n, generator)
    shuffled_nonneg = nonneg[torch.tensor(perm, dtype=torch.long)]
    undirected = _undirected_diffs(neg, shuffled_nonneg, centered=centered)
    directed = _directed_from_undirected(undirected)
    return _top_singular_frame(directed, k)


def _validate_frame(frame: Any, *, d_expected: int) -> torch.Tensor:
    """Validate an orthonormal ``[d, k]`` frame; return fp32 CPU clone."""

    if not torch.is_tensor(frame):
        raise TypeError(f"frame must be a tensor, got {type(frame)!r}")
    if frame.is_complex() or frame.dtype == torch.bool:
        raise TypeError("frame must be a real numeric tensor")
    if frame.dim() != 2:
        raise ValueError(f"frame must be 2-D [d, k], got shape {tuple(frame.shape)}")
    d, k = int(frame.shape[0]), int(frame.shape[1])
    if d < 1 or k < 1:
        raise ValueError(f"frame must be non-empty [d, k] with d >= 1, k >= 1, got shape {tuple(frame.shape)}")
    if d != d_expected:
        raise ValueError(f"frame d={d} != finals d={d_expected}")
    if k > d:
        raise ValueError(f"frame must satisfy k <= d, got shape [{d}, {k}]")
    tensor = frame.detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("frame contains non-finite values")
    gram = tensor.T @ tensor
    error = float((gram - torch.eye(k, dtype=torch.float32)).abs().max())
    if error > _FRAME_TOL:
        raise ValueError(
            f"frame is not orthonormal: max|Q^TQ-I|={error:.6g} > tol={_FRAME_TOL:g}"
        )
    return tensor.clone()


def explained_energy(finals: Any, frame: Any) -> float:
    """Mean explained energy ``mean_i ||P Δh_i||² / ||Δh_i||²`` over directed diffs.

    ``P = Q Qᵀ`` for the orthonormal frame ``Q [d, k]`` (validated); the mean
    is over all ``2N`` directed diffs from :func:`pair_differences` (the ±
    rows contribute identical ratios, so this equals the undirected mean).
    Equals 1.0 for a full ``[d, d]`` orthonormal basis. Fails closed if any
    directed diff is exactly zero (its ratio is undefined) or the frame is
    non-orthonormal/mismatched/non-finite.
    """

    directed, _n, d = _directed_diffs(finals, centered=False)
    frame_cpu = _validate_frame(frame, d_expected=d)
    denom = directed.square().sum(dim=1)
    if bool((denom == 0).any()):
        raise ValueError(
            "explained_energy is undefined for a zero pair difference "
            "(||Δh||=0); exclude such pairs upstream"
        )
    projected = directed @ frame_cpu
    numer = projected.square().sum(dim=1)
    return float((numer / denom).mean())
