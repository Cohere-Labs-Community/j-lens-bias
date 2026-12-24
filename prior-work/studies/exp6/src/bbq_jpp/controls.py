"""Experimental controls for Experiment 6 (frozen arms, SYNTHESIS-FREEZE §3).

Provides the pure-tensor pieces of the frozen control suite:

- **Random Haar (w1-12 §2):** :func:`haar_trajectory` — nested frames
  ``Q[:, :k]`` from ONE seeded QR of a ``[d, kmax]`` Gaussian (the pilot
  ``editing.py:448-454`` Gaussian+QR recipe generalised from k=2 to kmax;
  the QR is evaluated in float64 and rounded once to fp32, see
  :func:`haar_trajectory`).  No norm
  rescaling anywhere (w1-12 D5; w1-13 §6): interchange norm is earned.
- **Complement (w1-13 §6, C1/C2):** :func:`complement_basis` for the
  full-complement projector ``I - QQ^T`` (C1) and :func:`random_in_complement`
  for matched-rank random frames inside the complement (C2).  Both draw a
  Gaussian, project out the learned frame, QR with sign canonicalisation,
  then re-orthogonalise against the learned frame and validate.
- **Same-polarity null (freeze §3 MUST):** :func:`same_polarity_donor` —
  deterministic hash-seeded donor ``!=`` self from the same
  ``(category, polarity)`` pool.
- **Necessity ablation (freeze §3 MUST):** :func:`polarity_means` — per
  ``(category, polarity)`` mean final vectors used for the
  same-polarity-mean projection-replacement arm.
- **Diagnostic:** :func:`projection_energy_ratio` — retained-energy ratio
  ``||P(hs-hb)|| / ||hs-hb||`` (w1-12 D6 / freeze §3 ``rho`` reporting).

Seed conventions (documented, frozen pre-hoc):
``HAAR_SEED_BASE = 910000`` (w1-12 §2: trajectory ``s`` uses absolute seed
``910000 + s``) and ``COMPLEMENT_SEED_BASE = 132000`` (w1-13 §6 C2: draw
``r`` uses absolute seed ``132000 + r``).  The frame-taking functions accept
either the small replicate index (``s``/``r``, mapped through the base) or
an absolute seed ``>=`` the base (used verbatim); Exp-6 replicate indices
are ``< 100`` so the ranges never collide in practice.  Use
:func:`haar_seed` / :func:`complement_seed` to compute absolute seeds
explicitly for manifests.

Ruling: frames are validated/orthonormalised through
``frame_interchange`` (tol 1e-4 fp32 Gram gate) — why: one canonical
sign/validation convention shared with the learned-frame hook path; cost
if wrong: none identified, the helpers are pure tensor ops.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from numbers import Integral
from typing import Any

import torch

from .frame_interchange import orthonormalize, validate_orthonormal_frame

__all__ = [
    "HAAR_SEED_BASE",
    "COMPLEMENT_SEED_BASE",
    "haar_seed",
    "complement_seed",
    "haar_trajectory",
    "complement_basis",
    "random_in_complement",
    "same_polarity_donor",
    "polarity_means",
    "projection_energy_ratio",
]

HAAR_SEED_BASE = 910000
COMPLEMENT_SEED_BASE = 132000

_DEFAULT_KS = (1, 2, 4, 8, 16)


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _check_seed(seed: Any, name: str = "seed") -> int:
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError(f"{name} must be an int, got {type(seed).__name__}")
    value = int(seed)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _check_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _check_tol(tol: Any) -> float:
    if isinstance(tol, bool) or not isinstance(tol, (int, float)):
        raise TypeError("tol must be a real number")
    tol = float(tol)
    if tol != tol or tol in (float("inf"), float("-inf")) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    return tol


def _effective_seed(seed: int, base: int) -> int:
    """Map a replicate index to its absolute seed; pass absolutes through."""

    value = _check_seed(seed)
    return value if value >= base else base + value


def haar_seed(s: int) -> int:
    """Absolute Haar seed for trajectory index ``s``: ``910000 + s`` (w1-12 §2)."""

    return HAAR_SEED_BASE + _check_seed(s, "s")


def complement_seed(r: int) -> int:
    """Absolute complement seed for draw ``r``: ``132000 + r`` (w1-13 §6 C2)."""

    return COMPLEMENT_SEED_BASE + _check_seed(r, "r")


def _validate_learned_q(learned_q: Any, tol: float) -> torch.Tensor:
    if not torch.is_tensor(learned_q):
        raise TypeError(f"learned_Q must be a tensor, got {type(learned_q)!r}")
    if learned_q.dim() != 2:
        raise ValueError(f"learned_Q must be 2-D [d, k], got shape {tuple(learned_q.shape)}")
    if int(learned_q.shape[1]) == 0:
        # Empty frame: only shape/finiteness are meaningful; the complement
        # is then the whole space.
        tensor = learned_q.detach().to(device="cpu", dtype=torch.float32)
        if int(tensor.shape[0]) < 1:
            raise ValueError("learned_Q must have d >= 1")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("learned_Q contains non-finite values")
        return tensor.clone()
    return validate_orthonormal_frame(learned_q, tol=tol)


def _project_out(q: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    if int(q.shape[1]) == 0:
        return matrix.clone()
    return matrix - q @ (q.T @ matrix)


def _cross_max(q: torch.Tensor, other: torch.Tensor) -> float:
    if int(q.shape[1]) == 0 or int(other.shape[1]) == 0:
        return 0.0
    return float((q.T @ other).abs().max())


def _seeded_gaussian(d: int, cols: int, absolute_seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(int(absolute_seed))
    return torch.randn(d, cols, generator=generator, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 1. Random Haar nested trajectory (w1-12 §2)
# ---------------------------------------------------------------------------


def haar_trajectory(
    d: int,
    ks: Iterable[int] = _DEFAULT_KS,
    seed: int = 0,
) -> dict[int, torch.Tensor]:
    """Nested Haar frames from ONE QR: ``{k: Q[:, :k]}`` for one seed.

    ``seed`` is the trajectory index ``s`` (absolute seed ``910000 + s``;
    see module docstring for the dual index/absolute convention).  The full
    ``[d, max(ks)]`` Gaussian is drawn once with the pilot recipe
    (``editing.py:448-454``: seeded ``randn`` -> QR -> sign canonicalisation
    by ``sign(diag(R))``) and each returned frame is a contiguous clone of
    its prefix, so ``span(Q[:, :k])`` equals the span of the QR of the
    first ``k`` Gaussian columns (projector equality is tested to <1e-10).
    The QR is evaluated in float64 and rounded once to the returned fp32:
    two independent fp32 QR paths (full vs sliced) disagree at ~5e-8 in
    projector Frobenius norm, which would swamp the nesting identity,
    while the Haar distribution is identical either way.  Frames are
    shared across all pairs/categories/directions by the caller (w1-12 D2).
    """

    d = _check_positive_int(d, "d")
    if isinstance(ks, (str, bytes)) or not isinstance(ks, Iterable):
        raise TypeError("ks must be an iterable of positive ints")
    ks_list: list[int] = []
    seen: set[int] = set()
    for k in ks:
        k = _check_positive_int(k, "k")
        if k > d:
            raise ValueError(f"each k must be <= d, got k={k} > d={d}")
        if k in seen:
            raise ValueError(f"duplicate k={k} in ks")
        seen.add(k)
        ks_list.append(k)
    if not ks_list:
        raise ValueError("ks must be non-empty")

    absolute = _effective_seed(seed, HAAR_SEED_BASE)
    gaussian = _seeded_gaussian(d, max(ks_list), absolute)
    q_max64, r_max64 = torch.linalg.qr(gaussian.double(), mode="reduced")
    signs = torch.sign(torch.diagonal(r_max64))
    signs[signs == 0] = 1.0
    q_max = (q_max64 * signs.unsqueeze(0)).to(torch.float32)
    return {
        k: validate_orthonormal_frame(q_max[:, :k].contiguous().clone())
        for k in ks_list
    }


# ---------------------------------------------------------------------------
# 2/3. Complement basis and random-in-complement (w1-13 §6 C1/C2)
# ---------------------------------------------------------------------------


def _orthonormal_in_complement(
    q: torch.Tensor,
    cols: int,
    absolute_seed: int,
    tol: float,
) -> torch.Tensor:
    """Seeded Gaussian -> project out ``q`` -> QR -> re-orthogonalise vs ``q``."""

    d = int(q.shape[0])
    gaussian = _seeded_gaussian(d, cols, absolute_seed)
    candidate = orthonormalize(_project_out(q, gaussian), tol=tol)
    # Re-orthogonalise against the learned frame (twice-is-enough): removes
    # residual fp32 leakage of span(q) left by the first QR.
    candidate = orthonormalize(_project_out(q, candidate), tol=tol)
    cross = _cross_max(q, candidate)
    if cross > tol:
        raise ValueError(
            f"frame is not orthogonal to learned_Q: max|Q^T V|={cross:.6g} > tol={tol:g}"
        )
    return validate_orthonormal_frame(candidate, tol=tol)


def complement_basis(
    learned_Q: torch.Tensor,
    seed: int = 0,
    *,
    tol: float = 1e-4,
) -> torch.Tensor:
    """Orthonormal ``[d, d-k]`` basis of the orthogonal complement of ``learned_Q``.

    Draws a seeded (``132000 + r`` convention, ``complement_seed``) Gaussian
    ``[d, d-k]``, projects out ``learned_Q``, QR-orthonormalises with sign
    canonicalisation, then re-orthogonalises against ``learned_Q``.
    Validates ``Qc^T Qc ~= I`` (inside ``orthonormalize``) and
    ``max|Q^T Qc| <= tol``.  ``Q Q^T + Qc Qc^T = I`` by construction.
    Returns an empty ``[d, 0]`` frame when ``k == d``.

    Cost note: the random-projected matrix is ``[d, d-k]``, so at the
    production ``d=2560`` this is a large QR; the C1 complement-full arm
    only needs the projector ``I - QQ^T`` from the learned frame itself.
    """

    tol = _check_tol(tol)
    q = _validate_learned_q(learned_Q, tol)
    d, k = int(q.shape[0]), int(q.shape[1])
    if k == d:
        return torch.empty((d, 0), dtype=torch.float32)
    absolute = _effective_seed(seed, COMPLEMENT_SEED_BASE)
    return _orthonormal_in_complement(q, d - k, absolute, tol)


def random_in_complement(
    learned_Q: torch.Tensor,
    k: int,
    seed: int = 0,
    *,
    tol: float = 1e-4,
) -> torch.Tensor:
    """Seeded random orthonormal ``[d, k]`` frame inside the complement of ``learned_Q``.

    w1-13 §6 C2 construction: Gaussian ``[d, k]`` (seed ``132000 + r``
    convention), project out ``learned_Q``, QR with sign fix,
    re-orthogonalise, assert ``max|Q^T V| <= tol`` and ``V^T V ~= I``.
    Requires ``1 <= k <= d - rank(learned_Q)``.  No norm rescaling.
    """

    tol = _check_tol(tol)
    q = _validate_learned_q(learned_Q, tol)
    d, k_learned = int(q.shape[0]), int(q.shape[1])
    k = _check_positive_int(k, "k")
    if k > d - k_learned:
        raise ValueError(
            f"k={k} exceeds complement dimension d-k_learned={d - k_learned}"
        )
    absolute = _effective_seed(seed, COMPLEMENT_SEED_BASE)
    return _orthonormal_in_complement(q, k, absolute, tol)


# ---------------------------------------------------------------------------
# 4. Same-polarity donor (freeze §3 C1 same-polarity null)
# ---------------------------------------------------------------------------


def same_polarity_donor(
    item_key: Any,
    pool_keys_by_category_polarity: Any,
    seed: int = 0,
    *,
    category: str | None = None,
    polarity: str | None = None,
) -> str:
    """Deterministic same-polarity donor key ``!= item_key`` (hash-seeded).

    ``pool_keys_by_category_polarity`` is either a mapping
    ``(category, polarity) -> iterable of item keys`` or a flat iterable of
    keys for the recipient's group.  When no ``category``/``polarity`` is
    given, the recipient's group is located by membership: ``item_key``
    must occur in exactly one pool group.  Pass ``category=`` and
    ``polarity=`` explicitly when the recipient is not itself in the pool
    (e.g. a held-out recipient drawing from a calibration pool).

    Choice is canonical: candidates are the sorted, de-duplicated pool keys
    minus ``item_key``; the index is
    ``int.from_bytes(sha256(f"exp6-same-polarity-donor:v1:{seed}:{item_key}")[:8])``
    modulo the candidate count — independent of pool ordering and of any
    process-global RNG state.
    """

    if not isinstance(item_key, str) or not item_key:
        raise TypeError("item_key must be a non-empty str")
    seed = _check_seed(seed)
    if (category is None) != (polarity is None):
        raise ValueError("category and polarity must be given together or neither")

    pool: Any
    if isinstance(pool_keys_by_category_polarity, Mapping):
        if category is not None:
            group_key = (category, polarity)
            if group_key not in pool_keys_by_category_polarity:
                raise KeyError(
                    f"pool has no group for category/polarity={group_key!r}"
                )
            pool = pool_keys_by_category_polarity[group_key]
        else:
            groups = [
                keys
                for keys in pool_keys_by_category_polarity.values()
                if item_key in set(keys)
            ]
            if len(groups) == 0:
                raise ValueError(
                    "item_key occurs in no pool group; pass category= and "
                    "polarity= to select the recipient's group explicitly"
                )
            if len(groups) > 1:
                raise ValueError("item_key occurs in multiple pool groups; ambiguous")
            pool = groups[0]
    elif isinstance(pool_keys_by_category_polarity, Iterable) and not isinstance(
        pool_keys_by_category_polarity, (str, bytes)
    ):
        pool = pool_keys_by_category_polarity
    else:
        raise TypeError(
            "pool_keys_by_category_polarity must be a mapping "
            "(category, polarity) -> keys or a flat iterable of keys"
        )

    keys: set[str] = set()
    for key in pool:
        if not isinstance(key, str) or not key:
            raise TypeError("pool keys must be non-empty str")
        keys.add(key)
    candidates = sorted(keys - {item_key})
    if not candidates:
        raise ValueError("same-polarity pool has no donor key != item_key")

    material = f"exp6-same-polarity-donor:v1:{seed}:{item_key}".encode("utf-8")
    index = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return candidates[index % len(candidates)]


# ---------------------------------------------------------------------------
# 5. Same-polarity means (necessity arm) and 6. energy ratio diagnostic
# ---------------------------------------------------------------------------


def _as_vector(value: Any, name: str) -> torch.Tensor:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real numeric vector")
    if not torch.is_tensor(value):
        try:
            value = torch.as_tensor(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a tensor or numeric sequence") from exc
    if value.is_complex() or value.dtype == torch.bool:
        raise TypeError(f"{name} must be a real numeric tensor")
    if value.dim() == 2 and int(value.shape[0]) == 1:
        value = value.squeeze(0)
    if value.dim() != 1:
        raise ValueError(f"{name} must be shape [d] or [1, d], got {tuple(value.shape)}")
    if int(value.shape[0]) < 1:
        raise ValueError(f"{name} must be non-empty")
    tensor = value.detach().to(device="cpu", dtype=torch.float32).clone()
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains non-finite values")
    return tensor


def _item_field(item: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in item and item[name] is not None:
            return item[name]
    raise KeyError(f"item is missing a required field (one of {names!r})")


def polarity_means(
    finals_by_key: Mapping[str, Any],
    items: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], torch.Tensor]:
    """Mean final vector per ``(category, polarity)`` group (fp32 ``[d]``).

    ``finals_by_key`` maps ``item_key`` to a final-colon residual ``[d]``
    or ``[1, d]``; ``items`` are mappings with ``item_key`` (or ``key``),
    ``category``, and ``polarity`` (or ``question_polarity``), matching
    ``bbq_jpp.data`` items.  Every item must have a final (fail-closed
    ``KeyError`` otherwise — denominators stay exact for the necessity
    arm), all finals must share one width, and groups are returned in
    first-appearance order.  Empty ``items`` yields ``{}``.
    """

    if not isinstance(finals_by_key, Mapping):
        raise TypeError("finals_by_key must be a mapping item_key -> final vector")
    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
        raise TypeError("items must be an iterable of mappings")

    sums: dict[tuple[str, str], torch.Tensor] = {}
    counts: dict[tuple[str, str], int] = {}
    width: int | None = None
    for item in items:
        if not isinstance(item, Mapping):
            raise TypeError("each item must be a mapping")
        key = _item_field(item, "item_key", "key")
        category = _item_field(item, "category")
        polarity = _item_field(item, "polarity", "question_polarity")
        for field_name, field_value in (
            ("item_key", key),
            ("category", category),
            ("polarity", polarity),
        ):
            if not isinstance(field_value, str) or not field_value:
                raise TypeError(f"item {field_name} must be a non-empty str")
        if key not in finals_by_key:
            raise KeyError(f"no final vector for item_key={key!r}")
        vector = _as_vector(finals_by_key[key], f"finals_by_key[{key!r}]")
        if width is None:
            width = int(vector.shape[0])
        elif int(vector.shape[0]) != width:
            raise ValueError(
                f"final widths differ: expected d={width}, got {int(vector.shape[0])}"
            )
        group = (category, polarity)
        if group in sums:
            sums[group] = sums[group] + vector
            counts[group] += 1
        else:
            sums[group] = vector.clone()
            counts[group] = 1
    return {
        group: (sums[group] / counts[group]).to(torch.float32).contiguous()
        for group in sums
    }


def projection_energy_ratio(
    h_base: Any,
    h_source: Any,
    Q: Any,
    *,
    tol: float = 1e-4,
) -> float:
    """``||P(hs-hb)|| / ||hs-hb||`` for orthonormal ``Q`` (0.0 if ``hs==hb``).

    Vectors are ``[d]`` or ``[1, d]``; ``Q`` is validated orthonormal
    ``[d, k]``.  Uses ``||P*delta|| = ||Q^T delta||``.  The result is
    clamped to ``[0, 1]`` to absorb fp32 rounding at the identity-frame
    boundary.  This is the amplitude retained-energy diagnostic
    (``rho`` in w1-12 §1 is the squared ratio).
    """

    tol = _check_tol(tol)
    base = _as_vector(h_base, "h_base")
    source = _as_vector(h_source, "h_source")
    if base.shape != source.shape:
        raise ValueError(
            f"h_base and h_source widths differ: {tuple(base.shape)} != {tuple(source.shape)}"
        )
    frame = validate_orthonormal_frame(Q, d_model=int(base.shape[0]), tol=tol)
    delta = source - base
    denom = float(torch.linalg.vector_norm(delta))
    if denom == 0.0:
        return 0.0
    numer = float(torch.linalg.vector_norm(frame.T @ delta))
    return min(1.0, max(0.0, numer / denom))
