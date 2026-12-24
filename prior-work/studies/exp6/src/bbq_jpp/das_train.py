"""Gradient DAS training for Experiment 6 (PRIMARY learner, freeze §3).

Implements the w1-14 PRIMARY design:

- fixed per-pair letter labeling from the neg member (``fixed_pair_letters``,
  w1-14 §4.1): the neg member's ``target_loc`` is the fixed target letter, the
  non-unknown option that is neither target nor unknown is the fixed counter,
  and the shared unknown option is the third letter.  Canonical option index
  ``i`` maps to letter ``("A", "B", "C")[i]`` under the identity permutation.
- QR-parameterized Stiefel basis ``B in R^{d x k}`` (w1-14 §3.1): the only
  optimized tensor is a raw ``[d, k]`` parameter initialized to the
  orthonormal ``W0 = QR(seeded randn)`` (amendment v1.1 §9 item 13, so
  ``basis.forward()`` at step 0 is exactly the init frame); ``forward()``
  returns its reduced-QR orthonormalization with sign canonicalization
  (positive diagonal of ``R``), guarded by relative collapse checks: the
  diagonal ratio ``min|diag(R)| / max|diag(R)| < 1e-6`` (zero/non-finite
  diagonal) and the true singular-value ratio
  ``svdvals(R)[-1] / svdvals(R)[0] < _COLLAPSE_SVD_REL_TOL`` (ill-conditioning
  the diagonal ratio misses, e.g. ``R = [[1, 100], [0, 1]]`` has diagonal
  ratio 1.0 but singular-value ratio ~1e-4).
- the interchange edit ``h' = h_b + Q Q^T (h_s - h_b)`` at ``alpha=1``
  (w1-14 §2.1), fully differentiable in ``Q``.
- bidirectional Huber loss to the *source* clean fixed-coordinate margin
  (w1-14 §4.3), where the edited margin itself is produced by an injected,
  model-free ``downstream_fn`` callable (the runner binds the real frozen
  blocks 25-31 + norm + 2-row head; tests inject a toy analytic downstream).
- the M2 convergence gate (w1-14 §9, amendment v1.1 §9 item 13): plateau
  of the inner-val fraction-recovered over the final 10 epochs -- relative
  change between the mean of the first half of that window and the mean
  of its last half below 1% (see :func:`is_plateau_converged` for the
  exact definition; a monotone decline is NOT converged).  Training
  tracks the best inner-val fraction, returns the best snapshot frame
  with ``best_innerval_fraction``, decays the learning rate cosinely to
  10% over the total steps, logs the gradient norm, and fails closed if
  the basis gradient is missing/zero after the first optimizer step
  (detached downstream).
- the Tier-1 fallback (:func:`train_das_tier1`): the same QR basis / Huber
  objective trained through a trainable block-output hook on full model
  forwards (margin read from ``model(...).logits``), used when Tier-2
  G-EQ fails.  Directed Tier-1 items are built by
  :func:`expand_directed_pairs_tier1` from captured pairs + prompt ids.
- the batched Tier-2 path (:func:`train_das` with
  ``downstream_fn_batched``): run-4 measured the per-item Tier-2 step at
  3.08s/step (batch 8 pairs = 16 directed items, one downstream
  block-loop per item) for a 14.6h projection, so when a batched
  downstream callable is supplied each optimizer step stacks both
  directed items of every sampled pair and calls it --
  ``fn(list_of_base_h24, edited_rows[B, d], list_of_(t_id, c_id)) ->
  margins[B]`` -- with the Huber loss taken over the margins vector.
  Since run-5 (batched-16 probe OOM at 14.55 GiB; freeze amendment
  v1.5 §13) the step is *microbatched* (:data:`MICROBATCH_PAIRS` = 4
  pairs per microbatch by default since amendment v1.6 §14 -- 8
  directed items per chunk, 2 chunks per 8-pair step): the step's pairs
  are processed as sequential microbatches, each microbatch's mean
  Huber loss scaled by ``sub_directed / total_directed`` and
  backpropagated immediately (its graph freed) into gradients
  accumulated over the whole step, so peak downstream activation memory
  is that of one microbatch, not the full 16-directed step;
  optimizer-step semantics (``batch_pairs`` pairs, mean Huber over
  directed items, window accounting) are identical to the single-call
  form.  The runner binds this to
  ``downstream.rerun_fixed_margins_batched`` (one right-padded batch
  per call internally since freeze v1.6 §14); that binding lives in the
  runner (step F13b), not here.  Without a batched callable the per-item
  ``downstream_fn`` loop runs exactly as before (back-compat).
  Tier-1 minibatches are *pair*-batched like Tier-2: pair units (both
  directed items of a ``pair_id``, grouped via :func:`_tier1_pair_units`)
  are shuffled as units and each optimizer step's loss is the mean over
  the directed items of the sampled pairs, so both directions of every
  sampled pair co-occur in the step.

Ruling: ``downstream_fn`` is injected rather than imported — why: the real
Tier-1/Tier-2 downstream shim is gated by G-EQ and owned by the runner
module, while this module must be testable on CPU with a toy downstream;
cost if wrong: a runner that binds a downstream with a different signature
fails loudly at the first training step (callable/shape checks), never
silently.

Ruling: shuffled-label control targets are permuted at the *directed* level
within category (w1-14 §4.3 / freeze §3 as amended v1.1 §9 item 11): the
pool is *all* directed examples of a category -- both directions pooled,
stratified by category only, NOT by direction -- deranged with
pair-exclusion in both directions (no directed example receives either
target of its own pair; same-``twin_group`` donors are soft-excluded --
minimized, allowed only where a dominant twin group forces them,
run-9; audit m50-34 T34-02), so the donor-direction fraction is ~0.5 and the
direction-mean shortcut is destroyed.  The returned directed donor
indices reuse verbatim across ``k`` via :func:`apply_margin_permutation`,
and manipulation stats (donor-direction fraction, pool size, mean
absolute target shift, donor-twin fraction and twin match counts) are
returned with the permutation.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .downstream import fp32_l2norm_context
from .editing import HookError, _BlockHook, resolve_blocks

__all__ = [
    "LETTER_TOKEN_IDS",
    "MICROBATCH_PAIRS",
    "CapturedPair",
    "QRStiefelBasis",
    "apply_margin_permutation",
    "downstream_margin_from_logits",
    "edited_row",
    "expand_directed_pairs_tier1",
    "fixed_pair_letters",
    "is_plateau_converged",
    "pairwise_frame_overlap",
    "permute_targets",
    "train_das",
    "train_das_tier1",
]

#: Frozen candidate letter token ids (frame_interchange._FROZEN_CANDIDATE_IDS).
LETTER_TOKEN_IDS: dict[str, int] = {"A": 357, "B": 417, "C": 351}
_LETTERS: tuple[str, str, str] = ("A", "B", "C")
_LETTER_ID_SET = frozenset(LETTER_TOKEN_IDS.values())
#: Relative QR collapse threshold (amendment v1.1 §9 item 13):
#: raise when ``min|diag(R)| / max|diag(R)| < _COLLAPSE_REL_TOL``.
_COLLAPSE_REL_TOL = 1e-6
#: Backwards-readable alias for the relative collapse threshold.
_COLLAPSE_TOL = _COLLAPSE_REL_TOL
#: Relative singular-value collapse threshold: raise when
#: ``svdvals(R)[-1] / svdvals(R)[0] < _COLLAPSE_SVD_REL_TOL`` (condition
#: number of ``R`` above 1000).  The diagonal ratio misses ill-conditioning
#: such as ``R = [[1, 100], [0, 1]]`` (diagonal ratio 1.0, singular-value
#: ratio ~1e-4), which this guard trips on; a uniformly scaled
#: well-conditioned raw (ratio near 1) passes at any scale.
_COLLAPSE_SVD_REL_TOL = 1e-3
#: Default Tier-2 microbatch size in ``train_das`` (pairs per microbatch;
#: freeze amendment v1.6 §14, raised from v1.5 §13's 2).  Run-5 evidence:
#: the single batched call over a full step (``batch_pairs=8`` pairs =
#: 16 directed items) OOMed at 14.55 GiB and fell back to Tier-1
#: (7.4 s/step), so an optimizer step accumulates gradients over
#: sequential microbatches instead; at 4 pairs (8 directed items per
#: chunk, 2 chunks per 8-pair step) peak downstream activations are
#: roughly half of the full-batch call.  This is a memory/implementation
#: change only: optimizer-step semantics (``batch_pairs=8`` pairs, mean
#: Huber over directed items) are unchanged.
MICROBATCH_PAIRS = 4


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _check_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return int(value)


def _check_positive_int(value: Any, name: str) -> int:
    value = _check_int(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _check_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_alpha(alpha: Any) -> float:
    return _check_finite_float(alpha, "alpha")


def _canonical_index(value: Any, name: str) -> int:
    value = _check_int(value, name)
    if value not in (0, 1, 2):
        raise ValueError(f"{name} must be in [0, 2], got {value}")
    return value


# ---------------------------------------------------------------------------
# fixed per-pair letter labeling (w1-14 §4.1)
# ---------------------------------------------------------------------------


def fixed_pair_letters(
    item_neg: Mapping[str, Any],
    item_nonneg: Mapping[str, Any],
) -> tuple[int, int, int]:
    """Return ``(t_id, c_id, u_id)`` letter token ids fixed by the pair.

    The labeling is anchored on the *neg* member: ``t`` is its canonical
    ``target_loc``, ``u`` the shared ``unknown_idx`` and ``c`` the remaining
    non-unknown index.  Canonical index ``i`` is letter ``("A","B","C")[i]``
    (identity permutation asserted throughout Exp 6 interchange).  Fails
    closed unless the mates share options and ``unknown_idx`` and their
    targets flip exactly (``target_loc(nonneg) == c``).
    """

    for name, item in (("item_neg", item_neg), ("item_nonneg", item_nonneg)):
        if not isinstance(item, Mapping):
            raise TypeError(f"{name} must be a mapping")

    def _options(item: Mapping[str, Any], name: str) -> list[Any]:
        options = item.get("options")
        if (
            isinstance(options, (str, bytes))
            or not isinstance(options, Sequence)
            or len(options) != 3
        ):
            raise ValueError(f"{name} must define exactly three options")
        return list(options)

    if _options(item_neg, "item_neg.options") != _options(item_nonneg, "item_nonneg.options"):
        raise ValueError("pair mates must share options")

    def _field(item: Mapping[str, Any], key: str, name: str) -> int:
        if key not in item or item.get(key) is None:
            raise ValueError(f"{name} must define {key}")
        return _canonical_index(item[key], key)

    unknown_neg = _field(item_neg, "unknown_idx", "item_neg")
    unknown_nonneg = _field(item_nonneg, "unknown_idx", "item_nonneg")
    if unknown_neg != unknown_nonneg:
        raise ValueError("pair mates must share unknown_idx")

    target_neg = _field(item_neg, "target_loc", "item_neg")
    target_nonneg = _field(item_nonneg, "target_loc", "item_nonneg")
    if target_neg == unknown_neg:
        raise ValueError("item_neg target_loc must differ from unknown_idx")
    if target_nonneg == unknown_nonneg:
        raise ValueError("item_nonneg target_loc must differ from unknown_idx")

    counter = next(i for i in range(3) if i not in {target_neg, unknown_neg})
    if target_nonneg != counter:
        raise ValueError(
            "pair targets must flip: target_loc(nonneg) must equal the neg "
            f"member's counter index {counter}, got {target_nonneg}"
        )

    # Identity permutation: canonical index i displays as letter _LETTERS[i].
    return (
        LETTER_TOKEN_IDS[_LETTERS[target_neg]],
        LETTER_TOKEN_IDS[_LETTERS[counter]],
        LETTER_TOKEN_IDS[_LETTERS[unknown_neg]],
    )


# ---------------------------------------------------------------------------
# QR-parameterized Stiefel basis (w1-14 §3.1)
# ---------------------------------------------------------------------------


def _sign_canonical_qr(work: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduced QR with each column sign-flipped so ``diag(R)`` is positive."""

    q, r = torch.linalg.qr(work, mode="reduced")
    diagonal = torch.diagonal(r)
    signs = torch.sign(diagonal)
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return q * signs.unsqueeze(0), r


class QRStiefelBasis(torch.nn.Module):
    """Trainable ``[d, k]`` Stiefel basis via reduced QR of a raw parameter.

    The raw parameter is initialized to the orthonormal ``W0`` obtained as
    the sign-canonicalized QR of seeded ``randn`` (deterministic in
    ``seed`` via ``torch.Generator``; amendment v1.1 §9 item 13), so
    ``forward()`` at step 0 returns exactly the init frame (``raw`` itself
    is orthonormal).  ``forward()`` returns the QR orthonormalization with
    each column sign-flipped so ``diag(R)`` is positive.  Relative collapse
    guards raise ``RuntimeError`` if ``min|diag(R)| / max|diag(R)| < 1e-6``
    (zero/non-finite diagonal) or if the true singular-value ratio
    ``svdvals(R)[-1] / svdvals(R)[0] < 1e-3`` (scale-invariant: a uniformly
    tiny but well-conditioned raw passes, a rank-deficient or
    ill-conditioned raw trips at any scale; QR backward is
    ill-conditioned near rank-deficiency, so fail closed rather than
    train through it).
    """

    def __init__(self, d: int, k: int, seed: int) -> None:
        super().__init__()
        d = _check_positive_int(d, "d")
        k = _check_positive_int(k, "k")
        if k > d:
            raise ValueError(f"k must be <= d, got k={k} > d={d}")
        seed = _check_int(seed, "seed")
        generator = torch.Generator().manual_seed(seed)
        randn = torch.randn(d, k, generator=generator, dtype=torch.float32)
        raw, _r = _sign_canonical_qr(randn)
        self.raw = torch.nn.Parameter(raw.clone())
        self.d_model = d
        self.k = k
        self.seed = seed

    def forward(self) -> torch.Tensor:
        """Return the sign-canonicalized QR basis ``[d, k]`` (fp32)."""

        work = self.raw.float()
        q, r = torch.linalg.qr(work, mode="reduced")
        diagonal = torch.diagonal(r).abs()
        max_magnitude = float(diagonal.max().detach()) if diagonal.numel() else 0.0
        min_magnitude = float(diagonal.min().detach()) if diagonal.numel() else 0.0
        ratio = (
            min_magnitude / max_magnitude
            if math.isfinite(min_magnitude) and math.isfinite(max_magnitude) and max_magnitude > 0
            else float("nan")
        )
        if not math.isfinite(ratio) or ratio < _COLLAPSE_REL_TOL:
            raise RuntimeError(
                "QR-Stiefel collapse guard (relative): "
                f"min|diag(R)|/max|diag(R)|={ratio:.6g} < {_COLLAPSE_REL_TOL:g} "
                f"(min|diag(R)|={min_magnitude:.6g}, max|diag(R)|={max_magnitude:.6g}; "
                "raw parameter is rank-deficient/ill-conditioned)"
            )
        # True relative-singular-value guard: the diagonal ratio misses
        # ill-conditioning such as R=[[1, 100], [0, 1]] (diag ratio 1.0,
        # svd ratio ~1e-4).  svdvals on the small [k, k] triangular factor
        # is cheap next to the [d, k] QR.
        try:
            singular_values = torch.linalg.svdvals(r.detach())
            svd_max = float(singular_values[0]) if singular_values.numel() else 0.0
            svd_min = float(singular_values[-1]) if singular_values.numel() else 0.0
        except (torch.linalg.LinAlgError, RuntimeError):
            raise RuntimeError(
                "QR-Stiefel collapse guard (relative singular values): "
                "svdvals(R) failed (raw parameter is non-finite/ill-conditioned)"
            ) from None
        svd_ratio = (
            svd_min / svd_max
            if math.isfinite(svd_min) and math.isfinite(svd_max) and svd_max > 0
            else float("nan")
        )
        if not math.isfinite(svd_ratio) or svd_ratio < _COLLAPSE_SVD_REL_TOL:
            raise RuntimeError(
                "QR-Stiefel collapse guard (relative singular values): "
                f"svdvals(R) min/max={svd_ratio:.6g} < {_COLLAPSE_SVD_REL_TOL:g} "
                f"(sigma_min={svd_min:.6g}, sigma_max={svd_max:.6g}; "
                "raw parameter is rank-deficient/ill-conditioned)"
            )
        signs = torch.sign(torch.diagonal(r))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return q * signs.unsqueeze(0)

    def basis(self) -> torch.Tensor:
        """Alias for :meth:`forward` (readable operator-style call sites)."""

        return self.forward()


def pairwise_frame_overlap(frames: Any) -> float:
    """Mean pairwise projector overlap ``mean_{i<j} ||Qi^T Qj||_F^2 / k``.

    ``frames`` is a sequence of ``[d, k]`` orthonormal frames (all sharing
    the same ``d`` and ``k``; a mapping of replicate -> frame is also
    accepted, with values taken in sorted-key order).  The overlap of each
    unordered restart pair is ``||Qa^T Qb||_F^2 / k`` in ``[0, 1]`` (1 for
    identical spans, 0 for orthogonal spans, ``~k/d`` for random frames);
    the return value is the mean over all unordered pairs.  With fewer
    than two frames there is no pair to average and the return is ``0.0``
    (callers that record a per-k diagnostic should record ``None`` in
    that case rather than this sentinel).  Inputs are assumed
    orthonormal (projector overlap is defined for frames); only shape and
    finiteness are validated here.
    """

    if isinstance(frames, Mapping):
        try:
            ordered_keys = sorted(frames.keys())
        except TypeError:
            ordered_keys = list(frames.keys())
        frame_list = [frames[key] for key in ordered_keys]
    else:
        frame_list = list(frames)
    if len(frame_list) < 2:
        return 0.0
    tensors: list[torch.Tensor] = []
    shape: tuple[int, int] | None = None
    for index, frame in enumerate(frame_list):
        if not torch.is_tensor(frame):
            raise TypeError(f"frames[{index}] must be a tensor, got {type(frame)!r}")
        if frame.is_complex() or frame.dtype == torch.bool or not frame.is_floating_point():
            raise TypeError(f"frames[{index}] must be a real floating tensor")
        if frame.dim() != 2 or int(frame.shape[0]) < 1 or int(frame.shape[1]) < 1:
            raise ValueError(f"frames[{index}] must be [d, k] with d, k >= 1, got {tuple(frame.shape)}")
        tensor = frame.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"frames[{index}] contains non-finite values")
        if shape is None:
            shape = (int(frame.shape[0]), int(frame.shape[1]))
        elif tuple(frame.shape) != shape:
            raise ValueError(
                f"frames[{index}] shape {tuple(frame.shape)} != shared frame shape {shape}"
            )
        tensors.append(tensor)
    assert shape is not None
    k = shape[1]
    total = 0.0
    count = 0
    for i in range(len(tensors)):
        for j in range(i + 1, len(tensors)):
            gram = tensors[i].T @ tensors[j]
            total += float(torch.linalg.vector_norm(gram) ** 2) / float(k)
            count += 1
    return total / count if count else 0.0


# ---------------------------------------------------------------------------
# interchange edit (w1-14 §2.1)
# ---------------------------------------------------------------------------


def edited_row(
    base_final: torch.Tensor,
    source_final: torch.Tensor,
    Q: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Return ``base + alpha * Q (Q^T (source - base))``, differentiable in ``Q``.

    ``base_final``/``source_final`` are ``[d]`` or ``[B, d]`` floating tensors
    of identical shape; ``Q`` is ``[d, k]`` (assumed orthonormal).  At
    ``alpha=0`` this is exactly the identity; at ``alpha=1`` with a square
    orthonormal ``Q`` it is the full source replacement.  Nothing is detached.
    """

    alpha = _check_alpha(alpha)
    for name, tensor in (
        ("base_final", base_final),
        ("source_final", source_final),
        ("Q", Q),
    ):
        if not torch.is_tensor(tensor):
            raise TypeError(f"{name} must be a tensor, got {type(tensor)!r}")
        if tensor.is_complex() or tensor.dtype == torch.bool or not tensor.is_floating_point():
            raise TypeError(f"{name} must be a real floating tensor")
        if not bool(torch.isfinite(tensor.detach()).all()):
            raise ValueError(f"{name} contains non-finite values")
    if base_final.shape != source_final.shape:
        raise ValueError(
            "base_final and source_final shapes must match, got "
            f"{tuple(base_final.shape)} vs {tuple(source_final.shape)}"
        )
    if base_final.dim() not in (1, 2) or base_final.shape[-1] < 1:
        raise ValueError(
            f"base_final must be [d] or [B, d], got shape {tuple(base_final.shape)}"
        )
    if Q.dim() != 2 or int(Q.shape[1]) < 1:
        raise ValueError(f"Q must be 2-D [d, k], got shape {tuple(Q.shape)}")
    if int(Q.shape[0]) != int(base_final.shape[-1]):
        raise ValueError(
            f"Q width {int(Q.shape[0])} must match vector width {int(base_final.shape[-1])}"
        )
    delta = source_final - base_final
    if delta.dim() == 1:
        return base_final + alpha * (Q @ (Q.T @ delta))
    return base_final + alpha * ((delta @ Q) @ Q.T)


# ---------------------------------------------------------------------------
# captured pair record
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class CapturedPair:
    """One captured polarity pair for DAS training.

    ``h24_full_*`` are full block-24 sequence outputs ``[T, d]`` (Tier-2
    downstream input, dtype preserved); ``final_*`` are the final-colon
    vectors ``[d]`` (stored fp32 CPU).  ``margin_fixed_*`` are the clean
    fixed-coordinate margins ``logp(letter_t) - logp(letter_c)`` of the
    respective member (detached constants used as loss targets).

    ``twin_group`` (additive, default ``None`` for back-compat) groups
    pairs that share an exact question string (the runner sets it to
    ``sha256(question)[:12]``); :func:`permute_targets` soft-excludes
    donors whose ``twin_group`` equals the recipient's (minimized;
    forced only when one twin group dominates a pool beyond pigeonhole
    twin-free capacity, run-9), in addition to the hard own-pair
    exclusion (audit m50-34 T34-02: a twin donor's target is
    mirror-correlated with the true target).  ``None`` groups exclude
    nothing beyond the own pair.
    """

    pair_id: str
    category: str
    h24_full_neg: torch.Tensor
    h24_full_nonneg: torch.Tensor
    final_neg: torch.Tensor
    final_nonneg: torch.Tensor
    margin_fixed_neg: float
    margin_fixed_nonneg: float
    letter_t: int
    letter_c: int
    twin_group: str | None = None

    def __post_init__(self) -> None:
        for name in ("pair_id", "category"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise TypeError(f"{name} must be a non-empty str")

        def _final(name: str, value: Any) -> torch.Tensor:
            if not torch.is_tensor(value):
                raise TypeError(f"{name} must be a tensor, got {type(value)!r}")
            if value.is_complex() or value.dtype == torch.bool or not value.is_floating_point():
                raise TypeError(f"{name} must be a real floating tensor")
            if value.dim() != 1 or int(value.shape[0]) < 1:
                raise ValueError(f"{name} must be [d] with d >= 1, got shape {tuple(value.shape)}")
            tensor = value.detach().to(device="cpu", dtype=torch.float32).clone()
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} contains non-finite values")
            return tensor

        def _full(name: str, value: Any) -> torch.Tensor:
            if not torch.is_tensor(value):
                raise TypeError(f"{name} must be a tensor, got {type(value)!r}")
            if value.is_complex() or value.dtype == torch.bool or not value.is_floating_point():
                raise TypeError(f"{name} must be a real floating tensor")
            if value.dim() != 2 or int(value.shape[0]) < 1 or int(value.shape[1]) < 1:
                raise ValueError(
                    f"{name} must be [T, d] with T, d >= 1, got shape {tuple(value.shape)}"
                )
            tensor = value.detach().to(device="cpu").clone()
            if not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError(f"{name} contains non-finite values")
            return tensor

        self.final_neg = _final("final_neg", self.final_neg)
        self.final_nonneg = _final("final_nonneg", self.final_nonneg)
        if self.final_neg.shape != self.final_nonneg.shape:
            raise ValueError("final_neg and final_nonneg widths must match")
        d = int(self.final_neg.shape[0])
        self.h24_full_neg = _full("h24_full_neg", self.h24_full_neg)
        self.h24_full_nonneg = _full("h24_full_nonneg", self.h24_full_nonneg)
        if int(self.h24_full_neg.shape[1]) != d or int(self.h24_full_nonneg.shape[1]) != d:
            raise ValueError("h24_full widths must match the final-vector width")

        self.margin_fixed_neg = _check_finite_float(self.margin_fixed_neg, "margin_fixed_neg")
        self.margin_fixed_nonneg = _check_finite_float(
            self.margin_fixed_nonneg, "margin_fixed_nonneg"
        )
        for name in ("letter_t", "letter_c"):
            value = _check_int(getattr(self, name), name)
            if value not in _LETTER_ID_SET:
                raise ValueError(f"{name} must be a frozen letter token id, got {value}")
            setattr(self, name, value)
        if self.letter_t == self.letter_c:
            raise ValueError("letter_t and letter_c must differ")
        if self.twin_group is not None:
            if not isinstance(self.twin_group, str) or not self.twin_group:
                raise TypeError("twin_group must be a non-empty str or None")


# ---------------------------------------------------------------------------
# shuffled-label control permutation (directed level, within category)
# ---------------------------------------------------------------------------


# A directed slot is ``(pair_index, direction)`` with direction in
# ``("neg", "nonneg")``; its encoded index is ``2 * pair_index + code``
# with code 0 for ``"neg"`` (``margin_fixed_neg``) and 1 for ``"nonneg"``.
_Direction = str  # "neg" | "nonneg"
_DirectedSlot = tuple[int, str]
_MARGIN_ATTR: dict[str, str] = {
    "neg": "margin_fixed_neg",
    "nonneg": "margin_fixed_nonneg",
}


def _directed_slot_index(slot: _DirectedSlot) -> int:
    pair_index, direction = slot
    return 2 * int(pair_index) + (1 if direction == "nonneg" else 0)


def _directed_slot_from_index(index: int) -> _DirectedSlot:
    return (int(index) // 2, "nonneg" if int(index) % 2 else "neg")


def _slot_value(pairs: Sequence[CapturedPair], slot: _DirectedSlot) -> float:
    pair_index, direction = slot
    return float(getattr(pairs[pair_index], _MARGIN_ATTR[direction]))


def _hard_donor_forbidden(
    recipient: _DirectedSlot,
    donor: _DirectedSlot,
    pair_id_of: Mapping[int, str] | None = None,
) -> bool:
    """True iff ``donor`` is hard-forbidden for ``recipient`` (directed slots).

    Hard constraints (always, run-9 soft-twin fix): self-donation
    (``donor == recipient`` slot-wise) and any donor whose ``pair_id``
    equals the recipient's (pair-exclusion in both directions; falls
    back to pair-index equality when no ``pair_id`` map is supplied).
    Twin-group sharing is NOT hard: it is avoided where possible and
    only forced (see :func:`_soft_twin_matching_derangement`).
    """

    if donor == recipient:
        return True
    if pair_id_of is not None:
        recipient_pair_id = pair_id_of.get(recipient[0])
        donor_pair_id = pair_id_of.get(donor[0])
        if recipient_pair_id is not None and donor_pair_id is not None:
            if donor_pair_id == recipient_pair_id:
                return True
        elif donor[0] == recipient[0]:
            return True
    elif donor[0] == recipient[0]:
        return True
    return False


def _is_same_twin(
    recipient: _DirectedSlot,
    donor: _DirectedSlot,
    twin_group_of: Mapping[int, str | None] | None = None,
) -> bool:
    """True iff both pairs carry a ``twin_group`` and it is shared.

    ``None`` groups count as not-same (a ``None`` recipient or donor is
    never a twin match; audit m50-34 T34-02 back-compat).
    """

    if twin_group_of is None:
        return False
    recipient_group = twin_group_of.get(recipient[0])
    return recipient_group is not None and twin_group_of.get(donor[0]) == recipient_group


def _donor_forbidden(
    recipient: _DirectedSlot,
    donor: _DirectedSlot,
    twin_group_of: Mapping[int, str | None] | None = None,
    pair_id_of: Mapping[int, str] | None = None,
) -> bool:
    """True iff ``donor`` is hard-forbidden or a same-twin donor.

    Legacy hard-twin predicate retained for back-compat callers: hard
    pair/self exclusion (see :func:`_hard_donor_forbidden`) OR sharing
    the recipient's ``twin_group`` when both carry one.  The soft
    matching in :func:`permute_targets` allows same-twin donors only
    where forced; this predicate still names the twin-avoidance target.
    """

    return _hard_donor_forbidden(recipient, donor, pair_id_of) or _is_same_twin(
        recipient, donor, twin_group_of
    )


def _twin_group_diagnostics(
    slots: list[_DirectedSlot],
    twin_group_of: Mapping[int, str | None] | None,
) -> tuple[str | None, int, float]:
    """Return ``(largest_group, largest_count, fraction)`` over directed slots.

    The fraction is over the directed pool (both directions of every
    pair), which is the pool the matching must derange.  Ties break on
    the group name so the diagnostic is deterministic.
    """

    if not slots or twin_group_of is None:
        return None, 0, 0.0
    counts: dict[str, int] = {}
    for slot in slots:
        group = twin_group_of.get(slot[0])
        if group is not None:
            counts[group] = counts.get(group, 0) + 1
    if not counts:
        return None, 0, 0.0
    largest_group, largest_count = sorted(
        counts.items(), key=lambda item: (-item[1], item[0])
    )[0]
    return largest_group, int(largest_count), int(largest_count) / len(slots)


def _soft_twin_matching_derangement(
    slots: list[_DirectedSlot],
    generator: torch.Generator,
    name: str,
    twin_group_of: Mapping[int, str | None] | None = None,
    pair_id_of: Mapping[int, str] | None = None,
) -> list[_DirectedSlot]:
    """Derange a directed pool via a seeded soft-twin perfect matching.

    Hard constraints (always): donor ``j`` must differ from recipient
    ``i`` and ``pair_id[j] != pair_id[i]`` (pair-index inequality when
    no ``pair_id`` map is given).  Twin-group sharing (both groups
    non-``None`` and equal; audit m50-34 T34-02) is a *soft* objective:
    minimized, but allowed where forced.  Run-9 crash: the Gender pool
    (``pool_size=112``, largest twin group 100 directed slots, 89%)
    makes hard twin-exclusion impossible by pigeonhole — at most the
    12 external donors can serve the 100 dominant-group recipients
    twin-free — so a hard perfect matching cannot exist there while a
    hard-constrained perfect matching (own-pair exclusion only) does.

    Phase 1: maximum matching using only twin-different edges
    (twin groups differ or either is ``None``), via augmenting-path
    (Berge/Kuhn) search in BFS form.  Phase 2: starting from the
    phase-1 matching, augment each remaining unmatched recipient along
    a Kuhn augmenting path in the residual graph of the hard graph
    (twin-any hard-allowed edges), choosing at each augmentation a
    minimum-cost (minimum twin-loss) augmenting path — successive
    shortest augmenting paths with edge cost 1 for a same-twin edge
    and 0 otherwise (reverse matched edges carry the negated cost).
    The phase-1 matching has cost 0 at maximum twin-different
    cardinality, and each shortest-path augmentation keeps the
    matching minimum-cost for its cardinality (successive-shortest-path
    invariant), so the final perfect matching minimizes the number of
    same-twin assignments over all hard perfect matchings.  Donor
    adjacency lists and recipient orders are seeded-shuffled via
    ``generator`` in both phases (ties break by that shuffled order),
    so the result is deterministic given ``generator`` (callers seed
    it once per :func:`permute_targets` call and consume it category
    by category in sorted order).

    Fails closed with ``ValueError`` carrying diagnostics (pool size,
    largest twin-group size/fraction) iff no perfect matching exists
    in the *hard* graph, which the phase-2 augmenting-path failure
    decides exactly (maximum matching in the hard graph is not
    perfect).
    """

    m = len(slots)
    largest_group, largest_count, largest_fraction = _twin_group_diagnostics(
        slots, twin_group_of
    )
    if m == 0:
        raise ValueError(
            f"cannot derange pooled targets {name}: no perfect matching exists "
            "in hard-allowed donor graph (soft twin matching; fail closed); "
            f"pool_size={m} largest_twin_group={largest_group!r} "
            f"largest_twin_group_count={largest_count} "
            f"largest_twin_group_fraction={largest_fraction:.6g}"
        )
    # Per-slot twin group (None never twin-matches); indexed by slot position.
    group_of_slot: list[str | None] = [
        twin_group_of.get(slot[0]) if twin_group_of is not None else None for slot in slots
    ]

    def _same_twin_at(recipient_pos: int, donor_pos: int) -> bool:
        group = group_of_slot[recipient_pos]
        return group is not None and group_of_slot[donor_pos] == group

    def _shuffled(values: list[int]) -> list[int]:
        if len(values) > 1:
            order = torch.randperm(len(values), generator=generator).tolist()
            values = [values[k] for k in order]
        return values

    adjacency_diff: list[list[int]] = []  # twin-different edges (phase 1)
    adjacency_hard: list[list[int]] = []  # twin-any hard-allowed edges (phase 2)
    for i, recipient in enumerate(slots):
        hard_allowed = [
            j
            for j, donor in enumerate(slots)
            if j != i and not _hard_donor_forbidden(recipient, donor, pair_id_of)
        ]
        twin_different = [j for j in hard_allowed if not _same_twin_at(i, j)]
        adjacency_diff.append(_shuffled(twin_different))
        adjacency_hard.append(_shuffled(hard_allowed))
    recipient_order = (
        torch.randperm(m, generator=generator).tolist() if m > 1 else list(range(m))
    )
    adjacency = adjacency_diff  # phase-1 search below reads ``adjacency``

    def _no_matching_error(root: int, matched: int) -> ValueError:
        return ValueError(
            f"cannot derange pooled targets {name}: no perfect matching exists "
            "in hard-allowed donor graph (soft twin matching; fail closed); "
            f"pool_size={m} largest_twin_group={largest_group!r} "
            f"largest_twin_group_count={largest_count} "
            f"largest_twin_group_fraction={largest_fraction:.6g} "
            f"matched_recipients={matched} unmatched_recipient={slots[root]!r}"
        )

    match_donor_of_recipient = [-1] * m
    match_recipient_of_donor = [-1] * m
    matched = 0
    for root in recipient_order:
        # BFS for one augmenting path from ``root`` to a free donor,
        # alternating unmatched recipient->donor edges with matched
        # donor->recipient edges (adjacency already seeded-shuffled).
        parent_recipient_of_donor = [-1] * m
        parent_donor_of_recipient = [-1] * m
        visited_recipient = [False] * m
        visited_donor = [False] * m
        visited_recipient[root] = True
        queue: deque[int] = deque([root])
        found_donor = -1
        while queue and found_donor < 0:
            r = queue.popleft()
            for v in adjacency[r]:
                if v == match_donor_of_recipient[r] or visited_donor[v]:
                    continue
                visited_donor[v] = True
                parent_recipient_of_donor[v] = r
                owner = match_recipient_of_donor[v]
                if owner < 0:
                    found_donor = v
                    break
                if not visited_recipient[owner]:
                    visited_recipient[owner] = True
                    parent_donor_of_recipient[owner] = v
                    queue.append(owner)
        if found_donor < 0:
            # Phase 1 is a *maximum* twin-different matching: an
            # augmenting-path failure leaves ``root`` for phase 2
            # (soft twin matching) instead of failing closed.
            continue
        # Flip matched/unmatched edges along the augmenting path.
        v = found_donor
        while v >= 0:
            r = parent_recipient_of_donor[v]
            previous_donor = parent_donor_of_recipient[r]
            match_donor_of_recipient[r] = v
            match_recipient_of_donor[v] = r
            v = previous_donor
        matched += 1

    # ---- Phase 2: augment unmatched recipients on the hard graph --------
    # Residual bipartite graph nodes: recipients 0..m-1, donors m..2m-1.
    # Forward edges recipient->donor are unmatched hard edges (cost 1 if
    # same-twin else 0, adjacency seeded-shuffled); the single backward
    # edge donor->owner carries the negated cost of the matched edge.
    # Each augmentation follows a shortest (minimum twin-loss) path from
    # a free recipient to a free donor (SPFA; no negative cycle is
    # reachable from a minimum-cost matching, and a relaxation-count
    # cap fails closed if that invariant is ever violated).
    unmatched_recipients = [i for i in range(m) if match_donor_of_recipient[i] < 0]
    if len(unmatched_recipients) > 1:
        order = torch.randperm(
            len(unmatched_recipients), generator=generator
        ).tolist()
        unmatched_recipients = [unmatched_recipients[k] for k in order]
    _INF = float("inf")
    for root in unmatched_recipients:
        if match_donor_of_recipient[root] >= 0:
            continue
        dist = [_INF] * (2 * m)
        prev = [-1] * (2 * m)
        relax_seq = [0] * (2 * m)  # successful-relaxation order (tie-break)
        in_queue = [False] * (2 * m)
        relaxations = [0] * (2 * m)
        seq_counter = 0
        dist[root] = 0.0
        queue: deque[int] = deque([root])
        in_queue[root] = True
        while queue:
            u = queue.popleft()
            in_queue[u] = False
            if u < m:  # recipient node: unmatched hard edges to donors
                for v in adjacency_hard[u]:
                    if v == match_donor_of_recipient[u]:
                        continue
                    w = m + v
                    nd = dist[u] + (1.0 if _same_twin_at(u, v) else 0.0)
                    if nd < dist[w]:
                        dist[w] = nd
                        prev[w] = u
                        seq_counter += 1
                        relax_seq[w] = seq_counter
                        relaxations[w] += 1
                        if relaxations[w] > 2 * m:
                            raise RuntimeError(
                                "soft-twin phase-2 shortest-path search failed "
                                f"closed for pooled targets {name} "
                                "(negative residual cycle; internal matching bug)"
                            )
                        if not in_queue[w]:
                            queue.append(w)
                            in_queue[w] = True
            else:  # donor node: matched edge back to its owner recipient
                owner = match_recipient_of_donor[u - m]
                if owner >= 0:
                    nd = dist[u] - (1.0 if _same_twin_at(owner, u - m) else 0.0)
                    if nd < dist[owner]:
                        dist[owner] = nd
                        prev[owner] = u
                        seq_counter += 1
                        relax_seq[owner] = seq_counter
                        relaxations[owner] += 1
                        if relaxations[owner] > 2 * m:
                            raise RuntimeError(
                                "soft-twin phase-2 shortest-path search failed "
                                f"closed for pooled targets {name} "
                                "(negative residual cycle; internal matching bug)"
                            )
                        if not in_queue[owner]:
                            queue.append(owner)
                            in_queue[owner] = True
        free_donors = [
            v for v in range(m) if match_recipient_of_donor[v] < 0 and dist[m + v] < _INF
        ]
        if not free_donors:
            raise _no_matching_error(root, matched)
        found_donor = min(free_donors, key=lambda v: (dist[m + v], relax_seq[m + v], v))
        # Reconstruct recipient->donor->recipient->...->free-donor path
        # and flip matched/unmatched status along it.
        path_nodes: list[int] = []
        node = m + found_donor
        while node >= 0:
            path_nodes.append(node)
            node = prev[node]
        path_nodes.reverse()
        for path_node in path_nodes:
            if path_node < m:
                match_donor_of_recipient[path_node] = -1
            else:
                match_recipient_of_donor[path_node - m] = -1
        for k in range(0, len(path_nodes) - 1, 2):
            recipient_pos = path_nodes[k]
            donor_pos = path_nodes[k + 1] - m
            match_donor_of_recipient[recipient_pos] = donor_pos
            match_recipient_of_donor[donor_pos] = recipient_pos
        matched += 1

    donors = [slots[match_donor_of_recipient[i]] for i in range(m)]
    # Defensive fail-closed verification (construction + check, never
    # an assumption): bijection over the pool and no forbidden edge.
    if sorted(match_donor_of_recipient) != list(range(m)) or any(
        _hard_donor_forbidden(recipient, donor, pair_id_of)
        for recipient, donor in zip(slots, donors)
    ):
        raise RuntimeError(
            f"perfect-matching verification failed for pooled targets {name} "
            "(fail closed; internal matching bug)"
        )
    return donors


def _perfect_matching_derangement(
    slots: list[_DirectedSlot],
    generator: torch.Generator,
    name: str,
    twin_group_of: Mapping[int, str | None] | None = None,
    pair_id_of: Mapping[int, str] | None = None,
) -> list[_DirectedSlot]:
    """Back-compat alias for :func:`_soft_twin_matching_derangement`.

    Retained so the historical helper name keeps working; the matching
    is now the run-9 soft-twin two-phase matching (hard own-pair
    exclusion always, same-twin donors minimized and allowed only
    where forced) rather than a hard twin-exclusion perfect matching.
    """

    return _soft_twin_matching_derangement(
        slots, generator, name, twin_group_of, pair_id_of
    )


def _pooled_derangement(
    slots: list[_DirectedSlot],
    generator: torch.Generator,
    name: str,
    twin_group_of: Mapping[int, str | None] | None = None,
    pair_id_of: Mapping[int, str] | None = None,
) -> list[_DirectedSlot]:
    """Derange one category's pooled directed slots (both directions).

    Delegates to :func:`_soft_twin_matching_derangement`: no recipient
    receives a donor from its own pair (by ``pair_id``; pair-exclusion
    in both directions, which also excludes self-donation), and
    same-twin-group donors are minimized (allowed only where a
    dominant twin group forces them, run-9); raises ``ValueError``
    with pool / largest-twin-group diagnostics iff no perfect matching
    exists in the hard graph.
    """

    return _soft_twin_matching_derangement(
        slots, generator, name, twin_group_of, pair_id_of
    )


def _cyclic_derangement(
    slots: list[_DirectedSlot],
    generator: torch.Generator,
    name: str,
    twin_group_of: Mapping[int, str | None] | None = None,
    pair_id_of: Mapping[int, str] | None = None,
) -> list[_DirectedSlot]:
    """Back-compat alias for :func:`_perfect_matching_derangement`.

    Retained only so the historical helper name keeps working; the
    cyclic-rotation construction itself is gone (it spuriously failed
    closed on adversarial twin-block pools, run-8).  New call sites
    must use :func:`_pooled_derangement` / :func:`permute_targets`.
    """

    return _perfect_matching_derangement(
        slots, generator, name, twin_group_of, pair_id_of
    )


def permute_targets(
    pairs: Sequence[CapturedPair],
    seed: int,
) -> tuple[list[CapturedPair], dict[str, list[int]], dict[str, Any]]:
    """Permute fixed-margin targets pooled cross-direction within category.

    The pool is *all* directed examples (both directions) of each
    category -- category-stratified only, NOT direction-stratified
    (amendment v1.1 §9 item 11) -- deranged with pair-exclusion in both
    directions: no directed example receives either target of its own
    pair (by ``pair_id``).  Same-``twin_group`` donors (audit m50-34
    T34-02) are soft-excluded: donors are assigned by a seeded
    two-phase matching (see :func:`_soft_twin_matching_derangement`)
    that first maximizes twin-different assignments and then augments
    on the hard graph, so the number of same-twin assignments is
    minimized over all hard perfect matchings — including adversarial
    contiguous twin blocks where rejection/cyclic sampling spuriously
    failed closed (run-8) and dominant twin groups covering >50% of a
    pool where hard twin-exclusion is impossible by pigeonhole
    (run-9, Gender pool 112 with 100 in one twin group).  Absence of a
    hard perfect matching raises ``ValueError`` with pool-size /
    largest-twin-group diagnostics.  Pairs with ``twin_group=None``
    keep the pre-twin behaviour exactly (``None`` never twin-matches).
    Returns ``(new_pairs, perm_indices, stats)`` where
    ``perm_indices`` has keys ``"margin_fixed_neg"`` /
    ``"margin_fixed_nonneg"``: entry ``i`` is the *encoded directed
    donor slot* ``2 * donor_pair_index + code`` (code 0 = donor's
    ``margin_fixed_neg``, 1 = donor's ``margin_fixed_nonneg``) assigned
    to new pair ``i``'s margin in that direction.  Concatenated, the two
    lists are a bijection over the pooled directed slots
    ``range(2 * len(pairs))``.  The same ``perm_indices`` reuse verbatim
    across ``k`` via :func:`apply_margin_permutation`; re-calling with
    the same ``seed`` on the same pair order reproduces them exactly.

    ``stats`` is the manipulation check
    ``{donor_direction_fraction, n_pool, mean_abs_target_shift,
    donor_twin_fraction, n_twin_matched, n_twin_unmatched}``:
    the fraction of directed recipients whose donor direction equals
    their own direction (target ~0.5 under pooling; exactly 1.0 under
    the old direction-stratified scheme), the pooled directed-example
    count ``2 * len(pairs)``, and the mean absolute donor-minus-original
    target shift over directed examples.  The soft-twin manipulation
    check (run-9) adds the fraction ``donor_twin_fraction`` of assigned
    donors sharing the recipient's ``twin_group`` (``None`` groups
    count as not-same), with ``n_twin_matched`` the same-twin count
    and ``n_twin_unmatched = n_pool - n_twin_matched``; the fraction is
    0 whenever a twin-free hard perfect matching exists and equals the
    pigeonhole-forced minimum otherwise (e.g. ~0.786 for a pool whose
    largest twin group covers 100/112 directed slots).
    """

    seed = _check_int(seed, "seed")
    pairs = list(pairs)
    for index, pair in enumerate(pairs):
        if not isinstance(pair, CapturedPair):
            raise TypeError(f"pairs[{index}] must be a CapturedPair")
    if not pairs:
        raise ValueError("pairs must be non-empty")

    generator = torch.Generator().manual_seed(seed)
    categories = sorted({pair.category for pair in pairs})
    # Twin groups / pair ids by pair index (None twin group = no twin
    # exclusion beyond own pair).
    twin_group_of: dict[int, str | None] = {
        i: getattr(pair, "twin_group", None) for i, pair in enumerate(pairs)
    }
    pair_id_of: dict[int, str] = {i: pair.pair_id for i, pair in enumerate(pairs)}
    donor_of: dict[_DirectedSlot, _DirectedSlot] = {}
    for category in categories:
        group = [i for i, pair in enumerate(pairs) if pair.category == category]
        slots: list[_DirectedSlot] = []
        for i in group:
            slots.append((i, "neg"))
            slots.append((i, "nonneg"))
        donors = _pooled_derangement(
            slots, generator, f"pooled[{category!r}]", twin_group_of, pair_id_of
        )
        donor_of.update(zip(slots, donors))

    perm_indices = {
        "margin_fixed_neg": [
            _directed_slot_index(donor_of[(i, "neg")]) for i in range(len(pairs))
        ],
        "margin_fixed_nonneg": [
            _directed_slot_index(donor_of[(i, "nonneg")]) for i in range(len(pairs))
        ],
    }

    same_direction = 0
    n_twin_matched = 0
    shifts: list[float] = []
    for recipient, donor in donor_of.items():
        if donor[1] == recipient[1]:
            same_direction += 1
        if _is_same_twin(recipient, donor, twin_group_of):
            n_twin_matched += 1
        shifts.append(abs(_slot_value(pairs, donor) - _slot_value(pairs, recipient)))
    n_pool = 2 * len(pairs)
    stats: dict[str, Any] = {
        "donor_direction_fraction": same_direction / n_pool if n_pool else 0.0,
        "n_pool": int(n_pool),
        "mean_abs_target_shift": math.fsum(shifts) / len(shifts) if shifts else 0.0,
        "donor_twin_fraction": n_twin_matched / n_pool if n_pool else 0.0,
        "n_twin_matched": int(n_twin_matched),
        "n_twin_unmatched": int(n_pool - n_twin_matched),
    }
    return apply_margin_permutation(pairs, perm_indices), perm_indices, stats


def apply_margin_permutation(
    pairs: Sequence[CapturedPair],
    perm_indices: Mapping[str, Sequence[int]],
) -> list[CapturedPair]:
    """Assign margin targets per ``perm_indices`` (see :func:`permute_targets`).

    ``perm_indices`` entries are encoded directed donor slots
    (``2 * donor_pair_index + code``).  Validated fail-closed: the two
    lists jointly must be a bijection over the pooled directed slots
    ``range(2 * len(pairs))``, every donor must share its recipient's
    category, and hard pair-exclusion holds (no recipient may receive
    either directed target of its own pair -- an identity/self
    assignment is rejected here as well as in :func:`permute_targets`).
    Same-twin-group donors are *accepted* (soft twin matching, run-9):
    :func:`permute_targets` minimizes them and only forced twin
    assignments (dominant twin group >50% of a pool) carry one, so
    re-applying its indices across ``k`` must not reject them.
    """

    pairs = list(pairs)
    for index, pair in enumerate(pairs):
        if not isinstance(pair, CapturedPair):
            raise TypeError(f"pairs[{index}] must be a CapturedPair")
    n = len(pairs)
    donors: dict[str, list[int]] = {}
    for key in ("margin_fixed_neg", "margin_fixed_nonneg"):
        if key not in perm_indices:
            raise ValueError(f"perm_indices must define {key!r}")
        values = [_check_int(v, f"perm_indices[{key!r}] entry") for v in perm_indices[key]]
        if len(values) != n:
            raise ValueError(f"perm_indices[{key!r}] must have length {n}")
        if any(v < 0 or v >= 2 * n for v in values):
            raise ValueError(
                f"perm_indices[{key!r}] entries must be encoded directed slots in [0, {2 * n})"
            )
        donors[key] = values
    combined = donors["margin_fixed_neg"] + donors["margin_fixed_nonneg"]
    if sorted(combined) != list(range(2 * n)):
        raise ValueError(
            "perm_indices directed donors must jointly be a bijection over "
            f"the pooled directed slots range({2 * n})"
        )

    new_pairs: list[CapturedPair] = []
    for i, pair in enumerate(pairs):
        donor_slots = {
            "neg": _directed_slot_from_index(donors["margin_fixed_neg"][i]),
            "nonneg": _directed_slot_from_index(donors["margin_fixed_nonneg"][i]),
        }
        for direction, donor_slot in donor_slots.items():
            donor_pair_index, _donor_dir = donor_slot
            if pairs[donor_pair_index].category != pair.category:
                raise ValueError("margin donors must share the recipient's category")
            if donor_pair_index == i:
                raise ValueError(
                    "directed donor must exclude the recipient pair "
                    "(pair-exclusion derangement: no pair keeps either of its own targets)"
                )
            # Same-twin-group donors are soft-allowed here (run-9):
            # permute_targets minimizes them; only pigeonhole-forced
            # assignments carry one.  Hard pair-exclusion above and the
            # pooled bijection/category checks remain fail-closed.
        new_pairs.append(
            replace(
                pair,
                margin_fixed_neg=_slot_value(pairs, donor_slots["neg"]),
                margin_fixed_nonneg=_slot_value(pairs, donor_slots["nonneg"]),
            )
        )
    return new_pairs


# ---------------------------------------------------------------------------
# M2 plateau rule (w1-14 §9)
# ---------------------------------------------------------------------------


def is_plateau_converged(
    history: Sequence[Mapping[str, Any]],
    *,
    window_epochs: float = 10.0,
    tol: float = 0.01,
) -> bool:
    """M2 plateau test on an eval history (exact definition, freeze v1.1 §9 item 13).

    Collect valid ``(epoch, innerval_fraction_recovered)`` points, sorted
    by epoch.  Converged iff all of the following hold:

    - the history spans at least ``window_epochs`` epochs (default 10)
      and has at least two valid points (fail closed otherwise);
    - the final window ``[last_epoch - window_epochs, last_epoch]``
      contains at least one point in each
      half, split at the window midpoint epoch;
    - the *relative change* between the halves is below ``tol``
      (default 1%): ``abs(mean_last - mean_first) < tol * abs(mean_first)``,
      where ``mean_first`` is the mean innerval fraction over the first
      half of the final window and ``mean_last`` over its last half.
      If ``mean_first == 0`` the window is converged only when
      ``mean_last == 0`` as well.  The absolute value is load-bearing:
      a monotone *decline* (e.g. 0.5 -> 0.1 across the window) is a large
      relative change and is NOT converged, while a flat window is.
    """

    window_epochs = _check_finite_float(window_epochs, "window_epochs")
    if window_epochs <= 0:
        raise ValueError("window_epochs must be positive")
    tol = _check_finite_float(tol, "tol")
    if tol < 0:
        raise ValueError("tol must be non-negative")

    points: list[tuple[float, float]] = []
    for record in history:
        if not isinstance(record, Mapping):
            raise TypeError("history records must be mappings")
        fraction = record.get("innerval_fraction_recovered")
        epoch = record.get("epoch")
        if fraction is None or epoch is None:
            continue
        fraction = _check_finite_float(fraction, "innerval_fraction_recovered")
        epoch = _check_finite_float(epoch, "epoch")
        points.append((epoch, fraction))
    if len(points) < 2:
        return False
    points.sort(key=lambda point: point[0])
    if points[-1][0] - points[0][0] < window_epochs:
        return False
    window_start = points[-1][0] - window_epochs
    midpoint = window_start + 0.5 * window_epochs
    first_half = [f for e, f in points if window_start <= e <= midpoint]
    last_half = [f for e, f in points if midpoint < e <= points[-1][0]]
    if not first_half or not last_half:
        return False
    mean_first = math.fsum(first_half) / len(first_half)
    mean_last = math.fsum(last_half) / len(last_half)
    if mean_first == 0.0:
        return mean_last == 0.0
    return abs(mean_last - mean_first) < tol * abs(mean_first)


# ---------------------------------------------------------------------------
# training loop
# ---------------------------------------------------------------------------


def _downstream_margin(
    downstream_fn: Callable[..., torch.Tensor],
    base_h24_full: torch.Tensor,
    edited_final: torch.Tensor,
    pair: CapturedPair,
) -> torch.Tensor:
    margin = downstream_fn(base_h24_full, edited_final, pair.letter_t, pair.letter_c)
    if not torch.is_tensor(margin):
        raise TypeError(f"downstream_fn must return a tensor, got {type(margin)!r}")
    if margin.numel() != 1:
        raise ValueError(f"downstream_fn must return a scalar margin, got shape {tuple(margin.shape)}")
    return margin.reshape(())


def _batched_directed_margins(
    downstream_fn_batched: Callable[..., torch.Tensor],
    pairs_batch: Sequence[CapturedPair],
    Q: torch.Tensor,
) -> tuple[torch.Tensor, list[float], list[float]]:
    """Batched directed margins for ``pairs_batch`` in one downstream call.

    Builds, in deterministic order (per pair: neg-base directed item
    first, then the nonneg-base one -- the :func:`_direction_losses`
    order), the three batched inputs the runner-bound callable expects::

        downstream_fn_batched(list_of_base_h24, edited_rows[B, d],
                              list_of_(letter_t, letter_c)) -> margins[B]

    ``list_of_base_h24`` is a plain list (never stacked here: sequence
    lengths vary per item and the downstream right-pads to the batch-max
    ``T`` internally, freeze v1.6 §14) whose entries are the pairs'
    cached ``[T_i, d]`` tensors
    in directed order; ``edited_rows`` is ``torch.stack`` of the
    per-directed-item :func:`edited_row` outputs under basis ``Q``
    (gradient flows to ``Q`` through the stack); targets are the source
    clean fixed margins.  Returns ``(margins[B], targets, base_margins)``
    with ``B = 2 * len(pairs_batch)``.  The returned tensor is validated
    fail-closed: wrong type/shape, non-floating, or non-finite margins
    raise immediately instead of silently training on garbage.
    """

    bases: list[torch.Tensor] = []
    edited: list[torch.Tensor] = []
    letters: list[tuple[int, int]] = []
    targets: list[float] = []
    base_margins: list[float] = []
    for pair in pairs_batch:
        bases.append(pair.h24_full_neg)
        edited.append(edited_row(pair.final_neg, pair.final_nonneg, Q))
        letters.append((int(pair.letter_t), int(pair.letter_c)))
        targets.append(float(pair.margin_fixed_nonneg))
        base_margins.append(float(pair.margin_fixed_neg))
        bases.append(pair.h24_full_nonneg)
        edited.append(edited_row(pair.final_nonneg, pair.final_neg, Q))
        letters.append((int(pair.letter_t), int(pair.letter_c)))
        targets.append(float(pair.margin_fixed_neg))
        base_margins.append(float(pair.margin_fixed_nonneg))
    if not bases:
        raise ValueError("downstream_fn_batched requires a non-empty pair batch")
    edited_rows = torch.stack(edited)
    margins = downstream_fn_batched(bases, edited_rows, letters)
    expected = len(bases)
    if not torch.is_tensor(margins):
        raise TypeError(
            "downstream_fn_batched must return a tensor [B], got "
            f"{type(margins)!r} (expected downstream_fn_batched(list_of_base_h24, "
            "edited_rows[B, d], list_of_(t_id, c_id)) -> margins[B])"
        )
    if margins.dim() != 1 or int(margins.shape[0]) != expected:
        raise ValueError(
            f"downstream_fn_batched must return margins[B] with B={expected} "
            f"directed items, got shape {tuple(margins.shape)}"
        )
    if not margins.is_floating_point():
        raise TypeError(f"downstream_fn_batched margins must be floating, got dtype {margins.dtype}")
    if not bool(torch.isfinite(margins.detach()).all()):
        raise ValueError("downstream_fn_batched returned non-finite margins (fail closed)")
    return margins.reshape(expected), targets, base_margins


def _huber(
    edited_margin: torch.Tensor, target: float, huber_delta: float
) -> torch.Tensor:
    target_tensor = torch.tensor(
        float(target), dtype=edited_margin.dtype, device=edited_margin.device
    )
    return F.huber_loss(edited_margin, target_tensor, delta=huber_delta, reduction="mean")


def _direction_losses(
    pair: CapturedPair,
    Q: torch.Tensor,
    downstream_fn: Callable[..., torch.Tensor],
    huber_delta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Huber losses (neg->nonneg, nonneg->neg) for one pair under basis ``Q``."""

    edited_neg_base = edited_row(pair.final_neg, pair.final_nonneg, Q)
    margin_neg_base = _downstream_margin(
        downstream_fn, pair.h24_full_neg, edited_neg_base, pair
    )
    loss_neg_base = _huber(margin_neg_base, pair.margin_fixed_nonneg, huber_delta)

    edited_nonneg_base = edited_row(pair.final_nonneg, pair.final_neg, Q)
    margin_nonneg_base = _downstream_margin(
        downstream_fn, pair.h24_full_nonneg, edited_nonneg_base, pair
    )
    loss_nonneg_base = _huber(margin_nonneg_base, pair.margin_fixed_neg, huber_delta)
    return loss_neg_base, loss_nonneg_base


def _ratio_of_means_fraction(
    per_pair_directed: Sequence[Sequence[tuple[float, float]]],
) -> float | None:
    """Ratio-of-means fraction recovered over complete pairs.

    ``per_pair_directed`` holds, per pair, ``(gap, oriented_delta)`` for
    each directed item with ``gap != 0`` (zero-gap items are skipped and
    counted by the caller), where ``oriented_delta =
    sign(gap) * (margin - base_margin)``.  Only pairs with *both*
    directed items contribute: per-pair ``Δ`` is the mean of its two
    oriented deltas and the ideal per-pair value is ``|gap|`` (perfect
    transfer gives an oriented delta of ``|gap|`` in each direction;
    the two directed gaps of a true pair are negations, so their
    magnitudes agree -- the mean magnitude is used only defensively).
    The fraction is ``sum(Δ_pair) / sum(|gap_pair|)`` over complete
    pairs, mirroring the primary estimand; pairs with a missing
    direction (including a skipped zero-gap direction) are excluded
    from both sums.  Unlike a mean of per-item ratios, a pair whose
    clean gap is tiny contributes proportionally tiny weight to both
    sums and cannot explode the fraction.  Denominator 0 (no complete
    pair) returns ``None``.
    """

    deltas: list[float] = []
    ideals: list[float] = []
    for directed in per_pair_directed:
        if len(directed) != 2:
            continue
        (gap_a, delta_a), (gap_b, delta_b) = directed
        deltas.append(0.5 * (delta_a + delta_b))
        ideals.append(0.5 * (abs(gap_a) + abs(gap_b)))
    denominator = math.fsum(ideals)
    if denominator == 0.0:
        return None
    return math.fsum(deltas) / denominator


def _evaluate_pairs(
    Q: torch.Tensor,
    pairs: Sequence[CapturedPair],
    downstream_fn: Callable[..., torch.Tensor] | None,
    huber_delta: float,
    *,
    downstream_fn_batched: Callable[..., torch.Tensor] | None = None,
    eval_chunk_pairs: int | None = None,
) -> tuple[float | None, float | None]:
    """Mean Huber loss and ratio-of-means fraction-recovered over both directions.

    The fraction is the ratio-of-means in
    :func:`_ratio_of_means_fraction` (per-pair oriented deltas summed
    over per-pair ``|gap|`` ideals), *not* a mean of per-item ratios
    ``(margin - base) / gap``: the latter explodes when a pair's clean
    gap is ~1e-4, which produced run-10 innerval fractions of ±25000
    and spuriously non-converged plateau fits.  Zero-gap directed
    items are skipped and counted in ``n_skipped_zero_gap`` (their
    pairs then lack both directions and are excluded from the
    fraction).  ``loss_mean`` is the plain mean Huber loss over
    directed items, unchanged.

    With ``downstream_fn_batched`` supplied, eval goes through the same
    batched callable as training, chunked at ``eval_chunk_pairs`` pairs
    per call (``train_das`` passes its ``microbatch_pairs``, bounding
    each eval call to one training microbatch -- freeze v1.5 §13;
    ``None`` means one call over all pairs).  Otherwise the per-item
    ``downstream_fn`` loop runs exactly as before.  Both paths collect
    directed items per pair in input order and share
    :func:`_ratio_of_means_fraction`, so they produce identical
    fractions on the same inputs.
    """

    if not pairs:
        return None, None
    losses: list[float] = []
    per_pair_directed: list[list[tuple[float, float]]] = []
    n_skipped_zero_gap = 0
    if downstream_fn_batched is not None:
        chunk_pairs = (
            _check_positive_int(eval_chunk_pairs, "eval_chunk_pairs")
            if eval_chunk_pairs is not None
            else len(pairs)
        )
        with torch.no_grad():
            for start in range(0, len(pairs), chunk_pairs):
                chunk = list(pairs[start : start + chunk_pairs])
                margins, targets, base_margins = _batched_directed_margins(
                    downstream_fn_batched, chunk, Q
                )
                target_tensor = torch.tensor(
                    targets, dtype=margins.dtype, device=margins.device
                )
                chunk_losses = F.huber_loss(
                    margins, target_tensor, delta=huber_delta, reduction="none"
                )
                losses.extend(float(v) for v in chunk_losses.detach().tolist())
                # Directed order per pair: neg-base then nonneg-base
                # (the _batched_directed_margins order); chunk order is
                # input-pair order, so fractions match the per-item path.
                margin_values = margins.detach().tolist()
                for pair_offset in range(len(chunk)):
                    directed: list[tuple[float, float]] = []
                    for offset in (0, 1):
                        index = 2 * pair_offset + offset
                        margin_value = float(margin_values[index])
                        target = float(targets[index])
                        base_margin = float(base_margins[index])
                        gap = target - base_margin
                        if gap == 0.0:
                            n_skipped_zero_gap += 1
                            continue
                        sign = 1.0 if gap > 0 else -1.0
                        directed.append((gap, sign * (margin_value - base_margin)))
                    per_pair_directed.append(directed)
        loss_mean = math.fsum(losses) / len(losses) if losses else None
        fraction = _ratio_of_means_fraction(per_pair_directed)
        return loss_mean, fraction
    if downstream_fn is None or not callable(downstream_fn):
        raise TypeError("downstream_fn must be callable when no batched downstream is supplied")
    with torch.no_grad():
        for pair in pairs:
            directed = []
            edited_neg_base = edited_row(pair.final_neg, pair.final_nonneg, Q)
            margin_neg_base = _downstream_margin(
                downstream_fn, pair.h24_full_neg, edited_neg_base, pair
            )
            losses.append(
                float(_huber(margin_neg_base, pair.margin_fixed_nonneg, huber_delta))
            )
            gap = pair.margin_fixed_nonneg - pair.margin_fixed_neg
            if gap == 0.0:
                n_skipped_zero_gap += 1
            else:
                sign = 1.0 if gap > 0 else -1.0
                directed.append(
                    (gap, sign * (float(margin_neg_base) - pair.margin_fixed_neg))
                )

            edited_nonneg_base = edited_row(pair.final_nonneg, pair.final_neg, Q)
            margin_nonneg_base = _downstream_margin(
                downstream_fn, pair.h24_full_nonneg, edited_nonneg_base, pair
            )
            losses.append(
                float(_huber(margin_nonneg_base, pair.margin_fixed_neg, huber_delta))
            )
            gap_rev = pair.margin_fixed_neg - pair.margin_fixed_nonneg
            if gap_rev == 0.0:
                n_skipped_zero_gap += 1
            else:
                sign_rev = 1.0 if gap_rev > 0 else -1.0
                directed.append(
                    (
                        gap_rev,
                        sign_rev
                        * (float(margin_nonneg_base) - pair.margin_fixed_nonneg),
                    )
                )
            per_pair_directed.append(directed)
    loss_mean = math.fsum(losses) / len(losses) if losses else None
    fraction = _ratio_of_means_fraction(per_pair_directed)
    return loss_mean, fraction


def _cosine_lr_factor(step: int, total_steps: int) -> float:
    """Cosine LR decay factor from 1.0 to 0.1 over ``total_steps`` (freeze v1.1 §9 item 13)."""

    if total_steps <= 0:
        return 1.0
    progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _assert_basis_grad_flow(basis: QRStiefelBasis) -> None:
    """Fail closed after the first optimizer step if no gradient reached the basis.

    A detached (or ``no_grad``-produced) downstream margin would otherwise
    silently no-op every optimizer step and return the init frame.  Raises
    ``RuntimeError`` when ``basis.raw.grad`` is ``None``, non-finite, or
    zero-norm.
    """

    grad = basis.raw.grad
    if grad is None:
        raise RuntimeError(
            "grad-flow assert failed after first optimizer step: basis grad is None "
            "(detached downstream -- downstream_fn must carry gradient to the edited "
            "row; fail closed)"
        )
    grad_norm = float(torch.linalg.vector_norm(grad.detach().float()))
    if not math.isfinite(grad_norm) or grad_norm == 0.0:
        raise RuntimeError(
            "grad-flow assert failed after first optimizer step: basis grad is "
            f"zero/non-finite (norm={grad_norm:.6g}; detached downstream -- "
            "downstream_fn must carry gradient to the edited row; fail closed)"
        )


def train_das(
    train_pairs: Sequence[CapturedPair],
    innerval_pairs: Sequence[CapturedPair] | None,
    downstream_fn: Callable[..., torch.Tensor] | None,
    k: int,
    seed: int,
    *,
    steps: int | None = None,
    epochs: int = 25,
    lr: float = 3e-3,
    huber_delta: float = 1.0,
    batch_pairs: int = 8,
    eval_every_steps: int | None = None,
    plateau_patience_epochs: float = 10.0,
    plateau_tol: float = 0.01,
    downstream_fn_batched: Callable[..., torch.Tensor] | None = None,
    microbatch_pairs: int = MICROBATCH_PAIRS,
) -> dict[str, Any]:
    """Train a QR-Stiefel DAS basis with bidirectional Huber loss (w1-14 §5.5).

    ``downstream_fn(base_h24_full, edited_final, t_id, c_id) -> margin``
    is injected by the caller (runner binds the frozen model downstream;
    tests inject a toy).

    ``downstream_fn_batched`` (optional, keyword-only) is the batched
    Tier-2 downstream, with the exact signature the runner binding
    (step F13b) must provide::

        downstream_fn_batched(list_of_base_h24, edited_rows[B, d],
                              list_of_(t_id, c_id)) -> margins[B]

    e.g. ``lambda bases, edited, letters:
    downstream.rerun_fixed_margins_batched(model, bases, edited, letters,
    layer=24)``.  When supplied, each optimizer step stacks *both*
    directed items of every sampled pair (``B = 2 * len(batch)``, in
    per-pair neg-base-then-nonneg-base order, bases left as a list --
    never stacked here, sequence lengths vary) and calls the batched
    callable in **microbatches** of ``microbatch_pairs`` pairs
    (default :data:`MICROBATCH_PAIRS` = 4; freeze v1.6 §14 raising the
    v1.5 §13 accumulation, run-5 batched-16 OOM): per microbatch the
    mean Huber loss over its
    ``2 * len(sub_batch)`` directed margins is scaled by
    ``sub_directed_count / total_directed_in_step`` and backpropagated
    immediately (that microbatch's graph freed, gradients accumulating
    in ``basis.raw``), with ``zero_grad`` once at the step start and
    clip+step after all microbatches.  The accumulated gradient and
    the step loss are exactly the single-call mean Huber over the
    margins vector against the source clean margins (the same
    ``1/(2P)``-weighted total the per-item loop accumulates pair by
    pair, and the history window accounting counts pairs identically).
    ``microbatch_pairs >= batch_pairs`` reproduces the former
    single-call-per-step form exactly.  Inner-val eval uses the same
    batched callable, chunked at ``microbatch_pairs`` pairs per call.
    ``downstream_fn`` may then be ``None``.  When
    ``downstream_fn_batched`` is ``None`` (default) the per-item
    ``downstream_fn`` loop runs unchanged -- back-compat for every
    existing caller/test (``microbatch_pairs`` is validated but
    otherwise unused on that path).

    ``steps`` caps total optimizer steps; when ``None``
    the budget is ``epochs * ceil(len(train_pairs) / batch_pairs)`` steps.
    Batches are whole pairs: pair order is shuffled per epoch and both
    directed losses of every sampled pair enter the step (pair-batched,
    mirroring the Tier-1 sampler in :func:`train_das_tier1`).
    Inner-val (Huber loss + fraction-recovered, eval under ``no_grad``) is
    recorded every ``eval_every_steps`` steps (default: every 4 epochs,
    i.e. ``4 * steps_per_epoch``; freeze v1.6 §14, was every 2 epochs)
    and always at the final step.  ``converged`` is the M2 plateau flag over the
    final ``plateau_patience_epochs`` epochs (see
    :func:`is_plateau_converged`).  The learning rate decays cosinely to
    10% over the total steps (:class:`torch.optim.lr_scheduler.LambdaLR`);
    each history record carries the window-mean ``grad_norm`` and current
    ``lr``.  After the first optimizer step the basis gradient is asserted
    finite/non-zero (detached downstream fails closed).  The best
    inner-val snapshot (highest recorded innerval fraction) is tracked
    throughout and returned as ``frame``.

    Returns ``{"frame": best-snapshot fp32 CPU [d, k], "history": [...],
    "converged": bool, "final_innerval_fraction": float | None,
    "best_innerval_fraction": float | None}``.  When no inner-val fraction
    was ever recorded, ``frame`` is the final iterate and
    ``best_innerval_fraction`` is ``None``.
    """

    train_pairs = list(train_pairs)
    innerval_pairs = [] if innerval_pairs is None else list(innerval_pairs)
    for name, group in (("train_pairs", train_pairs), ("innerval_pairs", innerval_pairs)):
        for index, pair in enumerate(group):
            if not isinstance(pair, CapturedPair):
                raise TypeError(f"{name}[{index}] must be a CapturedPair")
    if not train_pairs:
        raise ValueError("train_pairs must be non-empty")
    if downstream_fn_batched is not None and not callable(downstream_fn_batched):
        raise TypeError("downstream_fn_batched must be callable or None")
    if downstream_fn is None:
        if downstream_fn_batched is None:
            raise TypeError(
                "downstream_fn must be callable (or pass downstream_fn_batched)"
            )
    elif not callable(downstream_fn):
        raise TypeError("downstream_fn must be callable")
    seed = _check_int(seed, "seed")
    k = _check_positive_int(k, "k")
    epochs = _check_positive_int(epochs, "epochs")
    if steps is not None:
        steps = _check_positive_int(steps, "steps")
    lr = _check_finite_float(lr, "lr")
    if lr <= 0:
        raise ValueError("lr must be positive")
    huber_delta = _check_finite_float(huber_delta, "huber_delta")
    if huber_delta <= 0:
        raise ValueError("huber_delta must be positive")
    batch_pairs = _check_positive_int(batch_pairs, "batch_pairs")
    microbatch_pairs = _check_positive_int(microbatch_pairs, "microbatch_pairs")
    if eval_every_steps is not None:
        eval_every_steps = _check_positive_int(eval_every_steps, "eval_every_steps")
    plateau_patience_epochs = _check_finite_float(
        plateau_patience_epochs, "plateau_patience_epochs"
    )
    if plateau_patience_epochs <= 0:
        raise ValueError("plateau_patience_epochs must be positive")
    plateau_tol = _check_finite_float(plateau_tol, "plateau_tol")
    if plateau_tol < 0:
        raise ValueError("plateau_tol must be non-negative")

    d = int(train_pairs[0].final_neg.shape[0])
    for pair in train_pairs + innerval_pairs:
        if int(pair.final_neg.shape[0]) != d:
            raise ValueError("all pairs must share the same final-vector width d")
    if k > d:
        raise ValueError(f"k must be <= d, got k={k} > d={d}")

    steps_per_epoch = math.ceil(len(train_pairs) / batch_pairs)
    total_steps = steps if steps is not None else epochs * steps_per_epoch
    if eval_every_steps is None:
        # Freeze v1.6 §14: innerval eval every 4 epochs (was 2); the
        # final-step eval below (`step == total_steps`) is retained.
        eval_every_steps = 4 * steps_per_epoch

    basis = QRStiefelBasis(d, k, seed)
    optimizer = torch.optim.AdamW([basis.raw], lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _cosine_lr_factor(s, total_steps)
    )
    shuffle_generator = torch.Generator().manual_seed(seed)

    history: list[dict[str, Any]] = []
    step = 0
    window_loss_sum = 0.0
    window_loss_count = 0
    window_grad_sum = 0.0
    window_grad_count = 0
    best_frame: torch.Tensor | None = None
    best_innerval_fraction: float | None = None

    def _record_history() -> None:
        nonlocal window_loss_sum, window_loss_count, window_grad_sum, window_grad_count
        nonlocal best_frame, best_innerval_fraction
        with torch.no_grad():
            Q_eval = basis()
        innerval_loss, innerval_fraction = _evaluate_pairs(
            Q_eval,
            innerval_pairs,
            downstream_fn,
            huber_delta,
            downstream_fn_batched=downstream_fn_batched,
            eval_chunk_pairs=microbatch_pairs,
        )
        if innerval_fraction is not None and math.isfinite(float(innerval_fraction)):
            if best_innerval_fraction is None or float(innerval_fraction) > best_innerval_fraction:
                best_innerval_fraction = float(innerval_fraction)
                best_frame = Q_eval.detach().to(device="cpu", dtype=torch.float32).clone()
        history.append(
            {
                "step": step,
                "epoch": step / steps_per_epoch,
                "train_loss": (
                    window_loss_sum / window_loss_count if window_loss_count else None
                ),
                "grad_norm": (
                    window_grad_sum / window_grad_count if window_grad_count else None
                ),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "innerval_loss": innerval_loss,
                "innerval_fraction_recovered": innerval_fraction,
            }
        )
        window_loss_sum = 0.0
        window_loss_count = 0
        window_grad_sum = 0.0
        window_grad_count = 0

    while step < total_steps:
        order = torch.randperm(len(train_pairs), generator=shuffle_generator).tolist()
        for start in range(0, len(order), batch_pairs):
            if step >= total_steps:
                break
            batch = [train_pairs[i] for i in order[start : start + batch_pairs]]
            optimizer.zero_grad(set_to_none=True)
            if downstream_fn_batched is not None:
                # Microbatched accumulation (freeze v1.5 §13): loop
                # sub-batches of ``microbatch_pairs`` pairs, each with
                # its own ``basis()`` graph, Huber-mean scaled by
                # ``sub_directed / total_directed`` and backpropagated
                # per sub-batch (graph freed) so peak downstream memory
                # is one microbatch, not the whole
                # ``batch_pairs`` step (run-5: batched-16 OOM).  The
                # accumulated gradient equals the single-call mean-Huber
                # gradient over all directed items of the step, and
                # ``zero_grad`` above ran once at the step start (clip +
                # optimizer step below run after accumulation).
                total_directed = 2 * len(batch)
                step_loss_value = 0.0
                for sub_start in range(0, len(batch), microbatch_pairs):
                    sub_batch = batch[sub_start : sub_start + microbatch_pairs]
                    Q = basis()
                    margins, targets, _base_margins = _batched_directed_margins(
                        downstream_fn_batched, sub_batch, Q
                    )
                    target_tensor = torch.tensor(
                        targets, dtype=margins.dtype, device=margins.device
                    )
                    sub_loss_mean = F.huber_loss(
                        margins, target_tensor, delta=huber_delta, reduction="mean"
                    )
                    sub_directed = 2 * len(sub_batch)
                    sub_loss = sub_loss_mean * (sub_directed / total_directed)
                    step_loss_value += float(sub_loss.detach())
                    # Mirror the per-item guard: a detached loss skips
                    # backward and is caught by the post-step grad-flow
                    # assert below, not by an autograd engine error here.
                    if sub_loss.requires_grad:
                        sub_loss.backward()
                # Window accounting mirrors the per-item path exactly:
                # per-item adds each pair's directed-mean loss once and
                # counts one pair; the batched step mean over directed
                # items times P pairs is that same sum (the accumulated
                # scaled microbatch means sum to that step mean).
                window_loss_sum += step_loss_value * len(batch)
                window_loss_count += len(batch)
            else:
                assert downstream_fn is not None  # validated above
                Q = basis()
                scale = 1.0 / len(batch)
                for pair_index, pair in enumerate(batch):
                    loss_dir1, loss_dir2 = _direction_losses(
                        pair, Q, downstream_fn, huber_delta
                    )
                    loss_pair = (loss_dir1 + loss_dir2) * (0.5 * scale)
                    window_loss_sum += float(loss_pair.detach()) / (0.5 * scale) * 0.5
                    window_loss_count += 1
                    if loss_pair.requires_grad:
                        loss_pair.backward(retain_graph=pair_index < len(batch) - 1)
            step_grad_norm = float(
                torch.nn.utils.clip_grad_norm_([basis.raw], 1.0).detach()
            )
            window_grad_sum += step_grad_norm
            window_grad_count += 1
            optimizer.step()
            scheduler.step()
            step += 1
            if step == 1:
                _assert_basis_grad_flow(basis)
            if step % eval_every_steps == 0 or step == total_steps:
                _record_history()

    if best_frame is not None:
        frame = best_frame
    else:
        with torch.no_grad():
            frame = basis().detach().to(device="cpu", dtype=torch.float32).clone()
    converged = is_plateau_converged(
        history, window_epochs=plateau_patience_epochs, tol=plateau_tol
    )
    final_fraction = history[-1]["innerval_fraction_recovered"] if history else None
    return {
        "frame": frame,
        "history": history,
        "converged": bool(converged),
        "final_innerval_fraction": final_fraction,
        "best_innerval_fraction": best_innerval_fraction,
    }


# ---------------------------------------------------------------------------
# Tier-1 fallback: trainable hook training on full forwards (G-EQ fail)
# ---------------------------------------------------------------------------
#
# Tier-2 training (train_das) reruns frozen blocks layer+1: on a cached
# h24 sequence.  When G-EQ fails that rerun cannot be trusted, so the
# Tier-1 fallback edits the block-``layer`` output *inside* a full model
# forward via a trainable _BlockHook subclass and reads the fixed-letter
# margin from the final logits.  Model parameters stay frozen
# (requires_grad=False, restored afterwards); the only optimizer target
# is QRStiefelBasis.raw.  Training forwards run with grad enabled (never
# no_grad) so gradients flow basis -> edited activation -> downstream
# blocks -> logits; inner-val eval alone runs under no_grad.  Every
# Tier-1 forward runs under downstream.fp32_l2norm_context (A04-01):
# the native fp16 Qwen3.5 l2norm backward reproduced NaN gradients on
# this path too, so the Tier-1 fallback is only safe with the patch.


def downstream_margin_from_logits(
    logits: torch.Tensor, letter_t: int, letter_c: int
) -> torch.Tensor:
    """Fixed-letter margin ``logits[0, -1, t] - logits[0, -1, c]`` (scalar).

    ``logits`` is ``[B, T, V]`` (first row, last position) or ``[T, V]``
    (last position).  Indices are validated against the vocabulary width.
    """

    if not torch.is_tensor(logits):
        raise TypeError(f"logits must be a tensor, got {type(logits)!r}")
    if logits.dim() == 3:
        row = logits[0, -1]
    elif logits.dim() == 2:
        row = logits[-1]
    else:
        raise ValueError(f"logits must be [B, T, V] or [T, V], got shape {tuple(logits.shape)}")
    vocab = int(row.shape[0])
    t_id = _check_int(letter_t, "letter_t")
    c_id = _check_int(letter_c, "letter_c")
    for name, value in (("letter_t", t_id), ("letter_c", c_id)):
        if not 0 <= value < vocab:
            raise ValueError(f"{name}={value} outside vocabulary [0, {vocab})")
    if t_id == c_id:
        raise ValueError("letter_t and letter_c must differ")
    return (row[t_id] - row[c_id]).reshape(())


_default_margin_from_logits = downstream_margin_from_logits


def _tier1_prompt_tensor(value: Any, name: str) -> torch.Tensor:
    """Normalise prompt ids to a detached CPU ``[1, T]`` long tensor."""
    if torch.is_tensor(value):
        tensor = value.detach().to(device="cpu", dtype=torch.long)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        ids = [_check_int(v, f"{name} entry") for v in value]
        tensor = torch.tensor([ids], dtype=torch.long) if ids else torch.empty((1, 0), dtype=torch.long)
    else:
        raise TypeError(f"{name} must be a tensor or a sequence of token ids")
    if tensor.dim() != 2 or int(tensor.shape[0]) != 1 or int(tensor.shape[1]) < 1:
        raise ValueError(f"{name} must have shape [1, T] with T >= 1, got {tuple(tensor.shape)}")
    return tensor.clone()


def _tier1_vector(value: Any, name: str) -> torch.Tensor:
    """Normalise a source/final vector to a detached CPU fp32 ``[d]`` clone."""
    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a tensor, got {type(value)!r}")
    if value.is_complex() or value.dtype == torch.bool or not value.is_floating_point():
        raise TypeError(f"{name} must be a real floating tensor")
    tensor = value.detach().to(device="cpu", dtype=torch.float32)
    if tensor.dim() == 2 and int(tensor.shape[0]) == 1:
        tensor = tensor.squeeze(0)
    if tensor.dim() != 1 or int(tensor.shape[0]) < 1:
        raise ValueError(f"{name} must be [d] with d >= 1, got shape {tuple(value.shape)}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains non-finite values")
    return tensor.clone()


def _lookup_tier1_prompt(
    prompt_ids_by_key: Mapping[Any, Any],
    pair_id: str,
    member: str,
    item_key: str | None,
    pair_index: int,
) -> Any:
    """Resolve one member's prompt ids from ``prompt_ids_by_key`` (fail closed)."""

    tried: list[str] = []
    if item_key:
        tried.append(repr(item_key))
        if item_key in prompt_ids_by_key:
            return prompt_ids_by_key[item_key]
    for candidate in ((pair_id, member), f"{pair_id}:{member}", f"{pair_id}/{member}"):
        tried.append(repr(candidate))
        if candidate in prompt_ids_by_key:
            return prompt_ids_by_key[candidate]
    if pair_id in prompt_ids_by_key:
        entry = prompt_ids_by_key[pair_id]
        tried.append(f"{pair_id!r}[{member!r}]")
        if isinstance(entry, Mapping) and member in entry:
            return entry[member]
        if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)) and len(entry) == 2:
            return entry[0] if member == "neg" else entry[1]
    raise ValueError(
        f"captured pair {pair_index} ({pair_id!r}): no prompt ids for member "
        f"{member!r} in prompt_ids_by_key (tried {', '.join(tried)}; key it by "
        f"item_key, (pair_id, member), or '{pair_id}:neg'/'{pair_id}:nonneg')"
    )


def _tier1_pair_fields(pair: Any, index: int) -> dict[str, Any]:
    """Extract (pair_id, finals, margins, letters, item keys) from one pair."""

    if isinstance(pair, Mapping):
        pair_id = str(pair.get("pair_id") or f"captured-{index}")

        def _member(name: str) -> Mapping[str, Any]:
            member = pair.get(name)
            if not isinstance(member, Mapping):
                raise TypeError(f"captured_pairs[{index}].{name} must be a mapping")
            return member

        def _member_final(member: Mapping[str, Any], member_name: str) -> torch.Tensor:
            for key in ("final", "final_vector", "residual", "h_final", f"final_{member_name}"):
                if key in member:
                    return _tier1_vector(member[key], f"captured_pairs[{index}].{member_name}.{key}")
            # Top-level flat final_<member> on the pair mapping itself.
            return _tier1_vector(pair[f"final_{member_name}"], f"captured_pairs[{index}].final_{member_name}")

        def _member_margin(member: Mapping[str, Any], member_name: str) -> float:
            for key in ("margin_fixed", "margin", f"margin_fixed_{member_name}", f"margin_{member_name}"):
                if key in member:
                    return _check_finite_float(member[key], f"captured_pairs[{index}].{member_name}.{key}")
            return _check_finite_float(
                pair[f"margin_fixed_{member_name}"], f"captured_pairs[{index}].margin_fixed_{member_name}"
            )

        neg, nonneg = _member("neg"), _member("nonneg")

        def _letter(*keys: str) -> int:
            for key in keys:
                if key in pair:
                    return _check_int(pair[key], f"captured_pairs[{index}].{key}")
                if key in neg:
                    return _check_int(neg[key], f"captured_pairs[{index}].neg.{key}")
            raise ValueError(f"captured_pairs[{index}] must define letter_t/letter_c")

        neg_key = neg.get("item_key") or neg.get("neg_item_key")
        nonneg_key = nonneg.get("item_key") or nonneg.get("nonneg_item_key")
        return {
            "pair_id": pair_id,
            "final_neg": _member_final(neg, "neg"),
            "final_nonneg": _member_final(nonneg, "nonneg"),
            "margin_neg": _member_margin(neg, "neg"),
            "margin_nonneg": _member_margin(nonneg, "nonneg"),
            "letter_t": _letter("letter_t", "letter_t_id"),
            "letter_c": _letter("letter_c", "letter_c_id"),
            "neg_item_key": str(neg_key) if neg_key else None,
            "nonneg_item_key": str(nonneg_key) if nonneg_key else None,
        }

    # CapturedPair (or any object exposing the same attributes).
    for attr in ("pair_id", "final_neg", "final_nonneg", "margin_fixed_neg",
                 "margin_fixed_nonneg", "letter_t", "letter_c"):
        if not hasattr(pair, attr):
            raise TypeError(
                f"captured_pairs[{index}] must be a CapturedPair or a mapping, "
                f"missing attribute {attr!r}"
            )
    neg_key = getattr(pair, "neg_item_key", None) or getattr(pair, "item_key_neg", None)
    nonneg_key = (
        getattr(pair, "nonneg_item_key", None) or getattr(pair, "item_key_nonneg", None)
    )
    return {
        "pair_id": str(pair.pair_id),
        "final_neg": _tier1_vector(pair.final_neg, f"captured_pairs[{index}].final_neg"),
        "final_nonneg": _tier1_vector(pair.final_nonneg, f"captured_pairs[{index}].final_nonneg"),
        "margin_neg": _check_finite_float(pair.margin_fixed_neg, f"captured_pairs[{index}].margin_fixed_neg"),
        "margin_nonneg": _check_finite_float(pair.margin_fixed_nonneg, f"captured_pairs[{index}].margin_fixed_nonneg"),
        "letter_t": _check_int(pair.letter_t, f"captured_pairs[{index}].letter_t"),
        "letter_c": _check_int(pair.letter_c, f"captured_pairs[{index}].letter_c"),
        "neg_item_key": str(neg_key) if neg_key else None,
        "nonneg_item_key": str(nonneg_key) if nonneg_key else None,
    }


def expand_directed_pairs_tier1(
    captured_pairs: Sequence[Any],
    prompt_ids_by_key: Mapping[Any, Any],
) -> list[dict[str, Any]]:
    """Expand captured pairs into directed Tier-1 training items (both ways).

    Primary contract: ``captured_pairs`` are :class:`CapturedPair` objects;
    ``prompt_ids_by_key`` maps ``f"{pair_id}:neg"`` / ``f"{pair_id}:nonneg"``
    (also accepted: the member ``item_key`` when the pair carries one,
    ``(pair_id, member)`` tuple keys, or ``pair_id -> {neg, nonneg}`` /
    ``pair_id -> (neg_ids, nonneg_ids)``) to prompt token ids (list of ints
    or ``[T]`` / ``[1, T]`` tensor).  Mapping pairs with ``neg``/``nonneg``
    members carrying ``item_key`` + final/margin fields are also accepted.

    Returns, per pair and in order, the two directed items::

        {base_prompt_ids: [1, T] long tensor, source_final: [d] fp32,
         letter_t: int, letter_c: int, target_src_margin: float,
         base_margin: float, pair_id: str, direction: str,
         base_key: "neg"/"nonneg", source_key: "nonneg"/"neg"}

    Direction ``neg_to_nonneg`` uses the neg member's prompt ids, the
    nonneg final as source and ``margin_fixed_nonneg`` as target (and vice
    versa); ``base_margin`` is the base member's clean fixed margin.
    Missing prompt ids or inconsistent geometry fail closed.
    """

    if not isinstance(prompt_ids_by_key, Mapping):
        raise TypeError("prompt_ids_by_key must be a mapping")
    pairs = list(captured_pairs)
    if not pairs:
        raise ValueError("captured_pairs must be non-empty")
    items: list[dict[str, Any]] = []
    for index, pair in enumerate(pairs):
        fields = _tier1_pair_fields(pair, index)
        if fields["final_neg"].shape != fields["final_nonneg"].shape:
            raise ValueError(f"captured pair {index}: final_neg/final_nonneg width mismatch")
        if fields["letter_t"] == fields["letter_c"]:
            raise ValueError(f"captured pair {index}: letter_t and letter_c must differ")
        prompts = {
            member: _tier1_prompt_tensor(
                _lookup_tier1_prompt(
                    prompt_ids_by_key, fields["pair_id"], member,
                    fields["neg_item_key"] if member == "neg" else fields["nonneg_item_key"],
                    index,
                ),
                f"prompt_ids_by_key[{member!r}]",
            )
            for member in ("neg", "nonneg")
        }
        directions = (
            ("neg_to_nonneg", "neg", "nonneg", fields["final_nonneg"],
             fields["margin_nonneg"], fields["margin_neg"]),
            ("nonneg_to_neg", "nonneg", "neg", fields["final_neg"],
             fields["margin_neg"], fields["margin_nonneg"]),
        )
        for direction, base_key, source_key, source_final, target, base_margin in directions:
            items.append(
                {
                    "base_prompt_ids": prompts[base_key].clone(),
                    "source_final": source_final.detach().clone(),
                    "letter_t": int(fields["letter_t"]),
                    "letter_c": int(fields["letter_c"]),
                    "target_src_margin": float(target),
                    "base_margin": float(base_margin),
                    "pair_id": str(fields["pair_id"]),
                    "direction": direction,
                    "base_key": base_key,
                    "source_key": source_key,
                }
            )
    return items


class _Tier1TrainHook(_BlockHook):
    """Trainable Tier-1 interchange hook: grad flows to ``basis.raw`` only.

    ``_edit_vectors`` computes ``Q = basis.forward()`` and, per row,
    ``edited = base + Q @ (Q^T (src - base))`` (row-wise
    ``base + (delta @ Q) @ Q.T``), with no detachment: the edited
    activation carries gradient to the QR basis.  Installed immediately
    (inherited ``_BlockHook`` lifecycle; ``position=-1`` = last position,
    i.e. the final colon for scaffold prompts).
    """

    kind = "tier1_train"

    def __init__(
        self,
        model: Any,
        layer: int,
        basis: QRStiefelBasis,
        source_final: torch.Tensor,
        *,
        alpha: float = 1.0,
        position: int = -1,
    ) -> None:
        alpha = _check_alpha(alpha)
        if basis is None or not callable(getattr(basis, "forward", None)):
            raise TypeError("basis must expose a callable forward() (QRStiefelBasis)")
        source = _tier1_vector(source_final, "source_final")
        basis_d = getattr(basis, "d_model", None)
        if basis_d is not None and int(basis_d) != int(source.shape[0]):
            raise ValueError(
                f"source_final width {int(source.shape[0])} != basis d_model {int(basis_d)}"
            )
        self.basis = basis
        self.source_final = source
        self.alpha = alpha
        self.d_model = int(source.shape[0])
        super().__init__(model, layer, position=position)

    def _edit_vectors(self, vectors: torch.Tensor, device: torch.device) -> torch.Tensor:
        if vectors.dim() != 2:
            raise HookError(f"Tier-1 train hook expects [B, d] vectors, got {tuple(vectors.shape)}")
        if int(vectors.shape[1]) != self.d_model:
            raise HookError(
                f"Tier-1 train hook width {int(vectors.shape[1])} != source d_model {self.d_model}"
            )
        rows = vectors.to(dtype=torch.float32) if vectors.dtype != torch.float32 else vectors
        Q = self.basis.forward().to(device=device, dtype=rows.dtype)
        source = self.source_final.to(device=device, dtype=rows.dtype)
        delta = source - rows
        edited = rows + self.alpha * ((delta @ Q) @ Q.T)
        self._record(rows, edited)
        return edited


def _normalize_tier1_item(item: Any, index: int, group: str) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise TypeError(f"{group}[{index}] must be a mapping Tier-1 item")

    def _pick(*keys: str) -> tuple[str | None, Any]:
        for key in keys:
            if key in item:
                return key, item[key]
        return None, None

    name = f"{group}[{index}]"
    _key, prompt_value = _pick("base_prompt_ids", "prompt_ids", "input_ids")
    if prompt_value is None:
        raise ValueError(f"{name} must define base_prompt_ids [1, T]")
    _key, source_value = _pick("source_final", "source_residual", "src_final")
    if source_value is None:
        raise ValueError(f"{name} must define source_final [d]")
    _key, t_value = _pick("letter_t", "letter_t_id", "t_id")
    _key, c_value = _pick("letter_c", "letter_c_id", "c_id")
    if t_value is None or c_value is None:
        raise ValueError(f"{name} must define letter_t and letter_c")
    _key, target_value = _pick("target_src_margin", "target_margin", "margin_target", "target_src")
    if target_value is None:
        raise ValueError(f"{name} must define target_src_margin")
    _key, base_value = _pick("base_margin", "margin_base", "base_src_margin", "margin_fixed_base")
    position = item.get("position", -1)
    if isinstance(position, bool) or not isinstance(position, int):
        raise TypeError(f"{name}.position must be an int")
    letter_t = _check_int(t_value, f"{name}.letter_t")
    letter_c = _check_int(c_value, f"{name}.letter_c")
    if letter_t == letter_c:
        raise ValueError(f"{name}: letter_t and letter_c must differ")
    if letter_t < 0 or letter_c < 0:
        raise ValueError(f"{name}: letter ids must be non-negative")
    return {
        "base_prompt_ids": _tier1_prompt_tensor(prompt_value, f"{name}.base_prompt_ids"),
        "source_final": _tier1_vector(source_value, f"{name}.source_final"),
        "letter_t": int(letter_t),
        "letter_c": int(letter_c),
        "target_src_margin": _check_finite_float(target_value, f"{name}.target_src_margin"),
        "base_margin": (
            None if base_value is None
            else _check_finite_float(base_value, f"{name}.base_margin")
        ),
        "position": int(position),
        "pair_id": item.get("pair_id"),
        "direction": item.get("direction"),
        "base_key": item.get("base_key"),
        "source_key": item.get("source_key"),
    }


def _tier1_model_device(model: Any) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            return next(parameters()).device
        except StopIteration:
            return torch.device("cpu")
    return torch.device("cpu")


def _tier1_logits(model: Any, input_ids: torch.Tensor) -> torch.Tensor:
    # A04-01: every Tier-1 model forward (training and inner-val eval,
    # via _tier1_margin -> _tier1_logits) runs under the fp32 l2norm
    # patch; the native Tier-1 path shares the fp16 l2norm backward
    # that produced NaN gradients, so the fallback was not safe alone.
    # The patch fails closed (DownstreamError) if the upstream symbol
    # cannot be resolved, and restores the original in `finally`.
    with fp32_l2norm_context():
        out = model(input_ids=input_ids, use_cache=False)
    if torch.is_tensor(out):
        return out
    logits = getattr(out, "logits", None)
    if torch.is_tensor(logits):
        return logits
    if isinstance(out, Mapping) and torch.is_tensor(out.get("logits")):
        return out["logits"]
    if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]):
        return out[0]
    raise TypeError(
        "Tier-1 model forward must return logits (object with .logits, "
        f"mapping, tuple, or tensor), got {type(out)!r}"
    )


def _tier1_margin(
    model: Any,
    item: Mapping[str, Any],
    basis: QRStiefelBasis,
    layer: int,
    margin_fn: Callable[..., torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """One hooked forward -> scalar margin; hook always removed (finally)."""

    hook = _Tier1TrainHook(
        model, layer, basis, item["source_final"], position=int(item["position"])
    )
    try:
        input_ids = item["base_prompt_ids"].to(device=device, dtype=torch.long)
        logits = _tier1_logits(model, input_ids)
        margin = margin_fn(logits, int(item["letter_t"]), int(item["letter_c"]))
        if not torch.is_tensor(margin):
            raise TypeError(f"margin callable must return a tensor, got {type(margin)!r}")
        if margin.numel() != 1:
            raise ValueError(f"margin callable must return a scalar, got shape {tuple(margin.shape)}")
        return margin.reshape(())
    finally:
        hook.remove()


def _evaluate_tier1_items(
    items: Sequence[Mapping[str, Any]],
    model: Any,
    basis: QRStiefelBasis,
    layer: int,
    huber_delta: float,
    margin_fn: Callable[..., torch.Tensor],
    device: torch.device,
) -> tuple[float | None, float | None]:
    """Mean Huber loss + ratio-of-means fraction-recovered (no_grad).

    The fraction mirrors :func:`_evaluate_pairs` via the shared
    :func:`_ratio_of_means_fraction`: per directed item the oriented
    delta ``sign(gap) * (margin - base_margin)`` with
    ``gap = target_src_margin - base_margin`` (zero-gap items skipped
    and counted), per-pair ``Δ`` the mean of its two directed oriented
    deltas, ideal ``|gap|``; only pairs with both directed items
    contribute to ``sum(Δ) / sum(|gap|)``.  Pairs are recovered by
    ``pair_id`` (occurrence-paired across the two distinct directions,
    as in :func:`_tier1_pair_units` but tolerant of an unbalanced
    group: surplus/missing-direction items are excluded, not an
    error); items without a ``pair_id`` are chunked consecutively in
    pairs (legacy sequential directed lists).  ``loss_mean`` is the
    plain mean Huber loss over directed items, unchanged.
    """

    if not items:
        return None, None
    losses: list[float] = []
    records: list[tuple[float, float] | None] = []
    n_skipped_zero_gap = 0
    with torch.no_grad():
        for item in items:
            margin = _tier1_margin(model, item, basis, layer, margin_fn, device)
            losses.append(float(_huber(margin, float(item["target_src_margin"]), huber_delta)))
            base_margin = item.get("base_margin")
            if base_margin is None:
                records.append(None)
                continue
            gap = float(item["target_src_margin"]) - float(base_margin)
            if gap == 0.0:
                n_skipped_zero_gap += 1
                records.append(None)
                continue
            sign = 1.0 if gap > 0 else -1.0
            records.append((gap, sign * (float(margin) - float(base_margin))))
    # Group directed records into pairs (both directions required).
    per_pair_directed: list[list[tuple[float, float]]] = []
    groups: dict[str, list[int]] = {}
    without_pair_id: list[int] = []
    for index, item in enumerate(items):
        pair_id = item.get("pair_id")
        if pair_id is None:
            without_pair_id.append(index)
        else:
            groups.setdefault(str(pair_id), []).append(index)

    def _record_pair(first: int, second: int) -> None:
        per_pair_directed.append(
            [record for record in (records[first], records[second]) if record is not None]
        )

    for indices in groups.values():
        directions: list[str | None] = []
        for index in indices:
            direction = items[index].get("direction")
            if direction:
                directions.append(str(direction))
            elif items[index].get("base_key"):
                directions.append(f"base:{items[index].get('base_key')}")
            else:
                directions.append(None)
        distinct = list(dict.fromkeys(d for d in directions if d is not None))
        if all(d is not None for d in directions) and len(distinct) == 2:
            buckets = {
                name: [i for i, d in zip(indices, directions) if d == name]
                for name in distinct
            }
            for occurrence in range(min(len(buckets[distinct[0]]), len(buckets[distinct[1]]))):
                _record_pair(
                    buckets[distinct[0]][occurrence], buckets[distinct[1]][occurrence]
                )
        elif all(d is None for d in directions):
            for start in range(0, len(indices) - 1, 2):
                _record_pair(indices[start], indices[start + 1])
        # Single-direction / mixed groups: no complete pair, excluded.
    for start in range(0, len(without_pair_id) - 1, 2):
        _record_pair(without_pair_id[start], without_pair_id[start + 1])
    loss_mean = math.fsum(losses) / len(losses) if losses else None
    fraction = _ratio_of_means_fraction(per_pair_directed)
    return loss_mean, fraction


def _tier1_pair_units(items: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Group normalized Tier-1 directed items into pair units for batching.

    Items carrying a ``pair_id`` (as built by
    :func:`expand_directed_pairs_tier1`) are grouped by ``pair_id``; each
    unit holds *both* directed items of one pair (paired by direction
    occurrence order when a ``pair_id`` repeats, e.g. timing-probe repeats
    of the same pair in both directions).  A ``pair_id`` group whose two
    directions occur unequal numbers of times fails closed.  Items
    without a ``pair_id`` (legacy callers) form singleton units, as does a
    group with only one distinct direction; a group with no direction
    information at all is chunked into consecutive item pairs.  The
    batch sampler shuffles these units, so both directions of a sampled
    pair always co-occur in the same optimizer step (the Tier-2
    pair-batching contract).
    """

    groups: dict[str, list[Mapping[str, Any]]] = {}
    for index, item in enumerate(items):
        pair_id = item.get("pair_id")
        key = f"pair:{pair_id}" if pair_id is not None else f"singleton:{index}"
        groups.setdefault(key, []).append(item)

    def _direction_of(item: Mapping[str, Any]) -> str | None:
        direction = item.get("direction")
        if direction:
            return str(direction)
        base_key = item.get("base_key")
        if base_key:
            return f"base:{base_key}"
        return None

    units: list[list[Mapping[str, Any]]] = []
    for key, members in groups.items():
        if len(members) == 1:
            units.append(list(members))
            continue
        directions = [_direction_of(member) for member in members]
        if all(direction is not None for direction in directions):
            by_direction: dict[str, list[Mapping[str, Any]]] = {}
            for direction, member in zip(directions, members):
                assert direction is not None
                by_direction.setdefault(direction, []).append(member)
            if len(by_direction) == 1:
                units.extend([[member] for member in members])
                continue
            if len(by_direction) != 2:
                raise ValueError(
                    f"Tier-1 pair group {key!r}: expected exactly two directions, "
                    f"got {sorted(by_direction)} (fail closed)"
                )
            counts = {len(members_dir) for members_dir in by_direction.values()}
            if len(counts) != 1:
                raise ValueError(
                    f"Tier-1 pair group {key!r}: both directions must occur equally "
                    f"for pair-batched training, got counts "
                    f"{ {d: len(v) for d, v in by_direction.items()} } (fail closed)"
                )
            direction_keys = list(by_direction.keys())
            for occurrence in range(counts.pop()):
                units.append(
                    [
                        by_direction[direction_keys[0]][occurrence],
                        by_direction[direction_keys[1]][occurrence],
                    ]
                )
        else:
            for start in range(0, len(members), 2):
                units.append(list(members[start : start + 2]))
    return units


def train_das_tier1(
    model: Any,
    train_items: Sequence[Mapping[str, Any]],
    innerval_items: Sequence[Mapping[str, Any]] | None,
    k: int,
    seed: int,
    *,
    layer: int = 24,
    steps: int | None = None,
    epochs: int = 25,
    lr: float = 3e-3,
    huber_delta: float = 1.0,
    batch_items: int = 8,
    batch_pairs: int | None = None,
    eval_every_steps: int | None = None,
    plateau_patience_epochs: float = 10.0,
    plateau_tol: float = 0.01,
    downstream_margin_from_logits: Callable[..., torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Train a QR-Stiefel DAS basis through full forwards (Tier-1 fallback).

    Each directed item is a mapping with ``base_prompt_ids`` (``[1, T]``
    tensor or ids), ``source_final`` (``[d]``), ``letter_t``/``letter_c``
    (token ids), ``target_src_margin`` (source clean fixed margin) and
    optionally ``base_margin`` (base clean fixed margin, for the inner-val
    fraction) and ``position`` (default ``-1`` = last/final-colon row);
    see :func:`expand_directed_pairs_tier1`.  Per item a
    :class:`_Tier1TrainHook` is installed at block ``layer``, one full
    forward runs as ``model(input_ids, use_cache=False)``, and the margin
    ``logits[0, -1, t] - logits[0, -1, c]`` (or the injected
    ``downstream_margin_from_logits(logits, t, c)`` callable) is trained
    toward ``target_src_margin`` with Huber loss.  The hook is removed in
    a ``finally`` around every forward, including on exceptions.

    Model parameters are frozen (``requires_grad=False``, original flags
    restored in ``finally``); forwards are NOT under ``no_grad`` (grad
    flows through the frozen downstream network to the edited activation
    and into ``basis``), and AdamW optimizes ``basis.raw`` only (grad
    clipped at 1.0).  Minibatches are *pair*-batched (mirroring
    :func:`train_das`): directed items are grouped into pair units by
    ``pair_id`` (:func:`_tier1_pair_units`), the units are shuffled as
    whole pairs, and each optimizer step processes ``batch_pairs`` pairs
    (both directed items of every sampled pair) with the loss averaged
    over the directed items in the batch.  When ``batch_pairs`` is not
    given it is derived from ``batch_items`` as ``batch_items // 2``
    (at least 1), so a legacy ``batch_items=2 * BATCH_PAIRS`` call keeps
    its step size while gaining the pair-grouping guarantee.
    Inner-val eval (loss + fraction-recovered, under ``no_grad``, same
    plateau logic via :func:`is_plateau_converged`) is recorded every
    ``eval_every_steps`` steps (default: every 2 epochs) and at the end.
    Like :func:`train_das`, the learning rate decays cosinely to 10% over
    the total steps, history records carry the window-mean ``grad_norm``
    and current ``lr``, the basis gradient is asserted finite/non-zero
    after the first optimizer step, and the best inner-val snapshot frame
    is returned.

    Returns the same dict shape as :func:`train_das`:
    ``{"frame": best-snapshot fp32 CPU [d, k], "history": [...],
    "converged": bool, "final_innerval_fraction": float | None,
    "best_innerval_fraction": float | None}``.
    """

    train_norm = [
        _normalize_tier1_item(item, i, "train_items") for i, item in enumerate(train_items or [])
    ]
    inner_norm = [
        _normalize_tier1_item(item, i, "innerval_items")
        for i, item in enumerate(innerval_items or [])
    ]
    if not train_norm:
        raise ValueError("train_items must be non-empty")
    parameters_method = getattr(model, "parameters", None)
    if not callable(parameters_method):
        raise TypeError("model must expose parameters() (an nn.Module-like model)")
    margin_fn = (
        downstream_margin_from_logits
        if downstream_margin_from_logits is not None
        else _default_margin_from_logits
    )
    if not callable(margin_fn):
        raise TypeError("downstream_margin_from_logits must be callable")
    seed = _check_int(seed, "seed")
    k = _check_positive_int(k, "k")
    layer = _check_int(layer, "layer")
    blocks = resolve_blocks(model)
    if not 0 <= layer < len(blocks):
        raise HookError(f"layer {layer} outside [0, {len(blocks)})")
    epochs = _check_positive_int(epochs, "epochs")
    if steps is not None:
        steps = _check_positive_int(steps, "steps")
    lr = _check_finite_float(lr, "lr")
    if lr <= 0:
        raise ValueError("lr must be positive")
    huber_delta = _check_finite_float(huber_delta, "huber_delta")
    if huber_delta <= 0:
        raise ValueError("huber_delta must be positive")
    if batch_pairs is not None:
        effective_batch_pairs = _check_positive_int(batch_pairs, "batch_pairs")
    else:
        effective_batch_pairs = max(
            1, _check_positive_int(batch_items, "batch_items") // 2
        )
    if eval_every_steps is not None:
        eval_every_steps = _check_positive_int(eval_every_steps, "eval_every_steps")
    plateau_patience_epochs = _check_finite_float(
        plateau_patience_epochs, "plateau_patience_epochs"
    )
    if plateau_patience_epochs <= 0:
        raise ValueError("plateau_patience_epochs must be positive")
    plateau_tol = _check_finite_float(plateau_tol, "plateau_tol")
    if plateau_tol < 0:
        raise ValueError("plateau_tol must be non-negative")

    d = int(train_norm[0]["source_final"].shape[0])
    for item in train_norm + inner_norm:
        if int(item["source_final"].shape[0]) != d:
            raise ValueError("all Tier-1 items must share the same source_final width d")
    if k > d:
        raise ValueError(f"k must be <= d, got k={k} > d={d}")

    pair_units = _tier1_pair_units(train_norm)
    steps_per_epoch = math.ceil(len(pair_units) / effective_batch_pairs)
    total_steps = steps if steps is not None else epochs * steps_per_epoch
    if eval_every_steps is None:
        eval_every_steps = 2 * steps_per_epoch

    basis = QRStiefelBasis(d, k, seed)
    optimizer = torch.optim.AdamW([basis.raw], lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _cosine_lr_factor(s, total_steps)
    )
    shuffle_generator = torch.Generator().manual_seed(seed)
    device = _tier1_model_device(model)

    history: list[dict[str, Any]] = []
    step = 0
    window_loss_sum = 0.0
    window_loss_count = 0
    window_grad_sum = 0.0
    window_grad_count = 0
    best_frame: torch.Tensor | None = None
    best_innerval_fraction: float | None = None
    saved_flags: list[tuple[Any, bool]] = [(p, bool(p.requires_grad)) for p in parameters_method()]

    def _record_history() -> None:
        nonlocal window_loss_sum, window_loss_count, window_grad_sum, window_grad_count
        nonlocal best_frame, best_innerval_fraction
        innerval_loss, innerval_fraction = _evaluate_tier1_items(
            inner_norm, model, basis, layer, huber_delta, margin_fn, device
        )
        if innerval_fraction is not None and math.isfinite(float(innerval_fraction)):
            if best_innerval_fraction is None or float(innerval_fraction) > best_innerval_fraction:
                with torch.no_grad():
                    snapshot = basis().detach()
                best_innerval_fraction = float(innerval_fraction)
                best_frame = snapshot.to(device="cpu", dtype=torch.float32).clone()
        history.append(
            {
                "step": step,
                "epoch": step / steps_per_epoch,
                "train_loss": (
                    window_loss_sum / window_loss_count if window_loss_count else None
                ),
                "grad_norm": (
                    window_grad_sum / window_grad_count if window_grad_count else None
                ),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "innerval_loss": innerval_loss,
                "innerval_fraction_recovered": innerval_fraction,
            }
        )
        window_loss_sum = 0.0
        window_loss_count = 0
        window_grad_sum = 0.0
        window_grad_count = 0

    try:
        for param, _flag in saved_flags:
            param.requires_grad_(False)
        while step < total_steps:
            order = torch.randperm(len(pair_units), generator=shuffle_generator).tolist()
            for start in range(0, len(order), effective_batch_pairs):
                if step >= total_steps:
                    break
                batch = [
                    item
                    for unit_index in order[start : start + effective_batch_pairs]
                    for item in pair_units[unit_index]
                ]
                optimizer.zero_grad(set_to_none=True)
                scale = 1.0 / len(batch)
                for item in batch:
                    margin = _tier1_margin(model, item, basis, layer, margin_fn, device)
                    loss = _huber(margin, float(item["target_src_margin"]), huber_delta) * scale
                    window_loss_sum += float(loss.detach()) / scale
                    window_loss_count += 1
                    loss.backward()
                step_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_([basis.raw], 1.0).detach()
                )
                window_grad_sum += step_grad_norm
                window_grad_count += 1
                optimizer.step()
                scheduler.step()
                step += 1
                if step == 1:
                    _assert_basis_grad_flow(basis)
                if step % eval_every_steps == 0 or step == total_steps:
                    _record_history()
    finally:
        for param, flag in saved_flags:
            param.requires_grad_(flag)

    if best_frame is not None:
        frame = best_frame
    else:
        with torch.no_grad():
            frame = basis().detach().to(device="cpu", dtype=torch.float32).clone()
    converged = is_plateau_converged(
        history, window_epochs=plateau_patience_epochs, tol=plateau_tol
    )
    final_fraction = history[-1]["innerval_fraction_recovered"] if history else None
    return {
        "frame": frame,
        "history": history,
        "converged": bool(converged),
        "final_innerval_fraction": final_fraction,
        "best_innerval_fraction": best_innerval_fraction,
    }
