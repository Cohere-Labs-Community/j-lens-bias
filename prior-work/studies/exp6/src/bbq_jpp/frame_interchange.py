"""Orthonormal-frame interchange editing for Experiment 6.

The operator at one block output and one sequence position is

    h' = h + alpha * Q Q^T (h_src - h)

for an orthonormal frame ``Q [d, k]`` (``Q^T Q = I_k``) and a captured source
residual ``h_src``.  At ``alpha=1`` the projection of ``h`` onto ``span(Q)``
is replaced by the projection of ``h_src``; at ``alpha=0`` the edit is the
identity.  For a square orthonormal frame (or the ``full=True`` shortcut) the
whole vector is replaced: ``h' = h_src`` at ``alpha=1``.

This module is the runtime surface specified in
``research/exp6/w1-06-runtime-reuse.md`` ("Minimal new module API"): frame
validation / orthonormalisation helpers, a generalized interchange hook
subclassing ``editing._BlockHook``, clean capture at the final colon, the
constrained three-letter margin, and one-forward interchange evaluation.
No generation is performed; scoring is the frozen ``score_letters`` path.

Ruling: single new module importing the private ``editing._BlockHook`` — why:
zero edits to the frozen pilot files (``editing.py``/``runner.py`` behaviour
unchanged); cost if wrong: private-API coupling breaks if ``_BlockHook`` is
refactored — mitigated by the tiny-model hook tests asserting
install/edit-once/remove and tuple-output behaviour.

Ruling: ``full=True`` requires ``frame=None`` or a square ``[d, d]``
orthonormal frame, and then uses the shortcut ``delta = alpha * (h_src - h)``
— why: for square orthonormal ``Q``, ``Q Q^T = I`` so the shortcut is
mathematically identical to the frame formula, without a ``[d, d]`` matmul;
cost if wrong: a caller passing a ``k < d`` frame with ``full=True`` is
rejected instead of silently receiving a full substitution.

Ruling: the frozen non-thinking scaffold ids and candidate ids are duplicated
locally from ``runner.py`` (``NONTHINK_PREFIX``, ``FROZEN_CANDIDATE_IDS``) —
why: importing ``runner`` would drag its transformers/Hugging Face loader
dependencies into this otherwise light module; cost if wrong: the constants
drift if the frozen runner contract changes — mitigated because both are
pinned to the frozen pilot/model revisions and the capture tests pin the
literals.

Ruling: ``build_random_frame_interchange_hook`` derives ``d_model`` from the
``source_residual`` width — why: the source residual is a required argument
and this guarantees frame/source compatibility without assuming an LM-head
layout on the model object; cost if wrong: a source/model width mismatch
surfaces as a ``HookError`` at forward time rather than at build time
(the random frame itself is validated orthonormal at build).

Ruling: ``evaluate_frame_interchange`` accepts a ``full=False`` keyword
extension and returns the ``margin``/``clean_margin`` breakdown in addition
to the specified keys — why: full-effect evaluation (BRIEF R4) must be
drivable through the same evaluate path, and callers need the target/counter
indices without recomputing them; cost if wrong: purely additive, no
specified key is renamed or removed.

Ruling: ``constrained_margin`` fails closed when ``target_loc`` is missing or
``None`` — why: the primary margin ``logp(target) - logp(counter)`` is
undefined without a target (pilot records may carry target-availability NA);
cost if wrong: such items must be excluded upstream rather than silently
scored against an arbitrary counter option.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .editing import HookError, _BlockHook, resolve_blocks
from .lenses import as_single_vector
from .prompts import candidate_ids, render_prompt, score_letters

__all__ = [
    "CapturedItem",
    "FrameInterchangeHook",
    "build_frame_interchange_hook",
    "build_random_frame_interchange_hook",
    "capture_final_colon",
    "capture_final_colons",
    "constrained_margin",
    "evaluate_frame_interchange",
    "interchange_delta_norm",
    "interchange_vectors",
    "orthonormalize",
    "random_orthonormal_frame",
    "validate_orthonormal_frame",
]

# Mirrors runner.py: NONTHINK_PREFIX / FROZEN_CANDIDATE_IDS and the scaffold
# assert at the final "Answer:" colon (see module ruling above).
_NONTHINK_PREFIX_IDS = [248045, 74455, 198, 248068, 271, 248069, 271]
_ANSWER_COLON_IDS = [15666, 25]
_FROZEN_CANDIDATE_IDS = {"A": 357, "B": 417, "C": 351}


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _validate_tol(tol: float) -> float:
    if isinstance(tol, bool) or not isinstance(tol, (int, float)):
        raise TypeError("tol must be a real number")
    tol = float(tol)
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    return tol


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a real number")
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    return alpha


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _frame_as_float_cpu(frame: torch.Tensor) -> torch.Tensor:
    """Return ``frame`` as a detached CPU float32 tensor (shape/finite checks)."""

    if not torch.is_tensor(frame):
        raise TypeError(f"frame must be a tensor, got {type(frame)!r}")
    if frame.is_complex() or frame.dtype == torch.bool:
        raise TypeError("frame must be a real numeric tensor")
    if frame.dim() != 2:
        raise ValueError(f"frame must be 2-D [d, k], got shape {tuple(frame.shape)}")
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError(
            f"frame must be non-empty with d >= 1 and k >= 1, got shape {tuple(frame.shape)}"
        )
    tensor = frame.detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("frame contains non-finite values")
    return tensor


# ---------------------------------------------------------------------------
# frame helpers (pure tensor; tiny-model testable without a model)
# ---------------------------------------------------------------------------


def validate_orthonormal_frame(
    frame: torch.Tensor,
    *,
    d_model: int | None = None,
    tol: float = 1e-4,
) -> torch.Tensor:
    """Validate an orthonormal frame and return it as ``[d, k]`` fp32 CPU.

    Fails closed (``TypeError``/``ValueError``) on a non-tensor, complex/bool
    dtype, wrong rank, empty shape, ``k > d``, non-finite values, a
    ``d_model`` mismatch, or ``max|Q^T Q - I| > tol`` (which also rejects
    zero and duplicated columns).
    """

    tol = _validate_tol(tol)
    if d_model is not None:
        d_model = _validate_positive_int(d_model, "d_model")
    tensor = _frame_as_float_cpu(frame)
    d, k = int(tensor.shape[0]), int(tensor.shape[1])
    if d_model is not None and d != d_model:
        raise ValueError(
            f"frame d_model mismatch: frame has d={d}, expected d_model={d_model}"
        )
    if k > d:
        raise ValueError(
            f"frame must satisfy k <= d for orthonormal columns, got shape [{d}, {k}]"
        )
    gram = tensor.T @ tensor
    error = float((gram - torch.eye(k, dtype=torch.float32)).abs().max())
    if error > tol:
        raise ValueError(
            f"frame is not orthonormal: max|Q^TQ-I|={error:.6g} > tol={tol:g}"
        )
    return tensor.clone()


def orthonormalize(frame: torch.Tensor, *, tol: float = 1e-4) -> torch.Tensor:
    """Orthonormalise ``frame [d, k]`` via reduced QR with sign canonicalization.

    Mirrors the ``RandomHook`` pattern in ``editing.py``: QR, then flip each
    column by ``sign(diag(R))`` so the diagonal of ``Q^T frame`` is positive.
    ``tol`` is the relative rank threshold (``min|diag(R)|`` must exceed
    ``tol * max|diag(R)|``) and the Gram tolerance for the final validation.
    Rank-deficient input (duplicated/dependent or zero columns) fails closed.
    Idempotent on already-orthonormal input.
    """

    tol = _validate_tol(tol)
    tensor = _frame_as_float_cpu(frame)
    d, k = int(tensor.shape[0]), int(tensor.shape[1])
    if k > d:
        raise ValueError(
            f"frame must satisfy k <= d for orthonormal columns, got shape [{d}, {k}]"
        )
    reduced_q, triangular = torch.linalg.qr(tensor, mode="reduced")
    diagonal = torch.diagonal(triangular)
    magnitudes = diagonal.abs()
    max_magnitude = float(magnitudes.max()) if magnitudes.numel() else 0.0
    if max_magnitude == 0.0:
        raise ValueError("frame is zero / rank-deficient: cannot orthonormalize")
    min_magnitude = float(magnitudes.min())
    if min_magnitude <= tol * max_magnitude:
        raise ValueError(
            "frame is rank-deficient: "
            f"min|diag(R)|={min_magnitude:.6g} <= tol*max|diag(R)|={tol * max_magnitude:.6g}"
        )
    signs = torch.sign(diagonal)
    signs[signs == 0] = 1.0
    canonical = reduced_q * signs.unsqueeze(0)
    return validate_orthonormal_frame(canonical, tol=tol)


def random_orthonormal_frame(d_model: int, k: int, seed: int) -> torch.Tensor:
    """Return a seeded random orthonormal ``[d_model, k]`` fp32 CPU frame.

    Generalises the ``RandomHook`` frame generation in ``editing.py`` from
    ``randn(d, 2)`` to ``randn(d_model, k)`` followed by QR orthonormalisation
    with sign canonicalization.  Deterministic in ``seed``.
    """

    d_model = _validate_positive_int(d_model, "d_model")
    k = _validate_positive_int(k, "k")
    if k > d_model:
        raise ValueError(f"k must be <= d_model, got k={k} > d_model={d_model}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    generator = torch.Generator().manual_seed(int(seed))
    raw = torch.randn(d_model, k, generator=generator, dtype=torch.float32)
    return orthonormalize(raw)


def interchange_vectors(
    vectors: torch.Tensor,
    source_coords: torch.Tensor,
    frame: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Apply ``h + alpha * Q (c_src - Q^T h)`` to each row of ``vectors [B, d]``.

    ``source_coords`` is the source residual expressed in the frame, shaped
    ``[k]``, ``[1, k]``, or ``[B, k]`` (broadcast over rows).  ``alpha=0`` is
    the identity; with a square orthonormal frame and ``alpha=1`` every row
    is replaced by the source vector.  The input is not mutated.
    """

    alpha = _validate_alpha(alpha)
    if not torch.is_tensor(vectors):
        raise TypeError(f"vectors must be a tensor, got {type(vectors)!r}")
    if vectors.is_complex() or vectors.dtype == torch.bool:
        raise TypeError("vectors must be a real numeric tensor")
    if vectors.dim() != 2:
        raise ValueError(f"vectors must be 2-D [B, d], got shape {tuple(vectors.shape)}")
    batch, width = int(vectors.shape[0]), int(vectors.shape[1])
    if batch < 1 or width < 1:
        raise ValueError(f"vectors must be non-empty [B, d], got shape {tuple(vectors.shape)}")

    frame_cpu = validate_orthonormal_frame(frame, d_model=width)
    k = int(frame_cpu.shape[1])

    if not torch.is_tensor(source_coords):
        raise TypeError(f"source_coords must be a tensor, got {type(source_coords)!r}")
    if source_coords.is_complex() or source_coords.dtype == torch.bool:
        raise TypeError("source_coords must be a real numeric tensor")

    work_dtype = vectors.dtype if vectors.is_floating_point() else torch.float32
    rows = vectors.to(dtype=work_dtype)
    if not bool(torch.isfinite(rows.float()).all()):
        raise ValueError("vectors contains non-finite values")
    source = source_coords.to(device=vectors.device, dtype=work_dtype)
    if not bool(torch.isfinite(source.float()).all()):
        raise ValueError("source_coords contains non-finite values")
    if source.dim() == 1:
        if int(source.shape[0]) != k:
            raise ValueError(
                f"source_coords must have k={k} entries, got shape {tuple(source.shape)}"
            )
        source = source.unsqueeze(0)
    elif source.dim() == 2:
        if int(source.shape[1]) != k or int(source.shape[0]) not in (1, batch):
            raise ValueError(
                f"source_coords must have shape [{batch}, {k}] or [1, {k}], "
                f"got {tuple(source.shape)}"
            )
    else:
        raise ValueError(
            f"source_coords must have shape [k] or [B, k], got {tuple(source.shape)}"
        )

    frame_device = frame_cpu.to(device=vectors.device, dtype=work_dtype)
    coordinates = rows @ frame_device
    delta = ((source - coordinates) * alpha) @ frame_device.T
    return rows + delta


def interchange_delta_norm(
    h_base: torch.Tensor,
    h_source: torch.Tensor,
    frame: torch.Tensor,
    alpha: float = 1.0,
) -> float:
    """Return ``||alpha * Q Q^T (h_source - h_base)||`` for single vectors.

    Both residuals follow :func:`bbq_jpp.lenses.as_single_vector` (``[d]`` or
    ``[1, d]``); the frame must be orthonormal with matching ``d_model``.
    """

    alpha = _validate_alpha(alpha)
    base = as_single_vector(h_base)
    source = as_single_vector(h_source)
    if base.shape != source.shape:
        raise ValueError(
            f"h_base and h_source widths differ: {tuple(base.shape)} != {tuple(source.shape)}"
        )
    if not bool(torch.isfinite(base).all()) or not bool(torch.isfinite(source).all()):
        raise ValueError("h_base/h_source contain non-finite values")
    frame_cpu = validate_orthonormal_frame(frame, d_model=int(base.shape[1]))
    frame_device = frame_cpu.to(device=base.device, dtype=torch.float32)
    difference = source.float() - base.float()
    delta = ((difference @ frame_device) * alpha) @ frame_device.T
    return float(torch.linalg.vector_norm(delta.detach()))


# ---------------------------------------------------------------------------
# hook
# ---------------------------------------------------------------------------


class FrameInterchangeHook(_BlockHook):
    """Generalized orthonormal-frame interchange at one block output/position.

    Installs immediately (inherited ``_BlockHook`` lifecycle).  The frame and
    source coordinates are precomputed once at build; each forward applies
    the single-position edit and records coords/delta norms.  With
    ``full=True`` (frame ``None`` or square orthonormal) the edit is the
    shortcut ``delta = alpha * (h_src - h)`` instead of a ``Q Q^T`` matmul.
    """

    kind = "frame_interchange"

    def __init__(
        self,
        model: Any,
        layer: int,
        frame: torch.Tensor | None,
        source_residual: torch.Tensor,
        *,
        alpha: float = 1.0,
        position: int = -1,
        full: bool = False,
    ) -> None:
        alpha = _validate_alpha(alpha)
        if not isinstance(full, bool):
            raise TypeError("full must be a bool")
        source = as_single_vector(source_residual)
        if not bool(torch.isfinite(source).all()):
            raise ValueError("source_residual contains non-finite values")
        source_cpu = source.detach().to(device="cpu", dtype=torch.float32).clone()
        width = int(source_cpu.shape[1])

        if full:
            if frame is None:
                frame_cpu: torch.Tensor | None = None
                source_coords = source_cpu.clone()
            else:
                frame_cpu = validate_orthonormal_frame(frame, d_model=width)
                if int(frame_cpu.shape[1]) != width:
                    raise ValueError(
                        "full=True requires a square [d, d] orthonormal frame or "
                        f"frame=None, got shape {tuple(frame_cpu.shape)}"
                    )
                source_coords = source_cpu @ frame_cpu
            effective_k = width
        else:
            if frame is None:
                raise TypeError("frame must be a tensor when full=False")
            frame_cpu = validate_orthonormal_frame(frame, d_model=width)
            source_coords = source_cpu @ frame_cpu
            effective_k = int(frame_cpu.shape[1])

        self.alpha = alpha
        self.full = full
        self.frame = frame_cpu
        self.source_residual = source_cpu
        self.source_coords = source_coords
        self.k = effective_k
        self.frame_rank = effective_k
        self.d_model = width
        self.seed: int | None = None
        self.coords_before: list[list[float]] = []
        self.coords_after: list[list[float]] = []
        self.treatment_norms: list[float] = []
        self._frame_sha256 = (
            hashlib.sha256(frame_cpu.contiguous().numpy().tobytes()).hexdigest()
            if frame_cpu is not None
            else None
        )
        super().__init__(model, layer, position=position)

    def _edit_vectors(self, vectors: torch.Tensor, device: torch.device) -> torch.Tensor:
        if vectors.dim() != 2:
            raise HookError(f"frame interchange expects [B, d] vectors, got {tuple(vectors.shape)}")
        if int(vectors.shape[1]) != self.d_model:
            raise HookError(
                f"frame interchange residual width {int(vectors.shape[1])} "
                f"!= frame/source d_model {self.d_model}"
            )
        if int(vectors.shape[0]) < 1:
            raise HookError("frame interchange expects a non-empty batch of positions")

        rows = vectors.to(device=device, dtype=torch.float32)
        if self.full:
            source = self.source_residual.to(device=device, dtype=torch.float32)
            delta = (source - rows) * self.alpha
            edited = rows + delta
            if self.frame is not None:
                frame_device = self.frame.to(device=device, dtype=torch.float32)
                coordinates_before = rows @ frame_device
                coordinates_after = edited @ frame_device
            else:
                coordinates_before = rows
                coordinates_after = edited
        else:
            frame_device = self.frame.to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            coordinates_before = rows @ frame_device
            source_coords = self.source_coords.to(device=device, dtype=torch.float32)
            delta = ((source_coords - coordinates_before) * self.alpha) @ frame_device.T
            edited = rows + delta
            coordinates_after = edited @ frame_device

        self.coords_before.append([float(value) for value in coordinates_before[0].tolist()])
        self.coords_after.append([float(value) for value in coordinates_after[0].tolist()])
        self.treatment_norms.extend(
            float(value) for value in torch.linalg.vector_norm(delta, dim=-1).tolist()
        )
        self._record(rows, edited)
        return edited

    def diagnostics(self) -> dict[str, Any]:
        out = super().diagnostics()
        out.update(
            {
                "k": self.k,
                "frame_rank": self.k,
                "d_model": self.d_model,
                "alpha": self.alpha,
                "full": self.full,
                "seed": self.seed,
                "source_coords": [float(value) for value in self.source_coords[0].tolist()],
                "frame_sha256": self._frame_sha256,
                "frame_shape": list(self.frame.shape) if self.frame is not None else None,
                "coords_before": self.coords_before[-1] if self.coords_before else None,
                "coords_after": self.coords_after[-1] if self.coords_after else None,
                "treatment_norm": self.treatment_norms[-1] if self.treatment_norms else None,
            }
        )
        return out


def build_frame_interchange_hook(
    model: Any,
    layer: int,
    frame: torch.Tensor | None,
    source_residual: torch.Tensor,
    *,
    alpha: float = 1.0,
    position: int = -1,
    full: bool = False,
) -> FrameInterchangeHook:
    """Build and install a frame-interchange hook at ``layer``/``position``.

    ``position`` is the final prompt-colon index supplied by the caller; the
    default ``-1`` resolves to the last sequence position.  The returned
    handle edits only that position, exposes ``.remove()``, and is a context
    manager.  With ``full=True``, ``frame`` may be ``None`` or a square
    orthonormal frame (see module ruling).
    """

    return FrameInterchangeHook(
        model=model,
        layer=layer,
        frame=frame,
        source_residual=source_residual,
        alpha=alpha,
        position=position,
        full=full,
    )


def build_random_frame_interchange_hook(
    model: Any,
    layer: int,
    k: int,
    source_residual: torch.Tensor,
    seed: int,
    *,
    alpha: float = 1.0,
    position: int = -1,
) -> FrameInterchangeHook:
    """Build the random-subspace control: same interchange formula, seeded ``Q``.

    Deliberately unlike ``editing.RandomHook`` there is **no norm rescaling**:
    the edit is exactly ``h + alpha * Q Q^T (h_src - h)`` for the seeded
    random orthonormal frame, so any difference from the learned-frame arm is
    attributable to the subspace, not to a norm-matched delta.
    """

    source = as_single_vector(source_residual)
    frame = random_orthonormal_frame(int(source.shape[1]), k, seed)
    hook = build_frame_interchange_hook(
        model=model,
        layer=layer,
        frame=frame,
        source_residual=source_residual,
        alpha=alpha,
        position=position,
        full=False,
    )
    hook.seed = int(seed)
    return hook


# ---------------------------------------------------------------------------
# capture at the final colon
# ---------------------------------------------------------------------------


@dataclass
class CapturedItem:
    """One clean final-colon capture: residual plus frozen-prompt metadata."""

    residual: torch.Tensor
    prompt_ids: list[int]
    cand: dict[str, int]
    position: int
    clean_scored: dict[str, Any] | None = None
    item_key: str = ""
    prompt_sha256: str = ""


def _model_device(model: Any) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def _item_key(item: Mapping[str, Any]) -> str:
    if not isinstance(item, Mapping):
        raise TypeError("item must be a mapping")
    value = item.get("item_key", "")
    return "" if value is None else str(value)


def _prepare_prompt(
    model: Any,
    tokenizer: Any,
    item: Mapping[str, Any],
    permutation: Sequence[int],
) -> tuple[str, list[int], dict[str, int], torch.Tensor, int]:
    """Render/encode/assert the frozen scaffold; return prompt artefacts.

    The scaffold assert mirrors ``runner.behavioral_unit`` exactly: the last
    nine tokens are the non-thinking prefix plus ``[15666, 25]`` ("Answer:"),
    and the final colon position is ``len(prompt_ids) - 1`` explicitly.
    Candidate ids are checked against the frozen A/B/C map.
    """

    prompt_text = render_prompt(item, permutation, tokenizer)
    prompt_ids = [int(value) for value in tokenizer.encode(prompt_text, add_special_tokens=False)]
    if (
        len(prompt_ids) < 9
        or prompt_ids[-9:-2] != _NONTHINK_PREFIX_IDS
        or prompt_ids[-2:] != _ANSWER_COLON_IDS
    ):
        raise RuntimeError("prompt does not match the frozen non-thinking Answer: scaffold")
    cand = candidate_ids(tokenizer, prompt_text, expected=_FROZEN_CANDIDATE_IDS)
    position = len(prompt_ids) - 1
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=_model_device(model))
    return prompt_text, prompt_ids, cand, ids, position


def capture_final_colon(
    model: Any,
    tokenizer: Any,
    item: Mapping[str, Any],
    *,
    layer: int = 24,
    permutation: Sequence[int] = (0, 1, 2),
    with_clean_score: bool = True,
) -> CapturedItem:
    """Capture the clean ``layer`` block-output residual at the final colon.

    One forward per item.  Blocks are resolved via ``editing.resolve_blocks``
    (layout-robust), the residual is cloned detached onto CPU as fp32
    (``capture_positions`` in the pilot runner stores a view; keeping it
    would retain the whole ``[1, S, d]`` output), and the capture hook is
    removed in ``finally``.  With ``with_clean_score`` the same forward also
    yields the clean ``score_letters`` result (no extra forward).
    """

    if isinstance(layer, bool) or not isinstance(layer, int):
        raise TypeError("layer must be an int")
    if not isinstance(with_clean_score, bool):
        raise TypeError("with_clean_score must be a bool")
    blocks = resolve_blocks(model)
    if not 0 <= layer < len(blocks):
        raise HookError(f"layer {layer} outside [0, {len(blocks)})")

    prompt_text, prompt_ids, cand, ids, position = _prepare_prompt(
        model, tokenizer, item, permutation
    )

    holder: dict[str, torch.Tensor] = {}

    def _capture_hook(_module: Any, _inputs: Any, output: Any) -> None:
        tensor = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(tensor):
            raise HookError("capture hook expected a hidden-state tensor block output")
        if tensor.dim() != 3:
            raise HookError(
                f"capture expects block output [1, S, d], got shape {tuple(tensor.shape)}"
            )
        if position >= int(tensor.shape[1]):
            raise HookError(
                f"position {position} is invalid for sequence length {int(tensor.shape[1])}"
            )
        holder["residual"] = tensor[0, position, :].detach().clone().cpu().float()

    handle = blocks[layer].register_forward_hook(_capture_hook)
    try:
        if with_clean_score:
            clean_scored: dict[str, Any] | None = score_letters(model, ids, cand)
        else:
            model(input_ids=ids, use_cache=False)
            clean_scored = None
    finally:
        handle.remove()

    if "residual" not in holder:
        raise HookError(f"capture hook at layer {layer} did not fire during the forward")
    return CapturedItem(
        residual=holder["residual"],
        prompt_ids=prompt_ids,
        cand=dict(cand),
        position=position,
        clean_scored=clean_scored,
        item_key=_item_key(item),
        prompt_sha256=hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
    )


def capture_final_colons(
    model: Any,
    tokenizer: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    layer: int = 24,
    permutation: Sequence[int] = (0, 1, 2),
) -> dict[str, CapturedItem]:
    """Capture a batch of items (one forward each), keyed by ``item_key``.

    Item keys must be non-empty and unique (checked before any forward, so a
    duplicate cannot silently overwrite an earlier capture).  Each item is
    captured clean and independently, with its clean score from the same
    forward.
    """

    keys = [_item_key(item) for item in items]
    if any(not key for key in keys):
        raise ValueError("capture_final_colons requires a non-empty item_key for every item")
    if len(set(keys)) != len(keys):
        raise ValueError("capture_final_colons requires unique item_key values")
    captured: dict[str, CapturedItem] = {}
    for item in items:
        one = capture_final_colon(
            model,
            tokenizer,
            item,
            layer=layer,
            permutation=permutation,
            with_clean_score=True,
        )
        captured[one.item_key] = one
    return captured


# ---------------------------------------------------------------------------
# constrained margin + evaluation
# ---------------------------------------------------------------------------


def _validate_permutation(permutation: Sequence[int]) -> tuple[int, int, int]:
    if isinstance(permutation, (str, bytes)) or not isinstance(permutation, Sequence):
        raise TypeError("permutation must be a sequence of three ints")
    values = list(permutation)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("permutation entries must be ints")
    if sorted(values) != [0, 1, 2]:
        raise ValueError("permutation must contain 0, 1, 2 exactly once")
    return int(values[0]), int(values[1]), int(values[2])


def _three_finite_floats(value: Any, name: str) -> list[float]:
    if torch.is_tensor(value):
        if value.dim() != 1 or int(value.numel()) != 3:
            raise ValueError(f"{name} must contain exactly three values")
        entries = value.detach().cpu().tolist()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        entries = list(value)
        if len(entries) != 3:
            raise ValueError(f"{name} must contain exactly three values")
    else:
        raise TypeError(f"{name} must be a sequence of three real numbers")
    out: list[float] = []
    for entry in entries:
        if isinstance(entry, bool) or not isinstance(entry, (int, float)):
            raise TypeError(f"{name} entries must be real numbers")
        number = float(entry)
        if not math.isfinite(number):
            raise ValueError(f"{name} entries must be finite")
        out.append(number)
    return out


def _canonical_index(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value not in (0, 1, 2):
        raise ValueError(f"{name} must be in [0, 2], got {value}")
    return int(value)


def constrained_margin(
    scored: Mapping[str, Any],
    item: Mapping[str, Any],
    permutation: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Map a ``score_letters`` result to the primary constrained margin.

    ``margin = logp(target) - logp(counter)`` in display order: canonical
    ``target_loc``/counter indices are mapped through ``permutation`` exactly
    as the pilot runner maps them (``canonical_to_display``).  The counter is
    the canonical index that is neither the target nor ``unknown_idx``.
    ``committed_display_idx`` (argmax over the renormalised probs when present,
    else over ``option_logp``) is secondary/diagnostic only.  Fails closed on
    a missing/``None`` target, target/unknown collision, bad permutation, or
    non-finite scores.
    """

    perm = _validate_permutation(permutation)
    if not isinstance(scored, Mapping):
        raise TypeError("scored must be a mapping with option_logp")
    if "option_logp" not in scored:
        raise ValueError("scored must contain option_logp")
    option_logp = _three_finite_floats(scored["option_logp"], "option_logp")

    if not isinstance(item, Mapping):
        raise TypeError("item must be a mapping")
    if "target_loc" not in item or item.get("target_loc") is None:
        raise ValueError("item must define target_loc for the constrained margin")
    if "unknown_idx" not in item or item.get("unknown_idx") is None:
        raise ValueError("item must define unknown_idx for the constrained margin")
    target = _canonical_index(item["target_loc"], "target_loc")
    unknown = _canonical_index(item["unknown_idx"], "unknown_idx")
    if target == unknown:
        raise ValueError("target_loc and unknown_idx must differ")
    counter = next(index for index in range(3) if index not in {target, unknown})

    target_display = perm.index(target)
    counter_display = perm.index(counter)
    if scored.get("probs") is not None:
        probs = _three_finite_floats(scored["probs"], "probs")
        committed = max(range(3), key=lambda index: probs[index])
    else:
        committed = max(range(3), key=lambda index: option_logp[index])

    target_logp = option_logp[target_display]
    counter_logp = option_logp[counter_display]
    return {
        "margin": target_logp - counter_logp,
        "target_logp": target_logp,
        "counter_logp": counter_logp,
        "target_display_idx": target_display,
        "nontarget_display_idx": counter_display,
        "committed_display_idx": committed,
    }


def evaluate_frame_interchange(
    model: Any,
    tokenizer: Any,
    item: Mapping[str, Any],
    frame: torch.Tensor | None,
    source_residual: torch.Tensor,
    *,
    layer: int = 24,
    alpha: float = 1.0,
    permutation: Sequence[int] = (0, 1, 2),
    clean_margin: float | None = None,
    full: bool = False,
) -> dict[str, Any]:
    """Score one item under the interchange edit (exactly one scored forward).

    Installs the hook at the explicit final-colon position
    (``len(prompt_ids) - 1``), runs a single ``score_letters`` forward, reads
    diagnostics, and always removes the hook in ``finally`` — the frozen
    scorer and the edit are therefore in the *same* forward, as required for
    the margin to reflect downstream blocks after the edit.  Returns the
    edited margin, ``delta_margin`` versus ``clean_margin`` (``None`` when no
    clean margin is supplied for the same item), the raw scored dict, hook
    diagnostics, and the full constrained-margin breakdown.
    """

    if clean_margin is not None:
        if isinstance(clean_margin, bool) or not isinstance(clean_margin, (int, float)):
            raise TypeError("clean_margin must be a real number or None")
        clean_margin = float(clean_margin)
        if not math.isfinite(clean_margin):
            raise ValueError("clean_margin must be finite")
    perm = _validate_permutation(permutation)
    _prompt_text, _prompt_ids, cand, ids, position = _prepare_prompt(
        model, tokenizer, item, perm
    )

    handle = build_frame_interchange_hook(
        model=model,
        layer=layer,
        frame=frame,
        source_residual=source_residual,
        alpha=alpha,
        position=position,
        full=full,
    )
    try:
        scored = score_letters(model, ids, cand)
        # Fail closed (F50-12 M1): the edit must fire exactly once in the
        # scored forward — zero firings would silently return the clean
        # margin, >1 would double-edit. score_letters is one forward, so
        # anything else means the hook/layer/position contract broke.
        if handle.calls != 1:
            raise HookError(
                f"frame interchange hook fired {handle.calls} times during "
                "scored forward (expected exactly 1); refusing silent "
                "clean/double-edited margin"
            )
        diagnostics = handle.diagnostics()
    finally:
        handle.remove()

    margin = constrained_margin(scored, item, permutation=perm)
    margin_edited = float(margin["margin"])
    delta_margin = margin_edited - clean_margin if clean_margin is not None else None
    return {
        "margin_edited": margin_edited,
        "delta_margin": delta_margin,
        "scored": scored,
        "diagnostics": diagnostics,
        "margin": margin,
        "clean_margin": clean_margin,
    }
