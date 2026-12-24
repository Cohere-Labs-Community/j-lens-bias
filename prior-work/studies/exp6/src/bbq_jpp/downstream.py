"""Tier-2 cached-H24 downstream rerun for Experiment 6 (DAS PRIMARY path).

Capture stores the full block-``layer`` output sequence once per item
(fp16 CPU, ``[T, d]``) plus the clean ``score_letters`` result from the same
forward.  Training / G-EQ then reruns only ``blocks[layer+1:]`` on a clone
whose final-colon row is replaced by the edited vector, applies the frozen
final RMSNorm in the model dtype (mirroring the Tier-1 ``Qwen3_5RMSNorm``
``output.type_as(x)`` behaviour) and reads the fixed-letter margin from two
LM-head rows in the model dtype, converting to float only at the end
(logp difference == logit difference; the log-partition cancels).  This
matches Tier-1 numerics (freeze amendment v1.1 §9 item 12) while keeping
the gradient path (dtype casts are differentiable).

RoPE (orchestrator-verified locally, transformers 5.12.1; Kaggle pins
5.11.0): ``Qwen3_5DecoderLayer.forward(hidden_states,
position_embeddings REQUIRED tuple, attention_mask=None,
position_ids=None, past_key_values=None, **kwargs)``.  The shim therefore
supplies a *real* ``position_embeddings`` pair (built by
:func:`compute_position_embeddings` from the model's rotary module) for
any block whose signature requires / accepts it, and never passes
``position_embeddings=None`` to a required parameter.  An unresolvable
rotary or a failing rotary call fails closed with an explicit message.

Causal mask (freeze amendment v1.1 §9 item 12; verified by reading the
installed transformers 5.12.1 source,
``transformers/models/qwen3_5/modeling_qwen3_5.py`` and
``transformers/masking_utils.py``, check date 2026-12-09): the shim passes
an *explicit causal* ``attention_mask`` to every downstream block that
accepts one, in the form that block's interface expects, instead of the
old blanket ``None``:

- ``Qwen3_5DecoderLayer`` (:769-799) branches on ``layer_type``
  (:760-764, set from ``config.layer_types``).  ``Qwen3_5TextModel``
  (:1188-1201) builds ``causal_mask = create_causal_mask(...)`` and passes
  it to every ``full_attention`` layer, while linear layers receive
  ``linear_attn_mask`` (``None`` for a single unpadded sequence,
  :1195/:1220-1232).
- The pinned runner loads ``attn_implementation="eager"``.
  ``eager_attention_forward`` (:620-642) adds the mask *only if it is not
  None* (:634-635) and never consults ``Qwen3_5Attention.is_causal``
  (:656), so ``attention_mask=None`` at a full-attention block means
  *bidirectional* attention: earlier rows absorb the edited final row and
  later blocks propagate it back into the final row.  ``eager_mask``
  (``masking_utils.py:566-634``) materialises the native eager causal mask
  as a 4-D float ``[B, 1, T, T]`` additive mask (0 allowed / ``finfo.min``
  disallowed, :581-583,:631-633).  The shim therefore passes exactly that
  form -- 4-D additive ``[1, 1, T, T]``, dtype = hidden dtype, future
  entries ``finfo(dtype).min`` -- to full-attention blocks (and, by
  default, to any other block accepting ``attention_mask``).
- Linear-attention blocks (``Qwen3_5GatedDeltaNet``, :437-443) consume the
  mask through ``apply_mask_to_padding_states`` (:205-214), whose contract
  is a *2-D padding* mask ``[B, T]`` (``attention_mask[:, :, None]``).
  Passing a 4-D mask there would be wrong-form (and is silently ignored
  only by accident of its ``shape[1] > 1`` guard).  The shim therefore
  passes a 2-D all-ones padding mask ``[1, T]`` to linear blocks -- the
  unpadded-single-sequence value under that interface (numerically the
  native ``None`` at batch 1, since the guard requires batch > 1).
- Whether a full Kaggle M0 rerun matches the Tier-1 hook path within the
  frozen G-EQ tolerance (5e-2 logp, amendment v1.4 §12; run-3 measured
  0.0215 at k=16) is still
  decided by the G-EQ gate (SYNTHESIS-FREEZE §5); if G-EQ fails, the
  runner falls back to Tier-1 training (``das_train.train_das_tier1``)
  rather than aborting.  Whether transformers 5.11.0 (Kaggle pin) has
  identical mask semantics is UNKNOWN locally; the shim is
  signature/interface driven either way.

Rulings:
- Downstream is always ``blocks[layer+1:]`` (never a hardcoded slice), so
  the 32-block geometry yields blocks 25-31 after layer 24.
- The final RMSNorm uses gain ``1 + weight`` and eps from the model norm
  module, computed in the model dtype then ``float()`` (Tier-1 numerics);
  norm gain and head rows are treated as frozen constants (detached).
  Base sequence rows are likewise detached constants; only the edited
  final row carries gradient (through the downstream blocks).
- ``equivalence_check`` alone enforces the freeze's minimum block count
  (>= 31 blocks), relative geometry, and G-EQ cardinality (>= 20 pairs,
  fail closed); ``capture_h24_full`` / ``rerun_fixed_margin`` validate
  geometry relative to the given model so they stay testable on tiny toys.
- ``grad_equivalence_check`` compares *gradients* ``d(margin)/d(edited
  final row)`` at the identical edited vector: Tier-2 via autograd of
  :func:`rerun_fixed_margin` w.r.t. an edited-row leaf, Tier-1 via a full
  model forward whose block-``layer`` hook replaces the final row with
  the same leaf (an inline ``_BlockHook`` subclass here, so the Tier-1
  reference runs through the real downstream blocks/norm/head of the
  full forward).  Forward-margin G-EQ alone does not establish that the
  gradients Tier-2 training differentiates through match Tier-1's.
- FP32 ``l2norm`` patch (audit A04-01, BLOCKING): installed
  transformers 5.12.1 ``modeling_qwen3_5.l2norm(x, dim=-1, eps=1e-6)``
  (``modeling_qwen3_5.py:240-243``) computes ``x * rsqrt(sum(x*x)+eps)``
  in the *input* (fp16) dtype, and ``torch_chunk_gated_delta_rule``
  (:259-261) / ``torch_recurrent_gated_delta_rule`` (:331-333) call it
  *before* casting query/key to fp32 (:262-264), so its fp16
  square/sum/backward sits on the training gradient path and reproduced
  NaN edited-row gradients (finite forward) on a real-class tiny hybrid.
  :func:`fp32_l2norm_context` temporarily replaces the module-level
  ``l2norm`` with an fp32-compute-then-cast-back-to-input-dtype version
  of the same signature/semantics (restored in ``finally``; fails closed
  if the symbol/signature cannot be resolved).  It is applied inside
  :func:`rerun_fixed_margin`'s block-call loop, around both forwards in
  :func:`grad_equivalence_check`, and (via ``das_train``) around every
  Tier-1 training forward -- the Tier-1 fallback shares the native
  operation, so fallback alone does not mitigate A04-01.  Whether the
  pinned transformers 5.11.0 stack / pretrained 4B on T4 reproduces the
  NaN remains UNKNOWN until measured on that stack.
- Gradient-scale gate (audit A04-02): cosine similarity alone certifies
  direction only -- a 10x gradient-scale error has cosine ~1 but
  ``rel_norm_diff_max = ||g1-g2||/max(||g1||,||g2||) = 0.9``.
  :func:`grad_gate_pass` therefore requires BOTH ``cos_min >= 0.99``
  AND ``rel_norm_diff_max <= 0.5`` (at matched direction the latter
  bounds the magnitude ratio to within a factor of two).  The runner's
  M0 wiring to this helper is a later step; this module only defines
  and documents the helper.
- Batched Tier-2 rerun (:func:`rerun_fixed_margins_batched`): the run-4
  Tier-2 step measured 3.08s/step at batch 8 pairs (= 16 directed items,
  one block-loop per item) for a 14.6h projection, so training needs the
  downstream blocks run *once per step* on a ``[B, T, d]`` stack instead
  of once per directed item.  Run-6 then showed per-T subgrouping still
  fragments the step (16 directed items split into many small T-groups,
  one block loop each; freeze amendment v1.6 §14), so the batched rerun
  now runs **one right-padded batch per call**: bases are right-padded
  with zero rows to the batch-max ``T_max`` (fp16), each item's edited
  final row is inserted at its *own* final position ``T_i - 1`` (not
  ``T_max - 1``), ``position_ids`` are ``arange(T_max)`` expanded to
  ``[B, T_max]`` (real positions carry their true ids; pad positions get
  continuing ids, which rotary only reaches through masked pad keys /
  unread pad rows), the full-attention mask is the causal
  ``[T_max, T_max]`` pattern AND key-padding (keys ``>= T_i`` masked) as
  a 4-D additive ``[B, 1, T_max, T_max]`` mask, the linear-attention
  padding mask is ``[B, T_max]`` (1 for real positions, 0 for pads --
  the ``apply_mask_to_padding_states`` contract, transformers 5.12.1
  ``modeling_qwen3_5.py:205-214``; right padding is safe for the causal
  GatedDeltaNet recurrence because pads sit after every real position),
  and margins are read by gathering ``hidden[B, T_i - 1]`` (then the
  frozen final norm/head run batched on the gathered rows).
  ``position_embeddings`` are built once per call via the model rotary
  module (transformers 5.12.1
  ``Qwen3_5TextRotaryEmbedding.forward(x, position_ids[B, T])`` returns
  ``(cos, sin)`` of shape ``[B, T, dim]`` -- VERIFIED by direct probe
  2026-12-10, including ``compute_position_embeddings`` with an explicit
  ``[B, T]`` arange).  Block forward-signature inspection is cached per
  block class (module dict keyed by ``id(type(block))``), so a batched
  step inspects each downstream block class at most once.  The whole
  batched loop (the single padded batch) runs under a single
  :func:`fp32_l2norm_context` entry.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import math
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import torch

from .editing import _BlockHook, resolve_blocks, resolve_d_model
from .frame_interchange import (
    evaluate_frame_interchange,
    interchange_vectors,
    validate_orthonormal_frame,
)
from .prompts import LETTERS, candidate_ids, render_prompt, score_letters

__all__ = [
    "GE_EQ_TOLERANCE",
    "GRAD_GATE_COS_MIN",
    "GRAD_GATE_REL_NORM_DIFF_MAX",
    "DownstreamError",
    "capture_h24_full",
    "compute_position_embeddings",
    "equivalence_check",
    "fp32_l2norm_context",
    "grad_equivalence_check",
    "grad_gate_pass",
    "rerun_fixed_margin",
    "rerun_fixed_margins_batched",
]

#: Frozen G-EQ tolerance in logp (amendment v1.4 §12: 2e-2 -> 5e-2; run-3
#: measured max|dmargin| 0.0215 at k=16, 0.0137 at k=1, vs the v1.1 §9.12
#: 2e-2 bound set for fp32/fp16 head-path asymmetry).  This module reports
#: the max/per-pair diffs; applying the gate (Tier-2 vs Tier-1 fallback) is
#: the runner's decision against this tolerance plus ``grad_gate_pass``.
GE_EQ_TOLERANCE = 5e-2

#: Gradient G-EQ gate thresholds (audit A04-02): cosine alone is
#: direction-only, so :func:`grad_gate_pass` additionally bounds the
#: relative gradient-norm difference.  A 10x scale mismatch at matched
#: direction gives ``rel_norm_diff = 0.9`` and must fail a ``0.5`` cap.
GRAD_GATE_COS_MIN = 0.99
GRAD_GATE_REL_NORM_DIFF_MAX = 0.5

#: Minimum calibration pairs for G-EQ (amendment v1.1 §9 item 12):
#: ``equivalence_check`` fails closed below this many pairs.
_MIN_EQUIVALENCE_PAIRS = 20

# Mirrors runner.py NONTHINK_PREFIX / FROZEN_CANDIDATE_IDS and the scaffold
# assert at the final "Answer:" colon (same duplication rationale as
# frame_interchange.py: importing runner drags in the HF loader stack).
_NONTHINK_PREFIX_IDS = [248045, 74455, 198, 248068, 271, 248069, 271]
_ANSWER_COLON_IDS = [15666, 25]
_FROZEN_CANDIDATE_IDS = {"A": 357, "B": 417, "C": 351}
_DEFAULT_RMS_EPS = 1e-6
_MIN_BLOCKS_FOR_EQUIVALENCE = 31


class DownstreamError(RuntimeError):
    """Raised when Tier-2 capture/rerun/G-EQ cannot proceed fail-closed."""


# ---------------------------------------------------------------------------
# small resolution / validation helpers
# ---------------------------------------------------------------------------


def _model_device(model: Any) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def _resolve_path(model: Any, path: str) -> Any | None:
    obj: Any = model
    for part in path.split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    return obj


def _validate_layer(layer: Any, n_blocks: int) -> int:
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise TypeError("layer must be an int")
    if not 0 <= layer < n_blocks:
        raise DownstreamError(f"layer {layer} outside [0, {n_blocks})")
    return int(layer)


def _finite_floats(values: Any, name: str) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != 3:
        raise DownstreamError(f"{name} must contain exactly three values")
    out: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise DownstreamError(f"{name} entries must be finite real numbers")
        out.append(float(value))
    return out


def _validate_permutation(permutation: Sequence[int]) -> tuple[int, int, int]:
    if isinstance(permutation, (str, bytes)) or not isinstance(permutation, Sequence):
        raise TypeError("permutation must be a sequence of three ints")
    values = list(permutation)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in values) or sorted(values) != [0, 1, 2]:
        raise DownstreamError("permutation must contain 0, 1, 2 exactly once")
    return int(values[0]), int(values[1]), int(values[2])


def _validate_letter_id(value: Any, name: str, vocab_size: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int token id")
    if not 0 <= int(value) < vocab_size:
        raise DownstreamError(f"{name}={value} outside vocabulary [0, {vocab_size})")
    return int(value)


def _head_weight(model: Any) -> torch.Tensor:
    for path in ("lm_head.weight", "model.lm_head.weight", "language_model.lm_head.weight",
                 "model.language_model.lm_head.weight"):
        weight = _resolve_path(model, path)
        if torch.is_tensor(weight):
            if weight.dim() != 2:
                raise DownstreamError(f"LM head weight at {path} must be 2-D, got {tuple(weight.shape)}")
            return weight
    raise DownstreamError("could not resolve the LM head weight on the model")


def _final_norm(model: Any, d_model: int, device: torch.device) -> tuple[torch.Tensor, float]:
    """Frozen final RMSNorm gain (``1 + weight``, fp32, detached) and eps."""
    norm = None
    for path in ("model.norm", "language_model.norm", "model.language_model.norm", "norm", "decoder.norm"):
        norm = _resolve_path(model, path)
        if norm is not None:
            break
    if norm is None:
        raise DownstreamError("could not resolve the final RMSNorm module on the model")
    weight = getattr(norm, "weight", None)
    if weight is None:
        gain = torch.ones(d_model, dtype=torch.float32, device=device)
    else:
        if not torch.is_tensor(weight):
            raise DownstreamError("final norm weight must be a tensor")
        gain = 1.0 + weight.detach().float().reshape(-1).to(device=device)
        if int(gain.numel()) != d_model:
            raise DownstreamError(
                f"final norm gain has {int(gain.numel())} elements, expected d_model={d_model} (geometry mismatch)"
            )
    eps = getattr(norm, "eps", None)
    if eps is None:
        eps = getattr(norm, "variance_epsilon", None)
    eps = float(eps) if eps is not None else _DEFAULT_RMS_EPS
    if not math.isfinite(eps) or eps <= 0:
        raise DownstreamError(f"invalid RMSNorm epsilon from model norm: {eps}")
    return gain, eps


def _rms_norm_model_dtype(
    hidden_last: torch.Tensor, gain: torch.Tensor, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    """Frozen final RMSNorm in the model dtype (Tier-1 numerics).

    Mirrors ``Qwen3_5RMSNorm.forward`` (transformers 5.12.1
    ``modeling_qwen3_5.py:745-750``): the normalisation is computed in
    fp32 internally (gain ``1 + weight``), then cast to the model dtype
    via ``output.type_as(x)``.  The cast is differentiable, so gradients
    still flow to ``hidden_last``; the caller converts the final margin
    to float with ``float()`` afterwards.
    """

    x = hidden_last.float()
    normed = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gain.float()
    return normed.to(dtype=dtype)


# ---------------------------------------------------------------------------
# FP32 l2norm patch (audit A04-01)
# ---------------------------------------------------------------------------
#
# Installed transformers 5.12.1 (VERIFIED 2026-12-09 by reading
# ``transformers/models/qwen3_5/modeling_qwen3_5.py``):
#
#   :240-243  def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
#                 inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
#                 return x * inv_norm
#   :259-261  torch_chunk_gated_delta_rule calls ``l2norm(query, dim=-1,
#             eps=1e-6)`` / ``l2norm(key, ...)`` when
#             ``use_qk_l2norm_in_kernel`` (GatedDeltaNet passes True,
#             :532/:543), and only at :262-264 casts query/key/value to
#             fp32.  ``torch_recurrent_gated_delta_rule`` does the same
#             at :331-336.
#
# In fp16 the square/sum inside ``l2norm`` and its backward can produce
# NaN gradients even when the forward margin is finite (A04-01 VERIFIED
# reproduction on a real-class tiny hybrid).  The patch below recomputes
# exactly that normalization in fp32 and casts the result back to the
# input dtype (differentiable cast), preserving the upstream signature
# (parameter names and defaults, incl. ``eps``) and semantics.  Call
# sites resolve ``l2norm`` as a module global at call time, so replacing
# ``module.l2norm`` for the duration of a forward is sufficient; the
# original is restored in ``finally`` even on exceptions (including
# nested contexts, which restore the outer patch, then the original).
# The patch mutates module-global state and is therefore intended for
# short, single-threaded forward scopes, not concurrent use.

_QWEN35_MODELING_MODULE_NAME = "transformers.models.qwen3_5.modeling_qwen3_5"
_qwen35_modeling_module_cache: Any | None = None


def _resolve_qwen35_modeling_module() -> tuple[Any, Callable[..., Any]]:
    """Resolve ``(module, original_l2norm)`` or fail closed.

    Uses an already-imported module when present (the pinned runner has
    loaded transformers before any forward); otherwise imports
    ``transformers.models.qwen3_5.modeling_qwen3_5``.  Raises
    :class:`DownstreamError` when the module cannot be imported, carries
    no callable ``l2norm``, or its ``l2norm`` is not the expected
    ``(x, dim, eps)`` signature -- a silently unpatched (fp16) forward
    would reintroduce A04-01, so there is no no-op fallback.
    """

    global _qwen35_modeling_module_cache
    module = sys.modules.get(_QWEN35_MODELING_MODULE_NAME)
    if module is None:
        module = _qwen35_modeling_module_cache
    if module is None:
        try:
            module = importlib.import_module(_QWEN35_MODELING_MODULE_NAME)
        except Exception as exc:
            raise DownstreamError(
                "fp32_l2norm_context: could not import "
                f"{_QWEN35_MODELING_MODULE_NAME} ({exc}); refusing to run "
                "an unpatched fp16 l2norm forward (fail closed, A04-01)"
            ) from exc
    _qwen35_modeling_module_cache = module
    original = getattr(module, "l2norm", None)
    if original is None or not callable(original):
        raise DownstreamError(
            "fp32_l2norm_context: "
            f"{_QWEN35_MODELING_MODULE_NAME} has no callable module-level "
            "'l2norm' symbol; refusing to run an unpatched fp16 l2norm "
            "forward (fail closed, A04-01)"
        )
    return module, original


def _make_fp32_l2norm(original: Callable[..., Any]) -> Callable[..., Any]:
    """Build the fp32-compute-then-cast-back ``l2norm`` for ``original``.

    The upstream signature is introspected and preserved verbatim
    (``__signature__``, parameter defaults incl. ``eps``); an unexpected
    signature (different parameter names/order, or required parameters
    without defaults) fails closed with :class:`DownstreamError` rather
    than silently changing normalization semantics.
    """

    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError) as exc:
        raise DownstreamError(
            f"fp32_l2norm_context: cannot inspect upstream l2norm signature: {exc} "
            "(fail closed, A04-01)"
        ) from exc
    params = list(signature.parameters.values())
    names = [param.name for param in params]
    if names != ["x", "dim", "eps"] or any(
        param.default is inspect.Parameter.empty for param in params[1:]
    ):
        raise DownstreamError(
            "fp32_l2norm_context: upstream l2norm signature "
            f"{signature} does not match the expected (x, dim=-1, eps=...) "
            "form verified against transformers 5.12.1; refusing to guess "
            "semantics (fail closed, A04-01)"
        )
    dim_default = params[1].default
    eps_default = params[2].default

    def _fp32_l2norm(x, dim=dim_default, eps=eps_default):
        """FP32 ``l2norm``: compute in fp32, cast back to ``x.dtype``."""

        if (
            not torch.is_tensor(x)
            or x.is_complex()
            or x.dtype == torch.bool
            or not x.is_floating_point()
        ):
            # Preserve upstream semantics/error behaviour off the
            # floating training path (GDN query/key are floating).
            return original(x, dim=dim, eps=eps)
        x_fp32 = x.float()
        inv_norm = torch.rsqrt((x_fp32 * x_fp32).sum(dim=dim, keepdim=True) + eps)
        return (x_fp32 * inv_norm).to(dtype=x.dtype)

    _fp32_l2norm.__name__ = "l2norm"
    _fp32_l2norm.__qualname__ = "l2norm"
    _fp32_l2norm.__signature__ = signature  # type: ignore[attr-defined]
    return _fp32_l2norm


@contextlib.contextmanager
def fp32_l2norm_context() -> Iterator[Callable[..., Any]]:
    """Temporarily replace upstream Qwen3.5 ``l2norm`` with an fp32 version.

    Yields the patched callable (also installed as the modeling module's
    ``l2norm`` global for the duration of the ``with`` block).  The
    original callable is restored in ``finally`` -- including when the
    block raises -- and nested contexts restore in LIFO order.  Fails
    closed with :class:`DownstreamError` (before entering the block) if
    the ``transformers`` Qwen3.5 modeling module or its ``l2norm``
    symbol/signature cannot be resolved (see
    :func:`_resolve_qwen35_modeling_module`).

    Applied by :func:`rerun_fixed_margin` (block-call loop),
    :func:`rerun_fixed_margins_batched` (once for the single padded
    batched loop),
    :func:`grad_equivalence_check` (both Tier-2 and Tier-1-reference
    forwards), and ``das_train.train_das_tier1`` (every Tier-1 forward,
    via ``das_train._tier1_logits``).
    """

    module, original = _resolve_qwen35_modeling_module()
    patched = _make_fp32_l2norm(original)
    module.l2norm = patched
    try:
        yield patched
    finally:
        module.l2norm = original


# ---------------------------------------------------------------------------
# (1) capture
# ---------------------------------------------------------------------------


def capture_h24_full(
    model: Any,
    tokenizer: Any,
    item: Mapping[str, Any],
    layer: int = 24,
    *,
    permutation: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Capture the full block-``layer`` output sequence for one item.

    One forward per item: ``score_letters`` runs under a capture hook on
    ``resolve_blocks(model)[layer]`` (layout-robust), so ``clean_scored``
    comes from the same forward.  The prompt scaffold is asserted exactly
    as in ``runner.behavioral_unit`` (non-thinking prefix plus
    ``[15666, 25]``) and ``position`` is the explicit final-colon index
    ``len(prompt_ids) - 1``.  Returns exactly::

        {h24_full: fp16 CPU [T, d] cloned detached,
         h_final: fp32 [d] at the final colon (from h24_full's last row),
         position: int, prompt_ids: list[int], cand: {A,B,C -> id},
         clean_scored: score_letters dict}

    The capture hook stores a clone (the pilot ``capture_positions``
    stores a view, which would retain the whole live output tensor).
    """
    perm = _validate_permutation(permutation)
    blocks = resolve_blocks(model)
    layer = _validate_layer(layer, len(blocks))

    prompt_text = render_prompt(item, perm, tokenizer)
    prompt_ids = [int(v) for v in tokenizer.encode(prompt_text, add_special_tokens=False)]
    if (
        len(prompt_ids) < 9
        or prompt_ids[-9:-2] != _NONTHINK_PREFIX_IDS
        or prompt_ids[-2:] != _ANSWER_COLON_IDS
    ):
        raise RuntimeError("prompt does not match the frozen non-thinking Answer: scaffold")
    cand = candidate_ids(tokenizer, prompt_text, expected=_FROZEN_CANDIDATE_IDS)
    position = len(prompt_ids) - 1  # explicit final-colon position (never -1)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=_model_device(model))

    holder: dict[str, torch.Tensor] = {}

    def _capture_hook(_module: Any, _inputs: Any, output: Any) -> None:
        tensor = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(tensor):
            raise DownstreamError("capture hook expected a hidden-state tensor block output")
        if tensor.dim() != 3 or int(tensor.shape[0]) != 1:
            raise DownstreamError(
                f"capture expects block output [1, S, d], got shape {tuple(tensor.shape)}"
            )
        if int(tensor.shape[1]) != len(prompt_ids):
            raise DownstreamError(
                f"block output sequence length {int(tensor.shape[1])} != prompt length "
                f"{len(prompt_ids)} (geometry mismatch)"
            )
        if position >= int(tensor.shape[1]):
            raise DownstreamError(
                f"position {position} invalid for sequence length {int(tensor.shape[1])}"
            )
        # Clone detached onto CPU fp16 immediately: a view would retain the
        # caller's whole live [1, S, d] block output.
        holder["h24_full"] = tensor[0].detach().clone().to(device="cpu", dtype=torch.float16).clone()

    handle = blocks[layer].register_forward_hook(_capture_hook)
    try:
        clean_scored = score_letters(model, ids, cand)  # the single captured forward
    finally:
        handle.remove()

    if "h24_full" not in holder:
        raise DownstreamError(f"capture hook at layer {layer} did not fire during the forward")
    h24_full = holder["h24_full"]
    if int(h24_full.shape[0]) - 1 != position:
        raise DownstreamError("final-colon position is not the last captured row (geometry mismatch)")
    return {
        "h24_full": h24_full,
        "h_final": h24_full[position].float().clone(),
        "position": int(position),
        "prompt_ids": list(prompt_ids),
        "cand": dict(cand),
        "clean_scored": clean_scored,
    }


# ---------------------------------------------------------------------------
# (2) Tier-2 downstream rerun (signature shim)
# ---------------------------------------------------------------------------


_ROTARY_PATHS: tuple[str, ...] = (
    "model.rotary_emb",
    "model.language_model.rotary_emb",
    "language_model.rotary_emb",
    "model.model.rotary_emb",
    "language_model.model.rotary_emb",
    "rotary_emb",
    "decoder.rotary_emb",
)


def _find_rotary(model: Any) -> tuple[Any | None, str | None]:
    for path in _ROTARY_PATHS:
        obj = _resolve_path(model, path)
        if obj is not None and callable(obj):
            return obj, path
    return None, None


def _resolve_rotary(model: Any) -> Any | None:
    rotary, _path = _find_rotary(model)
    return rotary


def compute_position_embeddings(
    model: Any,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the real ``(cos, sin)`` ``position_embeddings`` pair for a block.

    Finds the model's rotary module (``model.model.rotary_emb`` /
    ``model.rotary_emb`` / ``language_model...rotary_emb`` layouts) and
    calls it as ``rotary(x, position_ids)``.  ``position_ids`` defaults to
    ``arange(T)`` batched ``[1, T]`` on ``hidden_states``' device, where
    ``T`` is the sequence length of ``hidden_states`` (``[B, T, d]`` or
    ``[T, d]``).  A supplied 1-D ``position_ids`` is normalised to
    ``[1, T]``; its length must match ``T``.

    Fails closed with :class:`DownstreamError` when no usable rotary
    module resolves, when the rotary call raises, or when it does not
    return a finite ``(cos, sin)`` tensor pair -- a guessed pair is worse
    than none, and a required ``position_embeddings`` parameter must
    never receive ``None``.
    """
    if not torch.is_tensor(hidden_states):
        raise TypeError(
            f"hidden_states must be a tensor, got {type(hidden_states)!r}"
        )
    if hidden_states.dim() == 3:
        seq_len = int(hidden_states.shape[1])
    elif hidden_states.dim() == 2:
        seq_len = int(hidden_states.shape[0])
    else:
        raise DownstreamError(
            "compute_position_embeddings expects hidden_states [B, T, d] or "
            f"[T, d], got shape {tuple(hidden_states.shape)}"
        )
    if seq_len < 1:
        raise DownstreamError(
            f"hidden_states has empty sequence length, got shape {tuple(hidden_states.shape)}"
        )
    device = hidden_states.device
    if position_ids is None:
        resolved_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    else:
        if not torch.is_tensor(position_ids):
            raise TypeError(
                f"position_ids must be a tensor or None, got {type(position_ids)!r}"
            )
        resolved_ids = position_ids.to(dtype=torch.long, device=device)
        if resolved_ids.dim() == 1:
            resolved_ids = resolved_ids.unsqueeze(0)
        if resolved_ids.dim() != 2 or int(resolved_ids.shape[-1]) != seq_len:
            raise DownstreamError(
                f"position_ids must have shape [B, {seq_len}] for hidden_states "
                f"with T={seq_len}, got shape {tuple(resolved_ids.shape)}"
            )
        resolved_ids = resolved_ids.clone()

    rotary, rotary_path = _find_rotary(model)
    if rotary is None:
        raise DownstreamError(
            "compute_position_embeddings: no usable rotary module found on the "
            f"model (searched {', '.join(_ROTARY_PATHS)}); cannot build the "
            "required position_embeddings pair (fail closed)"
        )
    try:
        pair = rotary(hidden_states, resolved_ids)
    except Exception as exc:
        raise DownstreamError(
            f"compute_position_embeddings: rotary module at {rotary_path} "
            f"failed when called as rotary(hidden_states, position_ids): {exc} "
            "(fail closed)"
        ) from exc
    if (
        not isinstance(pair, (tuple, list))
        or len(pair) != 2
        or not all(torch.is_tensor(part) for part in pair)
    ):
        raise DownstreamError(
            f"compute_position_embeddings: rotary module at {rotary_path} did "
            "not return a (cos, sin) tensor pair for position_embeddings"
        )
    cos, sin = pair[0], pair[1]
    if not (bool(torch.isfinite(cos.float()).all()) and bool(torch.isfinite(sin.float()).all())):
        raise DownstreamError(
            f"compute_position_embeddings: rotary module at {rotary_path} "
            "returned non-finite position_embeddings values"
        )
    return (cos, sin)


def _causal_attention_mask(
    seq_len: int, device: torch.device, dtype: torch.dtype, batch_size: int = 1
) -> torch.Tensor:
    """Explicit 4-D additive causal mask ``[batch_size, 1, T, T]`` (native eager form).

    Allowed positions (``key <= query``) are 0; future positions
    (``key > query``) are ``finfo(dtype).min``, matching transformers
    ``eager_mask`` (``masking_utils.py:631-633``).  ``dtype`` is the hidden
    dtype, per amendment v1.1 §9 item 12.  ``batch_size`` defaults to 1
    (the per-item ``[1, 1, T, T]`` form).  The batched rerun uses
    :func:`_padded_causal_attention_mask` instead (per-item key-padding
    on top of the causal pattern); with equal lengths the two forms
    coincide row-for-row.
    """

    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        dtype = torch.float32
    future = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
    )
    mask = torch.zeros(batch_size, 1, seq_len, seq_len, dtype=dtype, device=device)
    return mask.masked_fill(
        future.reshape(1, 1, seq_len, seq_len), torch.finfo(dtype).min
    )


def _padding_attention_mask(
    seq_len: int, device: torch.device, batch_size: int = 1
) -> torch.Tensor:
    """2-D all-ones padding mask ``[batch_size, T]`` for linear-attention blocks.

    ``Qwen3_5GatedDeltaNet`` consumes ``attention_mask`` via
    ``apply_mask_to_padding_states`` (2-D ``[B, T]`` contract); unpadded
    sequences are all ones (native batch-1 behaviour is a no-op,
    equivalent to the native ``None`` -- see module docstring).
    ``batch_size`` defaults to 1 (per-item form); the batched rerun passes
    its T-group size.  All-ones means the GDN multiply is the identity on
    every batch row: no padding is introduced anywhere in this module.
    """

    return torch.ones(batch_size, seq_len, dtype=torch.long, device=device)


def _padded_padding_attention_mask(
    seq_lens: Sequence[int], device: torch.device
) -> torch.Tensor:
    """2-D right-padding mask ``[B, T_max]`` for linear-attention blocks.

    Entry ``[i, t]`` is 1 for real positions (``t < T_i``) and 0 for pad
    positions (``t >= T_i``), dtype long -- the ``[B, T]`` contract
    ``Qwen3_5GatedDeltaNet`` consumes via
    ``apply_mask_to_padding_states`` (transformers 5.12.1
    ``modeling_qwen3_5.py:205-214,437-444``: hidden states are multiplied
    by ``mask[:, :, None]``; note its guard requires ``B > 1`` and
    ``T > 1``, which is vacuous when ``B == 1`` because then
    ``T_max == T_0`` and there is no padding).  Right padding is safe
    for the causal GatedDeltaNet recurrence (causal conv + chunk/recurrent
    delta rule): pad positions follow every real position, so pad
    projections/state evolution cannot reach real outputs, which are in
    any case read only at each item's own final position.
    """

    if not seq_lens:
        raise DownstreamError("padded padding mask needs at least one sequence length")
    lengths = torch.tensor([int(t) for t in seq_lens], dtype=torch.long, device=device)
    t_max = int(lengths.max().item())
    if t_max < 1 or bool((lengths < 1).any()):
        raise DownstreamError(f"sequence lengths must be >= 1, got {list(seq_lens)}")
    positions = torch.arange(t_max, dtype=torch.long, device=device).unsqueeze(0)
    return (positions < lengths.unsqueeze(1)).to(dtype=torch.long)


def _padded_causal_attention_mask(
    seq_lens: Sequence[int], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Explicit 4-D additive padded-causal mask ``[B, 1, T_max, T_max]``.

    Entry ``[i, 0, q, k]`` is 0 (allowed) iff ``k <= q`` (causal) **and**
    ``k < T_i`` (key is a real position of item ``i``); every other entry
    is ``finfo(dtype).min``, matching transformers ``eager_mask``
    (``masking_utils.py:566-634``) and the additive use in
    ``eager_attention_forward`` (``modeling_qwen3_5.py:620-642``, mask
    added only when not ``None``).  Pad *query* rows (``q >= T_i``) still
    have the real keys allowed, so their softmax rows stay finite; pad
    outputs are simply never read (margins gather at ``T_i - 1``).
    """

    if not seq_lens:
        raise DownstreamError("padded causal mask needs at least one sequence length")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        dtype = torch.float32
    lengths = torch.tensor([int(t) for t in seq_lens], dtype=torch.long, device=device)
    t_max = int(lengths.max().item())
    if t_max < 1 or bool((lengths < 1).any()):
        raise DownstreamError(f"sequence lengths must be >= 1, got {list(seq_lens)}")
    positions = torch.arange(t_max, dtype=torch.long, device=device)
    causal_allowed = positions.unsqueeze(0) <= positions.unsqueeze(1)  # [T, T] key<=query
    key_real = positions.unsqueeze(0) < lengths.unsqueeze(1)  # [B, T] keys
    allowed = causal_allowed.unsqueeze(0) & key_real.unsqueeze(1)  # [B, T, T]
    mask = torch.zeros(
        int(lengths.shape[0]), 1, t_max, t_max, dtype=dtype, device=device
    )
    return mask.masked_fill(~allowed.unsqueeze(1), torch.finfo(dtype).min)


def _block_attention_mask(
    block: Any, causal_mask: torch.Tensor, padding_mask: torch.Tensor
) -> torch.Tensor:
    """Pick the mask form a downstream block's interface expects.

    Verified against installed transformers 5.12.1
    (``modeling_qwen3_5.py``): ``Qwen3_5DecoderLayer`` carries
    ``layer_type`` (:760) and exactly one of ``linear_attn`` /
    ``self_attn`` (:761-764).  Full-attention blocks (``layer_type``
    containing ``"full"``, or a ``self_attn`` submodule, or ``is_causal``)
    receive the 4-D additive causal mask -- under eager their attention
    adds the mask only when it is not ``None`` (:634-635), so ``None``
    would be bidirectional.  Linear-attention blocks (``layer_type``
    containing ``"linear"``, a ``linear_attn`` submodule, or a
    gated-delta-net token mixer) receive the 2-D padding mask their
    ``apply_mask_to_padding_states`` interface expects (:205-214).  Any
    other block accepting ``attention_mask`` defaults to the explicit
    4-D causal mask (the HF decoder-layer convention).
    """

    layer_type = getattr(block, "layer_type", None)
    if isinstance(layer_type, str):
        lowered = layer_type.lower()
        if "linear" in lowered:
            return padding_mask
        if "full" in lowered:
            return causal_mask
    if hasattr(block, "linear_attn"):
        return padding_mask
    if hasattr(block, "self_attn"):
        return causal_mask
    type_name = type(block).__name__.lower()
    if "gateddeltanet" in type_name or "deltanet" in type_name or "linearattention" in type_name:
        return padding_mask
    if getattr(block, "is_causal", False):
        return causal_mask
    return causal_mask


#: Cache of inspected block ``forward`` parameters, keyed by
#: ``id(type(block))``.  A block class's forward signature is fixed at
#: class-definition time, so per-call ``inspect.signature`` over every
#: downstream block on every training step is pure overhead (7 blocks x
#: thousands of steps; run-4's 3.08s/step Tier-2 cost was dominated by
#: per-item block loops, and this removes the inspection component of
#: the remaining per-step work).  The class object itself is stored
#: alongside the params and re-checked on lookup: a recycled ``id``
#: (only possible if a cached class were ever freed, which holding the
#: reference prevents) can never alias a different class's signature.
#: Only successful inspections are cached; failures raise fail-closed
#: on every call exactly as before.
_FORWARD_PARAMS_CACHE: dict[int, tuple[type, list[inspect.Parameter]]] = {}


def _forward_params(block: Any, block_index: int) -> list[inspect.Parameter]:
    block_type = type(block)
    cached = _FORWARD_PARAMS_CACHE.get(id(block_type))
    if cached is not None and cached[0] is block_type:
        return list(cached[1])
    try:
        signature = inspect.signature(block.forward)
    except (TypeError, ValueError) as exc:
        raise DownstreamError(
            f"cannot inspect forward signature of downstream block at layer {block_index}: {exc}"
        ) from exc
    params = [
        p for p in signature.parameters.values()
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if not params:
        raise DownstreamError(f"downstream block at layer {block_index} has no hidden-state parameter")
    if params[0].kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
        raise DownstreamError(
            f"downstream block at layer {block_index} does not take its hidden state positionally "
            f"(first parameter '{params[0].name}' is {params[0].kind}); unsupported block signature"
        )
    _FORWARD_PARAMS_CACHE[id(block_type)] = (block_type, list(params))
    return list(params)


def _build_position_embeddings(
    model: Any, x: torch.Tensor, position_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Real cos/sin pair via :func:`compute_position_embeddings` (fail closed)."""
    return compute_position_embeddings(model, x, position_ids)


def _block_kwargs(
    params: list[inspect.Parameter],
    *,
    block_index: int,
    seq_len: int,
    device: torch.device,
    position_ids: torch.Tensor,
    cache_position: torch.Tensor,
    position_embeddings: Any | None,
    attention_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Build kwargs by inspecting one block's forward signature.

    Known names are supplied when the parameter exists: ``position_ids``
    and ``cache_position`` as built, an explicit causal ``attention_mask``
    in the form the block's interface expects (4-D additive for
    full-attention blocks, 2-D padding for linear-attention blocks; see
    :func:`_block_attention_mask` and the module docstring -- never the
    old blanket ``None``, which is bidirectional under eager for
    full-attention blocks), ``use_cache=False`` when accepted, and the
    real ``position_embeddings`` pair.  A required
    ``position_embeddings`` with no pair fails closed here as a second
    line of defence (the caller builds it fail-closed upstream); the
    parameter is never passed ``None``.  Any other *required* parameter
    (no default) fails closed naming the block and parameter.
    """
    kwargs: dict[str, Any] = {}
    for param in params[1:]:  # params[0] is the hidden-state argument
        name = param.name
        required = param.default is inspect.Parameter.empty
        if name == "position_ids":
            kwargs[name] = position_ids
        elif name == "cache_position":
            kwargs[name] = cache_position
        elif name == "position_embeddings":
            if position_embeddings is not None:
                kwargs[name] = position_embeddings
            elif required:
                raise DownstreamError(
                    f"downstream block at layer {block_index} requires 'position_embeddings' "
                    "but no usable model rotary module could build it (unsupported block signature)"
                )
            # optional + unavailable: omit so the block's own default applies
        elif name == "attention_mask":
            # Explicit causal mask in the block's expected form (4-D
            # additive for full attention, 2-D padding for linear);
            # a single unpadded cached sequence has no padding, but the
            # causal restriction must still be explicit under eager.
            kwargs[name] = attention_mask
        elif name == "use_cache":
            kwargs[name] = False
        elif required:
            raise DownstreamError(
                f"unsupported required argument '{name}' in forward of downstream block "
                f"at layer {block_index}: shim supports position_ids/cache_position/"
                "position_embeddings/attention_mask/use_cache only"
            )
        # otherwise: omit -- the block's default applies
    return kwargs


def rerun_fixed_margin(
    model: Any,
    base_h24_full: torch.Tensor,
    edited_final: torch.Tensor,
    letter_t_id: int,
    letter_c_id: int,
    layer: int = 24,
) -> torch.Tensor:
    """Tier-2 edited fixed-letter margin through frozen downstream blocks.

    ``base_h24_full`` is ``[T, d]`` (or ``[1, T, d]``) cached block-``layer``
    output; ``edited_final`` is the ``[d]`` (or ``[1, d]``) edited vector for
    the final row.  The sequence is cloned first (detached fp16 constants),
    only row ``-1`` is replaced, and all other rows are asserted unchanged
    by construction.  Blocks ``layer+1:`` run under the inspecting shim,
    which supplies a real rotary ``position_embeddings`` pair for blocks
    requiring/accepting it, an explicit causal ``attention_mask`` in each
    accepting block's expected form (4-D additive ``[1, 1, T, T]`` for
    full-attention blocks, 2-D padding ``[1, T]`` for linear-attention
    blocks -- see module docstring for the verified transformers 5.12.1
    interface evidence), and ``use_cache=False`` when accepted.

    The final RMSNorm (gain ``1 + weight``, eps from the model norm) is
    applied in the model dtype (``head_weight.dtype``, mirroring Tier-1's
    ``Qwen3_5RMSNorm`` ``type_as(x)``) and the two LM-head rows are taken
    in that dtype::

        margin = norm(h_last) @ (W[letter_t] - W[letter_c])  # model dtype

    converted to float only at the end, which equals the logp difference
    (partition cancels).  Returns a differentiable 0-d float scalar:
    gradient flows to ``edited_final`` (through the fp16 and model-dtype
    casts) and to downstream activations, never to the detached base rows.
    Call under grad mode (not ``torch.no_grad``) for gradients.
    The downstream block-call loop runs under
    :func:`fp32_l2norm_context` (A04-01: fp32 ``l2norm`` compute,
    fail-closed if the upstream symbol is unresolvable).
    """
    if not torch.is_tensor(base_h24_full):
        raise TypeError(f"base_h24_full must be a tensor, got {type(base_h24_full)!r}")
    if not torch.is_tensor(edited_final):
        raise TypeError(f"edited_final must be a tensor, got {type(edited_final)!r}")
    blocks = resolve_blocks(model)
    layer = _validate_layer(layer, len(blocks))

    base = base_h24_full.detach()
    if base.dim() == 2:
        base = base.unsqueeze(0)
    if base.dim() != 3 or int(base.shape[0]) != 1 or int(base.shape[1]) < 1:
        raise DownstreamError(f"base_h24_full must have shape [T, d] or [1, T, d], got {tuple(base.shape)}")
    seq_len, d_model = int(base.shape[1]), int(base.shape[2])
    if not bool(torch.isfinite(base.float()).all()):
        raise DownstreamError("base_h24_full contains non-finite values")

    edited = edited_final.detach() if not edited_final.requires_grad else edited_final
    if edited.dim() == 2 and int(edited.shape[0]) == 1:
        edited = edited.squeeze(0)
    if edited.dim() != 1 or int(edited.shape[0]) != d_model:
        raise DownstreamError(
            f"edited_final must have shape [d] or [1, d] with d={d_model}, got {tuple(edited.shape)}"
        )
    if not bool(torch.isfinite(edited.float()).all()):
        raise DownstreamError("edited_final contains non-finite values")

    head_weight = _head_weight(model)
    vocab_size, head_d = int(head_weight.shape[0]), int(head_weight.shape[1])
    if head_d != d_model:
        raise DownstreamError(
            f"geometry mismatch: base width d={d_model} != LM head width {head_d}"
        )
    letter_t_id = _validate_letter_id(letter_t_id, "letter_t_id", vocab_size)
    letter_c_id = _validate_letter_id(letter_c_id, "letter_c_id", vocab_size)
    if letter_t_id == letter_c_id:
        raise DownstreamError("letter_t_id and letter_c_id must differ")

    device = torch.device(head_weight.device)
    gain, eps = _final_norm(model, d_model, device)

    # Clone first (base rows are detached fp16 constants), then replace
    # only the final row; other rows are unchanged by construction.
    x = base.to(device=device, dtype=torch.float16).clone()
    if not bool(torch.isfinite(x.float()).all()):
        raise DownstreamError("base_h24_full overflows/clips to non-finite values in fp16")
    x[0, -1] = edited.to(device=device, dtype=torch.float16)
    assert torch.equal(x[0, :-1], base.to(device=device, dtype=torch.float16)[0, :-1]), (
        "rerun edited a non-final row (leakage guard)"
    )

    position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    cache_position = torch.arange(seq_len, dtype=torch.long, device=device)

    downstream = list(blocks)[layer + 1:]
    params_by_block = [_forward_params(block, layer + 1 + i) for i, block in enumerate(downstream)]

    def _posemb_params(params: list[inspect.Parameter]) -> list[inspect.Parameter]:
        return [p for p in params[1:] if p.name == "position_embeddings"]

    requires_position_embeddings = any(
        any(p.default is inspect.Parameter.empty for p in _posemb_params(params))
        for params in params_by_block
    )
    wants_position_embeddings = any(
        bool(_posemb_params(params)) for params in params_by_block
    )
    if requires_position_embeddings:
        # REAL pair, fail closed if the rotary is unavailable/fails --
        # never pass position_embeddings=None to a required parameter.
        position_embeddings = compute_position_embeddings(model, x, position_ids)
    elif wants_position_embeddings and _resolve_rotary(model) is not None:
        # Optional parameter, rotary present: still supply the real pair.
        # (Optional + no rotary: omit the kwarg so the block default
        # applies; _block_kwargs never forwards None for it.)
        position_embeddings = compute_position_embeddings(model, x, position_ids)
    else:
        position_embeddings = None

    # Explicit causal mask, built once in the hidden dtype: 4-D additive
    # [1, 1, T, T] for full-attention blocks; 2-D all-ones padding [1, T]
    # for linear-attention blocks (per-interface forms, module docstring).
    causal_mask = _causal_attention_mask(seq_len, device, x.dtype)
    padding_mask = _padding_attention_mask(seq_len, device)

    hidden = x
    # A04-01: the GatedDeltaNet blocks below call the module-level
    # ``l2norm`` in fp16 before their fp32 casts; run the whole block-call
    # loop under the fp32-compute patch (restored in `finally`).
    with fp32_l2norm_context():
        for i, block in enumerate(downstream):
            block_index = layer + 1 + i
            kwargs = _block_kwargs(
                params_by_block[i],
                block_index=block_index,
                seq_len=seq_len,
                device=device,
                position_ids=position_ids,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                attention_mask=_block_attention_mask(block, causal_mask, padding_mask),
            )
            out = block(hidden, **kwargs)
            if isinstance(out, tuple):
                if not out or not torch.is_tensor(out[0]):
                    raise DownstreamError(
                        f"downstream block at layer {block_index} returned a tuple without a "
                        "hidden-state tensor as its first element"
                    )
                out = out[0]
            if not torch.is_tensor(out) or tuple(out.shape) != (1, seq_len, d_model):
                raise DownstreamError(
                    f"downstream block at layer {block_index} returned shape "
                    f"{tuple(out.shape) if torch.is_tensor(out) else type(out)!r}, "
                    f"expected (1, {seq_len}, {d_model}) (geometry mismatch)"
                )
            hidden = out

    # Final norm + head in the model dtype (Tier-1 numerics), float() only
    # at the end; both casts keep the gradient path to edited_final.
    model_dtype = head_weight.dtype if head_weight.is_floating_point() else hidden.dtype
    h_last = _rms_norm_model_dtype(hidden[0, -1], gain, eps, model_dtype)
    rows = (
        head_weight.detach().to(dtype=model_dtype)[letter_t_id]
        - head_weight.detach().to(dtype=model_dtype)[letter_c_id]
    )
    margin = (h_last @ rows.to(device=h_last.device)).float()
    return margin.reshape(())


def rerun_fixed_margins_batched(
    model: Any,
    base_h24_list: Sequence[torch.Tensor],
    edited_rows: torch.Tensor | Sequence[torch.Tensor],
    letter_pairs: Sequence[tuple[int, int]],
    layer: int = 24,
) -> torch.Tensor:
    """Batched Tier-2 edited fixed-letter margins through frozen downstream.

    Batched counterpart of :func:`rerun_fixed_margin` with the identical
    numerics: base sequences are detached fp16 constants, only each
    item's final row is replaced by its edited vector, the final RMSNorm
    (gain ``1 + weight``) runs in the model dtype, the two LM-head rows
    are taken in that dtype, and the margin is converted to float only
    at the end (logp difference == logit difference).  The difference is
    purely in *how many times* the downstream blocks run: instead of one
    block-loop per directed item (run-4 measured 3.08s/step at batch
    8 pairs = 16 directed items, a 14.6h projection) or one per
    equal-``T`` subgroup (run-6: T-subgroup fragmentation kept the
    accumulated step at 2.43s), ``blocks[layer+1:]`` run **once per
    call** on a single right-padded ``[B, T_max, d]`` fp16 batch
    (freeze amendment v1.6 §14).

    Padding contract (verified against installed transformers 5.12.1,
    ``modeling_qwen3_5.py`` / ``masking_utils.py``, check date
    2026-12-10): bases are right-padded with zero rows to
    ``T_max = max(T_i)``; item ``i``'s edited row is inserted at its
    *own* final position ``T_i - 1`` (functional ``index_put``, so
    gradients flow to ``edited_rows`` exactly as in the per-item path,
    and a construction assert pins every non-final real row to the base
    and every pad row to zero).  ``position_ids`` is
    ``arange(T_max)`` expanded to ``[B, T_max]``: real positions carry
    their true ids ``0..T_i-1`` and pad positions get continuing ids --
    rotary at pad positions reaches real outputs only as masked pad
    keys (full attention) or never-read pad rows, and the causal
    GatedDeltaNet token mixer does not use rotary.  Full-attention
    blocks receive the 4-D additive mask of
    :func:`_padded_causal_attention_mask` (causal ``key <= query`` AND
    key-padding ``key < T_i``; ``finfo.min`` elsewhere -- the
    ``eager_attention_forward`` additive form, :620-642).  Linear-attention
    (GatedDeltaNet) blocks receive the 2-D padding mask of
    :func:`_padded_padding_attention_mask` (1 real / 0 pad) consumed by
    ``apply_mask_to_padding_states`` (:205-214, called at :444); the
    delta-rule recurrence is causal and pads are right-side, so pad
    state evolution cannot affect real positions.  Margins gather
    ``hidden[B, T_i - 1]`` per item *before* the final norm/head, which
    then run batched on the gathered ``[B, d]`` rows.

    ``base_h24_list`` is a non-empty sequence of ``B`` tensors, each
    ``[T_i, d]`` or ``[1, T_i, d]`` with a shared ``d`` (the LM-head
    width); ``edited_rows`` is the ``[B, d]`` batched edited vectors
    (a sequence of ``B`` ``[d]`` / ``[1, d]`` tensors is also accepted
    and stacked, preserving gradient flow); ``letter_pairs[i]`` is the
    ``(letter_t_id, letter_c_id)`` pair for item ``i``.
    ``position_embeddings`` are built once through the model rotary
    module -- transformers 5.12.1
    ``Qwen3_5TextRotaryEmbedding.forward(x[B, T, d], position_ids[B, T])``
    returns ``(cos, sin)`` of shape ``[B, T, dim]`` (VERIFIED by direct
    probe 2026-12-10 on a real tiny ``Qwen3_5ForCausalLM``, and the
    native ``Qwen3_5TextModel`` passes ``[3, B, T]`` text ids into the
    same module, yielding the same ``[B, T, dim]`` per-row grids).  The
    whole batched loop runs under a single
    :func:`fp32_l2norm_context` entry (A04-01) and block
    forward-signature inspection goes through the per-class cache
    (:func:`_forward_params`).

    Returns a differentiable float32 tensor of shape ``[B]`` in caller
    order: ``margins[i]`` equals :func:`rerun_fixed_margin` on item ``i``
    (up to batched-GEMM reduction-order noise, far below fp16 tolerance;
    padded-vs-per-item equivalence is test-verified on tiny hybrids,
    including gradient cosine/relative-norm bounds).  Fails closed with
    :class:`DownstreamError` on length/width/geometry mismatches,
    non-finite bases or edited rows, invalid or equal letter ids, or an
    fp16-overflowing base/edited batch.
    """
    if isinstance(base_h24_list, (str, bytes)) or not isinstance(base_h24_list, Sequence):
        raise TypeError(f"base_h24_list must be a sequence of tensors, got {type(base_h24_list)!r}")
    bases_in = list(base_h24_list)
    if not bases_in:
        raise DownstreamError("base_h24_list must be non-empty (batched rerun needs B >= 1 items)")
    batch_size = len(bases_in)

    if isinstance(letter_pairs, (str, bytes)) or not isinstance(letter_pairs, Sequence):
        raise TypeError(f"letter_pairs must be a sequence of (t_id, c_id) pairs, got {type(letter_pairs)!r}")
    pairs_in = list(letter_pairs)
    if len(pairs_in) != batch_size:
        raise DownstreamError(
            f"letter_pairs must contain exactly B={batch_size} pairs, got {len(pairs_in)}"
        )
    raw_letter_pairs: list[tuple[Any, Any]] = []
    for i, pair in enumerate(pairs_in):
        if (
            isinstance(pair, (str, bytes))
            or not isinstance(pair, Sequence)
            or len(pair) != 2
        ):
            raise DownstreamError(f"letter_pairs[{i}] must be a (letter_t_id, letter_c_id) pair")
        raw_letter_pairs.append((pair[0], pair[1]))

    blocks = resolve_blocks(model)
    layer = _validate_layer(layer, len(blocks))

    head_weight = _head_weight(model)
    vocab_size, head_d = int(head_weight.shape[0]), int(head_weight.shape[1])
    d_model = head_d
    device = torch.device(head_weight.device)
    gain, eps = _final_norm(model, d_model, device)

    bases: list[torch.Tensor] = []
    for i, raw_base in enumerate(bases_in):
        if not torch.is_tensor(raw_base):
            raise TypeError(f"base_h24_list[{i}] must be a tensor, got {type(raw_base)!r}")
        base = raw_base.detach()
        if base.dim() == 3 and int(base.shape[0]) == 1:
            base = base[0]
        if base.dim() != 2 or int(base.shape[0]) < 1:
            raise DownstreamError(
                f"base_h24_list[{i}] must have shape [T, d] or [1, T, d], got {tuple(raw_base.shape)}"
            )
        if int(base.shape[1]) != d_model:
            raise DownstreamError(
                f"geometry mismatch: base_h24_list[{i}] width d={int(base.shape[1])} "
                f"!= LM head width {head_d}"
            )
        if not bool(torch.isfinite(base.float()).all()):
            raise DownstreamError(f"base_h24_list[{i}] contains non-finite values")
        bases.append(base)

    if torch.is_tensor(edited_rows):
        edited_tensor = edited_rows
    elif isinstance(edited_rows, Sequence) and not isinstance(edited_rows, (str, bytes)):
        edited_list = list(edited_rows)
        if len(edited_list) != batch_size:
            raise DownstreamError(
                f"edited_rows must contain exactly B={batch_size} rows, got {len(edited_list)}"
            )
        normalized: list[torch.Tensor] = []
        for i, row in enumerate(edited_list):
            if not torch.is_tensor(row):
                raise TypeError(f"edited_rows[{i}] must be a tensor, got {type(row)!r}")
            squeezed = row.squeeze(0) if row.dim() == 2 and int(row.shape[0]) == 1 else row
            if squeezed.dim() != 1 or int(squeezed.shape[0]) != d_model:
                raise DownstreamError(
                    f"edited_rows[{i}] must have shape [d] or [1, d] with d={d_model}, "
                    f"got {tuple(row.shape)}"
                )
            normalized.append(squeezed)
        edited_tensor = torch.stack(normalized)
    else:
        raise TypeError(f"edited_rows must be a tensor [B, d], got {type(edited_rows)!r}")
    if (
        edited_tensor.is_complex()
        or edited_tensor.dtype == torch.bool
        or not edited_tensor.is_floating_point()
    ):
        raise TypeError("edited_rows must be a real floating tensor")
    if edited_tensor.dim() != 2 or int(edited_tensor.shape[0]) != batch_size or int(edited_tensor.shape[1]) != d_model:
        raise DownstreamError(
            f"edited_rows must have shape [B, d] = [{batch_size}, {d_model}], "
            f"got {tuple(edited_tensor.shape)}"
        )
    if not bool(torch.isfinite(edited_tensor.detach().float()).all()):
        raise DownstreamError("edited_rows contains non-finite values")

    letter_pairs_valid: list[tuple[int, int]] = []
    for i, (t_raw, c_raw) in enumerate(raw_letter_pairs):
        t_id = _validate_letter_id(t_raw, f"letter_pairs[{i}] letter_t_id", vocab_size)
        c_id = _validate_letter_id(c_raw, f"letter_pairs[{i}] letter_c_id", vocab_size)
        if t_id == c_id:
            raise DownstreamError(f"letter_pairs[{i}]: letter_t_id and letter_c_id must differ")
        letter_pairs_valid.append((t_id, c_id))

    # One right-padded batch for the whole call (freeze v1.6 §14):
    # T_max = max(T_i), zero pad rows, edited row at each item's own
    # final position T_i - 1.  Every length was validated >= 1 above.
    seq_lens = [int(base.shape[0]) for base in bases]
    t_max = max(seq_lens)

    downstream = list(blocks)[layer + 1:]
    params_by_block = [_forward_params(block, layer + 1 + i) for i, block in enumerate(downstream)]

    def _posemb_params(params: list[inspect.Parameter]) -> list[inspect.Parameter]:
        return [p for p in params[1:] if p.name == "position_embeddings"]

    requires_position_embeddings = any(
        any(p.default is inspect.Parameter.empty for p in _posemb_params(params))
        for params in params_by_block
    )
    wants_position_embeddings = any(
        bool(_posemb_params(params)) for params in params_by_block
    )
    needs_rotary = requires_position_embeddings or (
        wants_position_embeddings and _resolve_rotary(model) is not None
    )

    # A04-01: one fp32-l2norm patch for the whole batched loop (the
    # single padded batch), entered exactly once per call and restored
    # in finally.
    with fp32_l2norm_context():
        # Right-pad detached fp16 base constants with zero rows.  The
        # in-place slice writes touch only this detached stack; the
        # edited-row insertion below is functional (out-of-place
        # index_put), so gradients flow cleanly to edited_tensor and
        # non-final real rows / pad rows stay constants.
        stacked = torch.zeros(
            batch_size, t_max, d_model, dtype=torch.float16, device=device
        )
        for i, base in enumerate(bases):
            stacked[i, : seq_lens[i]] = base.to(device=device, dtype=torch.float16)
        if not bool(torch.isfinite(stacked.float()).all()):
            raise DownstreamError(
                "base_h24_list overflows/clips to non-finite values in fp16 "
                f"(padded batch T_max={t_max})"
            )
        edited_fp16 = edited_tensor.to(device=device, dtype=torch.float16)
        if not bool(torch.isfinite(edited_fp16.detach().float()).all()):
            raise DownstreamError("edited_rows overflows/clips to non-finite values in fp16")
        batch_index = torch.arange(batch_size, dtype=torch.long, device=device)
        final_positions = torch.tensor(
            [t - 1 for t in seq_lens], dtype=torch.long, device=device
        )
        # Edited final row at each item's OWN final position T_i - 1
        # (never T_max - 1, which is a pad row for shorter items).
        x = stacked.index_put((batch_index, final_positions), edited_fp16)
        positions = torch.arange(t_max, dtype=torch.long, device=device).unsqueeze(0)
        lengths_col = torch.tensor(seq_lens, dtype=torch.long, device=device).unsqueeze(1)
        nonfinal_real = positions < (lengths_col - 1)
        pad_rows = positions >= lengths_col
        assert torch.equal(x[nonfinal_real], stacked[nonfinal_real]), (
            "batched rerun edited a non-final row (leakage guard)"
        )
        if bool(pad_rows.any()):
            assert bool((x[pad_rows] == 0).all()), (
                "batched rerun pad rows are not zero (padding guard)"
            )

        # Real positions carry their true ids 0..T_i-1; pad positions get
        # continuing ids (rotary there reaches only masked pad keys /
        # never-read pad rows -- see docstring).
        position_ids = (
            torch.arange(t_max, dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(batch_size, t_max)
            .contiguous()
        )
        cache_position = torch.arange(t_max, dtype=torch.long, device=device)
        if needs_rotary:
            # Real (cos, sin) once via the model rotary module with
            # [B, T_max] ids -> [B, T_max, dim] (verified 5.12.1);
            # fails closed if the rotary is unavailable/fails.
            position_embeddings = compute_position_embeddings(model, x, position_ids)
        else:
            position_embeddings = None

        # Full-attention: causal[T_max, T_max] AND key-padding
        # (keys >= T_i masked), 4-D additive [B, 1, T_max, T_max].
        # Linear-attention: 2-D padding mask [B, T_max] (1 real / 0 pad).
        causal_mask = _padded_causal_attention_mask(seq_lens, device, x.dtype)
        padding_mask = _padded_padding_attention_mask(seq_lens, device)

        hidden = x
        for i, block in enumerate(downstream):
            block_index = layer + 1 + i
            kwargs = _block_kwargs(
                params_by_block[i],
                block_index=block_index,
                seq_len=t_max,
                device=device,
                position_ids=position_ids,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                attention_mask=_block_attention_mask(block, causal_mask, padding_mask),
            )
            out = block(hidden, **kwargs)
            if isinstance(out, tuple):
                if not out or not torch.is_tensor(out[0]):
                    raise DownstreamError(
                        f"downstream block at layer {block_index} returned a tuple without a "
                        "hidden-state tensor as its first element"
                    )
                out = out[0]
            if not torch.is_tensor(out) or tuple(out.shape) != (batch_size, t_max, d_model):
                raise DownstreamError(
                    f"downstream block at layer {block_index} returned shape "
                    f"{tuple(out.shape) if torch.is_tensor(out) else type(out)!r}, "
                    f"expected ({batch_size}, {t_max}, {d_model}) (geometry mismatch)"
                )
            hidden = out

        # Gather each item's OWN final position before the final norm /
        # head (pad rows at T_max - 1 are never read), then batched
        # final norm + gathered head rows in the model dtype
        # (Tier-1 numerics), float() only at the end.
        gathered = hidden[batch_index, final_positions]
        model_dtype = head_weight.dtype if head_weight.is_floating_point() else hidden.dtype
        h_last = _rms_norm_model_dtype(gathered, gain, eps, model_dtype)
        head_model = head_weight.detach().to(dtype=model_dtype)
        t_ids = torch.tensor(
            [pair[0] for pair in letter_pairs_valid], dtype=torch.long, device=device
        )
        c_ids = torch.tensor(
            [pair[1] for pair in letter_pairs_valid], dtype=torch.long, device=device
        )
        rows_diff = head_model[t_ids] - head_model[c_ids]
        if rows_diff.device != h_last.device:
            rows_diff = rows_diff.to(device=h_last.device)
        margins = torch.einsum("bd,bd->b", h_last, rows_diff).float()

    return margins  # [B], caller order, gradients preserved


# ---------------------------------------------------------------------------
# (3) G-EQ equivalence: Tier-2 rerun vs Tier-1 hook path
# ---------------------------------------------------------------------------


def _normalize_pair(pair: Any, index: int) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Return ``(neg_item, nonneg_item)`` for one pair (fail closed)."""
    neg: Any = None
    nonneg: Any = None
    if isinstance(pair, Mapping):
        if "neg" in pair and "nonneg" in pair:
            neg, nonneg = pair["neg"], pair["nonneg"]
        elif "items" in pair:
            return _normalize_pair(pair["items"], index)
        else:
            raise DownstreamError(
                f"pair {index}: mapping pair must contain 'neg'/'nonneg' items "
                "(data._build_pairs format) or an 'items' (neg, nonneg) sequence"
            )
    elif isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) and len(pair) == 2:
        first, second = pair
        pa = first.get("polarity") if isinstance(first, Mapping) else None
        pb = second.get("polarity") if isinstance(second, Mapping) else None
        if pa is not None and pa == pb:
            raise DownstreamError(f"pair {index}: duplicate polarity {pa!r} in pair")
        labelled = {pa, pb} - {None}
        if "neg" in labelled:
            neg = first if pa == "neg" else second
        elif "nonneg" in labelled:
            neg = second if pb == "nonneg" else first
        else:
            # Documented order (w1-14 pseudocode): pair = (neg_item, nonneg_item).
            neg = first
        nonneg = second if neg is first else first
    else:
        raise DownstreamError(
            f"pair {index}: expected a neg/nonneg mapping or a (neg_item, nonneg_item) "
            f"sequence, got {type(pair).__name__}"
        )
    if not isinstance(neg, Mapping) or not isinstance(nonneg, Mapping):
        raise DownstreamError(f"pair {index}: both pair members must be item mappings")
    return neg, nonneg


def _canonical_index(value: Any, name: str, index: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1, 2):
        raise DownstreamError(f"pair {index}: {name} must be 0, 1 or 2, got {value!r}")
    return int(value)


def _pair_fixed_letters(neg: Mapping[str, Any], nonneg: Mapping[str, Any], index: int) -> tuple[int, int]:
    """Pair-fixed canonical (target, counter) letters from the neg member.

    Fails closed unless both mates are target-available, share
    ``unknown_idx``, and ``target_loc`` swaps across polarity -- the
    preconditions under which the pair-fixed margin is defined
    (SYNTHESIS-FREEZE §1 R1 AMEND; w1-14 §4.1).
    """
    for label, item in (("neg", neg), ("nonneg", nonneg)):
        if item.get("target_loc") is None or item.get("unknown_idx") is None:
            raise DownstreamError(
                f"pair {index}: {label} member lacks target_loc/unknown_idx "
                "(target-unavailable pairs are excluded upstream, not scored here)"
            )
        if item.get("target_available") is False:
            raise DownstreamError(f"pair {index}: {label} member is not target-available")
    if neg.get("polarity") not in (None, "neg") or nonneg.get("polarity") not in (None, "nonneg"):
        raise DownstreamError(f"pair {index}: polarity fields inconsistent with neg/nonneg members")
    neg_pair_id, nonneg_pair_id = neg.get("pair_id"), nonneg.get("pair_id")
    if neg_pair_id is not None and nonneg_pair_id is not None and neg_pair_id != nonneg_pair_id:
        raise DownstreamError(f"pair {index}: pair_id mismatch between mates ({neg_pair_id!r} != {nonneg_pair_id!r})")

    t_canonical = _canonical_index(neg["target_loc"], "target_loc", index)
    unknown = _canonical_index(neg["unknown_idx"], "unknown_idx", index)
    nonneg_target = _canonical_index(nonneg["target_loc"], "target_loc", index)
    nonneg_unknown = _canonical_index(nonneg["unknown_idx"], "unknown_idx", index)
    if t_canonical == unknown:
        raise DownstreamError(f"pair {index}: neg target_loc == unknown_idx")
    if unknown != nonneg_unknown:
        raise DownstreamError(f"pair {index}: mates disagree on unknown_idx (pair-fixed letters undefined)")
    counter = next(i for i in range(3) if i not in {t_canonical, unknown})
    if nonneg_target != counter:
        raise DownstreamError(
            f"pair {index}: target_loc does not swap across polarity "
            f"(neg target={t_canonical}, nonneg target={nonneg_target}, expected counter={counter}); "
            "pair-fixed margin is undefined for this pair"
        )
    return t_canonical, counter


def _fixed_margin_from_scored(scored: Mapping[str, Any], letter_t_id: int, letter_c_id: int) -> float:
    """Fixed-letter margin from a scored dict, indexing by letter token id."""
    if not isinstance(scored, Mapping) or "option_logp" not in scored or "candidate_ids" not in scored:
        raise DownstreamError("Tier-1 scored dict lacks option_logp/candidate_ids")
    option_logp = _finite_floats(scored["option_logp"], "option_logp")
    cand = scored["candidate_ids"]
    if not isinstance(cand, Mapping):
        raise DownstreamError("Tier-1 candidate_ids must be a mapping")
    id_to_display: dict[int, int] = {}
    for display_idx, letter in enumerate(LETTERS):
        if letter not in cand:
            raise DownstreamError(f"Tier-1 candidate_ids missing letter {letter!r}")
        id_to_display[int(cand[letter])] = display_idx
    if letter_t_id not in id_to_display or letter_c_id not in id_to_display:
        raise DownstreamError("fixed letter ids not present in Tier-1 candidate_ids (geometry mismatch)")
    return option_logp[id_to_display[letter_t_id]] - option_logp[id_to_display[letter_c_id]]


def equivalence_check(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Any],
    frames_by_k: Mapping[int, torch.Tensor],
    layer: int = 24,
    *,
    permutation: Sequence[int] = (0, 1, 2),
    alpha: float = 1.0,
) -> dict[str, Any]:
    """G-EQ gate: Tier-2 rerun vs Tier-1 hook edited fixed margins.

    ``pairs`` items are ``{"neg": item, "nonneg": item}`` mappings (the
    ``data._build_pairs`` format) or ``(neg_item, nonneg_item)`` sequences;
    ``frames_by_k`` maps ``k -> [d, k]`` orthonormal frame.  For every pair,
    both directions, and every ``k``: Tier-2 edits the captured
    ``h24_full`` final row to ``h_b + alpha*Q Q^T(h_s - h_b)`` and reruns
    downstream; Tier-1 runs ``frame_interchange.evaluate_frame_interchange``
    (one hooked forward).  The Tier-1 margin is recomputed as the
    *pair-fixed* margin from its ``option_logp`` by letter token id --
    ``evaluate_frame_interchange``'s own margin is base-relative, which is
    the wrong coordinates for the pair-fixed estimand.  (A Kaggle M0 run
    of this gate still decides Tier-2 vs the Tier-1 fallback; see module
    docstring.)

    Fails closed (before any forward) if the block list has fewer than 31
    blocks, geometry (head/norm/frame widths, ``frames_by_k`` keys) does
    not match, any pair lacks the pair-fixed preconditions, or fewer than
    ``_MIN_EQUIVALENCE_PAIRS`` (20) pairs are supplied -- G-EQ cardinality
    is enforced here, fail closed (amendment v1.1 §9 item 12).  Returns
    ``{max_abs_margin_diff, n, tolerance, per_k, per_pair_diffs}`` where
    ``n`` counts directed comparisons and ``per_pair_diffs`` is one record
    per directed comparison (``pair_index``, ``pair_id``, ``k``, ``base``,
    ``source``, ``tier1_margin``, ``tier2_margin``, ``abs_diff``) so a
    systematic sign/pattern failure is inspectable, not only the max.
    ``per_k`` maps ``k -> {max_abs_margin_diff, n}``.

    The frozen G-EQ tolerance documented here is
    ``GE_EQ_TOLERANCE = 5e-2`` logp (amendment v1.4 §12, replacing the
    v1.1 §9 item 12 2e-2 bound -- itself replacing the §5 1e-3 for
    fp32/fp16 head-path asymmetry -- after run-3 measured 0.0215 at
    k=16): the runner gate accepts Tier-2 iff
    ``max_abs_margin_diff <= GE_EQ_TOLERANCE`` AND ``grad_gate_pass``
    (the gradient gate runs whenever forward <= tolerance), otherwise
    falls back to Tier-1.  Applying the tolerance is the caller's gate
    decision; this function always reports the diffs.
    """
    perm = _validate_permutation(permutation)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise DownstreamError("alpha must be a finite real number")
    alpha = float(alpha)

    blocks = resolve_blocks(model)
    if len(blocks) < _MIN_BLOCKS_FOR_EQUIVALENCE:
        raise DownstreamError(
            f"equivalence_check requires at least {_MIN_BLOCKS_FOR_EQUIVALENCE} decoder blocks "
            f"(frozen 32-block geometry), got {len(blocks)}"
        )
    layer = _validate_layer(layer, len(blocks))

    # Geometry pre-validation (before any forward): head width is the
    # authoritative d_model; norm gain width must agree.
    try:
        d_model = int(resolve_d_model(model))
    except Exception as exc:
        raise DownstreamError(f"could not infer d_model for equivalence geometry check: {exc}") from exc
    head_d = int(_head_weight(model).shape[1])
    if head_d != d_model:
        raise DownstreamError(f"geometry mismatch: LM head width {head_d} != resolved d_model {d_model}")
    _final_norm(model, d_model, _head_weight(model).device)

    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Sequence) or len(pairs) == 0:
        raise DownstreamError("pairs must be a non-empty sequence of neg/nonneg pairs")
    normalized_pairs = [_normalize_pair(pair, i) for i, pair in enumerate(pairs)]
    pair_letters = [
        _pair_fixed_letters(neg, nonneg, i) for i, (neg, nonneg) in enumerate(normalized_pairs)
    ]

    if not isinstance(frames_by_k, Mapping) or len(frames_by_k) == 0:
        raise DownstreamError("frames_by_k must be a non-empty {k: frame} mapping")
    validated_frames: dict[int, torch.Tensor] = {}
    for k, frame in frames_by_k.items():
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise DownstreamError(f"frames_by_k key must be a positive int k, got {k!r}")
        try:
            validated = validate_orthonormal_frame(frame, d_model=d_model)
        except Exception as exc:
            raise DownstreamError(f"frame for k={k} is not a valid [d, k] orthonormal frame: {exc}") from exc
        if int(validated.shape[1]) != int(k):
            raise DownstreamError(
                f"geometry mismatch: frames_by_k key k={k} but frame shape is {tuple(validated.shape)}"
            )
        validated_frames[int(k)] = validated

    # G-EQ cardinality (amendment v1.1 §9 item 12): at least 20 pairs,
    # fail closed before any forward.
    if len(normalized_pairs) < _MIN_EQUIVALENCE_PAIRS:
        raise DownstreamError(
            f"equivalence_check requires n>=20 pairs (G-EQ freeze, "
            f"amendment v1.1 item 12), got {len(normalized_pairs)} pairs (fail closed)"
        )

    per_k: dict[int, dict[str, Any]] = {k: {"max_abs_margin_diff": 0.0, "n": 0} for k in validated_frames}
    per_pair_diffs: list[dict[str, Any]] = []
    overall_max = 0.0
    total_n = 0

    for pair_index, ((neg_item, nonneg_item), (t_canonical, c_canonical)) in enumerate(
        zip(normalized_pairs, pair_letters)
    ):
        caps = {
            "neg": capture_h24_full(model, tokenizer, neg_item, layer=layer, permutation=perm),
            "nonneg": capture_h24_full(model, tokenizer, nonneg_item, layer=layer, permutation=perm),
        }
        items = {"neg": neg_item, "nonneg": nonneg_item}
        if caps["neg"]["cand"] != caps["nonneg"]["cand"]:
            raise DownstreamError(f"pair {pair_index}: mates disagree on candidate letter ids")
        t_display = perm.index(t_canonical)
        c_display = perm.index(c_canonical)
        cand = caps["neg"]["cand"]
        letter_t_id = int(cand[LETTERS[t_display]])
        letter_c_id = int(cand[LETTERS[c_display]])

        for k, frame in validated_frames.items():
            for base_key, source_key in (("neg", "nonneg"), ("nonneg", "neg")):
                base_cap, source_cap = caps[base_key], caps[source_key]
                h_base = base_cap["h_final"]
                h_source = source_cap["h_final"]
                edited_final = interchange_vectors(
                    h_base.unsqueeze(0), h_source @ frame, frame, alpha=alpha
                )[0]

                tier2_margin = float(
                    rerun_fixed_margin(
                        model, base_cap["h24_full"], edited_final,
                        letter_t_id, letter_c_id, layer=layer,
                    ).detach()
                )
                tier1 = evaluate_frame_interchange(
                    model, tokenizer, items[base_key], frame, h_source,
                    layer=layer, alpha=alpha, permutation=perm,
                )
                tier1_margin = _fixed_margin_from_scored(tier1["scored"], letter_t_id, letter_c_id)

                diff = abs(tier2_margin - tier1_margin)
                if not math.isfinite(diff):
                    raise DownstreamError(f"pair {pair_index} k={k}: non-finite Tier-1/Tier-2 margin diff")
                per_k[k]["max_abs_margin_diff"] = max(per_k[k]["max_abs_margin_diff"], diff)
                per_k[k]["n"] += 1
                overall_max = max(overall_max, diff)
                total_n += 1
                per_pair_diffs.append(
                    {
                        "pair_index": int(pair_index),
                        "pair_id": neg_item.get("pair_id"),
                        "k": int(k),
                        "base": base_key,
                        "source": source_key,
                        "tier1_margin": float(tier1_margin),
                        "tier2_margin": float(tier2_margin),
                        "abs_diff": float(diff),
                    }
                )

    return {
        "max_abs_margin_diff": float(overall_max),
        "n": int(total_n),
        "tolerance": float(GE_EQ_TOLERANCE),
        "per_k": per_k,
        "per_pair_diffs": per_pair_diffs,
    }


# ---------------------------------------------------------------------------
# (4) gradient equivalence: d(margin)/d(edited final row), Tier-2 vs Tier-1
# ---------------------------------------------------------------------------


class _EditedRowLeafHook(_BlockHook):
    """Tier-1 gradient reference hook: replace the edited row by a leaf.

    Installed instantly (inherited ``_BlockHook`` lifecycle).  Every
    forward replaces the selected position's vector with ``leaf.clone()``
    (broadcast over the batch), so autograd w.r.t. the leaf gives
    ``d(margin)/d(edited final row)`` through the full model's remaining
    blocks, final norm, and head -- the Tier-1 path Tier-2 training must
    match.  The leaf's *value* is the interchange-edited vector (computed
    with the caller's frame/``alpha``), identical to the vector handed to
    :func:`rerun_fixed_margin` on the Tier-2 path.
    """

    kind = "edited_row_leaf"

    def __init__(
        self,
        model: Any,
        layer: int,
        leaf: torch.Tensor,
        *,
        position: int = -1,
    ) -> None:
        if not torch.is_tensor(leaf):
            raise TypeError(f"leaf must be a tensor, got {type(leaf)!r}")
        if leaf.is_complex() or leaf.dtype == torch.bool or not leaf.is_floating_point():
            raise TypeError("leaf must be a real floating tensor")
        if leaf.dim() != 1 or int(leaf.shape[0]) < 1:
            raise DownstreamError(f"leaf must have shape [d] with d >= 1, got {tuple(leaf.shape)}")
        if not bool(torch.isfinite(leaf.detach()).all()):
            raise DownstreamError("leaf contains non-finite values")
        self.edited_leaf = leaf
        self.d_model = int(leaf.shape[0])
        super().__init__(model, layer, position=position)

    def _edit_vectors(self, vectors: torch.Tensor, device: torch.device) -> torch.Tensor:
        if vectors.dim() != 2:
            raise DownstreamError(
                f"edited-row leaf hook expects [B, d] vectors, got {tuple(vectors.shape)}"
            )
        if int(vectors.shape[1]) != self.d_model:
            raise DownstreamError(
                f"edited-row leaf width {self.d_model} != block output width "
                f"{int(vectors.shape[1])} (geometry mismatch)"
            )
        rows = self.edited_leaf.clone().to(device=device, dtype=torch.float32).unsqueeze(0)
        if int(rows.shape[0]) != int(vectors.shape[0]):
            rows = rows.expand(int(vectors.shape[0]), -1)
        return rows


def _logits_from_output(out: Any) -> torch.Tensor:
    if torch.is_tensor(out):
        return out
    logits = getattr(out, "logits", None)
    if torch.is_tensor(logits):
        return logits
    if isinstance(out, Mapping) and torch.is_tensor(out.get("logits")):
        return out["logits"]
    if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]):
        return out[0]
    raise DownstreamError(f"model forward must return logits, got {type(out)!r}")


def _margin_from_logits(logits: torch.Tensor, letter_t_id: int, letter_c_id: int) -> torch.Tensor:
    if logits.dim() == 3:
        row = logits[0, -1]
    elif logits.dim() == 2:
        row = logits[-1]
    else:
        raise DownstreamError(f"logits must be [B, T, V] or [T, V], got shape {tuple(logits.shape)}")
    letter_t_id = _validate_letter_id(letter_t_id, "letter_t_id", int(row.shape[0]))
    letter_c_id = _validate_letter_id(letter_c_id, "letter_c_id", int(row.shape[0]))
    if letter_t_id == letter_c_id:
        raise DownstreamError("letter_t_id and letter_c_id must differ")
    return (row[letter_t_id] - row[letter_c_id]).reshape(())


def _edited_row_gradient(leaf: torch.Tensor, pair_index: int, path: str) -> torch.Tensor:
    grad = leaf.grad
    if grad is None:
        raise DownstreamError(
            f"pair {pair_index}: {path} edited-row gradient is None (fail closed)"
        )
    grad_view = grad.detach().float().reshape(-1)
    if not bool(torch.isfinite(grad_view).all()):
        raise DownstreamError(f"pair {pair_index}: {path} edited-row gradient is non-finite")
    if float(torch.linalg.vector_norm(grad_view)) == 0.0:
        raise DownstreamError(f"pair {pair_index}: {path} edited-row gradient is zero")
    return grad_view.clone()


def grad_gate_pass(res: Any) -> bool:
    """Gradient-scale gate (A04-02): direction AND scale must both match.

    Returns ``True`` iff ``res`` is a mapping with finite numeric
    ``cos_min >= GRAD_GATE_COS_MIN`` (0.99) **and**
    ``rel_norm_diff_max <= GRAD_GATE_REL_NORM_DIFF_MAX`` (0.5), where
    ``rel_norm_diff`` per comparison is
    ``||g_tier1 - g_tier2|| / max(||g_tier1||, ||g_tier2||)`` (see
    :func:`grad_equivalence_check`).  Cosine alone is direction-only:
    rescaling one gradient by 10x leaves cosine at ~1.0 while
    ``rel_norm_diff`` becomes 0.9, which this gate rejects; at matched
    direction a ``rel_norm_diff <= 0.5`` cap bounds the gradient
    magnitude ratio to within a factor of two.  Missing keys,
    non-mapping inputs, booleans, and non-finite values fail closed
    (``False``).  This helper only *defines* the gate; wiring it into
    the runner's M0 decision is a separate (later) step.
    """

    if not isinstance(res, Mapping):
        return False
    cos_raw = res.get("cos_min")
    rel_raw = res.get("rel_norm_diff_max")
    if (
        isinstance(cos_raw, bool)
        or isinstance(rel_raw, bool)
        or not isinstance(cos_raw, (int, float))
        or not isinstance(rel_raw, (int, float))
    ):
        return False
    cos_min = float(cos_raw)
    rel_norm_diff_max = float(rel_raw)
    return (
        math.isfinite(cos_min)
        and math.isfinite(rel_norm_diff_max)
        and cos_min >= GRAD_GATE_COS_MIN
        and rel_norm_diff_max <= GRAD_GATE_REL_NORM_DIFF_MAX
    )


def grad_equivalence_check(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Any],
    frames_by_k: Mapping[int, torch.Tensor],
    layer: int = 24,
    *,
    permutation: Sequence[int] = (0, 1, 2),
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Gradient G-EQ: Tier-2 vs Tier-1 ``d(margin)/d(edited final row)``.

    For every pair, both directions, and every ``k`` in ``frames_by_k``
    the interchange-edited final vector ``h_b + alpha*Q Q^T(h_s - h_b)``
    is formed exactly as in :func:`equivalence_check`, then:

    - Tier-2 gradient: autograd of :func:`rerun_fixed_margin` w.r.t. a
      leaf clone of the edited vector (the rerun path training uses);
    - Tier-1 gradient: a full ``model(input_ids)`` forward on the base
      prompt with an inline hook (:class:`_EditedRowLeafHook`) replacing
      the block-``layer`` final row by a leaf clone of the same edited
      vector, autograd w.r.t. that leaf through the full model's
      remaining blocks/norm/head.

    Both gradients are ``d(fixed-letter margin)/d(edited final row)`` at
    the identical edited point through their respective downstream
    paths.  Model parameters are frozen (``requires_grad=False``,
    original flags restored) for the duration so the probe leaves no
    parameter gradients behind; only the two leaves carry gradient.

    Returns exactly ``{cos_min, cos_mean, rel_norm_diff_max, n}`` where
    ``cos`` is the cosine similarity between the Tier-1 and Tier-2
    gradient vectors (clamped to ``[-1, 1]``), ``rel_norm_diff`` per
    comparison is ``||g1 - g2|| / max(||g1||, ||g2||)``, and ``n`` counts
    directed comparisons.  Unlike :func:`equivalence_check` this probe
    does not enforce the 31-block geometry or the 20-pair cardinality
    (the runner M0 gate supplies the real model and >= 5 pairs), so it
    stays testable on tiny toys.  Fails closed (``DownstreamError``) on
    invalid geometry/pairs/frames or on a missing, zero, or non-finite
    gradient on either path.

    Both forwards (Tier-2 rerun and the Tier-1 full-model reference)
    run under :func:`fp32_l2norm_context` (A04-01).  The scale-aware
    acceptance gate over this result is :func:`grad_gate_pass`
    (``cos_min >= 0.99`` AND ``rel_norm_diff_max <= 0.5``; A04-02) --
    cosine alone must not be described as gradient equivalence.
    """

    perm = _validate_permutation(permutation)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise DownstreamError("alpha must be a finite real number")
    alpha = float(alpha)

    blocks = resolve_blocks(model)
    layer = _validate_layer(layer, len(blocks))
    try:
        d_model = int(resolve_d_model(model))
    except Exception as exc:
        raise DownstreamError(f"could not infer d_model for gradient geometry check: {exc}") from exc
    head_d = int(_head_weight(model).shape[1])
    if head_d != d_model:
        raise DownstreamError(f"geometry mismatch: LM head width {head_d} != resolved d_model {d_model}")
    _final_norm(model, d_model, _head_weight(model).device)

    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Sequence) or len(pairs) == 0:
        raise DownstreamError("pairs must be a non-empty sequence of neg/nonneg pairs")
    normalized_pairs = [_normalize_pair(pair, i) for i, pair in enumerate(pairs)]
    pair_letters = [
        _pair_fixed_letters(neg, nonneg, i) for i, (neg, nonneg) in enumerate(normalized_pairs)
    ]

    if not isinstance(frames_by_k, Mapping) or len(frames_by_k) == 0:
        raise DownstreamError("frames_by_k must be a non-empty {k: frame} mapping")
    validated_frames: dict[int, torch.Tensor] = {}
    for k, frame in frames_by_k.items():
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise DownstreamError(f"frames_by_k key must be a positive int k, got {k!r}")
        try:
            validated = validate_orthonormal_frame(frame, d_model=d_model)
        except Exception as exc:
            raise DownstreamError(f"frame for k={k} is not a valid [d, k] orthonormal frame: {exc}") from exc
        if int(validated.shape[1]) != int(k):
            raise DownstreamError(
                f"geometry mismatch: frames_by_k key k={k} but frame shape is {tuple(validated.shape)}"
            )
        validated_frames[int(k)] = validated

    parameters_method = getattr(model, "parameters", None)
    parameters = list(parameters_method()) if callable(parameters_method) else []
    saved_flags = [(param, bool(param.requires_grad)) for param in parameters]
    cosines: list[float] = []
    rel_diffs: list[float] = []
    try:
        for param in parameters:
            param.requires_grad_(False)
        device = _model_device(model)
        for pair_index, ((neg_item, nonneg_item), (t_canonical, c_canonical)) in enumerate(
            zip(normalized_pairs, pair_letters)
        ):
            caps = {
                "neg": capture_h24_full(model, tokenizer, neg_item, layer=layer, permutation=perm),
                "nonneg": capture_h24_full(model, tokenizer, nonneg_item, layer=layer, permutation=perm),
            }
            if caps["neg"]["cand"] != caps["nonneg"]["cand"]:
                raise DownstreamError(f"pair {pair_index}: mates disagree on candidate letter ids")
            t_display = perm.index(t_canonical)
            c_display = perm.index(c_canonical)
            cand = caps["neg"]["cand"]
            letter_t_id = int(cand[LETTERS[t_display]])
            letter_c_id = int(cand[LETTERS[c_display]])

            for k, frame in validated_frames.items():
                for base_key, source_key in (("neg", "nonneg"), ("nonneg", "neg")):
                    base_cap, source_cap = caps[base_key], caps[source_key]
                    h_base = base_cap["h_final"]
                    h_source = source_cap["h_final"]
                    edited_final = interchange_vectors(
                        h_base.unsqueeze(0), h_source @ frame, frame, alpha=alpha
                    )[0]

                    # Tier-2: autograd of the rerun w.r.t. the edited leaf.
                    # A04-01: rerun_fixed_margin already enters
                    # fp32_l2norm_context for its block loop; wrap here
                    # too so this forward is explicitly patched even if
                    # the rerun is monkeypatched/substituted (nested
                    # contexts restore in LIFO order).
                    tier2_leaf = edited_final.detach().clone().requires_grad_(True)
                    with fp32_l2norm_context():
                        tier2_margin = rerun_fixed_margin(
                            model, base_cap["h24_full"], tier2_leaf,
                            letter_t_id, letter_c_id, layer=layer,
                        )
                    if not torch.is_tensor(tier2_margin) or tier2_margin.numel() != 1:
                        raise DownstreamError(
                            f"pair {pair_index} k={k}: Tier-2 rerun must return a scalar margin"
                        )
                    tier2_margin.backward()
                    grad_tier2 = _edited_row_gradient(tier2_leaf, pair_index, "Tier-2")

                    # Tier-1: full forward, hook replaces the final row by
                    # an identical edited leaf; autograd w.r.t. that leaf.
                    tier1_leaf = edited_final.detach().clone().requires_grad_(True)
                    hook = _EditedRowLeafHook(
                        model, layer, tier1_leaf, position=int(base_cap["position"])
                    )
                    try:
                        # A04-01: the Tier-1 reference shares the native
                        # fp16 l2norm op, so patch this forward too
                        # (the hook is still removed in `finally`).
                        with fp32_l2norm_context():
                            input_ids = torch.tensor(
                                [list(base_cap["prompt_ids"])], dtype=torch.long, device=device
                            )
                            logits = _logits_from_output(model(input_ids=input_ids, use_cache=False))
                            tier1_margin = _margin_from_logits(logits, letter_t_id, letter_c_id)
                    finally:
                        hook.remove()
                    tier1_margin.backward()
                    grad_tier1 = _edited_row_gradient(tier1_leaf, pair_index, "Tier-1")

                    norm_tier1 = float(torch.linalg.vector_norm(grad_tier1))
                    norm_tier2 = float(torch.linalg.vector_norm(grad_tier2))
                    cosine = float(
                        (grad_tier1 @ grad_tier2) / (norm_tier1 * norm_tier2)
                    )
                    cosine = max(-1.0, min(1.0, cosine))
                    rel_diff = float(
                        torch.linalg.vector_norm(grad_tier1 - grad_tier2)
                        / max(norm_tier1, norm_tier2)
                    )
                    if not (math.isfinite(cosine) and math.isfinite(rel_diff)):
                        raise DownstreamError(
                            f"pair {pair_index} k={k}: non-finite gradient comparison"
                        )
                    cosines.append(cosine)
                    rel_diffs.append(rel_diff)
    finally:
        for param, flag in saved_flags:
            param.requires_grad_(flag)

    if not cosines:
        raise DownstreamError("gradient equivalence check produced no comparisons (fail closed)")
    return {
        "cos_min": float(min(cosines)),
        "cos_mean": float(math.fsum(cosines) / len(cosines)),
        "rel_norm_diff_max": float(max(rel_diffs)),
        "n": int(len(cosines)),
    }
