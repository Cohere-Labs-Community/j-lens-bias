"""Causal residual-stream clamping for the BBQ J vs J++ pilot.

The treatment is the official two-atom coordinate clamp at the output of one
decoder block (``block_output``), applied only at the final prompt-colon
position supplied by the runner:

    V = [unit_atom(t1), unit_atom(t2)]        # [d, 2]
    c = V^+ h
    c* = 0                                    # mode="zero"
    h' = h + alpha * V (c* - c) = h - alpha * V c

Only the component of ``h`` in ``span(V)`` is changed.  The random control
builds a seeded random two-dimensional orthonormal frame, removes the residual
component in that frame, and rescales the resulting delta to the treatment's
realized norm (within +/-10%) at the same layer and position.

Both builders install the hook immediately and return a handle exposing
``.remove()``; the handle is also a context manager and removes the hook in
``finally`` even when the forward raises.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .lenses import (
    LensError,
    QwenLensAdapter,
    as_single_vector,
    find_atom_source,
    register_atom_source,
)

__all__ = [
    "HookError",
    "EditHook",
    "RandomHook",
    "build_edit_hook",
    "build_random_hook",
    "treatment_delta_norm",
    "resolve_blocks",
    "resolve_d_model",
]

_NORM_RATIO_TOLERANCE = 0.10


class HookError(RuntimeError):
    """Raised when a hook cannot be installed or a position is invalid."""


def _get_module(model: Any, path: str) -> torch.nn.Module | None:
    obj: Any = model
    for part in path.split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    return obj if isinstance(obj, torch.nn.Module) else None


def resolve_blocks(model: Any) -> torch.nn.ModuleList:
    """Resolve the decoder-block list across Qwen 3.5 wrapper layouts."""

    for path in (
        "model.layers",
        "language_model.layers",
        "model.language_model.layers",
        "layers",
        "decoder.layers",
    ):
        obj = _get_module(model, path)
        if isinstance(obj, torch.nn.ModuleList):
            return obj
        if isinstance(obj, (list, tuple)) and all(isinstance(item, torch.nn.Module) for item in obj):
            return torch.nn.ModuleList(list(obj))
    raise HookError("could not resolve model decoder blocks (model.layers)")


def resolve_d_model(model: Any) -> int:
    """Infer ``d_model`` from the LM head, embedding table, or config."""

    for path in (
        "lm_head.weight",
        "model.lm_head.weight",
        "model.embed_tokens.weight",
        "model.model.embed_tokens.weight",
        "embed_tokens.weight",
    ):
        obj: Any = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and torch.is_tensor(obj) and obj.dim() == 2:
            return int(obj.shape[1])
    config = getattr(model, "config", None)
    for name in ("hidden_size", "d_model", "n_embd"):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    raise HookError("could not infer d_model from the model")


def _check_atom_ids(atom_ids: Sequence[int], vocab_size: int | None = None) -> list[int]:
    if isinstance(atom_ids, (str, bytes)) or not isinstance(atom_ids, Sequence):
        raise TypeError("atom_ids must be a sequence of token ids")
    ids: list[int] = []
    for token_id in atom_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"atom id must be an int, got {type(token_id)!r}")
        if token_id < 0:
            raise ValueError(f"atom id must be non-negative, got {token_id}")
        if vocab_size is not None and token_id >= vocab_size:
            raise ValueError(f"atom id {token_id} outside vocabulary [0, {vocab_size})")
        ids.append(token_id)
    if not ids:
        raise ValueError("atom_ids must not be empty")
    if len(ids) != 2:
        raise ValueError(f"zero clamp requires exactly two option atoms, got {len(ids)}")
    return ids


def _unit_frame_from_atoms(atoms: torch.Tensor, *, label: str) -> torch.Tensor:
    frame = atoms.float()
    if frame.dim() != 2 or frame.shape[1] < 1:
        raise ValueError(f"{label} atoms must be a [d, K] tensor")
    norms = torch.linalg.vector_norm(frame, dim=0, keepdim=True)
    if not bool(torch.isfinite(frame).all()) or bool((norms == 0).any()):
        raise LensError(f"{label} atoms contain non-finite or zero vectors")
    return frame / norms


def _frame_for(
    source: Any,
    layer: int,
    atom_ids: Sequence[int],
) -> torch.Tensor:
    if isinstance(source, QwenLensAdapter):
        return source.official_unit_atoms(layer, atom_ids)
    atoms = source.official_unit_atoms(layer, atom_ids)
    if not torch.is_tensor(atoms):
        raise TypeError("atom source returned a non-tensor frame")
    return _unit_frame_from_atoms(atoms, label="residual")


def treatment_delta_norm(
    residual: torch.Tensor,
    maps: Mapping[int | str, torch.Tensor] | QwenLensAdapter | Any,
    layer: int,
    atom_ids: Sequence[int] | torch.Tensor,
    alpha: float = 1.0,
) -> float:
    """Return the realized treatment edit norm ``||alpha V V^+ h||`` at one position.

    ``residual`` is the clean block-output vector at the runner-supplied final
    colon position, shaped ``[d]`` or ``[1, d]``.  Two unit atoms are used, so
    the zero-clamp displacement is exactly ``-alpha V c`` with ``c = V^+ h``.
    This lets the behavior pass precompute the J++ norm without a second forward
    and lets :func:`build_random_hook` match it.

    ``maps`` may be a :class:`QwenLensAdapter`, any object exposing
    ``unit_atoms(layer, token_ids)``, or the map dict a previously constructed
    adapter registered (the normal runner path).  ``atom_ids`` may also be a
    ``[d]``/``[d, K]`` tensor of explicit atom directions.
    """

    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a real number")
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")

    vector = as_single_vector(residual)

    if torch.is_tensor(atom_ids):
        frame = _unit_frame_from_atoms(atom_ids, label="explicit")
    else:
        source = find_atom_source(maps)
        if source is None:
            raise TypeError(
                "no atom source for maps; construct QwenLensAdapter(maps) first, "
                "pass the adapter, or pass explicit [d, K] atom directions"
            )
        frame = _frame_for(source, int(layer), _check_atom_ids(atom_ids))
    if frame.shape[0] != vector.shape[1]:
        raise ValueError(
            f"atom dimension {frame.shape[0]} != residual width {vector.shape[1]}"
        )

    frame = frame.to(device=vector.device, dtype=torch.float32)
    coordinates = torch.linalg.pinv(frame) @ vector[0]
    delta = -alpha * (frame @ coordinates)
    return float(torch.linalg.vector_norm(delta.detach()))


class _BlockHook:
    """Shared install/remove lifecycle and position handling for block hooks."""

    kind = "hook"

    def __init__(self, model: Any, layer: int, position: int = -1) -> None:
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise TypeError("layer must be an int")
        if isinstance(position, bool) or not isinstance(position, int):
            raise TypeError("position must be an int")
        blocks = resolve_blocks(model)
        if not 0 <= layer < len(blocks):
            raise HookError(f"layer {layer} outside [0, {len(blocks)})")
        self.model = model
        self.layer = layer
        self.position = position
        self.block = blocks[layer]
        self.block_output: torch.Tensor | None = None
        self.calls = 0
        self.norm_ratios: list[float] = []
        self.realized_norms: list[float] = []
        self._handle: Any = None
        self._installed = False
        self.install()

    # ------------------------------------------------------------- lifecycle
    @property
    def installed(self) -> bool:
        return self._installed

    def install(self) -> "_BlockHook":
        if self._installed:
            return self
        self._handle = self.block.register_forward_hook(self._hook)
        self._installed = True
        return self

    def remove(self) -> "_BlockHook":
        handle, self._handle = self._handle, None
        if handle is not None:
            handle.remove()
        self._installed = False
        return self

    close = remove

    def __enter__(self) -> "_BlockHook":
        return self.install()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.remove()
        return False

    # ----------------------------------------------------------------- hook
    def _resolve_position(self, seq_len: int) -> int:
        position = self.position
        if position < 0:
            position += seq_len
        if not 0 <= position < seq_len:
            raise HookError(
                f"position {self.position} is invalid for sequence length {seq_len}"
            )
        return position

    def _hook(self, module: Any, args: Any, output: Any) -> Any:
        if isinstance(output, tuple):
            if not output or not torch.is_tensor(output[0]):
                raise HookError("block output tuple does not start with a hidden-state tensor")
            hidden = output[0]
            return (self._transform(hidden),) + output[1:]
        if not torch.is_tensor(output):
            raise HookError(f"unsupported block output type: {type(output)!r}")
        return self._transform(output)

    def _transform(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.dim() == 2:
            batched = hidden.unsqueeze(0)
            squeeze = True
        elif hidden.dim() == 3:
            batched = hidden
            squeeze = False
        else:
            raise HookError(f"block output must be 2-D or 3-D, got {tuple(hidden.shape)}")
        position = self._resolve_position(int(batched.shape[1]))

        vector = batched[:, position, :].float()
        edited = self._edit_vectors(vector, device=vector.device)
        out = batched.clone()
        out[:, position, :] = edited.to(dtype=batched.dtype)
        self.block_output = out
        return out.squeeze(0) if squeeze else out

    def _edit_vectors(self, vectors: torch.Tensor, device: torch.device) -> torch.Tensor:
        raise NotImplementedError

    def _record(self, before: torch.Tensor, after: torch.Tensor) -> None:
        delta = after - before
        realized = torch.linalg.vector_norm(delta, dim=-1)
        baseline = torch.linalg.vector_norm(before, dim=-1)
        ratio = realized / baseline.clamp_min(1e-12)
        self.calls += 1
        self.realized_norms.extend(float(value) for value in realized.tolist())
        self.norm_ratios.extend(float(value) for value in ratio.tolist())

    def diagnostics(self) -> dict[str, Any]:
        """Per-hook metadata for the JSONL ``intervention`` record."""

        return {
            "kind": self.kind,
            "layer": self.layer,
            "position": self.position,
            "calls": self.calls,
            "norm_ratio": self.norm_ratio,
            "norm_ratios": list(self.norm_ratios),
            "realized_norm": self.realized_norm,
            "realized_norms": list(self.realized_norms),
        }

    @property
    def norm_ratio(self) -> float | None:
        """Last realized ``||h' - h|| / ||h||`` ratio (runner convenience)."""

        return self.norm_ratios[-1] if self.norm_ratios else None

    @property
    def realized_norm(self) -> float | None:
        """Last realized edit norm ``||h' - h||`` (runner convenience)."""

        return self.realized_norms[-1] if self.realized_norms else None


class EditHook(_BlockHook):
    """Two-atom zero clamp at one block output and one sequence position."""

    kind = "j_clamp"

    def __init__(
        self,
        model: Any,
        adapter: QwenLensAdapter,
        maps: Mapping[int | str, torch.Tensor] | QwenLensAdapter,
        layer: int,
        atom_ids: Sequence[int],
        alpha: float = 1.0,
        mode: str = "zero",
        position: int = -1,
    ) -> None:
        if mode != "zero":
            raise ValueError(f"unsupported edit mode {mode!r}; only 'zero' is implemented")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError("alpha must be a real number")
        alpha = float(alpha)
        if not math.isfinite(alpha):
            raise ValueError("alpha must be finite")
        if not isinstance(adapter, QwenLensAdapter):
            raise TypeError("adapter must be a QwenLensAdapter")
        ids = _check_atom_ids(atom_ids, adapter.vocab_size)
        if layer not in adapter.maps:
            raise LensError(f"layer {layer} is not present in the lens maps")
        if isinstance(maps, Mapping) and not (
            layer in maps or str(layer) in maps
        ):
            raise LensError(f"layer {layer} is not present in the supplied maps")
        register_atom_source(maps, adapter)

        frame = adapter.official_unit_atoms(layer, ids).float()
        cosine = float(torch.dot(frame[:, 0], frame[:, 1]).abs())
        if cosine > 0.999:
            raise LensError(
                f"option atoms at layer {layer} are near-parallel (|cos|={cosine:.6f} > 0.999)"
            )
        self.atom_ids = ids
        self.alpha = alpha
        self.mode = mode
        self.frame = frame
        self.pinv = torch.linalg.pinv(frame)
        self.condition_number = float(torch.linalg.cond(frame))
        self.cosine = cosine
        self.coords_before: list[list[float]] = []
        self.coords_after: list[list[float]] = []
        self.treatment_norms: list[float] = []
        super().__init__(model, layer, position=position)

    def _edit_vectors(self, vectors: torch.Tensor, device: torch.device) -> torch.Tensor:
        frame = self.frame.to(device=device, dtype=torch.float32)
        pinv = self.pinv.to(device=device, dtype=torch.float32)
        coordinates = vectors @ pinv.T
        target = torch.zeros_like(coordinates)
        delta = (target - coordinates) @ frame.T * self.alpha
        edited = vectors + delta

        self.coords_before.append([float(value) for value in coordinates[0].tolist()])
        after = edited @ pinv.T
        self.coords_after.append([float(value) for value in after[0].tolist()])
        self.treatment_norms.extend(
            float(value) for value in torch.linalg.vector_norm(delta, dim=-1).tolist()
        )
        self._record(vectors, edited)
        return edited

    def diagnostics(self) -> dict[str, Any]:
        out = super().diagnostics()
        out.update(
            {
                "atom_ids": list(self.atom_ids),
                "alpha": self.alpha,
                "mode": self.mode,
                "cosine": self.cosine,
                "condition_number": self.condition_number,
                "coords_before": self.coords_before[-1] if self.coords_before else None,
                "coords_after": self.coords_after[-1] if self.coords_after else None,
                "treatment_norm": self.treatment_norms[-1] if self.treatment_norms else None,
            }
        )
        return out


class RandomHook(_BlockHook):
    """Seed-matched random 2-D frame control at the same layer and position."""

    kind = "random_direction"

    def __init__(
        self,
        model: Any,
        layer: int,
        treatment_norm: float | torch.Tensor,
        seed: int,
        position: int = -1,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an int")
        if isinstance(treatment_norm, bool):
            raise TypeError("treatment_norm must be a real number or tensor")
        if torch.is_tensor(treatment_norm):
            target = treatment_norm.detach().float().reshape(-1)
            if target.numel() != 1:
                raise ValueError("treatment_norm tensor must contain one element")
            norm_value = float(target[0])
        elif isinstance(treatment_norm, (int, float)):
            norm_value = float(treatment_norm)
        else:
            raise TypeError("treatment_norm must be a real number or tensor")
        if not math.isfinite(norm_value) or norm_value < 0:
            raise ValueError("treatment_norm must be finite and non-negative")

        d_model = resolve_d_model(model)
        generator = torch.Generator().manual_seed(seed)
        raw = torch.randn(d_model, 2, generator=generator, dtype=torch.float32)
        frame, triangular = torch.linalg.qr(raw, mode="reduced")
        signs = torch.sign(torch.diagonal(triangular))
        signs[signs == 0] = 1.0
        frame = frame * signs.unsqueeze(0)

        self.seed = seed
        self.treatment_norm = norm_value
        self.frame = frame
        self.treatment_norms: list[float] = []
        self.match_ratios: list[float] = []
        super().__init__(model, layer, position=position)

    def _edit_vectors(self, vectors: torch.Tensor, device: torch.device) -> torch.Tensor:
        frame = self.frame.to(device=device, dtype=torch.float32)
        coordinates = vectors @ frame
        delta = coordinates @ frame.T
        if self.treatment_norm == 0.0:
            self.treatment_norms.extend([0.0] * vectors.shape[0])
            self.match_ratios.extend([0.0] * vectors.shape[0])
            self._record(vectors, vectors)
            return vectors

        norms = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        if not bool(torch.isfinite(norms).all()) or bool((norms == 0).any()):
            raise HookError("random frame projection is degenerate for this residual")
        delta = delta / norms * self.treatment_norm
        realized = torch.linalg.vector_norm(delta, dim=-1)
        match = realized / self.treatment_norm
        if bool((match - 1.0).abs() > _NORM_RATIO_TOLERANCE + 1e-6):
            raise HookError(
                "random control norm ratio outside +/-10%: "
                f"{[float(value) for value in match.tolist()]}"
            )
        edited = vectors + delta

        self.treatment_norms.extend([self.treatment_norm] * vectors.shape[0])
        self.match_ratios.extend(float(value) for value in match.tolist())
        self._record(vectors, edited)
        return edited

    def diagnostics(self) -> dict[str, Any]:
        out = super().diagnostics()
        out.update(
            {
                "seed": self.seed,
                "treatment_norm": (
                    self.treatment_norms[-1] if self.treatment_norms else self.treatment_norm
                ),
                "match_ratio": self.match_ratios[-1] if self.match_ratios else None,
                "match_ratios": list(self.match_ratios),
                "frame_rank": int(self.frame.shape[1]),
            }
        )
        return out


def build_edit_hook(
    model: Any,
    adapter: QwenLensAdapter,
    maps: Mapping[int | str, torch.Tensor] | QwenLensAdapter,
    layer: int,
    atom_ids: Sequence[int],
    alpha: float = 1.0,
    mode: str = "zero",
    position: int = -1,
) -> EditHook:
    """Build and install a zero-clamp hook at ``layer`` / ``position``.

    ``position`` is the final prompt-colon index supplied by the runner; the
    default ``-1`` resolves to the last sequence position.  The returned handle
    edits only that position, exposes ``.remove()``, and is a context manager.
    """

    return EditHook(
        model=model,
        adapter=adapter,
        maps=maps,
        layer=layer,
        atom_ids=atom_ids,
        alpha=alpha,
        mode=mode,
        position=position,
    )


def build_random_hook(
    model: Any,
    layer: int,
    treatment_norm: float | torch.Tensor,
    seed: int,
    position: int = -1,
) -> RandomHook:
    """Build and install the norm-matched random-direction control.

    ``treatment_norm`` is generally ``treatment_delta_norm(...)`` for the clean
    J++ residual at the same final colon position.  The seeded random 2-D frame
    is fixed at build time; the realized edit norm is matched to
    ``treatment_norm`` within +/-10%.
    """

    return RandomHook(
        model=model,
        layer=layer,
        treatment_norm=treatment_norm,
        seed=seed,
        position=position,
    )
