"""Qwen 3.5 J / J++ lens loading and FP32 readout.

The module implements the readout contract in ``research/04c-runtime-tests.md``
and ``research/02b-editing-protocol.md``:

* lens maps are stored with string keys (``"0" ... "30"``) and are normalized
  to ``int`` keys at load time;
* the transport is ``h @ J[l].T`` in FP32;
* the final RMSNorm uses the Qwen 3.5 gain ``1 + weight`` and FP32 arithmetic;
* the tied LM head is evaluated in FP32 chunks with an online log-sum-exp, so
  the full 248k vocabulary is never materialized as one FP32 matrix.

No model generation is performed here; every method is a single full-pass
readout at one residual vector.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

__all__ = [
    "LensError",
    "DEFAULT_RMS_EPS",
    "load_maps",
    "QwenLensAdapter",
    "as_single_vector",
    "register_atom_source",
    "find_atom_source",
]

DEFAULT_RMS_EPS = 1e-6

# Adapters register the map object they were built from.  ``treatment_delta_norm``
# only receives ``maps`` (not the adapter), so this identity lookup lets it find
# the matching atom/head source without a second model forward.
_ATOM_SOURCES: list[tuple[object, Any]] = []


class LensError(ValueError):
    """Raised when a lens file or readout input violates the frozen schema."""


def register_atom_source(maps: object, adapter: Any) -> Any:
    """Associate ``maps`` with the adapter that can build unit atoms from it."""

    for index, (candidate, _) in enumerate(_ATOM_SOURCES):
        if candidate is maps:
            _ATOM_SOURCES[index] = (maps, adapter)
            return adapter
    _ATOM_SOURCES.append((maps, adapter))
    return adapter


def find_atom_source(maps: object) -> Any:
    """Return an object exposing ``unit_atoms(layer, token_ids)`` for ``maps``."""

    if isinstance(maps, QwenLensAdapter):
        return maps
    if hasattr(maps, "unit_atoms") and callable(maps.unit_atoms):
        return maps
    for candidate, adapter in _ATOM_SOURCES:
        if candidate is maps:
            return adapter
    return None


def _normalize_layer_key(key: object) -> int:
    if isinstance(key, bool):
        raise LensError(f"boolean lens key is not allowed: {key!r}")
    if isinstance(key, int):
        return key
    if isinstance(key, str) and key.isdigit():
        return int(key)
    raise LensError(f"non-numeric lens key: {key!r}")


def _normalize_int_list(values: Sequence[Any], field: str) -> list[int]:
    if isinstance(values, torch.Tensor):
        values = values.tolist()
    out: list[int] = []
    for value in values:
        out.append(_normalize_layer_key(value))
    if out != sorted(out):
        raise LensError(f"{field} is not sorted: {out}")
    return out


def load_maps(
    path: str | Path,
    expected_dtype: torch.dtype | None = torch.float16,
    *,
    expected_layers: Sequence[int] | None = None,
    expected_d_model: int | None = None,
    mmap: bool | None = None,
) -> dict[int, torch.Tensor]:
    """Load a Neuronpedia/bubskee lens file and validate its frozen schema.

    Accepts both the released checkpoint layout (top-level ``"J"`` mapping plus
    metadata) and a flat ``{layer: matrix}`` mapping.  String keys are normalized
    to ``int`` keys.  Layers must be contiguous, matrices square and equal-sized,
    of ``expected_dtype`` when given, and finite.
    """

    path = Path(path)
    if not path.is_file():
        raise LensError(f"lens file not found: {path}")
    if mmap is None:
        # mmap is valuable for the 400 MB released maps but causes Windows file
        # locking for tiny fixtures, so only enable it for large files.
        mmap = path.stat().st_size > 64 * 1024 * 1024

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    metadata: Mapping[str, Any] = {}
    if isinstance(checkpoint, Mapping) and "J" in checkpoint:
        raw = checkpoint["J"]
        metadata = checkpoint
    else:
        raw = checkpoint

    if not isinstance(raw, Mapping) or not raw:
        raise LensError("lens checkpoint does not contain a non-empty map mapping")

    maps: dict[int, torch.Tensor] = {}
    dtype: torch.dtype | None = None
    shape: torch.Size | None = None
    for key, value in raw.items():
        layer = _normalize_layer_key(key)
        if layer in maps:
            raise LensError(f"duplicate normalized lens key: {layer}")
        if not torch.is_tensor(value):
            raise LensError(f"lens map {layer} is not a tensor")
        if value.dim() != 2 or value.shape[0] != value.shape[1]:
            raise LensError(f"lens map {layer} has non-square shape {tuple(value.shape)}")
        if expected_dtype is not None and value.dtype != expected_dtype:
            raise LensError(
                f"lens map {layer} dtype {value.dtype} != expected {expected_dtype}"
            )
        if not bool(torch.isfinite(value.float()).all()):
            raise LensError(f"lens map {layer} contains non-finite values")
        if dtype is None:
            dtype = value.dtype
            shape = value.shape
        elif value.dtype != dtype:
            raise LensError(f"lens map {layer} dtype {value.dtype} != {dtype}")
        elif value.shape != shape:
            raise LensError(f"lens map {layer} shape {tuple(value.shape)} != {tuple(shape)}")
        maps[layer] = value

    layers = sorted(maps)
    if layers != list(range(layers[0], layers[-1] + 1)):
        raise LensError(f"lens layers are not contiguous: {layers}")
    if expected_layers is not None:
        wanted = list(expected_layers)
        if layers != wanted:
            raise LensError(f"lens layers {layers} != expected {wanted}")

    if "source_layers" in metadata:
        source_layers = _normalize_int_list(metadata["source_layers"], "source_layers")
        if source_layers != layers:
            raise LensError(f"metadata source_layers {source_layers} != maps {layers}")
    if expected_d_model is not None and shape is not None and shape[0] != expected_d_model:
        raise LensError(f"lens d_model {shape[0]} != expected {expected_d_model}")
    if "d_model" in metadata:
        declared = int(metadata["d_model"])
        if shape is not None and declared != shape[0]:
            raise LensError(f"metadata d_model {declared} != map dimension {shape[0]}")
        if expected_d_model is not None and declared != expected_d_model:
            raise LensError(f"metadata d_model {declared} != expected {expected_d_model}")
    return maps


def _resolve_module(model: Any, paths: Sequence[str]) -> torch.nn.Module | None:
    for path in paths:
        obj: Any = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, torch.nn.Module):
            return obj
    return None


def _resolve_tensor(model: Any, paths: Sequence[str]) -> torch.Tensor | None:
    for path in paths:
        obj: Any = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and torch.is_tensor(obj):
            return obj
    return None


def as_single_vector(residual: torch.Tensor | Any) -> torch.Tensor:
    """Return ``residual`` as a ``[1, d]`` float32 tensor.

    Only a single readout position is supported, matching the per-unit JSONL
    record.  A batch of more than one vector fails closed.
    """

    if not torch.is_tensor(residual):
        raise TypeError(f"residual must be a tensor, got {type(residual)!r}")
    if residual.dim() == 1:
        return residual.reshape(1, -1).float()
    if residual.dim() == 2 and residual.shape[0] == 1:
        return residual.float()
    raise ValueError(
        "residual must have shape [d] or [1, d] (one readout position), "
        f"got {tuple(residual.shape)}"
    )


class QwenLensAdapter:
    """Readout adapter for one J or J++ map over a Qwen 3.5 model.

    ``maps`` is the dict returned by :func:`load_maps`.  Maps may live on CPU
    (the production path); each readout moves only the requested map to the
    residual device and casts it to FP32.
    """

    head_mode = "chunked_fp32"

    def __init__(self, model: Any, maps: Mapping[int | str, torch.Tensor], head_chunk_rows: int = 32768):
        if not isinstance(head_chunk_rows, int) or isinstance(head_chunk_rows, bool):
            raise TypeError("head_chunk_rows must be an int")
        if head_chunk_rows <= 0:
            raise ValueError("head_chunk_rows must be positive")

        normalized: dict[int, torch.Tensor] = {}
        for key, value in maps.items():
            layer = _normalize_layer_key(key)
            if layer in normalized:
                raise LensError(f"duplicate normalized lens key: {layer}")
            if not torch.is_tensor(value) or value.dim() != 2 or value.shape[0] != value.shape[1]:
                raise LensError(f"lens map {layer} must be a square 2-D tensor")
            if not bool(torch.isfinite(value.float()).all()):
                raise LensError(f"lens map {layer} contains non-finite values")
            normalized[layer] = value
        if not normalized:
            raise LensError("maps must not be empty")
        layers = sorted(normalized)
        if layers != list(range(layers[0], layers[-1] + 1)):
            raise LensError(f"lens layers are not contiguous: {layers}")

        head = _resolve_module(model, ("lm_head", "model.lm_head", "language_model.lm_head", "model.language_model.lm_head"))
        if head is None or not torch.is_tensor(getattr(head, "weight", None)):
            raise LensError("could not resolve the LM head weight on the model")
        norm = _resolve_module(
            model,
            (
                "model.norm",
                "language_model.norm",
                "model.language_model.norm",
                "norm",
                "decoder.norm",
            ),
        )
        norm_gain = _resolve_tensor(model, ("model.norm.weight", "language_model.norm.weight", "model.language_model.norm.weight", "norm.weight"))
        if norm is None and norm_gain is None:
            raise LensError("could not resolve the final RMSNorm on the model")

        weight = head.weight.detach()
        if weight.dim() != 2:
            raise LensError("LM head weight must be 2-D")
        d_model = int(weight.shape[1])
        for layer, matrix in normalized.items():
            if matrix.shape != (d_model, d_model):
                raise LensError(
                    f"lens map {layer} shape {tuple(matrix.shape)} != "
                    f"({d_model}, {d_model}) from the LM head"
                )
        if norm_gain is None:
            gain = torch.ones(d_model, dtype=torch.float32)
        else:
            gain = 1.0 + norm_gain.detach().float().reshape(-1)
        if gain.numel() != d_model:
            raise LensError(f"final norm gain has {gain.numel()} elements, expected {d_model}")

        eps = None
        if norm is not None:
            eps = getattr(norm, "eps", None)
            if eps is None:
                eps = getattr(norm, "variance_epsilon", None)
        eps = float(eps) if eps is not None else DEFAULT_RMS_EPS
        if not math.isfinite(eps) or eps <= 0:
            raise LensError(f"invalid RMSNorm epsilon: {eps}")

        self.model = model
        self.maps = normalized
        self.head_chunk_rows = head_chunk_rows
        self.d_model = d_model
        self.vocab_size = int(weight.shape[0])
        self._weight = weight
        self._norm_gain = gain
        self.norm_eps = eps
        register_atom_source(maps, self)
        register_atom_source(normalized, self)

    # ------------------------------------------------------------------ maps
    @property
    def layers(self) -> list[int]:
        return sorted(self.maps)

    def _map_fp32(self, layer: int, device: torch.device | None = None) -> torch.Tensor:
        try:
            matrix = self.maps[layer]
        except KeyError as exc:
            raise LensError(f"layer {layer} is not present in the lens maps") from exc
        if device is None:
            device = matrix.device
        return matrix.to(device=device, dtype=torch.float32)

    # --------------------------------------------------------------- vectors
    def transport(self, residual: torch.Tensor, layer: int) -> torch.Tensor:
        """Return the FP32 transported residual ``h @ J[layer].T`` shaped ``[1, d]``."""

        vector = as_single_vector(residual)
        if vector.shape[1] != self.d_model:
            raise ValueError(f"residual width {vector.shape[1]} != d_model {self.d_model}")
        matrix = self._map_fp32(layer, device=vector.device)
        return vector @ matrix.T

    def unit_atom(self, token_id: int, layer: int, device: torch.device | None = None) -> torch.Tensor:
        """Gain-included unit readout direction ``J^T (g * u_t) / ||...||``."""

        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"token id must be an int, got {type(token_id)!r}")
        if not 0 <= token_id < self.vocab_size:
            raise ValueError(f"token id {token_id} outside vocabulary [0, {self.vocab_size})")
        if device is None:
            device = self.maps[layer].device
        matrix = self._map_fp32(layer, device=device)
        row = self._weight[token_id].to(device=device, dtype=torch.float32)
        gain = self._norm_gain.to(device=device, dtype=torch.float32)
        vector = matrix.T @ (gain * row)
        norm = torch.linalg.vector_norm(vector)
        if not bool(torch.isfinite(vector).all()) or float(norm) == 0.0:
            raise LensError(f"atom for token {token_id} at layer {layer} is degenerate")
        return vector / norm

    def official_unit_atoms(self, layer: int, token_ids: Sequence[int], device: torch.device | None = None) -> torch.Tensor:
        """Return official no-gain C1 atoms ``J^T u_t`` as an FP32 ``[d, K]`` frame."""

        ids = list(token_ids)
        if not ids:
            raise ValueError("token_ids must not be empty")
        if device is None:
            device = self.maps[layer].device
        matrix = self._map_fp32(layer, device=device)
        atoms = []
        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(f"token id must be an int, got {type(token_id)!r}")
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(
                    f"token id {token_id} outside vocabulary [0, {self.vocab_size})"
                )
            row = self._weight[token_id].to(device=device, dtype=torch.float32)
            vector = matrix.T @ row
            norm = torch.linalg.vector_norm(vector)
            if not bool(torch.isfinite(vector).all()) or float(norm) == 0.0:
                raise LensError(f"atom for token {token_id} at layer {layer} is degenerate")
            atoms.append(vector / norm)
        return torch.stack(atoms, dim=1)

    def unit_atoms(self, layer: int, token_ids: Sequence[int], device: torch.device | None = None) -> torch.Tensor:
        """Return gain-aware atoms for diagnostics; C1 editing uses official_unit_atoms."""

        ids = list(token_ids)
        if not ids:
            raise ValueError("token_ids must not be empty")
        if device is None:
            device = self.maps[layer].device
        matrix = self._map_fp32(layer, device=device)
        gain = self._norm_gain.to(device=device, dtype=torch.float32)
        atoms = []
        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(f"token id must be an int, got {type(token_id)!r}")
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"token id {token_id} outside vocabulary [0, {self.vocab_size})")
            row = self._weight[token_id].to(device=device, dtype=torch.float32)
            vector = matrix.T @ (gain * row)
            norm = torch.linalg.vector_norm(vector)
            if not bool(torch.isfinite(vector).all()) or float(norm) == 0.0:
                raise LensError(f"atom for token {token_id} at layer {layer} is degenerate")
            atoms.append(vector / norm)
        return torch.stack(atoms, dim=1)

    # --------------------------------------------------------------- readout
    @torch.no_grad()
    def readout(
        self,
        residual: torch.Tensor,
        layer: int,
        candidate_ids: Mapping[str, int],
        rank_token_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """FP32 lens readout at one residual position.

        Returns candidate logits / log-probabilities / probabilities / ranks,
        the global top-10 token IDs, the full-vocabulary log-partition ``logZ``,
        and the head mode.  Candidate logits are gathered by global token ID,
        including IDs that straddle chunk boundaries.
        """

        if not isinstance(candidate_ids, Mapping) or not candidate_ids:
            raise ValueError("candidate_ids must be a non-empty mapping")
        candidates: dict[str, int] = {}
        for name, token_id in candidate_ids.items():
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(f"candidate {name!r} id must be an int")
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(
                    f"candidate {name!r} id {token_id} outside vocabulary "
                    f"[0, {self.vocab_size})"
                )
            candidates[str(name)] = token_id
        rank_ids = list(rank_token_ids or [])
        for token_id in rank_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(f"rank token id must be an int, got {type(token_id)!r}")
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"rank token id {token_id} outside vocabulary [0, {self.vocab_size})")

        vector = as_single_vector(residual)
        if vector.shape[1] != self.d_model:
            raise ValueError(f"residual width {vector.shape[1]} != d_model {self.d_model}")

        matrix = self._map_fp32(layer, device=vector.device)
        transported = vector @ matrix.T
        transported = transported * torch.rsqrt(
            transported.square().mean(dim=-1, keepdim=True) + self.norm_eps
        )
        gain = self._norm_gain.to(device=vector.device, dtype=torch.float32)
        transported = transported * gain

        names = list(candidates)
        ids = [candidates[name] for name in names]
        id_tensor = torch.tensor(ids, dtype=torch.long, device=vector.device)
        head_rows = self._weight.index_select(0, id_tensor.to(self._weight.device))
        candidate_values = transported @ head_rows.to(vector.device, torch.float32).T
        if rank_ids:
            rank_id_tensor = torch.tensor(rank_ids, dtype=torch.long, device=self._weight.device)
            rank_head_rows = self._weight.index_select(0, rank_id_tensor)
            rank_values = transported @ rank_head_rows.to(vector.device, torch.float32).T
        else:
            rank_values = torch.empty((transported.shape[0], 0), dtype=torch.float32, device=vector.device)
        if not bool(torch.isfinite(candidate_values).all()):
            raise LensError("non-finite candidate logits in lens readout")

        chunk_rows = self.head_chunk_rows
        vocab_size = self.vocab_size
        rows = transported.shape[0]
        device = transported.device

        running_max = torch.full((rows,), -torch.inf, dtype=torch.float32, device=device)
        running_sum = torch.zeros((rows,), dtype=torch.float32, device=device)
        counts = torch.zeros((rows, len(ids)), dtype=torch.long, device=device)
        rank_counts = torch.zeros((rows, len(rank_ids)), dtype=torch.long, device=device)
        top_values = torch.empty((rows, 0), dtype=torch.float32, device=device)
        top_ids = torch.empty((rows, 0), dtype=torch.long, device=device)
        top_k = min(10, vocab_size)

        for start in range(0, vocab_size, chunk_rows):
            end = min(start + chunk_rows, vocab_size)
            chunk_weight = self._weight[start:end].to(device=device, dtype=torch.float32)
            chunk = transported @ chunk_weight.T

            counts += (chunk.unsqueeze(-1) > candidate_values.unsqueeze(1)).sum(dim=1)
            for rank_index in range(len(rank_ids)):
                rank_counts[:, rank_index] += (chunk > rank_values[:, rank_index:rank_index + 1]).sum(dim=-1)

            new_max = torch.maximum(running_max, chunk.max(dim=-1).values)
            shifted = torch.exp(running_max - new_max)
            running_sum = running_sum * shifted + torch.exp(chunk - new_max[:, None]).sum(dim=-1)
            running_max = new_max

            chunk_k = min(top_k, chunk.shape[1])
            values, indices = torch.topk(chunk, k=chunk_k, dim=1)
            indices = indices + start
            top_values = torch.cat((top_values, values), dim=1)
            top_ids = torch.cat((top_ids, indices), dim=1)
            keep = min(top_k, top_values.shape[1])
            top_values, order = torch.topk(top_values, k=keep, dim=1)
            top_ids = top_ids.gather(1, order)

        log_z = running_max + torch.log(running_sum)
        if not bool(torch.isfinite(log_z).all()):
            raise LensError("non-finite log-partition in lens readout")
        candidate_logp = candidate_values - log_z[:, None]
        candidate_probs = torch.exp(candidate_logp)
        if not bool(torch.isfinite(candidate_logp).all()):
            raise LensError("non-finite candidate log-probabilities in lens readout")

        candidate_ranks = counts + 1
        return {
            "layer": int(layer),
            "candidate_logits": {name: float(candidate_values[0, i]) for i, name in enumerate(names)},
            "candidate_logp": {name: float(candidate_logp[0, i]) for i, name in enumerate(names)},
            "candidate_probs": {name: float(candidate_probs[0, i]) for i, name in enumerate(names)},
            "candidate_ranks": {name: int(candidate_ranks[0, i]) for i, name in enumerate(names)},
            "token_ranks": {str(token_id): int(rank_counts[0, index] + 1) for index, token_id in enumerate(rank_ids)},
            "top10_ids": [int(token) for token in top_ids[0].tolist()],
            "top10_logits": [float(value) for value in top_values[0].tolist()],
            "logZ": float(log_z[0]),
            "head_mode": self.head_mode,
            "vocab_size": vocab_size,
        }
