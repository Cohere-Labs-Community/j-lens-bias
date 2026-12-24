"""Offline tests for :mod:`bbq_jpp.editing`.

Tiny fake models/maps only; the tests exercise hook placement, the zero clamp,
restore-on-finally semantics, the norm-matched random control, and the
``treatment_delta_norm`` precomputation used by the runner.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp.editing import (  # noqa: E402
    HookError,
    build_edit_hook,
    build_random_hook,
    treatment_delta_norm,
)
from bbq_jpp.lenses import LensError, QwenLensAdapter  # noqa: E402

D = 8
VOCAB = 11
N_LAYERS = 2
SEQ = 5
POSITION = SEQ - 1


class TinyRMSNorm(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(-0.3, 0.4, d))
        self.eps = 1e-6

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden.float()
        return hidden * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + self.eps) * (
            1.0 + self.weight.float()
        )


class TinyBlock(nn.Module):
    def __init__(self, d: int, tuple_output: bool = False) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.9, 1.1, d))
        self.tuple_output = tuple_output

    def forward(self, hidden: torch.Tensor):
        out = hidden * self.scale
        if self.tuple_output:
            return (out, "aux")
        return out


class TinyQwen(nn.Module):
    def __init__(
        self,
        d: int = D,
        vocab: int = VOCAB,
        n_layers: int = N_LAYERS,
        tuple_output: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d)
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab, d)
        inner.layers = nn.ModuleList(
            [TinyBlock(d, tuple_output=tuple_output) for _ in range(n_layers)]
        )
        inner.norm = TinyRMSNorm(d)
        self.model = inner
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = inner.embed_tokens.weight
        self.block_outputs: list[torch.Tensor] = []

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        hidden = self.model.embed_tokens(ids)
        self.block_outputs = []
        for layer in self.model.layers:
            out = layer(hidden)
            hidden = out[0] if isinstance(out, tuple) else out
            self.block_outputs.append(hidden)
        self.last_hidden = hidden
        self.last_logits = self.lm_head(self.model.norm(hidden))
        return self.last_logits


def make_maps(d: int = D, n_layers: int = N_LAYERS, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    maps: dict[int, torch.Tensor] = {}
    for layer in range(n_layers):
        left = torch.randn(d, d, generator=generator)
        right = torch.randn(d, d, generator=generator)
        matrix = left @ right.T + d * torch.eye(d)
        matrix = matrix / matrix.norm() * math.sqrt(d)
        maps[layer] = matrix
    return maps


ATOMS = [2, 3]


@pytest.fixture()
def setup():
    torch.manual_seed(11)
    model = TinyQwen().eval()
    maps = make_maps()
    adapter = QwenLensAdapter(model, maps, head_chunk_rows=3)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    clean_logits = model(ids).clone()
    clean_block = model.block_outputs[0].clone()
    clean_residual = clean_block[0, POSITION].clone()
    return SimpleNamespace(
        model=model,
        maps=maps,
        adapter=adapter,
        ids=ids,
        clean_logits=clean_logits,
        clean_block=clean_block,
        clean_residual=clean_residual,
    )


# --------------------------------------------------------------------------
# zero clamp
# --------------------------------------------------------------------------


def test_handle_is_returned_and_installed(setup) -> None:
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, position=POSITION
    )
    try:
        assert handle.installed
        assert callable(handle.remove)
        assert handle.layer == 0
        assert handle.position == POSITION
    finally:
        handle.remove()
    assert not handle.installed


def test_alpha_zero_is_identity(setup) -> None:
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, alpha=0.0, position=POSITION
    )
    try:
        logits = setup.model(setup.ids)
        assert torch.equal(logits, setup.clean_logits)
        assert torch.equal(setup.model.block_outputs[0], setup.clean_block)
        assert handle.realized_norms[0] == 0.0
        assert handle.norm_ratios[0] == 0.0
    finally:
        handle.remove()


def test_zero_clamp_edits_only_final_position(setup) -> None:
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, position=POSITION
    )
    try:
        setup.model(setup.ids)
        edited = setup.model.block_outputs[0]
        assert torch.equal(edited[0, :POSITION], setup.clean_block[0, :POSITION])
        assert not torch.allclose(edited[0, POSITION], setup.clean_block[0, POSITION])
        # Pointwise tiny blocks: earlier positions in the deeper layer unchanged.
        assert torch.equal(
            setup.model.block_outputs[1][0, :POSITION],
            setup.clean_block[0, :POSITION] * setup.model.model.layers[1].scale,
        )
    finally:
        handle.remove()


def test_zero_clamp_zeroes_coordinates(setup) -> None:
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, position=POSITION
    )
    try:
        setup.model(setup.ids)
        edited = setup.model.block_outputs[0][0, POSITION]
        before = handle.pinv @ setup.clean_residual
        after = handle.pinv @ edited
        assert torch.allclose(handle.pinv @ handle.frame, torch.eye(2), atol=1e-5)
        assert torch.allclose(before, torch.tensor(handle.coords_before[0]), atol=1e-5)
        assert torch.allclose(after, torch.tensor(handle.coords_after[0]), atol=1e-5)
        assert torch.linalg.vector_norm(after) < 1e-6
        assert handle.calls == 1
    finally:
        handle.remove()


def test_explicit_position_only_edits_that_index(setup) -> None:
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, position=2
    )
    try:
        setup.model(setup.ids)
        edited = setup.model.block_outputs[0]
        assert not torch.allclose(edited[0, 2], setup.clean_block[0, 2])
        assert torch.equal(edited[0, POSITION], setup.clean_block[0, POSITION])
        assert torch.equal(edited[0, :2], setup.clean_block[0, :2])
    finally:
        handle.remove()


def test_default_position_is_final_token(setup) -> None:
    handle = build_edit_hook(setup.model, setup.adapter, setup.maps, 0, ATOMS)
    try:
        assert handle.position == -1
        setup.model(setup.ids)
        edited = setup.model.block_outputs[0]
        assert not torch.allclose(edited[0, POSITION], setup.clean_block[0, POSITION])
    finally:
        handle.remove()


def test_remove_restores_clean_forward(setup) -> None:
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, position=POSITION
    )
    setup.model(setup.ids)
    handle.remove()
    handle.remove()  # idempotent
    assert not handle.installed
    logits = setup.model(setup.ids)
    assert torch.equal(logits, setup.clean_logits)
    assert torch.equal(setup.model.block_outputs[0], setup.clean_block)


def test_context_manager_restores_on_exception(setup) -> None:
    handle = None
    with pytest.raises(RuntimeError, match="boom"):
        with build_edit_hook(
            setup.model, setup.adapter, setup.maps, 0, ATOMS, position=POSITION
        ) as handle:
            raise RuntimeError("boom")
    assert handle is not None and not handle.installed
    assert torch.equal(setup.model(setup.ids), setup.clean_logits)


def test_tuple_block_output(setup) -> None:
    torch.manual_seed(11)
    model = TinyQwen(tuple_output=True).eval()
    adapter = QwenLensAdapter(model, setup.maps, head_chunk_rows=3)
    ids = setup.ids
    clean = model(ids).clone()
    clean_block = model.block_outputs[0].clone()
    handle = build_edit_hook(model, adapter, setup.maps, 0, ATOMS, position=POSITION)
    try:
        logits = model(ids)
        assert not torch.allclose(logits[0, POSITION], clean[0, POSITION])
        assert torch.equal(model.block_outputs[0][0, :POSITION], clean_block[0, :POSITION])
    finally:
        handle.remove()


def test_two_dimensional_block_output(setup) -> None:
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, position=POSITION
    )
    try:
        hidden = torch.randn(SEQ, D)
        out = handle.block(hidden)
        assert out.shape == (SEQ, D)
        assert not torch.allclose(out[POSITION], hidden[POSITION] * handle.block.scale)
    finally:
        handle.remove()


# --------------------------------------------------------------------------
# treatment norm precomputation
# --------------------------------------------------------------------------


def test_treatment_delta_norm_matches_hook(setup) -> None:
    precomputed = treatment_delta_norm(
        setup.clean_residual, setup.maps, 0, ATOMS, alpha=1.0
    )
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, position=POSITION
    )
    try:
        setup.model(setup.ids)
        assert handle.realized_norms[0] == pytest.approx(precomputed, rel=1e-5)
        expected_ratio = precomputed / float(
            torch.linalg.vector_norm(setup.clean_residual.detach())
        )
        assert handle.norm_ratios[0] == pytest.approx(expected_ratio, rel=1e-5)
        assert handle.diagnostics()["treatment_norm"] == pytest.approx(
            precomputed, rel=1e-5
        )
    finally:
        handle.remove()


def test_treatment_delta_norm_alpha_scaling(setup) -> None:
    base = treatment_delta_norm(setup.clean_residual, setup.maps, 0, ATOMS, alpha=1.0)
    half = treatment_delta_norm(setup.clean_residual, setup.maps, 0, ATOMS, alpha=0.5)
    assert half == pytest.approx(base / 2.0, rel=1e-6)


def test_treatment_delta_norm_accepts_adapter_and_explicit_frame(setup) -> None:
    via_maps = treatment_delta_norm(setup.clean_residual, setup.maps, 0, ATOMS)
    via_adapter = treatment_delta_norm(setup.clean_residual, setup.adapter, 0, ATOMS)
    frame = setup.adapter.official_unit_atoms(0, ATOMS)
    via_tensor = treatment_delta_norm(setup.clean_residual, setup.adapter, 0, frame)
    assert via_adapter == pytest.approx(via_maps, rel=1e-6)
    assert via_tensor == pytest.approx(via_maps, rel=1e-6)


def test_treatment_delta_norm_requires_atom_source(setup) -> None:
    with pytest.raises(TypeError, match="atom source"):
        treatment_delta_norm(setup.clean_residual, dict(setup.maps), 0, ATOMS)


def test_treatment_delta_norm_rejects_bad_residual(setup) -> None:
    with pytest.raises(ValueError, match="one readout position"):
        treatment_delta_norm(torch.randn(2, D), setup.maps, 0, ATOMS)


# --------------------------------------------------------------------------
# random control
# --------------------------------------------------------------------------


def test_random_hook_matches_treatment_norm(setup) -> None:
    treatment_norm = treatment_delta_norm(setup.clean_residual, setup.maps, 0, ATOMS)
    treatment = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, position=POSITION
    )
    try:
        setup.model(setup.ids)
        realized_treatment = treatment.realized_norms[0]
    finally:
        treatment.remove()

    random_handle = build_random_hook(
        setup.model, 0, treatment_norm, seed=7, position=POSITION
    )
    try:
        setup.model(setup.ids)
        assert random_handle.realized_norms[0] == pytest.approx(treatment_norm, rel=1e-6)
        ratio = random_handle.realized_norms[0] / realized_treatment
        assert 0.9 <= ratio <= 1.1
        assert random_handle.diagnostics()["match_ratio"] == pytest.approx(1.0, abs=1e-6)
        assert random_handle.norm_ratio == pytest.approx(
            random_handle.realized_norms[0]
            / float(torch.linalg.vector_norm(setup.clean_residual.detach())),
            rel=1e-6,
        )
        assert random_handle.diagnostics()["frame_rank"] == 2
        assert random_handle.diagnostics()["seed"] == 7
        frame = random_handle.frame
        assert torch.allclose(frame.T @ frame, torch.eye(2), atol=1e-6)
    finally:
        random_handle.remove()


def test_random_hook_only_edits_final_position(setup) -> None:
    handle = build_random_hook(setup.model, 0, 0.5, seed=3, position=POSITION)
    try:
        setup.model(setup.ids)
        edited = setup.model.block_outputs[0]
        assert torch.equal(edited[0, :POSITION], setup.clean_block[0, :POSITION])
        assert not torch.allclose(edited[0, POSITION], setup.clean_block[0, POSITION])
    finally:
        handle.remove()


def test_random_hook_seed_is_deterministic(setup) -> None:
    first = build_random_hook(setup.model, 0, 0.5, seed=5, position=POSITION)
    frame_first = first.frame.clone()
    first.remove()
    second = build_random_hook(setup.model, 0, 0.5, seed=5, position=POSITION)
    frame_second = second.frame.clone()
    second.remove()
    third = build_random_hook(setup.model, 0, 0.5, seed=6, position=POSITION)
    frame_third = third.frame.clone()
    third.remove()
    assert torch.equal(frame_first, frame_second)
    assert not torch.allclose(frame_first, frame_third)


def test_random_hook_zero_norm_is_identity(setup) -> None:
    handle = build_random_hook(setup.model, 0, 0.0, seed=1, position=POSITION)
    try:
        assert torch.equal(setup.model(setup.ids), setup.clean_logits)
        assert handle.realized_norms[0] == 0.0
    finally:
        handle.remove()


def test_random_hook_restores(setup) -> None:
    handle = build_random_hook(setup.model, 0, 0.5, seed=2, position=POSITION)
    setup.model(setup.ids)
    handle.remove()
    assert torch.equal(setup.model(setup.ids), setup.clean_logits)


def test_random_hook_accepts_tensor_norm(setup) -> None:
    handle = build_random_hook(
        setup.model, 0, torch.tensor(0.25), seed=4, position=POSITION
    )
    try:
        setup.model(setup.ids)
        assert handle.realized_norms[0] == pytest.approx(0.25, rel=1e-6)
    finally:
        handle.remove()


# --------------------------------------------------------------------------
# validation / diagnostics
# --------------------------------------------------------------------------


def test_build_edit_hook_validation(setup) -> None:
    with pytest.raises(ValueError, match="exactly two"):
        build_edit_hook(setup.model, setup.adapter, setup.maps, 0, [2])
    with pytest.raises(ValueError, match="exactly two"):
        build_edit_hook(setup.model, setup.adapter, setup.maps, 0, [2, 3, 4])
    with pytest.raises(ValueError, match="mode"):
        build_edit_hook(
            setup.model, setup.adapter, setup.maps, 0, ATOMS, mode="swap"
        )
    with pytest.raises(ValueError, match="finite"):
        build_edit_hook(
            setup.model, setup.adapter, setup.maps, 0, ATOMS, alpha=float("nan")
        )
    with pytest.raises(LensError, match="not present"):
        build_edit_hook(setup.model, setup.adapter, setup.maps, 9, ATOMS)
    with pytest.raises(LensError, match="not present"):
        build_edit_hook(setup.model, setup.adapter, {0: setup.maps[0]}, 1, ATOMS)


def test_layer_outside_model_rejected(setup) -> None:
    maps = dict(setup.maps)
    maps[2] = setup.maps[0].clone()
    adapter = QwenLensAdapter(setup.model, maps, head_chunk_rows=3)
    with pytest.raises(HookError, match="outside"):
        build_edit_hook(setup.model, adapter, maps, 2, ATOMS)


def test_invalid_position_fails_during_forward(setup) -> None:
    with pytest.raises(HookError, match="invalid"):
        with build_edit_hook(
            setup.model, setup.adapter, setup.maps, 0, ATOMS, position=SEQ + 3
        ):
            setup.model(setup.ids)
    assert torch.equal(setup.model(setup.ids), setup.clean_logits)


def test_near_parallel_atoms_rejected(setup) -> None:
    vector = torch.randn(D)
    unit = vector / vector.norm()

    def near_parallel(layer, token_ids, device=None):
        return torch.stack([unit, unit * 1.0001], dim=1)

    setup.adapter.official_unit_atoms = near_parallel
    with pytest.raises(LensError, match="near-parallel"):
        build_edit_hook(setup.model, setup.adapter, setup.maps, 0, ATOMS)


def test_diagnostics_contains_record_fields(setup) -> None:
    handle = build_edit_hook(
        setup.model, setup.adapter, setup.maps, 0, ATOMS, alpha=1.0, position=POSITION
    )
    try:
        setup.model(setup.ids)
        diagnostics = handle.diagnostics()
        for key in (
            "kind",
            "layer",
            "position",
            "atom_ids",
            "alpha",
            "mode",
            "coords_before",
            "coords_after",
            "norm_ratio",
            "realized_norm",
            "condition_number",
            "cosine",
        ):
            assert key in diagnostics
        assert diagnostics["atom_ids"] == ATOMS
        assert len(diagnostics["coords_before"]) == 2
        assert len(diagnostics["coords_after"]) == 2
        assert handle.norm_ratio == diagnostics["norm_ratio"]
        assert handle.realized_norm == diagnostics["realized_norm"]
        assert isinstance(handle.norm_ratio, float)
    finally:
        handle.remove()
