"""Offline tests for :mod:`bbq_jpp.lenses`.

Every fixture is a tiny in-memory fake model/map; no download or real
checkpoint is touched.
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

from bbq_jpp.lenses import (  # noqa: E402
    LensError,
    QwenLensAdapter,
    as_single_vector,
    load_maps,
)

D = 8
VOCAB = 13
LAYERS = 2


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
    def __init__(self, d: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.9, 1.1, d))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * self.scale


class TinyQwen(nn.Module):
    def __init__(self, d: int = D, vocab: int = VOCAB, n_layers: int = LAYERS) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d)
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab, d)
        inner.layers = nn.ModuleList([TinyBlock(d) for _ in range(n_layers)])
        inner.norm = TinyRMSNorm(d)
        self.model = inner
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = inner.embed_tokens.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        hidden = self.model.embed_tokens(ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        self.last_hidden = hidden
        self.last_logits = self.lm_head(self.model.norm(hidden))
        return self.last_logits


def make_maps(d: int = D, n_layers: int = LAYERS, seed: int = 0, dtype: torch.dtype = torch.float32):
    generator = torch.Generator().manual_seed(seed)
    maps: dict[int, torch.Tensor] = {}
    for layer in range(n_layers):
        left = torch.randn(d, d, generator=generator)
        right = torch.randn(d, d, generator=generator)
        matrix = left @ right.T + d * torch.eye(d)
        matrix = matrix / matrix.norm() * math.sqrt(d)
        maps[layer] = matrix.to(dtype)
    return maps


@pytest.fixture()
def model() -> TinyQwen:
    torch.manual_seed(7)
    return TinyQwen().eval()


@pytest.fixture()
def maps() -> dict[int, torch.Tensor]:
    return make_maps()


@pytest.fixture()
def adapter(model: TinyQwen, maps: dict[int, torch.Tensor]) -> QwenLensAdapter:
    return QwenLensAdapter(model, maps, head_chunk_rows=3)


def reference_readout(model: TinyQwen, maps, residual: torch.Tensor, layer: int):
    matrix = maps[layer].float()
    vector = residual.reshape(1, -1).float()
    transported = vector @ matrix.T
    gain = 1.0 + model.model.norm.weight.detach().float()
    eps = float(model.model.norm.eps)
    transported = transported * torch.rsqrt(
        transported.square().mean(dim=-1, keepdim=True) + eps
    )
    transported = transported * gain
    head = model.lm_head.weight.detach().float()
    logits = (transported @ head.T)[0]
    log_z = torch.logsumexp(logits, dim=-1)
    return logits, log_z


def _save_lens(tmp_path: Path, raw, name: str = "lens.pt", **metadata) -> Path:
    path = tmp_path / name
    torch.save({"J": raw, **metadata}, path)
    return path


# --------------------------------------------------------------------------
# load_maps
# --------------------------------------------------------------------------


def test_load_maps_normalizes_string_keys(tmp_path: Path) -> None:
    raw = {str(layer): matrix.half() for layer, matrix in make_maps().items()}
    path = _save_lens(
        tmp_path,
        raw,
        source_layers=[0, 1],
        d_model=D,
        n_prompts=417,
    )
    loaded = load_maps(path)
    assert list(loaded) == [0, 1]
    assert all(isinstance(key, int) for key in loaded)
    assert loaded[0].dtype == torch.float16
    assert torch.equal(loaded[0], raw["0"])
    assert loaded[1].shape == (D, D)


def test_load_maps_accepts_flat_mapping(tmp_path: Path) -> None:
    maps = make_maps()
    raw = {0: maps[0].half(), 1: maps[1].half()}
    path = tmp_path / "flat.pt"
    torch.save(raw, path)
    loaded = load_maps(path)
    assert sorted(loaded) == [0, 1]


def test_load_maps_rejects_wrong_dtype(tmp_path: Path) -> None:
    raw = {str(layer): matrix for layer, matrix in make_maps().items()}
    path = _save_lens(tmp_path, raw)
    with pytest.raises(LensError, match="dtype"):
        load_maps(path, expected_dtype=torch.float16)


def _bad_duplicate():
    tensor = torch.eye(D).half()
    return {"0": tensor, 0: tensor}


@pytest.mark.parametrize(
    ("raw", "metadata", "match"),
    [
        ({"x": torch.eye(D).half()}, {}, "non-numeric"),
        ({"-1": torch.eye(D).half()}, {}, "non-numeric"),
        (_bad_duplicate(), {}, "duplicate"),
        ({"0": torch.zeros(D, D + 1).half()}, {}, "non-square"),
        ({"0": torch.full((D, D), float("inf")).half()}, {}, "non-finite"),
        ({"0": torch.eye(D).half(), "2": torch.eye(D).half()}, {}, "contiguous"),
        ({"0": torch.eye(D).half()}, {"source_layers": [0, 1]}, "source_layers"),
        ({"0": torch.eye(D).half()}, {"d_model": D + 1}, "d_model"),
    ],
)
def test_load_maps_rejects_invalid_schema(tmp_path: Path, raw, metadata, match: str) -> None:
    path = _save_lens(tmp_path, raw, **metadata)
    with pytest.raises(LensError, match=match):
        load_maps(path)


def test_load_maps_expected_layers_and_d_model(tmp_path: Path) -> None:
    raw = {str(layer): matrix.half() for layer, matrix in make_maps().items()}
    path = _save_lens(tmp_path, raw)
    load_maps(path, expected_layers=[0, 1], expected_d_model=D)
    with pytest.raises(LensError, match="expected"):
        load_maps(path, expected_layers=[0])
    with pytest.raises(LensError, match="expected"):
        load_maps(path, expected_d_model=D + 1)


def test_load_maps_missing_file(tmp_path: Path) -> None:
    with pytest.raises(LensError, match="not found"):
        load_maps(tmp_path / "absent.pt")


# --------------------------------------------------------------------------
# adapter geometry / validation
# --------------------------------------------------------------------------


def test_adapter_geometry(adapter: QwenLensAdapter) -> None:
    assert adapter.d_model == D
    assert adapter.vocab_size == VOCAB
    assert adapter.layers == [0, 1]
    assert adapter.head_mode == "chunked_fp32"
    assert adapter.norm_eps == pytest.approx(1e-6)


def test_adapter_rejects_chunk_rows(model: TinyQwen, maps) -> None:
    with pytest.raises(ValueError):
        QwenLensAdapter(model, maps, head_chunk_rows=0)
    with pytest.raises(TypeError):
        QwenLensAdapter(model, maps, head_chunk_rows=True)


def test_adapter_rejects_map_shape_mismatch(model: TinyQwen) -> None:
    with pytest.raises(LensError, match="shape"):
        QwenLensAdapter(model, {0: torch.eye(D + 2)}, head_chunk_rows=3)


def test_adapter_rejects_non_square_maps(model: TinyQwen) -> None:
    with pytest.raises(LensError, match="square"):
        QwenLensAdapter(model, {0: torch.zeros(D, D + 1)}, head_chunk_rows=3)


def test_as_single_vector_shapes() -> None:
    assert as_single_vector(torch.zeros(D)).shape == (1, D)
    assert as_single_vector(torch.zeros(1, D)).shape == (1, D)
    with pytest.raises(ValueError):
        as_single_vector(torch.zeros(2, D))
    with pytest.raises(TypeError):
        as_single_vector([0.0] * D)


# --------------------------------------------------------------------------
# transport and atoms
# --------------------------------------------------------------------------


def test_transport_orientation(adapter, maps, model) -> None:
    residual = torch.randn(D)
    transported = adapter.transport(residual, 0)
    expected = residual @ maps[0].float().T
    assert torch.allclose(transported[0], expected, atol=1e-6)
    wrong = residual @ maps[0].float()
    assert not torch.allclose(transported[0], wrong, atol=1e-4)


def test_unit_atom_includes_gain(adapter, maps, model) -> None:
    token_id = 5
    atom = adapter.unit_atom(token_id, 0)
    gain = 1.0 + model.model.norm.weight.detach().float()
    row = model.lm_head.weight.detach().float()[token_id]
    expected = maps[0].float().T @ (gain * row)
    expected = expected / expected.norm()
    assert torch.allclose(atom, expected, atol=1e-6)
    no_gain = maps[0].float().T @ row
    no_gain = no_gain / no_gain.norm()
    assert not torch.allclose(atom, no_gain, atol=1e-4)


def test_readout_reports_exact_token_id_ranks(adapter, model, maps) -> None:
    residual = torch.randn(D)
    result = adapter.readout(residual, 0, {"A": 2}, rank_token_ids=[2, 3])
    logits, _ = reference_readout(model, maps, residual, 0)
    for token_id in (2, 3):
        expected = int((logits > logits[token_id]).sum()) + 1
        assert result["token_ranks"][str(token_id)] == expected


def test_official_unit_atoms_omit_gain(adapter, maps, model) -> None:
    atoms = adapter.official_unit_atoms(0, [2, 3])
    for column, token_id in enumerate((2, 3)):
        row = model.lm_head.weight[token_id].detach().float()
        expected = maps[0].float().T @ row
        expected = expected / expected.norm()
        assert torch.allclose(atoms[:, column], expected, atol=1e-6)


def test_unit_atom_rejects_unknown_token(adapter) -> None:
    with pytest.raises(ValueError, match="outside vocabulary"):
        adapter.unit_atom(VOCAB, 0)
    with pytest.raises(TypeError):
        adapter.unit_atom(True, 0)


# --------------------------------------------------------------------------
# readout
# --------------------------------------------------------------------------


def test_readout_matches_reference(adapter, maps, model) -> None:
    residual = torch.randn(D)
    candidates = {"A": 2, "B": 6, "C": 12}
    result = adapter.readout(residual, 1, candidates)
    logits, log_z = reference_readout(model, maps, residual, 1)

    assert result["layer"] == 1
    assert result["head_mode"] == "chunked_fp32"
    assert result["vocab_size"] == VOCAB
    assert result["logZ"] == pytest.approx(float(log_z), abs=1e-5)
    for name, token_id in candidates.items():
        assert result["candidate_logits"][name] == pytest.approx(float(logits[token_id]), abs=2e-5)
        expected_logp = float(logits[token_id] - log_z)
        assert result["candidate_logp"][name] == pytest.approx(expected_logp, abs=2e-5)
        assert result["candidate_probs"][name] == pytest.approx(math.exp(expected_logp), abs=1e-6)
        expected_rank = int((logits > logits[token_id]).sum().item()) + 1
        assert result["candidate_ranks"][name] == expected_rank
    assert len(result["top10_ids"]) == 10
    assert len(set(result["top10_ids"])) == 10
    assert result["top10_ids"][0] == int(torch.argmax(logits))
    assert result["top10_logits"] == sorted(result["top10_logits"], reverse=True)


@pytest.mark.parametrize("chunk_rows", [1, 2, 3, 5, 64])
def test_readout_chunk_boundaries(model, maps, chunk_rows: int) -> None:
    adapter = QwenLensAdapter(model, maps, head_chunk_rows=chunk_rows)
    residual = torch.randn(D)
    candidates = {"first": 0, "middle": 6, "last": VOCAB - 1}
    result = adapter.readout(residual, 0, candidates)
    logits, log_z = reference_readout(model, maps, residual, 0)
    for name, token_id in candidates.items():
        assert result["candidate_logits"][name] == pytest.approx(
            float(logits[token_id]), abs=2e-5
        )
        assert result["candidate_ranks"][name] == int(
            (logits > logits[token_id]).sum().item()
        ) + 1
    assert result["logZ"] == pytest.approx(float(log_z), abs=1e-5)
    expected_top = torch.topk(logits, k=10).indices.tolist()
    assert result["top10_ids"] == expected_top


def test_readout_online_logsumexp_extreme(model) -> None:
    maps = {layer: matrix * 500.0 for layer, matrix in make_maps().items()}
    adapter = QwenLensAdapter(model, maps, head_chunk_rows=2)
    residual = torch.randn(D) * 50.0
    result = adapter.readout(residual, 0, {"A": 1, "B": 2, "C": 3})

    matrix = maps[0].double()
    transported = residual.double().reshape(1, -1) @ matrix.T
    gain = (1.0 + model.model.norm.weight.detach().double())
    transported = transported * torch.rsqrt(
        transported.square().mean(dim=-1, keepdim=True) + adapter.norm_eps
    ) * gain
    logits = (transported @ model.lm_head.weight.detach().double().T)[0]
    log_z = torch.logsumexp(logits, dim=-1)

    assert math.isfinite(result["logZ"])
    assert result["logZ"] == pytest.approx(float(log_z), abs=1e-2)
    for name, token_id in {"A": 1, "B": 2, "C": 3}.items():
        assert math.isfinite(result["candidate_logits"][name])
        assert result["candidate_logits"][name] == pytest.approx(
            float(logits[token_id]), abs=1e-2
        )
        assert 0.0 <= result["candidate_probs"][name] <= 1.0


def test_readout_rejects_multirow_batch(adapter) -> None:
    with pytest.raises(ValueError, match="one readout position"):
        adapter.readout(torch.randn(2, D), 0, {"A": 1})


def test_readout_rejects_bad_candidates(adapter) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        adapter.readout(torch.randn(D), 0, {})
    with pytest.raises(ValueError, match="outside vocabulary"):
        adapter.readout(torch.randn(D), 0, {"A": VOCAB})
    with pytest.raises(TypeError):
        adapter.readout(torch.randn(D), 0, {"A": True})


def test_readout_missing_layer(adapter) -> None:
    with pytest.raises(LensError, match="not present"):
        adapter.readout(torch.randn(D), 9, {"A": 1})


def test_readout_wrong_residual_width(adapter) -> None:
    with pytest.raises(ValueError, match="d_model"):
        adapter.readout(torch.randn(D + 1), 0, {"A": 1})
