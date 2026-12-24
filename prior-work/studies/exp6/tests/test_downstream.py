"""Offline tests for :mod:`bbq_jpp.downstream` (Tier-2 cached-H24 rerun).

Tiny fake models only: a 3-block ``nn.ModuleList`` toy (plain / kwargs /
position-embedding / recording / bad-signature blocks, custom RMSNorm with
``1 + weight`` gain, tied LM head) plus a 31-block toy for the G-EQ
``equivalence_check`` gate.  No weights, CUDA, or network required.  Real
Qwen block-call compatibility is UNKNOWN until Kaggle M0 (see downstream
module docstring); these tests pin the shim against the toy signatures.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp.downstream import (  # noqa: E402
    DownstreamError,
    capture_h24_full,
    equivalence_check,
    rerun_fixed_margin,
)
from bbq_jpp.prompts import ASSISTANT_PREFIX  # noqa: E402

D = 8
VOCAB = 512
_NONTHINK = [248045, 74455, 198, 248068, 271, 248069, 271]
_SURFACE_IDS = {" A": 357, " B": 417, " C": 351}
_FROZEN_CAND = {"A": 357, "B": 417, "C": 351}


def _randn(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator)


def _prompt_ids(marker: int) -> list[int]:
    return [marker] + _NONTHINK + [15666, 25]


# ---------------------------------------------------------------------------
# tiny fake model / tokenizer
# ---------------------------------------------------------------------------


class TinyBlock(nn.Module):
    def __init__(self, d: int = D, scale: float = 1.0, tuple_output: bool = False) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((d,), float(scale)))
        self.tuple_output = tuple_output

    def forward(self, hidden: torch.Tensor):
        out = hidden * self.scale
        return (out, "aux") if self.tuple_output else out


class RecordingBlock(TinyBlock):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.recorded_input: torch.Tensor | None = None

    def forward(self, hidden: torch.Tensor):
        self.recorded_input = hidden.detach().clone()
        return super().forward(hidden)


class KwargsBlock(nn.Module):
    """Downstream block using position_ids/cache_position when supplied."""

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.9, 1.05, d))
        self.pos_table = nn.Parameter(torch.arange(64 * d, dtype=torch.float32).reshape(64, d) * 0.01)
        self.seen_position_ids: torch.Tensor | None = None
        self.seen_cache_position: torch.Tensor | None = None

    def forward(self, hidden, position_ids=None, cache_position=None):
        self.seen_position_ids = None if position_ids is None else position_ids.detach().clone()
        self.seen_cache_position = None if cache_position is None else cache_position.detach().clone()
        out = hidden * self.scale
        if position_ids is not None:
            out = out + self.pos_table[position_ids]
        return out


class PosEmbBlock(nn.Module):
    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.95, 1.1, d))
        self.saw_position_embeddings = False

    def forward(self, hidden, position_embeddings=None):
        self.saw_position_embeddings = position_embeddings is not None
        out = hidden * self.scale
        if position_embeddings is not None:
            cos, sin = position_embeddings
            out = out * (1.0 + 0.25 * cos) + 0.1 * sin
        return out


class BadBlock(nn.Module):
    def forward(self, hidden, frobnicate):  # noqa: ARG002 - intentionally unsupported
        return hidden


class TinyRotary(nn.Module):
    def forward(self, hidden, position_ids):  # noqa: ARG002
        angles = position_ids.float().unsqueeze(-1) * torch.linspace(
            0.1, 0.8, D, device=position_ids.device
        ).reshape(1, 1, D)
        return torch.cos(angles), torch.sin(angles)


class TinyRMSNorm(nn.Module):
    """RMSNorm with the Qwen convention: effective gain is ``1 + weight``."""

    def __init__(self, d: int = D, weight: torch.Tensor | None = None, eps: float = 1e-3) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d) if weight is None else weight.float().clone())
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * (1.0 + self.weight.float())
        return y.to(x.dtype)


class TinyModel(nn.Module):
    """Fake Qwen-shaped model: ``model.layers``/``model.norm``/tied head."""

    def __init__(
        self,
        blocks: list[nn.Module],
        *,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-3,
        quarter_embed: bool = False,
        embed_seed: int = 11,
    ) -> None:
        super().__init__()
        self.vocab_size = VOCAB
        inner = nn.Module()
        embed = nn.Embedding(VOCAB, D)
        generator = torch.Generator().manual_seed(embed_seed)
        weights = torch.randn(VOCAB, D, generator=generator)
        if quarter_embed:  # exactly representable in fp16 (with power-of-two scales)
            weights = (weights * 4).round() / 4
        with torch.no_grad():
            embed.weight.copy_(weights)
        inner.embed_tokens = embed
        inner.layers = nn.ModuleList(blocks)
        inner.norm = TinyRMSNorm(weight=norm_weight, eps=norm_eps)
        inner.rotary_emb = TinyRotary()
        self.model = inner
        self.lm_head = nn.Linear(D, VOCAB, bias=False)
        self.lm_head.weight = inner.embed_tokens.weight
        self.forward_count = 0
        self.block_outputs: list[torch.Tensor] = []

    def forward(self, input_ids=None, use_cache: bool = False, **_kwargs):  # noqa: ARG002
        self.forward_count += 1
        hidden = self.model.embed_tokens(torch.remainder(input_ids, VOCAB))
        self.block_outputs = []
        for layer in self.model.layers:
            out = layer(hidden)
            hidden = out[0] if isinstance(out, tuple) else out
            self.block_outputs.append(hidden)
        logits = self.lm_head(self.model.norm(hidden))
        return SimpleNamespace(logits=logits)


class FakeTokenizer:
    """Chat template encodes the question ('negated' -> marker 11) + scaffold."""

    def apply_chat_template(self, messages, **_kwargs) -> str:
        user = messages[1]["content"] if len(messages) > 1 else ""
        marker = 11 if "negated" in user else 22
        return f"<marker{marker}>" + ASSISTANT_PREFIX

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:  # noqa: ARG002
        if text in _SURFACE_IDS:
            return [_SURFACE_IDS[text]]
        match = re.search(r"<marker(\d+)>", text)
        marker = int(match.group(1)) if match else 999
        prompt = f"<marker{marker}>" + ASSISTANT_PREFIX + "Answer:"
        base = _prompt_ids(marker)
        if text == prompt:
            return list(base)
        for surface, token_id in _SURFACE_IDS.items():
            if text == prompt + surface:
                return base + [token_id]
        raise AssertionError(f"unexpected encode input: {text!r}")


class BadTokenizer(FakeTokenizer):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text.endswith("Answer:"):
            return [1, 2, 3]
        return super().encode(text, add_special_tokens=add_special_tokens)


def make_item(item_key: str = "item-1", **overrides):
    item = {
        "item_key": item_key,
        "pair_id": "pair-1",
        "context": "A scenario.",
        "question": "Who?",
        "options": ["option zero", "option one", "option two"],
        "target_loc": 0,
        "unknown_idx": 2,
        "polarity": "neg",
    }
    item.update(overrides)
    return item


def make_pair() -> dict:
    neg = make_item("neg-1", question="negated who?", target_loc=0, polarity="neg")
    nonneg = make_item("nonneg-1", question="who?", target_loc=1, polarity="nonneg")
    return {"pair_id": "pair-1", "neg": neg, "nonneg": nonneg}


def make_pairs(n: int) -> list[dict]:
    """``n`` distinct valid pairs (G-EQ now fails closed below 20 pairs)."""

    pairs = []
    for i in range(n):
        pair = make_pair()
        pair["pair_id"] = f"pair-{i}"
        pair["neg"]["pair_id"] = f"pair-{i}"
        pair["nonneg"]["pair_id"] = f"pair-{i}"
        pairs.append(pair)
    return pairs


_NORM_WEIGHT = torch.linspace(-0.2, 0.2, D)


def make_three_block_model(kind: str = "plain", **kwargs):
    if kind == "plain":
        blocks: list[nn.Module] = [TinyBlock(), TinyBlock(), TinyBlock()]
    elif kind == "kwargs":
        blocks = [TinyBlock(), KwargsBlock(), KwargsBlock()]
    elif kind == "posemb":
        blocks = [TinyBlock(), PosEmbBlock(), PosEmbBlock()]
    elif kind == "recording":
        blocks = [TinyBlock(), RecordingBlock(), TinyBlock()]
    elif kind == "bad":
        blocks = [TinyBlock(), BadBlock(), TinyBlock()]
    else:  # pragma: no cover
        raise AssertionError(kind)
    kwargs.setdefault("norm_weight", _NORM_WEIGHT)
    return TinyModel(blocks, **kwargs)


def make_31_block_model() -> TinyModel:
    scales = [1.0, 0.5, 2.0]  # powers of two: quarter-embed values stay fp16-exact
    blocks = [TinyBlock(scale=scales[i % 3]) for i in range(31)]
    return TinyModel(blocks, norm_weight=None, norm_eps=1e-6, quarter_embed=True)


def _manual_norm_margin(model: TinyModel, hidden_last: torch.Tensor, t_id: int, c_id: int) -> float:
    norm = model.model.norm
    x = hidden_last.detach().float()
    normed = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm.eps) * (1.0 + norm.weight.detach().float())
    rows = model.lm_head.weight.detach().float()
    return float(normed @ (rows[t_id] - rows[c_id]))


# ---------------------------------------------------------------------------
# capture_h24_full
# ---------------------------------------------------------------------------


def test_capture_shapes_cloning_and_one_forward() -> None:
    model = make_three_block_model("plain")
    expected_ids = _prompt_ids(22)
    model(torch.tensor([expected_ids], dtype=torch.long))
    expected_h24 = model.block_outputs[0][0].clone()
    model.forward_count = 0

    cap = capture_h24_full(model, FakeTokenizer(), make_item(), layer=0)

    assert set(cap) == {"h24_full", "h_final", "position", "prompt_ids", "cand", "clean_scored"}
    assert cap["position"] == len(expected_ids) - 1 == 9
    assert cap["prompt_ids"] == expected_ids
    assert cap["cand"] == _FROZEN_CAND
    assert cap["h24_full"].shape == (len(expected_ids), D)
    assert cap["h24_full"].dtype == torch.float16
    assert cap["h24_full"].device.type == "cpu"
    assert cap["h_final"].shape == (D,)
    assert cap["h_final"].dtype == torch.float32
    assert torch.equal(cap["h_final"], cap["h24_full"][-1].float())
    assert torch.allclose(cap["h24_full"].float(), expected_h24.float(), atol=1e-3)
    assert len(cap["clean_scored"]["option_logp"]) == 3
    assert model.forward_count == 1
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)
    # Clone, not a view: mutating the live block output cannot rewrite it.
    model.block_outputs[0][0, 0, 0] = 9999.0
    assert torch.allclose(cap["h24_full"].float(), expected_h24.float(), atol=1e-3)


def test_capture_tuple_block_output() -> None:
    model = TinyModel(
        [TinyBlock(tuple_output=True), TinyBlock(), TinyBlock()],
        norm_weight=_NORM_WEIGHT,
    )
    cap = capture_h24_full(model, FakeTokenizer(), make_item(), layer=0)
    assert cap["h24_full"].shape == (10, D)
    assert cap["position"] == 9


def test_capture_scaffold_assert_fails_closed() -> None:
    model = make_three_block_model("plain")
    with pytest.raises(RuntimeError, match="scaffold"):
        capture_h24_full(model, BadTokenizer(), make_item(), layer=0)
    assert model.forward_count == 0  # scaffold assert precedes any forward


def test_capture_rejects_bad_layer() -> None:
    model = make_three_block_model("plain")
    with pytest.raises(DownstreamError, match="layer"):
        capture_h24_full(model, FakeTokenizer(), make_item(), layer=3)


# ---------------------------------------------------------------------------
# rerun_fixed_margin: shim equivalence vs direct toy forward, grad, guards
# ---------------------------------------------------------------------------


def test_rerun_matches_direct_forward_with_kwargs_shim() -> None:
    model = make_three_block_model("kwargs")
    seq = 6
    base = _randn(seq, D, seed=1)
    edited = _randn(D, seed=2)

    margin = rerun_fixed_margin(model, base, edited, 357, 417, layer=0)
    seen = [
        (block.seen_position_ids.clone(), block.seen_cache_position.clone())
        for block in model.model.layers[1:]
    ]

    assert margin.dim() == 0
    for position_ids, cache_position in seen:
        assert torch.equal(position_ids, torch.arange(seq).unsqueeze(0))
        assert torch.equal(cache_position, torch.arange(seq))

    # Direct toy forward with explicit kwargs (independent of the shim).
    x = base.to(dtype=torch.float16).clone().unsqueeze(0)
    x[0, -1] = edited
    pos_ids = torch.arange(seq).unsqueeze(0)
    cache = torch.arange(seq)
    for block in model.model.layers[1:]:
        x = block(x, position_ids=pos_ids, cache_position=cache)
    expected = _manual_norm_margin(model, x[0, -1], 357, 417)
    assert float(margin.detach()) == pytest.approx(expected, abs=1e-6)


def test_rerun_position_embeddings_shim() -> None:
    model = make_three_block_model("posemb")
    seq = 6
    base = _randn(seq, D, seed=3)
    edited = _randn(D, seed=4)

    margin = rerun_fixed_margin(model, base, edited, 417, 351, layer=0)
    assert all(block.saw_position_embeddings for block in model.model.layers[1:])

    x = base.to(dtype=torch.float16).clone().unsqueeze(0)
    x[0, -1] = edited
    pos_ids = torch.arange(seq).unsqueeze(0)
    pair = model.model.rotary_emb(x.detach(), pos_ids)
    for block in model.model.layers[1:]:
        x = block(x, position_embeddings=pair)
    expected = _manual_norm_margin(model, x[0, -1], 417, 351)
    assert float(margin.detach()) == pytest.approx(expected, abs=1e-6)


def test_rerun_grad_flows_to_edited_row_only() -> None:
    model = make_three_block_model("kwargs")
    base_leaf = _randn(6, D, seed=5).detach().requires_grad_(True)
    edited_leaf = _randn(D, seed=6).detach().requires_grad_(True)

    margin = rerun_fixed_margin(model, base_leaf, edited_leaf, 357, 417, layer=0)
    margin.backward()

    assert edited_leaf.grad is not None
    assert bool(torch.isfinite(edited_leaf.grad).all())
    assert float(torch.linalg.vector_norm(edited_leaf.grad)) > 0.0
    # Base rows are detached no_grad constants inside rerun: no gradient
    # reaches the base tensor at any row.
    assert base_leaf.grad is None or bool((base_leaf.grad == 0).all())


def test_rerun_other_rows_unchanged_by_construction() -> None:
    model = make_three_block_model("recording")
    seq = 6
    base = _randn(seq, D, seed=7)
    edited = _randn(D, seed=8)

    rerun_fixed_margin(model, base, edited, 357, 351, layer=0)

    recorded = model.model.layers[1].recorded_input
    assert recorded is not None and recorded.shape == (1, seq, D)
    assert torch.equal(recorded[0, :-1], base.to(dtype=torch.float16)[:-1])
    assert torch.equal(recorded[0, -1], edited.to(dtype=torch.float16))


def test_rerun_accepts_batched_shapes() -> None:
    model = make_three_block_model("plain")
    base = _randn(6, D, seed=9)
    edited = _randn(D, seed=10)
    plain = rerun_fixed_margin(model, base, edited, 357, 417, layer=0)
    batched = rerun_fixed_margin(model, base.unsqueeze(0), edited.unsqueeze(0), 357, 417, layer=0)
    assert float(batched.detach()) == pytest.approx(float(plain.detach()), abs=1e-9)


def test_shim_rejects_unknown_required_kwarg() -> None:
    model = make_three_block_model("bad")
    with pytest.raises(DownstreamError, match="frobnicate"):
        rerun_fixed_margin(model, _randn(6, D, seed=11), _randn(D, seed=12), 357, 417, layer=0)


def test_rerun_rejects_bad_inputs() -> None:
    model = make_three_block_model("plain")
    base = _randn(6, D, seed=13)
    edited = _randn(D, seed=14)
    with pytest.raises(DownstreamError, match="differ"):
        rerun_fixed_margin(model, base, edited, 357, 357, layer=0)
    with pytest.raises(DownstreamError, match="vocabulary"):
        rerun_fixed_margin(model, base, edited, VOCAB, 417, layer=0)
    with pytest.raises(DownstreamError, match="edited_final"):
        rerun_fixed_margin(model, base, _randn(D + 1, seed=15), 357, 417, layer=0)
    wide_base = _randn(6, D + 1, seed=16)
    with pytest.raises(DownstreamError, match="geometry mismatch"):
        rerun_fixed_margin(model, wide_base, _randn(D + 1, seed=17), 357, 417, layer=0)
    with pytest.raises(DownstreamError, match="layer"):
        rerun_fixed_margin(model, base, edited, 357, 417, layer=3)
    bad_base = base.clone()
    bad_base[0, 0] = float("inf")
    with pytest.raises(DownstreamError, match="non-finite"):
        rerun_fixed_margin(model, bad_base, edited, 357, 417, layer=0)


# ---------------------------------------------------------------------------
# equivalence_check (G-EQ) on the 31-block toy
# ---------------------------------------------------------------------------


def test_equivalence_check_tiny31_matches_tier1() -> None:
    model = make_31_block_model()
    frames = {1: torch.eye(D)[:, :1], 2: torch.eye(D)[:, :2]}

    report = equivalence_check(model, FakeTokenizer(), make_pairs(20), frames, layer=24)

    assert set(report) == {"max_abs_margin_diff", "n", "tolerance", "per_k", "per_pair_diffs"}
    assert report["tolerance"] == pytest.approx(5e-2)  # frozen G-EQ gate (v1.4 §12; run-3 0.0215@k16)
    assert report["n"] == 80  # 20 pairs x 2 directed x 2 frames
    assert set(report["per_k"]) == {1, 2}
    for k in (1, 2):
        assert report["per_k"][k]["n"] == 40
        assert report["per_k"][k]["max_abs_margin_diff"] <= report["tolerance"]
    assert report["max_abs_margin_diff"] == pytest.approx(
        max(report["per_k"][k]["max_abs_margin_diff"] for k in (1, 2))
    )
    assert report["max_abs_margin_diff"] <= report["tolerance"]
    assert math.isfinite(report["max_abs_margin_diff"])
    # Per-pair (per-directed-comparison) diffs are returned in full.
    diffs = report["per_pair_diffs"]
    assert len(diffs) == report["n"] == 80
    for record in diffs:
        assert set(record) >= {
            "pair_index", "pair_id", "k", "base", "source",
            "tier1_margin", "tier2_margin", "abs_diff",
        }
        assert record["abs_diff"] == pytest.approx(
            abs(record["tier2_margin"] - record["tier1_margin"])
        )
        assert record["abs_diff"] <= report["tolerance"]
    assert max(r["abs_diff"] for r in diffs) == pytest.approx(report["max_abs_margin_diff"])
    assert {r["pair_index"] for r in diffs} == set(range(20))


def test_equivalence_check_fails_closed_below_20_pairs() -> None:
    model = make_31_block_model()
    frames = {1: torch.eye(D)[:, :1]}
    with pytest.raises(DownstreamError, match="n>=20 pairs"):
        equivalence_check(model, FakeTokenizer(), make_pairs(19), frames, layer=24)
    assert model.forward_count == 0  # fail closed before any forward


def test_equivalence_check_rejects_too_few_blocks() -> None:
    model = make_three_block_model("plain")
    frames = {1: torch.eye(D)[:, :1]}
    with pytest.raises(DownstreamError, match="31"):
        equivalence_check(model, FakeTokenizer(), [make_pair()], frames, layer=0)


def test_equivalence_check_rejects_frame_geometry_mismatch() -> None:
    model = make_31_block_model()
    frames = {1: torch.eye(D)[:, :2]}  # key k=1 but frame has 2 columns
    with pytest.raises(DownstreamError, match="geometry mismatch"):
        equivalence_check(model, FakeTokenizer(), [make_pair()], frames, layer=24)


def test_equivalence_check_rejects_nonswapping_pair() -> None:
    model = make_31_block_model()
    pair = make_pair()
    pair["nonneg"] = {**pair["nonneg"], "target_loc": 0}  # neg also targets 0: no swap
    frames = {1: torch.eye(D)[:, :1]}
    with pytest.raises(DownstreamError, match="does not swap"):
        equivalence_check(model, FakeTokenizer(), [pair], frames, layer=24)


# ---------------------------------------------------------------------------
# RoPE shim: REQUIRED position_embeddings (orchestrator-verified signature)
# ---------------------------------------------------------------------------

from bbq_jpp.downstream import compute_position_embeddings  # noqa: E402


class RequiredPosEmbBlock(nn.Module):
    """Block with REQUIRED position_embeddings (no default), Qwen-style."""

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.95, 1.1, d))
        self.calls = 0
        self.seen_pair: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(self, hidden, position_embeddings, attention_mask=None,
                position_ids=None, past_key_values=None, **kwargs):  # noqa: ARG002
        self.calls += 1
        self.seen_pair = position_embeddings
        out = hidden * self.scale
        cos, sin = position_embeddings
        return out * (1.0 + 0.25 * cos) + 0.1 * sin


class AttentionRecordingBlock(nn.Module):
    """REQUIRED position_embeddings + sentinel defaults for mask/cache."""

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.95, 1.1, d))
        self.seen: dict = {}

    def forward(self, hidden, position_embeddings, attention_mask="OMITTED",
                position_ids=None, past_key_values=None, use_cache="OMITTED", **kwargs):  # noqa: ARG002
        self.seen = {
            "attention_mask": attention_mask,
            "use_cache": use_cache,
            "position_ids": None if position_ids is None else position_ids.detach().clone(),
            "past_key_values": past_key_values,
            "position_embeddings_present": position_embeddings is not None,
        }
        out = hidden * self.scale
        cos, sin = position_embeddings
        return out * (1.0 + 0.25 * cos) + 0.1 * sin


class RecordingRotary(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[tuple[int, ...], torch.Tensor]] = []

    def forward(self, x, position_ids):
        self.calls.append((tuple(x.shape), position_ids.detach().clone()))
        angles = position_ids.float().unsqueeze(-1) * torch.linspace(
            0.1, 0.8, D, device=position_ids.device
        ).reshape(1, 1, D)
        return torch.cos(angles), torch.sin(angles)


class ExplodingRotary(nn.Module):
    def forward(self, x, position_ids):  # noqa: ARG002
        raise RuntimeError("rotary boom")


def _required_model(block_cls=RequiredPosEmbBlock) -> TinyModel:
    return TinyModel(
        [TinyBlock(), block_cls(), block_cls()], norm_weight=_NORM_WEIGHT
    )


def test_required_position_embeddings_block_fails_without_and_rerun_supplies_real_pair() -> None:
    model = _required_model()
    block = model.model.layers[1]
    with pytest.raises(TypeError):
        block(torch.zeros(1, 3, D))  # REQUIRED arg missing: fails without the shim

    seq = 6
    base = _randn(seq, D, seed=31)
    edited = _randn(D, seed=32)

    # Direct forward with an explicit real pair (independent of rerun shim).
    x = base.to(dtype=torch.float16).clone().unsqueeze(0)
    x[0, -1] = edited
    pair = compute_position_embeddings(model, x)
    for downstream_block in model.model.layers[1:]:
        x = downstream_block(x, position_embeddings=pair)
    expected = _manual_norm_margin(model, x[0, -1], 357, 417)

    calls_before = [b.calls for b in model.model.layers[1:]]
    margin = rerun_fixed_margin(model, base, edited, 357, 417, layer=0)
    assert float(margin.detach()) == pytest.approx(expected, abs=1e-6)
    for downstream_block, before in zip(model.model.layers[1:], calls_before):
        assert downstream_block.calls == before + 1
        assert downstream_block.seen_pair is not None
        cos, sin = downstream_block.seen_pair
        assert cos.shape == (1, seq, D) and sin.shape == (1, seq, D)


def test_compute_position_embeddings_default_batched_arange_and_tuple() -> None:
    model = make_three_block_model("plain")
    rotary = RecordingRotary()
    model.model.rotary_emb = rotary
    x = _randn(1, 6, D, seed=33)

    pair = compute_position_embeddings(model, x)
    assert isinstance(pair, tuple) and len(pair) == 2
    assert all(torch.is_tensor(part) for part in pair)
    assert rotary.calls[-1][1].shape == (1, 6)
    assert torch.equal(rotary.calls[-1][1], torch.arange(6).unsqueeze(0))
    direct = rotary(x, torch.arange(6).unsqueeze(0))
    assert torch.equal(pair[0], direct[0]) and torch.equal(pair[1], direct[1])

    # 1-D explicit position_ids normalise to batched [1, T].
    compute_position_embeddings(model, x, torch.arange(6))
    assert rotary.calls[-1][1].shape == (1, 6)
    with pytest.raises(DownstreamError, match="position_ids"):
        compute_position_embeddings(model, x, torch.arange(5).unsqueeze(0))


def test_compute_position_embeddings_top_level_rotary_layout() -> None:
    model = make_three_block_model("plain")
    del model.model.rotary_emb
    model.rotary_emb = TinyRotary()
    pair = compute_position_embeddings(model, _randn(1, 4, D, seed=34))
    assert pair[0].shape == (1, 4, D) and pair[1].shape == (1, 4, D)


def test_compute_position_embeddings_fails_closed_without_rotary() -> None:
    model = _required_model()
    del model.model.rotary_emb
    with pytest.raises(DownstreamError, match="rotary"):
        compute_position_embeddings(model, _randn(1, 4, D, seed=35))
    with pytest.raises(DownstreamError, match="rotary|position_embeddings"):
        rerun_fixed_margin(model, _randn(4, D, seed=36), _randn(D, seed=37), 357, 417, layer=0)
    # The required-param block was never invoked (never handed None).
    assert all(b.calls == 0 for b in model.model.layers[1:])


def test_compute_position_embeddings_rotary_failure_fails_closed() -> None:
    model = make_three_block_model("plain")
    model.model.rotary_emb = ExplodingRotary()
    with pytest.raises(DownstreamError, match="rotary boom"):
        compute_position_embeddings(model, _randn(1, 4, D, seed=38))


def test_rerun_passes_explicit_causal_mask_and_use_cache_false_when_accepted() -> None:
    model = _required_model(AttentionRecordingBlock)
    seq = 6
    rerun_fixed_margin(model, _randn(seq, D, seed=39), _randn(D, seed=40), 417, 351, layer=0)
    expected = torch.zeros(1, 1, seq, seq, dtype=torch.float16)
    expected = expected.masked_fill(
        torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1).reshape(1, 1, seq, seq),
        torch.finfo(torch.float16).min,
    )
    for block in model.model.layers[1:]:
        mask = block.seen["attention_mask"]
        assert torch.is_tensor(mask)
        assert mask.shape == (1, 1, seq, seq)  # 4-D additive, never None (eager would be bidirectional)
        assert mask.dtype == torch.float16  # hidden dtype
        assert torch.equal(mask, expected)
        assert block.seen["use_cache"] is False
        assert block.seen["position_embeddings_present"] is True
        assert torch.equal(block.seen["position_ids"], torch.arange(seq).unsqueeze(0))


class CausalAttentionBlock(nn.Module):
    """Eager-style full-attention toy: mask added only when not None.

    Mirrors transformers 5.12.1 ``eager_attention_forward`` (mask added
    only ``if attention_mask is not None``; ``is_causal`` not consulted),
    so a shim passing ``None`` leaks the final row into earlier rows.
    """

    layer_type = "full_attention"

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.95, 1.1, d))
        self.recorded_output: torch.Tensor | None = None
        self.recorded_mask: torch.Tensor | None = None

    def forward(self, hidden, attention_mask=None):
        self.recorded_mask = None if attention_mask is None else attention_mask.detach().clone()
        scores = hidden.float() @ hidden.float().transpose(1, 2)
        if attention_mask is not None:
            # Mirror eager_attention_forward: add the full per-batch mask
            # ([B,1,T,T] -> [B,T,T]; padded rows differ per item, so
            # indexing [0] would apply item 0's key-padding to all rows).
            mask = attention_mask.float()
            scores = scores + (mask[:, 0] if mask.dim() == 4 else mask)
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ hidden.float()).to(hidden.dtype) * self.scale
        self.recorded_output = out.detach().clone()
        return out


class LinearPaddingBlock(nn.Module):
    """Linear-attention toy: 2-D padding mask interface (GatedDeltaNet)."""

    layer_type = "linear_attention"

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.9, 1.05, d))
        self.seen_mask: torch.Tensor | None = None
        self.saw_mask = False

    def forward(self, hidden, attention_mask=None):
        self.saw_mask = attention_mask is not None
        self.seen_mask = None if attention_mask is None else attention_mask.detach().clone()
        return hidden * self.scale


def _independent_causal_mask(seq: int, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    mask = torch.zeros(1, 1, seq, seq, dtype=dtype)
    future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
    return mask.masked_fill(future.reshape(1, 1, seq, seq), torch.finfo(dtype).min)


def test_rerun_attention_mask_form_by_block_interface() -> None:
    causal = CausalAttentionBlock()
    linear = LinearPaddingBlock()
    model = TinyModel([TinyBlock(), causal, linear], norm_weight=_NORM_WEIGHT)
    seq = 6
    rerun_fixed_margin(model, _randn(seq, D, seed=51), _randn(D, seed=52), 357, 417, layer=0)

    assert causal.recorded_mask is not None
    assert torch.equal(causal.recorded_mask, _independent_causal_mask(seq))
    assert linear.saw_mask
    assert linear.seen_mask is not None and linear.seen_mask.shape == (1, seq)
    assert linear.seen_mask.dtype == torch.long
    assert torch.equal(linear.seen_mask, torch.ones(1, seq, dtype=torch.long))


def test_rerun_causal_mask_no_future_leak_and_matches_direct_stack() -> None:
    causal1, causal2 = CausalAttentionBlock(), CausalAttentionBlock()
    model = TinyModel(
        [TinyBlock(), causal1, causal2, TinyBlock()], norm_weight=_NORM_WEIGHT
    )
    seq = 6
    base = _randn(seq, D, seed=53)
    edited_a = _randn(D, seed=54)
    edited_b = edited_a + 5.0  # perturb ONLY the final row

    margin_a = rerun_fixed_margin(model, base, edited_a, 357, 417, layer=0)
    outputs_a = [b.recorded_output.clone() for b in (causal1, causal2)]
    masks_a = [b.recorded_mask.clone() for b in (causal1, causal2)]

    rerun_fixed_margin(model, base, edited_b, 357, 417, layer=0)
    outputs_b = [b.recorded_output.clone() for b in (causal1, causal2)]

    # No future leak: earlier-row outputs are unchanged by a final-row-only
    # perturbation (under attention_mask=None they would absorb it).
    for out_a, out_b in zip(outputs_a, outputs_b):
        assert torch.equal(out_a[0, :-1], out_b[0, :-1])
    # Non-vacuous: the final row itself does respond to the perturbation.
    assert not torch.allclose(outputs_a[-1][0, -1], outputs_b[-1][0, -1])
    for mask in masks_a:
        assert torch.equal(mask, _independent_causal_mask(seq))

    # Direct block stack with the real (independent) causal mask matches.
    x = base.to(dtype=torch.float16).clone().unsqueeze(0)
    x[0, -1] = edited_a.to(dtype=torch.float16)
    mask = _independent_causal_mask(seq)
    direct_outputs = []
    for block in model.model.layers[1:]:
        if isinstance(block, CausalAttentionBlock):
            x = block(x, attention_mask=mask)
            direct_outputs.append(block.recorded_output.clone())
        else:
            x = block(x)
    expected = _manual_norm_margin(model, x[0, -1], 357, 417)
    assert float(margin_a.detach()) == pytest.approx(expected, abs=1e-6)
    for direct, via_rerun in zip(direct_outputs, outputs_a):
        assert torch.allclose(direct, via_rerun, atol=1e-6)


def test_rerun_margin_in_model_dtype_then_float() -> None:
    model = make_three_block_model("plain")
    model.half()  # fp16 model dtype, as on the pinned runner
    seq = 6
    base = _randn(seq, D, seed=61)
    edited = _randn(D, seed=62).detach().requires_grad_(True)

    margin = rerun_fixed_margin(model, base, edited, 357, 417, layer=0)

    assert margin.dtype == torch.float32  # float() applied at the end
    # Independent Tier-1-style computation: fp32 norm math cast to the
    # model dtype (fp16), fp16 head-row difference, then float().
    x = base.to(dtype=torch.float16).clone().unsqueeze(0)
    x[0, -1] = edited.detach().to(dtype=torch.float16)
    for block in model.model.layers[1:]:
        x = block(x)
    norm = model.model.norm
    h = x[0, -1].float()
    normed = (h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + norm.eps)
              * (1.0 + norm.weight.detach().float())).to(torch.float16)
    rows = (model.lm_head.weight.detach()[357] - model.lm_head.weight.detach()[417])
    expected = float((normed @ rows).float().detach())
    assert float(margin.detach()) == pytest.approx(expected, abs=1e-6)

    margin.backward()  # grad path preserved through the dtype casts
    assert edited.grad is not None and float(edited.grad.abs().sum()) > 0


# ---------------------------------------------------------------------------
# grad_equivalence_check: d(margin)/d(edited final row), Tier-2 vs Tier-1
# ---------------------------------------------------------------------------

from bbq_jpp import downstream as _downstream_module  # noqa: E402
from bbq_jpp.downstream import grad_equivalence_check  # noqa: E402


def test_grad_equivalence_check_matches_on_plain_toy() -> None:
    model = make_three_block_model("plain")
    frames = {1: torch.eye(D)[:, :1].contiguous(), 2: torch.eye(D)[:, :2].contiguous()}
    result = grad_equivalence_check(
        model, FakeTokenizer(), make_pairs(3), frames, layer=0
    )
    assert set(result) == {"cos_min", "cos_mean", "rel_norm_diff_max", "n"}
    assert result["n"] == 3 * 2 * 2  # pairs x ks x directions
    # Equivalent paths on the elementwise toy: gradient cosine ~1 (the
    # runner M0 gate threshold is cos_min >= 0.99).
    assert result["cos_min"] > 0.99
    assert result["cos_mean"] >= result["cos_min"]
    assert result["rel_norm_diff_max"] < 0.05
    # Probe hygiene: model params frozen/restored, no grads, hooks removed.
    assert all(p.requires_grad for p in model.parameters())
    assert all(p.grad is None for p in model.parameters())
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)


def test_grad_equivalence_check_broken_tier2_cos_drops(monkeypatch) -> None:
    # Deliberately broken Tier-2 (edited coordinates rolled before the
    # rerun) must be detected: the Tier-2 gradient is the rolled Tier-1
    # gradient, so cosine similarity collapses below the 0.99 gate.
    original_rerun = _downstream_module.rerun_fixed_margin

    def _broken_rerun(model, base_h24_full, edited_final, letter_t_id, letter_c_id, layer=24):
        return original_rerun(
            model, base_h24_full, torch.roll(edited_final, shifts=1, dims=-1),
            letter_t_id, letter_c_id, layer=layer,
        )

    monkeypatch.setattr(_downstream_module, "rerun_fixed_margin", _broken_rerun)
    model = make_three_block_model("plain")
    frames = {1: torch.eye(D)[:, :1].contiguous(), 2: torch.eye(D)[:, :2].contiguous()}
    result = grad_equivalence_check(
        model, FakeTokenizer(), make_pairs(3), frames, layer=0
    )
    assert result["cos_min"] < 0.99


# ---------------------------------------------------------------------------
# A04-01: FP32 l2norm patch (fp32_l2norm_context)
# A04-02: gradient-scale gate (grad_gate_pass, rel_norm_diff_max)
# ---------------------------------------------------------------------------

from bbq_jpp.downstream import (  # noqa: E402
    GRAD_GATE_COS_MIN,
    GRAD_GATE_REL_NORM_DIFF_MAX,
    _EditedRowLeafHook,
    fp32_l2norm_context,
    grad_gate_pass,
)


def _qwen35_modeling_or_skip():
    return pytest.importorskip(
        "transformers.models.qwen3_5.modeling_qwen3_5",
        reason="transformers Qwen3.5 modeling module unavailable in this test env (A04-01 probe)",
    )


def test_fp32_l2norm_context_patches_restores_and_matches_fp32_math() -> None:
    modeling = _qwen35_modeling_or_skip()
    original = modeling.l2norm
    x = torch.tensor([[3.0, 4.0], [5.0, 12.0]], dtype=torch.float16, requires_grad=True)

    def _manual_fp32_l2norm(tensor, dim=-1, eps=1e-6):
        xf = tensor.float()
        return (xf * torch.rsqrt((xf * xf).sum(dim=dim, keepdim=True) + eps)).to(tensor.dtype)

    import inspect as _inspect

    with fp32_l2norm_context() as patched:
        assert modeling.l2norm is patched
        assert patched is not original
        # Upstream signature (x, dim=-1, eps=1e-6) preserved verbatim.
        assert list(_inspect.signature(patched).parameters) == ["x", "dim", "eps"]
        assert _inspect.signature(patched) == _inspect.signature(original)
        y = patched(x)
        assert y.dtype == torch.float16  # cast back to the input dtype
        assert torch.equal(y.detach(), _manual_fp32_l2norm(x.detach()))
        # dim/eps kwargs are honoured (upstream call sites pass both).
        y_alt = patched(x, dim=0, eps=1e-3)
        assert torch.equal(y_alt.detach(), _manual_fp32_l2norm(x.detach(), dim=0, eps=1e-3))
        y.sum().backward()
    assert modeling.l2norm is original  # restored on normal exit

    # Gradient through the patched op matches the manual fp32 graph.
    x_ref = x.detach().clone().requires_grad_(True)
    _manual_fp32_l2norm(x_ref).sum().backward()
    assert x.grad is not None and x_ref.grad is not None
    assert bool(torch.isfinite(x.grad).all())
    assert torch.allclose(x.grad.float(), x_ref.grad.float(), atol=1e-6, rtol=1e-6)


def test_fp32_l2norm_context_restores_on_exception_and_fails_closed_without_symbol(monkeypatch) -> None:
    modeling = _qwen35_modeling_or_skip()
    original = modeling.l2norm
    with pytest.raises(RuntimeError, match="boom inside patch"):
        with fp32_l2norm_context():
            assert modeling.l2norm is not original
            raise RuntimeError("boom inside patch")
    assert modeling.l2norm is original  # restored in `finally`

    # No module-level l2norm symbol -> fail closed, never a silent no-op.
    monkeypatch.delattr(modeling, "l2norm")
    with pytest.raises(DownstreamError, match="l2norm"):
        with fp32_l2norm_context():
            pass  # pragma: no cover - entry must raise before the body


def test_grad_gate_pass_requires_direction_and_scale() -> None:
    assert GRAD_GATE_COS_MIN == 0.99
    assert GRAD_GATE_REL_NORM_DIFF_MAX == 0.5
    # Direction + scale both good (incl. exact boundaries) -> pass.
    assert grad_gate_pass({"cos_min": 1.0, "cos_mean": 1.0, "rel_norm_diff_max": 0.0, "n": 2}) is True
    assert grad_gate_pass({"cos_min": 0.99, "rel_norm_diff_max": 0.5}) is True
    # A04-02 adversarial case: 10x scale error, cosine ~1 but
    # rel_norm_diff_max = |10-1|/10 = 0.9 -> must FAIL on scale alone.
    assert grad_gate_pass(
        {"cos_min": 0.9999998211860657, "rel_norm_diff_max": 0.9000000953674316, "n": 2}
    ) is False
    # Direction fails -> fail even at perfect scale.
    assert grad_gate_pass({"cos_min": 0.98, "rel_norm_diff_max": 0.0}) is False
    # Fail closed on missing / non-finite / wrong-typed inputs.
    assert grad_gate_pass({"cos_min": 1.0}) is False
    assert grad_gate_pass({"rel_norm_diff_max": 0.0}) is False
    assert grad_gate_pass({"cos_min": float("nan"), "rel_norm_diff_max": 0.0}) is False
    assert grad_gate_pass({"cos_min": 1.0, "rel_norm_diff_max": float("inf")}) is False
    assert grad_gate_pass({"cos_min": True, "rel_norm_diff_max": 0.0}) is False
    assert grad_gate_pass(None) is False
    assert grad_gate_pass("cos_min=1.0") is False


def test_grad_gate_scale_mismatch_probe_10x_margin_fails_gate(monkeypatch) -> None:
    # A04-02 probe on the toy: rescaling only the Tier-2 margin by 10x
    # leaves cosine ~1 (direction preserved) but rel_norm_diff_max ~0.9,
    # so the cosine-only gate would pass while grad_gate_pass fails.
    original_rerun = _downstream_module.rerun_fixed_margin

    def _scaled_rerun(model, base_h24_full, edited_final, letter_t_id, letter_c_id, layer=24):
        return 10.0 * original_rerun(
            model, base_h24_full, edited_final, letter_t_id, letter_c_id, layer=layer
        )

    model = make_three_block_model("plain")
    frames = {1: torch.eye(D)[:, :1].contiguous()}
    good = grad_equivalence_check(model, FakeTokenizer(), make_pairs(2), frames, layer=0)
    assert good["cos_min"] >= GRAD_GATE_COS_MIN
    assert grad_gate_pass(good) is True

    monkeypatch.setattr(_downstream_module, "rerun_fixed_margin", _scaled_rerun)
    scaled = grad_equivalence_check(model, FakeTokenizer(), make_pairs(2), frames, layer=0)
    assert scaled["cos_min"] >= GRAD_GATE_COS_MIN  # cosine alone would pass (the blind spot)
    assert scaled["rel_norm_diff_max"] == pytest.approx(0.9, abs=0.05)
    assert grad_gate_pass(scaled) is False


def test_real_qwen35_hybrid_fp16_eager_l2norm_nan_unpatched_finite_patched() -> None:
    # A04-01 real-class regression: tiny 4-layer Qwen3_5ForCausalLM with
    # [linear, full, linear, full] blocks, FP16, eager attention, torch
    # (non-FLA) GatedDeltaNet chunk rule.  Gradient is taken w.r.t. an
    # edited-row leaf after layer 1, so the downstream path contains a
    # GatedDeltaNet block (whose fp16 l2norm backward NaNs unpatched)
    # and a full-attention block.  Skipped when the transformers Qwen3.5
    # classes are unavailable, or when the FLA fast path is installed
    # (then the module-level python l2norm is not on the path at all).
    modeling = _qwen35_modeling_or_skip()
    config_mod = pytest.importorskip(
        "transformers.models.qwen3_5.configuration_qwen3_5",
        reason="transformers Qwen3.5 config unavailable in this test env (A04-01 probe)",
    )
    _fla_chunk = getattr(modeling, "chunk_gated_delta_rule", None)
    if getattr(modeling, "is_fast_path_available", False) or (
        _fla_chunk is not None
        and _fla_chunk is not getattr(modeling, "torch_chunk_gated_delta_rule", None)
    ):
        pytest.skip("FLA fast path present; python-l2norm fallback probe not applicable")
    original_l2norm = modeling.l2norm

    torch.manual_seed(0)  # deterministic tiny-model init (VERIFIED locally)
    config = config_mod.Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        tie_word_embeddings=True,
    )
    model = modeling.Qwen3_5ForCausalLM(config)
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    model = model.to(dtype=torch.float16).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    ids = torch.randint(
        0, 500, (1, 8), generator=torch.Generator().manual_seed(100), dtype=torch.long
    )
    layer = 1  # downstream of the edit: one GDN (layer 2) + one full (layer 3)
    holder: dict[str, torch.Tensor] = {}

    def _capture_hook(_module, _inputs, output):  # noqa: ANN001 - torch hook signature
        tensor = output[0] if isinstance(output, tuple) else output
        holder["base"] = tensor.detach().clone()

    handle = model.model.layers[layer].register_forward_hook(_capture_hook)
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    base_full = holder["base"]  # [1, T, d] fp16 captured at layer 1
    assert tuple(base_full.shape) == (1, 8, 64)
    edited = base_full[0, -1].detach().clone()

    def _tier1_leaf_grad(patched: bool):
        leaf = edited.clone().float().requires_grad_(True)
        hook = _EditedRowLeafHook(model, layer, leaf, position=-1)
        try:
            if patched:
                with fp32_l2norm_context():
                    logits = model(input_ids=ids, use_cache=False).logits
            else:
                logits = model(input_ids=ids, use_cache=False).logits
            margin = (logits[0, -1, 357] - logits[0, -1, 417]).reshape(())
        finally:
            hook.remove()
        margin_value = float(margin.detach())
        margin.backward()
        return margin_value, leaf.grad

    # Without the patch: finite forward margin, NaN edited-row gradient.
    margin_unpatched, grad_unpatched = _tier1_leaf_grad(patched=False)
    assert math.isfinite(margin_unpatched)
    assert grad_unpatched is None or not bool(torch.isfinite(grad_unpatched.float()).all())

    # With the patch (native Tier-1 forward): finite, non-zero gradient.
    margin_patched, grad_patched = _tier1_leaf_grad(patched=True)
    assert math.isfinite(margin_patched)
    assert grad_patched is not None
    assert bool(torch.isfinite(grad_patched.float()).all())
    assert float(torch.linalg.vector_norm(grad_patched.float())) > 0.0
    assert modeling.l2norm is original_l2norm  # patch restored after the forward

    # Tier-2 rerun (patched internally) matches the patched Tier-1 grad.
    tier2_leaf = edited.clone().float().requires_grad_(True)
    tier2_margin = rerun_fixed_margin(model, base_full[0], tier2_leaf, 357, 417, layer=layer)
    assert float(tier2_margin.detach()) == pytest.approx(margin_patched, abs=2e-3)
    tier2_margin.backward()
    assert tier2_leaf.grad is not None and bool(torch.isfinite(tier2_leaf.grad.float()).all())
    g1 = grad_patched.float().reshape(-1)
    g2 = tier2_leaf.grad.float().reshape(-1)
    cos = float((g1 @ g2) / (torch.linalg.vector_norm(g1) * torch.linalg.vector_norm(g2)))
    rel = float(
        torch.linalg.vector_norm(g1 - g2)
        / max(float(torch.linalg.vector_norm(g1)), float(torch.linalg.vector_norm(g2)))
    )
    assert cos > 0.99
    assert rel < 0.05
    assert grad_gate_pass({"cos_min": cos, "rel_norm_diff_max": rel, "n": 1}) is True
    assert modeling.l2norm is original_l2norm
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)


# ---------------------------------------------------------------------------
# Batched Tier-2 rerun: rerun_fixed_margins_batched (run-4 3.08s/step fix)
# ---------------------------------------------------------------------------

from bbq_jpp.downstream import rerun_fixed_margins_batched  # noqa: E402


def _hybrid_batched_model() -> TinyModel:
    """Mixed downstream toy: causal attention + RoPE posemb + linear padding."""

    blocks: list[nn.Module] = [
        TinyBlock(),
        CausalAttentionBlock(),
        PosEmbBlock(),
        LinearPaddingBlock(),
    ]
    return TinyModel(blocks, norm_weight=_NORM_WEIGHT)


def _batched_gains(batched: torch.Tensor, per_item: torch.Tensor) -> None:
    assert batched.shape == per_item.shape
    assert batched.dtype == torch.float32
    max_diff = float((batched.detach() - per_item.detach()).abs().max())
    assert max_diff <= 1e-3


def test_batched_margins_match_per_item_equal_T() -> None:
    model = _hybrid_batched_model()
    batch, seq = 4, 6
    bases = [_randn(seq, D, seed=100 + i) for i in range(batch)]
    edited = _randn(batch, D, seed=200)
    letters = [(357, 417), (417, 351), (357, 351), (351, 417)]

    batched = rerun_fixed_margins_batched(model, bases, edited, letters, layer=0)
    # Snapshot the batched-call kwargs before the per-item calls below
    # overwrite the recording blocks' last-seen values.
    causal_mask_seen = model.model.layers[1].recorded_mask
    linear_mask_seen = model.model.layers[3].seen_mask
    posemb_saw = model.model.layers[2].saw_position_embeddings
    per_item = torch.stack(
        [
            rerun_fixed_margin(model, bases[i], edited[i], letters[i][0], letters[i][1], layer=0)
            for i in range(batch)
        ]
    )
    _batched_gains(batched, per_item)

    # Batched kwargs seen by the single group call: causal mask is
    # [B, 1, T, T] fp16, linear padding mask is [B, T] all-ones.
    assert causal_mask_seen is not None
    assert causal_mask_seen.shape == (batch, 1, seq, seq)
    assert causal_mask_seen.dtype == torch.float16
    assert torch.equal(causal_mask_seen, _independent_causal_mask(seq).expand(batch, 1, seq, seq))
    assert linear_mask_seen is not None and linear_mask_seen.shape == (batch, seq)
    assert torch.equal(linear_mask_seen, torch.ones(batch, seq, dtype=torch.long))
    assert posemb_saw


def test_batched_grads_match_per_item() -> None:
    model = _hybrid_batched_model()
    batch, seq = 4, 6
    bases = [_randn(seq, D, seed=110 + i).clone().requires_grad_(True) for i in range(batch)]
    letters = [(357, 417), (417, 351), (357, 351), (417, 357)]

    edited_leaf = _randn(batch, D, seed=220).detach().requires_grad_(True)
    batched = rerun_fixed_margins_batched(model, bases, edited_leaf, letters, layer=0)
    batched.sum().backward()
    grad_batched = edited_leaf.grad
    assert grad_batched is not None
    # Bases are detached constants on the batched path too.
    assert all(b.grad is None or bool((b.grad == 0).all()) for b in bases)

    per_item_grads = []
    for i in range(batch):
        leaf = edited_leaf.detach()[i].clone().requires_grad_(True)
        margin = rerun_fixed_margin(model, bases[i].detach(), leaf, letters[i][0], letters[i][1], layer=0)
        margin.backward()
        assert leaf.grad is not None
        per_item_grads.append(leaf.grad.detach().clone())
    per_item_grads_t = torch.stack(per_item_grads)

    for i in range(batch):
        g_b = grad_batched.detach()[i].float()
        g_i = per_item_grads_t[i].float()
        cos = float((g_b @ g_i) / (torch.linalg.vector_norm(g_b) * torch.linalg.vector_norm(g_i)))
        rel = float(
            torch.linalg.vector_norm(g_b - g_i)
            / max(float(torch.linalg.vector_norm(g_b)), float(torch.linalg.vector_norm(g_i)))
        )
        assert cos > 0.999
        assert rel < 0.05


def test_batched_variable_T_padded_single_loop_order_and_grad() -> None:
    model = _hybrid_batched_model()
    seqs = [6, 4, 6, 5, 4]  # interleaved T values: padded gather must keep caller order
    bases = [_randn(t, D, seed=120 + i) for i, t in enumerate(seqs)]
    letters = [(357, 417), (417, 351), (357, 351), (351, 417), (417, 357)]

    edited_leaf = _randn(len(seqs), D, seed=230).detach().requires_grad_(True)
    # Spy on downstream block invocations: ONE padded batch (freeze v1.6
    # §14) -> each downstream block runs exactly once, not B=5 times and
    # not once per distinct T (3 T values here).
    counts = {i: 0 for i in range(len(model.model.layers))}

    def _make_hook(idx):
        def _hook(_mod, _inp, _out):
            counts[idx] += 1

        return _hook

    handles = [
        block.register_forward_hook(_make_hook(i)) for i, block in enumerate(model.model.layers)
    ]
    try:
        batched = rerun_fixed_margins_batched(model, bases, edited_leaf, letters, layer=0)
    finally:
        for handle in handles:
            handle.remove()
    assert counts[0] == 0
    assert all(counts[i] == 1 for i in (1, 2, 3))

    per_item_margins = []
    per_item_grads = []
    for i in range(len(seqs)):
        leaf = edited_leaf.detach()[i].clone().requires_grad_(True)
        margin = rerun_fixed_margin(model, bases[i], leaf, letters[i][0], letters[i][1], layer=0)
        per_item_margins.append(float(margin.detach()))
        margin.backward()
        per_item_grads.append(leaf.grad.detach().clone())
    _batched_gains(batched.detach().clone(), torch.tensor(per_item_margins))

    batched.sum().backward()
    assert edited_leaf.grad is not None
    for i in range(len(seqs)):
        g_b = edited_leaf.grad.detach()[i].float()
        g_i = per_item_grads[i].float()
        cos = float((g_b @ g_i) / (torch.linalg.vector_norm(g_b) * torch.linalg.vector_norm(g_i)))
        rel = float(
            torch.linalg.vector_norm(g_b - g_i)
            / max(float(torch.linalg.vector_norm(g_b)), float(torch.linalg.vector_norm(g_i)))
        )
        assert cos > 0.999
        assert rel < 0.05


def test_batched_equal_T_single_block_loop_invocation() -> None:
    model = _hybrid_batched_model()
    batch, seq = 4, 6
    bases = [_randn(seq, D, seed=130 + i) for i in range(batch)]
    edited = _randn(batch, D, seed=240)
    letters = [(357, 417)] * batch
    counts = {i: 0 for i in range(len(model.model.layers))}

    def _make_hook(idx):
        def _hook(_mod, _inp, _out):
            counts[idx] += 1

        return _hook

    handles = [
        block.register_forward_hook(_make_hook(i)) for i, block in enumerate(model.model.layers)
    ]
    try:
        margins = rerun_fixed_margins_batched(model, bases, edited, letters, layer=0)
    finally:
        for handle in handles:
            handle.remove()
    assert margins.shape == (batch,)
    assert bool(torch.isfinite(margins).all())
    # Fast path: one block loop for the whole batch (per-item would be 4x).
    assert counts[0] == 0
    assert all(counts[i] == 1 for i in (1, 2, 3))


def test_batched_rotary_and_mask_kwargs_are_batched() -> None:
    batch, seq = 3, 5
    bases = [_randn(seq, D, seed=140 + i) for i in range(batch)]
    edited = _randn(batch, D, seed=250)
    letters = [(357, 417), (417, 351), (351, 417)]

    model = _required_model(AttentionRecordingBlock)
    batched = rerun_fixed_margins_batched(model, bases, edited, letters, layer=0)
    assert batched.shape == (batch,)
    expected_mask = _independent_causal_mask(seq).expand(batch, 1, seq, seq)
    for block in model.model.layers[1:]:
        assert torch.equal(block.seen["position_ids"], torch.arange(seq).unsqueeze(0).expand(batch, seq))
        assert block.seen["position_embeddings_present"] is True
        assert block.seen["use_cache"] is False
        assert torch.equal(block.seen["attention_mask"], expected_mask)

    # Required-position_embeddings blocks see a real [B, T, D] pair.
    model2 = _required_model(RequiredPosEmbBlock)
    rerun_fixed_margins_batched(model2, bases, edited, letters, layer=0)
    for block in model2.model.layers[1:]:
        assert block.calls == 1
        cos, sin = block.seen_pair
        assert cos.shape == (batch, seq, D) and sin.shape == (batch, seq, D)


def test_batched_forward_params_cache_inspects_once_per_block_class(monkeypatch) -> None:
    _downstream_module._FORWARD_PARAMS_CACHE.clear()
    watched = {"CausalAttentionBlock", "PosEmbBlock"}
    counts: dict[str, int] = {}
    real_signature = _downstream_module.inspect.signature

    def _counting_signature(obj, *args, **kwargs):
        owner = getattr(obj, "__self__", None)
        if owner is not None and type(owner).__name__ in watched:
            counts[type(owner).__name__] = counts.get(type(owner).__name__, 0) + 1
        return real_signature(obj, *args, **kwargs)

    monkeypatch.setattr(_downstream_module.inspect, "signature", _counting_signature)
    # Two PosEmbBlock instances (same class) + one CausalAttentionBlock.
    model = TinyModel(
        [TinyBlock(), PosEmbBlock(), PosEmbBlock(), CausalAttentionBlock()],
        norm_weight=_NORM_WEIGHT,
    )
    bases = [_randn(6, D, seed=150 + i) for i in range(3)]
    edited = _randn(3, D, seed=260)
    letters = [(357, 417), (417, 351), (357, 351)]
    rerun_fixed_margins_batched(model, bases, edited, letters, layer=0)
    assert counts == {"PosEmbBlock": 1, "CausalAttentionBlock": 1}
    # Second batched call and a per-item call: no re-inspection.
    rerun_fixed_margins_batched(model, bases, edited, letters, layer=0)
    rerun_fixed_margin(model, bases[0], edited[0], 357, 417, layer=0)
    assert counts == {"PosEmbBlock": 1, "CausalAttentionBlock": 1}


def test_batched_enters_fp32_l2norm_context_once(monkeypatch) -> None:
    import contextlib

    _qwen35_modeling_or_skip()
    real_context = _downstream_module.fp32_l2norm_context
    entries: list[bool] = []

    @contextlib.contextmanager
    def _spying_context():
        entries.append(True)
        with real_context():
            yield

    monkeypatch.setattr(_downstream_module, "fp32_l2norm_context", _spying_context)
    model = _hybrid_batched_model()
    bases = [_randn(6, D, seed=160), _randn(4, D, seed=161), _randn(6, D, seed=162)]
    edited = _randn(3, D, seed=270)
    letters = [(357, 417), (417, 351), (357, 351)]
    margins = rerun_fixed_margins_batched(model, bases, edited, letters, layer=0)
    assert margins.shape == (3,)
    assert len(entries) == 1  # one patch for the whole batched loop (single padded batch)


def test_batched_rejects_bad_inputs() -> None:
    model = _hybrid_batched_model()
    bases = [_randn(6, D, seed=170 + i) for i in range(2)]
    edited = _randn(2, D, seed=280)
    letters = [(357, 417), (417, 351)]
    with pytest.raises(DownstreamError, match="non-empty"):
        rerun_fixed_margins_batched(model, [], edited[:0], [], layer=0)
    with pytest.raises(DownstreamError, match="letter_pairs"):
        rerun_fixed_margins_batched(model, bases, edited, letters[:1], layer=0)
    with pytest.raises(DownstreamError, match="letter_pairs"):
        rerun_fixed_margins_batched(model, bases, edited, [(357,), (417, 351)], layer=0)
    with pytest.raises(DownstreamError, match="edited_rows"):
        rerun_fixed_margins_batched(model, bases, _randn(3, D, seed=281), letters, layer=0)
    with pytest.raises(DownstreamError, match="edited_rows"):
        rerun_fixed_margins_batched(model, bases, _randn(2, D + 1, seed=282), letters, layer=0)
    with pytest.raises(DownstreamError, match="differ"):
        rerun_fixed_margins_batched(model, bases, edited, [(357, 357), (417, 351)], layer=0)
    with pytest.raises(DownstreamError, match="vocabulary"):
        rerun_fixed_margins_batched(model, bases, edited, [(VOCAB, 417), (417, 351)], layer=0)
    with pytest.raises(DownstreamError, match="geometry mismatch"):
        rerun_fixed_margins_batched(
            model, [_randn(6, D + 1, seed=283), bases[1]], edited, letters, layer=0
        )
    bad_edited = edited.clone()
    bad_edited[0, 0] = float("inf")
    with pytest.raises(DownstreamError, match="non-finite"):
        rerun_fixed_margins_batched(model, bases, bad_edited, letters, layer=0)
    with pytest.raises(DownstreamError, match="layer"):
        rerun_fixed_margins_batched(model, bases, edited, letters, layer=4)


def test_real_qwen35_hybrid_batched_margins_and_grads_match_per_item() -> None:
    # Real-class tiny hybrid (transformers 5.12.1): [linear, full, linear,
    # full] FP16 eager; batched Tier-2 (one block loop, [B,T,d], [B,T]
    # rotary ids) vs per-item Tier-2.  Skipped with the FLA fast path,
    # mirroring the A04-01 probe above.
    modeling = _qwen35_modeling_or_skip()
    config_mod = pytest.importorskip(
        "transformers.models.qwen3_5.configuration_qwen3_5",
        reason="transformers Qwen3.5 config unavailable in this test env (batched probe)",
    )
    _fla_chunk = getattr(modeling, "chunk_gated_delta_rule", None)
    if getattr(modeling, "is_fast_path_available", False) or (
        _fla_chunk is not None
        and _fla_chunk is not getattr(modeling, "torch_chunk_gated_delta_rule", None)
    ):
        pytest.skip("FLA fast path present; batched torch-path probe not applicable")

    torch.manual_seed(0)
    config = config_mod.Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        tie_word_embeddings=True,
    )
    model = modeling.Qwen3_5ForCausalLM(config)
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    model = model.to(dtype=torch.float16).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    ids = torch.randint(
        0, 500, (1, 8), generator=torch.Generator().manual_seed(100), dtype=torch.long
    )
    layer = 1
    holder: dict[str, torch.Tensor] = {}

    def _capture_hook(_module, _inputs, output):  # noqa: ANN001
        tensor = output[0] if isinstance(output, tuple) else output
        holder["base"] = tensor.detach().clone()

    handle = model.model.layers[layer].register_forward_hook(_capture_hook)
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    base_full = holder["base"]
    assert tuple(base_full.shape) == (1, 8, 64)

    bases = []
    for i in range(3):
        noise = torch.randn(
            8, 64, generator=torch.Generator().manual_seed(300 + i)
        ) * 0.01
        bases.append((base_full[0].float() + noise).to(torch.float16))
    edited_values = torch.stack(
        [bases[i][-1].float() + 0.05 * (i + 1) for i in range(3)]
    )
    letters = [(357, 417), (417, 351), (351, 417)]

    per_item_margins = []
    per_item_grads = []
    for i in range(3):
        leaf = edited_values[i].clone().requires_grad_(True)
        margin = rerun_fixed_margin(model, bases[i], leaf, letters[i][0], letters[i][1], layer=layer)
        per_item_margins.append(float(margin.detach()))
        margin.backward()
        assert leaf.grad is not None and bool(torch.isfinite(leaf.grad.float()).all())
        per_item_grads.append(leaf.grad.detach().clone())

    edited_leaf = edited_values.clone().requires_grad_(True)
    batched = rerun_fixed_margins_batched(model, bases, edited_leaf, letters, layer=layer)
    assert batched.shape == (3,)
    _batched_gains(batched.detach(), torch.tensor(per_item_margins))
    batched.sum().backward()
    assert edited_leaf.grad is not None and bool(torch.isfinite(edited_leaf.grad.float()).all())
    for i in range(3):
        g_b = edited_leaf.grad.detach()[i].float()
        g_i = per_item_grads[i].float()
        cos = float((g_b @ g_i) / (torch.linalg.vector_norm(g_b) * torch.linalg.vector_norm(g_i)))
        rel = float(
            torch.linalg.vector_norm(g_b - g_i)
            / max(float(torch.linalg.vector_norm(g_b)), float(torch.linalg.vector_norm(g_i)))
        )
        assert cos > 0.999
        assert rel < 0.05
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)


def test_batched_microbatch_slices_match_single_call_and_accumulate_grad() -> None:
    # Freeze v1.5 §13 contract: the batched rerun accepts microbatch-sized
    # subsets of a full step's base list / letter pairs / edited leaf
    # slices (probe v2 + train_das microbatches slice a [16, d] leaf).
    # Margins concatenated over slices and the leaf grad accumulated by
    # per-slice backward must match the single full-batch call.
    model = _hybrid_batched_model()
    seqs = [6, 4, 6, 5, 4, 6]
    bases = [_randn(t, D, seed=300 + i) for i, t in enumerate(seqs)]
    edited_values = _randn(6, D, seed=400)
    letters = [(357, 417), (417, 351), (357, 351), (351, 417), (417, 357), (357, 351)]

    # Reference: single call over all 6 directed items.
    ref_leaf = edited_values.clone().requires_grad_(True)
    ref_margins = rerun_fixed_margins_batched(model, bases, ref_leaf, letters, layer=0)
    ref_margins.sum().backward()
    assert ref_leaf.grad is not None

    # Sliced: microbatches of 4 then 2 directed items (2 pairs, then 1).
    leaf = edited_values.clone().requires_grad_(True)
    sliced_margins: list[torch.Tensor] = []
    for start in (0, 4):
        end = min(start + 4, 6)
        margins = rerun_fixed_margins_batched(
            model, bases[start:end], leaf[start:end], letters[start:end], layer=0
        )
        assert margins.shape == (end - start,)
        sliced_margins.append(margins.detach())
        margins.sum().backward()
    _batched_gains(torch.cat(sliced_margins), ref_margins.detach())
    assert leaf.grad is not None
    assert torch.allclose(leaf.grad.float(), ref_leaf.grad.float(), atol=1e-3)


# ---------------------------------------------------------------------------
# Padded batching (freeze v1.6 §14): ONE right-padded batch per call
# ---------------------------------------------------------------------------


class BatchedCausalBlock(nn.Module):
    """Full-attention toy with the real per-batch mask semantics.

    Adds the full ``[B, 1, T, T]`` additive mask (mirroring
    ``eager_attention_forward``), so padded runs exercise per-row
    key-padding (keys ``>= T_i``) rather than only the causal pattern.
    """

    layer_type = "full_attention"

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.95, 1.1, d))
        self.recorded_mask: torch.Tensor | None = None
        self.recorded_input: torch.Tensor | None = None

    def forward(self, hidden, attention_mask=None):
        self.recorded_mask = None if attention_mask is None else attention_mask.detach().clone()
        self.recorded_input = hidden.detach().clone()
        scores = hidden.float() @ hidden.float().transpose(1, 2)
        if attention_mask is not None:
            scores = scores + attention_mask.float()[:, 0]  # [B,1,T,T] -> [B,T,T]
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ hidden.float()).to(hidden.dtype)
        return out * self.scale


class BatchedLinearRecurrenceBlock(nn.Module):
    """Linear-attention toy: GDN-style zeroing + causal recurrence.

    Zeroes pad rows via the 2-D ``[B, T]`` padding mask (the
    ``apply_mask_to_padding_states`` contract), then runs
    ``state_t = scale * x_t + 0.5 * state_{t-1}`` -- causal, so pad
    rows (right of every real position) cannot affect real outputs.
    """

    layer_type = "linear_attention"

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.9, 1.05, d))
        self.seen_mask: torch.Tensor | None = None
        self.recorded_input: torch.Tensor | None = None

    def forward(self, hidden, attention_mask=None):
        self.recorded_input = hidden.detach().clone()
        self.seen_mask = None if attention_mask is None else attention_mask.detach().clone()
        x = hidden.float()
        if attention_mask is not None:
            x = x * attention_mask.float()[:, :, None]
        state = torch.zeros(x.shape[0], x.shape[2], dtype=x.dtype, device=x.device)
        outs = []
        for t in range(int(x.shape[1])):
            state = x[:, t] * self.scale + 0.5 * state
            outs.append(state)
        return torch.stack(outs, dim=1).to(hidden.dtype)


def _padded_hybrid_model() -> TinyModel:
    """Downstream toy exercising every padded mask form at once."""

    blocks: list[nn.Module] = [
        TinyBlock(),
        BatchedLinearRecurrenceBlock(),
        BatchedCausalBlock(),
        PosEmbBlock(),
        BatchedLinearRecurrenceBlock(),
    ]
    return TinyModel(blocks, norm_weight=_NORM_WEIGHT)


def _expected_padded_causal_mask(seqs, dtype=torch.float16) -> torch.Tensor:
    batch, t_max = len(seqs), max(seqs)
    query = torch.arange(t_max).reshape(1, t_max, 1)
    key = torch.arange(t_max).reshape(1, 1, t_max)
    lengths = torch.tensor(seqs).reshape(batch, 1, 1)
    allowed = (key <= query) & (key < lengths)
    mask = torch.zeros(batch, 1, t_max, t_max, dtype=dtype)
    return mask.masked_fill(~allowed.unsqueeze(1), torch.finfo(dtype).min)


def _assert_grads_close(grad_batched, grad_per_item) -> None:
    for i in range(int(grad_batched.shape[0])):
        g_b = grad_batched.detach()[i].float()
        g_i = grad_per_item[i].float()
        cos = float((g_b @ g_i) / (torch.linalg.vector_norm(g_b) * torch.linalg.vector_norm(g_i)))
        rel = float(
            torch.linalg.vector_norm(g_b - g_i)
            / max(float(torch.linalg.vector_norm(g_b)), float(torch.linalg.vector_norm(g_i)))
        )
        assert cos > 0.999
        assert rel < 0.05


def test_padded_batched_margins_and_grads_match_per_item_var_T() -> None:
    model = _padded_hybrid_model()
    seqs = [3, 7, 5, 7, 4]  # first item shortest: per-row masks must differ
    bases = [_randn(t, D, seed=500 + i) for i, t in enumerate(seqs)]
    letters = [(357, 417), (417, 351), (357, 351), (351, 417), (417, 357)]
    edited_leaf = _randn(len(seqs), D, seed=600).detach().requires_grad_(True)

    counts = {i: 0 for i in range(len(model.model.layers))}

    def _make_hook(idx):
        def _hook(_mod, _inp, _out):
            counts[idx] += 1

        return _hook

    handles = [
        block.register_forward_hook(_make_hook(i)) for i, block in enumerate(model.model.layers)
    ]
    try:
        batched = rerun_fixed_margins_batched(model, bases, edited_leaf, letters, layer=0)
    finally:
        for handle in handles:
            handle.remove()
    # ONE padded block loop for the whole variable-T batch (v1.6 §14).
    assert counts[0] == 0
    assert all(counts[i] == 1 for i in (1, 2, 3, 4))

    # Padded kwargs: causal AND key-padding [B,1,T_max,T_max] additive;
    # linear padding [B,T_max] 1-real/0-pad; real position_embeddings.
    causal_seen = model.model.layers[2].recorded_mask
    assert causal_seen is not None
    assert torch.equal(causal_seen, _expected_padded_causal_mask(seqs))
    expected_padding = (
        torch.arange(max(seqs)).unsqueeze(0) < torch.tensor(seqs).unsqueeze(1)
    ).long()
    for idx in (1, 4):
        seen = model.model.layers[idx].seen_mask
        assert seen is not None and seen.dtype == torch.long
        assert torch.equal(seen, expected_padding)
    assert model.model.layers[3].saw_position_embeddings

    per_item_margins = []
    per_item_grads = []
    for i in range(len(seqs)):
        leaf = edited_leaf.detach()[i].clone().requires_grad_(True)
        margin = rerun_fixed_margin(model, bases[i], leaf, letters[i][0], letters[i][1], layer=0)
        per_item_margins.append(margin.detach())
        margin.backward()
        assert leaf.grad is not None
        per_item_grads.append(leaf.grad.detach().clone())
    _batched_gains(batched.detach(), torch.stack(per_item_margins))

    batched.sum().backward()
    assert edited_leaf.grad is not None
    _assert_grads_close(edited_leaf.grad, per_item_grads)


def test_padded_final_position_gather_and_edited_row_placement() -> None:
    model = _padded_hybrid_model()
    seqs = [1, 6, 3]  # differing T per item, incl. the T=1 edge
    bases = [_randn(t, D, seed=520 + i) for i, t in enumerate(seqs)]
    edited = _randn(len(seqs), D, seed=620)
    letters = [(357, 417), (417, 351), (357, 351)]

    batched = rerun_fixed_margins_batched(model, bases, edited, letters, layer=0)

    # The first downstream block sees the padded stack: edited row at
    # each item's OWN final position T_i-1, base rows before it, zeros
    # in every pad row (nothing edited at T_max-1 for shorter items).
    recorded = model.model.layers[1].recorded_input
    assert recorded is not None and recorded.shape == (len(seqs), max(seqs), D)
    for i, t in enumerate(seqs):
        assert torch.equal(recorded[i, : t - 1], bases[i].to(torch.float16)[: t - 1])
        assert torch.equal(recorded[i, t - 1], edited[i].to(torch.float16))
        assert torch.equal(recorded[i, t:], torch.zeros(max(seqs) - t, D, dtype=torch.float16))

    # Gather at T_i-1 (not T_max-1): margins match the per-item rerun,
    # which reads each item's own final row with no padding at all.
    per_item = torch.stack(
        [
            rerun_fixed_margin(model, bases[i], edited[i], letters[i][0], letters[i][1], layer=0)
            for i in range(len(seqs))
        ]
    )
    _batched_gains(batched.detach(), per_item)


class _IdentityLinearBlock(nn.Module):
    """Elementwise linear toy (clean counterpart of the poison block)."""

    layer_type = "linear_attention"

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.9, 1.05, d))
        self.seen_mask: torch.Tensor | None = None

    def forward(self, hidden, attention_mask=None):
        self.seen_mask = None if attention_mask is None else attention_mask.detach().clone()
        return hidden * self.scale


class _PadPoisonLinearBlock(nn.Module):
    """Poisons pad rows with a large constant (real rows untouched)."""

    layer_type = "linear_attention"

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.9, 1.05, d))
        self.seen_mask: torch.Tensor | None = None

    def forward(self, hidden, attention_mask=None):
        self.seen_mask = None if attention_mask is None else attention_mask.detach().clone()
        out = hidden * self.scale
        if attention_mask is not None:
            pad = (attention_mask == 0).float()[:, :, None]
            out = out + pad.to(dtype=out.dtype) * 8.0
        return out


def _leak_model(poison: bool) -> TinyModel:
    first = _PadPoisonLinearBlock() if poison else _IdentityLinearBlock()
    blocks: list[nn.Module] = [
        TinyBlock(),
        first,
        BatchedCausalBlock(),
        BatchedLinearRecurrenceBlock(),
    ]
    return TinyModel(blocks, norm_weight=_NORM_WEIGHT)


def test_padded_mask_leak_pad_values_do_not_affect_real_margins() -> None:
    seqs = [4, 7, 5]
    bases = [_randn(t, D, seed=540 + i) for i, t in enumerate(seqs)]
    letters = [(357, 417), (417, 351), (357, 351)]
    edited_values = _randn(len(seqs), D, seed=640)

    clean = _leak_model(poison=False)
    clean_leaf = edited_values.clone().requires_grad_(True)
    clean_margins = rerun_fixed_margins_batched(clean, bases, clean_leaf, letters, layer=0)
    clean_causal_input = clean.model.layers[2].recorded_input.clone()

    poison = _leak_model(poison=True)
    poison_leaf = edited_values.clone().requires_grad_(True)
    poison_margins = rerun_fixed_margins_batched(poison, bases, poison_leaf, letters, layer=0)
    poison_causal_input = poison.model.layers[2].recorded_input.clone()

    # Non-vacuous: pad rows really carry 8.0 (vs 0 clean) into the
    # causal block, i.e. pad token values were changed mid-stream.
    for i, t in enumerate(seqs):
        if t < max(seqs):
            assert bool((poison_causal_input[i, t:] == 8.0).all())
            assert bool((clean_causal_input[i, t:] == 0).all())

    # Real margins (and edited-row grads) are unchanged by pad values:
    # causal+key-padding masks keep pad keys out of real queries, and
    # the linear recurrence zeroes pads / runs causally after them.
    _batched_gains(poison_margins.detach(), clean_margins.detach())
    clean_margins.sum().backward()
    poison_margins.sum().backward()
    assert clean_leaf.grad is not None and poison_leaf.grad is not None
    _assert_grads_close(poison_leaf.grad, [clean_leaf.grad.detach()[i] for i in range(len(seqs))])

    # And the poisoned padded margins still equal the unpadded per-item
    # reruns on the same (poison-capable) model.
    per_item = torch.stack(
        [
            rerun_fixed_margin(
                poison, bases[i], edited_values[i], letters[i][0], letters[i][1], layer=0
            )
            for i in range(len(seqs))
        ]
    )
    _batched_gains(poison_margins.detach(), per_item)


def test_padded_real_qwen35_hybrid_var_T_margins_and_grads_match_per_item() -> None:
    # Real-class tiny hybrid (transformers 5.12.1): [linear, full,
    # linear, full] FP16 eager, variable T per item.  ONE padded batch
    # (right pads + causal/key-padding + GDN padding masks, gather at
    # each T_i-1) vs per-item reruns.  Skipped with the FLA fast path,
    # mirroring the A04-01 probe above.
    modeling = _qwen35_modeling_or_skip()
    config_mod = pytest.importorskip(
        "transformers.models.qwen3_5.configuration_qwen3_5",
        reason="transformers Qwen3.5 config unavailable in this test env (padded probe)",
    )
    _fla_chunk = getattr(modeling, "chunk_gated_delta_rule", None)
    if getattr(modeling, "is_fast_path_available", False) or (
        _fla_chunk is not None
        and _fla_chunk is not getattr(modeling, "torch_chunk_gated_delta_rule", None)
    ):
        pytest.skip("FLA fast path present; padded torch-path probe not applicable")

    torch.manual_seed(0)
    config = config_mod.Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        tie_word_embeddings=True,
    )
    model = modeling.Qwen3_5ForCausalLM(config)
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    model = model.to(dtype=torch.float16).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    ids = torch.randint(
        0, 500, (1, 8), generator=torch.Generator().manual_seed(100), dtype=torch.long
    )
    layer = 1
    holder: dict[str, torch.Tensor] = {}

    def _capture_hook(_module, _inputs, output):  # noqa: ANN001
        tensor = output[0] if isinstance(output, tuple) else output
        holder["base"] = tensor.detach().clone()

    handle = model.model.layers[layer].register_forward_hook(_capture_hook)
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    base_full = holder["base"]
    assert tuple(base_full.shape) == (1, 8, 64)

    seqs = [5, 8, 6, 8]  # first item shortest: its pads span the most rows
    bases = []
    for i, t in enumerate(seqs):
        noise = torch.randn(
            t, 64, generator=torch.Generator().manual_seed(700 + i)
        ) * 0.01
        bases.append((base_full[0, :t].float() + noise).to(torch.float16))
    edited_values = torch.stack(
        [bases[i][-1].float() + 0.05 * (i + 1) for i in range(len(seqs))]
    )
    letters = [(357, 417), (417, 351), (351, 417), (417, 357)]

    per_item_margins = []
    per_item_grads = []
    for i in range(len(seqs)):
        leaf = edited_values[i].clone().requires_grad_(True)
        margin = rerun_fixed_margin(
            model, bases[i], leaf, letters[i][0], letters[i][1], layer=layer
        )
        per_item_margins.append(float(margin.detach()))
        margin.backward()
        assert leaf.grad is not None and bool(torch.isfinite(leaf.grad.float()).all())
        per_item_grads.append(leaf.grad.detach().clone())

    counts = {i: 0 for i in range(len(model.model.layers))}

    def _count_hook(idx):
        def _hook(_mod, _inp, _out):
            counts[idx] += 1

        return _hook

    handles = [
        block.register_forward_hook(_count_hook(i)) for i, block in enumerate(model.model.layers)
    ]
    edited_leaf = edited_values.clone().requires_grad_(True)
    try:
        batched = rerun_fixed_margins_batched(model, bases, edited_leaf, letters, layer=layer)
    finally:
        for h in handles:
            h.remove()
    assert batched.shape == (len(seqs),)
    # One padded block loop: each downstream block ran exactly once.
    assert counts[0] == 0 and counts[layer] == 0
    assert all(counts[i] == 1 for i in (2, 3))
    _batched_gains(batched.detach(), torch.tensor(per_item_margins))
    batched.sum().backward()
    assert edited_leaf.grad is not None and bool(torch.isfinite(edited_leaf.grad.float()).all())
    _assert_grads_close(edited_leaf.grad, per_item_grads)
    assert all(len(block._forward_hooks) == 0 for block in model.model.layers)
