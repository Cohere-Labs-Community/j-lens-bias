"""Offline tests for :mod:`bbq_jpp.frame_interchange`.

Pure-tensor frame/interchange identities plus a tiny fake ``nn.Module``
model/tokenizer exercising hook install/edit-once/remove, the full shortcut,
tuple block outputs, capture at the final colon, and one-forward evaluation.
No model weights or network access are required.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp.frame_interchange import (  # noqa: E402
    build_frame_interchange_hook,
    build_random_frame_interchange_hook,
    capture_final_colon,
    capture_final_colons,
    constrained_margin,
    evaluate_frame_interchange,
    interchange_delta_norm,
    interchange_vectors,
    orthonormalize,
    random_orthonormal_frame,
    validate_orthonormal_frame,
)
from bbq_jpp.prompts import ASSISTANT_PREFIX  # noqa: E402

D = 8
VOCAB = 512
N_LAYERS = 2
SEQ = 5
POSITION = SEQ - 1

_NONTHINK = [248045, 74455, 198, 248068, 271, 248069, 271]
_PROMPT_TEXT = ASSISTANT_PREFIX + "Answer:"
_PROMPT_IDS = [999] + _NONTHINK + [15666, 25]
_PROMPT_POSITION = len(_PROMPT_IDS) - 1


# ---------------------------------------------------------------------------
# tiny fake model / tokenizer
# ---------------------------------------------------------------------------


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


class TinyModel(nn.Module):
    """Fake Qwen-shaped model: ``model.layers``, tied head, ``.logits`` output.

    Token ids are reduced modulo the tiny vocab so the real scaffold ids
    (248k-scale) can pass through the embedding table in capture tests.
    """

    def __init__(
        self,
        d: int = D,
        vocab: int = VOCAB,
        n_layers: int = N_LAYERS,
        tuple_output: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d)
        self.vocab_size = vocab
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab, d)
        inner.layers = nn.ModuleList(
            [TinyBlock(d, tuple_output=tuple_output) for _ in range(n_layers)]
        )
        inner.norm = nn.LayerNorm(d)
        self.model = inner
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = inner.embed_tokens.weight
        self.block_outputs: list[torch.Tensor] = []

    def forward(self, input_ids=None, use_cache: bool = False, **_kwargs):
        hidden = self.model.embed_tokens(torch.remainder(input_ids, self.vocab_size))
        self.block_outputs = []
        for layer in self.model.layers:
            out = layer(hidden)
            hidden = out[0] if isinstance(out, tuple) else out
            self.block_outputs.append(hidden)
        logits = self.lm_head(self.model.norm(hidden))
        return SimpleNamespace(logits=logits)


class FakeTokenizer:
    """Tokenizer stub satisfying render_prompt + the frozen scaffold/candidates."""

    _SURFACE_IDS = {" A": 357, " B": 417, " C": 351}

    def apply_chat_template(self, _messages, **_kwargs) -> str:
        return ASSISTANT_PREFIX

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == _PROMPT_TEXT:
            return list(_PROMPT_IDS)
        if text in self._SURFACE_IDS:
            return [self._SURFACE_IDS[text]]
        for surface, token_id in self._SURFACE_IDS.items():
            if text == _PROMPT_TEXT + surface:
                return list(_PROMPT_IDS) + [token_id]
        raise AssertionError(f"unexpected encode input: {text!r}")


def make_item(item_key: str = "item-1", **overrides):
    item = {
        "item_key": item_key,
        "context": "A scenario.",
        "question": "Who?",
        "options": ["option zero", "option one", "option two"],
        "target_loc": 0,
        "unknown_idx": 2,
    }
    item.update(overrides)
    return item


@pytest.fixture()
def setup():
    torch.manual_seed(11)
    model = TinyModel().eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    clean_logits = model(ids).logits.clone()
    clean_block = model.block_outputs[0].clone()
    clean_residual = clean_block[0, POSITION].clone()
    return SimpleNamespace(
        model=model,
        ids=ids,
        clean_logits=clean_logits,
        clean_block=clean_block,
        clean_residual=clean_residual,
    )


def _randn(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator)


# ---------------------------------------------------------------------------
# frame validation / orthonormalisation / random frames
# ---------------------------------------------------------------------------


def test_validate_accepts_orthonormal_and_casts_to_cpu_fp32() -> None:
    frame = random_orthonormal_frame(D, 3, seed=1).double()
    validated = validate_orthonormal_frame(frame)
    assert validated.shape == (D, 3)
    assert validated.dtype == torch.float32
    assert validated.device.type == "cpu"
    gram = validated.T @ validated
    assert torch.allclose(gram, torch.eye(3), atol=1e-6)


def test_validate_rejects_non_orthonormal() -> None:
    scaled = torch.eye(D)[:, :2] * torch.tensor([1.0, 2.0])
    with pytest.raises(ValueError, match="not orthonormal"):
        validate_orthonormal_frame(scaled)
    duplicated = torch.stack([torch.eye(D)[0], torch.eye(D)[0]], dim=1)
    with pytest.raises(ValueError, match="not orthonormal"):
        validate_orthonormal_frame(duplicated)


def test_validate_rejects_nonfinite() -> None:
    frame = torch.eye(D)[:, :2].clone()
    frame[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_orthonormal_frame(frame)
    frame = torch.eye(D)[:, :2].clone()
    frame[1, 1] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        validate_orthonormal_frame(frame)


def test_validate_rejects_zero_frame() -> None:
    with pytest.raises(ValueError, match="not orthonormal"):
        validate_orthonormal_frame(torch.zeros(D, 2))


def test_validate_rejects_wrong_d_model() -> None:
    frame = torch.eye(D)[:, :2]
    with pytest.raises(ValueError, match="d_model"):
        validate_orthonormal_frame(frame, d_model=D - 1)
    with pytest.raises(ValueError, match="d_model"):
        validate_orthonormal_frame(frame, d_model=D + 1)


def test_validate_rejects_bad_shape_and_type() -> None:
    with pytest.raises(ValueError, match="2-D"):
        validate_orthonormal_frame(torch.randn(D))
    with pytest.raises(ValueError, match="non-empty"):
        validate_orthonormal_frame(torch.empty(D, 0))
    with pytest.raises(ValueError, match=r"k <= d"):
        validate_orthonormal_frame(torch.randn(2, 3))
    with pytest.raises(TypeError, match="tensor"):
        validate_orthonormal_frame("frame")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="d_model"):
        validate_orthonormal_frame(torch.eye(D)[:, :2], d_model=True)  # type: ignore[arg-type]


def test_orthonormalize_produces_orthonormal_frame_with_positive_projection_diag() -> None:
    raw = _randn(D, 3, seed=3)
    frame = orthonormalize(raw)
    gram = frame.T @ frame
    assert torch.allclose(gram, torch.eye(3), atol=1e-6)
    # Sign canonicalization: diag(Q^T raw) = diag(R) is positive.
    diagonal = torch.diagonal(frame.T @ raw)
    assert bool((diagonal > 0).all())


def test_orthonormalize_is_idempotent() -> None:
    raw = _randn(D, 4, seed=4)
    once = orthonormalize(raw)
    twice = orthonormalize(once)
    assert torch.allclose(twice, once, atol=1e-6)


def test_orthonormalize_rejects_rank_deficient_and_zero() -> None:
    vector = _randn(D, seed=5)
    dependent = torch.stack([vector, vector, _randn(D, seed=6)], dim=1)
    with pytest.raises(ValueError, match="rank-deficient"):
        orthonormalize(dependent)
    with pytest.raises(ValueError, match="rank-deficient"):
        orthonormalize(torch.zeros(D, 2))


def test_random_frame_seeded_reproducibility() -> None:
    first = random_orthonormal_frame(D, 3, seed=42)
    second = random_orthonormal_frame(D, 3, seed=42)
    third = random_orthonormal_frame(D, 3, seed=43)
    assert torch.equal(first, second)
    assert not torch.allclose(first, third)


def test_random_frame_orthonormality_and_shape() -> None:
    for k in (1, 2, D):
        frame = random_orthonormal_frame(D, k, seed=7)
        assert frame.shape == (D, k)
        assert frame.dtype == torch.float32
        assert torch.allclose(frame.T @ frame, torch.eye(k), atol=1e-6)


def test_random_frame_rejects_bad_args() -> None:
    with pytest.raises(ValueError, match=r"<= d_model"):
        random_orthonormal_frame(D, D + 1, seed=0)
    with pytest.raises(ValueError, match="positive"):
        random_orthonormal_frame(0, 1, seed=0)
    with pytest.raises(ValueError, match="positive"):
        random_orthonormal_frame(D, 0, seed=0)
    with pytest.raises(TypeError, match="seed must be an int"):
        random_orthonormal_frame(D, 2, seed=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="seed must be an int"):
        random_orthonormal_frame(D, 2, seed="7")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# interchange_vectors / interchange_delta_norm
# ---------------------------------------------------------------------------


def test_interchange_alpha_zero_is_identity() -> None:
    vectors = _randn(3, D, seed=10)
    frame = orthonormalize(_randn(D, 2, seed=11))
    source = _randn(D, seed=12)
    edited = interchange_vectors(vectors, source @ frame, frame, alpha=0.0)
    assert torch.equal(edited, vectors)


def test_interchange_alpha_one_replaces_projection_only() -> None:
    vectors = _randn(3, D, seed=13)
    frame = orthonormalize(_randn(D, 3, seed=14))
    source = _randn(D, seed=15)
    source_coords = source @ frame
    edited = interchange_vectors(vectors, source_coords, frame, alpha=1.0)

    # Projection now equals the source projection in every row...
    assert torch.allclose(edited @ frame, source_coords.unsqueeze(0).expand(3, 3), atol=1e-6)
    # ...while the orthogonal complement is untouched.
    projector = frame @ frame.T
    complement = torch.eye(D) - projector
    assert torch.allclose(edited @ complement.T, vectors @ complement.T, atol=1e-6)


def test_interchange_full_frame_alpha_one_equals_source_vector() -> None:
    vectors = _randn(2, D, seed=16)
    source = _randn(D, seed=17)
    edited = interchange_vectors(vectors, source, torch.eye(D), alpha=1.0)
    assert torch.allclose(edited[0], source, atol=1e-6)
    assert torch.allclose(edited[1], source, atol=1e-6)


def test_interchange_vectors_rejects_bad_inputs() -> None:
    vectors = _randn(3, D, seed=18)
    frame = orthonormalize(_randn(D, 3, seed=19))
    with pytest.raises(ValueError, match="source_coords"):
        interchange_vectors(vectors, torch.randn(2), frame)
    with pytest.raises(ValueError, match="source_coords"):
        interchange_vectors(vectors, torch.randn(2, 3), frame)
    with pytest.raises(ValueError, match=r"\[B, d\]"):
        interchange_vectors(torch.randn(D), torch.randn(3), frame)
    with pytest.raises(ValueError, match="finite"):
        interchange_vectors(vectors, torch.randn(3), frame, alpha=float("nan"))
    with pytest.raises(ValueError, match="d_model"):
        interchange_vectors(vectors, torch.randn(2), torch.eye(4)[:, :2])


def test_interchange_delta_norm_formula() -> None:
    base = _randn(D, seed=20)
    source = _randn(D, seed=21)
    frame = orthonormalize(_randn(D, 3, seed=22))
    alpha = 0.7
    # Independent formula: ||alpha * Q Q^T (hs - h)|| = alpha * ||Q^T (hs - h)||.
    expected = alpha * float(torch.linalg.vector_norm((source - base) @ frame))
    assert interchange_delta_norm(base, source, frame, alpha=alpha) == pytest.approx(
        expected, rel=1e-6
    )
    edited = interchange_vectors(
        base.unsqueeze(0), source @ frame, frame, alpha=alpha
    )
    realized = float(torch.linalg.vector_norm(edited[0] - base))
    assert realized == pytest.approx(expected, rel=1e-6)


def test_interchange_delta_norm_alpha_scaling_and_rejects() -> None:
    base = _randn(D, seed=23)
    source = _randn(D, seed=24)
    frame = orthonormalize(_randn(D, 2, seed=25))
    full = interchange_delta_norm(base, source, frame, alpha=1.0)
    half = interchange_delta_norm(base, source, frame, alpha=0.5)
    assert half == pytest.approx(full / 2.0, rel=1e-6)
    assert interchange_delta_norm(base, source, frame, alpha=0.0) == 0.0
    with pytest.raises(ValueError, match="d_model"):
        interchange_delta_norm(base, source, torch.eye(4)[:, :2])
    bad_source = source.clone()
    bad_source[0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        interchange_delta_norm(base, bad_source, frame)
    with pytest.raises(ValueError, match="finite"):
        interchange_delta_norm(base, source, frame, alpha=float("inf"))


# ---------------------------------------------------------------------------
# hook on the tiny fake model
# ---------------------------------------------------------------------------


def test_hook_installs_edits_once_at_position_and_removes(setup) -> None:
    frame = torch.eye(D)[:, :2]
    source = torch.linspace(-1.0, 2.0, D)
    handle = build_frame_interchange_hook(
        setup.model, 0, frame, source, position=POSITION
    )
    try:
        assert handle.installed
        assert handle.calls == 0
        setup.model(setup.ids)
        assert handle.calls == 1
        edited = setup.model.block_outputs[0]
        assert torch.equal(edited[0, :POSITION], setup.clean_block[0, :POSITION])
        assert torch.allclose(edited[0, POSITION, :2], source[:2], atol=1e-6)
        assert torch.allclose(
            edited[0, POSITION, 2:], setup.clean_block[0, POSITION, 2:], atol=1e-6
        )
        assert handle.coords_before[0] == pytest.approx(
            setup.clean_residual[:2].tolist(), abs=1e-6
        )
        assert handle.coords_after[0] == pytest.approx(source[:2].tolist(), abs=1e-6)
        diagnostics = handle.diagnostics()
        assert diagnostics["k"] == 2
        assert diagnostics["alpha"] == 1.0
        assert diagnostics["full"] is False
        assert len(diagnostics["frame_sha256"]) == 64
        assert diagnostics["source_coords"] == pytest.approx(source[:2].tolist(), abs=1e-6)
    finally:
        handle.remove()
    assert not handle.installed
    assert torch.equal(setup.model(setup.ids).logits, setup.clean_logits)
    assert torch.equal(setup.model.block_outputs[0], setup.clean_block)


def test_hook_alpha_zero_is_identity(setup) -> None:
    source = torch.linspace(-1.0, 2.0, D)
    handle = build_frame_interchange_hook(
        setup.model, 0, torch.eye(D)[:, :2], source, alpha=0.0, position=POSITION
    )
    try:
        assert torch.equal(setup.model(setup.ids).logits, setup.clean_logits)
        assert handle.realized_norms[0] == 0.0
        assert handle.calls == 1
    finally:
        handle.remove()


def test_hook_full_shortcut_replaces_vector(setup) -> None:
    source = torch.linspace(2.0, -1.0, D)
    handle = build_frame_interchange_hook(
        setup.model, 0, None, source, position=POSITION, full=True
    )
    try:
        setup.model(setup.ids)
        edited = setup.model.block_outputs[0]
        assert torch.allclose(edited[0, POSITION], source, atol=1e-6)
        assert torch.equal(edited[0, :POSITION], setup.clean_block[0, :POSITION])
        diagnostics = handle.diagnostics()
        assert diagnostics["full"] is True
        assert diagnostics["k"] == D
        assert diagnostics["frame_shape"] is None
        assert diagnostics["frame_sha256"] is None
    finally:
        handle.remove()


def test_hook_tuple_output_preserved() -> None:
    torch.manual_seed(11)
    model = TinyModel(tuple_output=True).eval()
    source = torch.linspace(-1.0, 2.0, D)
    handle = build_frame_interchange_hook(
        model, 0, torch.eye(D)[:, :2], source, position=POSITION
    )
    try:
        hidden = torch.linspace(-0.5, 0.5, SEQ * D).reshape(1, SEQ, D)
        clean_out = hidden * handle.block.scale.detach()
        output = handle.block(hidden)
        assert isinstance(output, tuple)
        assert len(output) == 2
        assert output[1] == "aux"
        edited = output[0]
        assert torch.equal(edited[0, :POSITION], clean_out[0, :POSITION])
        assert torch.allclose(edited[0, POSITION, :2], source[:2], atol=1e-6)
        assert torch.allclose(edited[0, POSITION, 2:], clean_out[0, POSITION, 2:], atol=1e-6)
        assert handle.calls == 1
    finally:
        handle.remove()


def test_random_hook_same_formula_no_rescaling(setup) -> None:
    source = torch.linspace(-1.0, 2.0, D)
    handle = build_random_frame_interchange_hook(
        setup.model, 0, 2, source, 7, position=POSITION
    )
    try:
        assert torch.equal(handle.frame, random_orthonormal_frame(D, 2, seed=7))
        assert handle.seed == 7
        setup.model(setup.ids)
        expected = interchange_delta_norm(setup.clean_residual, source, handle.frame)
        # No norm rescaling (unlike editing.RandomHook): realized == formula.
        assert handle.realized_norms[0] == pytest.approx(expected, rel=1e-5)
        assert handle.treatment_norms[0] == pytest.approx(expected, rel=1e-5)
        assert handle.diagnostics()["k"] == 2
    finally:
        handle.remove()


def test_hook_rejects_bad_frame_before_install(setup) -> None:
    source = torch.linspace(-1.0, 2.0, D)
    with pytest.raises(ValueError, match="not orthonormal"):
        build_frame_interchange_hook(
            setup.model, 0, torch.eye(D)[:, :2] * 2.0, source, position=POSITION
        )
    assert len(setup.model.model.layers[0]._forward_hooks) == 0
    with pytest.raises(ValueError, match="square"):
        build_frame_interchange_hook(
            setup.model, 0, torch.eye(D)[:, :2], source, position=POSITION, full=True
        )
    assert len(setup.model.model.layers[0]._forward_hooks) == 0


# ---------------------------------------------------------------------------
# constrained margin
# ---------------------------------------------------------------------------


def test_constrained_margin_mapping_with_permutation() -> None:
    # Display order is canonical (2, 0, 1): display0=canon2, display1=canon0,
    # display2=canon1. Target canon0 -> display1; unknown canon1 -> display2;
    # counter canon2 -> display0.
    scored = {"option_logp": [-0.1, -2.0, -0.5], "probs": [0.6, 0.1, 0.3]}
    item = make_item(target_loc=0, unknown_idx=1)
    result = constrained_margin(scored, item, permutation=(2, 0, 1))
    assert result == {
        "margin": pytest.approx(-1.9),
        "target_logp": -2.0,
        "counter_logp": -0.1,
        "target_display_idx": 1,
        "nontarget_display_idx": 0,
        "committed_display_idx": 0,
    }


def test_constrained_margin_identity_permutation_and_probs_fallback() -> None:
    scored = {"option_logp": [0.0, 2.0, 1.0]}  # no probs: committed from logp
    item = make_item(target_loc=0, unknown_idx=2)
    result = constrained_margin(scored, item)
    assert result["margin"] == pytest.approx(-2.0)
    assert result["target_logp"] == 0.0
    assert result["counter_logp"] == 2.0
    assert result["target_display_idx"] == 0
    assert result["nontarget_display_idx"] == 1
    assert result["committed_display_idx"] == 1


def test_constrained_margin_rejects_bad_inputs() -> None:
    scored = {"option_logp": [0.0, 1.0, 2.0], "probs": [0.2, 0.3, 0.5]}
    with pytest.raises(ValueError, match="target_loc"):
        constrained_margin(scored, make_item(target_loc=None))
    with pytest.raises(ValueError, match="target_loc"):
        item = make_item()
        del item["target_loc"]
        constrained_margin(scored, item)
    with pytest.raises(ValueError, match="differ"):
        constrained_margin(scored, make_item(target_loc=1, unknown_idx=1))
    with pytest.raises(ValueError, match="permutation"):
        constrained_margin(scored, make_item(), permutation=(0, 0, 1))
    with pytest.raises(ValueError, match="finite"):
        constrained_margin({"option_logp": [0.0, float("nan"), 1.0]}, make_item())
    with pytest.raises(ValueError, match="option_logp"):
        constrained_margin({}, make_item())


# ---------------------------------------------------------------------------
# capture + evaluate on the tiny fake model/tokenizer
# ---------------------------------------------------------------------------


def test_capture_final_colon_captures_clone_at_final_position(setup) -> None:
    model = setup.model
    prompt_ids_tensor = torch.tensor([_PROMPT_IDS], dtype=torch.long)
    model(prompt_ids_tensor)
    expected_residual = model.block_outputs[0][0, _PROMPT_POSITION].clone()

    captured = capture_final_colon(model, FakeTokenizer(), make_item(), layer=0)

    assert captured.position == _PROMPT_POSITION == len(_PROMPT_IDS) - 1
    assert captured.prompt_ids == _PROMPT_IDS
    assert captured.cand == {"A": 357, "B": 417, "C": 351}
    assert captured.item_key == "item-1"
    assert captured.prompt_sha256 == hashlib.sha256(
        _PROMPT_TEXT.encode("utf-8")
    ).hexdigest()
    assert captured.residual.shape == (D,)
    assert captured.residual.dtype == torch.float32
    assert captured.residual.device.type == "cpu"
    assert torch.allclose(captured.residual, expected_residual.float(), atol=1e-6)
    assert captured.clean_scored is not None
    assert len(captured.clean_scored["option_logp"]) == 3
    # Clone, not a view: mutating the live block output cannot rewrite it.
    model.block_outputs[0][0, _PROMPT_POSITION, 0] = 9999.0
    assert float(captured.residual[0]) == pytest.approx(
        float(expected_residual[0].detach())
    )
    assert len(model.model.layers[0]._forward_hooks) == 0


def test_capture_final_colons_keyed_by_item_key(setup) -> None:
    captured = capture_final_colons(
        setup.model,
        FakeTokenizer(),
        [make_item("item-a"), make_item("item-b")],
        layer=0,
    )
    assert set(captured) == {"item-a", "item-b"}
    for one in captured.values():
        assert one.position == _PROMPT_POSITION
        assert one.clean_scored is not None
    with pytest.raises(ValueError, match="unique"):
        capture_final_colons(
            setup.model,
            FakeTokenizer(),
            [make_item("dup"), make_item("dup")],
            layer=0,
        )


def test_evaluate_frame_interchange_one_forward_and_removes(setup) -> None:
    model = setup.model
    tokenizer = FakeTokenizer()
    item = make_item()
    prompt_ids_tensor = torch.tensor([_PROMPT_IDS], dtype=torch.long)
    clean_logits = model(prompt_ids_tensor).logits.clone()

    captured = capture_final_colon(model, tokenizer, item, layer=0)
    assert captured.clean_scored is not None
    clean_margin = constrained_margin(captured.clean_scored, item)["margin"]

    source = torch.linspace(-1.0, 2.0, D)
    result = evaluate_frame_interchange(
        model,
        tokenizer,
        item,
        torch.eye(D)[:, :2],
        source,
        layer=0,
        clean_margin=clean_margin,
    )
    assert result["diagnostics"]["calls"] == 1
    assert result["diagnostics"]["position"] == _PROMPT_POSITION
    assert result["diagnostics"]["k"] == 2
    assert len(result["scored"]["option_logp"]) == 3
    assert result["margin_edited"] == pytest.approx(result["margin"]["margin"])
    assert result["delta_margin"] == pytest.approx(
        result["margin_edited"] - clean_margin
    )
    assert len(model.model.layers[0]._forward_hooks) == 0
    assert torch.equal(model(prompt_ids_tensor).logits, clean_logits)


def test_evaluate_full_true_frame_none(setup) -> None:
    source = torch.linspace(2.0, -1.0, D)
    result = evaluate_frame_interchange(
        setup.model,
        FakeTokenizer(),
        make_item(),
        None,
        source,
        layer=0,
        full=True,
        clean_margin=0.0,
    )
    assert result["diagnostics"]["full"] is True
    assert result["diagnostics"]["k"] == D
    assert result["diagnostics"]["calls"] == 1
    assert result["delta_margin"] == pytest.approx(result["margin_edited"])
    assert len(setup.model.model.layers[0]._forward_hooks) == 0


def test_evaluate_frame_interchange_double_fire_fails_closed(setup, monkeypatch) -> None:
    # F50-12 M1 regression: if the scored forward somehow fires the hook
    # twice, evaluate must fail closed instead of returning a
    # double-edited (or silently clean) margin.
    from bbq_jpp import frame_interchange
    from bbq_jpp.editing import HookError

    model = setup.model

    def _double_forward(_model, ids, _cand):
        model(ids)  # fires hook once
        model(ids)  # fires again -> calls == 2
        return {}

    monkeypatch.setattr(frame_interchange, "score_letters", _double_forward)
    with pytest.raises(HookError, match="fired 2 times"):
        evaluate_frame_interchange(
            model,
            FakeTokenizer(),
            make_item(),
            torch.eye(D)[:, :2],
            torch.linspace(-1.0, 2.0, D),
            layer=0,
        )
    assert len(model.model.layers[0]._forward_hooks) == 0
