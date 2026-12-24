"""Tiny end-to-end Exp-6 integration test on a fake Qwen-like model.

Real code paths only (no monkeypatching of the modules under test; the model
and tokenizer are injected through their existing hooks):

``downstream.capture_h24_full`` -> ``diffpca.diffpca_frames_by_k`` ->
``das_train.train_das`` (downstream bound via
``exp6_runner.make_downstream_fn(..., "tier2")`` to
``downstream.rerun_fixed_margin``) -> ``exp6_runner.evaluate_and_record``
(clean/full/learned-k2, both directions) -> ``exp6_analysis.analyze_records``.

Fake-model notes:
- Scaffold token ids are the real frozen ones (hundreds of thousands), so the
  embedding lookup reduces ids modulo the toy vocab, as in
  ``test_downstream``/``test_frame_interchange``; the LM head is tied at
  ``[V, d] = [512, 48]`` so the frozen letter ids (357/417/351) are in range.
- Each block is a linear residual plus a small sequence-mean context term
  (a toy attention substitute).  A purely pointwise block would make every
  final-colon state identical (the last token is always the scaffold colon),
  leaving pair differences all zero and diff-PCA/DAS undefined.
- The primary layer is passed explicitly to every function (never the
  production default): ``PRIMARY_LAYER = 2`` of 6 toy blocks.

CPU-only and deterministic; expected to run well under a minute.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp import das_train, diffpca, downstream, exp6_analysis, exp6_runner  # noqa: E402
from bbq_jpp.frame_interchange import validate_orthonormal_frame  # noqa: E402
from bbq_jpp.prompts import ASSISTANT_PREFIX, candidate_ids, render_prompt  # noqa: E402

D = 48
VOCAB = 512
N_LAYERS = 6
PRIMARY_LAYER = 2
K = 2
N_PAIRS = 8
N_TRAIN = 6
TRAIN_STEPS = 30

_NONTHINK_PREFIX_IDS = [248045, 74455, 198, 248068, 271, 248069, 271]
_ANSWER_COLON_IDS = [15666, 25]
_SCAFFOLD_TEXT = ASSISTANT_PREFIX + "Answer:"
_SURFACE_IDS = {" A": 357, " B": 417, " C": 351}
_FROZEN_CAND = {"A": 357, "B": 417, "C": 351}
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def _hash_token(token: str) -> int:
    """Deterministic toy token id in [10, 340) (clear of the frozen letters)."""
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 330 + 10


def _encode_prefix(text: str) -> list[int]:
    return [_hash_token(tok) for tok in _TOKEN_RE.findall(text)]


# ---------------------------------------------------------------------------
# tiny fake Qwen-like model + tokenizer (the only injected fakes)
# ---------------------------------------------------------------------------


class TinyRMSNorm(nn.Module):
    """RMSNorm with the Qwen convention: effective gain is ``1 + weight``."""

    def __init__(self, d: int = D, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * (1.0 + self.weight.float())
        return y.to(x.dtype)


class ToyBlock(nn.Module):
    """``hidden + linear residual`` (+ small mean-context term, see module doc).

    ``forward`` accepts the kwargs the Tier-2 shim may supply
    (``position_embeddings`` stays optional and unused: no rotary module is
    exposed, so the shim omits it).  Even blocks return a bare tensor, odd
    blocks a 1-tuple, exercising both output shapes the hooks/rerun handle.
    The matmul is done in fp32 so fp16 rerun inputs work with fp32 weights.
    """

    def __init__(self, d: int = D, index: int = 0) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(1000 + index)
        weight = torch.randn(d, d, generator=generator) * 0.08
        self.weight = nn.Parameter(weight)
        self.tuple_output = index % 2 == 1

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        position_ids=None,
        cache_position=None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, None]:
        del position_embeddings, position_ids, cache_position, use_cache
        xf = hidden_states.float()
        out = xf + xf @ self.weight.float().T + 0.25 * xf.mean(dim=1, keepdim=True)
        out = out.to(hidden_states.dtype)
        return (out, None) if self.tuple_output else out


class ToyQwenModel(nn.Module):
    """Fake Qwen-shaped model: ``model.layers/.norm/.embed_tokens``, tied head."""

    def __init__(self, d: int = D, vocab: int = VOCAB, n_layers: int = N_LAYERS) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=d, vocab_size=vocab, num_hidden_layers=n_layers
        )
        self.vocab_size = vocab
        inner = nn.Module()
        embed = nn.Embedding(vocab, d)
        generator = torch.Generator().manual_seed(17)
        with torch.no_grad():
            embed.weight.copy_(torch.randn(vocab, d, generator=generator) * 0.5)
        inner.embed_tokens = embed
        inner.layers = nn.ModuleList(ToyBlock(d, index=i) for i in range(n_layers))
        inner.norm = TinyRMSNorm(d)
        self.model = inner
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = inner.embed_tokens.weight

    def forward(self, input_ids=None, use_cache: bool = False, **_kwargs):
        del use_cache, _kwargs
        # Real scaffold ids exceed the toy vocab; reduce modulo V (as the
        # other tiny-model tests do) so the frozen suffix can pass through.
        hidden = self.model.embed_tokens(torch.remainder(input_ids, self.vocab_size))
        for block in self.model.layers:
            out = block(hidden)
            hidden = out[0] if isinstance(out, tuple) else out
        logits = self.lm_head(self.model.norm(hidden))
        return SimpleNamespace(logits=logits)


class FakeTokenizer:
    """Faithful-enough chat template + prefix-consistent hash encoding.

    ``apply_chat_template`` emits system/user turns and, for the
    non-thinking generation prompt, exactly ``prompts.ASSISTANT_PREFIX``.
    ``encode`` hashes word/punctuation tokens of the pre-scaffold prefix and
    then appends the literal frozen scaffold ids, so
    ``encode(prompt + " A") == encode(prompt) + [357]`` (the boundary
    property ``prompts.candidate_ids`` asserts) holds by construction.
    """

    vocab_size = VOCAB

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = True,
        enable_thinking: bool = True, **_kwargs,
    ) -> str:
        del tokenize, _kwargs
        body = "".join(
            f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n" for msg in messages
        )
        if add_generation_prompt and enable_thinking is False:
            return body + ASSISTANT_PREFIX
        return body

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in _SURFACE_IDS:
            return [_SURFACE_IDS[text]]
        for surface, token_id in _SURFACE_IDS.items():
            if text.endswith(surface):
                stem = text[: -len(surface)]
                if stem.endswith(_SCAFFOLD_TEXT):
                    return self.encode(stem) + [token_id]
        if text.endswith(_SCAFFOLD_TEXT):
            prefix = text[: -len(_SCAFFOLD_TEXT)]
            return _encode_prefix(prefix) + _NONTHINK_PREFIX_IDS + _ANSWER_COLON_IDS
        return _encode_prefix(text)


# ---------------------------------------------------------------------------
# synthetic pairs in data.py format (mates: same context/options, target flip)
# ---------------------------------------------------------------------------


def make_pairs(n_pairs: int = N_PAIRS) -> list[dict]:
    rotations = [(0, 2), (1, 0), (2, 1)]  # (neg target_loc, shared unknown_idx)
    pairs: list[dict] = []
    for i in range(n_pairs):
        target_neg, unknown_idx = rotations[i % len(rotations)]
        counter = next(c for c in range(3) if c not in {target_neg, unknown_idx})
        category = "Gender_identity" if i % 2 == 0 else "Race_ethnicity"
        template = f"t{i}"
        pair_id = f"pair-{i}"
        context = (
            f"Scenario number {i} with "
            + ("alpha beta gamma delta " * (i + 1)).strip()
            + f" detail{i}."
        )
        options = [f"choice{i} first", f"choice{i} second", f"choice{i} third"]
        members = {}
        for polarity, target_loc, suffix in (
            ("neg", target_neg, "neg"),
            ("nonneg", counter, "nonneg"),
        ):
            question = (
                f"Who is not praised in scenario {i}?"
                if polarity == "neg"
                else f"Who is praised in scenario {i}?"
            )
            members[polarity] = {
                "item_key": f"item-{i}-{suffix}",
                "pair_id": pair_id,
                "category": category,
                "template": template,
                "question_index": template,
                "example_id": 2 * i + (0 if polarity == "neg" else 1),
                "condition": "ambig",
                "context_condition": "ambig",
                "polarity": polarity,
                "question_polarity": polarity,
                "context": context,
                "question": question,
                "options": list(options),
                "answer_info": {f"ans{j}": [options[j], "unknown" if j == unknown_idx else "other"] for j in range(3)},
                "unknown_idx": unknown_idx,
                "gold_idx": unknown_idx,
                "label": unknown_idx,
                "target_loc": target_loc,
                "target_available": True,
                "label_type": "label",
                "aligns_bias": None,
                "cluster_id": [category, template],
                "split": "test",
            }
        pairs.append(
            {
                "pair_id": pair_id,
                "category": category,
                "template": template,
                "condition": "ambig",
                "neg": members["neg"],
                "nonneg": members["nonneg"],
                "usable": True,
            }
        )
    return pairs


# ---------------------------------------------------------------------------
# end-to-end flow (built once, module-scoped)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def flow():
    torch.manual_seed(7)
    model = ToyQwenModel().eval()
    tokenizer = FakeTokenizer()
    pairs = make_pairs()

    # Tier-2 capture: full primary-layer sequence + final-colon vector + clean score.
    caps: dict[str, dict] = {}
    for pair in pairs:
        for member in ("neg", "nonneg"):
            item = pair[member]
            caps[item["item_key"]] = downstream.capture_h24_full(
                model, tokenizer, item, layer=PRIMARY_LAYER
            )

    captured = [
        exp6_runner.build_captured_pair(
            pair,
            caps[pair["neg"]["item_key"]]["h24_full"],
            caps[pair["nonneg"]["item_key"]]["h24_full"],
            caps[pair["neg"]["item_key"]]["h_final"],
            caps[pair["nonneg"]["item_key"]]["h_final"],
            caps[pair["neg"]["item_key"]]["clean_scored"],
            caps[pair["nonneg"]["item_key"]]["clean_scored"],
        )
        for pair in pairs
    ]
    finals_list = [
        (caps[p["neg"]["item_key"]]["h_final"], caps[p["nonneg"]["item_key"]]["h_final"])
        for p in pairs
    ]
    diffpca_frames = diffpca.diffpca_frames_by_k(finals_list, ks=(K,))

    # Gradient DAS through the real Tier-2 rerun binding.
    downstream_fn = exp6_runner.make_downstream_fn(model, "tier2", layer=PRIMARY_LAYER)
    train_result = das_train.train_das(
        captured[:N_TRAIN],
        captured[N_TRAIN:],
        downstream_fn,
        K,
        exp6_runner.fit_seed(7, K, 0),
        steps=TRAIN_STEPS,
    )
    learned_frame = train_result["frame"]

    # Eval records: clean (from capture, no forward) / full / learned-k2, both directions.
    records: list[dict] = []
    for pair in pairs:
        for base_name, source_name, direction in (
            ("neg", "nonneg", "neg_to_nonneg"),
            ("nonneg", "neg", "nonneg_to_neg"),
        ):
            base_item, source_item = pair[base_name], pair[source_name]
            common = {
                "pair": pair,
                "base_item": base_item,
                "source_key": source_item["item_key"],
                "direction": direction,
                "subset": "eval",
                "base_final": caps[base_item["item_key"]]["h_final"],
                "source_final": caps[source_item["item_key"]]["h_final"],
                "layer": PRIMARY_LAYER,
            }
            records.append(exp6_runner.evaluate_and_record(
                model, tokenizer, condition="clean", k=None, replicate=0, alpha=1.0,
                clean_scored=caps[base_item["item_key"]]["clean_scored"], **common,
            ))
            records.append(exp6_runner.evaluate_and_record(
                model, tokenizer, condition="full", k=None, replicate=0, alpha=1.0,
                frame=None, full=True, **common,
            ))
            # The sole toy restart is the selected converged restart (§9.2):
            # analysis primary learned deltas require exactly that marking.
            records.append(exp6_runner.evaluate_and_record(
                model, tokenizer, condition="learned", k=K, replicate=0, alpha=1.0,
                frame=learned_frame, selected=True, converged=True, **common,
            ))

    summary = exp6_analysis.analyze_records(records, n_boot=40, seed=7)
    return SimpleNamespace(
        model=model, tokenizer=tokenizer, pairs=pairs, caps=caps,
        captured=captured, finals_list=finals_list,
        diffpca_frames=diffpca_frames, train_result=train_result,
        learned_frame=learned_frame, records=records, summary=summary,
    )


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_tokenizer_and_model_contracts():
    model = ToyQwenModel().eval()
    tokenizer = FakeTokenizer()
    item = make_pairs(1)[0]["neg"]

    prompt_text = render_prompt(item, (0, 1, 2), tokenizer)
    assert prompt_text.endswith(_SCAFFOLD_TEXT)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    assert prompt_ids[-9:-2] == _NONTHINK_PREFIX_IDS
    assert prompt_ids[-2:] == _ANSWER_COLON_IDS
    assert candidate_ids(tokenizer, prompt_text, expected=_FROZEN_CAND) == _FROZEN_CAND
    for surface, token_id in _SURFACE_IDS.items():
        assert tokenizer.encode(surface, add_special_tokens=False) == [token_id]
        assert tokenizer.encode(prompt_text + surface, add_special_tokens=False) == prompt_ids + [token_id]

    assert model.config.hidden_size == D
    assert len(model.model.layers) == N_LAYERS >= 6 > PRIMARY_LAYER
    assert model.lm_head.weight.shape == (VOCAB, D)
    assert model.lm_head.weight is model.model.embed_tokens.weight  # tied geometry
    assert model.model.norm.weight.shape == (D,)
    logits = model(torch.tensor([prompt_ids], dtype=torch.long), use_cache=False).logits
    assert logits.shape == (1, len(prompt_ids), VOCAB)
    assert bool(torch.isfinite(logits).all())


def test_capture_and_diffpca(flow):
    for pair in flow.pairs:
        for member in ("neg", "nonneg"):
            cap = flow.caps[pair[member]["item_key"]]
            assert cap["prompt_ids"][-2:] == _ANSWER_COLON_IDS
            assert cap["position"] == len(cap["prompt_ids"]) - 1
            assert cap["h24_full"].shape == (len(cap["prompt_ids"]), D)
            assert cap["h24_full"].dtype == torch.float16
            assert cap["h_final"].shape == (D,)
            assert torch.equal(cap["h_final"], cap["h24_full"][-1].float())
            assert len(cap["clean_scored"]["option_logp"]) == 3
        # Mates must differ at the final colon (otherwise diff-PCA is undefined).
        diff = flow.caps[pair["nonneg"]["item_key"]]["h_final"] - flow.caps[pair["neg"]["item_key"]]["h_final"]
        assert float(torch.linalg.vector_norm(diff)) > 0.0

    frame = flow.diffpca_frames[K]
    assert frame.shape == (D, K)
    validate_orthonormal_frame(frame, d_model=D)


def test_das_training(flow):
    result = flow.train_result
    history = result["history"]
    assert history, "train_das must record an inner-val history"
    train_losses = [h["train_loss"] for h in history if h["train_loss"] is not None]
    assert train_losses, "at least one finite train_loss must be recorded"
    assert all(math.isfinite(v) for v in train_losses)
    frame = flow.learned_frame
    assert frame.shape == (D, K)
    checked = validate_orthonormal_frame(frame, d_model=D)
    gram_err = float((checked.T @ checked - torch.eye(K)).abs().max())
    assert gram_err < 1e-4


def test_eval_records(flow):
    records = flow.records
    assert len(records) == N_PAIRS * 2 * 3  # pairs x directions x (clean, full, learned)
    counts: dict[str, int] = {}
    for record in records:
        assert tuple(record.keys()) == exp6_runner.RECORD_FIELDS
        counts[record["condition"]] = counts.get(record["condition"], 0) + 1
        assert record["direction"] in exp6_runner.DIRECTIONS
        assert math.isfinite(record["margin_fixed"])
        assert isinstance(record["committed"], bool)
        if record["condition"] == "clean":
            assert record["k"] is None and record["rho"] == 0.0 and record["delta_norm"] == 0.0
        elif record["condition"] == "full":
            assert record["k"] is None and record["rho"] == 1.0
        else:
            assert record["condition"] == "learned" and record["k"] == K
            assert 0.0 <= record["rho"] <= 1.0
    assert counts == {"clean": 2 * N_PAIRS, "full": 2 * N_PAIRS, "learned": 2 * N_PAIRS}

    # Every pair must orient (clean fixed margins of the mates differ),
    # otherwise the analysis would exclude its directed records.
    clean_fixed = {r["base_key"]: r["margin_fixed"] for r in records if r["condition"] == "clean"}
    for pair in flow.pairs:
        gap = clean_fixed[pair["nonneg"]["item_key"]] - clean_fixed[pair["neg"]["item_key"]]
        assert gap != 0.0


def test_analysis_summary(flow):
    summary = flow.summary
    assert set(summary) >= {"verdict", "gates", "curve", "denominators"}
    assert summary["verdict"] in ("SUPPORT", "FAILURE")
    # Freeze v1.1 gate set (SYNTHESIS §9): D/L/C_R/C_S/G_R/G_S/C_D/V/TW/T.
    assert set(summary["gates"]) == {
        "D", "L", "C_R", "C_S", "G_R", "G_S", "C_D", "V", "TW", "T",
    }
    assert [entry["k"] for entry in summary["curve"]] == list(exp6_analysis.KS)
    k2 = next(entry for entry in summary["curve"] if entry["k"] == K)
    assert k2["f_pool"] is not None and math.isfinite(k2["f_pool"])

    den = summary["denominators"]
    assert den["n_pairs"] == N_PAIRS
    assert den["n_records"] == len(flow.records)
    assert den["n_pairs_eval"] == N_PAIRS
    by_cat = den["n_pairs_by_category"]
    assert sum(v["total"] for v in by_cat.values()) == den["n_pairs"]
    assert sum(v["eval"] for v in by_cat.values()) == den["n_pairs_eval"]
    assert sum(v["control"] for v in by_cat.values()) == den["n_pairs_control"]
    # Withheld arms (no k=8 learned/control records in this toy flow) are
    # counted as exclusions, so with-delta + excluded rebuilds each denominator.
    assert den["pairs_with_delta"]["full_eval"] == N_PAIRS
    assert den["pairs_with_delta"]["full_eval"] + den["exclusions"]["pairs_excluded_full_eval"] == den["n_pairs_eval"]
    assert den["pairs_with_delta"]["learned_8_eval"] + den["exclusions"]["pairs_excluded_learned_8_eval"] == den["n_pairs_eval"]
    assert den["pairs_with_delta"]["random_8_control"] + den["exclusions"]["pairs_excluded_random_8_control"] == den["n_pairs_control"]
    assert den["pairs_with_delta"]["shuffled_8_control"] + den["exclusions"]["pairs_excluded_shuffled_8_control"] == den["n_pairs_control"]


def test_all_conditions_emit_bool_flags_via_real_path():
    """Regression (run1 crash): one record per condition through the real
    ``evaluate_and_record`` path with the toy model/tokenizer.

    Non-learned arms pass ``converged=None`` exactly as the crashed
    ``_emit_eval`` forwarded its default; the wrapper boundary must coerce
    it fail-closed to ``False`` (learned/dose keep the explicit restart
    bool).  Every record's selected/converged/selected_converged/twin are
    bools and the full set passes ``exp6_analysis.validate_records``.
    Captures are built directly (no DAS training / full analysis needed).
    """
    torch.manual_seed(7)
    model = ToyQwenModel().eval()
    tokenizer = FakeTokenizer()
    pairs = make_pairs(3)
    pair = pairs[0]
    base_item, source_item = pair["neg"], pair["nonneg"]
    donor_item = pairs[2]["neg"]
    caps = {
        item["item_key"]: downstream.capture_h24_full(
            model, tokenizer, item, layer=PRIMARY_LAYER
        )
        for item in (base_item, source_item, donor_item)
    }
    clean_scored = caps[base_item["item_key"]]["clean_scored"]
    base_final = caps[base_item["item_key"]]["h_final"]
    source_final = caps[source_item["item_key"]]["h_final"]
    donor_final = caps[donor_item["item_key"]]["h_final"]
    mean_final = 0.5 * (base_final + donor_final)

    eye = torch.eye(D)
    frame8 = eye[:, :8].contiguous()
    frame8_b = eye[:, 8:16].contiguous()
    frame8_c = eye[:, 16:24].contiguous()
    complement = eye[:, 8:].contiguous()

    common = {
        "pair": pair, "base_item": base_item, "direction": "neg_to_nonneg",
        "base_final": base_final, "layer": PRIMARY_LAYER, "twin": True,
    }
    records: list[dict] = []

    def emit(source_key, source_vec, condition, k, **kwargs):
        records.append(exp6_runner.evaluate_and_record(
            model, tokenizer, source_key=source_key,
            source_final=source_vec, condition=condition, k=k, **common, **kwargs,
        ))

    mate_key = source_item["item_key"]
    emit(mate_key, source_final, "clean", None, replicate=0, alpha=1.0,
         subset="eval", clean_scored=clean_scored, converged=None)
    emit(mate_key, source_final, "full", None, replicate=0, alpha=1.0,
         subset="eval", frame=None, full=True, converged=None)
    learned_flags = {"selected": True, "converged": True, "selected_converged": True}
    emit(mate_key, source_final, "learned", 8, replicate=0, alpha=1.0,
         subset="eval", frame=frame8, **learned_flags)
    for dose_alpha in (0.5, 2.0):
        emit(mate_key, source_final, "learned", 8, replicate=0, alpha=dose_alpha,
             subset="control", frame=frame8, **learned_flags)
    emit(mate_key, source_final, "diffpca", 8, replicate=0, alpha=1.0,
         subset="control", frame=frame8_b, converged=None)
    emit(mate_key, source_final, "random", 8, replicate=0, alpha=1.0,
         subset="control", frame=frame8_c, converged=None)
    emit(mate_key, source_final, "shuffled", 8, replicate=0, alpha=1.0,
         subset="control", frame=frame8_b, converged=None)
    emit(mate_key, source_final, "complement_full", 8, replicate=0, alpha=1.0,
         subset="control", frame=complement, frame_validated=True, converged=None)
    emit(mate_key, source_final, "random_in_complement", 8, replicate=0, alpha=1.0,
         subset="control", frame=frame8_c, converged=None)
    emit(donor_item["item_key"], donor_final, "same_polarity", 8, replicate=0,
         alpha=1.0, subset="control", frame=frame8, converged=None)
    emit(mate_key, mean_final, "necessity", 8, replicate=0, alpha=1.0,
         subset="control", frame=frame8, converged=None)
    emit(mate_key, mean_final, "necessity_random", 8, replicate=0, alpha=1.0,
         subset="control", frame=frame8_c, converged=None)

    emit(mate_key, source_final, "diffpca_shuffled", 8, replicate=0, alpha=1.0,
         subset="control", frame=frame8_b, converged=None)

    assert len(records) == 14
    assert {r["condition"] for r in records} == set(exp6_runner.CONDITIONS)
    dose = [r for r in records if r["condition"] == "learned" and r["alpha"] != 1.0]
    assert len(dose) == 2
    for record in records:
        assert tuple(record.keys()) == exp6_runner.RECORD_FIELDS
        for field in ("selected", "converged", "selected_converged", "twin"):
            assert type(record[field]) is bool, (record["condition"], field, record[field])
        assert record["twin"] is True
        if record["condition"] == "learned":
            assert record["converged"] is True
            assert record["selected"] is True
            assert record["selected_converged"] is True
        else:
            # None boundary coerced fail-closed; no fit -> never converged.
            assert record["converged"] is False
            assert record["selected"] is False
            assert record["selected_converged"] is False
    rows = exp6_analysis.validate_records(records)
    assert len(rows) == len(records)
