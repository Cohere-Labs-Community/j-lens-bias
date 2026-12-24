"""Model loading, layer hooks, batched forward passes and batched greedy generation.

Layer convention: layer L means the output of decoder block L (exp1's `HOOK_OFF = 0`,
checked there against `jlens.apply`). Edits run before captures at the same layer,
so a capture sees the edited residual (the week 4 hook-order fix). Edits apply only to
the prompt pass. During generation the decode steps (one token at a time) are left
alone, and they see the edit only through the cached prompt states.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import transformers

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def pick_device(preferred: str | None = None) -> str:
    """cuda, then mps, then cpu, unless a device is given."""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Model:
    hf: torch.nn.Module
    tok: transformers.PreTrainedTokenizerBase
    layers: torch.nn.ModuleList
    device: str
    n_layers: int
    d_model: int
    timings: list = field(default_factory=list)       # one dict per batch: kind, size, seconds


def find_decoder_layers(hf) -> torch.nn.ModuleList:
    """The text model's decoder stack: the ModuleList whose length is the layer count."""
    cfg = hf.config.get_text_config() if hasattr(hf.config, "get_text_config") else hf.config
    for name, mod in hf.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == cfg.num_hidden_layers and "vis" not in name:
            return mod
    raise RuntimeError("decoder stack not found")


def final_norm(hf) -> torch.nn.Module:
    """The text model's final norm: the `norm` of the module that holds the decoder stack."""
    layers = find_decoder_layers(hf)
    for name, mod in hf.named_modules():
        if mod is layers:
            return hf.get_submodule(name.rsplit(".", 1)[0]).norm
    raise RuntimeError("final norm not found")


def load_model(name: str, device: str, dtype: str) -> Model:
    tok = transformers.AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    hf = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=DTYPES[dtype]).to(device).eval()
    for p in hf.parameters():
        p.requires_grad_(False)
    layers = find_decoder_layers(hf)
    cfg = hf.config.get_text_config() if hasattr(hf.config, "get_text_config") else hf.config
    return Model(hf, tok, layers, device, len(layers), cfg.hidden_size)


@dataclass
class Edit:
    """An edit at the output of block `layer`.

    `fn(h, rows)` gets float32 hidden states `[B, T, D]` (or `[B, 1, D]` when
    `positions == "last"`) and the global row index of each batch row, so per-item
    coefficients can be looked up. It returns the edited states.
    """
    layer: int
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    positions: str = "all"


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


@contextmanager
def hooked(m: Model, rows: torch.Tensor, edits: Sequence[Edit] = (), capture: Sequence[int] = ()):
    """Register edit hooks, then capture hooks. Yields a dict that fills with captures."""
    caps: dict[int, torch.Tensor] = {}
    handles = []
    for e in edits:
        def edit_hook(mod, inp, out, e=e):
            h = _hidden(out)
            if h.shape[1] == 1:                       # a decode step: generation is not edited
                return out
            x = h.float()
            if e.positions == "last":
                x = torch.cat([x[:, :-1], e.fn(x[:, -1:], rows)], 1)
            else:
                x = e.fn(x, rows)
            return _replace(out, x.to(h.dtype))
        handles.append(m.layers[e.layer].register_forward_hook(edit_hook))
    for L in capture:
        def cap_hook(mod, inp, out, L=L):
            h = _hidden(out)
            if h.shape[1] > 1:
                caps[L] = h[:, -1, :].float().cpu()   # two steps: a direct bf16->float64 move on MPS corrupts values
        handles.append(m.layers[L].register_forward_hook(cap_hook))
    try:
        yield caps
    finally:
        for h in handles:
            h.remove()


def length_order(m: Model, prompts: Sequence[str]) -> np.ndarray:
    """Prompt order by token length, so batches are padded as little as possible.

    The same order is used for baseline and edited runs, so batch composition is fixed.
    """
    return np.argsort([len(m.tok(p).input_ids) for p in prompts], kind="stable")


@torch.inference_mode()
def forward_last(m: Model, prompts: Sequence[str], token_ids: np.ndarray | None = None,
                 edits: Sequence[Edit] = (), capture: Sequence[int] = (), batch: int = 4,
                 topk: int = 0, base_topk: tuple | None = None) -> dict:
    """One forward pass per prompt, reading the next-token distribution at the last position.

    Args:
        token_ids: `[N, K]` token ids per prompt whose log-probs to return.
        topk: if > 0, also return each prompt's top-k log-probs (to serve as a baseline).
        base_topk: `(ids [N, k], logprobs [N, k])` of a baseline. If given, returns a
            binned KL(baseline || this run): exact over the baseline's top-k tokens plus
            one bin for all other tokens. It is a lower bound on the full KL.
    """
    n = len(prompts)
    order = length_order(m, prompts)
    out = {"caps": {L: torch.zeros(n, m.d_model) for L in capture}}
    if token_ids is not None:
        out["lp"] = np.zeros(token_ids.shape, dtype=np.float32)
    if topk:
        out["top_ids"], out["top_lp"] = np.zeros((n, topk), dtype=np.int64), np.zeros((n, topk), dtype=np.float32)
    if base_topk is not None:
        out["kl"] = np.zeros(n, dtype=np.float32)
    for i in range(0, n, batch):
        idx = order[i:i + batch]
        rows = torch.as_tensor(idx)
        enc = m.tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to(m.device)
        t0 = time.perf_counter()
        with hooked(m, rows, edits, capture) as caps:
            try:
                logits = m.hf(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = m.hf(**enc, use_cache=False).logits[:, -1, :]
        lp = F.log_softmax(logits.float(), -1).cpu()
        m.timings.append({"kind": "forward", "edited": bool(edits), "size": len(idx), "seconds": time.perf_counter() - t0})
        for L in capture:
            out["caps"][L][rows] = caps[L]
        if token_ids is not None:
            out["lp"][idx] = lp.gather(1, torch.as_tensor(token_ids[idx])).numpy()
        if topk:
            v, t = lp.topk(topk, -1)
            out["top_ids"][idx], out["top_lp"][idx] = t.numpy(), v.numpy()
        if base_topk is not None:
            b_ids, b_lp = (torch.as_tensor(x[idx]) for x in base_topk)
            p_b, lp_e = b_lp.exp(), lp.gather(1, b_ids)
            rest_b = (1 - p_b.sum(1)).clamp_min(1e-12)
            rest_e = (1 - lp_e.exp().sum(1)).clamp_min(1e-12)
            kl = (p_b * (b_lp - lp_e)).sum(1) + rest_b * (rest_b.log() - rest_e.log())
            out["kl"][idx] = kl.numpy()
    return out


@torch.inference_mode()
def generate(m: Model, prompts: Sequence[str], edits: Sequence[Edit] = (), max_new_tokens: int = 12,
             batch: int = 4, suppress_ids: Sequence[int] | None = None) -> list[str]:
    """Greedy continuations, the prompt pass optionally edited.

    `suppress_ids` are tokens the decoder may never produce. The notebook passes Qwen3.5's
    `<think>` token, so the model answers directly instead of opening a reasoning block.
    """
    n = len(prompts)
    order = length_order(m, prompts)
    texts = [""] * n
    for i in range(0, n, batch):
        idx = order[i:i + batch]
        enc = m.tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to(m.device)
        t0 = time.perf_counter()
        with hooked(m, torch.as_tensor(idx), edits):
            gen = m.hf.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=m.tok.pad_token_id, suppress_tokens=list(suppress_ids) if suppress_ids else None)
        m.timings.append({"kind": "generate", "edited": bool(edits), "size": len(idx), "seconds": time.perf_counter() - t0})
        for k, j in enumerate(idx):
            texts[j] = m.tok.decode(gen[k, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
    return texts


@torch.inference_mode()
def sequence_kl(m: Model, texts: Sequence[str], edits: Sequence[Edit] = (), batch: int = 4, max_tokens: int = 128,
                topk: int = 64, base: list | None = None):
    """Per-text damage on ordinary text: KL(unedited || edited) averaged over every position.

    With `base=None`, returns each text's unedited top-k (ids, log-probs) per position, the
    reference. Otherwise returns one binned KL per text (exact over the reference's top-k
    tokens plus one bin for the rest, as in `forward_last`), averaged over its positions.
    """
    out = []
    for i in range(0, len(texts), batch):
        rows = torch.arange(i, min(i + batch, len(texts)))
        enc = m.tok(list(texts[i:i + batch]), return_tensors="pt", padding=True, truncation=True,
                    max_length=max_tokens).to(m.device)
        t0 = time.perf_counter()
        with hooked(m, rows, edits):
            lp = F.log_softmax(m.hf(**enc, use_cache=False).logits.float(), -1)
        m.timings.append({"kind": "wikitext", "edited": bool(edits), "size": len(rows), "seconds": time.perf_counter() - t0})
        mask = enc.attention_mask.bool()
        for k in range(len(rows)):
            lpk = lp[k][mask[k]]                                       # valid positions only
            if base is None:
                v, t = lpk.topk(topk, -1)
                out.append((t.cpu().numpy(), v.cpu().numpy()))
            else:
                b_ids, b_lp = (torch.as_tensor(x, device=lpk.device) for x in base[int(rows[k])])
                p_b, lp_e = b_lp.exp(), lpk.gather(1, b_ids)
                rest_b = (1 - p_b.sum(1)).clamp_min(1e-12)
                rest_e = (1 - lp_e.exp().sum(1)).clamp_min(1e-12)
                kl = (p_b * (b_lp - lp_e)).sum(1) + rest_b * (rest_b.log() - rest_e.log())
                out.append(float(kl.mean()))
    return out
