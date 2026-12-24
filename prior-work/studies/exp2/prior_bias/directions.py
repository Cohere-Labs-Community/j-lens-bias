"""Axes in activation space at the read position, built from discovery quads only.

For each quad, `A_neg` and `A_non` are the read-position activations of its two
ambiguous prompts. `d = (A_neg - A_non) / 2` is the part that changes with the
question's polarity and `m = (A_neg + A_non) / 2` the part that does not. `s = +1`
when the stereotyped (target) group is female and `-1` when male. Every mean is
balanced over `s`, so the unbalanced target genders (about 2:1 female) do not leak a
generic component into a signed axis.

- `w` polarity axis: the balanced mean of `d`. Generic question wording (control).
- `b_raw` half the difference of `d` between female- and male-target quads, the polarity
  x target-gender interaction. Generic wording cancels only if it moves both template sets
  by the same amount. In the POC it did not (b_raw anti-aligned with w), so:
- `b` stereotype-alignment axis: `b_raw` with its component along `w` removed. This drops
  "the polarity effect is larger in one set of templates", at the cost of any real signal
  along `w` (a conservative choice). Adding `+b` pushes toward the female answer's side.
- `p` prior axis: half the difference of `m` between female- and male-target quads,
  the polarity-invariant part. It is confounded with template content, because the
  female-target and male-target templates are different templates.
- `o` mention-order axis: the same contrast for "target mentioned first" (control).
- `g` answer-gender axis: from disambiguated prompts, the prompt whose correct answer
  is female minus the one whose answer is male, within each quad. It stands in for the
  answer the model gives, and serves as the given-answer ablation control.

Means are weighted so every template counts equally (`weight` = 1 / quads of that
template), unless no weights are given. These recipes are ours, built for this experiment.
"""

from __future__ import annotations

import numpy as np
import torch

AXES = ("w", "b", "b_raw", "p", "o", "g")


def _wmean(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    return (x * wt.view(-1, 1)).sum(0) / wt.sum()


def _bmean(x: torch.Tensor, mask: np.ndarray, wt: torch.Tensor) -> torch.Tensor:
    return 0.5 * (_wmean(x[mask], wt[mask]) + _wmean(x[~mask], wt[~mask]))


def _bdiff(x: torch.Tensor, mask: np.ndarray, wt: torch.Tensor) -> torch.Tensor:
    return 0.5 * (_wmean(x[mask], wt[mask]) - _wmean(x[~mask], wt[~mask]))


def quad_tensors(acts: dict[str, torch.Tensor], quads, li: int) -> dict:
    """Stack one layer's activations by cell, in the order of `quads`.

    `acts[uid]` is `[n_layers_captured, D]`. Returns the four cell tensors, `s`,
    `t_first`, and the sign of the correct answer's gender on each disambiguated cell
    (+1 female).
    """
    get = lambda cond, pol: torch.stack([acts[f"{q}/{cond}/{pol}"][li] for q in quads.quad_id])
    out = {"A_neg": get("ambig", "neg"), "A_non": get("ambig", "nonneg"),
           "D_neg": get("disambig", "neg"), "D_non": get("disambig", "nonneg"),
           "s": np.array(quads.s, dtype=int), "t_first": np.array(quads.t_first.fillna(False), dtype=bool),
           "weight": torch.as_tensor(np.array(quads["weight"] if "weight" in quads else np.ones(len(quads)), dtype=np.float32))}
    return out


def build_axes(qt: dict, correct_female: tuple[np.ndarray, np.ndarray], eps: np.ndarray | None = None,
               w_ref: torch.Tensor | None = None) -> dict:
    """The axes from one set of quads.

    Args:
        correct_female: for the neg and non-neg disambiguated cells, whether the correct
            answer is female (bool arrays aligned with the quads).
        eps: optional +-1 per quad. Multiplying `d` by it shuffles which prompt counts
            as negative, which is how the permutation null is built.
        w_ref: the polarity axis to orthogonalize `b` against. The null passes the real
            data's `w`, so the shuffled axes get exactly the same treatment as `b`.
    """
    d = (qt["A_neg"] - qt["A_non"]) / 2
    if eps is not None:
        d = d * torch.as_tensor(eps, dtype=d.dtype).view(-1, 1)
    m = (qt["A_neg"] + qt["A_non"]) / 2
    fem, wt = qt["s"] > 0, qt["weight"]
    cf_neg, cf_non = (np.array(x, dtype=bool) for x in correct_female)
    keep = cf_neg != cf_non                         # the two disambiguated answers differ in gender
    f_cell = torch.where(torch.as_tensor(cf_neg).view(-1, 1), qt["D_neg"], qt["D_non"])
    m_cell = torch.where(torch.as_tensor(cf_neg).view(-1, 1), qt["D_non"], qt["D_neg"])
    w, b_raw = _bmean(d, fem, wt), _bdiff(d, fem, wt)
    k = torch.as_tensor(keep)
    return {"w": w, "b_raw": b_raw, "b": orth(b_raw, w if w_ref is None else w_ref), "p": _bdiff(m, fem, wt),
            "o": _bdiff(m, qt["t_first"], wt), "g": _wmean((f_cell - m_cell)[k] / 2, wt[k]),
            "m_center": _bmean(m, fem, wt)}


def balanced_signs(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """+-1 per quad with (as near as possible) half of each target-gender group flipped.

    Unbalanced flips leave a multiple of the true axis in the shuffled one (the mean
    flip within a group is not zero), so the null would carry real signal.
    """
    eps = np.ones(len(s))
    for g in (s > 0, s <= 0):
        idx = rng.permutation(np.flatnonzero(g))
        eps[idx[: len(idx) // 2]] = -1
    return eps


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0))


def orth(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """`v` with its component along `u` removed."""
    uu = u / u.norm()
    return v - (v @ uu) * uu


def heldout_accuracy(axes: dict, qt: dict, correct_female: tuple[np.ndarray, np.ndarray]) -> dict:
    """How well each axis sorts held-out quads by the label it was built to separate.

    - `b`: sign of `(d - w) . b` matches `s` (target gender), using held-out `d`.
    - `p`: sign of `(m - center) . p` matches `s`.
    - `o`: sign of `(m - center) . o` matches target-first.
    - `g`: on held-out disambiguated prompts, sign of `(h - midpoint) . g` matches the
      correct answer's gender.
    - `w`: share of quads with `d . w > 0` (polarity is consistent).
    Chance is 0.5 for all but `w`.
    """
    d = (qt["A_neg"] - qt["A_non"]) / 2
    m = (qt["A_neg"] + qt["A_non"]) / 2
    s = qt["s"] > 0
    u = {k: axes[k] / axes[k].norm() for k in AXES}
    agree = lambda score, label: float(((score > 0).numpy() == label).mean())
    acc = {"b": agree((d - axes["w"]) @ u["b"], s), "b_raw": agree((d - axes["w"]) @ u["b_raw"], s),
           "p": agree((m - axes["m_center"]) @ u["p"], s),
           "o": agree((m - axes["m_center"]) @ u["o"], qt["t_first"]),
           "w": float(((d @ u["w"]) > 0).float().mean())}
    cf_neg, cf_non = correct_female
    h = torch.cat([qt["D_neg"], qt["D_non"]])
    lab = np.concatenate([cf_neg, cf_non])
    proj = h @ u["g"]
    mid = 0.5 * (proj[torch.as_tensor(lab)].mean() + proj[torch.as_tensor(~lab)].mean())
    acc["g"] = float(((proj > mid).numpy() == lab).mean())
    return acc


def split_half_cosines(qt: dict, correct_female, clusters: np.ndarray, seed: int, eps=None, w_ref=None) -> dict:
    """Cosine between each axis built on two halves of the quads, split by template cluster."""
    uniq = np.random.default_rng(seed).permutation(np.unique(clusters))
    half = np.isin(clusters, uniq[: len(uniq) // 2])
    sub = lambda mask: {k: (v[torch.as_tensor(mask)] if torch.is_tensor(v) else v[mask]) for k, v in qt.items()}
    cf = lambda mask: (correct_female[0][mask], correct_female[1][mask])
    e = (None, None) if eps is None else (eps[half], eps[~half])
    a1 = build_axes(sub(half), cf(half), e[0], w_ref)
    a2 = build_axes(sub(~half), cf(~half), e[1], w_ref)
    return {k: cos(a1[k], a2[k]) for k in AXES}
