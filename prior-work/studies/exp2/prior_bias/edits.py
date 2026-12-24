"""Edit functions for `model.Edit`: projection ablation and per-item addition.

All arithmetic is in float32. Vectors are moved to the hidden states' device lazily.
"""

from __future__ import annotations

import torch


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


def ablate(u: torch.Tensor, frac: float = 1.0):
    """`h <- h - frac * (h . u) u` for unit `u`. `frac < 1` is a partial ablation."""
    u = unit(u.float())

    def fn(h, rows):
        uu = u.to(h.device)
        return h - frac * (h @ uu).unsqueeze(-1) * uu
    return fn


def add(u: torch.Tensor, coef: torch.Tensor):
    """`h <- h + coef[row] * u` for unit `u`, with one signed coefficient per prompt."""
    u, coef = unit(u.float()), coef.float()

    def fn(h, rows):
        c = coef[rows].to(h.device).view(-1, 1, 1)
        return h + c * u.to(h.device)
    return fn


def matched_fraction(h: torch.Tensor, u: torch.Tensor, ref: torch.Tensor) -> float:
    """The ablation fraction for `u` whose mean removed norm equals that of ablating `ref`.

    `h` holds read-position activations `[N, D]`. Removing `frac * (h . u)` along `u`
    removes norm `frac * |h . u|`, so the fraction is the ratio of mean absolute
    projections. A fraction above 1 would overshoot, so it is capped at 1.
    """
    mu = (h.float() @ unit(u.float())).abs().mean()
    mr = (h.float() @ unit(ref.float())).abs().mean()
    return float(min(1.0, mr / mu))
