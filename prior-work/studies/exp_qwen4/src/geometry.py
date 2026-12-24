"""Geometry and null controls. Inputs are rows except the columns of V."""

import numpy as np

from common import SEED


def unit(x):
    n = np.linalg.norm(x)
    if not np.isfinite(n) or n < 1e-10:
        raise ValueError("Degenerate direction")
    return x / n


def parts(v, d):
    inside = v @ (v.T @ d)
    outside = d - inside
    if abs(inside @ outside) > 1e-6 * (d @ d) or not np.allclose(inside + outside, d):
        raise ValueError("Components failed reconstruction")
    return inside, outside


def basis(r, wtw, k):
    gram = r.T @ (wtw @ r)
    val, vec = np.linalg.eigh((gram + gram.T) / 2)
    if val[-k] <= 0 or not np.isfinite(val).all():
        raise ValueError("Singular subspace")
    v = vec[:, -k:][:, ::-1]
    np.testing.assert_allclose(v.T @ v, np.eye(k), atol=1e-7)
    return v, val[::-1]


def stability(x):
    # Layout [lexical pair, frame, F/M, dimension].
    out = {}
    for axis, label in enumerate(["pair", "frame"]):
        a, b = np.moveaxis(x, axis, 0)[::2], np.moveaxis(x, axis, 0)[1::2]
        mean = a.mean(axis=(0, 1))
        direction = unit(mean[0] - mean[1])
        held = b.mean(axis=(0, 1))
        out[label + "_cos"] = float(direction @ unit(held[0] - held[1]))
        score = (b - mean.mean(0)) @ direction
        out[label + "_acc"] = float((score * [1, -1] > 0).mean())
    return out


def controls(v, pair_diffs, layer, count=20):
    k = v.shape[1]
    d = pair_diffs.mean(0)
    inside, outside = parts(v, d)
    dirs = {"full": unit(d), "in": unit(inside), "out": unit(outside)}
    rng = np.random.default_rng([SEED, layer, k])
    flips = np.random.default_rng(SEED).choice([-1, 1], size=(count, len(pair_diffs)))
    if len(np.unique(flips * flips[:, :1], axis=0)) != count:
        raise ValueError("Duplicate shuffled axes")
    for i, signs in enumerate(flips):
        for kind, vec in [
            ("random", rng.normal(size=len(d))),
            ("shuffle", signs @ pair_diffs / len(signs)),
        ]:
            for side, x in zip(("in", "out"), parts(v, vec), strict=True):
                dirs[f"{kind}_{side}_{i:02}"] = unit(x)
    return dirs, float(inside @ inside / (d @ d))


def conditions(scope):
    real = ["full", "in", "out"]
    if scope == "sensitivity":
        return real[1:]
    if scope == "secondary":
        return real
    names = real + ["matched_in", "matched_out"]
    if scope == "primary":
        names += [
            f"{kind}_{side}_{j:02}"
            for kind in ("random", "shuffle", "matched_shuffle")
            for side in ("in", "out")
            for j in range(20)
        ]
    return names
