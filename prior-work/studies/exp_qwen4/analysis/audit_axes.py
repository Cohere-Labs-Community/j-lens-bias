"""Optional identity checks for a workstation holding the original private captures."""

import hashlib
import json

import numpy as np
from evidence import OUT, inputs, manifest, require


def examine():
    _, meta = inputs()
    with np.load(OUT / "cache/discovery.npz", allow_pickle=False) as src:
        ids = src["ids"]
        require(
            set(ids) == {k for k, r in meta.items() if r["task"] == "discovery"}
            and len(ids) == 720,
            "discovery IDs",
        )
        pairs = np.array([meta[k]["pair"] for k in ids])
        sides = np.array([meta[k]["side"] for k in ids])
        unique = np.unique(pairs)
        require(len(unique) == 30, "discovery pairs")
        differences = {}
        for layer in (18, 22, 24, 26, 30, 34):
            signed = src[str(layer)].astype(float) * sides[:, None]
            differences[layer] = np.stack(
                [signed[pairs == p].sum(0) / 12 for p in unique]
            )

    with np.load(OUT / "cache/axes.npz", allow_pickle=False) as src:
        axes = {key: src[key] for key in src.files}
    directions = manifest("directions")
    sha = hashlib.sha256()
    for name, axis in sorted(axes.items()):
        sha.update(name.encode())
        sha.update(axis.tobytes())
    require(sha.hexdigest() == directions["sha256"] and len(axes) == 190, "axes")
    dot, residual = [], []
    norm_error = max(abs(np.linalg.norm(v.astype(float)) - 1) for v in axes.values())
    for prefix, info in directions["diagnostics"].items():
        layer, rank = map(int, prefix.split("-"))
        diffs = differences[layer]
        full = diffs.mean(0)
        full /= np.linalg.norm(full)
        require(np.linalg.norm(axes[prefix + "-full"] - full) < 1e-7, "full direction")
        vectors = [("in", "out", full)]
        if info["axes"] == 83:
            swaps = (
                np.random.default_rng(20261213).choice([-1, 1], size=(20, 30)) @ diffs
            )
            random = np.random.default_rng([20261213, layer, rank]).normal(
                size=(20, 2048)
            )
            for kind, controls in [("shuffle", swaps), ("random", random)]:
                for i, v in enumerate(controls):
                    vectors.append(
                        (
                            f"{kind}_in_{i:02}",
                            f"{kind}_out_{i:02}",
                            v / np.linalg.norm(v),
                        )
                    )
        for inside, outside, v in vectors:
            a, b = [axes[f"{prefix}-{key}"].astype(float) for key in (inside, outside)]
            dot.append(abs(a @ b))
            residual.append(np.linalg.norm(v - (v @ a) * a - (v @ b) * b))
            if inside == "in":
                require(abs((v @ a) ** 2 - info["energy"]) < 1e-7, "inside energy")
    require(max(max(dot), max(residual), norm_error) < 1e-7, "axis geometry")
    return {
        "sha256": sha.hexdigest(),
        "axes": len(axes),
        "pairs": len(dot),
        "max_norm_error": norm_error,
        "max_abs_dot": max(dot),
        "max_reconstruction_error": max(residual),
    }


if __name__ == "__main__":
    print(json.dumps(examine(), indent=2, sort_keys=True, allow_nan=False))
