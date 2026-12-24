"""Rebuild the parent directions and more controls on the TPU host CPU."""

import time

import numpy as np
from design import COUNT, LAYERS, META, PLAN, RUN, SEED, check, load

from common import CACHE, MAN, dataset, digest, read, save, verify
from geometry import basis, parts, unit
from shards import axes_hash


def directions(v, diffs, layer):
    """A sign swap is shared across the twelve frames of the same pair and both layers."""
    d = diffs.mean(axis=0)
    rng = np.random.default_rng([SEED, layer, 512])
    flips = np.random.default_rng(SEED).choice([-1, 1], size=(COUNT, len(diffs)))
    check(
        len(np.unique(flips * flips[:, :1], axis=0)) == COUNT, "repeated sign control"
    )
    source = {"": unit(d)}
    for i, signs in enumerate(flips):
        source[f"random_{i:02}"] = unit(rng.normal(size=len(d)))
        source[f"shuffle_{i:02}"] = unit(signs @ diffs)
    vectors = {"full": unit(d)}
    maximum = 0
    for key, x in source.items():
        a, b = parts(v, x)
        maximum = max(maximum, abs(unit(a) @ unit(b)))
        for side, z in [("in", a), ("out", b)]:
            name = key.replace("_", f"_{side}_") if key else side
            vectors[name] = unit(z)
    check(maximum < 1e-7, "components not orthogonal")
    check(len(vectors) == 3 + 4 * COUNT, "control count")
    for side in ("in", "out"):
        a = np.stack(
            [z for key, z in vectors.items() if f"_{side}_" in key or key == side]
        )
        check(
            np.max(np.abs(a @ a.T - np.eye(len(a)))) < 1 - 1e-8, "duplicate direction"
        )
    return {k: z.astype("float32") for k, z in vectors.items()}, maximum


def main():
    import torch
    from safetensors import safe_open

    from assets import paths
    from build import ordered

    plan = load()
    start = time.time()
    for name, sha in plan["input_sha256"].items():
        verify(CACHE / name, sha)
    root, path = paths()
    assets = read(MAN / "assets.json")
    for name, sha in sorted(assets["shards"].items()):
        verify(root / name, sha)
    lens = torch.load(path, weights_only=True, map_location="cpu")
    check(lens["provenance"]["model_id"] == assets["model"], "lens provenance")
    name = read(root / "model.safetensors.index.json")["weight_map"]["lm_head.weight"]
    with safe_open(root / name, framework="pt", device="cpu") as f:
        gram = torch.zeros((2048, 2048), dtype=torch.float64)
        for chunk in f.get_tensor("lm_head.weight").split(8192):
            a = chunk.double()
            gram.addmm_(a.T, a)
    vectors, checks = {}, {}
    with (
        np.load(CACHE / "discovery.npz", allow_pickle=False) as data,
        np.load(CACHE / "axes.npz", allow_pickle=False) as parent,
    ):
        order = ordered(dataset(), data)
        for layer in LAYERS:
            values = data[str(layer)][order].reshape(30, 12, 2, 2048).astype("float64")
            diffs = (values[:, :, 0] - values[:, :, 1]).mean(1)
            v, _ = basis(lens["J"][layer].double().numpy(), gram.numpy(), 512)
            axes, dot = directions(v, diffs, layer)
            error = max(
                float(np.max(np.abs(parent[f"{layer}-512-{k}"] - axes[k])))
                for k in ("full", "in", "out")
            )
            check(error < 1e-6, "frozen direction mismatch")
            checks[str(layer)] = {
                "parent_max_error": error,
                "max_abs_inner_product": dot,
                "axes": len(axes),
            }
            vectors.update({f"{layer}-{k}": z for k, z in axes.items()})
    save(
        META / "axes.json",
        {
            "protocol": digest(PLAN),
            "parent": plan["parent_protocol"],
            "verified_weights": len(assets["shards"]),
            "checks": checks,
            "digest": axes_hash(vectors),
        },
        frozen=True,
    )
    np.savez(RUN / "cache/axes.npz", **vectors)
    print("Rank-512 axes verified", checks, "seconds", time.time() - start, flush=True)


if __name__ == "__main__":
    main()
