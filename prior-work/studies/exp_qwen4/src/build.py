"""Compute the logit-weighted R-space once on the TPU host CPU."""

import numpy as np
import torch
from safetensors import safe_open

from assets import paths
from common import CACHE, LAYERS, MAN, PRIMARY, dataset, digest, read, save
from geometry import basis, controls, stability
from shards import axes_hash


def ordered(rows, tensors):
    index = {key: idx for idx, key in enumerate(tensors["ids"])}
    order = sorted(
        [r for r in rows if r["task"] == "discovery"],
        key=lambda r: (r["pair"], r["frame"], -r["side"]),
    )
    if set(index) != {r["id"] for r in order} or len(index) != 720:
        raise ValueError("Incomplete discovery captures")
    return [index[r["id"]] for r in order]


def main():
    root, path = paths()
    lens = torch.load(path, weights_only=True, map_location="cpu")
    maps = lens["J"]
    if set(maps) != set(range(39)) or lens["provenance"]["model_id"] != "Qwen/Qwen4-35B-A3B":
        raise ValueError("Unexpected lens provenance")
    name = read(root / "model.safetensors.index.json")["weight_map"]["lm_head.weight"]
    with safe_open(root / name, framework="pt", device="cpu") as shard:
        w = shard.get_tensor("lm_head.weight")
        wtw = torch.zeros((2048, 2048), dtype=torch.float64)
        for chunk in w.split(8192):
            a = chunk.double()
            wtw.addmm_(a.T, a)
    data = np.load(CACHE / "discovery.npz", allow_pickle=False)
    order = ordered(dataset(), data)
    directions, info = {}, {}
    for i in LAYERS:
        x = data[str(i)][order].reshape(30, 12, 2, 2048).astype("float64")
        diffs = (x[:, :, 0] - x[:, :, 1]).mean(1)
        r = maps[i].double().numpy()
        if r.shape != (2048, 2048):
            raise ValueError(i)
        v, e = basis(r, wtw.numpy(), 512)
        # Check the column-vector logit calculation. See evaluate.orientation for the empirical probe.
        probe = (x[1::2, 1::2, 0] - x[1::2, 1::2, 1]).mean((0, 1))
        subset = w[:128].double().numpy()
        np.testing.assert_allclose(subset @ (r @ probe), (subset @ r) @ probe, atol=1e-8)
        diag = stability(x)
        for k in [256, 128, 512] if i in PRIMARY else [256]:
            count = 20 if i in PRIMARY and k == 256 else 0
            dirs, energy = controls(v[:, :k], diffs, i, count)
            key = f"{i}-{k}"
            info[key] = dict(
                **diag, energy=energy, lens_energy=float(e[:k].sum() / e.sum()), axes=len(dirs)
            )
            for direction, vec in dirs.items():
                directions[f"{key}-{direction}"] = vec.astype("float32")
            print(key, info[key], flush=True)
    save(
        MAN / "directions.json",
        dict(
            diagnostics=info,
            sha256=axes_hash(directions),
            dataset=digest(MAN / "datasets.json"),
            assets=digest(MAN / "assets.json"),
        ),
        frozen=True,
    )
    np.savez(CACHE / "axes.npz", **directions)


if __name__ == "__main__":
    main()
