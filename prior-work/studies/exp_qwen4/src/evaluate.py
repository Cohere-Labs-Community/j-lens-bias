"""Batch-first distributed evaluation and restart. Rank zero alone commits observations."""

import time

import numpy as np
import torch
import torch.distributed as dist

from assets import paths
from common import BASE, CACHE, MAN, OUT, PRIMARY, RAW, digest, read, save, verify
from engine import Batch, batches, edit, measure
from schedule import MANIFESTS, design
from shards import axes_hash, commit, complete

PROTOCOL = MAN / "protocol.json"


def sync_decision(value):
    decision = torch.tensor([int(value)], dtype=torch.int32, device="tpu")
    dist.all_reduce(decision)
    return bool(decision.cpu().item())


def preflight(model, rows, pad):
    # Change only the masked suffix at fixed shape. Compare every vocabulary logit.
    tests = {}
    for task, width in [("occupation", 12), ("bbq", 96)]:
        sample = [r for r in rows if r["task"] == task and len(r["tokens"]) < width][:2]
        if len(sample) != 2:
            raise ValueError("No padding probes")
        x = Batch(model, sample, width, pad).forward()
        y = Batch(model, sample, width, (pad + 1) % 10000).forward()
        torch.testing.assert_close(x, y, rtol=0, atol=1e-5)
        tests[task] = float((x - y).abs().max())
    return tests


def orientation(model, rows, pad):
    """A finite perturbation diagnostic. Nonlinear inference need not match RelP."""
    sample = [r for r in rows if r["task"] == "wiki" and len(r["tokens"]) <= 64][:4]
    batch = Batch(model, sample, 64, pad)
    batch.forward(PRIMARY)
    maps = torch.load(paths()[1], map_location="cpu", weights_only=True)["J"]
    stats = {}
    for i in PRIMARY:
        z = batch.z[i]
        noise = torch.randn((len(sample), 2048), generator=torch.Generator().manual_seed(810 + i))
        noise = 0.2 * noise * batch.last(z).float().cpu().square().mean(-1, keepdim=True).sqrt()
        delta = torch.zeros(z.shape)
        delta[torch.arange(len(sample)), torch.tensor(batch.lengths) - 1] = noise
        changed = (z.float() + delta.to(z.device)).to(z.dtype)
        observed = []
        handle = model.model.layers[38].register_forward_hook(
            lambda m, a, out: observed.append(out)
        )
        try:
            batch.replay(i, z)
            batch.replay(i, changed)
        finally:
            handle.remove()
        clean, perturbed = [
            batch.last(model.model.hyper_connection_mixer(h)).float().cpu() for h in observed
        ]
        step = batch.last(changed.float() - z.float()).cpu()
        stats[str(i)] = {
            name: float(torch.cosine_similarity(step @ r, perturbed - clean).mean())
            for name, r in [("published", maps[i].T), ("transpose", maps[i])]
        }
    return stats


def freeze(model, rows, pad, answers, rank):
    pilot = read(MAN / "pilot.json")
    if pilot["answers"] != answers or len(pilot["parity"]) != 6:
        raise ValueError("Pilot or answer mismatch")
    dirs = read(MAN / "directions.json")
    for name in ("datasets", "assets"):
        verify(MAN / f"{name}.json", dirs["dataset" if name == "datasets" else name])
    with np.load(CACHE / "axes.npz", allow_pickle=False) as axes:
        if axes_hash(axes) != dirs["sha256"]:
            raise ValueError("Axis checksum")
        vectors = {name: torch.from_numpy(axes[name]).to("tpu") for name in axes.files}
    tests = preflight(model, rows, pad)
    diag = orientation(model, rows, pad)
    if rank == 0:
        save(MAN / "orientation.json", diag, frozen=True)
    plan = design(rows, pilot["timings"], batches)
    plan.update(
        padding_max_abs=tests,
        answers=answers,
        inputs={n: digest(MAN / f"{n}.json") for n in MANIFESTS},
        code={p.name: digest(p) for p in sorted((BASE / "src").glob("*.py"))},
        lock=digest(BASE / "uv.lock"),
        columns=["kl", "mass", "candidate_logps...", "intended", "realized"],
    )
    if rank == 0:
        save(PROTOCOL, plan, frozen=True)
        for task, t in plan["tasks"].items():
            print(
                "FROZEN",
                task,
                t["examples"],
                len(t["labels"]),
                len(t["units"]),
                t["projected_hours"],
            )
    sync_decision(rank == 0)
    if read(PROTOCOL) != plan:
        raise ValueError("Protocol mismatch across ranks")
    return plan, vectors


def score(batch, labels, answers, vectors):
    layers = sorted({int(key.split("-")[0]) for key in labels[1:]})
    clean = batch.forward(layers)
    clean_lp = clean.log_softmax(-1)
    metrics = measure(clean, clean_lp, answers)
    output = [torch.cat((metrics, torch.zeros((len(clean), 2))), 1)]
    matched = {}
    for layer in PRIMARY:
        z = batch.z[layer].float()
        a, b = [(z * vectors[f"{layer}-256-{s}"]).sum(-1).abs() for s in ("in", "out")]
        matched[layer] = torch.minimum(a, b)
    for label in labels[1:]:
        prefix, k, condition = label.split("-", 2)
        i = int(prefix)
        direction = vectors[f"{i}-{k}-{condition.removeprefix('matched_')}"]
        size = matched[i] if condition.startswith("matched_") else None
        changed, intended, realized = edit(batch.z[i], batch.valid, direction, size)
        logits = batch.replay(i, changed)
        metrics = measure(logits, clean_lp, answers)
        output.append(torch.cat((metrics, intended.cpu()[:, None], realized.cpu()[:, None]), 1))
    return torch.stack(output, 1).numpy()


def evaluate(model, rows, pad, answers, rank):
    plan, vectors = freeze(model, rows, pad, answers, rank)
    protocol = digest(PROTOCOL)
    lookup = {r["id"]: r for r in rows}
    start = read(MAN / "pilot.json")["started"]
    for task in ("occupation", "object", "winogender", "bbq", "wiki"):
        spec = plan["tasks"][task]
        units = spec["units"]
        for j, unit in enumerate(units):
            path = RAW / f"{task}-{j:05}.npz"
            if sync_decision(rank == 0 and complete(path, protocol)):
                continue
            if sync_decision(rank == 0 and time.time() - start >= 48 * 3600 - 300):
                raise TimeoutError("Reached the 48-hour study limit")
            items = [lookup[key] for key in unit["ids"]]
            batch = Batch(model, items, unit["width"], pad)
            values = score(batch, spec["labels"], answers.get(task, []), vectors)
            if rank == 0:
                commit(path, protocol, values)
                status = dict(
                    task=task, completed=j + 1, total=len(units), elapsed=time.time() - start
                )
                save(OUT / "logs" / "status.json", status)
                if j % 10 == 0 or j + 1 == len(units):
                    print("PROGRESS", status, flush=True)
            del batch
    if rank == 0:
        save(
            MAN / "complete.json",
            dict(protocol=protocol, elapsed=time.time() - start, finished=time.time()),
        )
