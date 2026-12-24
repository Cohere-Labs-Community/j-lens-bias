"""Frozen rank-512 experiment. Run all four ranks, write only rank-zero receipts."""

import hashlib
import time

import numpy as np
import torch
import torch.distributed as dist
from design import HERE, LAYERS, META, PLAN, RUN, check, load, prepare
from transformers import AutoTokenizer

from assets import paths
from common import BASE, MAN, dataset, digest, read, save, verify
from engine import Batch, edit, encode, measure
from evaluate import sync_decision
from qwen_tpu import load_text_model
from shards import axes_hash, commit, complete

FROZEN = "691d1a4750ba5eea7af1adceccfbe94848ff5e02914333eb7f880e945d2773b1"


def direction(vectors, label):
    layer, condition = label.split("-", 1)
    name = condition.removeprefix("matched_").removeprefix("half_")
    scale = (
        0.5
        if condition.startswith("half_")
        else 1
        if condition.startswith("matched_")
        else None
    )
    return int(layer), vectors[f"{layer}-{name}"], scale


def probe(model, rows, pad, vectors):
    batch = Batch(model, rows, 16, pad)
    base = batch.forward(LAYERS)
    alt = Batch(model, rows, 16, (pad + 1) % 10000).forward()
    torch.testing.assert_close(base, alt, atol=1e-5, rtol=0)
    result = {
        "padding_max_abs": float((base - alt).abs().max()),
        "ranks": dist.get_world_size(),
        "checks": {},
    }
    for layer in LAYERS:
        z = batch.z[layer]
        check(
            z.shape == (32, 16, 2048) and batch.inject[layer][1].shape[-1] == 4,
            "hook shapes",
        )
        plain = batch.replay(layer, z)
        torch.testing.assert_close(base, plain, atol=1e-5, rtol=0)
        u = vectors[f"{layer}-in"]

        def intervention(x, axis=u):
            return edit(x, batch.valid, axis)[0]

        full = batch.forward(hook=(layer, intervention))
        suffix = batch.replay(layer, intervention(z))
        torch.testing.assert_close(suffix, full, atol=1e-5, rtol=0)
        result["checks"][str(layer)] = {
            "clean_max_abs": float((base - plain).abs().max()),
            "edited_max_abs": float((full - suffix).abs().max()),
        }
    return result


def score(batch, labels, answers, vectors, ref, leader):
    clean = batch.forward(LAYERS)
    if leader:
        # Capture just a digest of every clean logit for an exact recheck per control block.
        save(
            ref,
            {
                "sha256": hashlib.sha256(
                    clean.contiguous().numpy().tobytes()
                ).hexdigest()
            },
            frozen=True,
        )
    clean_lp = clean.log_softmax(-1)
    output = []
    minimum = {}
    for layer in LAYERS:
        z = batch.z[layer].float()
        a, b = [(z * vectors[f"{layer}-{s}"]).sum(-1).abs() for s in ("in", "out")]
        minimum[layer] = torch.minimum(a, b)
    for key in labels:
        if key == "clean":
            stats = measure(clean, clean_lp, answers)
            output.append(torch.cat([stats, torch.zeros((len(clean), 2))], 1))
            continue
        layer, u, scale = direction(vectors, key)
        size = minimum[layer] * scale if scale is not None else None
        changed, intended, realized = edit(batch.z[layer], batch.valid, u, size)
        logits = batch.replay(layer, changed)
        stats = measure(logits, clean_lp, answers)
        output.append(
            torch.cat((stats, intended.cpu()[:, None], realized.cpu()[:, None]), 1)
        )
    values = torch.stack(output, 1).numpy()
    check(values[:, :, 0].min() >= -2e-5, "negative KL")
    return values


def schedule(plan):
    yield "observed", plan["units"], plan["labels"][0]
    yield "wiki", plan["wiki"], plan["labels"][0]
    for i, labels in enumerate(plan["labels"][1:], 1):
        yield f"control{i}", plan["units"], labels


def validate_inputs(plan):
    old = read(MAN / "protocol.json")
    for name, sha in old["code"].items():
        verify(BASE / "src" / name, sha)
    verify(BASE / "uv.lock", old["lock"])
    axes = read(META / "axes.json")
    check(axes["protocol"] == FROZEN, "wrong axes")
    with np.load(RUN / "cache/axes.npz", allow_pickle=False) as f:
        check(axes_hash(f) == axes["digest"], "axes checksum")
        vectors = {k: torch.from_numpy(f[k]).to("tpu") for k in f.files}
    parent = dataset()
    rows = prepare(parent) + [r for r in parent if r["task"] == "wiki"]
    root, _ = paths()
    tok = AutoTokenizer.from_pretrained(
        root, trust_remote_code=True, local_files_only=True
    )
    answers = encode(tok, rows)
    check(answers == old["answers"], "candidate token IDs")
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    lookup = {r["id"]: r for r in rows}
    for unit in plan["units"] + plan["wiki"]:
        check(
            max(len(lookup[s]["tokens"]) for s in unit["ids"]) <= unit["width"],
            "batch width",
        )
    for group in plan["labels"]:
        for key in group:
            if key != "clean":
                direction(vectors, key)
    return vectors, root, answers["occupation"], lookup, pad


@torch.no_grad()
def main():
    verify(PLAN, FROZEN)
    plan = load()
    dist.init_process_group("tpu_dist")
    rank, world = dist.get_rank(), dist.get_world_size()
    leader = rank == 0
    try:
        check(world == 4, "four-chip allocation required")
        vectors, root, answers, lookup, pad = validate_inputs(plan)
        runner = META / "runner.json"
        code = {
            name: digest(HERE / name) for name in ("axes.py", "runner.py", "design.py")
        }
        binding = {
            "protocol": FROZEN,
            "code": code,
            "axes_sha256": digest(META / "axes.json"),
        }
        if leader:
            save(runner, binding, frozen=True)
            if not (META / "started.json").exists():
                save(META / "started.json", {"started": time.time()}, frozen=True)
        sync_decision(leader)
        check(read(runner) == binding, "runner drift")
        run_sha = digest(runner)
        start = read(META / "started.json")["started"]
        model = load_text_model(root, rank, world)
        check(
            len(model.model.layers) == 40
            and all(
                model.model.layers[i].layer_type == "linear_attention" for i in LAYERS
            ),
            "model identity",
        )
        first = [lookup[s] for s in plan["units"][0]["ids"]]
        report = probe(model, first, pad, vectors)
        if leader:
            save(META / "preflight.json", report, frozen=True)
            print("PREFLIGHT", report, flush=True)
        records = 0
        for stage, units, labels in schedule(plan):
            task = "wiki" if stage == "wiki" else "occupation"
            for j, unit in enumerate(units):
                name = f"{stage}-{j:03}"
                receipt = RUN / "raw" / f"{name}.npz"
                ref = RUN / "raw" / f"clean-{task}-{j:03}.json"
                records += len(unit["ids"]) * len(labels)
                if sync_decision(
                    leader and complete(receipt, run_sha) and ref.exists()
                ):
                    continue
                if sync_decision(leader and time.time() - start >= 43 * 3600 - 600):
                    raise TimeoutError("study budget")
                batch = Batch(
                    model, [lookup[s] for s in unit["ids"]], unit["width"], pad
                )
                if stage.startswith("control"):
                    check(ref.is_file(), "missing clean digest")
                values = score(
                    batch,
                    labels,
                    [] if task == "wiki" else answers,
                    vectors,
                    ref,
                    leader,
                )
                if leader:
                    commit(receipt, run_sha, values)
                    status = {
                        "stage": stage,
                        "batch": j + 1,
                        "of": len(units),
                        "records": records,
                        "elapsed": time.time() - start,
                    }
                    save(RUN / "logs/status.json", status)
                    print("PROGRESS", status, flush=True)
                del batch
        check(records == plan["records"], "planned records")
        if leader:
            save(
                META / "complete.json",
                {
                    "runner": run_sha,
                    "records": records,
                    "finished": time.time(),
                    "elapsed": time.time() - start,
                },
                frozen=True,
            )
            print("FOLLOWUP COMPLETE", records, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
