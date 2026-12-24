"""Entry point for the four cooperating workers."""

import argparse
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from assets import paths
from common import CACHE, LAYERS, MAN, dataset, save
from engine import Batch, batches, encode, pilot
from qwen_tpu import load_text_model


def extract(model, rows, pad, rank):
    import numpy as np

    rows = [r for r in rows if r["task"] == "discovery"]
    ordered = []
    captures = {i: [] for i in LAYERS}
    for items, width in batches(rows):
        b = Batch(model, items, width, pad)
        b.forward(LAYERS)
        for i in LAYERS:
            value = b.last(b.z[i]).float().cpu()
            if rank == 0:
                captures[i].append(value)
        ordered.extend(r["id"] for r in items)
    if rank == 0:
        np.savez(
            CACHE / "discovery.npz",
            ids=ordered,
            **{str(i): torch.cat(captures[i]).numpy() for i in LAYERS},
        )
        print("Captured", len(ordered), "discovery examples on", LAYERS)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "extract", "run"])
    stage = parser.parse_args().stage
    started = time.time()
    dist.init_process_group("tpu_dist")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != 4 or not (MAN / "assets.json").exists():
            raise RuntimeError("Verify four workers and asset hashes first")
        root, _ = paths()
        tok = AutoTokenizer.from_pretrained(root, trust_remote_code=True, local_files_only=True)
        rows = dataset()
        answers = encode(tok, rows)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        model = load_text_model(root, rank, world)
        if len(model.model.layers) != 40 or any(
            model.model.layers[i].layer_type != "linear_attention" for i in LAYERS
        ):
            raise ValueError("Layer mismatch")
        if stage == "pilot":
            result = pilot(model, rows, pad)
            if rank == 0:
                result.update(answers=answers, started=started, elapsed=time.time() - started)
                save(MAN / "pilot.json", result, frozen=True)
                print(result)
        elif stage == "extract":
            extract(model, rows, pad, rank)
        else:
            from evaluate import evaluate

            evaluate(model, rows, pad, answers, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
