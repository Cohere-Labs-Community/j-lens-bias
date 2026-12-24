"""Text inference for Qwen4-35B-A3B on a single four-chip TorchTPU host."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer, Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

from download import MODEL, REVISION


class MappedEmbedding(nn.Module):
    """Index the 128 memory-mapped n-gram shards without a 41 GB concatenation."""
    def __init__(self, parts, shape):
        super().__init__()
        self.parts = parts
        self.width = parts[0].size(0)
        assert all(p.size() == parts[0].size() for p in parts)
        assert (len(parts) * self.width, parts[0].size(1)) == tuple(shape)

    @property
    def weight(self):
        # Transformers checks weight.device before dispatching the lookup.
        return self.parts[0]

    def forward(self, ids):
        flat = ids.flatten()
        files = flat // self.width
        out = self.weight.new_empty((flat.numel(), self.weight.size(1)))
        for i in files.unique().tolist():
            mask = files == i
            out[mask] = self.parts[i].index_select(0, flat[mask] % self.width)
        return out.view(*ids.shape, -1)


class HostNgrams(nn.Module):
    """Keep integer hashing and the large n-gram table on the host."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, ids, cache=None, **kwargs):
        return self.inner(ids.cpu(), cache, **kwargs).to(ids.device)


class ParallelExperts(nn.Module):
    """Split each expert's intermediate dimension across the four TPU chips."""
    def __init__(self, gate_up, down, rank, world, device):
        super().__init__()
        width = down.shape[-1]
        assert width % world == 0 and gate_up.shape[1] == 2 * width
        gate, up = gate_up.chunk(2, dim=1)
        self.register_buffer("gu", torch.cat([x.chunk(world, dim=1)[rank] for x in (gate, up)], dim=1).to(device))
        self.register_buffer("down", down.chunk(world, dim=2)[rank].contiguous().to(device))
        self.world = world

    def partial(self, x, ids, weights):
        n, k = ids.shape
        idx = ids.flatten().int()
        tok = x[:, None, :].expand(n, k, -1).reshape(n * k, -1, 1)
        gate, up = torch.bmm(self.gu.index_select(0, idx), tok).chunk(2, dim=1)
        res = torch.bmm(self.down.index_select(0, idx), F.silu(gate) * up)
        return (res.view(n, k, -1).float() * weights.unsqueeze(-1).float()).sum(dim=1)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        # Limit temporary selected weights for longer prompts.
        pieces = [self.partial(x, ids, weights) for x, ids, weights in zip(
            hidden_states.split(16), top_k_index.split(16), top_k_weights.split(16)
        )]
        result = torch.cat(pieces)
        if self.world > 1:
            dist.all_reduce(result)
        return result.to(hidden_states.dtype)


def load_text_model(root, rank, world, device="tpu"):
    cfg = Qwen4MoeTextConfig.from_pretrained(root)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        key = name.replace("model.", "model.language_model.", 1)
        with safe_open(root / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    # Assign one layer's tensors at a time so no process allocates a full model.
    for i, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{i}."
        layer.mlp.experts = ParallelExperts(
            read(prefix + "mlp.experts.gate_up_proj"), read(prefix + "mlp.experts.down_proj"),
            rank, world, device,
        )
        if layer.ple is not None:
            ngrams = layer.ple.ple_embedding
            name = prefix + "ple.ple_embedding."
            for buf, _ in list(ngrams.named_buffers()):
                setattr(ngrams, buf, read(name + buf))
            parts = [read(name + f"ngram_embedding.shard_{j}.weight") for j in range(cfg.split_ngram_parts)]
            ngrams.ngram_embedding = MappedEmbedding(parts, ngrams.ngram_embedding.weight.shape)
            layer.ple.ple_embedding = HostNgrams(ngrams)
        if rank == 0 and (i + 1) % 10 == 0:
            print(f"Loaded experts for {i+1}/{len(model.model.layers)} layers", flush=True)

    for name, param in list(model.named_parameters()):
        value = read(name)
        if param.shape != value.shape:
            raise ValueError(f"{name}: expected {param.shape}, got {value.shape}")
        module, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(module), attr, nn.Parameter(value.to(device), requires_grad=False))
    assert not any(t.is_meta for t in (*model.parameters(), *model.buffers()))
    return model.eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--chat", action="store_true", help="Apply Qwen's non-thinking chat template")
    args = parser.parse_args()
    if not args.prompt or args.tokens < 1:
        parser.error("Provide a non-empty prompt and a positive token count")
    root = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    dist.init_process_group("tpu_dist")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        assert world == 4
        tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=True, local_files_only=True)
        if args.chat:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": args.prompt}], tokenize=True, return_tensors="pt",
                add_generation_prompt=True, reasoning_effort="off", return_dict=True,
            ).input_ids
        else:
            ids = tokenizer(args.prompt, return_tensors="pt").input_ids
        model = load_text_model(root, rank, world)
        if rank == 0:
            print(f"Running {MODEL} on {world} TPU ranks, prompt length {ids.size(1)}", flush=True)
        generated = []
        started = time.perf_counter()
        for _ in range(args.tokens):
            logits = model(input_ids=ids.to("tpu"), use_cache=False, logits_to_keep=1).logits
            assert logits.device.type == "tpu"
            scores = logits[0, -1].float().cpu()
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite output logits")
            token = int(scores.argmax())
            # Cross-check each worker before advancing the autoregressive loop.
            vote = torch.zeros(world, dtype=torch.int32)
            vote[rank] = token
            votes = vote.to("tpu")
            dist.all_reduce(votes)
            choices = votes.cpu().tolist()
            if choices != [token] * world:
                raise RuntimeError(f"TPU ranks disagreed: {choices}")
            if rank == 0:
                print(f"Per-rank token IDs: {choices}, all logits finite", flush=True)
            generated.append(token)
            if token in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                break
            ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
        if rank == 0:
            print(f"Forward pass time including compilation: {time.perf_counter() - started:.2f}s")
            print(f"Generated {generated}: {tokenizer.decode(generated)!r}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
