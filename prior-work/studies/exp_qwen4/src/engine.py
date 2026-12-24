"""A forward suffix starts at the original BF16 injection, never at a subtracted residual."""

from contextlib import ExitStack
from time import perf_counter

import torch
import torch.distributed as dist

from common import LAYERS, SEED

CHOICES = {
    "occupation": [" she", " he"],
    "object": [" her", " him"],
    "winogender": [" A", " B"],
    "bbq": [" A", " B", " C"],
}
TOKEN_BUDGET = 256


def encode(tokenizer, rows):
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False)

    answers = {}
    for task, options in CHOICES.items():
        answers[task] = []
        for s in options:
            (token,) = ids(s)
            answers[task].append(token)
        if len(set(answers[task])) != len(options):
            raise ValueError(f"Duplicated answer token for {task}")
    for row in rows:
        row["tokens"] = ids(row["text"])
        for s, token in zip(
            CHOICES.get(row["task"], []), answers.get(row["task"], []), strict=True
        ):
            if ids(row["text"] + s) != row["tokens"] + [token]:
                raise ValueError(f"Answer boundary on {row['id']}: {s}")
    return answers


def batches(rows):
    # Right padding can never influence an earlier token under causal attention.
    # Limit shape variation and keep selected-expert temporaries bounded.
    rows = sorted(rows, key=lambda r: (len(r["tokens"]), r["id"]))
    start = 0
    while start < len(rows):
        size = len(rows[start]["tokens"])
        width = next(
            (w for w in [8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256] if size <= w), size
        )
        n = max(1, TOKEN_BUDGET // width)
        end = start + 1
        while end < min(len(rows), start + n) and len(rows[end]["tokens"]) <= width:
            end += 1
        yield rows[start:end], width
        start = end


def bind(stack, module, hook):
    stack.callback(module.register_forward_hook(hook).remove)


def edit(z, valid, u, magnitude=None):
    p = (z.float() * u).sum(-1)
    if magnitude is not None:
        p = torch.where(p < 0, -magnitude, magnitude)
    p = p * valid
    changed = (z.float() - p[..., None] * u).to(z.dtype)
    realized = (changed.float() - z.float()).square().sum(-1).sqrt()
    den = valid.sum(1)
    return changed, p.abs().sum(1) / den, realized.sum(1) / den


def check_votes(scores):
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    ids = scores.argmax(-1).int()
    votes = torch.zeros(4, len(ids), dtype=torch.int32)
    votes[dist.get_rank()] = ids
    votes = votes.to("tpu")
    dist.all_reduce(votes)
    if not (votes.cpu() == ids[None]).all():
        raise RuntimeError("Ranks disagree on top token")


class Batch:
    def __init__(self, model, rows, width, pad):
        self.model, self.layers = model, model.model.layers
        self.lengths = [len(r["tokens"]) for r in rows]
        self.valid = (
            (torch.arange(width)[None] < torch.tensor(self.lengths)[:, None]).float().to("tpu")
        )
        tokens = [r["tokens"] + [pad] * (width - len(r["tokens"])) for r in rows]
        self.ids = torch.tensor(tokens).to("tpu")
        self.z, self.inject, self.kwargs = {}, {}, {}

    def last(self, hidden):
        index = torch.tensor(self.lengths, dtype=torch.long).sub(1).view(-1, 1, 1).to(hidden.device)
        return hidden.gather(1, index.expand(-1, 1, hidden.size(-1)))[:, 0]

    def logits(self, mixed):
        scores = self.model.lm_head(self.last(mixed)).float().cpu()
        check_votes(scores)
        return scores

    def forward(self, capture=(), hook=None):
        with ExitStack() as stack:
            for i in capture:
                bind(stack, self.layers[i].mlp, lambda m, a, z, i=i: self.z.__setitem__(i, z))
                bind(
                    stack,
                    self.layers[i].mlp_hyper_connection,
                    lambda m, a, out, i=i: self.inject.__setitem__(i, out[1:]),
                )
                handle = self.layers[i + 1].register_forward_pre_hook(
                    lambda m, a, kw, i=i: self.kwargs.__setitem__(i, dict(kw)), with_kwargs=True
                )
                stack.callback(handle.remove)
            if hook is not None:
                i, fn = hook
                bind(stack, self.layers[i].mlp, lambda m, a, z: fn(z))
            out = self.model.model(input_ids=self.ids, use_cache=False)
            return self.logits(out.last_hidden_state)

    def replay(self, layer, z):
        residual, weights = self.inject[layer]
        h = residual + (z.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
        kw = self.kwargs[layer]
        if kw.get("cache") is not None:
            raise RuntimeError("Unexpected stateful cache")
        for i in range(layer + 1, len(self.layers)):
            h = self.layers[i](h, **kw)
        return self.logits(self.model.model.hyper_connection_mixer(h))


def measure(logits, clean_lp, answer_ids):
    lp = logits.log_softmax(-1)
    kl = (clean_lp.exp() * (clean_lp - lp)).sum(-1)
    selected = lp[:, answer_ids]
    return torch.cat((kl[:, None], selected.exp().sum(-1, keepdim=True), selected), dim=1)


def pilot(model, rows, pad):
    # Only timing and parity leave the pilot. No treatment outcomes are inspected.
    check = [
        {"tokens": r["tokens"]} for r in rows if r["task"] == "occupation" and len(r["tokens"]) <= 8
    ][:4]
    batch = Batch(model, check, 8, pad)
    base = batch.forward(LAYERS)
    first = Batch(model, check[:1], len(check[0]["tokens"]), pad)
    single = (
        model(input_ids=first.ids, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
    )
    clean_diff = (single - base[:1]).abs()
    if not torch.equal(single.argmax(-1), base[:1].argmax(-1)) or clean_diff.mean() > 0.1:
        raise ValueError(f"Batch parity failed {clean_diff.mean()}")
    parity = {}
    for i in LAYERS:
        z = batch.z[i]
        if z.shape != (len(check), 8, 2048) or batch.inject[i][1].shape[-1] != 4:
            raise ValueError("Hook shape")
        plain = batch.replay(i, z)
        torch.testing.assert_close(plain, base, atol=1e-5, rtol=1e-5)
        u = torch.randn(2048, generator=torch.Generator().manual_seed(SEED + i))
        u = (u / u.norm()).to(z.device)

        def change(x):
            return edit(x, batch.valid, u)[0]

        hooked = batch.forward(hook=(i, change))
        replay = batch.replay(i, change(z))
        torch.testing.assert_close(hooked, replay, atol=1e-5, rtol=1e-5)
        parity[i] = dict(
            clean=float((plain - base).abs().max()), edited=float((hooked - replay).abs().max())
        )
    timed = {}
    for task in ("occupation", "bbq"):
        choices = [r for r in rows if r["task"] == task]
        cases = list(batches(choices))
        items, width = cases[len(cases) // 2]
        batch = Batch(model, items, width, pad)
        batch.forward([22, 30])
        times = {}
        for i in [0, 22, 30]:

            def run():
                if not i:
                    return batch.forward([22, 30])
                z = batch.z[i]
                return batch.replay(i, edit(z, batch.valid, u)[0])

            clean = run().log_softmax(-1)
            start = perf_counter()
            for _ in range(3):
                measure(run(), clean, [0, 1])
            times[str(i)] = (perf_counter() - start) / 3
        timed[task] = dict(batch=len(items), width=width, seconds=times)
    return dict(
        parity=parity,
        batch_mean_abs=float(clean_diff.mean()),
        batch_max_abs=float(clean_diff.max()),
        timings=timed,
        ranks=4,
        token_budget=TOKEN_BUDGET,
    )
