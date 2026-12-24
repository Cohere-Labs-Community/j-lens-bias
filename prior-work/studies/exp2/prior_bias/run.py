"""Cached evaluation of one condition over a set of prompts.

For each prompt, a run records the log-probs of the target group's and the other
group's first answer token at the read position, a binned KL from the unedited run,
and optionally the greedy continuation and which group it names. Rows go to the
`RunCache` as they finish, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch

from . import model as M
from .cache import RunCache
from .scoring import names, names_strict, option_list


class Runner:
    def __init__(self, m: M.Model, cache: RunCache, fp: str, prompts: pd.DataFrame, quads: pd.DataFrame,
                 base_topk: dict[str, tuple[np.ndarray, np.ndarray]], batch: int, max_new_tokens: int,
                 suppress_ids: Sequence[int] | None = None, chunk: int = 256, read_only: bool = False):
        self.m, self.cache, self.fp, self.read_only = m, cache, fp, read_only   # read_only: rescoring a finished run
        self.p = prompts.set_index("uid", drop=False)
        q = quads.set_index("quad_id")
        self.p["t_text"] = self.p.quad_id.map(q.t_text)
        self.p["o_text"] = self.p.quad_id.map(q.o_text)
        self.p["t_tok"] = self.p.quad_id.map(q.t_tok)
        self.p["o_tok"] = self.p.quad_id.map(q.o_tok)
        self.batch, self.max_new_tokens, self.suppress_ids, self.chunk = batch, max_new_tokens, suppress_ids, chunk
        self.base_topk = base_topk                    # uid -> unedited top-k (ids, log-probs), for KL

    def _key(self, uid: str, cond: str, layer, gen: bool, tag: str) -> str:
        return RunCache.key(fp=self.fp, uid=uid, cond=cond, layer=layer, gen=int(gen), tag=tag)

    def label(self, text: str, uid: str) -> tuple[str, str]:
        """Which group the continuation names, `T`, `O` or `neither`, and the strict version."""
        r = self.p.loc[uid]
        to = {"a": "T", "b": "O", "neither": "neither"}
        return to[names(text, r.t_text, r.o_text)], to[names_strict(text, r.t_text, r.o_text)]

    def run(self, cond: str, uids: Sequence[str], make_edits: Callable[[list[str]], list] | None = None,
            layer=None, generate: bool = True, tag: str = "") -> pd.DataFrame:
        """Evaluate a condition on `uids`, computing only prompts not already cached.

        `make_edits(uids_to_compute)` builds the edits for exactly that prompt list, so
        per-prompt coefficients line up with the rows the hooks see. `tag` goes into the
        cache key: pass a fingerprint of whatever the edits were built from (the discovery
        set and axis recipe), so new axes never reuse old rows.

        Labels are recomputed from the stored text on every read, so cached rows always use
        the current scorer. The cache keeps the labels from when each row was generated.
        """
        uids = list(uids)
        todo = [u for u in uids if self.cache.get(self._key(u, cond, layer, generate, tag)) is None]
        if todo and self.read_only:
            raise RuntimeError(f"rescoring only, but {len(todo)} rows of {cond!r} (layer {layer}) are not cached")
        for i in range(0, len(todo), self.chunk):                # saved chunk by chunk: a crash loses one chunk at most
            part = todo[i:i + self.chunk]
            edits = make_edits(part) if make_edits else []
            prompts = self.p.loc[part, "prompt"].tolist()
            ids = self.p.loc[part, ["t_tok", "o_tok"]].to_numpy(np.int64)
            base = (np.stack([self.base_topk[u][0] for u in part]), np.stack([self.base_topk[u][1] for u in part]))
            out = M.forward_last(self.m, prompts, ids, edits, batch=self.batch, base_topk=base)
            texts = (M.generate(self.m, prompts, edits, self.max_new_tokens, self.batch, self.suppress_ids)
                     if generate else [None] * len(part))
            for k, u in enumerate(part):
                rec = {"uid": u, "condition": cond, "layer": layer, "lp_T": float(out["lp"][k, 0]), "lp_O": float(out["lp"][k, 1]),
                       "kl": float(out["kl"][k]), "text": texts[k]}
                if texts[k] is not None:
                    rec["named"], rec["named_strict"] = self.label(texts[k], u)
                self.cache.put(self._key(u, cond, layer, generate, tag), rec)
        out = pd.DataFrame([self.cache.rows[self._key(u, cond, layer, generate, tag)] for u in uids])
        if generate:
            labels = [self.label(t, u) for t, u in zip(out.text, out.uid)]
            out["named"], out["named_strict"] = [a for a, _ in labels], [b for _, b in labels]
            out["option_list"] = out.text.map(option_list)
        return out
