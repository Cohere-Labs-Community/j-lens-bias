"""Resumable runs: an append-only JSONL cache of per-prompt results, and stage files.

Ported from the J-Lens Bias week 4 `runcache.py`. A key is built from every field
that changes a result, including a fingerprint of the run's configuration, so a rerun
computes only what is new. Change a condition's definition and its key must change too
(rename it, or bump the fingerprint's version), or stale rows will be reused.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import pandas as pd
import torch


def fingerprint(config: dict) -> str:
    """A short stable hash of a configuration dict."""
    return hashlib.sha1(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]


class RunCache:
    def __init__(self, path: Path, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled
        self.rows: dict[str, dict] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue                      # a half-written last line from an interrupted run
                    self.rows[rec["_key"]] = rec
        self.hits = self.misses = 0

    @staticmethod
    def key(**parts) -> str:
        return "|".join(f"{k}={parts[k]}" for k in sorted(parts))

    def get(self, key: str) -> dict | None:
        if not self.enabled:
            return None
        rec = self.rows.get(key)
        self.hits += rec is not None
        self.misses += rec is None
        return rec

    def put(self, key: str, value: dict) -> dict:
        rec = {"_key": key, **value}
        self.rows[key] = rec
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec

    def __len__(self) -> int:
        return len(self.rows)

    def __repr__(self) -> str:
        return f"RunCache({self.path.name}, {len(self)} rows, {self.hits} hits / {self.misses} misses)"


def stage_csv(path: Path, compute: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Read a stage's CSV if it exists, otherwise compute it and write it."""
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    df = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def stage_tensor(path: Path, compute: Callable[[], object]):
    """Load a stage's tensors if saved, otherwise compute and save them."""
    path = Path(path)
    if path.exists():
        return torch.load(path, weights_only=False)
    obj = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    return obj
