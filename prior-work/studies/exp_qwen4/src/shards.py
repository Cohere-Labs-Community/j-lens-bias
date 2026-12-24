"""Atomic, independently verifiable per-batch measurements."""

import hashlib
from pathlib import Path

import numpy as np

from common import digest, read, save


def axes_hash(axes):
    sha = hashlib.sha256()
    for label, vec in sorted(axes.items()):
        sha.update(label.encode())
        sha.update(vec.tobytes())
    return sha.hexdigest()


def complete(path: Path, protocol):
    receipt = path.with_suffix(".json")
    if not receipt.exists():
        return False
    entry = read(receipt)
    if entry["protocol"] != protocol:
        raise ValueError(f"Incompatible measurements at {path}")
    return path.is_file() and entry["sha256"] == digest(path)


def commit(path, protocol, values):
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid measurement in {path}")
    tmp = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, values=values)
    tmp.replace(path)
    save(path.with_suffix(".json"), dict(protocol=protocol, sha256=digest(path)))


def load(path, protocol, shape):
    if not complete(path, protocol):
        raise ValueError(f"Incomplete shard {path.name}")
    with np.load(path, allow_pickle=False) as z:
        values = z["values"]
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid values for {path}")
    return values
