"""Shared storage and immutable input identities. No TPU imports here."""

import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE.parent / "results" / "qwen4"
MAN = OUT / "manifests"
CACHE = OUT / "cache"
RAW = OUT / "raw"
DATA = CACHE / "examples.jsonl"
SEED = 20261213
PRIMARY = (22, 30)
SECONDARY = (18, 24, 26, 34)
LAYERS = PRIMARY + SECONDARY
LENS = "lyraaaa/qwen4-rs-lenses"
LREV = "0f135a32ebef0648c67e27a196bbfc778ae971ee"
LFILE = "qwen4-35b-a3b/r-lens/lens.pt"
LSHA = "af29ca39cd51ef850c46226d44bf96f20beb51577dbf5d283328c022b76fe630"
INDEX = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
CONFIG = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")


def save(path, obj, frozen=False):
    payload = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if frozen and path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Refusing incompatible overwrite of {path}")
        return
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(payload)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def dataset():
    verify(DATA, read(MAN / "datasets.json")["sha256"])
    return [json.loads(line) for line in DATA.read_text().splitlines()]
