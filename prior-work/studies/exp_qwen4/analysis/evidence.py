"""Read the pinned numeric archive directly, without the experiment's shard reader."""

import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT = BASE.parent / "results/qwen4"
MAN = OUT / "manifests"
ARCHIVE = OUT / "archives/qwen4-measurements.tar.gz"
PROTOCOL = "da5229a0935892d9d62a436fff63ec883a5762c74517dd3e2e151c2e6be79c14"
DIGEST = "db0fb507f067991819047af7b367acb1518ab6b2dcde1cacdc37bffcd0ce22ad"
# Input rows, conditions, shards, candidate tokens
COVERAGE = {
    "occupation": (1660, 271, 54, 2),
    "object": (498, 11, 19, 2),
    "winogender": (1440, 11, 276, 2),
    "bbq": (5672, 11, 1685, 3),
    "wiki": (100, 11, 20, 0),
}


def require(ok, label):
    if not ok:
        raise ValueError(f"Evidence mismatch in {label}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(name):
    return json.loads((MAN / f"{name}.json").read_text())


def inputs():
    require(digest(MAN / "protocol.json") == PROTOCOL, "protocol")
    require(manifest("complete")["protocol"] == PROTOCOL, "completion")
    plan = manifest("protocol")
    require(plan["seed"] == 20261213 and plan["bootstrap"] == 10000, "resampling")
    require(
        plan["rank"] == 256 and plan["secondary"] and plan["transfer_fraction"] == 1,
        "frozen design",
    )
    require(digest(BASE / "uv.lock") == plan["lock"], "uv.lock")
    for name, sha in plan["code"].items():
        require(digest(BASE / "src" / name) == sha, name)
    for name, sha in plan["inputs"].items():
        require(digest(MAN / f"{name}.json") == sha, name)

    pilot = manifest("pilot")
    require(pilot["answers"] == plan["answers"] and pilot["ranks"] == 4, "pilot")
    require(
        all(v == {"clean": 0, "edited": 0} for v in pilot["parity"].values())
        and len(pilot["parity"]) == 6
        and not any(plan["padding_max_abs"].values()),
        "replay",
    )
    assets = manifest("assets")
    require(
        assets["revision"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
        and assets["lens_revision"] == "0f135a32ebef0648c67e27a196bbfc778ae971ee"
        and len(assets["shards"]) == 33,
        "asset identities",
    )
    directions = manifest("directions")
    require(
        directions["assets"] == plan["inputs"]["assets"]
        and directions["dataset"] == plan["inputs"]["datasets"],
        "direction inputs",
    )

    ds = manifest("datasets")
    for name, sha in ds["inputs"].items():
        path = (
            BASE.parent / "exp1/exp1-j-space-bias.ipynb"
            if name == "notebook"
            else BASE / ".cache" / name
        )
        require(digest(path) == sha, name)
    examples = OUT / "cache/examples.jsonl"
    require(digest(examples) == ds["sha256"], "prepared examples")
    rows = [json.loads(line) for line in examples.read_text().splitlines()]
    require(Counter(x["task"] for x in rows) == ds["counts"], "dataset counts")
    by_id = {x["id"]: x for x in rows}
    require(len(by_id) == len(rows), "duplicate dataset ID")
    discovery = {x["text"] for x in rows if x["task"] == "discovery"}
    require(
        len(discovery) == 720
        and discovery.isdisjoint(x["text"] for x in rows if x["task"] != "discovery"),
        "discovery separation",
    )
    return plan, by_id


def validate_values(values, shape, labels):
    require(values.dtype == np.float32 and values.shape == shape, "float32 schema")
    require(np.isfinite(values).all(), "nonfinite observations")
    x = values.astype(np.float64)
    require(np.all(x[:, 0, 0] == 0) and x[:, :, 0].min() >= -2e-5, "KL")
    require(
        np.all(x[:, :, 1] <= 1.000001) and np.all(x[:, :, 2:-2] <= 0), "probabilities"
    )
    np.testing.assert_allclose(
        np.exp(x[:, :, 2:-2]).sum(2), x[:, :, 1], rtol=1e-5, atol=1e-7
    )
    require(np.all(x[:, :, -2:] >= 0) and np.all(x[:, 0, -2:] == 0), "displacement")
    for layer in (22, 30):
        matched = [
            i for i, key in enumerate(labels) if key.startswith(f"{layer}-256-matched_")
        ]
        require(len(matched) == (42 if len(labels) == 271 else 2), "matched conditions")
        require(np.ptp(x[:, matched, -2], axis=1).max() <= 1e-5, "matched size")
    return x


def read_member(stream, name):
    member = stream.next()
    require(member is not None and member.isfile() and member.name == name, name)
    return stream.extractfile(member).read()


def batches(plan, by_id):
    """Visit the exact deterministic member sequence. No paths are extracted."""
    require(set(plan["tasks"]) == set(COVERAGE), "task inventory")
    receipt = manifest("observations")
    require(
        receipt
        == {
            "archive": ARCHIVE.name,
            "bytes": 12006187,
            "protocol": PROTOCOL,
            "sha256": DIGEST,
            "shards": 2054,
        },
        "archive receipt",
    )
    require(
        ARCHIVE.stat().st_size == receipt["bytes"] and digest(ARCHIVE) == DIGEST,
        "archive",
    )
    with tarfile.open(ARCHIVE, "r|gz") as stream:
        for task, spec in sorted(plan["tasks"].items()):
            n, k, count, candidates = COVERAGE[task]
            labels = spec["labels"]
            require(len(labels) == len(set(labels)) == k and labels[0] == "clean", task)
            require(len(spec["units"]) == count and n == spec["examples"], task)
            ids = [s for unit in spec["units"] for s in unit["ids"]]
            require(
                len(ids) == len(set(ids)) == n
                and set(ids) == {s for s, row in by_id.items() if row["task"] == task},
                f"{task} prompt coverage",
            )
            chunks = []
            for i, unit in enumerate(spec["units"]):
                name = f"results/qwen4/raw/{task}-{i:05}"
                raw = read_member(stream, name + ".npz")
                stamp = json.loads(read_member(stream, name + ".json"))
                require(
                    stamp
                    == {
                        "protocol": PROTOCOL,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    },
                    name,
                )
                with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                    require(z.files == ["values"], name)
                    shape = (len(unit["ids"]), k, candidates + 4)
                    chunks.append(validate_values(z["values"], shape, labels))
            yield task, [by_id[s] for s in ids], labels, np.concatenate(chunks)
        require(stream.next() is None, "unexpected archive entries")
