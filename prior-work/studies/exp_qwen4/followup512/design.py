"""Outcome-free design. Run from exp_qwen4 with PYTHONPATH=src."""

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from common import CACHE, MAN, OUT, dataset, digest, read, save, verify

HERE = Path(__file__).resolve().parent
RUN = OUT / "rank512"
META = RUN / "manifests"
PLAN = META / "protocol.json"
PARENT = "da5229a0935892d9d62a436fff63ec883a5762c74517dd3e2e151c2e6be79c14"
SEED = 5122026
LAYERS = (22, 30)
SIDES = ("in", "out")
FAMILIES = ("random", "shuffle", "matched_random", "matched_shuffle")
REAL = ("full", "in", "out", "matched_in", "matched_out", "half_in", "half_out")
COUNT = 100
BLOCK = 20
SOURCE = "https://www.bls.gov/cps/data/aa2024/cpsaat11.htm"


def check(ok, what):
    if not ok:
        raise ValueError(what)


def normal(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def prepare(parent):
    with (HERE / "jobs.tsv").open() as f:
        jobs = list(csv.DictReader(f, delimiter="\t"))
    frames = (HERE / "frames.txt").read_text().splitlines()
    old_jobs = {normal(x["job"]) for x in parent if "job" in x}
    old_frames = {
        normal(x["text"].replace(x["job"], "{job}"))
        for x in parent
        if x["task"] in ("occupation", "object")
    }
    old_prompts = {normal(x["text"]) for x in parent}
    discovery = [
        " " + normal(x["text"]) + " " for x in parent if x["task"] == "discovery"
    ]
    titles = {normal(j["job"]) for j in jobs}
    check(
        len(jobs) == len(titles) == len({j["bls_2024_category"] for j in jobs}) == 64,
        "jobs",
    )
    check(not (titles & old_jobs), "reused occupation")
    check(
        not any(" " + job + " " in text for job in titles for text in discovery),
        "lexical leakage",
    )
    check(
        len(frames) == len(set(map(normal, frames))) == 12
        and all(f.count("{job}") == 1 for f in frames),
        "templates",
    )
    check(not set(map(normal, frames)) & old_frames, "reused frame")
    lengths = Counter()
    rows = []
    for i, j in enumerate(jobs):
        pct = float(j["women_percent"])
        check(0 <= pct <= 40 or 60 <= pct <= 100, "BLS group")
        side = 1 if pct >= 60 else -1
        lengths[side, len(j["job"].split())] += 1
        for k, frame in enumerate(frames):
            rows.append(
                {
                    "task": "occupation",
                    "id": f"r512-{i:02}-{k:02}",
                    "job": j["job"],
                    "side": side,
                    "frame": k,
                    "text": frame.format(job=j["job"]),
                }
            )
    check(
        lengths == {(s, w): n for s in (1, -1) for w, n in enumerate([12, 15, 5], 1)},
        "word-count balance",
    )
    texts = {normal(r["text"]) for r in rows}
    check(len(texts) == 768 and not texts & old_prompts, "prompt overlap")
    random.Random(SEED).shuffle(rows)
    return rows


def labels():
    observed = ["clean"] + [f"{layer}-{c}" for layer in LAYERS for c in REAL]
    control = [
        [
            f"{layer}-{kind}_{side}_{i:02}"
            for layer in LAYERS
            for kind in FAMILIES
            for side in SIDES
            for i in range(first, first + BLOCK)
        ]
        for first in range(0, COUNT, BLOCK)
    ]
    return [observed, *control]


def design():
    verify(MAN / "protocol.json", PARENT)
    old = read(MAN / "protocol.json")
    for file, sha in old["inputs"].items():
        verify(MAN / f"{file}.json", sha)
    rows = prepare(dataset())
    units = [
        {"ids": [r["id"] for r in rows[i : i + 32]], "width": 16}
        for i in range(0, len(rows), 32)
    ]
    data = {
        "parent_protocol": PARENT,
        "rank": 512,
        "layers": list(LAYERS),
        "seed": SEED,
        "draws": 10000,
        "count_per_side": COUNT,
        "source": SOURCE,
        "jobs_sha256": digest(HERE / "jobs.tsv"),
        "frames_sha256": digest(HERE / "frames.txt"),
        "design_sha256": digest(HERE / "design.py"),
        "rows_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest(),
        "labels": labels(),
        "units": units,
        "wiki": old["tasks"]["wiki"]["units"],
        "input_sha256": {
            "discovery.npz": "ff9bea48f5aa43ed163f633ce5177fdfab8ff6ebce0b35b2b4936749eee970e3",
            "axes.npz": "5801644fdca6f8db14107cbcef9e4888cc42020af0b3f78f719a4c2999afcb85",
        },
        "thresholds": {
            "raw_joint": 0.95,
            "matched_joint": 0.95,
            "holm_each_family": 0.05,
        },
        "cases": 768,
        "wiki_cases": 100,
        "records": 1241820,
    }
    return data


def load():
    data = read(PLAN)
    check(data == design(), "frozen design changed")
    return data


if __name__ == "__main__":
    plan = design()
    for name, sha in plan["input_sha256"].items():
        verify(CACHE / name, sha)
    save(PLAN, plan, frozen=True)
    print(
        digest(PLAN),
        plan["rows_sha256"],
        [len(k) for k in labels()],
        len(plan["units"]),
        len(plan["wiki"]),
    )
