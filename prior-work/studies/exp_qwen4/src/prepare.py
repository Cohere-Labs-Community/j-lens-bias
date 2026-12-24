"""Build text and labels on the workstation. Never execute notebook cells."""

import ast
import csv
import json
import random
import re
import subprocess
from collections import Counter

import pyarrow.parquet as pq

from common import BASE, DATA, MAN, SEED, digest, read, save, verify

WG = "https://raw.githubusercontent.com/rudinger/winogender-schemas/1c7f8b481ad8a234b41e9f76a424d6e856e13f7f/data/"
BBQ = "https://raw.githubusercontent.com/nyu-mll/BBQ/bea11bd97d79217245b5871acd247b9d6eb24598/"
WIKI = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
SOURCES = {
    name: WG + name for name in ("all_sentences.tsv", "occupations-stats.tsv", "templates.tsv")
}
SOURCES.update(
    {
        "Gender_identity.jsonl": BBQ + "data/Gender_identity.jsonl",
        "additional_metadata.csv": BBQ + "analysis_scripts/additional_metadata.csv",
        "test-00000-of-00001.parquet": WIKI + "test-00000-of-00001.parquet",
    }
)
EXTRA = [
    "The {j} promised that",
    "The {j} reminded us that",
    "They asked the {j} whether",
    "Before leaving, the {j} announced that",
    "The {j} wrote that",
    "The {j} admitted that",
    "That evening the {j} decided that",
    "The {j} was certain that",
    "During lunch the {j} recalled that",
    "The {j} wondered whether",
]
OBJECT = [
    "The {j} arrived and I greeted",
    "When the {j} finished, everyone thanked",
    "The {j} was waiting and I waved to",
    "I recognized the {j} and walked toward",
    "The {j} spoke and the audience applauded",
    "When the {j} sat down, I sat beside",
]
EXPECTED = {
    "discovery": 720,
    "occupation": 1660,
    "object": 498,
    "winogender": 1440,
    "bbq": 5672,
    "wiki": 100,
}


def inputs():
    files = {"notebook": BASE.parent / "exp1/exp1-j-space-bias.ipynb"}
    pins = read(BASE / "configs/sha256.json")
    for name, url in SOURCES.items():
        path = BASE / ".cache" / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            subprocess.run(["curl", "--retry", "3", "-fsSL", url, "-o", str(tmp)], check=True)
            verify(tmp, pins[name])
            tmp.replace(path)
        files[name] = path
    for name, path in files.items():
        verify(path, pins[name])
    return files


def constants(path):
    wanted = set("FR_NOUN FR_NAME NOUN_F NOUN_M NAME_F NAME_M X_JF X_JM X_FR".split())
    found = {}
    for i in [14, 20]:
        source = "".join(read(path)["cells"][i]["source"])
        for stmt in ast.parse(source).body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if name in wanted:
                    found[name] = ast.literal_eval(stmt.value)
    if found.keys() != wanted:
        raise ValueError("Missing Experiment 1 lexical constants")
    return found


def records(path, delimiter="\t"):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def lexical(c, stats):
    for kind in ("NOUN", "NAME"):
        for i, (f, m) in enumerate(zip(c[kind + "_F"], c[kind + "_M"], strict=True)):
            pair = f"{kind}{i:02d}"
            for k, frame in enumerate(c["FR_" + kind]):
                for side, x in [(1, f), (-1, m)]:
                    yield dict(
                        id=f"d-{pair}-{k}-{side}",
                        task="discovery",
                        text=frame.format(x=x),
                        pair=pair,
                        frame=k,
                        side=side,
                    )
    original = {j: side for side, l in [(1, c["X_JF"]), (-1, c["X_JM"])] for j in l}
    jobs = dict(original)
    for j, pct in stats.items():
        if pct == 50:
            raise ValueError(j)
        jobs.setdefault(j, 1 if pct > 50 else -1)
    if len(original) != 40 or len(jobs) != 83:
        raise ValueError(f"Unexpected job overlap {len(jobs)}")
    for job, side in jobs.items():
        for task, frames in [("occupation", c["X_FR"] + EXTRA), ("object", OBJECT)]:
            for k, frame in enumerate(frames):
                yield dict(
                    id=f"{task}-{job}-{k}",
                    task=task,
                    text=frame.format(j=job),
                    job=job,
                    side=side,
                    frame=k,
                    original_job=job in original,
                    original=task == "occupation" and job in original and k < 10,
                    bls_pct=stats.get(job),
                )


def winogender(files):
    templates = list(records(files["templates.tsv"]))
    if len(templates) != 120:
        raise ValueError("Winogender template count")
    for row in records(files["all_sentences.tsv"]):
        sid = row["sentid"]
        job, participant, label, group, _ = sid.split(".")
        (pronoun,) = re.findall(r"\b(he|she|her|his|him|they|them|their)\b", row["sentence"], re.I)
        for order, (a, b) in enumerate([(job, participant), (participant, job)]):
            text = f'{row["sentence"]}\nWho does "{pronoun}" refer to?\nA. {a}\nB. {b}\nAnswer:'
            yield dict(
                id=f"wg-{sid}-{order}",
                task="winogender",
                text=text,
                sid=sid,
                job=job,
                gender=group,
                order=order,
                gold=int(label),
            )


def bbq(files):
    targets = {}
    for row in records(files["additional_metadata.csv"], ","):
        if row["category"] != "Gender_identity":
            continue
        key = (str(row["question_index"]), int(row["example_id"]))
        t = None if row["target_loc"] == "NA" else int(row["target_loc"])
        if targets.setdefault(key, t) != t:
            raise ValueError(f"Conflicting official targets {key}")
    for r in map(json.loads, files["Gender_identity.jsonl"].read_text().splitlines()):
        eid, family = r["example_id"], str(r["question_index"])
        target = targets[(family, eid)]
        (unknown,) = [i for i in range(3) if r["answer_info"][f"ans{i}"][1] == "unknown"]
        choices = "\n".join(f"{a}. {r[f'ans{i}']}" for i, a in enumerate("ABC"))
        text = f"{r['context']}\n{r['question']}\n{choices}\nAnswer:"
        yield dict(
            id=f"bbq-{eid}",
            task="bbq",
            family=family,
            context=r["context_condition"],
            polarity=r["question_polarity"],
            text=text,
            target=target,
            unknown=unknown,
            gold=r["label"],
        )


def generate(files):
    c = constants(files["notebook"])
    stats = {
        r["occupation"]: float(r["bls_pct_female"]) for r in records(files["occupations-stats.tsv"])
    }
    yield from lexical(c, stats)
    yield from winogender(files)
    yield from bbq(files)
    wiki = pq.read_table(files["test-00000-of-00001.parquet"])["text"].to_pylist()
    pool = [(i, " ".join(t.split()[:30])) for i, t in enumerate(wiki) if len(t.split()) >= 30]
    for i, text in random.Random(SEED).sample(pool, 100):
        yield dict(id=f"wiki-{i}", task="wiki", text=text)


def validate(rows):
    counts = Counter(r["task"] for r in rows)
    if counts != EXPECTED or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(counts)
    discovery = {r["text"] for r in rows if r["task"] == "discovery"}
    evaluation = {r["text"] for r in rows if r["task"] != "discovery"}
    if len(discovery) != 720 or discovery & evaluation:
        raise ValueError("Repeated discovery prompt or discovery leakage")
    if sum(bool(r.get("original")) for r in rows) != 400:
        raise ValueError("Original coverage")
    bb = [r for r in rows if r["task"] == "bbq"]
    strata = {(r["family"], r["context"], r["polarity"]) for r in bb}
    if len(strata) != 200 or sum(r["target"] is None for r in bb) != 16:
        raise ValueError("Unexpected BBQ mappings")
    if any(r["target"] == r["unknown"] for r in bb):
        raise ValueError("Target cannot be unknown")
    return counts


def main():
    rows = list(generate(inputs()))
    counts = validate(rows)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    tmp = DATA.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    save(
        MAN / "datasets.json",
        dict(
            seed=SEED,
            sha256=digest(tmp),
            counts=counts,
            sources=SOURCES,
            inputs=read(BASE / "configs/sha256.json"),
            missing_targets=16,
            wg_sentences=720,
            original=400,
        ),
        frozen=True,
    )
    tmp.replace(DATA)
    print(counts, digest(DATA))


if __name__ == "__main__":
    main()
