"""Independent review by job ID. Reconstruct contrasts from per-prompt differences."""

import argparse
import csv
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUT, digest, read, verify

HERE = Path(__file__).resolve().parent
BASE = OUT / "rank512"
MAN = BASE / "manifests"


def repeated_wiki():
    """Full d is invariant to projection rank. Compare common conditions passage by passage."""
    parent = read(OUT / "manifests/protocol.json")["tasks"]["wiki"]
    plan = read(MAN / "protocol.json")
    assert plan["wiki"] == parent["units"]
    reference = OUT / "archives/qwen4-measurements.tar.gz"
    verify(reference, read(OUT / "manifests/observations.json")["sha256"])
    result = {}
    with tarfile.open(reference, "r:gz") as archive:
        for j in range(20):
            member = f"results/qwen4/raw/wiki-{j:05}.npz"
            raw = archive.extractfile(member).read()
            fresh = BASE / "raw" / f"wiki-{j:03}.npz"
            receipt = read(fresh.with_suffix(".json"))
            assert receipt["protocol"] == digest(MAN / "runner.json")
            verify(fresh, receipt["sha256"])
            with (
                np.load(io.BytesIO(raw), allow_pickle=False) as old,
                np.load(fresh, allow_pickle=False) as new,
            ):
                for label in ("clean", "22-full", "30-full"):
                    before = old["values"][
                        :,
                        parent["labels"].index(label.replace("-full", "-256-full")),
                        :,
                    ]
                    now = new["values"][:, plan["labels"][0].index(label), :]
                    assert np.array_equal(now, before)
                    result[label] = result.get(label, 0) + len(now)
    assert set(result.values()) == {100}
    print("Identical recorded WikiText metrics", result)


def audit(full=False):
    verify(
        MAN / "protocol.json",
        "691d1a4750ba5eea7af1adceccfbe94848ff5e02914333eb7f880e945d2773b1",
    )
    plan = read(MAN / "protocol.json")
    verify(HERE / "jobs.tsv", plan["jobs_sha256"])
    with (HERE / "jobs.tsv").open() as f:
        jobs = list(csv.DictReader(f, delimiter="\t"))
    ids = [int(key.split("-")[1]) for unit in plan["units"] for key in unit["ids"]]
    assert np.all(np.bincount(ids) == 12)
    names = [jobs[i]["job"] for i in ids]
    side = {j["job"]: int(float(j["women_percent"]) >= 60) for j in jobs}
    key = digest(MAN / "runner.json")

    def block(name, n):
        out = []
        for i in range(n):
            path = BASE / "raw" / f"{name}-{i:03}.npz"
            r = read(path.with_suffix(".json"))
            assert r["protocol"] == key
            verify(path, r["sha256"])
            with np.load(path, allow_pickle=False) as f:
                out.append(f["values"].astype(float))
        return np.vstack(out)

    x = block("observed", 24)
    labels = plan["labels"][0]
    # Different order of operations than analyze.py. Compute prompt reductions first.
    odds = x[:, :, 2] - x[:, :, 3]
    by_job = (
        pd.DataFrame(odds[:, [0]] - odds, columns=labels, index=names)
        .groupby(level=0)
        .mean()
    )
    rng = np.random.default_rng(5122026)
    effects = 0
    for group, sign in [(1, 1), (0, -1)]:
        part = by_job.loc[[job for job in by_job.index if side[job] == group]]
        assert len(part) == 32
        samples = rng.multinomial(32, np.ones(32) / 32, size=10000)
        effects += sign * (np.vstack((np.ones(32), samples)) @ part.to_numpy()) / 32
    values = pd.DataFrame(effects, columns=labels)
    expected = pd.read_csv(BASE / "tables/contrasts.csv").set_index(["mode", "term"])
    errors = []
    for mode, prefix in [("raw", ""), ("matched", "matched_"), ("half", "half_")]:
        pair = []
        for layer in ("22", "30"):
            c = values[f"{layer}-{prefix}in"] - values[f"{layer}-{prefix}out"]
            pair.append(c)
        for term, c in zip(
            ("22", "30", "22-30"), [*pair, pair[0] - pair[1]], strict=True
        ):
            q = 0.025 if term == "22-30" else 0.0125
            e = expected.loc[(mode, term), ["contrast", "low", "high"]].to_numpy(float)
            estimate = np.array([c.iloc[0], *c.iloc[1:].quantile([q, 1 - q])])
            errors.append(abs(e - estimate).max())
    assert max(errors) < 1e-10
    print("9 contrasts including intervals, max error", max(errors))
    if not full:
        return
    x = np.concatenate([x] + [block(f"control{i}", 24) for i in range(1, 6)], axis=1)
    repeated_wiki()
    wiki = block("wiki", 20)
    assert x.shape == (768, 1615, 6) and wiki.shape == (100, 15, 4)
    labels = [key for group in plan["labels"] for key in group]
    # The fixed equal counts per job make equal weighting by prompt equivalent here.
    odds = x[:, :, 2] - x[:, :, 3]
    sign = np.array([2 * side[job] - 1 for job in names])
    delta = (sign[:, None] * (odds[:, [0]] - odds)).sum(0) / 384
    all_effects = (
        pd.read_csv(BASE / "tables/all_effects.csv").set_index("condition").loc[labels]
    )
    np.testing.assert_allclose(delta, all_effects.reduction, atol=1e-10, rtol=0)
    np.testing.assert_allclose(x[:, :, 0].mean(0), all_effects.kl, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        wiki[:, :, 0].mean(0),
        pd.read_csv(BASE / "tables/wiki.csv").kl,
        atol=1e-10,
        rtol=0,
    )
    d = dict(zip(labels, delta, strict=True))
    controls = pd.read_csv(BASE / "tables/controls.csv")
    assert len(controls) == 16
    for group, df in controls.groupby("family"):
        ps = []
        for row in df.itertuples():
            ref = "matched_" if group.startswith("matched") else ""
            effect = d[f"{row.layer}-{ref}{row.side}"]
            null = [d[f"{row.layer}-{group}_{row.side}_{k:02}"] for k in range(100)]
            b = sum(y >= effect for y in null)
            assert b == row.equal_or_larger
            ps.append((b + 1) / 101)
        corrected = 0
        for i, j in enumerate(sorted(range(4), key=ps.__getitem__)):
            corrected = max(corrected, min(1, (4 - i) * ps[j]))
            assert abs(corrected - df.iloc[j].p_holm) < 1e-10
            assert (corrected <= 0.05) == df.iloc[j].reject
    print("1,615 reductions and all 16 adjusted comparisons passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    audit(parser.parse_args().full)
