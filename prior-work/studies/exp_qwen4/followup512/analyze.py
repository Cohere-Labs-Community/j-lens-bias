"""CPU audit and paired statistics for the separate rank-512 run."""

import argparse
import re
from itertools import chain

import numpy as np
import pandas as pd
from design import (
    COUNT,
    FAMILIES,
    HERE,
    LAYERS,
    META,
    PLAN,
    RUN,
    SEED,
    SIDES,
    check,
    load,
    prepare,
)

from common import dataset, digest, read, verify
from shards import load as read_shard

EXPECTED = "691d1a4750ba5eea7af1adceccfbe94848ff5e02914333eb7f880e945d2773b1"
TABLES = RUN / "tables"
MODES = {"raw": "", "matched": "matched_", "half": "half_"}


def validate():
    verify(PLAN, EXPECTED)
    plan = load()
    runner = read(META / "runner.json")
    for name, sha in runner["code"].items():
        verify(HERE / name, sha)
    verify(META / "axes.json", runner["axes_sha256"])
    check(
        runner["protocol"] == read(META / "axes.json")["protocol"] == EXPECTED,
        "protocol mismatch",
    )
    probe = read(META / "preflight.json")
    check(
        probe["ranks"] == 4
        and probe["padding_max_abs"] <= 1e-5
        and max(max(d.values()) for d in probe["checks"].values()) <= 1e-5,
        "preflight",
    )
    return plan, digest(META / "runner.json")


def stage(plan, sha, name, block):
    wiki = name == "wiki"
    task = "wiki" if wiki else "occupation"
    units = plan["wiki" if wiki else "units"]
    ids = [s for u in units for s in u["ids"]]
    check(len(ids) == len(set(ids)) == (100 if wiki else 768), f"duplicate IDs {name}")
    labels = plan["labels"][block]
    arrays = []
    for j, u in enumerate(units):
        path = RUN / "raw" / f"{name}-{j:03}.npz"
        ref = read(RUN / "raw" / f"clean-{task}-{j:03}.json")
        check(re.fullmatch("[a-f0-9]{64}", ref["sha256"]), "clean digest")
        arrays.append(
            read_shard(path, sha, (len(u["ids"]), len(labels), 4 if wiki else 6))
        )
    x = np.concatenate(arrays).astype(np.float64)
    check(x[:, :, 0].min() >= -2e-5 and np.all(x[:, :, -2:] >= 0), "invalid KL or norm")
    if not block:
        check(np.all(x[:, 0, 0] == 0) and np.all(x[:, 0, -2:] == 0), "clean KL/norm")
    np.testing.assert_allclose(
        np.exp(x[:, :, 2:-2]).sum(2), x[:, :, 1], rtol=1e-5, atol=1e-7
    )
    return x


def verify_matching(x, labels):
    for layer in LAYERS:
        match = [
            j for j, key in enumerate(labels) if key.startswith(f"{layer}-matched_")
        ]
        check(len(match) == (2 if len(labels) == 15 else 402), "matched count")
        size = x[:, match[0], -2]
        np.testing.assert_allclose(np.ptp(x[:, match, -2], axis=1), 0, atol=1e-5)
        for side in SIDES:
            raw = x[:, labels.index(f"{layer}-{side}"), -2]
            half = x[:, labels.index(f"{layer}-half_{side}"), -2]
            check(np.all(size <= raw + 1e-5), "excess displacement")
            np.testing.assert_allclose(2 * half, size, atol=1e-5)


def estimates(rows, odds):
    """Bootstrap matched job means, stratified by 2024 BLS side."""
    order = np.argsort([r["job"] for r in rows], kind="stable")
    titles = np.array([rows[i]["job"] for i in order]).reshape(64, 12)
    side = np.array([rows[i]["side"] for i in order]).reshape(64, 12)
    check(
        len(np.unique(titles)) == 64
        and (titles == titles[:, :1]).all()
        and (side == side[:, :1]).all()
        and (side[:, 0] == 1).sum() == 32,
        "unbalanced jobs",
    )
    means = odds[order].reshape(64, 12, -1).mean(1)
    rng = np.random.default_rng(SEED)
    total = np.zeros((10001, odds.shape[1]))
    for sign in (1, -1):
        jobs = means[side[:, 0] == sign]
        weights = rng.multinomial(32, np.repeat(1 / 32, 32), size=10000)
        total[0] += sign * jobs.mean(0)
        total[1:] += sign * (weights @ jobs) / 32
    return total[0], total[:, [0]] - total


def contrast_table(labels, delta):
    rows = []
    for mode, prefix in MODES.items():
        pair = []
        for layer in LAYERS:
            i, j = [labels.index(f"{layer}-{prefix}{s}") for s in SIDES]
            samples = delta[:, i] - delta[:, j]
            pair.append(samples)
            lo, hi = np.quantile(samples[1:], [0.0125, 0.9875])
            rows.append(
                [mode, str(layer), delta[0, i], delta[0, j], samples[0], lo, hi, 0.975]
            )
        diff = pair[0] - pair[1]
        lo, hi = np.quantile(diff[1:], [0.025, 0.975])
        rows.append([mode, "22-30", np.nan, np.nan, diff[0], lo, hi, 0.95])
    return pd.DataFrame(
        rows,
        columns=[
            "mode",
            "term",
            "inside",
            "outside",
            "contrast",
            "low",
            "high",
            "coverage",
        ],
    )


def passes(table, mode):
    t = table[table["mode"] == mode].set_index("term")
    return bool(
        t.at["22", "low"] > 0
        and t.at["30", "high"] < 0
        and t.at["22", "inside"] > 0
        and t.at["30", "outside"] > 0
    )


def holm(ps):
    order = np.argsort(ps, kind="stable")
    adjusted = np.zeros(len(ps))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(np.array(ps)[order] * np.arange(len(ps), 0, -1))
    )
    return adjusted


def compare(labels, reductions):
    effect = dict(zip(labels, reductions, strict=True))
    output = []
    for family in FAMILIES:
        prefix = "matched_" if family.startswith("matched_") else ""
        rows = []
        for layer in LAYERS:
            for side in SIDES:
                obs = effect[f"{layer}-{prefix}{side}"]
                null = np.array(
                    [effect[f"{layer}-{family}_{side}_{i:02}"] for i in range(COUNT)]
                )
                b = int((null >= obs).sum())
                rows.append(
                    {
                        "family": family,
                        "layer": layer,
                        "side": side,
                        "real": obs,
                        "median": np.median(null),
                        "p95": np.quantile(null, 0.95),
                        "equal_or_larger": b,
                        "n": COUNT,
                        "p_emp": (1 + b) / (1 + COUNT),
                    }
                )
        for row, pval in zip(rows, holm([r["p_emp"] for r in rows]), strict=True):
            row.update(p_holm=pval, reject=pval <= 0.05)
            output.append(row)
    return pd.DataFrame(output)


def summarize(labels, x):
    mean = x.mean(0)
    return pd.DataFrame(
        {
            "condition": labels,
            "kl": mean[:, 0],
            "mass": mean[:, 1] if x.shape[2] == 6 else np.nan,
            "intended": mean[:, -2],
            "realized": mean[:, -1],
        }
    )


def write(name, table):
    path = TABLES / f"{name}.csv"
    body = table.to_csv(index=False, float_format="%.12g")
    if path.is_file():
        check(body == path.read_text(), f"{name} changed")
    else:
        path.write_text(body)


def analyze(full=False, wiki=False):
    plan, sha = validate()
    TABLES.mkdir(parents=True, exist_ok=True)
    observed = plan["labels"][0]
    labels = list(chain.from_iterable(plan["labels"])) if full else observed
    check(len(set(labels)) == len(labels) == (1615 if full else 15), "conditions")
    chunks = [stage(plan, sha, "observed", 0)]
    if full:
        finished = read(META / "complete.json")
        check(
            finished["runner"] == sha and finished["records"] == plan["records"],
            "completion",
        )
        chunks.extend(stage(plan, sha, f"control{i}", i) for i in range(1, 6))
    x = np.concatenate(chunks, axis=1)
    verify_matching(x, labels)
    rows = prepare(dataset())
    check(
        [r["id"] for r in rows] == [s for u in plan["units"] for s in u["ids"]],
        "row order",
    )
    gaps, delta = estimates(rows, x[:, :, 2] - x[:, :, 3])
    effects = summarize(labels, x)
    effects["gap"] = gaps
    effects["reduction"] = delta[0]
    low, high = np.quantile(delta[1:, :15], [0.025, 0.975], axis=0)
    real = effects.iloc[:15].copy()
    real["low"] = low
    real["high"] = high
    contrasts = contrast_table(labels, delta)
    write("observed", real)
    write("contrasts", contrasts)
    print("Clean gap", gaps[0], "\n", contrasts.to_string(index=False))
    print("Criteria", {mode: passes(contrasts, mode) for mode in MODES})
    if wiki or full:
        w = stage(plan, sha, "wiki", 0)
        verify_matching(w, observed)
        write("wiki", summarize(observed, w))
    if full:
        table = compare(labels, delta[0])
        check(x.shape[0] * x.shape[1] + 1500 == plan["records"], "records")
        write("all_effects", effects)
        write("controls", table)
        dominant = table[
            ((table.layer == 22) & (table.side == "in"))
            | ((table.layer == 30) & (table.side == "out"))
        ]
        print(table.to_string(index=False))
        print("Specificity", len(dominant) == 8 and bool(dominant.reject.all()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--wiki", action="store_true")
    args = parser.parse_args()
    analyze(args.full, args.wiki)
