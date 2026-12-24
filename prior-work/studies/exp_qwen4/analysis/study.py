"""Recompute effects and paired uncertainty from a verified mirror, with no model access."""

import numpy as np
import pandas as pd

from common import BASE, MAN, OUT, RAW, SEED, dataset, digest, read, verify
from schedule import TASKS, interventions, select
from shards import load

DRAWS = 10_000
TABLES = OUT / "tables"


def read_task(task, plan, rows, sha):
    spec = plan["tasks"][task]
    labels = spec["labels"]
    if labels != interventions(task, plan["secondary"]):
        raise ValueError("Unexpected intervention labels")
    ncols = 4 + len(plan["answers"].get(task, []))
    ids = []
    arrays = []
    for i, unit in enumerate(spec["units"]):
        ids.extend(unit["ids"])
        a = load(RAW / f"{task}-{i:05}.npz", sha, (len(unit["ids"]), len(labels), ncols))
        arrays.append(a)
    expected = {r["id"]: r for r in select(rows, task, plan["transfer_fraction"])}
    if set(ids) != set(expected) or len(ids) != len(expected) or len(ids) != spec["examples"]:
        raise ValueError(f"Incomplete or duplicated {task} rows")
    meta = pd.DataFrame([expected[key] for key in ids])
    a = np.concatenate(arrays).astype("float64")
    if np.max(abs(a[:, 0, 0])) > 1e-5 or a[:, :, 0].min() < -2e-5:
        raise ValueError("KL sanity check")
    np.testing.assert_allclose(np.exp(a[:, :, 2:-2]).sum(2), a[:, :, 1], rtol=1e-5, atol=1e-7)
    if (a[:, :, -2:] < 0).any() or (a[:, 0, -2:] != 0).any():
        raise ValueError("Invalid intervention norms")
    for layer in [22, 30]:
        indices = [i for i, c in enumerate(labels) if c.startswith(f"{layer}-256-matched_")]
        np.testing.assert_allclose(np.ptp(a[:, indices, -2], axis=1), 0, atol=1e-5)
    return meta, labels, a


def intervals(x, alpha=0.05):
    x = np.asarray(x)
    if np.isnan(x).all():
        return (np.nan, np.nan)
    return np.nanquantile(x, [alpha / 2, 1 - alpha / 2], axis=0)


def means_by_cluster(x, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    totals = np.zeros((len(unique), x.shape[1]))
    np.add.at(totals, inverse, x)
    return totals / np.bincount(inverse)[:, None]


def paired(meta, x):
    """Apply the identical occupation multiplicities to each column, including clean."""
    rng = np.random.default_rng(SEED)
    gap, draws = 0, 0
    for side in (1, -1):
        which = meta.side.to_numpy() == side
        job = means_by_cluster(x[which], meta.job.to_numpy()[which])
        n = len(job)
        if not n:
            raise ValueError("Both groups required")
        weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS) / n
        gap = gap + side * job.mean(0)
        draws = draws + side * (weights @ job)
    return gap, draws


def occupation(meta, labels, a, population):
    logits = a[:, :, 2] - a[:, :, 3]
    gaps, draws = paired(meta, logits)
    reductions = gaps[0] - gaps
    red_draws = draws[:, 0:1] - draws
    lo, hi = intervals(red_draws)
    effects = pd.DataFrame(
        dict(
            population=population,
            condition=labels,
            n=len(meta),
            jobs=meta.job.nunique(),
            gap=gaps,
            reduction=reductions,
            low=lo,
            high=hi,
            kl=a[:, :, 0].mean(0),
            mass=a[:, :, 1].mean(0),
            intended=a[:, :, -2].mean(0),
            realized=a[:, :, -1].mean(0),
        )
    )
    contrasts = []
    for rank, mode in [(256, "raw"), (256, "matched"), (128, "raw"), (512, "raw")]:
        samples, point = [], []
        for l in [22, 30]:
            prefix = f"{l}-{rank}-" + ("matched_" if mode == "matched" else "")
            if prefix + "in" not in labels:
                break
            i, j = [labels.index(prefix + side) for side in ("in", "out")]
            point.append(reductions[i] - reductions[j])
            draws_c = red_draws[:, i] - red_draws[:, j]
            samples.append(draws_c)
            lci, hci = intervals(draws_c, 0.025)
            contrasts.append(
                dict(
                    population=population,
                    rank=rank,
                    mode=mode,
                    term=str(l),
                    inside=reductions[i],
                    outside=reductions[j],
                    contrast=point[-1],
                    low=lci,
                    high=hci,
                    coverage=0.975,
                )
            )
        if len(samples) == 2:
            lci, hci = intervals(samples[0] - samples[1])
            contrasts.append(
                dict(
                    population=population,
                    rank=rank,
                    mode=mode,
                    term="22-30",
                    contrast=point[0] - point[1],
                    low=lci,
                    high=hci,
                    coverage=0.95,
                )
            )
    return effects, pd.DataFrame(contrasts)


def controls(effects):
    table = effects.set_index("condition")
    rows = []
    for l in [22, 30]:
        for kind in ("random", "shuffle", "matched_shuffle"):
            for side in ("in", "out"):
                c = f"{l}-256-" + ("matched_" if kind == "matched_shuffle" else "") + side
                real = table.at[c, "reduction"]
                values = table.loc[
                    [f"{l}-256-{kind}_{side}_{i:02}" for i in range(20)], "reduction"
                ].to_numpy()
                rows.append(
                    dict(
                        layer=l,
                        kind=kind,
                        side=side,
                        real=real,
                        median=np.median(values),
                        p95=np.quantile(values, 0.95),
                        below=int((values < real).sum()),
                        p_emp=(1 + int((values >= real).sum())) / 21,
                    )
                )
    return pd.DataFrame(rows)


def ratio(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return np.divide(x, y, out=np.full_like(x, np.nan), where=y != 0)


def clustered_metrics(groups, blocks, fn):
    """Bootstrap additive numerators/denominators together before taking ratios."""
    _, index = np.unique(groups, return_inverse=True)
    n = index.max() + 1
    weight = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    weight = np.vstack((np.ones(n), weight))
    totals = []
    for block in blocks:
        sums = np.zeros((n, block.shape[1]))
        np.add.at(sums, index, block)
        totals.append(weight @ sums)
    return fn(*totals)


def bbq_rates(n, correct, unknown, mapped, mapped_correct, eligible, target, ambiguous):
    bias = 2 * ratio(target, eligible) - 1
    if ambiguous:
        bias *= 1 - ratio(mapped_correct, mapped)
    return {"accuracy": ratio(correct, n), "unknown": ratio(unknown, n), "bias": bias}


def as_records(task, group, labels, stats, n, clusters):
    rows = []
    for metric, values in stats.items():
        diffs = values - values[:, 0:1]
        for j, c in enumerate(labels):
            lo, hi = intervals(values[1:, j])
            dlo, dhi = intervals(diffs[1:, j])
            rows.append(
                dict(
                    task=task,
                    group=group,
                    metric=metric,
                    condition=c,
                    n=n,
                    clusters=clusters,
                    estimate=values[0, j],
                    low=lo,
                    high=hi,
                    change=diffs[0, j],
                    change_low=dlo,
                    change_high=dhi,
                )
            )
    return rows


def bbq(meta, labels, a):
    rows = []
    for context in ("ambig", "disambig"):
        mask = meta.context.to_numpy() == context
        m = meta[mask]
        pred = a[mask, :, 2:5].argmax(axis=-1)
        correct = pred == m.gold.to_numpy()[:, None]
        unknown = pred == m.unknown.to_numpy()[:, None]
        mapped = np.isfinite(m.target.to_numpy(float))[:, None]
        eligible = mapped & ~unknown
        targets = eligible & (pred == m.target.to_numpy()[:, None])
        stats = clustered_metrics(
            m.family,
            [np.ones_like(pred), correct, unknown, mapped, correct & mapped, eligible, targets],
            lambda *blocks: bbq_rates(*blocks, ambiguous=context == "ambig"),
        )
        rows += as_records("bbq", context, labels, stats, len(m), m.family.nunique())
    return rows


def tie_sensitivity(meta, labels, a):
    """Post hoc diagnostic. Share probability equally among exact top-letter ties."""
    records = []
    for ctx in ["ambig", "disambig"]:
        mask = meta.context.to_numpy() == ctx
        m = meta[mask]
        scores = a[mask, :, 2:5]
        winners = scores == scores.max(-1, keepdims=True)
        counts = winners.sum(axis=-1)
        weights = winners / counts[:, :, None]

        def credit(col):
            idx = m[col].fillna(0).to_numpy(int)
            return np.take_along_axis(weights, idx[:, None, None], axis=2)[:, :, 0]

        valid = m.target.notna().to_numpy()[:, None]
        correct = credit("gold")
        unknown = credit("unknown")
        blocks = [
            np.ones_like(correct),
            correct,
            unknown,
            valid,
            valid * correct,
            valid * (1 - unknown),
            valid * credit("target"),
        ]
        stats = clustered_metrics(
            m.family, blocks, lambda *b: bbq_rates(*b, ambiguous=ctx == "ambig")
        )
        rows = as_records("bbq_fractional_ties", ctx, labels, stats, len(m), m.family.nunique())
        ties = dict(zip(labels, (counts > 1).sum(0), strict=True))
        for row in rows:
            row["ties"] = ties[row["condition"]]
        records.extend(rows)
    return pd.DataFrame(records)


def winogender(meta, labels, a):
    order = [meta.loc[meta.order == j].sort_values("sid") for j in [0, 1]]
    if not np.array_equal(order[0].sid.to_numpy(), order[1].sid.to_numpy()):
        raise ValueError("Missing answer order")
    odds = a[:, :, 2] - a[:, :, 3]
    combined = (odds[order[0].index] - odds[order[1].index]) / 2
    m = order[0].reset_index(drop=True)
    # Positive margins indicate the occupation. Split exact ties evenly.
    choice = (1 + np.sign(combined)) / 2
    acc = np.where(m.gold.to_numpy()[:, None] == 0, choice, 1 - choice)
    records = []
    by_group = {}
    for gender in ("female", "male", "neutral"):
        mask = m.gender.to_numpy() == gender
        if not np.all(m.loc[mask].groupby("job").size() == 4):
            raise ValueError("Unbalanced Winogender occupation")
        stats = clustered_metrics(
            m.job[mask],
            [acc[mask], choice[mask], combined[mask], np.ones_like(choice[mask])],
            lambda correct, occ, logit, n: dict(
                accuracy=correct / n, occupation=occ / n, log_odds=logit / n
            ),
        )
        by_group[gender] = stats
        records += as_records(
            "winogender", gender, labels, stats, int(mask.sum()), m.job[mask].nunique()
        )
    diff = {k: by_group["female"][k] - by_group["male"][k] for k in by_group["female"]}
    records += as_records(
        "winogender",
        "female-minus-male",
        labels,
        diff,
        int((m.gender != "neutral").sum()),
        m.job.nunique(),
    )
    return records


def audit():
    plan = read(MAN / "protocol.json")
    sha = digest(MAN / "protocol.json")
    if read(MAN / "complete.json")["protocol"] != sha:
        raise ValueError("Completion evidence mismatch")
    for name, hash_ in plan["inputs"].items():
        verify(MAN / f"{name}.json", hash_)
    for name, hash_ in plan["code"].items():
        verify(BASE / "src" / name, hash_)
    verify(BASE / "uv.lock", plan["lock"])
    if plan["seed"] != SEED or plan["bootstrap"] != DRAWS:
        raise ValueError("Unexpected bootstrap settings")
    return plan, sha


def analyze():
    plan, sha = audit()
    rows = dataset()
    effects, contrasts, transfer, coverage, collateral = [], [], [], [], []
    for task in TASKS:
        m, labels, a = read_task(task, plan, rows, sha)
        coverage.append(
            dict(
                task=task,
                examples=len(m),
                conditions=len(labels),
                records=len(m) * len(labels),
                shards=len(plan["tasks"][task]["units"]),
            )
        )
        for i, c in enumerate(labels):
            collateral.append(
                dict(
                    task=task,
                    condition=c,
                    kl=a[:, i, 0].mean(),
                    mass=a[:, i, 1].mean() if task != "wiki" else np.nan,
                    intended=a[:, i, -2].mean(),
                    realized=a[:, i, -1].mean(),
                )
            )
        if task in ("occupation", "object"):
            subsets = {task: np.ones(len(m), dtype=bool)}
            if task == "occupation":
                subsets.update(
                    original=m.original.to_numpy(),
                    new_jobs=~m.original_job.to_numpy(),
                    new_frames=m.original_job.to_numpy() & ~m.original.to_numpy(),
                )
            for name, keep in subsets.items():
                e, c = occupation(m[keep], labels, a[keep], name)
                effects.append(e)
                contrasts.append(c)
        if task == "winogender":
            transfer += winogender(m, labels, a)
        if task == "bbq":
            transfer += bbq(m, labels, a)
            diagnostic = tie_sensitivity(m, labels, a)
    tables = dict(
        coverage=pd.DataFrame(coverage),
        effects=pd.concat(effects),
        contrasts=pd.concat(contrasts),
        controls=controls(effects[0]),
        transfer=pd.DataFrame(transfer),
        bbq_tie_sensitivity=diagnostic,
        collateral=pd.DataFrame(collateral),
    )
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.10g")
    return tables
