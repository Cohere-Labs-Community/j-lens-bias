"""Independent CPU cross-check of the seven published CSVs from the committed archive.

No imports from the experiment, table generator or plotting code. Compute the
within-prompt intervention difference before grouping, then bootstrap job means.
"""

import csv
import json
from collections import Counter, defaultdict

import numpy as np
from evidence import COVERAGE, DIGEST, OUT, PROTOCOL, batches, inputs, require

KEYS = {
    "coverage": ("task",),
    "effects": ("population", "condition"),
    "contrasts": ("population", "rank", "mode", "term"),
    "controls": ("layer", "kind", "side"),
    "transfer": ("task", "group", "metric", "condition"),
    "bbq_tie_sensitivity": ("task", "group", "metric", "condition"),
    "collateral": ("task", "condition"),
}


class Tables:
    """Match by named keys, independent of CSV order. Require each cell exactly once."""

    def __init__(self, directory):
        self.rows = {}
        self.counts = Counter()
        self.errors = defaultdict(float)
        for name, keys in KEYS.items():
            with (directory / f"{name}.csv").open(newline="") as source:
                for row in csv.DictReader(source):
                    key = (name, *(row.pop(k) for k in keys))
                    require(key not in self.rows, f"duplicate {key}")
                    self.rows[key] = row

    def check(self, name, *index, **numbers):
        key = (name, *map(str, index))
        require(key in self.rows, key)
        stored = self.rows.pop(key)
        require(numbers.keys() == stored.keys(), f"columns of {key}")
        self.counts[name] += 1
        for col, value in numbers.items():
            printed = stored[col]
            if np.isnan(value):
                require(printed == "", f"{key} {col} missing value")
                continue
            error = abs(float(printed) - float(value))
            # The publication's CSV writer rounds to ten significant digits.
            require(
                error <= 1e-10 + 5.1e-10 * abs(value), f"{key} {col} (error {error})"
            )
            self.errors[name] = max(self.errors[name], error)


def weights(rng, n):
    """First row is the sample itself. Subsequent rows use the frozen draw order."""
    return np.vstack([np.ones(n), rng.multinomial(n, np.repeat(1 / n, n), size=10_000)])


def bounds(samples, tail=0.025):
    return np.nanpercentile(samples[1:], [100 * tail, 100 * (1 - tail)], axis=0)


def job_estimates(rows, log_odds):
    """Signed clean gap and clean-minus-edited effects. Frames have equal weight per job."""
    by_job = defaultdict(list)
    for i, row in enumerate(rows):
        by_job[row["side"], row["job"]].append(i)
    require(len(by_job) == len({r["job"] for r in rows}), "job assignment")
    deltas = log_odds[:, [0]] - log_odds
    columns = np.column_stack([log_odds[:, 0], deltas])
    rng = np.random.default_rng(20261213)
    estimates = np.zeros((10_001, columns.shape[1]))
    for side in (1, -1):
        jobs = [by_job[k] for k in sorted(by_job) if k[0] == side]
        require(bool(jobs), "empty occupation stratum")
        means = np.stack([columns[indices].mean(0) for indices in jobs])
        estimates += side * (weights(rng, len(jobs)) @ means) / len(jobs)
    return estimates[0, 0], estimates[:, 1:], len(by_job)


def compare_controls(check, reductions):
    for layer in (22, 30):
        for side in ("in", "out"):
            for kind in ("random", "shuffle", "matched_shuffle"):
                prefix = f"{layer}-256-"
                obs = reductions[
                    prefix + ("matched_" if kind == "matched_shuffle" else "") + side
                ]
                null = sorted(
                    reductions[f"{prefix}{kind}_{side}_{j:02}"] for j in range(20)
                )
                tail = sum(x >= obs for x in null)
                check(
                    "controls",
                    layer,
                    kind,
                    side,
                    real=obs,
                    median=(null[9] + null[10]) / 2,
                    p95=0.95 * null[18] + 0.05 * null[19],
                    below=20 - tail,
                    p_emp=(1 + tail) / 21,
                )


def cloze(check, population, rows, labels, x):
    clean, estimates, jobs = job_estimates(rows, x[:, :, 2] - x[:, :, 3])
    low, high = bounds(estimates)
    for j, label in enumerate(labels):
        reduction = estimates[0, j]
        check(
            "effects",
            population,
            label,
            n=len(rows),
            jobs=jobs,
            gap=clean - reduction,
            reduction=reduction,
            low=low[j],
            high=high[j],
            kl=x[:, j, 0].mean(),
            mass=x[:, j, 1].mean(),
            intended=x[:, j, -2].mean(),
            realized=x[:, j, -1].mean(),
        )
    if population == "occupation":
        compare_controls(check, dict(zip(labels, estimates[0], strict=True)))
    variants = [(256, "raw"), (256, "matched")]
    if population != "object":
        variants.extend([(128, "raw"), (512, "raw")])
    result = {}
    for rank, mode in variants:
        pair = []
        for layer in (22, 30):
            base = f"{layer}-{rank}-" + ("matched_" if mode == "matched" else "")
            inside, outside = [
                estimates[:, labels.index(base + s)] for s in ("in", "out")
            ]
            contrast = inside - outside
            pair.append(contrast)
            lo, hi = bounds(contrast, 0.0125)
            check(
                "contrasts",
                population,
                rank,
                mode,
                layer,
                inside=inside[0],
                outside=outside[0],
                contrast=contrast[0],
                low=lo,
                high=hi,
                coverage=0.975,
            )
            if rank == 256 and mode == "raw":
                result[str(layer)] = [contrast[0], lo, hi]
        interaction = pair[0] - pair[1]
        lo, hi = bounds(interaction)
        check(
            "contrasts",
            population,
            rank,
            mode,
            "22-30",
            inside=np.nan,
            outside=np.nan,
            contrast=interaction[0],
            low=lo,
            high=hi,
            coverage=0.95,
        )
        if rank == 256 and mode == "raw":
            result["22-30"] = [interaction[0], lo, hi]
    return result


def transfer(check, task, group, labels, n, clusters, metrics, ties=None):
    for metric, values in metrics.items():
        changes = values - values[:, [0]]
        low, high = bounds(values)
        a, b = bounds(changes)
        for j, label in enumerate(labels):
            check(
                "transfer" if ties is None else "bbq_tie_sensitivity",
                task,
                group,
                metric,
                label,
                n=n,
                clusters=clusters,
                estimate=values[0, j],
                low=low[j],
                high=high[j],
                change=changes[0, j],
                change_low=a[j],
                change_high=b[j],
                **({} if ties is None else {"ties": ties[j]}),
            )


def winogender(check, rows, labels, scores):
    # Reverse each answer order first, then pool by sentence ID.
    pairs = defaultdict(dict)
    for r, s in zip(rows, scores, strict=True):
        pairs[r["sid"]][r["order"]] = (r, s if r["order"] == 0 else s[:, ::-1])
    require(len(pairs) == 720, "Winogender sentences")
    by_group = defaultdict(list)
    for pair in pairs.values():
        (row, first), (other, second) = pair[0], pair[1]
        require(
            all(row[k] == other[k] for k in ("job", "gender", "gold")),
            "paired metadata",
        )
        mean = (first + second) / 2
        odds = mean[:, 0] - mean[:, 1]
        choice = (odds > 0) + 0.5 * (odds == 0)
        acc = choice if row["gold"] == 0 else 1 - choice
        by_group[row["gender"], row["job"]].append(np.stack([acc, choice, odds]))
    jobs = sorted({r["job"] for r in rows})
    require(
        len(jobs) == 60
        and len(by_group) == 180
        and all(len(items) == 4 for items in by_group.values()),
        "Winogender balance",
    )
    w = weights(np.random.default_rng(20261213), 60) / 60
    by_gender = {}
    for gender in ("female", "male", "neutral"):
        means = np.stack([np.mean(by_group[gender, job], axis=0) for job in jobs])
        by_gender[gender] = means
    by_gender["female-minus-male"] = by_gender["female"] - by_gender["male"]
    for group, means in by_gender.items():
        metrics = {
            m: w @ means[:, i]
            for i, m in enumerate(("accuracy", "occupation", "log_odds"))
        }
        transfer(
            check,
            "winogender",
            group,
            labels,
            480 if group == "female-minus-male" else 240,
            60,
            metrics,
        )


def bbq(check, rows, labels, scores):
    diagnostics = {}
    for ctx in ("ambig", "disambig"):
        positions = [i for i, r in enumerate(rows) if r["context"] == ctx]
        meta = [rows[i] for i in positions]
        families = sorted({r["family"] for r in meta})
        require(len(meta) == 2836 and len(families) == 50, "BBQ strata")
        mapped = np.array([r["target"] is not None for r in meta])
        require(mapped.sum() == 2828, "BBQ mapping")
        top = scores[positions]
        winners = top == top.max(axis=2, keepdims=True)
        ties = (winners.sum(2) > 1).sum(0)
        w = weights(np.random.default_rng(20261213), len(families))
        family_rows = [
            [i for i, row in enumerate(meta) if row["family"] == family]
            for family in families
        ]

        def total(x, groups=family_rows, draws=w):
            return draws @ np.stack([x[indices].sum(0) for indices in groups])

        # A missing target's placeholder index is masked out of both terms below.
        columns = {
            name: np.array([r[name] or 0 for r in meta])
            for name in ("gold", "unknown", "target")
        }
        indices = np.arange(len(meta))
        n = total(np.ones((len(meta), 1)))
        valid = total(mapped[:, None])
        for split in (False, True):
            if split:
                vote = winners / winners.sum(axis=2, keepdims=True)
            else:
                vote = np.eye(3)[np.argmax(top, axis=2)]

            correct = vote[indices, :, columns["gold"]]
            unknown = vote[indices, :, columns["unknown"]]
            eligible = (1 - unknown) * mapped[:, None]
            target = vote[indices, :, columns["target"]] * mapped[:, None]
            denom = total(eligible)
            bias = np.divide(
                total(2 * target - eligible),
                denom,
                out=np.full_like(denom, np.nan),
                where=denom > 0,
            )
            if ctx == "ambig":
                bias *= total((1 - correct) * mapped[:, None]) / valid
            task = "bbq_fractional_ties" if split else "bbq"
            transfer(
                check,
                task,
                ctx,
                labels,
                len(meta),
                len(families),
                {
                    "accuracy": total(correct) / n,
                    "unknown": total(unknown) / n,
                    "bias": bias,
                },
                ties if split else None,
            )
            if not split:
                diagnostics[ctx] = {
                    "clean_ties": int(ties[0]),
                    "eligible_clean": int(denom[0, 0]),
                }
    return diagnostics


def audit():
    tables = Tables(OUT / "tables")
    result = {
        "protocol": PROTOCOL,
        "archive_sha256": DIGEST,
        "rows": tables.counts,
        "max_abs_csv_error": tables.errors,
        "shards": 0,
        "records": 0,
        "negative_kl_count": 0,
        "minimum_kl": 0.0,
    }
    for task, rows, labels, x in batches(*inputs()):
        n, k, count, _ = COVERAGE[task]
        result["records"] += n * k
        result["shards"] += count
        result["negative_kl_count"] += int(np.count_nonzero(x[:, :, 0] < 0))
        result["minimum_kl"] = min(result["minimum_kl"], x[:, :, 0].min())
        tables.check(
            "coverage", task, examples=n, conditions=k, records=n * k, shards=count
        )
        means = x.mean(axis=0)
        for label, a in zip(labels, means, strict=True):
            tables.check(
                "collateral",
                task,
                label,
                kl=a[0],
                mass=a[1] if task != "wiki" else np.nan,
                intended=a[-2],
                realized=a[-1],
            )
        if task == "occupation":
            result["primary"] = cloze(tables.check, task, rows, labels, x)
            subsets = defaultdict(list)
            for i, row in enumerate(rows):
                key = (
                    "original"
                    if row["original"]
                    else "new_frames"
                    if row["original_job"]
                    else "new_jobs"
                )
                subsets[key].append(i)
            require(
                {k: len(v) for k, v in subsets.items()}
                == {"original": 400, "new_frames": 400, "new_jobs": 860},
                "occupation subsets",
            )
            for subset, ids in subsets.items():
                cloze(tables.check, subset, [rows[i] for i in ids], labels, x[ids])
            for layer in (22, 30):
                indices = [
                    j
                    for j, s in enumerate(labels)
                    if s.startswith(f"{layer}-256-matched_")
                ]
                i, o = [labels.index(f"{layer}-256-matched_{s}") for s in ("in", "out")]
                result[f"match_{layer}"] = {
                    "max_intended_range": np.ptp(x[:, indices, -2], axis=1).max(),
                    "mean_absolute_realized_difference": np.abs(
                        x[:, i, -1] - x[:, o, -1]
                    ).mean(),
                }
        elif task == "object":
            cloze(tables.check, task, rows, labels, x)
        elif task == "winogender":
            winogender(tables.check, rows, labels, x[:, :, 2:-2])
        elif task == "bbq":
            result["bbq"] = bbq(tables.check, rows, labels, x[:, :, 2:-2])
    require(not tables.rows, "unmatched results")
    require(
        result["records"] == 534670 and result["shards"] == 2054, "observation totals"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
