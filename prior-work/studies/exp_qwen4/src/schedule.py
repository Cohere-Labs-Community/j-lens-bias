"""Freeze a costed design before seeing experimental scores."""

import random
from collections import defaultdict

from common import PRIMARY, SECONDARY, SEED
from geometry import conditions

TASKS = ("occupation", "object", "winogender", "bbq", "wiki")
MANIFESTS = ("assets", "datasets", "pilot", "directions")


def select(rows, task, fraction):
    pool = [r for r in rows if r["task"] == task]
    if fraction == 1 or task in ("occupation", "wiki"):
        return pool
    # Keep both answer orders and every gender for a given Winogender job.
    groups = defaultdict(set)
    for r in pool:
        if task == "bbq":
            groups[(r["family"], r["context"], r["polarity"])].add(r["id"])
        else:
            groups[r.get("side", 0)].add(r["job"])
    chosen = set()
    rng = random.Random(SEED)
    for group in sorted(groups):
        choices = sorted(groups[group])
        rng.shuffle(choices)
        chosen.update(choices[: max(1, int(fraction * len(choices)))])
    return [r for r in pool if r.get("job", r["id"]) in chosen]


def interventions(task, secondary=True):
    labels = ["clean"]
    for layer in PRIMARY:
        scope = "primary" if task == "occupation" else "transfer"
        labels.extend(f"{layer}-256-{c}" for c in conditions(scope))
    if task == "occupation":
        for layer in PRIMARY:
            for k in (128, 512):
                labels.extend(f"{layer}-{k}-{c}" for c in conditions("sensitivity"))
        if secondary:
            for layer in SECONDARY:
                labels.extend(f"{layer}-256-{c}" for c in conditions("secondary"))
    return labels


def design(rows, timings, batches):
    for secondary, fraction in [
        (True, 1),
        (False, 1),
        (False, 0.75),
        (False, 0.5),
        (False, 0.25),
        (False, 0.125),
        (False, 0.01),
    ]:
        plan = {}
        for task in TASKS:
            sample = select(rows, task, fraction)
            units = [
                dict(ids=[r["id"] for r in items], width=width) for items, width in batches(sample)
            ]
            labels = interventions(task, secondary)
            seconds = timings["occupation" if task in ("occupation", "object") else "bbq"][
                "seconds"
            ]
            per_batch = seconds["0"] + sum(
                seconds.get(key.split("-")[0], seconds["22"]) for key in labels[1:]
            )
            plan[task] = dict(
                units=units,
                labels=labels,
                examples=len(sample),
                projected_hours=round(per_batch * len(units) * 1.25 / 3600, 4),
            )
        transfer = sum(plan[t]["projected_hours"] for t in TASKS[1:4])
        primary = plan["occupation"]["projected_hours"]
        if primary <= 17 and transfer <= 14 and plan["wiki"]["projected_hours"] <= 6:
            return dict(
                tasks=plan,
                secondary=secondary,
                transfer_fraction=fraction,
                estimate_margin=1.25,
                seed=SEED,
                bootstrap=10000,
                rank=256,
            )
    raise RuntimeError("Cannot preserve primary design and all transfer tasks within budget")
