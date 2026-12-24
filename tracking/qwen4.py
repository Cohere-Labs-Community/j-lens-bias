"""Observe a frozen run via the workstation mirror. No model process imports W&B."""

import argparse
import os
import sys
import time

from runtime import ROOT, receipt, settings, table, tracking

sys.path[:0] = [str(ROOT / "prior-work/studies/exp_qwen4" / p) for p in ("src", "analysis")]
import pandas as pd
from common import MAN, OUT, RAW, dataset, digest, read, verify
from schedule import TASKS
from shards import complete, load
from study import bbq, controls, occupation, read_task, winogender


def stage(name, stage_data, run):
    if name == "pilot":
        run.log(
            {
                "validation/ranks": stage_data["ranks"],
                "validation/max_clean_replay_error": max(
                    i["clean"] for i in stage_data["parity"].values()
                ),
                "validation/max_edited_replay_error": max(
                    i["edited"] for i in stage_data["parity"].values()
                ),
                "validation/single_batch_mae": stage_data["batch_mean_abs"],
                "runtime/pilot_seconds": stage_data["elapsed"],
                **{
                    f"seconds/{k}_L{layer}": v
                    for k, t in stage_data["timings"].items()
                    for layer, v in t["seconds"].items()
                },
            }
        )
    else:
        rows = []
        for key, values in stage_data["diagnostics"].items():
            layer, k = map(int, key.split("-"))
            rows.append({"layer": layer, "rank": k, **values})
        for r in sorted(rows, key=lambda r: r["layer"]):
            if r["rank"] == 256:
                run.log(
                    {
                        "layer": r["layer"],
                        **{"direction/" + k: v for k, v in r.items() if k not in ("rank", "layer")},
                    }
                )
        run.log({"direction/stability": table(pd.DataFrame(rows))})


def evaluation(name, run, plan, sha):
    rows = dataset()
    m, labels, a = read_task(name, plan, rows, sha)
    metrics = {
        "coverage/prompts": len(m),
        "coverage/conditions": len(labels),
        "coverage/records": len(m) * len(labels),
    }
    metrics["edits/metrics"] = table(
        pd.DataFrame(
            {
                "condition": labels,
                "kl": a[:, :, 0].mean(0),
                "mean_displacement": a[:, :, -1].mean(0),
                "intended": a[:, :, -2].mean(0),
            }
        )
    )
    if name != "wiki":
        metrics["baseline/candidate_mass"] = float(a[:, 0, 1].mean())
    for i, key in enumerate(labels[1:], 1):
        if "random_" not in key and "shuffle_" not in key:
            metrics["kl/" + key] = float(a[:, i, 0].mean())
    if name in ("occupation", "object"):
        effects, contrasts = occupation(m, labels, a, name)
        metrics.update(
            {
                "baseline/gap": float(effects.gap.iloc[0]),
                "effects/conditions": table(effects),
                "effects/contrasts": table(contrasts),
            }
        )
        for r in contrasts.itertuples():
            metrics[f"contrast/{r.rank}_{r.mode}_{r.term}"] = r.contrast
        if name == "occupation":
            metrics["controls/nulls"] = table(controls(effects))
            for key, subset in [
                ("original", m.original.to_numpy()),
                ("new_jobs", ~m.original_job.to_numpy()),
                ("new_frames", m.original_job.to_numpy() & ~m.original.to_numpy()),
            ]:
                _, part = occupation(m[subset], labels, a[subset], key)
                metrics["subgroup/" + key] = table(part)
            primary = contrasts[
                (contrasts["rank"] == 256) & (contrasts["mode"] == "raw")
            ].set_index("term")
            metrics["primary/crossover_supported"] = bool(
                primary.at["22", "low"] > 0
                and primary.at["30", "high"] < 0
                and primary.at["22", "inside"] > 0
                and primary.at["30", "outside"] > 0
            )
    elif name in ("winogender", "bbq"):
        rows = (winogender if name == "winogender" else bbq)(m, labels, a)
        metrics["evaluation/conditions"] = table(pd.DataFrame(rows))
        for r in rows:
            if r["condition"] == "clean":
                metrics[f"baseline/{r['group']}_{r['metric']}"] = float(r["estimate"])
    run.log(metrics)


def stream(task, run, plan, sha, watch):
    spec = plan["tasks"][task]
    units = spec["units"]
    consumed = 0
    columns = 4 + len(plan["answers"].get(task, []))
    for i, unit in enumerate(units):
        f = RAW / f"{task}-{i:05}.npz"
        while not complete(f, sha):
            if not watch or (MAN / "complete.json").exists():
                raise ValueError(f"Unavailable {f.name}. Check local mirror.")
            time.sleep(30)
        n = len(unit["ids"])
        consumed += n
        values = load(f, sha, (n, len(spec["labels"]), columns))
        if i >= run.step:
            run.log(
                {
                    "batch": i + 1,
                    "progress/prompts": consumed,
                    "progress/percent": 100 * consumed / spec["examples"],
                    "progress/conditions": len(spec["labels"]),
                    "progress/records": consumed * len(spec["labels"]),
                    "batch/mean_edit_kl": float(values[:, 1:, 0].mean()),
                    "batch/mean_edit_norm": float(values[:, 1:, -1].mean()),
                },
                step=i,
            )
    evaluation(task, run, plan, sha)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--watch", action="store_true", help="Stay attached to the mirror until WikiText finishes"
    )
    parser.add_argument("--figures", action="store_true", help="Include audited final plots")
    args = parser.parse_args()
    if settings()[0] == "disabled" or os.getenv("RANK", "0") != "0":
        return
    while not (MAN / "protocol.json").is_file():
        if not args.watch:
            raise RuntimeError("No protocol yet")
        time.sleep(30)
    plan = read(MAN / "protocol.json")
    sha = digest(MAN / "protocol.json")
    for key, h in plan["inputs"].items():
        verify(MAN / f"{key}.json", h)
    assets = read(MAN / "assets.json")
    group = "qwen4-" + sha[:10]
    cfg = dict(
        protocol=sha,
        model=assets["model"],
        model_revision=assets["revision"],
        lens=assets["lens"],
        lens_revision=assets["lens_revision"],
        seed=plan["seed"],
        rank=plan["rank"],
        bootstrap=plan["bootstrap"],
        accelerator="v6e-4",
        chips=4,
        primary_layers=[22, 30],
        source="audited-mirror",
    )
    for task in ["pilot", "directions", *TASKS]:
        name = "qwen4-" + task
        if receipt(name, sha).exists():
            continue
        if task in TASKS:
            spec = plan["tasks"][task]
            last = RAW / f"{task}-{len(spec['units']) - 1:05}.npz"
            if not args.watch and not complete(last, sha):
                print(f"Waiting for {task}, use --watch to follow", flush=True)
                continue
            extra = {
                "prompts": spec["examples"],
                "conditions": len(spec["labels"]),
                "batches": len(spec["units"]),
            }
        else:
            extra = {}
        with tracking(
            name,
            group,
            "evaluation" if task in TASKS else "validation",
            sha,
            dict(cfg, task=task, **extra),
            ["qwen4", "r-lens", task, "v6e-4"],
        ) as run:
            if run is None:
                continue
            if task in TASKS:
                stream(task, run, plan, sha, args.watch)
            else:
                stage(task, read(MAN / f"{task}.json"), run)
    if args.figures:
        import wandb
        from study import audit

        audit()
        paths = [
            OUT / "figures" / f"{n}.png"
            for n in ("crossover", "controls", "tradeoffs", "sensitivity", "transfer")
        ]
        with tracking(
            "qwen4-report", group, "analysis", sha, cfg, ["qwen4", "r-lens", "figures"]
        ) as run:
            if run is not None:
                run.log({f"report/{p.stem}": wandb.Image(str(p)) for p in paths})


if __name__ == "__main__":
    main()
