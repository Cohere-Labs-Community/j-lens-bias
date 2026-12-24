"""One workstation observer. Log stage coverage, never partial hypothesis estimates."""

import sys
import time

from runtime import ROOT, tracking

sys.path[:0] = [str(ROOT / "prior-work/studies/exp_qwen4" / p) for p in ("src", "followup512")]
from common import digest, read
from design import META, PLAN, RUN, check, load
from shards import complete
from shards import load as load_shard


def observe():
    plan = load()
    sha = digest(PLAN)
    check(
        sha == "691d1a4750ba5eea7af1adceccfbe94848ff5e02914333eb7f880e945d2773b1",
        "protocol",
    )
    runner = read(META / "runner.json")
    check(runner["protocol"] == sha, "runner")
    run_digest = digest(META / "runner.json")
    probe = read(META / "preflight.json")
    axes = read(META / "axes.json")
    cfg = {
        "protocol": sha,
        "runner": run_digest,
        "rank": 512,
        "layers": [22, 30],
        "jobs": 64,
        "frames": 12,
        "controls_per_family_per_space": 100,
        "accelerator": "v6e-4",
        "seed": plan["seed"],
        "observations": plan["records"],
        "parent": plan["parent_protocol"],
    }
    stages = [("observed", "units", 0), ("wiki", "wiki", 0)] + [
        (f"control{i}", "units", i) for i in range(1, 6)
    ]
    with tracking(
        "qwen4-rank512-followup",
        "qwen4-rank512",
        "experiment",
        sha,
        cfg,
        ["qwen4", "r-lens", "rank-512", "prospective"],
    ) as run:
        if run is None:
            return
        if run.step == 0:
            run.log(
                {
                    "validation/ranks": probe["ranks"],
                    "validation/padding": probe["padding_max_abs"],
                    "validation/axis_error": max(
                        c["parent_max_error"] for c in axes["checks"].values()
                    ),
                    "validation/replay": max(max(v.values()) for v in probe["checks"].values()),
                },
                step=0,
            )
        n = 0
        step = 0
        for stage, key, block in stages:
            for i, unit in enumerate(plan[key]):
                path = RUN / "raw" / f"{stage}-{i:03}.npz"
                step += 1
                shape = (
                    len(unit["ids"]),
                    len(plan["labels"][block]),
                    4 if stage == "wiki" else 6,
                )
                while not complete(path, run_digest):
                    if (META / "complete.json").exists():
                        raise ValueError(f"Incomplete mirror {path}")
                    time.sleep(20)
                a = load_shard(path, run_digest, shape)
                n += shape[0] * shape[1]
                if step >= run.step:
                    run.log(
                        {
                            "batch": step,
                            "progress/records": n,
                            "progress/percent": 100 * n / plan["records"],
                            "progress/block": block,
                            "diagnostics/kl": float(a[:, :, 0].mean()),
                            "diagnostics/displacement": float(a[:, :, -1].mean()),
                        },
                        step=step,
                    )
            print("Completed", stage, n, flush=True)
        while not (META / "complete.json").exists():
            time.sleep(10)
        check(n == read(META / "complete.json")["records"] == plan["records"], "total")
        run.log(
            {"coverage/records": n, "coverage/batches": step, "runtime/exit_code": 0},
            step=step + 1,
        )


if __name__ == "__main__":
    observe()
