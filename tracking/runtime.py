"""Single-writer W&B lifecycle. Dotenv values stay in this workstation process."""

import hashlib
import json
import math
import os
import re
from contextlib import contextmanager
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / ".tracking"
ALLOWED = {
    "WANDB_API_KEY",
    "WANDB_ENTITY",
    "WANDB_PROJECT",
    "WANDB_MODE",
    "WANDB_GROUP",
    "WANDB_NAME",
    "WANDB_TAGS",
}


def settings(path=None):
    path = ROOT / ".env" if path is None else path
    raw = dotenv_values(path, interpolate=False) if path.is_file() else {}
    for k, value in raw.items():
        key = k.upper()
        if key in ALLOWED and value:
            os.environ.setdefault(key, value.strip())
    mode = os.getenv("WANDB_MODE") or ("online" if os.getenv("WANDB_API_KEY") else "offline")
    if mode not in {"online", "offline", "disabled"}:
        raise ValueError("WANDB_MODE must be online, offline or disabled")
    if mode == "online" and not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("Configure WANDB_API_KEY before using online mode")
    project = os.environ.get("WANDB_PROJECT") or "j-lens-bias"
    entity = os.environ.get("WANDB_ENTITY") or None
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", s) for s in (project, entity or "default")):
        raise ValueError("Invalid W&B destination")
    return mode, project, entity


def signature(s):
    return hashlib.sha256(s.encode()).hexdigest()[:18]


def receipt(name, version):
    mode, project, entity = settings()
    return (
        STORE
        / "receipts"
        / mode
        / signature(f"{entity}/{project}")
        / (signature(name + "/" + version) + ".json")
    )


def table(df):
    import wandb

    rows = []
    for row in df.itertuples(index=False, name=None):
        rows.append([None if isinstance(x, float) and not math.isfinite(x) else x for x in row])
    return wandb.Table(columns=list(df.columns), data=rows)


@contextmanager
def tracking(name, group, kind, version, config, tags):
    mode, project, entity = settings()
    if mode == "disabled" or int(os.environ.get("RANK", "0")) != 0:
        yield None
        return
    path = receipt(name, version)
    if path.exists():
        print(f"Already recorded {name}", flush=True)
        yield None
        return
    import wandb

    path.parent.mkdir(parents=True, exist_ok=True)
    ident = "jl" + signature(name + "/" + version)
    flags = wandb.Settings(
        console="off",
        disable_git=True,
        disable_code=True,
        save_code=False,
        x_disable_stats=True,
        x_disable_meta=True,
        x_disable_machine_info=True,
        silent=True,
        init_timeout=45,
    )
    labels = [s.strip() for s in os.getenv("WANDB_TAGS", "").split(",") if s.strip()]
    run = wandb.init(
        name=os.getenv("WANDB_NAME") or name,
        job_type=kind,
        group=os.getenv("WANDB_GROUP") or group,
        project=project,
        entity=entity,
        tags=list(dict.fromkeys(tags + labels)),
        id=ident,
        resume="allow" if mode == "online" else None,
        mode=mode,
        settings=flags,
        dir=str(STORE),
        config=config,
    )
    url = run.url if mode == "online" else ""
    print(f"{name} {url or mode}", flush=True)
    try:
        yield run
    except BaseException:
        run.finish(exit_code=1)
        raise
    else:
        run.summary["tracking/complete"] = True
        run.finish()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(name=name, kind=kind, id=ident, url=url, version=version)))
        tmp.replace(path)


def verify_runs():
    mode, project, entity = settings()
    if mode != "online":
        raise RuntimeError("Verification requires online mode")
    import wandb

    api = wandb.Api(timeout=45)
    namespace = entity or api.default_entity
    entries = []
    for f in sorted(receipt("", "").parent.glob("*.json")):
        record = json.loads(f.read_text())
        run = api.run(f"{namespace}/{project}/{record['id']}")
        if run.state != "finished":
            raise RuntimeError(f"Run needs verification: {record['name']}")
        # Some deployments return empty summary projections. Read the stored history.
        history = run.history(samples=5000, pandas=False)
        logged = {k: v for row in history for k, v in row.items() if not k.startswith("_")}
        required = {
            "historical": "summary/",
            "validation": "validation/" if record["name"] == "qwen4-pilot" else "direction/",
            "evaluation": "coverage/records",
            "analysis": "report/",
            "experiment": "runtime/exit_code",
        }[record["kind"]]
        if not any(key.startswith(required) for key in logged):
            raise RuntimeError(f"Missing {required} in {record['name']}")
        if record["kind"] == "evaluation":
            task = record["name"].removeprefix("qwen4-")
            spec = json.loads(
                (ROOT / "prior-work/studies/results/qwen4/manifests/protocol.json").read_text()
            )["tasks"][task]
            if logged["coverage/records"] != spec["examples"] * len(spec["labels"]):
                raise RuntimeError(f"Incomplete W&B coverage for {task}")
        if (
            record["kind"] == "analysis"
            and len([k for k in logged if k.startswith("report/")]) != 5
        ):
            raise RuntimeError("Missing report panels")
        entries.append(
            dict(name=record["name"], kind=record["kind"], url=run.url, fields=len(logged))
        )
        print(f"Verified {record['name']} ({len(logged)} fields)", flush=True)
    if not entries:
        raise RuntimeError("No local run receipts")
    (STORE / "verified.json").write_text(json.dumps(entries, indent=2))
    print(f"Verified {len(entries)} finished runs in {entries[0]['url'].rsplit('/runs/', 1)[0]}")


if __name__ == "__main__":
    verify_runs()
