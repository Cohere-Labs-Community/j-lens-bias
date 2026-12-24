"""Run an experiment in its own Python environment with one external W&B writer."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import uuid

from metrics import valid_event
from runtime import STORE, tracking


def invoke(command, run, events):
    env = os.environ.copy()
    # The subprocess can use any Python environment. It does not need the W&B secret.
    env.pop("WANDB_API_KEY", None)
    env["JLENS_METRICS_FILE"] = str(events)
    env["WANDB_MODE"] = "disabled"
    started = time.monotonic()
    with events.open("r") as reader, subprocess.Popen(command, env=env) as child:
        pending = ""
        while True:
            done = child.poll() is not None
            pending += reader.read()
            lines = pending.split("\n")
            pending = lines.pop()
            for line in lines:
                event = json.loads(line)
                if not valid_event(event):
                    raise ValueError("Expected numeric metric event")
                if run is not None:
                    run.log(event)
            if done:
                break
            time.sleep(0.5)
    if pending:
        raise ValueError("Truncated metric event")
    if run is not None:
        run.log(
            {"runtime/seconds": time.monotonic() - started, "runtime/exit_code": child.returncode}
        )
    if child.returncode:
        raise SystemExit(child.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", help="Name such as exp5, exp6-das or exp7")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,60}", args.experiment) or not args.command:
        parser.error("Provide a short experiment name and a command")
    ident = uuid.uuid4().hex
    STORE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=STORE) as td:
        path = os.path.join(td, "metrics.jsonl")
        from pathlib import Path

        events = Path(path)
        events.touch(mode=0o600)
        with tracking(
            args.experiment,
            args.experiment,
            "experiment",
            ident,
            {"experiment": args.experiment},
            ["j-lens", args.experiment],
        ) as run:
            invoke(args.command, run, events)


if __name__ == "__main__":
    main()
