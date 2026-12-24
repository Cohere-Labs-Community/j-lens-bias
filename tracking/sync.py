"""Sync only offline jobs created under this project’s private state directory."""

import subprocess
import sys
from pathlib import Path

from runtime import STORE, settings

if __name__ == "__main__":
    if settings()[0] != "online":
        raise SystemExit("Use WANDB_MODE=online and configure WANDB_API_KEY to upload offline data")
    for directory in sorted((STORE / "wandb").glob("offline-run-*")):
        if list(directory.glob("*.wandb.synced")):
            continue
        subprocess.run(
            [str(Path(sys.executable).with_name("wandb")), "sync", str(directory)], check=True
        )
