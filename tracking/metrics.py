"""Dependency-free numeric event writer for scripts or notebooks launched via scripts/track."""

import json
import math
import os
import re


def valid_event(values):
    return (
        isinstance(values, dict)
        and bool(values)
        and all(
            isinstance(k, str)
            and re.fullmatch(r"[A-Za-z][\w./-]{0,95}", k)
            and isinstance(v, (int, float))
            and math.isfinite(v)
            for k, v in values.items()
        )
    )


def log(values):
    dest = os.environ.get("JLENS_METRICS_FILE")
    if not dest or os.environ.get("RANK", "0") != "0":
        return
    if not valid_event(values):
        raise ValueError("Only finite scalar metrics are supported")
    with open(dest, "a") as f:
        f.write(json.dumps(values, allow_nan=False) + "\n")
