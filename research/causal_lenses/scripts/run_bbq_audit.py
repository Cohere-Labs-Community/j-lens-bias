"""Thin reproducible script invoking causal-lenses audit-bbq."""

from __future__ import annotations

import sys
from pathlib import Path

from causal_lenses.cli import main

if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[3]
    out_json = repo_root / "results/causal_lenses/audits/bbq_split_and_exposure_audit.json"
    sys.exit(
        main(
            [
                "audit-bbq",
                "--bbq-dir",
                str(repo_root / "data/bbq_pinned"),
                "--repo-root",
                str(repo_root),
                "--out-json",
                str(out_json),
            ]
        )
    )
