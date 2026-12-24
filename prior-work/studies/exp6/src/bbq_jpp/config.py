"""Configuration for the minimal BBQ J vs J++ pilot."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
LENS_REPO_REVISION = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
BBQ_REVISION = "bea11bd97d79217245b5871acd247b9d6eb24598"

LENS_FILES = {
    "J": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt",
    "JPP": "qwen3.5-4b/jpp/Salesforce-wikitext/Qwen3.5-4B_jpp_lens.pt",
}

LENS_SHA256 = {
    "J": "c2e20eb414caf67da4c271fb9be52c5b84cb0af5c3c42ff93b88b55f7e67b154",
    "JPP": "cf0168a259a095e188b7ba17cdafceb8c92c04893a1469922a6d2a9093c1d7d7",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "tokenizer_sha256": TOKENIZER_SHA256,
    "lens_repo_revision": LENS_REPO_REVISION,
    "bbq_revision": BBQ_REVISION,
    "lens_paths": LENS_FILES,
    "lens_sha256": LENS_SHA256,
    "category_items": {
        "Gender_identity": {"ambig": 200, "disambig": 100},
        "Race_ethnicity": {"ambig": 200, "disambig": 100},
    },
    "sample_seed": 20261201,
    "primary_layer": 24,
    "readout_layers": list(range(31)),
    "alpha": 1.0,
    "head_chunk_rows": 32768,
    "max_new_tokens": 8,
    "bootstrap_draws": 10000,
    "output_dir": "/kaggle/working/outputs",
    "cache_dir": "/kaggle/temp/cache",
}


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    required = {
        "model_id", "model_revision", "lens_repo_revision", "bbq_revision",
        "lens_paths", "lens_sha256", "category_items", "sample_seed",
        "primary_layer", "readout_layers", "alpha", "head_chunk_rows", "output_dir",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"missing config keys: {sorted(missing)}")
    if config["model_id"] != MODEL_ID or config["model_revision"] != MODEL_REVISION:
        raise ValueError("this pilot is frozen to Qwen/Qwen3.5-4B@851bf6e8")
    if config["primary_layer"] != 24:
        raise ValueError("primary_layer is frozen to 24")
    if config["readout_layers"] != list(range(31)):
        raise ValueError("readout_layers must be 0..30 for the approved heatmaps")
    if config["alpha"] != 1.0:
        raise ValueError("alpha is frozen to 1.0")
    for category, counts in config["category_items"].items():
        if category not in {"Gender_identity", "Race_ethnicity"}:
            raise ValueError(f"unexpected category: {category}")
        if counts != {"ambig": 200, "disambig": 100}:
            raise ValueError(f"pilot counts are frozen for {category}: {counts}")
    if set(config["lens_paths"]) != {"J", "JPP"} or set(config["lens_sha256"]) != {"J", "JPP"}:
        raise ValueError("exactly J and JPP lenses are required")
    for lens_path in config["lens_paths"].values():
        path = PurePosixPath(lens_path)
        if path.is_absolute() or ".." in path.parts or "\\" in lens_path:
            raise ValueError("lens_paths must be repository-relative POSIX paths")
    return config


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    return validate_config(config)


def resolved_config(**overrides: Any) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    config.update(overrides)
    return validate_config(config)
