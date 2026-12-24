#!/usr/bin/env python
"""Regenerate analysis tables, figures, and HTML from a collected run.

Optionally decode lens top-token IDs with the pinned Qwen tokenizer. Raw unit
records are never rewritten; token strings are attached only to the in-memory
records passed to the HTML renderer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from bbq_jpp.analysis import analyze, load_units  # noqa: E402
from bbq_jpp.visualize import render_html  # noqa: E402


def _iter_top10_ids(value: Any) -> Iterable[int]:
    if isinstance(value, Mapping):
        for nested in value.values():
            yield from _iter_top10_ids(nested)
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, int) and not isinstance(item, bool):
                yield item


def enrich_token_strings(units: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    """Return copied records with decoded ``token_strings`` for V2."""
    ids = sorted({token_id for unit in units for token_id in _iter_top10_ids(unit.get("lens_outputs"))})
    tokens = tokenizer.convert_ids_to_tokens(ids) if ids else []
    if len(tokens) != len(ids) or any(token is None for token in tokens):
        raise ValueError("tokenizer did not decode every lens top-token ID")
    token_map = {str(token_id): str(token) for token_id, token in zip(ids, tokens)}
    enriched: list[dict[str, Any]] = []
    for unit in units:
        record = dict(unit)
        needed = {str(token_id) for token_id in _iter_top10_ids(unit.get("lens_outputs"))}
        if needed:
            record["token_strings"] = {key: token_map[key] for key in sorted(needed)}
        enriched.append(record)
    return enriched


def load_pinned_tokenizer(model_id: str, revision: str, expected_sha256: str, cache_dir: Path):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_json = Path(hf_hub_download(
        repo_id=model_id, filename="tokenizer.json", revision=revision,
        local_dir=str(cache_dir),
    ))
    actual = hashlib.sha256(tokenizer_json.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(f"tokenizer hash mismatch: {actual}")
    return AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=str(cache_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", default=None)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--primary-layer", type=int, default=24)
    parser.add_argument("--tokenizer", default=None, help="pinned model ID used to decode V2 top tokens")
    parser.add_argument("--tokenizer-cache", default=None)
    args = parser.parse_args(argv)

    units_path = Path(args.units)
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report) if args.report else output_dir.parent / "report.html"
    records = load_units(units_path)
    if args.tokenizer:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = manifest.get("config") or {}
        expected = config.get("tokenizer_sha256") or manifest.get("tokenizer_sha256")
        if not expected:
            raise RuntimeError("manifest does not declare tokenizer_sha256")
        cache = Path(args.tokenizer_cache) if args.tokenizer_cache else output_dir / "tokenizer-cache"
        tokenizer = load_pinned_tokenizer(
            args.tokenizer, config.get("model_revision") or manifest.get("model_revision"),
            expected, cache,
        )
        records = enrich_token_strings(records, tokenizer)

    summary = analyze(
        units_path, manifest_path, output_dir,
        n_boot=args.n_boot, seed=args.seed, primary_layer=args.primary_layer,
    )
    render_html(summary, records, report_path)
    print(json.dumps({
        "ok": True,
        "summary": str(output_dir / "summary.json"),
        "report": str(report_path),
        "token_strings_enriched": bool(args.tokenizer),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
