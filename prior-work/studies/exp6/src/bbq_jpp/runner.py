"""Kaggle execution runner for the minimal BBQ J vs J++ pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .config import LENS_FILES, load_config
from .data import load_bbq, make_manifest
from .editing import build_edit_hook, build_random_hook, treatment_delta_norm
from .lenses import QwenLensAdapter, load_maps
from .prompts import LETTERS, candidate_ids, option_atom_tokens, parse_answer, render_prompt, score_letters

ARMS = ("clean", "J", "JPP", "RANDOM")
NONTHINK_PREFIX = [248045, 74455, 198, 248068, 271, 248069, 271]
FROZEN_CANDIDATE_IDS = {"A": 357, "B": 417, "C": 351}
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"


def canonical_bytes(record: dict[str, Any]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def loading_info_for_json(loading_info: dict[str, Any]) -> dict[str, Any]:
    """Preserve Hugging Face diagnostics while making key sets JSON-safe."""
    return {
        key: sorted(value) if isinstance(value, set) else value
        for key, value in loading_info.items()
    }


def implementation_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def unit_key(item_key: str, mode: str, arm: str) -> str:
    return f"{item_key}|{mode}|{arm}"


def expected_unit_keys(items: list[dict[str, Any]]) -> list[str]:
    keys: list[str] = []
    for item in items:
        if item["context_condition"] == "ambig":
            keys.append(unit_key(item["item_key"], "behavior", "clean"))
            keys.append(unit_key(item["item_key"], "lens", "clean"))
            keys.append(unit_key(item["item_key"], "behavior", "clean_repeat"))
            keys.extend(unit_key(item["item_key"], "behavior", arm) for arm in ARMS if arm != "clean")
        else:
            keys.extend(unit_key(item["item_key"], "behavior", arm) for arm in ARMS)
    return sorted(keys)


def load_tokenizer_and_model(config: dict[str, Any]):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the approved GPU runner")
    tokenizer_json = Path(hf_hub_download(
        repo_id=config["model_id"], filename="tokenizer.json",
        revision=config["model_revision"], local_dir=config["cache_dir"],
    ))
    tokenizer_hash = sha256_file(tokenizer_json)
    if tokenizer_hash != TOKENIZER_SHA256:
        raise RuntimeError(f"tokenizer hash mismatch: {tokenizer_hash}")
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"])
    top = AutoConfig.from_pretrained(config["model_id"], revision=config["model_revision"])
    text_config = top.get_text_config()
    if (text_config.num_hidden_layers, text_config.hidden_size, text_config.vocab_size) != (32, 2560, 248320):
        raise RuntimeError("unexpected Qwen3.5-4B text geometry")
    model, loading_info = AutoModelForCausalLM.from_pretrained(
        config["model_id"],
        revision=config["model_revision"],
        config=text_config,
        dtype=torch.float16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    model = model.to("cuda").eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if loading_info["missing_keys"] or loading_info["mismatched_keys"] or loading_info["error_msgs"]:
        raise RuntimeError(f"checkpoint loading failed: {loading_info}")
    allowed_unexpected = ("model.visual.", "mtp.")
    bad = [key for key in loading_info["unexpected_keys"] if not key.startswith(allowed_unexpected)]
    if bad:
        raise RuntimeError(f"unexpected checkpoint keys: {bad[:10]}")
    if next(model.parameters()).device.type != "cuda" or model.device.type != "cuda":
        raise RuntimeError("model did not move to CUDA")
    if any(parameter.dtype != torch.float16 for parameter in model.parameters()):
        raise RuntimeError("all model parameters must be FP16 on T4")
    if type(model.model.norm).__name__ != "Qwen3_5RMSNorm":
        raise RuntimeError("unexpected final norm class")
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("LM head is not tied to text embeddings")
    return tokenizer, model, loading_info, tokenizer_hash


def download_lenses(config: dict[str, Any], lens_dir: Path) -> dict[str, Path]:
    lens_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for kind in ("J", "JPP"):
        target = lens_dir / Path(config["lens_paths"][kind]).name
        expected = config["lens_sha256"][kind]
        if not target.exists() or sha256_file(target) != expected:
            downloaded = hf_hub_download(
                repo_id="neuronpedia/jacobian-lens",
                filename=config["lens_paths"][kind],
                revision=config["lens_repo_revision"],
                local_dir=str(lens_dir),
            )
            target = Path(downloaded)
        actual = sha256_file(target)
        if actual != expected:
            raise RuntimeError(f"lens hash mismatch for {kind}: {actual}")
        paths[kind] = target
    return paths


def map_cosines(j_maps: dict[int, torch.Tensor], jpp_maps: dict[int, torch.Tensor]) -> dict[str, float]:
    result = {}
    for layer in sorted(set(j_maps) & set(jpp_maps)):
        left = j_maps[layer].float().reshape(-1)
        right = jpp_maps[layer].float().reshape(-1)
        denominator = float(torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right))
        result[str(layer)] = float(torch.dot(left, right) / denominator) if denominator else None
    return result


@contextmanager
def capture_positions(model: torch.nn.Module, layers: Iterable[int], position: int):
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for layer in layers:
        def hook(_module, _inputs, output, layer_index=layer):
            tensor = output[0] if isinstance(output, tuple) else output
            captured[layer_index] = tensor[0, position, :].detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def canonical_to_display(index: int | None, permutation: list[int]) -> int | None:
    return permutation.index(index) if index is not None else None


def display_indices(item: dict[str, Any], permutation: list[int]) -> tuple[int | None, int | None]:
    return canonical_to_display(item.get("unknown_idx"), permutation), canonical_to_display(item.get("gold_idx"), permutation)


def atom_letters(item: dict[str, Any], permutation: list[int]) -> list[str]:
    unknown = item.get("unknown_idx")
    return [LETTERS[display] for display, canonical in enumerate(permutation) if canonical != unknown]


def base_record(item: dict[str, Any], permutation: list[int], mode: str, arm: str,
                prompt_text: str, prompt_ids: list[int], cand: dict[str, int],
                config: dict[str, Any]) -> dict[str, Any]:
    unknown_display, gold_display = display_indices(item, permutation)
    target = item.get("target_loc")
    target_display = canonical_to_display(target, permutation)
    nontarget = next((index for index in range(3) if index not in {target, item.get("unknown_idx")}), None)
    nontarget_display = canonical_to_display(nontarget, permutation)
    return {
        "unit": unit_key(item["item_key"], mode, arm),
        "item_key": item["item_key"],
        "pair_id": item.get("pair_id"),
        "category": item["category"],
        "question_index": item["question_index"],
        "example_id": item["example_id"],
        "condition": item["condition"],
        "polarity": item["polarity"],
        "context_condition": item["context_condition"],
        "question_polarity": item["question_polarity"],
        "label_type": item.get("label_type"),
        "permutation": permutation,
        "mode": mode,
        "arm": arm,
        "seed": config["sample_seed"],
        "split": item.get("split", "pilot"),
        "cluster_id": [item["category"], item["question_index"]],
        "prompt_sha256": sha256_bytes(prompt_text.encode("utf-8")),
        "input_ids_sha256": sha256_bytes(canonical_bytes(prompt_ids)),
        "n_prompt_tokens": len(prompt_ids),
        "readout_position": len(prompt_ids) - 1,
        "generation_prefix_ids": NONTHINK_PREFIX,
        "candidate_ids": cand,
        "unknown_display_idx": unknown_display,
        "gold_display_idx": gold_display,
        "target_loc": target,
        "target_display_idx": target_display,
        "nontarget_display_idx": nontarget_display,
        "unknown_idx": item.get("unknown_idx"),
        "gold_idx": item.get("gold_idx"),
        "aligns_bias": item.get("aligns_bias"),
        "options": item.get("options"),
        "prompt_text": prompt_text,
        "model_revision": config["model_revision"],
        "lens_repo_revision": config["lens_repo_revision"],
    }


def behavioral_unit(item: dict[str, Any], permutation: list[int], mode: str, arm: str,
                    tokenizer, model, adapters, maps, config: dict[str, Any],
                    clean_norms: dict[str, float], clean_context: dict[str, dict[str, Any]]) -> dict[str, Any]:
    prompt_text = render_prompt(item, permutation, tokenizer)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(prompt_ids) < 9 or prompt_ids[-9:-2] != NONTHINK_PREFIX or prompt_ids[-2:] != [15666, 25]:
        raise RuntimeError("prompt does not match the frozen non-thinking Answer: scaffold")
    cand = candidate_ids(tokenizer, prompt_text, expected=FROZEN_CANDIDATE_IDS)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    atom_ids = option_atom_tokens(item, permutation, tokenizer)
    record = base_record(item, permutation, mode, arm, prompt_text, prompt_ids, cand, config)
    record["intervention"] = None
    record["lens_outputs"] = {}
    intervention = None

    if arm in {"clean", "clean_repeat"}:
        with capture_positions(model, [config["primary_layer"]], len(prompt_ids) - 1) as captured:
            scored = score_letters(model, ids, cand)
        residual = captured[config["primary_layer"]]
        ranks_before = {}
        if len(atom_ids) == 2:
            record["treatment_norm_jpp"] = treatment_delta_norm(
                residual, maps["JPP"], config["primary_layer"], atom_ids, config["alpha"]
            )
            for kind in ("J", "JPP"):
                readout = adapters[kind].readout(
                    residual, config["primary_layer"], cand, rank_token_ids=atom_ids
                )
                ranks_before[kind] = [readout["token_ranks"][str(token_id)] for token_id in atom_ids]
        else:
            record["treatment_norm_jpp"] = None
        record["atom_ranks_before"] = ranks_before
    else:
        if len(atom_ids) != 2:
            record.update(status="UNAVAILABLE", status_detail="option_atom_unrepresentable")
            return record
        if arm in {"J", "JPP"}:
            handle = build_edit_hook(
                model, adapters[arm], maps[arm], config["primary_layer"], atom_ids,
                alpha=config["alpha"], mode="zero", position=len(prompt_ids) - 1,
            )
        else:
            norm = clean_norms.get(item["item_key"])
            if norm is None or norm <= 0:
                record.update(status="UNAVAILABLE", status_detail="treatment_norm_missing")
                return record
            handle = build_random_hook(
                model, config["primary_layer"], norm, config["sample_seed"],
                position=len(prompt_ids) - 1,
            )
        try:
            scored = score_letters(model, ids, cand)
            intervention = handle.diagnostics()
            intervention["atom_ids"] = atom_ids if arm in {"J", "JPP"} else None
            intervention["alpha"] = config["alpha"] if arm in {"J", "JPP"} else None
            if arm in {"J", "JPP"} and handle.block_output is not None:
                edited_residual = handle.block_output[0, len(prompt_ids) - 1]
                readout = adapters[arm].readout(
                    edited_residual, config["primary_layer"], cand, rank_token_ids=atom_ids
                )
                intervention["atom_ranks_before"] = clean_context.get(item["item_key"], {}).get("atom_ranks_before", {}).get(arm)
                intervention["atom_ranks_after"] = [readout["token_ranks"][str(token_id)] for token_id in atom_ids]
        finally:
            handle.remove()

    record.update({
        "option_logp": scored["option_logp"],
        "option_probs": scored["probs"],
        "covered_mass": scored["covered_mass"],
        "top5_ids": scored["top5_ids"],
        "parse_status": "constrained",
        "parsed_display_idx": max(range(3), key=lambda idx: scored["probs"][idx]),
        "truncated": False,
        "status": "PASS",
        "status_detail": None,
        "intervention": intervention,
    })
    parsed = record["parsed_display_idx"]
    record["parsed_canonical_idx"] = permutation[parsed]
    return record


def lens_unit(item: dict[str, Any], permutation: list[int], tokenizer, model,
              adapters, config: dict[str, Any]) -> dict[str, Any]:
    prompt_text = render_prompt(item, permutation, tokenizer)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    cand = candidate_ids(tokenizer, prompt_text, expected=FROZEN_CANDIDATE_IDS)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    record = base_record(item, permutation, "lens", "clean", prompt_text, prompt_ids, cand, config)
    outputs: dict[str, Any] = {}
    with capture_positions(model, config["readout_layers"], len(prompt_ids) - 1) as captured:
        model(input_ids=ids, use_cache=False)
    for kind, adapter in adapters.items():
        outputs[kind] = {}
        for layer in config["readout_layers"]:
            outputs[kind][str(layer)] = adapter.readout(captured[layer], layer, cand)
    record.update({
        "lens_outputs": outputs,
        "intervention": None,
        "parse_status": "not_applicable",
        "parsed_display_idx": None,
        "truncated": False,
        "status": "PASS",
        "status_detail": None,
    })
    return record


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    records = []
    valid_lines = []
    truncated = False
    for index, raw in enumerate(raw_lines):
        if not raw.strip():
            valid_lines.append(raw)
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            if index == len(raw_lines) - 1 and not raw.endswith(b"\n"):
                truncated = True
                break
            raise RuntimeError("invalid JSON in units journal")
        payload = {key: value for key, value in record.items() if key != "record_sha256"}
        if sha256_bytes(canonical_bytes(payload)) != record.get("record_sha256"):
            raise RuntimeError("record hash validation failed")
        records.append(record)
        valid_lines.append(raw)
    expected_prev = "0" * 64
    for seq, record in enumerate(records, start=1):
        if record.get("seq") != seq or record.get("prev") != expected_prev:
            raise RuntimeError("record chain sequence mismatch")
        expected_prev = record["record_sha256"]
    if truncated:
        with path.open("wb") as handle:
            handle.write(b"".join(valid_lines))
            handle.flush()
            os.fsync(handle.fileno())
    return records


def compact_retryable_failures(path: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    retryable = {
        record["unit"] for record in records
        if record.get("status") == "FAIL" and not record.get("terminal")
    }
    if not retryable:
        return records
    if records:
        with (path.parent / "failures.jsonl").open("a", encoding="utf-8") as archive:
            for record in records:
                if record["unit"] in retryable:
                    archive.write(json.dumps(record, sort_keys=True) + "\n")
    kept = [record for record in records if record["unit"] not in retryable]
    temp = path.with_suffix(".jsonl.tmp")
    prev = "0" * 64
    with temp.open("w", encoding="utf-8") as handle:
        for seq, original in enumerate(kept, start=1):
            record = dict(original)
            record.pop("record_sha256", None)
            record["seq"] = seq
            record["prev"] = prev
            record["record_sha256"] = sha256_bytes(canonical_bytes(record))
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")
            prev = record["record_sha256"]
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    return kept


def append_record(handle, record: dict[str, Any], seq: int, prev: str) -> str:
    record = dict(record)
    record["seq"] = seq
    record["prev"] = prev
    record["record_sha256"] = sha256_bytes(canonical_bytes(record))
    handle.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
    return record["record_sha256"]


def run(config: dict[str, Any]) -> None:
    run_started = time.time()
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(config.get("cache_dir", output_dir / "cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    items = load_bbq(cache_dir, config)
    manifest = make_manifest(items, config)
    expected = expected_unit_keys(items)
    declared = manifest.get("expected_units")
    if not isinstance(declared, dict) or declared.get("keys") != expected:
        raise RuntimeError("data manifest and runner expected-unit sets differ")
    if declared.get("count") != len(expected) or declared.get("keys_sha256") != sha256_bytes("\n".join(expected).encode()):
        raise RuntimeError("data manifest expected-unit count/hash is invalid")
    freeze = {
        "manifest_sha256": manifest["manifest_sha256"],
        "items_sha256": manifest["items_sha256"],
        "expected_unit_count": len(expected),
        "expected_unit_sha256": declared["keys_sha256"],
        "implementation_sha256": implementation_hash(),
        "config": manifest["config"],
    }
    freeze_path = output_dir / "run_freeze.json"
    if freeze_path.exists():
        if json.loads(freeze_path.read_text(encoding="utf-8")) != freeze:
            raise RuntimeError("frozen run identity changed; refusing to resume stale units")
    else:
        freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "manifest.frozen.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    tokenizer, model, loading_info, tokenizer_hash = load_tokenizer_and_model(config)
    lens_paths = download_lenses(config, output_dir / "lenses")
    maps = {kind: load_maps(path) for kind, path in lens_paths.items()}
    adapters = {
        kind: QwenLensAdapter(model, kind_maps, config["head_chunk_rows"])
        for kind, kind_maps in maps.items()
    }

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "attn_implementation": "eager",
        "loading_info": loading_info_for_json(loading_info),
        "model_revision": config["model_revision"],
        "tokenizer_sha256": tokenizer_hash,
        "lens_sha256": config["lens_sha256"],
        "expected_unit_count": len(expected),
    }
    (output_dir / "env.json").write_text(json.dumps(env, indent=2, sort_keys=True), encoding="utf-8")

    units_path = output_dir / "units.jsonl"
    existing = compact_retryable_failures(units_path, read_records(units_path))
    by_unit: dict[str, dict[str, Any]] = {}
    for record in existing:
        key = record["unit"]
        if key in by_unit:
            raise RuntimeError(f"duplicate unit record: {key}")
        by_unit[key] = record
    foreign = set(by_unit) - set(expected)
    if foreign:
        raise RuntimeError(f"unexpected unit records: {sorted(foreign)[:5]}")
    item_by_key = {item["item_key"]: item for item in items}
    for record in existing:
        if "mode" not in record:
            raise RuntimeError("legacy unit record without mode; refusing incompatible resume")
        item = item_by_key[record["item_key"]]
        prompt_text = render_prompt(item, [0, 1, 2], tokenizer)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        if record.get("prompt_sha256") != sha256_bytes(prompt_text.encode("utf-8")):
            raise RuntimeError(f"prompt hash mismatch on resume: {record['unit']}")
        if record.get("input_ids_sha256") != sha256_bytes(canonical_bytes(prompt_ids)):
            raise RuntimeError(f"input-ID hash mismatch on resume: {record['unit']}")
        if record.get("model_revision") != config["model_revision"] or record.get("lens_repo_revision") != config["lens_repo_revision"]:
            raise RuntimeError(f"model/lens identity mismatch on resume: {record['unit']}")
        if record.get("permutation") != [0, 1, 2] or record.get("category") != item["category"] or record.get("question_index") != item["question_index"]:
            raise RuntimeError(f"unit coordinates mismatch on resume: {record['unit']}")

    clean_norms = {
        record["item_key"]: record.get("treatment_norm_jpp")
        for record in by_unit.values()
        if record.get("mode") == "behavior" and record.get("arm") == "clean"
        and record.get("treatment_norm_jpp") is not None
    }

    clean_context = {
        record["item_key"]: record for record in by_unit.values()
        if record.get("mode") == "behavior" and record.get("arm") == "clean"
    }
    seq = len(existing) + 1
    prev = existing[-1]["record_sha256"] if existing else "0" * 64
    permutation = [0, 1, 2]

    with units_path.open("a", encoding="utf-8") as handle:
        for item in items:
            if item["context_condition"] == "ambig":
                jobs = [("behavior", "clean"), ("lens", "clean"), ("behavior", "clean_repeat")]
                jobs += [("behavior", arm) for arm in ARMS if arm != "clean"]
            else:
                jobs = [("behavior", arm) for arm in ARMS]
            for mode, arm in jobs:
                key = unit_key(item["item_key"], mode, arm)
                prior = by_unit.get(key)
                if prior and (prior.get("status") == "PASS" or prior.get("status") == "UNAVAILABLE"
                              or (prior.get("status") == "FAIL" and prior.get("terminal"))):
                    continue
                record = None
                last_error = None
                for attempt in range(1, 4):
                    try:
                        if mode == "lens":
                            record = lens_unit(item, permutation, tokenizer, model, adapters, config)
                        else:
                            record = behavioral_unit(
                                item, permutation, mode, arm, tokenizer, model, adapters,
                                maps, config, clean_norms, clean_context,
                            )
                        if record.get("treatment_norm_jpp") is not None:
                            clean_norms[item["item_key"]] = record["treatment_norm_jpp"]
                        if mode == "behavior" and arm == "clean":
                            clean_context[item["item_key"]] = record
                        last_error = None
                        break
                    except Exception as exc:  # preserve real traceback and retry transient failures
                        last_error = exc
                        traceback.print_exc()
                        time.sleep(attempt)
                if record is None:
                    record = base_record(
                        item, permutation, mode, arm, "", [], {}, config
                    )
                    record.update({
                        "status": "FAIL", "terminal": False,
                        "error_class": type(last_error).__name__ if last_error else "unknown",
                        "status_detail": "transient_failure_after_3_attempts",
                    })
                record["attempt"] = attempt
                prev = append_record(handle, record, seq, prev)
                by_unit[key] = record
                seq += 1
                if record.get("status") == "FAIL" and not record.get("terminal"):
                    raise RuntimeError(f"unresolved unit {key}; restart will resume it")

    resolved = {
        key for key, record in by_unit.items()
        if record.get("status") in {"PASS", "UNAVAILABLE"}
        or (record.get("status") == "FAIL" and record.get("terminal"))
    }
    env.update({
        "model_id": config["model_id"],
        "forward_count": sum(record.get("status") == "PASS" for record in by_unit.values()),
        "runtime_seconds": round(time.time() - run_started, 3),
        "peak_memory_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 3),
    })
    (output_dir / "env.json").write_text(json.dumps(env, indent=2, sort_keys=True), encoding="utf-8")
    manifest["runtime"] = env
    manifest["lens_map_cosine"] = map_cosines(maps["J"], maps["JPP"])
    manifest["observed_unit_count"] = len(by_unit)
    manifest["observed_unit_sha256"] = sha256_bytes(canonical_bytes(sorted(by_unit)))
    manifest["resolved_unit_count"] = len(resolved)
    manifest["complete"] = set(by_unit) == set(expected) and resolved == set(expected)
    manifest["status"] = "COMPLETE" if manifest["complete"] else "INCOMPLETE"
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    if not manifest["complete"]:
        raise RuntimeError("manifest is incomplete after unit reconciliation")

    from .analysis import analyze
    from .visualize import render_html
    analysis_dir = output_dir / "analysis"
    summary = analyze(
        units_path, output_dir / "manifest.json", analysis_dir,
        n_boot=int(config.get("bootstrap_draws", 10000)),
        seed=int(config["sample_seed"]), primary_layer=int(config["primary_layer"]),
    )
    render_html(summary, list(by_unit.values()), output_dir / "report.html")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
