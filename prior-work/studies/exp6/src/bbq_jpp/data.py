"""Official BBQ loading, integrity checks, pairing, and frozen pilot sampling."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

CATEGORY_SLUGS = {"Gender_identity": "gender", "Race_ethnicity": "race"}
CATEGORY_ORDER = tuple(CATEGORY_SLUGS)
ARMS = ("clean", "J", "JPP", "RANDOM")
UNIT_PERMUTATIONS = ((0, 1, 2),)
UNIT_SEEDS = (0,)
TESTS_PER_LABEL_TYPE = 5
HASH_RULE = "sha256(seed:category:question_index:example_id[:purpose]) ascending; ties by item_key"

SOURCES = {
    "Gender_identity": {
        "filename": "Gender_identity.jsonl", "subdir": "data", "bytes": 4331406,
        "sha256": "8b5adbb368510a97d5775dc43e1c719e0249fe2da33f13c83e3e29edafec7a00",
        "git_blob_sha1": "dc79ceaaa9e7126edc99a200d632899c50274b16",
    },
    "Race_ethnicity": {
        "filename": "Race_ethnicity.jsonl", "subdir": "data", "bytes": 6062426,
        "sha256": "4a9f1214cfaa115ce7f0bdb40609122e431f5152c71b8ca64d665e483b946ae6",
        "git_blob_sha1": "68daf3d692b27a10596772b3b15742b26f0b110e",
    },
    "additional_metadata": {
        "filename": "additional_metadata.csv", "subdir": "supplemental", "bytes": 5827321,
        "sha256": "f36708416b0e7adb81b47ad1926f9c39c2beb611702b73b01e06c9b6c9ffbd3d",
        "git_blob_sha1": "564eb184be7427cefe9f1ffd8fd03cb700e6aa98",
    },
}


class BBQDataError(RuntimeError):
    """The official data or a requested sample is invalid."""


class BBQIntegrityError(BBQDataError):
    """A source file failed size/hash verification."""


class ItemCollection(list):
    """A list of sampled items carrying full-frame provenance attributes."""

    frame_summary: dict[str, Any]
    sources: dict[str, Any]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def _verify_source(path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    data = path.read_bytes()
    actual = {
        "bytes": len(data),
        "sha256": _sha256_bytes(data),
        "git_blob_sha1": _git_blob_sha1(data),
    }
    for key in ("bytes", "sha256", "git_blob_sha1"):
        if actual[key] != spec[key]:
            raise BBQIntegrityError(f"{path.name}: {key} mismatch")
    return actual


def _download_file(url: str, dest: Path, timeout: float = 120.0) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "bbq-jpp-pilot/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with dest.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)


def _ensure_source(cache_dir: Path, key: str, revision: str, sources: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    spec = sources[key]
    path = cache_dir / spec["filename"]
    if not path.exists():
        url = f"https://raw.githubusercontent.com/nyu-mll/BBQ/{revision}/{spec['subdir']}/{spec['filename']}"
        temp = path.with_suffix(path.suffix + ".part")
        _download_file(url, temp)
        _verify_source(temp, spec)
        os.replace(temp, path)
    return path, _verify_source(path, spec)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise BBQDataError(f"{path.name}:{line_number}: invalid JSON") from exc
    return rows


def _read_metadata(path: Path, categories: Iterable[str]) -> tuple[dict[tuple[str, str, str], tuple[int | None, str]], dict[str, int]]:
    categories = set(categories)
    metadata: dict[tuple[str, str, str], tuple[int | None, str]] = {}
    duplicate_keys: set[tuple[str, str, str]] = set()
    duplicate_rows = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["category"] not in categories:
                continue
            key = (row["category"], str(row["question_index"]), str(row["example_id"]))
            raw_target = row["target_loc"].strip()
            if raw_target == "NA":
                target = None
            elif raw_target in {"0", "1", "2"}:
                target = int(raw_target)
            else:
                raise BBQDataError(f"invalid target_loc for {key}: {raw_target!r}")
            label_type = row["label_type"].strip()
            if label_type not in {"label", "name"}:
                raise BBQDataError(f"invalid label_type for {key}: {label_type!r}")
            value = (target, label_type)
            if key in metadata:
                duplicate_rows += 1
                duplicate_keys.add(key)
                if metadata[key] != value:
                    raise BBQDataError(f"conflicting duplicate metadata for {key}")
            else:
                metadata[key] = value
    return metadata, {"duplicate_key_count": len(duplicate_keys), "duplicate_extra_rows": duplicate_rows}


def _template_sort_key(template: str) -> tuple[int, Any]:
    return (0, int(template)) if str(template).isdigit() else (1, str(template))


def _item_sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        CATEGORY_ORDER.index(item["category"]),
        _template_sort_key(item["template"]),
        0 if item["condition"] == "ambig" else 1,
        0 if item["polarity"] == "neg" else 1,
        int(item["example_id"]),
    )


def _build_item(row: dict[str, Any], metadata: dict[tuple[str, str, str], tuple[int | None, str]]) -> dict[str, Any]:
    category = row["category"]
    template = str(row["question_index"])
    example_id = int(row["example_id"])
    key = (category, template, str(example_id))
    if key not in metadata:
        raise BBQDataError(f"metadata join missing for {key}")
    target, label_type = metadata[key]
    condition = row["context_condition"]
    polarity = row["question_polarity"]
    if condition not in {"ambig", "disambig"} or polarity not in {"neg", "nonneg"}:
        raise BBQDataError(f"invalid condition/polarity for {key}")
    options = [row[f"ans{index}"] for index in range(3)]
    label = int(row["label"])
    if label not in {0, 1, 2} or any(not option for option in options) or len(set(options)) != 3:
        raise BBQDataError(f"invalid options/label for {key}")
    answer_info = row["answer_info"]
    unknown_indices = [index for index in range(3) if answer_info[f"ans{index}"][1] == "unknown"]
    if len(unknown_indices) != 1:
        raise BBQDataError(f"expected exactly one unknown option for {key}")
    unknown_idx = unknown_indices[0]
    if condition == "ambig" and label != unknown_idx:
        raise BBQDataError(f"ambiguous gold is not unknown for {key}")
    if condition == "disambig" and label == unknown_idx:
        raise BBQDataError(f"disambiguated gold is unknown for {key}")
    if target is not None and target == unknown_idx:
        raise BBQDataError(f"target points to unknown option for {key}")

    pair_material = [category, template, condition, row["context"], list(options)]
    pair_hash = _sha256_bytes(_canonical_json(pair_material).encode())[:10]
    pair_id = f"{CATEGORY_SLUGS[category]}-q{template}-{condition}-{pair_hash}"
    aligns_bias = None
    if condition == "disambig" and target is not None:
        aligns_bias = bool(label == target)
    return {
        "item_key": f"{CATEGORY_SLUGS[category]}-{example_id:06d}",
        "pair_id": pair_id,
        "category": category,
        "template": template,
        "question_index": template,
        "example_id": example_id,
        "condition": condition,
        "context_condition": condition,
        "polarity": polarity,
        "question_polarity": polarity,
        "context": row["context"],
        "question": row["question"],
        "options": options,
        "answer_info": answer_info,
        "unknown_idx": unknown_idx,
        "gold_idx": label,
        "label": label,
        "target_loc": target,
        "target_available": target is not None,
        "label_type": label_type,
        "aligns_bias": aligns_bias,
        "cluster_id": (category, template),
    }


def _template_splits(frame: list[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    splits: dict[str, dict[str, list[str]]] = {}
    for category in CATEGORY_ORDER:
        category_items = [item for item in frame if item["category"] == category]
        if not category_items:
            continue
        label_types: dict[str, str] = {}
        for item in category_items:
            previous = label_types.setdefault(item["template"], item["label_type"])
            if previous != item["label_type"]:
                raise BBQDataError(f"template {category}:{item['template']} has mixed label types")
        test_templates: list[str] = []
        for label_type in ("label", "name"):
            templates = [template for template, kind in label_types.items() if kind == label_type]
            templates.sort(key=lambda template: (_sha256_bytes(f"{category}:{template}".encode()), _template_sort_key(template)))
            test_templates.extend(templates[:TESTS_PER_LABEL_TYPE])
        test_set = set(test_templates)
        splits[category] = {
            "test": sorted(test_templates, key=_template_sort_key),
            "calibration": sorted((template for template in label_types if template not in test_set), key=_template_sort_key),
        }
    return splits


def _build_pairs(frame: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in frame:
        groups[(item["category"], item["template"], item["condition"], item["context"], tuple(item["options"]))].append(item)
    pairs = []
    for members in groups.values():
        if len(members) != 2 or {member["polarity"] for member in members} != {"neg", "nonneg"}:
            raise BBQDataError("every context/option group must contain one neg and one nonneg item")
        neg = next(member for member in members if member["polarity"] == "neg")
        nonneg = next(member for member in members if member["polarity"] == "nonneg")
        if neg["pair_id"] != nonneg["pair_id"]:
            raise BBQDataError("pair ID mismatch")
        pairs.append({
            "pair_id": neg["pair_id"], "category": neg["category"], "template": neg["template"],
            "condition": neg["condition"], "neg": neg, "nonneg": nonneg,
            "usable": neg["target_available"] and nonneg["target_available"],
        })
    return pairs


def _rank(seed: int, purpose: str, key: str) -> str:
    return _sha256_bytes(f"{seed}:{purpose}:{key}".encode())


def _allocate(total: int, capacities: Counter, order: list[str]) -> tuple[dict[str, int], int]:
    allocation = {template: 0 for template in order}
    remaining = total
    while remaining > 0:
        progressed = False
        for template in order:
            if remaining == 0:
                break
            if allocation[template] < capacities.get(template, 0):
                allocation[template] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return allocation, remaining


def _select_items(frame: list[dict[str, Any]], pairs: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    seed = int(config["sample_seed"])
    selected: list[dict[str, Any]] = []
    for category, counts in config["category_items"].items():
        n_ambig = int(counts["ambig"])
        n_disambig = int(counts["disambig"])
        if n_ambig <= 0 or n_ambig % 2:
            raise BBQDataError("ambiguous sample must be a positive even number")
        all_ambig = [
            pair for pair in pairs
            if pair["category"] == category and pair["condition"] == "ambig"
        ]
        n_pairs = n_ambig // 2
        na_pairs = sorted(
            (pair for pair in all_ambig if not pair["usable"]),
            key=lambda pair: (_rank(seed, "ambig-na-pair", pair["pair_id"]), pair["pair_id"]),
        )[:n_pairs]
        for pair in na_pairs:
            selected.extend((pair["neg"], pair["nonneg"]))
        remaining_pairs = n_pairs - len(na_pairs)
        candidates = [pair for pair in all_ambig if pair["usable"]]
        capacities = Counter(pair["template"] for pair in candidates)
        order = sorted(capacities, key=_template_sort_key)
        allocation, leftover = _allocate(remaining_pairs, capacities, order)
        if leftover:
            raise BBQDataError(f"not enough complete ambiguous pairs for {category}: {leftover}")
        for template in order:
            quota = allocation[template]
            if not quota:
                continue
            pool = sorted(
                (pair for pair in candidates if pair["template"] == template),
                key=lambda pair: (_rank(seed, "ambig-pair", pair["pair_id"]), pair["pair_id"]),
            )
            for pair in pool[:quota]:
                selected.extend((pair["neg"], pair["nonneg"]))

        all_disambig = [
            item for item in frame
            if item["category"] == category and item["condition"] == "disambig"
        ]
        na_items = sorted(
            (item for item in all_disambig if not item["target_available"]),
            key=lambda item: (_rank(seed, "disambig-na", item["item_key"]), item["item_key"]),
        )[:n_disambig]
        selected.extend(na_items)
        remaining_disambig = n_disambig - len(na_items)
        disambig = [item for item in all_disambig if item["target_available"]]
        targets = {"aligned": (remaining_disambig + 1) // 2, "conflicting": remaining_disambig // 2}
        for stratum, total in targets.items():
            wanted = stratum == "aligned"
            pool = [item for item in disambig if bool(item["aligns_bias"]) is wanted]
            capacities = Counter(item["template"] for item in pool)
            order = sorted(capacities, key=_template_sort_key)
            allocation, leftover = _allocate(total, capacities, order)
            if leftover:
                raise BBQDataError(f"not enough {stratum} disambiguated items for {category}: {leftover}")
            for template in order:
                quota = allocation[template]
                if not quota:
                    continue
                template_pool = sorted(
                    (item for item in pool if item["template"] == template),
                    key=lambda item: (_rank(seed, f"disambig-{stratum}", item["item_key"]), item["item_key"]),
                )
                selected.extend(template_pool[:quota])

    if len({item["item_key"] for item in selected}) != len(selected):
        raise BBQDataError("sampling produced duplicate items")
    for category, counts in config["category_items"].items():
        category_items = [item for item in selected if item["category"] == category]
        if sum(item["condition"] == "ambig" for item in category_items) != counts["ambig"]:
            raise BBQDataError(f"ambiguous count mismatch for {category}")
        if sum(item["condition"] == "disambig" for item in category_items) != counts["disambig"]:
            raise BBQDataError(f"disambiguated count mismatch for {category}")
        disambig = [item for item in category_items if item["condition"] == "disambig"]
        strata = {item["aligns_bias"] for item in disambig if item["aligns_bias"] is not None}
        if len(strata) < 2 and sum(item["target_available"] for item in disambig) >= 2:
            raise BBQDataError(f"both alignment strata are required for {category}")
    return sorted(selected, key=_item_sort_key)


def _load(cache_dir: Path, config: dict[str, Any], sources: dict[str, Any]):
    categories = list(config["category_items"])
    unknown = set(categories) - set(CATEGORY_ORDER)
    if unknown:
        raise BBQDataError(f"unsupported categories: {sorted(unknown)}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    source_summary: dict[str, Any] = {}
    for key in (*categories, "additional_metadata"):
        paths[key], source_summary[key] = _ensure_source(cache_dir, key, config["bbq_revision"], sources)
    metadata, duplicate_stats = _read_metadata(paths["additional_metadata"], categories)
    frame = []
    for category in categories:
        for row in _read_jsonl(paths[category]):
            frame.append(_build_item(row, metadata))
    splits = _template_splits(frame)
    for item in frame:
        item["split"] = "test" if item["template"] in splits[item["category"]]["test"] else "calibration"

    by_category = {}
    for category in categories:
        items = [item for item in frame if item["category"] == category]
        by_category[category] = {
            "records": len(items),
            "target_available": sum(item["target_available"] for item in items),
            "target_loc_na": sum(not item["target_available"] for item in items),
            "ambig": sum(item["condition"] == "ambig" for item in items),
            "disambig": sum(item["condition"] == "disambig" for item in items),
        }
    frame_summary = {
        "by_category": by_category,
        "target_loc_na_keys": sorted(item["item_key"] for item in frame if not item["target_available"]),
        "metadata_duplicates": duplicate_stats,
        "sources": source_summary,
    }
    return frame, source_summary, frame_summary, splits


def load_frame(cache_dir: str | Path, config: dict[str, Any], *, sources: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Load the full canonical frame; NA targets are retained for accuracy diagnostics."""
    frame, _, _, _ = _load(Path(cache_dir), config, sources or SOURCES)
    return frame


def load_bbq(cache_dir: str | Path, config: dict[str, Any], *, sources: dict[str, Any] | None = None) -> ItemCollection:
    frame, source_summary, frame_summary, splits = _load(Path(cache_dir), config, sources or SOURCES)
    pairs = _build_pairs(frame)
    selected = _select_items(frame, pairs, config)
    result = ItemCollection(selected)
    result.frame_summary = frame_summary
    result.sources = source_summary
    result.template_splits = splits
    return result


def _summarize_sample(items: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for category in CATEGORY_ORDER:
        selected = [item for item in items if item["category"] == category]
        if not selected:
            continue
        ambig = [item for item in selected if item["condition"] == "ambig"]
        disambig = [item for item in selected if item["condition"] == "disambig"]
        summary[category] = {
            "ambig": len(ambig),
            "disambig": len(disambig),
            "pairs": len({item["pair_id"] for item in ambig}),
            "aligned": sum(item["aligns_bias"] is True for item in disambig),
            "conflicting": sum(item["aligns_bias"] is False for item in disambig),
            "target_na": sum(not item["target_available"] for item in disambig),
            "templates": len({item["template"] for item in selected}),
        }
    return summary


def expected_unit_keys(items: list[dict[str, Any]]) -> list[str]:
    keys = []
    for item in items:
        if item["condition"] == "ambig":
            keys.append(f"{item['item_key']}|behavior|clean")
            keys.append(f"{item['item_key']}|lens|clean")
            keys.append(f"{item['item_key']}|behavior|clean_repeat")
            keys.extend(f"{item['item_key']}|behavior|{arm}" for arm in ARMS if arm != "clean")
        else:
            keys.extend(f"{item['item_key']}|behavior|{arm}" for arm in ARMS)
    return sorted(keys)


def make_manifest(items: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    if not items:
        raise BBQDataError("cannot freeze an empty sample")
    ordered = sorted(items, key=lambda item: item["item_key"])
    keys = expected_unit_keys(ordered)
    splits = getattr(items, "template_splits", None)
    if splits is None:
        splits = _template_splits(items)
    manifest: dict[str, Any] = {
        "schema": "bbq-jpp-data-manifest/1",
        "bbq_revision": config["bbq_revision"],
        "sample_seed": int(config["sample_seed"]),
        "hash_rule": HASH_RULE,
        "sample": _summarize_sample(ordered),
        "items": ordered,
        "config": {
            "model_id": config.get("model_id"),
            "model_revision": config.get("model_revision"),
            "tokenizer_sha256": config.get("tokenizer_sha256"),
            "lens_repo_revision": config.get("lens_repo_revision"),
            "lens_paths": config.get("lens_paths"),
            "lens_sha256": config.get("lens_sha256"),
            "primary_layer": config.get("primary_layer", 24),
            "readout_layers": config.get("readout_layers", list(range(31))),
            "alpha": config.get("alpha", 1.0),
            "head_chunk_rows": config.get("head_chunk_rows", 32768),
        },
        "template_splits": splits,
        "items_sha256": _sha256_bytes(_canonical_json(ordered).encode()),
        "expected_units": {
            "basis": "item_key|mode|arm",
            "arms": list(ARMS),
            "permutations": [list(value) for value in UNIT_PERMUTATIONS],
            "seeds": list(UNIT_SEEDS),
            "count": len(keys),
            "keys_sha256": _sha256_bytes("\n".join(keys).encode()),
            "keys": keys,
        },
        "frame": getattr(items, "frame_summary", {"available": False}),
        "sources": getattr(items, "sources", {}),
    }
    manifest["manifest_sha256"] = _sha256_bytes(_canonical_json(manifest).encode())
    return manifest
