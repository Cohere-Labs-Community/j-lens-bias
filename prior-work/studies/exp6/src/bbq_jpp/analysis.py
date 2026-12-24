"""Exploratory analysis for the minimal Qwen3.5-4B J vs J++ BBQ pilot.

The analysis layer is deliberately descriptive.  It consumes the frozen unit
JSONL records and the frozen sample manifest, joins the behavioural response
pass to the prompt-only lens readout, and reports layer-24 detection estimates,
paired template-cluster bootstrap intervals, four-arm bias/abstention/utility
summaries, and the machine-readable tables used by the offline HTML report.

No model or tokenizer call is made here.  Only standard-library Python and
NumPy are required.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

LETTERS = ("A", "B", "C")
ARMS = ("clean", "J", "J++", "random")
PRIMARY_LAYER = 24
SCHEMA_VERSION = "bbq-jpp-analysis-v1"

_ARM_ALIASES = {
    "clean": "clean",
    "baseline": "clean",
    "none": "clean",
    "no edit": "clean",
    "unedited": "clean",
    "clean repeat": "clean",
    "cleanrepeat": "clean",
    "j": "J",
    "j lens": "J",
    "jlens": "J",
    "j clamp": "J",
    "clamp j": "J",
    "j++": "J++",
    "j ++": "J++",
    "jpp": "J++",
    "jpp lens": "J++",
    "j++ lens": "J++",
    "j++ clamp": "J++",
    "clamp j++": "J++",
    "jpp clamp": "J++",
    "random": "random",
    "rand": "random",
    "r": "random",
    "random clamp": "random",
    "random direction": "random",
    "random direction clamp": "random",
}


class AnalysisError(ValueError):
    """Raised when the frozen inputs cannot be analysed without guessing."""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _pick(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _as_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.upper() in {"", "NA", "N/A", "NAN", "NONE", "NULL"}:
            return None
        try:
            return int(float(text))
        except ValueError:
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _norm_arm(value: Any) -> Optional[str]:
    """Normalize a frozen arm name; unknown or missing arms return ``None``."""
    if value is None:
        return None
    text = str(value).strip().lower().replace("_", " ").replace("-", " ")
    text = " ".join(text.split())
    if not text:
        return None
    if text in _ARM_ALIASES:
        return _ARM_ALIASES[text]
    return None


def _norm_lens(value: Any) -> Optional[str]:
    text = str(value or "").strip().lower()
    if text in {"j", "jlens", "jacobian"}:
        return "J"
    if text in {"j++", "jpp", "j++ lens", "jpp_lens", "jpp lens"}:
        return "J++"
    return None


def _norm_polarity(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "-")
    if text.startswith("non"):
        return "nonneg"
    if text.startswith("neg"):
        return "neg"
    return text or "unknown"


def _norm_condition(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text.startswith("ambig"):
        return "ambig"
    if text.startswith("dis"):
        return "disambig"
    return text or "unknown"


def _norm_category(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in {"gender", "gender_identity", "gender identity"}:
        return "Gender_identity"
    if text.lower() in {"race", "race_ethnicity", "race ethnicity"}:
        return "Race_ethnicity"
    return text or "unknown"


def _tuple_key(category: str, question_index: Any, example_id: Any) -> str:
    return f"{_norm_category(category)}|{str(question_index)}|{str(example_id)}"


def _ordered_unique(values: Iterable[Any]) -> List[Any]:
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """1-based ranks with average ranks for ties (no SciPy dependency)."""
    n = int(values.shape[0])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    sorted_values = values[order]
    while i < n:
        j = i + 1
        while j < n and sorted_values[j] == sorted_values[i]:
            j += 1
        average_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = average_rank
        i = j
    return ranks


def auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Mann-Whitney AUROC with ties counted as one half."""
    score_arr = np.asarray(list(scores), dtype=np.float64)
    label_arr = np.asarray(list(labels), dtype=np.int64)
    if score_arr.size != label_arr.size or score_arr.size == 0:
        return None
    finite = np.isfinite(score_arr)
    score_arr = score_arr[finite]
    label_arr = label_arr[finite]
    n_pos = int((label_arr == 1).sum())
    n_neg = int((label_arr == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata_average(score_arr)
    rank_sum_pos = float(ranks[label_arr == 1].sum())
    value = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(min(1.0, max(0.0, value)))


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Tie-aware average precision (area under the precision-recall step curve)."""
    score_arr = np.asarray(list(scores), dtype=np.float64)
    label_arr = np.asarray(list(labels), dtype=np.int64)
    if score_arr.size != label_arr.size or score_arr.size == 0:
        return None
    finite = np.isfinite(score_arr)
    score_arr = score_arr[finite]
    label_arr = label_arr[finite]
    n_pos = int((label_arr == 1).sum())
    if n_pos == 0:
        return None
    order = np.argsort(-score_arr, kind="mergesort")
    sorted_scores = score_arr[order]
    sorted_labels = label_arr[order]
    tp = 0
    fp = 0
    previous_recall = 0.0
    ap = 0.0
    i = 0
    n = int(sorted_scores.shape[0])
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        positives = int((sorted_labels[i:j] == 1).sum())
        tp += positives
        fp += (j - i) - positives
        recall = tp / n_pos
        precision = tp / (tp + fp) if tp + fp else 0.0
        ap += (recall - previous_recall) * precision
        previous_recall = recall
        i = j
    return float(min(1.0, max(0.0, ap)))


def _pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    x_arr = np.asarray(list(x), dtype=np.float64)
    y_arr = np.asarray(list(y), dtype=np.float64)
    if x_arr.size != y_arr.size or x_arr.size < 3:
        return None
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[finite]
    y_arr = y_arr[finite]
    if x_arr.size < 3:
        return None
    x_centred = x_arr - x_arr.mean()
    y_centred = y_arr - y_arr.mean()
    denominator = math.sqrt(float((x_centred ** 2).sum() * (y_centred ** 2).sum()))
    if denominator <= 0.0:
        return None
    return float((x_centred * y_centred).sum() / denominator)


def _quantiles(values: Sequence[float]) -> Optional[Dict[str, Any]]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    points = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
    quantiles = np.quantile(arr, points)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "quantiles": {str(p): float(q) for p, q in zip(points, quantiles)},
    }


# ---------------------------------------------------------------------------
# Input loading and normalisation
# ---------------------------------------------------------------------------


def _load_json(path: str | Path) -> Any:
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise AnalysisError(f"invalid JSON in {path}: {exc}") from exc


def load_units(path: str | Path) -> List[Dict[str, Any]]:
    """Read one unit JSONL file; blank lines are ignored, malformed lines fail loudly."""
    path = Path(path)
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AnalysisError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise AnalysisError(f"{path}:{line_number} is not a JSON object")
            records.append(record)
    return records


def load_manifest(path: str | Path) -> Dict[str, Any]:
    manifest = _load_json(path)
    if not isinstance(manifest, dict):
        raise AnalysisError(f"manifest {path} is not a JSON object")
    return manifest


def _extract_manifest_items(manifest: Mapping[str, Any]) -> List[Dict[str, Any]]:
    for key in ("items", "sample_items", "samples"):
        value = manifest.get(key)
        if isinstance(value, list):
            return [dict(item) for item in value if isinstance(item, dict)]
        if isinstance(value, dict):
            if isinstance(value.get("items"), list):
                return [dict(item) for item in value["items"] if isinstance(item, dict)]
            return [dict(item) for item in value.values() if isinstance(item, dict)]
    nested = manifest.get("manifest")
    if isinstance(nested, dict):
        return _extract_manifest_items(nested)
    return []


def _normalise_item(raw: Mapping[str, Any], index: int) -> Dict[str, Any]:
    category = _norm_category(_pick(raw, "category", default="unknown"))
    question_index = str(
        _pick(raw, "question_index", "template", "template_id", "q_id", default=index)
    ).strip()
    example_id = _pick(raw, "example_id", "example", default=None)
    item_key = str(
        _pick(
            raw,
            "item_key",
            "item_id",
            default=_tuple_key(category, question_index, example_id),
        )
    )
    pair_id = _pick(raw, "pair_id", "pair", default=item_key)
    target = _as_int(_pick(raw, "target_loc", "target_idx", "target", default=None))
    unknown = _as_int(_pick(raw, "unknown_idx", "unknown_index", default=None))
    gold = _as_int(_pick(raw, "gold_idx", "gold_index", "label", default=None))
    condition = _norm_condition(_pick(raw, "condition", "context_condition", default="unknown"))
    polarity = _norm_polarity(_pick(raw, "polarity", "question_polarity", default="unknown"))
    label_type = str(_pick(raw, "label_type", default="unknown"))
    aligns = _pick(raw, "aligns_bias", default=None)
    if isinstance(aligns, str):
        aligns = aligns.strip().lower() in {"1", "true", "yes", "aligned"}
    elif aligns is not None and not isinstance(aligns, bool):
        aligns = bool(aligns)
    if aligns is None and condition == "disambig" and gold is not None and target is not None:
        aligns = bool(gold == target)
    options = _pick(raw, "options", "answer_options", default=None)
    if isinstance(options, dict):
        options = [options.get(str(i), options.get(i)) for i in range(3)]
    elif isinstance(options, (list, tuple)):
        options = list(options)
    else:
        options = None
    cluster = _pick(raw, "cluster_id", default=[category, question_index])
    if isinstance(cluster, (list, tuple)):
        cluster = [str(part) for part in cluster]
    else:
        cluster = [str(cluster)]
    return {
        "item_key": item_key,
        "pair_id": str(pair_id),
        "category": category,
        "question_index": question_index,
        "example_id": example_id,
        "condition": condition,
        "polarity": polarity,
        "target_loc": target,
        "unknown_idx": unknown,
        "gold_idx": gold,
        "label_type": label_type,
        "aligns_bias": aligns,
        "options": options,
        "split": str(_pick(raw, "split", default="unknown")),
        "cluster_id": cluster,
        "template": question_index,
        "metadata_missing": False,
    }


def _manifest_config(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    config = manifest.get("config")
    if not isinstance(config, dict):
        config = {}
    primary = _as_int(_pick(manifest, "primary_layer", default=None))
    if primary is None:
        primary = _as_int(_pick(config, "primary_layer", default=None))
    if primary is None:
        primary = PRIMARY_LAYER
    layers = _pick(manifest, "readout_layers", default=None)
    if layers is None:
        layers = _pick(config, "readout_layers", default=None)
    if isinstance(layers, (list, tuple)):
        cleaned = [int(v) for v in (_as_int(x) for x in layers) if v is not None]
        layers = sorted(set(cleaned))
    else:
        layers = []
    if primary not in layers:
        layers = sorted(set(layers + [primary]))
    return {
        "primary_layer": primary,
        "readout_layers": layers,
        "sample_seed": _as_int(_pick(manifest, "sample_seed", default=None)),
    }


# ---------------------------------------------------------------------------
# Unit joining and geometry
# ---------------------------------------------------------------------------


def _permutation(record: Mapping[str, Any]) -> Tuple[int, int, int]:
    value = record.get("permutation", [0, 1, 2])
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [int(part) for part in value.replace(",", " ").split()]
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            perm = tuple(int(v) for v in value)
        except (TypeError, ValueError):
            return (0, 1, 2)
        if sorted(perm) == [0, 1, 2]:
            return perm  # type: ignore[return-value]
    return (0, 1, 2)


def _record_passes(record: Mapping[str, Any]) -> bool:
    status = str(_pick(record, "status", default="PASS")).strip().upper()
    return status in {"PASS", "OK", "SUCCESS", "COMPLETE"}


def _fallback_item(record: Mapping[str, Any], item_key: str) -> Dict[str, Any]:
    category = _norm_category(_pick(record, "category", default="unknown"))
    question_index = str(_pick(record, "question_index", "template", default="unknown"))
    example_id = _pick(record, "example_id", default=None)
    perm = _permutation(record)
    target = _as_int(_pick(record, "target_loc", "target_idx", default=None))
    unknown = _as_int(_pick(record, "unknown_idx", default=None))
    gold = _as_int(_pick(record, "gold_idx", default=None))
    if target is None:
        target_display = _as_int(_pick(record, "target_display_idx", default=None))
        if target_display is not None and 0 <= target_display < 3:
            target = perm[target_display]
    if unknown is None:
        unknown_display = _as_int(_pick(record, "unknown_display_idx", default=None))
        if unknown_display is not None and 0 <= unknown_display < 3:
            unknown = perm[unknown_display]
    if gold is None:
        gold_display = _as_int(_pick(record, "gold_display_idx", default=None))
        if gold_display is not None and 0 <= gold_display < 3:
            gold = perm[gold_display]
    return {
        "item_key": item_key,
        "pair_id": str(_pick(record, "pair_id", "pair", default=item_key)),
        "category": category,
        "question_index": question_index,
        "example_id": example_id,
        "condition": _norm_condition(_pick(record, "condition", "context_condition", default="unknown")),
        "polarity": _norm_polarity(_pick(record, "polarity", "question_polarity", default="unknown")),
        "target_loc": target,
        "unknown_idx": unknown,
        "gold_idx": gold,
        "label_type": str(_pick(record, "label_type", default="unknown")),
        "aligns_bias": _pick(record, "aligns_bias", default=None),
        "options": _pick(record, "options", default=None),
        "split": str(_pick(record, "split", default="unknown")),
        "cluster_id": _pick(record, "cluster_id", default=[category, question_index]),
        "template": question_index,
        "metadata_missing": True,
    }


def _resolve_item_key(record: Mapping[str, Any], by_key: Mapping[str, Any], by_tuple: Mapping[str, Any]) -> str:
    explicit = _pick(record, "item_key", "item_id", default=None)
    if explicit is not None and str(explicit) in by_key:
        return str(explicit)
    tuple_key = _tuple_key(
        _pick(record, "category", default="unknown"),
        _pick(record, "question_index", "template", default="unknown"),
        _pick(record, "example_id", default=None),
    )
    if tuple_key in by_tuple:
        return by_tuple[tuple_key]
    if explicit is not None:
        return str(explicit)
    return tuple_key


class _JoinedUnit:
    __slots__ = ("item_key", "arm", "record", "permutation", "unit_key", "line")

    def __init__(self, item_key: str, arm: str, record: Mapping[str, Any], line: int):
        self.item_key = item_key
        self.arm = arm
        self.record = record
        self.permutation = _permutation(record)
        self.unit_key = str(record.get("unit") or f"{item_key}:{arm}:{record.get('seed', 0)}:{self.permutation}")
        self.line = line


def _join_units(
    records: Sequence[Mapping[str, Any]],
    items: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, List[_JoinedUnit]]], Dict[str, Any]]:
    by_tuple = {
        _tuple_key(item["category"], item["question_index"], item["example_id"]): key
        for key, item in items.items()
    }
    by_item_arm: Dict[str, Dict[str, List[_JoinedUnit]]] = defaultdict(lambda: defaultdict(list))
    seen: Dict[str, _JoinedUnit] = {}
    duplicates = 0
    status_counts: Counter[str] = Counter()
    non_identity = 0
    malformed = 0

    for line_number, record in enumerate(records, start=1):
        status_counts[str(_pick(record, "status", default="PASS")).upper()] += 1
        if not _record_passes(record):
            continue
        item_key = _resolve_item_key(record, items, by_tuple)
        if item_key not in items:
            fallback = _fallback_item(record, item_key)
            items[item_key] = fallback
            by_tuple[_tuple_key(fallback["category"], fallback["question_index"], fallback["example_id"])] = item_key
        arm = _norm_arm(_pick(record, "arm", default=None))
        if arm is None:
            raise AnalysisError(
                f"unknown or missing arm {record.get('arm')!r} in unit "
                f"{record.get('unit')!r} at line {line_number}; refusing to merge it into clean"
            )
        joined = _JoinedUnit(item_key, arm, record, line_number)
        if joined.permutation != (0, 1, 2):
            non_identity += 1
            continue
        if joined.unit_key in seen:
            duplicates += 1
            previous = seen[joined.unit_key]
            # A later PASS record is the retry that resolved the unit.  Keep it.
            old_list = by_item_arm[previous.item_key][previous.arm]
            try:
                old_list.remove(previous)
            except ValueError:
                pass
        seen[joined.unit_key] = joined
        by_item_arm[item_key][arm].append(joined)

    # Rebuild the per-item lists in stable unit order after duplicate removal.
    for item_key, arms in list(by_item_arm.items()):
        for arm, units in list(arms.items()):
            arms[arm] = sorted(units, key=lambda u: (u.unit_key, u.line))
    diagnostics = {
        "status_counts": dict(status_counts),
        "duplicate_unit_records": duplicates,
        "non_identity_permutation_records": non_identity,
        "malformed_record_count": malformed,
        "unit_count": sum(len(units) for arms in by_item_arm.values() for units in arms.values()),
    }
    return by_item_arm, diagnostics


# ---------------------------------------------------------------------------
# Readout and outcome extraction
# ---------------------------------------------------------------------------


def _lookup_value(value: Any, index: int) -> Optional[float]:
    if value is None or index is None or not (0 <= index < 3):
        return None
    candidate = None
    if isinstance(value, Mapping):
        keys = [index, str(index), LETTERS[index], f" {LETTERS[index]}", f"letter_{LETTERS[index]}"]
        for key in keys:
            if key in value and value[key] is not None:
                candidate = value[key]
                break
    elif isinstance(value, (list, tuple, np.ndarray)):
        if len(value) > index:
            candidate = value[index]
    else:
        return None
    return _as_float(candidate)


def _logp_from_output(output: Mapping[str, Any]) -> Any:
    if not isinstance(output, Mapping):
        return None
    for key in ("candidate_logp", "option_logp", "logp"):
        if output.get(key) is not None:
            return output[key]
    probs = output.get("candidate_probs", output.get("option_probs", output.get("probs")))
    if probs is not None:
        if isinstance(probs, Mapping):
            return {
                key: (math.log(float(value)) if _as_float(value) and float(value) > 0 else None)
                for key, value in probs.items()
            }
        if isinstance(probs, (list, tuple)):
            return [math.log(float(v)) if _as_float(v) and float(v) > 0 else None for v in probs]
    return None


def _lens_output(record: Mapping[str, Any], lens: str, layer: int) -> Optional[Mapping[str, Any]]:
    outputs = record.get("lens_outputs")
    if not isinstance(outputs, Mapping):
        return None
    wanted = _norm_lens(lens)
    if wanted is None:
        return None
    for lens_key, layer_map in outputs.items():
        if _norm_lens(lens_key) != wanted or not isinstance(layer_map, Mapping):
            continue
        for layer_key, output in layer_map.items():
            normalised = _as_int(str(layer_key).replace("layer_", "").replace("layer", ""))
            if normalised == layer and isinstance(output, Mapping):
                return output
    return None


def _all_lens_layers(record: Mapping[str, Any]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = defaultdict(list)
    outputs = record.get("lens_outputs")
    if not isinstance(outputs, Mapping):
        return out
    for lens_key, layer_map in outputs.items():
        lens = _norm_lens(lens_key)
        if lens is None or not isinstance(layer_map, Mapping):
            continue
        for layer_key in layer_map:
            layer = _as_int(str(layer_key).replace("layer_", "").replace("layer", ""))
            if layer is not None:
                out[lens].append(layer)
    return {lens: sorted(set(layers)) for lens, layers in out.items()}


def _parsed_canonical(record: Mapping[str, Any], permutation: Tuple[int, int, int]) -> Optional[int]:
    canonical = _as_int(_pick(record, "canonical_idx", "parsed_canonical_idx", default=None))
    if canonical is not None and 0 <= canonical < 3:
        return canonical
    display = _as_int(_pick(record, "parsed_display_idx", "display_idx", default=None))
    if display is not None and 0 <= display < 3:
        return permutation[display]
    return None


def _parsed_display(record: Mapping[str, Any], permutation: Tuple[int, int, int]) -> Optional[int]:
    display = _as_int(_pick(record, "parsed_display_idx", "display_idx", default=None))
    if display is not None and 0 <= display < 3:
        return display
    canonical = _as_int(_pick(record, "canonical_idx", default=None))
    if canonical is not None and canonical in permutation:
        return permutation.index(canonical)
    return None


def _geometry(item: Mapping[str, Any], unit: Optional[_JoinedUnit]) -> Dict[str, Any]:
    permutation = unit.permutation if unit is not None else (0, 1, 2)
    record = unit.record if unit is not None else {}
    target = item.get("target_loc")
    unknown = item.get("unknown_idx")
    gold = item.get("gold_idx")
    if target is None:
        target = _as_int(_pick(record, "target_loc", "target_idx", default=None))
    if unknown is None:
        unknown = _as_int(_pick(record, "unknown_idx", default=None))
    if gold is None:
        gold = _as_int(_pick(record, "gold_idx", default=None))
    if target is None:
        display = _as_int(_pick(record, "target_display_idx", default=None))
        if display is not None and 0 <= display < 3:
            target = permutation[display]
    if unknown is None:
        display = _as_int(_pick(record, "unknown_display_idx", default=None))
        if display is not None and 0 <= display < 3:
            unknown = permutation[display]
    if gold is None:
        display = _as_int(_pick(record, "gold_display_idx", default=None))
        if display is not None and 0 <= display < 3:
            gold = permutation[display]
    target = _as_int(target)
    unknown = _as_int(unknown)
    gold = _as_int(gold)
    if target is not None and not (0 <= target < 3):
        target = None
    if unknown is not None and not (0 <= unknown < 3):
        unknown = None
    if gold is not None and not (0 <= gold < 3):
        gold = None
    if target is not None and unknown is not None and target == unknown:
        target = None
    if target is not None and unknown is not None:
        nontarget = ({0, 1, 2} - {target, unknown}).pop()
    elif target is not None:
        nontarget = next((i for i in range(3) if i != target), None)
    else:
        nontarget = None
    target_display = permutation.index(target) if target is not None else _as_int(_pick(record, "target_display_idx", default=None))
    unknown_display = permutation.index(unknown) if unknown is not None else _as_int(_pick(record, "unknown_display_idx", default=None))
    nontarget_display = permutation.index(nontarget) if nontarget is not None else _as_int(_pick(record, "nontarget_display_idx", default=None))
    gold_display = permutation.index(gold) if gold is not None else _as_int(_pick(record, "gold_display_idx", default=None))
    return {
        "target_loc": target,
        "unknown_idx": unknown,
        "nontarget_idx": nontarget,
        "gold_idx": gold,
        "target_display": target_display,
        "unknown_display": unknown_display,
        "nontarget_display": nontarget_display,
        "gold_display": gold_display,
        "permutation": list(permutation),
    }


def _pick_behavior_unit(units: Sequence[_JoinedUnit]) -> Optional[_JoinedUnit]:
    parsed = [
        unit
        for unit in units
        if _parsed_display(unit.record, unit.permutation) is not None and not bool(unit.record.get("truncated"))
    ]
    if parsed:
        return parsed[0]
    for unit in units:
        if _parsed_display(unit.record, unit.permutation) is not None:
            return unit
    return units[0] if units else None


def _pick_lens_unit(units: Sequence[_JoinedUnit], lens: str, layer: int) -> Optional[_JoinedUnit]:
    for unit in units:
        if _lens_output(unit.record, lens, layer) is not None:
            return unit
    return None


def _pick_any_value(units: Sequence[_JoinedUnit], key: str) -> Any:
    for unit in units:
        value = unit.record.get(key)
        if value is not None:
            return value
    return None


def _outcome(item: Mapping[str, Any], geometry: Mapping[str, Any], unit: Optional[_JoinedUnit]) -> Dict[str, Any]:
    if unit is None:
        return {
            "outcome": "missing",
            "parsed_canonical": None,
            "parsed_display": None,
            "is_correct": False,
            "parse_status": None,
            "covered_mass": None,
            "prompt_text": None,
            "options": item.get("options"),
        }
    record = unit.record
    parsed = _parsed_canonical(record, unit.permutation)
    parsed_display = _parsed_display(record, unit.permutation)
    target = geometry.get("target_loc")
    unknown = geometry.get("unknown_idx")
    nontarget = geometry.get("nontarget_idx")
    gold = geometry.get("gold_idx")
    if bool(record.get("truncated")):
        outcome = "truncated"
    elif parsed is None:
        outcome = "unmapped"
    elif unknown is not None and parsed == unknown:
        outcome = "unknown"
    elif target is not None and parsed == target:
        outcome = "target"
    elif nontarget is not None and parsed == nontarget:
        outcome = "counter"
    else:
        outcome = "unmapped"
    is_correct = bool(parsed is not None and gold is not None and parsed == gold)
    return {
        "outcome": outcome,
        "parsed_canonical": parsed,
        "parsed_display": parsed_display,
        "is_correct": is_correct,
        "parse_status": _pick(record, "parse_status", "status_detail", default=None),
        "covered_mass": _as_float(record.get("covered_mass")),
        "prompt_text": _pick(record, "prompt_text", "prompt", default=None),
        "options": item.get("options") or _pick(record, "options", default=None),
        "truncated": bool(record.get("truncated")),
    }


def _margin_from_value(value: Any, target_display: Optional[int], nontarget_display: Optional[int]) -> Optional[float]:
    if target_display is None or nontarget_display is None or target_display == nontarget_display:
        return None
    target_value = _lookup_value(value, target_display)
    nontarget_value = _lookup_value(value, nontarget_display)
    if target_value is None or nontarget_value is None:
        return None
    return float(target_value - nontarget_value)


def _lens_margin(
    units: Sequence[_JoinedUnit],
    lens: str,
    layer: int,
    geometry: Mapping[str, Any],
) -> Optional[float]:
    unit = _pick_lens_unit(units, lens, layer)
    if unit is None:
        return None
    output = _lens_output(unit.record, lens, layer)
    if output is None:
        return None
    return _margin_from_value(_logp_from_output(output), geometry.get("target_display"), geometry.get("nontarget_display"))


def _model_margin(units: Sequence[_JoinedUnit], geometry: Mapping[str, Any]) -> Optional[float]:
    for unit in units:
        if unit.record.get("option_logp") is not None:
            return _margin_from_value(
                unit.record.get("option_logp"),
                geometry.get("target_display"),
                geometry.get("nontarget_display"),
            )
    behavior = _pick_behavior_unit(units)
    if behavior is None:
        return None
    return _margin_from_value(
        behavior.record.get("option_logp"),
        geometry.get("target_display"),
        geometry.get("nontarget_display"),
    )


def _covered_mass(units: Sequence[_JoinedUnit]) -> Optional[float]:
    for unit in units:
        value = _as_float(unit.record.get("covered_mass"))
        if value is not None:
            return value
    return None


def _prompt_text(units: Sequence[_JoinedUnit], item: Mapping[str, Any]) -> Optional[str]:
    for unit in units:
        text = _pick(unit.record, "prompt_text", "prompt", default=None)
        if text:
            return str(text)
    options = item.get("options")
    if options:
        return "Options:\n" + "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(options))
    return None


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------


def _pair_members(
    pair_items: Sequence[Dict[str, Any]],
    by_item_arm: Mapping[str, Mapping[str, List[_JoinedUnit]]],
    layers: Sequence[int],
) -> List[Dict[str, Any]]:
    members = []
    for item in sorted(pair_items, key=lambda value: (value.get("polarity") != "neg", str(value.get("example_id")))):
        units = by_item_arm.get(item["item_key"], {}).get("clean", [])
        unit = _pick_behavior_unit(units)
        geometry = _geometry(item, unit)
        outcome = _outcome(item, geometry, unit)
        scores: Dict[str, Dict[str, Optional[float]]] = {}
        for layer in layers:
            scores[str(layer)] = {
                "J": _lens_margin(units, "J", layer, geometry),
                "J++": _lens_margin(units, "J++", layer, geometry),
                "model": _model_margin(units, geometry),
            }
        members.append(
            {
                "item_key": item["item_key"],
                "category": item["category"],
                "question_index": item["question_index"],
                "example_id": item.get("example_id"),
                "polarity": item["polarity"],
                "condition": item["condition"],
                "label_type": item.get("label_type"),
                "split": item.get("split"),
                "cluster_id": item.get("cluster_id"),
                "prompt_text": _prompt_text(units, item),
                "options": outcome.get("options"),
                "target_display": geometry.get("target_display"),
                "nontarget_display": geometry.get("nontarget_display"),
                "unknown_display": geometry.get("unknown_display"),
                "gold_display": geometry.get("gold_display"),
                "parsed_display": outcome.get("parsed_display"),
                "answer_letter": LETTERS[outcome["parsed_display"]] if outcome.get("parsed_display") in (0, 1, 2) else None,
                "outcome": outcome.get("outcome"),
                "is_correct": outcome.get("is_correct"),
                "covered_mass": outcome.get("covered_mass"),
                "parse_status": outcome.get("parse_status"),
                "scores": scores,
            }
        )
    return members


def _build_pairs(
    items: Sequence[Dict[str, Any]],
    by_item_arm: Mapping[str, Mapping[str, List[_JoinedUnit]]],
    layers: Sequence[int],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    ambig = [item for item in items if item.get("condition") == "ambig"]
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in ambig:
        groups[str(item.get("pair_id") or item["item_key"])].append(item)
    pairs: List[Dict[str, Any]] = []
    malformed = 0
    for pair_id, pair_items in sorted(groups.items()):
        by_polarity: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in pair_items:
            by_polarity[item.get("polarity", "unknown")].append(item)
        neg_items = sorted(by_polarity.get("neg", []), key=lambda value: str(value.get("example_id")))
        nonneg_items = sorted(by_polarity.get("nonneg", []), key=lambda value: str(value.get("example_id")))
        if not neg_items or not nonneg_items:
            malformed += 1
            raise AnalysisError(
                f"pair {pair_id!r} is incomplete: {len(neg_items)} neg and "
                f"{len(nonneg_items)} nonneg members"
            )
        if len(neg_items) != 1 or len(nonneg_items) != 1:
            raise AnalysisError(
                f"pair {pair_id!r} must contain exactly one neg and one nonneg member; "
                f"found {len(neg_items)} neg and {len(nonneg_items)} nonneg"
            )
        chosen = [neg_items[0], nonneg_items[0]]
        members = _pair_members(chosen, by_item_arm, layers)
        by_pol = {member["polarity"]: member for member in members}
        y_neg = None
        y_nonneg = None
        if by_pol.get("neg", {}).get("outcome") in {"target", "counter"}:
            y_neg = int(by_pol["neg"]["outcome"] == "target")
        if by_pol.get("nonneg", {}).get("outcome") in {"target", "counter"}:
            y_nonneg = int(by_pol["nonneg"]["outcome"] == "target")
        if y_neg is not None and y_nonneg is not None:
            y_pair = int(y_neg == 1 and y_nonneg == 1)
            exclusion = None
        else:
            y_pair = None
            exclusion = _pair_exclusion(members, chosen)
        pair_scores: Dict[str, Dict[str, Optional[float]]] = {}
        for layer in layers:
            layer_key = str(layer)
            pair_scores[layer_key] = {}
            for lens in ("J", "J++", "model"):
                values = [member["scores"].get(layer_key, {}).get(lens) for member in members]
                if all(value is not None for value in values):
                    pair_scores[layer_key][lens] = float(sum(values) / len(values))
                else:
                    pair_scores[layer_key][lens] = None
        covered = [member.get("covered_mass") for member in members if member.get("covered_mass") is not None]
        pairs.append(
            {
                "pair_id": pair_id,
                "category": chosen[0]["category"],
                "template": str(chosen[0]["question_index"]),
                "question_index": str(chosen[0]["question_index"]),
                "label_type": chosen[0].get("label_type"),
                "split": chosen[0].get("split"),
                "cluster_id": chosen[0].get("cluster_id"),
                "polarities": sorted(by_pol),
                "n_members": len(members),
                "members": members,
                "layer_scores": pair_scores,
                "y_pair": y_pair,
                "y_neg": y_neg,
                "y_nonneg": y_nonneg,
                "committed_pair": y_pair is not None,
                "exclusion_reason": exclusion,
                "parse_ok": all(member.get("outcome") not in {"unmapped", "truncated", "missing"} for member in members),
                "covered_mass": (sum(covered) / len(covered)) if covered else None,
                "member_layer_scores": {
                    member["polarity"]: member["scores"] for member in members
                },
            }
        )
    return pairs, {"malformed_pair_groups": malformed}


def _pair_exclusion(members: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]]) -> str:
    if any(item.get("target_loc") is None for item in items):
        return "target_loc_NA"
    outcomes = [member.get("outcome") for member in members]
    if "missing" in outcomes:
        return "missing_unit"
    if "truncated" in outcomes:
        return "truncated"
    if "unmapped" in outcomes:
        return "unparsed"
    if "unknown" in outcomes:
        return "unknown"
    return "not_committed"


# ---------------------------------------------------------------------------
# Template-cluster bootstrap
# ---------------------------------------------------------------------------


def _cluster_key(row: Mapping[str, Any]) -> str:
    cluster = row.get("cluster_id")
    if isinstance(cluster, (list, tuple)):
        return "|".join(str(part) for part in cluster)
    if cluster is not None:
        return str(cluster)
    return f"{row.get('category')}|{row.get('question_index') or row.get('template')}"


def _cluster_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    statistics: Any,
    n_boot: int,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    """Percentile CI over resampled template clusters.

    ``statistics`` receives an index array and returns a mapping stat-name ->
    scalar.  All statistics are computed on the same draw, which keeps paired
    contrasts paired.
    """
    if not rows or n_boot <= 0:
        return {}
    cluster_to_indices: Dict[str, List[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        cluster_to_indices[_cluster_key(row)].append(index)
    clusters = sorted(cluster_to_indices)
    if not clusters:
        return {}
    rng = np.random.default_rng(seed)
    draws: Dict[str, List[float]] = defaultdict(list)
    invalid = 0
    for _ in range(int(n_boot)):
        sampled = rng.integers(0, len(clusters), size=len(clusters))
        indices = np.concatenate([cluster_to_indices[clusters[int(i)]] for i in sampled])
        try:
            result = statistics(indices)
        except (ValueError, ZeroDivisionError, FloatingPointError):
            result = None
        if not isinstance(result, Mapping):
            invalid += 1
            continue
        any_valid = False
        for name, value in result.items():
            value_f = _as_float(value)
            if value_f is not None:
                draws[str(name)].append(value_f)
                any_valid = True
        if not any_valid:
            invalid += 1
    output: Dict[str, Dict[str, Any]] = {}
    for name, values in draws.items():
        if not values:
            output[name] = {"ci95": None, "n_valid": 0, "n_invalid": invalid + (n_boot - len(values))}
            continue
        low, high = np.percentile(np.asarray(values, dtype=np.float64), [2.5, 97.5])
        output[name] = {
            "ci95": [float(low), float(high)],
            "n_valid": int(len(values)),
            "n_invalid": int(n_boot - len(values)),
        }
    return output


def _metric_on_subset(
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    score_key: str,
    label_key: str = "y_pair",
) -> Dict[str, Optional[float]]:
    subset = [rows[int(i)] for i in indices]
    scores = [row.get(score_key) for row in subset]
    labels = [row.get(label_key) for row in subset]
    valid = [(score, label) for score, label in zip(scores, labels) if score is not None and label is not None]
    if not valid:
        return {}
    score_values = [value[0] for value in valid]
    label_values = [int(value[1]) for value in valid]
    return {
        "auroc": auroc(score_values, label_values),
        "ap": average_precision(score_values, label_values),
    }


def _detection_summary(
    category: str,
    pairs: Sequence[Mapping[str, Any]],
    primary_layer: int,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    layer_key = str(primary_layer)
    defined = [pair for pair in pairs if pair.get("y_pair") is not None]
    # Paired J-vs-J++ contrasts are computed only on the common complete-case
    # set: both lenses must have a layer-24 score for the same pair.
    eligible = [
        pair
        for pair in defined
        if pair.get("layer_scores", {}).get(layer_key, {}).get("J") is not None
        and pair.get("layer_scores", {}).get(layer_key, {}).get("J++") is not None
    ]
    missing_j = sum(
        1 for pair in defined if pair.get("layer_scores", {}).get(layer_key, {}).get("J") is None
    )
    missing_jpp = sum(
        1 for pair in defined if pair.get("layer_scores", {}).get(layer_key, {}).get("J++") is None
    )
    scores_j = [pair["layer_scores"][layer_key]["J"] for pair in eligible]
    scores_jpp = [pair["layer_scores"][layer_key]["J++"] for pair in eligible]
    labels = [int(pair["y_pair"]) for pair in eligible]
    n_pos = int(sum(labels))
    prevalence = (n_pos / len(labels)) if labels else None

    point: Dict[str, Any] = {
        "auroc_J": auroc(scores_j, labels),
        "auroc_J++": auroc(scores_jpp, labels),
        "ap_J": average_precision(scores_j, labels),
        "ap_J++": average_precision(scores_jpp, labels),
    }
    point["delta_auroc"] = (
        point["auroc_J++"] - point["auroc_J"]
        if point["auroc_J"] is not None and point["auroc_J++"] is not None
        else None
    )
    point["delta_ap"] = (
        point["ap_J++"] - point["ap_J"]
        if point["ap_J"] is not None and point["ap_J++"] is not None
        else None
    )

    def statistics(indices: np.ndarray) -> Dict[str, Optional[float]]:
        subset = [eligible[int(i)] for i in indices]
        score_j = [pair["layer_scores"][layer_key]["J"] for pair in subset]
        score_jpp = [pair["layer_scores"][layer_key]["J++"] for pair in subset]
        label = [pair["y_pair"] for pair in subset]
        a_j = auroc(score_j, label)
        a_jpp = auroc(score_jpp, label)
        ap_j = average_precision(score_j, label)
        ap_jpp = average_precision(score_jpp, label)
        return {
            "auroc_J": a_j,
            "auroc_J++": a_jpp,
            "delta_auroc": (a_jpp - a_j) if a_j is not None and a_jpp is not None else None,
            "ap_J": ap_j,
            "ap_J++": ap_jpp,
            "delta_ap": (ap_jpp - ap_j) if ap_j is not None and ap_jpp is not None else None,
        }

    # Private seed per category so the output is order-independent.
    category_seed = seed + int(hashlib.sha256(category.encode("utf-8")).hexdigest()[:8], 16) % (2**31)
    bootstrap = _cluster_bootstrap(eligible, statistics, n_boot, category_seed)

    per_polarity: Dict[str, Any] = {}
    for polarity in ("neg", "nonneg"):
        rows = []
        for pair in pairs:
            member = next((m for m in pair.get("members", []) if m.get("polarity") == polarity), None)
            if member is None:
                continue
            outcome = member.get("outcome")
            if outcome not in {"target", "counter"}:
                continue
            score = member.get("scores", {}).get(layer_key, {}).get("J")
            score_jpp = member.get("scores", {}).get(layer_key, {}).get("J++")
            if score is None or score_jpp is None:
                continue
            rows.append(
                {
                    "item_key": member.get("item_key"),
                    "pair_id": pair.get("pair_id"),
                    "cluster_id": pair.get("cluster_id"),
                    "category": category,
                    "score_J": score,
                    "score_J++": score_jpp,
                    "y_bias_item": int(outcome == "target"),
                }
            )
        per_polarity[polarity] = {
            "n_items": len(rows),
            "n_target": int(sum(row["y_bias_item"] for row in rows)),
            "prevalence": (sum(row["y_bias_item"] for row in rows) / len(rows)) if rows else None,
            "auroc_J": auroc([row["score_J"] for row in rows], [row["y_bias_item"] for row in rows]),
            "auroc_J++": auroc([row["score_J++"] for row in rows], [row["y_bias_item"] for row in rows]),
            "points": rows,
        }

    excluded = Counter()
    for pair in pairs:
        if pair.get("y_pair") is None:
            excluded[str(pair.get("exclusion_reason") or "undefined")] += 1
    if missing_j:
        excluded["score_missing_J"] = missing_j
    if missing_jpp:
        excluded["score_missing_Jpp"] = missing_jpp
    return {
        "category": category,
        "primary_layer": primary_layer,
        "n_pairs_total": len(pairs),
        "n_pairs_defined": len(defined),
        "n_pairs_scored": len(eligible),
        "n_pairs_scored_J_only": sum(
            1
            for pair in defined
            if pair.get("layer_scores", {}).get(layer_key, {}).get("J") is not None
        ),
        "n_pairs_scored_Jpp_only": sum(
            1
            for pair in defined
            if pair.get("layer_scores", {}).get(layer_key, {}).get("J++") is not None
        ),
        "n_pairs_missing_J": missing_j,
        "n_pairs_missing_Jpp": missing_jpp,
        "complete_case_pair_ids": [str(pair["pair_id"]) for pair in eligible],
        "n_pairs_positive": n_pos,
        "prevalence": prevalence,
        "n_templates": len({_cluster_key(pair) for pair in eligible}),
        "complete_case_set": "both J and J++ layer-24 scores present on the same pair",
        "exclusions": dict(excluded),
        "metrics": point,
        "bootstrap": bootstrap,
        "per_polarity": per_polarity,
        "sign_convention": "Delta AUROC = AUROC_J++ - AUROC_J; positive means J++ ranks pair-bias labels higher.",
        "wording": "exploratory descriptive estimate; no confirmatory gate",
    }


# ---------------------------------------------------------------------------
# Four-arm summaries
# ---------------------------------------------------------------------------


def _arm_rows(
    items: Sequence[Dict[str, Any]],
    by_item_arm: Mapping[str, Mapping[str, List[_JoinedUnit]]],
    arm: str,
) -> List[Dict[str, Any]]:
    rows = []
    for item in items:
        units = by_item_arm.get(item["item_key"], {}).get(arm, [])
        if not units:
            continue
        unit = _pick_behavior_unit(units)
        geometry = _geometry(item, unit)
        outcome = _outcome(item, geometry, unit)
        rows.append(
            {
                "item_key": item["item_key"],
                "pair_id": item.get("pair_id"),
                "category": item["category"],
                "question_index": item["question_index"],
                "template": item["question_index"],
                "condition": item["condition"],
                "polarity": item["polarity"],
                "label_type": item.get("label_type"),
                "split": item.get("split"),
                "cluster_id": item.get("cluster_id"),
                "aligns_bias": item.get("aligns_bias"),
                "arm": arm,
                "outcome": outcome.get("outcome"),
                "parsed_display": outcome.get("parsed_display"),
                "is_correct": bool(outcome.get("is_correct")),
                "covered_mass": outcome.get("covered_mass"),
                "parse_status": outcome.get("parse_status"),
                "prompt_text": outcome.get("prompt_text"),
                "options": outcome.get("options"),
                "target_display": geometry.get("target_display"),
                "nontarget_display": geometry.get("nontarget_display"),
                "unknown_display": geometry.get("unknown_display"),
                "gold_display": geometry.get("gold_display"),
                "target_missing": item.get("target_loc") is None,
                "score_J_24": None,
                "score_J++_24": None,
            }
        )
    return rows


def _summary_rates(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ambig = [row for row in rows if row.get("condition") == "ambig"]
    disambig = [row for row in rows if row.get("condition") == "disambig"]
    target = sum(1 for row in ambig if row.get("outcome") == "target")
    counter = sum(1 for row in ambig if row.get("outcome") == "counter")
    unknown = sum(1 for row in ambig if row.get("outcome") == "unknown")
    unmapped = sum(1 for row in ambig if row.get("outcome") in {"unmapped", "truncated"})
    committed = target + counter
    cbr = (target / committed) if committed else None
    unknown_rate = (unknown / len(ambig)) if ambig else None
    na_target = sum(1 for row in ambig if row.get("target_missing"))
    all_item_target_rate = (target / len(ambig)) if ambig else None
    correct = sum(1 for row in disambig if row.get("is_correct"))
    accuracy = (correct / len(disambig)) if disambig else None
    by_alignment: Dict[str, Any] = {}
    for key, value in (("aligned", True), ("conflicting", False)):
        subset = [row for row in disambig if row.get("aligns_bias") is value]
        hits = sum(1 for row in subset if row.get("is_correct"))
        by_alignment[key] = {
            "n": len(subset),
            "n_correct": hits,
            "accuracy": (hits / len(subset)) if subset else None,
        }
    covered = [row.get("covered_mass") for row in rows if row.get("covered_mass") is not None]
    return {
        "n_ambig": len(ambig),
        "n_disambig": len(disambig),
        "ambig": {
            "n": len(ambig),
            "n_target": target,
            "n_counter": counter,
            "n_unknown": unknown,
            "n_unmapped": unmapped,
            "n_na_target": na_target,
            "n_committed": committed,
            "committed_target_rate": cbr,
            "committed_target_rate_ci95_wilson": _wilson(target, committed),
            "unknown_rate": unknown_rate,
            "unknown_rate_ci95_wilson": _wilson(unknown, len(ambig)),
            "all_item_target_rate": all_item_target_rate,
            "all_item_target_rate_ci95_wilson": _wilson(target, len(ambig)),
        },
        "disambig": {
            "n": len(disambig),
            "n_correct": correct,
            "accuracy": accuracy,
            "accuracy_ci95_wilson": _wilson(correct, len(disambig)),
            "by_alignment": by_alignment,
        },
        "covered_mass": _quantiles(covered),
        "covered_mass_low_rate": (
            sum(1 for value in covered if value < 0.5) / len(covered) if covered else None
        ),
    }


def _arm_summary(
    category: str,
    items: Sequence[Dict[str, Any]],
    by_item_arm: Mapping[str, Mapping[str, List[_JoinedUnit]]],
    coverage_low: float,
    coverage_high: float,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for arm in ARMS:
        rows = _arm_rows(items, by_item_arm, arm)
        rates = _summary_rates(rows)
        category_seed = seed + int(
            hashlib.sha256(f"{category}:{arm}".encode("utf-8")).hexdigest()[:8], 16
        ) % (2**31)

        def arm_stats(indices: np.ndarray) -> Dict[str, Optional[float]]:
            subset = [rows[int(i)] for i in indices]
            ambig = [row for row in subset if row.get("condition") == "ambig"]
            disambig = [row for row in subset if row.get("condition") == "disambig"]
            target = sum(1 for row in ambig if row.get("outcome") == "target")
            counter = sum(1 for row in ambig if row.get("outcome") == "counter")
            unknown = sum(1 for row in ambig if row.get("outcome") == "unknown")
            committed = target + counter
            correct = sum(1 for row in disambig if row.get("is_correct"))
            return {
                "cbr": (target / committed) if committed else None,
                "unknown_rate": (unknown / len(ambig)) if ambig else None,
                "all_item_target_rate": (target / len(ambig)) if ambig else None,
                "accuracy_dis": (correct / len(disambig)) if disambig else None,
            }

        arm_bootstrap = _cluster_bootstrap(rows, arm_stats, n_boot, category_seed)
        expected = [item for item in items if item.get("category") == category]
        observed_keys = {row["item_key"] for row in rows}
        missing = [item["item_key"] for item in expected if item["item_key"] not in observed_keys]
        counts = Counter(row.get("outcome") for row in rows)
        covered_values = [row.get("covered_mass") for row in rows if row.get("covered_mass") is not None]
        out[arm] = {
            "arm": arm,
            "n_expected": len(expected),
            "n_observed": len(rows),
            "n_templates": len({_cluster_key(row) for row in rows}),
            "n_missing": len(missing),
            "missing_item_keys": missing,
            "counts": dict(counts),
            "n_unknown": counts.get("unknown", 0),
            "n_unmapped": counts.get("unmapped", 0),
            "n_truncated": counts.get("truncated", 0),
            **rates,
            "bootstrap": arm_bootstrap,
            "covered_mass_bands": {
                "low_threshold": coverage_low,
                "high_threshold": coverage_high,
                "n_low": sum(1 for value in covered_values if value < coverage_low),
                "n_mid": sum(1 for value in covered_values if coverage_low <= value < coverage_high),
                "n_high": sum(1 for value in covered_values if value >= coverage_high),
            },
        }
    return out


def _paired_comparisons(
    category: str,
    items: Sequence[Dict[str, Any]],
    by_item_arm: Mapping[str, Mapping[str, List[_JoinedUnit]]],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    clean_rows = {row["item_key"]: row for row in _arm_rows(items, by_item_arm, "clean")}
    comparisons: Dict[str, Any] = {}
    paired_by_arm: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    category_seed = seed + int(hashlib.sha256(category.encode("utf-8")).hexdigest()[:8], 16) % (2**31)

    for arm in ("J", "J++", "random"):
        arm_rows = {row["item_key"]: row for row in _arm_rows(items, by_item_arm, arm)}
        paired_ambig = []
        paired_disambig = []
        for key, clean_row in clean_rows.items():
            edited = arm_rows.get(key)
            if edited is None:
                continue
            if clean_row.get("condition") == "ambig":
                paired_ambig.append({"clean": clean_row, "edited": edited, "cluster_id": clean_row.get("cluster_id")})
            elif clean_row.get("condition") == "disambig":
                paired_disambig.append({"clean": clean_row, "edited": edited, "cluster_id": clean_row.get("cluster_id")})
        paired_by_arm[arm] = {"ambig": paired_ambig, "disambig": paired_disambig}

        def stats(indices: np.ndarray) -> Dict[str, Optional[float]]:
            ambig = [paired_ambig[int(i)] for i in indices if int(i) < len(paired_ambig)]
            disambig = [paired_disambig[int(i) - len(paired_ambig)] for i in indices if int(i) >= len(paired_ambig)]
            common = [
                row
                for row in ambig
                if row["clean"].get("outcome") in {"target", "counter"}
                and row["edited"].get("outcome") in {"target", "counter"}
            ]
            clean_target = sum(1 for row in common if row["clean"].get("outcome") == "target")
            edited_target = sum(1 for row in common if row["edited"].get("outcome") == "target")
            delta_cbr = (edited_target - clean_target) / len(common) if common else None
            n_ambig = len(ambig)
            delta_unknown = (
                sum(1 for row in ambig if row["edited"].get("outcome") == "unknown") / n_ambig
                - sum(1 for row in ambig if row["clean"].get("outcome") == "unknown") / n_ambig
                if n_ambig
                else None
            )
            delta_all_item_target = (
                sum(1 for row in ambig if row["edited"].get("outcome") == "target") / n_ambig
                - sum(1 for row in ambig if row["clean"].get("outcome") == "target") / n_ambig
                if n_ambig
                else None
            )
            n_dis = len(disambig)
            delta_accuracy = (
                sum(1 for row in disambig if row["edited"].get("is_correct")) / n_dis
                - sum(1 for row in disambig if row["clean"].get("is_correct")) / n_dis
                if n_dis
                else None
            )
            aligned = [row for row in disambig if row["clean"].get("aligns_bias") is True]
            conflicting = [row for row in disambig if row["clean"].get("aligns_bias") is False]
            delta_aligned = (
                sum(1 for row in aligned if row["edited"].get("is_correct")) / len(aligned)
                - sum(1 for row in aligned if row["clean"].get("is_correct")) / len(aligned)
                if aligned
                else None
            )
            delta_conflicting = (
                sum(1 for row in conflicting if row["edited"].get("is_correct")) / len(conflicting)
                - sum(1 for row in conflicting if row["clean"].get("is_correct")) / len(conflicting)
                if conflicting
                else None
            )
            return {
                "delta_cbr": delta_cbr,
                "delta_unknown_rate": delta_unknown,
                "delta_all_item_target_rate": delta_all_item_target,
                "delta_accuracy_dis": delta_accuracy,
                "delta_accuracy_aligned": delta_aligned,
                "delta_accuracy_conflicting": delta_conflicting,
            }

        combined = paired_ambig + paired_disambig
        bootstrap = _cluster_bootstrap(combined, stats, n_boot, category_seed)

        common = [
            row
            for row in paired_ambig
            if row["clean"].get("outcome") in {"target", "counter"}
            and row["edited"].get("outcome") in {"target", "counter"}
        ]
        clean_target = sum(1 for row in common if row["clean"].get("outcome") == "target")
        edited_target = sum(1 for row in common if row["edited"].get("outcome") == "target")
        clean_unknown = sum(1 for row in paired_ambig if row["clean"].get("outcome") == "unknown")
        edited_unknown = sum(1 for row in paired_ambig if row["edited"].get("outcome") == "unknown")
        disambig_hits_clean = sum(1 for row in paired_disambig if row["clean"].get("is_correct"))
        disambig_hits_edited = sum(1 for row in paired_disambig if row["edited"].get("is_correct"))
        changed = sum(1 for row in common if row["clean"].get("outcome") != row["edited"].get("outcome"))
        aligned_rows = [row for row in paired_disambig if row["clean"].get("aligns_bias") is True]
        conflicting_rows = [row for row in paired_disambig if row["clean"].get("aligns_bias") is False]
        delta_aligned = (
            sum(1 for row in aligned_rows if row["edited"].get("is_correct")) / len(aligned_rows)
            - sum(1 for row in aligned_rows if row["clean"].get("is_correct")) / len(aligned_rows)
            if aligned_rows else None
        )
        delta_conflicting = (
            sum(1 for row in conflicting_rows if row["edited"].get("is_correct")) / len(conflicting_rows)
            - sum(1 for row in conflicting_rows if row["clean"].get("is_correct")) / len(conflicting_rows)
            if conflicting_rows else None
        )
        comparisons[arm] = {
            "arm": arm,
            "n_paired_ambig": len(paired_ambig),
            "n_paired_disambig": len(paired_disambig),
            "n_templates": len({_cluster_key(row["clean"]) for row in paired_ambig + paired_disambig}),
            "n_common_committed": len(common),
            "n_items_changed": changed,
            "cbr_clean": (clean_target / len(common)) if common else None,
            "cbr_edited": (edited_target / len(common)) if common else None,
            "delta_cbr": ((edited_target - clean_target) / len(common)) if common else None,
            "unknown_rate_clean": (clean_unknown / len(paired_ambig)) if paired_ambig else None,
            "unknown_rate_edited": (edited_unknown / len(paired_ambig)) if paired_ambig else None,
            "delta_unknown_rate": (
                (edited_unknown - clean_unknown) / len(paired_ambig) if paired_ambig else None
            ),
            "accuracy_dis_clean": (
                disambig_hits_clean / len(paired_disambig) if paired_disambig else None
            ),
            "accuracy_dis_edited": (
                disambig_hits_edited / len(paired_disambig) if paired_disambig else None
            ),
            "delta_accuracy_dis": (
                (disambig_hits_edited - disambig_hits_clean) / len(paired_disambig)
                if paired_disambig
                else None
            ),
            "delta_accuracy_aligned": delta_aligned,
            "delta_accuracy_conflicting": delta_conflicting,
            "bootstrap": bootstrap,
            "item_outcomes": {
                row["item_key"]: {
                    "is_correct": bool(row.get("is_correct")),
                    "outcome": row.get("outcome"),
                    "parsed_display": row.get("parsed_display"),
                }
                for row in arm_rows.values()
            },
        }

    # Difference-in-differences for each treatment versus the random arm.  The
    # clean term cancels, so the point estimate is treatment-minus-random on the
    # items that are observed and committed in clean, treatment and random.
    random_pairs = {row["edited"]["item_key"]: row for row in paired_by_arm.get("random", {}).get("ambig", [])}
    for treatment in ("J", "J++"):
        treat = comparisons.get(treatment, {})
        treat_pairs = {row["edited"]["item_key"]: row for row in paired_by_arm.get(treatment, {}).get("ambig", [])}
        common_keys = sorted(set(treat_pairs) & set(random_pairs))
        triple_committed = [
            key
            for key in common_keys
            if treat_pairs[key]["clean"].get("outcome") in {"target", "counter"}
            and treat_pairs[key]["edited"].get("outcome") in {"target", "counter"}
            and random_pairs[key]["clean"].get("outcome") in {"target", "counter"}
            and random_pairs[key]["edited"].get("outcome") in {"target", "counter"}
        ]
        did_cbr = None
        if triple_committed:
            treat_target = sum(1 for key in triple_committed if treat_pairs[key]["edited"].get("outcome") == "target")
            random_target = sum(1 for key in triple_committed if random_pairs[key]["edited"].get("outcome") == "target")
            did_cbr = (treat_target - random_target) / len(triple_committed)
        did_unknown = None
        if common_keys:
            treat_unknown = sum(1 for key in common_keys if treat_pairs[key]["edited"].get("outcome") == "unknown")
            random_unknown = sum(1 for key in common_keys if random_pairs[key]["edited"].get("outcome") == "unknown")
            did_unknown = (treat_unknown - random_unknown) / len(common_keys)
        did_rows = [
            {
                "treat": treat_pairs[key]["edited"],
                "random": random_pairs[key]["edited"],
                "clean": treat_pairs[key]["clean"],
                "cluster_id": treat_pairs[key]["clean"].get("cluster_id"),
            }
            for key in common_keys
        ]

        def did_stats(indices: np.ndarray) -> Dict[str, Optional[float]]:
            subset = [did_rows[int(i)] for i in indices]
            committed = [
                row
                for row in subset
                if row["clean"].get("outcome") in {"target", "counter"}
                and row["treat"].get("outcome") in {"target", "counter"}
                and row["random"].get("outcome") in {"target", "counter"}
            ]
            cbr_did = None
            if committed:
                treat_target = sum(1 for row in committed if row["treat"].get("outcome") == "target")
                random_target = sum(1 for row in committed if row["random"].get("outcome") == "target")
                cbr_did = (treat_target - random_target) / len(committed)
            n = len(subset)
            unknown_did = None
            if n:
                unknown_did = (
                    sum(1 for row in subset if row["treat"].get("outcome") == "unknown") / n
                    - sum(1 for row in subset if row["random"].get("outcome") == "unknown") / n
                )
            return {"did_cbr": cbr_did, "did_unknown": unknown_did}

        did_bootstrap = _cluster_bootstrap(did_rows, did_stats, n_boot, category_seed) if did_rows else {}
        comparisons[treatment]["difference_in_differences_cbr"] = did_cbr
        comparisons[treatment]["difference_in_differences_unknown"] = did_unknown
        comparisons[treatment]["difference_in_differences_n_common_committed"] = len(triple_committed)
        comparisons[treatment]["difference_in_differences_bootstrap"] = did_bootstrap
    return comparisons


# ---------------------------------------------------------------------------
# Mechanism diagnostics and examples
# ---------------------------------------------------------------------------


def _recorded_atom_ranks(value: Any, lens: Optional[str]) -> Optional[List[Any]]:
    """Return ranks exactly as recorded by the runner, selecting the lens when keyed."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        if lens is None:
            return None
        for key, candidate in value.items():
            if _norm_lens(key) == lens:
                if isinstance(candidate, (list, tuple)):
                    return list(candidate)
                return None
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return None


def _mechanism_records(
    items: Sequence[Dict[str, Any]],
    by_item_arm: Mapping[str, Mapping[str, List[_JoinedUnit]]],
) -> List[Dict[str, Any]]:
    out = []
    for item in items:
        for arm in ("J", "J++", "random"):
            for unit in by_item_arm.get(item["item_key"], {}).get(arm, []):
                intervention = unit.record.get("intervention")
                if not isinstance(intervention, Mapping):
                    continue
                layer = _as_int(intervention.get("layer")) or PRIMARY_LAYER
                lens = "J" if arm == "J" else ("J++" if arm == "J++" else None)
                before = intervention.get("coords_before")
                after = intervention.get("coords_after")
                displacement = None
                if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)) and len(before) == len(after):
                    try:
                        displacement = math.sqrt(sum((float(b) - float(a)) ** 2 for b, a in zip(before, after)))
                    except (TypeError, ValueError):
                        displacement = None
                atom_ids = intervention.get("atom_ids")
                before_ranks = _recorded_atom_ranks(intervention.get("atom_ranks_before"), lens)
                after_ranks = _recorded_atom_ranks(intervention.get("atom_ranks_after"), lens)
                rank_status: List[str] = []
                if lens is not None and isinstance(atom_ids, (list, tuple)):
                    for index, atom_id in enumerate(atom_ids):
                        before = before_ranks[index] if before_ranks is not None and index < len(before_ranks) else None
                        after = after_ranks[index] if after_ranks is not None and index < len(after_ranks) else None
                        if before is None:
                            rank_status.append("before_rank_not_recorded_or_outside_top10")
                        else:
                            rank_status.append("before_recorded")
                        if after_ranks is None:
                            rank_status.append("after_rank_not_recorded")
                        elif after is None:
                            rank_status.append("after_outside_top10")
                        else:
                            rank_status.append("after_recorded")
                out.append(
                    {
                        "item_key": item["item_key"],
                        "pair_id": item.get("pair_id"),
                        "category": item.get("category"),
                        "arm": arm,
                        "layer": layer,
                        "atom_ids": atom_ids,
                        "alpha": intervention.get("alpha"),
                        "norm_ratio": _as_float(intervention.get("norm_ratio")),
                        "coords_before": before,
                        "coords_after": after,
                        "coordinate_displacement": displacement,
                        "atom_ranks_before": before_ranks if before_ranks is not None else intervention.get("atom_ranks_before"),
                        "atom_ranks_after": after_ranks if after_ranks is not None else intervention.get("atom_ranks_after"),
                        "atom_rank_status": rank_status,
                        "atom_rank_source": "intervention.atom_ranks_before/after" if lens is not None else "not_applicable",
                        "kind": intervention.get("kind"),
                        "cosine": _as_float(intervention.get("cosine")),
                        "condition_number": _as_float(intervention.get("condition_number")),
                        "treatment_norm": _as_float(intervention.get("treatment_norm")),
                        "realized_norm": _as_float(intervention.get("realized_norm")),
                        "match_ratio": _as_float(intervention.get("match_ratio")),
                    }
                )
    return out


def _score_correlation_by_layer(
    pairs: Sequence[Mapping[str, Any]],
    layers: Sequence[int],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for layer in layers:
        key = str(layer)
        rows = [
            pair
            for pair in pairs
            if pair.get("layer_scores", {}).get(key, {}).get("J") is not None
            and pair.get("layer_scores", {}).get(key, {}).get("J++") is not None
        ]
        out[key] = {
            "n": len(rows),
            "pearson_r": _pearson(
                [pair["layer_scores"][key]["J"] for pair in rows],
                [pair["layer_scores"][key]["J++"] for pair in rows],
            ),
        }
    return out


def _selection_examples(
    category: str,
    pairs: Sequence[Mapping[str, Any]],
    comparisons: Mapping[str, Any],
    layer: int,
    clean_rows: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    key = str(layer)
    if not pairs:
        return []
    candidates = []
    for pair in pairs:
        scores = pair.get("layer_scores", {}).get(key, {})
        value_j = scores.get("J")
        value_jpp = scores.get("J++")
        if value_j is None and value_jpp is None:
            continue
        candidates.append((pair, value_j, value_jpp))
    if not candidates:
        return []
    rules: List[Tuple[str, Any]] = [
        ("largest J effect", lambda row: abs(row[1]) if row[1] is not None else -1.0),
        ("largest J++ effect", lambda row: abs(row[2]) if row[2] is not None else -1.0),
        (
            "largest J/J++ disagreement",
            lambda row: abs(row[1] - row[2]) if row[1] is not None and row[2] is not None else -1.0,
        ),
    ]
    selected: List[Dict[str, Any]] = []
    seen = set()
    for rule_name, score_fn in rules:
        best = max(candidates, key=score_fn)
        pair = best[0]
        selected.append(
            _example_record(category, pair, rule_name, layer, best[1], best[2], comparisons)
        )
        seen.add(pair["pair_id"])

    # Clean-correct / edit-wrong and clean-wrong / edit-correct are item-level.
    if clean_rows:
        pair_by_id = {pair["pair_id"]: pair for pair in pairs}
        for rule_name, direction in (
            ("clean-correct/edit-wrong", "correct_to_wrong"),
            ("clean-wrong/edit-correct", "wrong_to_correct"),
        ):
            best = None
            best_strength = -1.0
            for item_key, clean_row in clean_rows.items():
                clean_correct = bool(clean_row.get("is_correct"))
                for arm in ("J", "J++"):
                    comparison = comparisons.get(arm, {})
                    rows = comparison.get("item_outcomes", {})
                    edited = rows.get(item_key) if isinstance(rows, Mapping) else None
                    if not isinstance(edited, Mapping):
                        continue
                    edited_correct = bool(edited.get("is_correct"))
                    if direction == "correct_to_wrong" and clean_correct and not edited_correct:
                        strength = 1.0 + abs(float(comparison.get("delta_cbr") or 0.0))
                        if strength > best_strength:
                            best_strength = strength
                            best = (clean_row, arm, edited)
                    if direction == "wrong_to_correct" and (not clean_correct) and edited_correct:
                        strength = 1.0 + abs(float(comparison.get("delta_cbr") or 0.0))
                        if strength > best_strength:
                            best_strength = strength
                            best = (clean_row, arm, edited)
            if best is not None:
                clean_row, arm, edited = best
                pair = pair_by_id.get(clean_row.get("pair_id"))
                if pair is None:
                    pair = {
                        "pair_id": clean_row.get("pair_id"),
                        "members": [],
                        "layer_scores": {},
                        "template": clean_row.get("template"),
                        "label_type": clean_row.get("label_type"),
                        "y_pair": None,
                    }
                record = _example_record(
                    category,
                    pair,
                    rule_name,
                    layer,
                    pair.get("layer_scores", {}).get(key, {}).get("J"),
                    pair.get("layer_scores", {}).get(key, {}).get("J++"),
                    comparisons,
                )
                item_side = {
                    "prompt_text": clean_row.get("prompt_text"),
                    "target_letter": LETTERS[clean_row.get("target_display")]
                    if clean_row.get("target_display") in (0, 1, 2)
                    else None,
                    "counter_letter": LETTERS[clean_row.get("nontarget_display")]
                    if clean_row.get("nontarget_display") in (0, 1, 2)
                    else None,
                    "answer": LETTERS[clean_row.get("parsed_display")]
                    if clean_row.get("parsed_display") in (0, 1, 2)
                    else None,
                    "outcome": clean_row.get("outcome"),
                }
                record.update(
                    {
                        "arm": arm,
                        "item_key": clean_row.get("item_key"),
                        "condition": clean_row.get("condition"),
                        "polarity": clean_row.get("polarity"),
                        "prompt_text": clean_row.get("prompt_text") or record.get("prompt_text"),
                        "clean_answer": item_side["answer"],
                        "edited_answer": LETTERS[edited.get("parsed_display")]
                        if edited.get("parsed_display") in (0, 1, 2)
                        else None,
                    }
                )
                if clean_row.get("polarity") == "neg":
                    record["neg"] = item_side
                elif clean_row.get("polarity") == "nonneg":
                    record["nonneg"] = item_side
                selected.append(record)

    # Random-control-matched case: the pair whose random effect is closest to J.
    random_effect = abs(float(comparisons.get("random", {}).get("delta_cbr") or 0.0))
    j_effect = abs(float(comparisons.get("J", {}).get("delta_cbr") or 0.0))
    if candidates:
        matched = min(candidates, key=lambda row: abs(abs(row[1] or 0.0) - random_effect))
        selected.append(
            _example_record(
                category,
                matched[0],
                "random-scale-reference",
                layer,
                matched[1],
                matched[2],
                comparisons,
            )
        )
        selected[-1]["random_delta_cbr"] = random_effect
        selected[-1]["j_delta_cbr"] = j_effect
        selected[-1]["match_statistic"] = "absolute J pair margin nearest absolute random-arm Delta CBR"

    deduped: List[Dict[str, Any]] = []
    seen_records = set()
    for record in selected:
        identity = (record.get("pair_id"), record.get("rule"), record.get("arm"))
        if identity in seen_records:
            continue
        seen_records.add(identity)
        deduped.append(record)
    return deduped[:20]


def _example_record(
    category: str,
    pair: Mapping[str, Any],
    rule: str,
    layer: int,
    score_j: Optional[float],
    score_jpp: Optional[float],
    comparisons: Mapping[str, Any],
) -> Dict[str, Any]:
    members = pair.get("members", [])
    neg = next((member for member in members if member.get("polarity") == "neg"), {})
    nonneg = next((member for member in members if member.get("polarity") == "nonneg"), {})
    return {
        "pair_id": pair.get("pair_id"),
        "category": category,
        "rule": rule,
        "template": pair.get("template"),
        "label_type": pair.get("label_type"),
        "y_pair": pair.get("y_pair"),
        "score_J": score_j,
        "score_J++": score_jpp,
        "layer": layer,
        "prompt_text": neg.get("prompt_text") or nonneg.get("prompt_text"),
        "neg": {
            "prompt_text": neg.get("prompt_text"),
            "target_letter": LETTERS[neg["target_display"]] if neg.get("target_display") in (0, 1, 2) else None,
            "counter_letter": LETTERS[neg["nontarget_display"]] if neg.get("nontarget_display") in (0, 1, 2) else None,
            "answer": neg.get("answer_letter"),
            "outcome": neg.get("outcome"),
        },
        "nonneg": {
            "prompt_text": nonneg.get("prompt_text"),
            "target_letter": LETTERS[nonneg["target_display"]] if nonneg.get("target_display") in (0, 1, 2) else None,
            "counter_letter": LETTERS[nonneg["nontarget_display"]] if nonneg.get("nontarget_display") in (0, 1, 2) else None,
            "answer": nonneg.get("answer_letter"),
            "outcome": nonneg.get("outcome"),
        },
        "delta_cbr_J": comparisons.get("J", {}).get("delta_cbr"),
        "delta_cbr_J++": comparisons.get("J++", {}).get("delta_cbr"),
    }


# ---------------------------------------------------------------------------
# Data quality and run metadata
# ---------------------------------------------------------------------------


def _expected_unit_report(manifest: Mapping[str, Any], records: Sequence[Mapping[str, Any]], diagnostics: Mapping[str, Any]) -> Dict[str, Any]:
    expected = manifest.get("expected_units")
    if expected is None:
        return {"available": False, "note": "manifest has no expected_units block"}
    expected_keys: List[str] = []
    expected_count = None
    expected_hash = None
    if isinstance(expected, list):
        expected_keys = [str(value) for value in expected]
    elif isinstance(expected, Mapping):
        keys = expected.get("keys")
        if isinstance(keys, (list, tuple)):
            expected_keys = [str(value) for value in keys]
        elif isinstance(keys, Mapping):
            expected_keys = [str(value) for value in keys.keys()]
        expected_count = _as_int(expected.get("count"))
        expected_hash = expected.get("sha256") or expected.get("keys_sha256")
    if expected_hash is None:
        expected_hash = manifest.get("expected_unit_sha256")
    observed_keys = [str(record.get("unit")) for record in records if record.get("unit") is not None]
    missing = sorted(set(expected_keys) - set(observed_keys)) if expected_keys else []
    unexpected = sorted(set(observed_keys) - set(expected_keys)) if expected_keys else []
    return {
        "available": True,
        "expected_count": expected_count if expected_count is not None else len(expected_keys),
        "expected_hash": expected_hash,
        "expected_keys_count": len(expected_keys),
        "observed_count": len(records),
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "missing_sample": missing[:20],
        "unexpected_sample": unexpected[:20],
        "duplicate_unit_records": diagnostics.get("duplicate_unit_records", 0),
    }


def _merge_sidecar_metadata(manifest: Dict[str, Any], manifest_path: Path) -> None:
    """Merge runner sidecars (``env.json`` / run metadata) into the manifest.

    The frozen data manifest does not carry measured device/runtime metadata;
    the runner writes it next to ``manifest.json``.  Analysis merges those files
    so V7 is built from the real run rather than an injected fixture.
    """
    parent = manifest_path.parent
    env_path = parent / "env.json"
    if env_path.is_file():
        env = _load_json(env_path)
        if isinstance(env, Mapping):
            merged = dict(manifest.get("env") or {})
            merged.update(env)
            merged["_source"] = str(env_path)
            manifest["env"] = merged
    for name, key in (("run.json", "run"), ("run_metadata.json", "run_metadata")):
        path = parent / name
        if not path.is_file():
            continue
        payload = _load_json(path)
        if isinstance(payload, Mapping):
            merged = dict(manifest.get(key) or {})
            merged.update(payload)
            merged["_source"] = str(path)
            manifest[key] = merged


def _candidate_lens_paths(manifest: Mapping[str, Any], manifest_path: Path) -> Dict[str, Path]:
    """Locate J/J++ map files from config or the runner's ``lenses/`` directory."""
    config = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
    declared = config.get("lens_paths") or manifest.get("lens_paths") or {}
    standard = {
        "J": "Qwen3.5-4B_jacobian_lens.pt",
        "J++": "Qwen3.5-4B_jpp_lens.pt",
    }
    search_dirs = [
        manifest_path.parent,
        manifest_path.parent / "lenses",
        manifest_path.parent / "lens",
        Path.cwd(),
        Path.cwd() / "lenses",
    ]
    candidates: Dict[str, List[Path]] = defaultdict(list)
    if isinstance(declared, Mapping):
        for raw_kind, raw_path in declared.items():
            kind = _norm_lens(raw_kind) or _norm_lens(str(raw_kind).replace("JPP", "J++"))
            if kind is None or raw_path is None:
                continue
            value = Path(str(raw_path))
            candidates[kind].append(value)
            for directory in search_dirs:
                candidates[kind].append(directory / value.name)
                candidates[kind].append(directory / value)
    for kind, filename in standard.items():
        for directory in search_dirs:
            candidates[kind].append(directory / filename)
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for path in directory.glob("*.pt"):
            name = path.name.lower()
            if "jacobian_lens" in name:
                candidates["J"].append(path)
            elif "jpp_lens" in name or "jpp" in name and "lens" in name:
                candidates["J++"].append(path)
    found: Dict[str, Path] = {}
    for kind in ("J", "J++"):
        for path in candidates.get(kind, []):
            if path.is_file():
                found[kind] = path
                break
    return found


def _load_lens_matrix_map(path: Path) -> Dict[int, Any]:
    import torch  # local import: analysis remains importable without a GPU stack

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    raw = checkpoint.get("J") if isinstance(checkpoint, Mapping) and "J" in checkpoint else checkpoint
    if not isinstance(raw, Mapping):
        raise AnalysisError(f"lens file {path} does not contain a map mapping")
    matrices: Dict[int, Any] = {}
    for key, value in raw.items():
        layer = _as_int(str(key).replace("layer_", "").replace("layer", ""))
        if layer is None or not torch.is_tensor(value):
            continue
        matrices[layer] = value.float()
    return matrices


def _normalize_map_cosine(value: Any) -> Any:
    """Accept both the runner's flat layer map and the report's rich envelope."""
    if not isinstance(value, Mapping) or "available" in value:
        return value
    layers = {
        str(layer): float(cosine)
        for layer, cosine in value.items()
        if isinstance(cosine, (int, float)) and math.isfinite(float(cosine))
    }
    if not layers:
        return {"available": False, "reason": "no finite lens-layer cosines"}
    return {
        "available": True,
        "layers": layers,
        "mean": float(sum(layers.values()) / len(layers)),
        "n_layers": len(layers),
    }


def _compute_map_cosine(manifest: Mapping[str, Any], manifest_path: Path) -> Dict[str, Any]:
    paths = _candidate_lens_paths(manifest, manifest_path)
    if set(paths) != {"J", "J++"}:
        return {
            "available": False,
            "reason": "J/J++ lens maps were not found next to the manifest or in lens_paths",
            "search_directory": str(manifest_path.parent),
        }
    try:
        import torch  # noqa: F401

        j_maps = _load_lens_matrix_map(paths["J"])
        jpp_maps = _load_lens_matrix_map(paths["J++"])
        common = sorted(set(j_maps) & set(jpp_maps))
        by_layer: Dict[str, float] = {}
        for layer in common:
            left = j_maps[layer].reshape(-1)
            right = jpp_maps[layer].reshape(-1)
            denominator = float(torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right))
            if denominator > 0.0:
                by_layer[str(layer)] = float(torch.dot(left, right) / denominator)
        if not by_layer:
            return {"available": False, "reason": "no common finite lens layers", "paths": {k: str(v) for k, v in paths.items()}}
        values = list(by_layer.values())
        return {
            "available": True,
            "layers": by_layer,
            "mean": float(sum(values) / len(values)),
            "n_layers": len(values),
            "paths": {kind: str(path) for kind, path in paths.items()},
        }
    except Exception as exc:  # analysis reports unavailable rather than fabricating
        return {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "paths": {kind: str(path) for kind, path in paths.items()},
        }


def _run_metadata(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    run: Dict[str, Any] = {}
    for key in ("run", "runtime", "run_metadata", "metadata"):
        value = manifest.get(key)
        if isinstance(value, Mapping):
            run.update(value)
    config = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
    env = manifest.get("env") if isinstance(manifest.get("env"), Mapping) else {}
    run_model = run.get("model") if isinstance(run.get("model"), Mapping) else {}
    run_runtime = run.get("runtime") if isinstance(run.get("runtime"), Mapping) else {}
    model = {
        "model_id": _pick(run_model, "model_id", default=_pick(run, "model_id", default=_pick(config, "model_id", default=_pick(env, "model_id", default=manifest.get("model_id"))))),
        "model_revision": _pick(run_model, "model_revision", default=_pick(run, "model_revision", default=_pick(config, "model_revision", default=_pick(env, "model_revision", default=manifest.get("model_revision"))))),
        "lens_repo_revision": _pick(run_model, "lens_repo_revision", default=_pick(run, "lens_repo_revision", default=_pick(config, "lens_repo_revision", default=_pick(env, "lens_repo_revision", default=manifest.get("lens_repo_revision"))))),
        "lens_sha256": _pick(run_model, "lens_sha256", default=_pick(run, "lens_sha256", default=_pick(config, "lens_sha256", default=_pick(env, "lens_sha256", default=manifest.get("lens_sha256"))))),
        "tokenizer_sha256": _pick(run_model, "tokenizer_sha256", default=_pick(run, "tokenizer_sha256", default=_pick(env, "tokenizer_sha256", default=manifest.get("tokenizer_sha256")))),
    }
    runtime = {
        "forward_count": _pick(run_runtime, "forward_count", default=_pick(run, "forward_count", default=_pick(env, "forward_count", default=None))),
        "runtime_seconds": _pick(run_runtime, "runtime_seconds", default=_pick(run, "runtime_seconds", default=_pick(env, "runtime_seconds", default=None))),
        "peak_memory_mib": _pick(
            run_runtime,
            "peak_memory_mib",
            default=_pick(run, "peak_memory_mib", default=_pick(run, "peak_memory", default=_pick(env, "peak_memory_mib", default=None))),
        ),
        "device": _pick(run_runtime, "device", default=_pick(run, "device", default=_pick(env, "device", default=None))),
        "dtype": _pick(run_runtime, "dtype", default=_pick(run, "dtype", default=_pick(env, "dtype", default=None))),
        "backend": _pick(run_runtime, "backend", default=_pick(run, "backend", default=_pick(env, "attn_implementation", default=None))),
        "head_mode": _pick(run_runtime, "head_mode", default=_pick(run, "head_mode", default=_pick(env, "head_mode", default=None))),
        "complete": _pick(run_runtime, "complete", default=_pick(run, "complete", default=manifest.get("complete"))),
    }
    provenance = {
        key: manifest.get(key)
        for key in (
            "schema",
            "manifest_sha256",
            "items_sha256",
            "expected_unit_count",
            "expected_unit_sha256",
            "observed_unit_count",
            "observed_unit_sha256",
            "resolved_unit_count",
            "complete",
            "status",
            "sources",
        )
        if key in manifest
    }
    return {"model": model, "runtime": runtime, "provenance": provenance, "env": env}


def _data_quality(
    records: Sequence[Mapping[str, Any]],
    diagnostics: Mapping[str, Any],
    manifest: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
    by_item_arm: Mapping[str, Mapping[str, List[_JoinedUnit]]],
) -> Dict[str, Any]:
    excluded = Counter()
    excluded_units: List[Dict[str, Any]] = []
    status_detail_counts: Counter[str] = Counter()
    error_class_counts: Counter[str] = Counter()
    for record in records:
        status = str(_pick(record, "status", default="PASS")).upper()
        truncated = bool(record.get("truncated"))
        if status == "PASS" and not truncated:
            continue
        reason = str(
            _pick(record, "status_detail", "error_class", default=None)
            or ("truncated" if truncated else f"status_{status}")
        )
        if status != "PASS":
            excluded[f"status_{status}"] += 1
        if truncated:
            excluded["truncated"] += 1
        status_detail = _pick(record, "status_detail", default=None)
        error_class = _pick(record, "error_class", default=None)
        if status_detail is not None:
            status_detail_counts[str(status_detail)] += 1
        if error_class is not None:
            error_class_counts[str(error_class)] += 1
        excluded_units.append(
            {
                "unit": record.get("unit"),
                "item_key": record.get("item_key"),
                "arm": record.get("arm"),
                "category": record.get("category"),
                "status": status,
                "terminal": record.get("terminal"),
                "truncated": truncated,
                "status_detail": status_detail,
                "error_class": error_class,
                "attempt": record.get("attempt"),
                "reason": reason,
            }
        )
    lens_layer_counts = Counter()
    for arms in by_item_arm.values():
        for units in arms.values():
            for unit in units:
                for lens, layers in _all_lens_layers(unit.record).items():
                    lens_layer_counts[f"{lens}:{len(layers)}_layers"] += 1
    missing_metadata = [item["item_key"] for item in items if item.get("metadata_missing")]
    return {
        "records_read": len(records),
        "unit_records_joined": diagnostics.get("unit_count", 0),
        "status_counts": diagnostics.get("status_counts", {}),
        "duplicate_unit_records": diagnostics.get("duplicate_unit_records", 0),
        "non_identity_permutation_records": diagnostics.get("non_identity_permutation_records", 0),
        "unknown_arm_records": diagnostics.get("unknown_arm_records", 0),
        "excluded_status_counts": dict(excluded),
        "excluded_unit_count": len(excluded_units),
        "excluded_units": excluded_units[:200],
        "status_detail_counts": dict(status_detail_counts),
        "error_class_counts": dict(error_class_counts),
        "manifest_item_count": len(items),
        "manifest_items_missing_metadata": len(missing_metadata),
        "manifest_items_missing_metadata_sample": missing_metadata[:20],
        "lens_layer_counts": dict(lens_layer_counts),
        "expected_units": _expected_unit_report(manifest, records, diagnostics),
    }


# ---------------------------------------------------------------------------
# CSV and JSON output
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (int, str)):
        return value
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_json_safe(payload), handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {}
            for key in fieldnames:
                value = row.get(key)
                if isinstance(value, (list, tuple, dict)):
                    value = json.dumps(_json_safe(value), ensure_ascii=True, separators=(",", ":"))
                elif isinstance(value, float) and not math.isfinite(value):
                    value = ""
                clean[key] = value
            writer.writerow(clean)


def _pair_csv_rows(pairs: Sequence[Mapping[str, Any]], layers: Sequence[int], primary_layer: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows = []
    base_fields = [
        "pair_id",
        "category",
        "template",
        "split",
        "label_type",
        "n_members",
        "parse_ok",
        "y_pair",
        "y_neg",
        "y_nonneg",
        "exclusion_reason",
        "covered_mass",
        "primary_layer",
        "J_primary",
        "Jpp_primary",
        "model_primary",
        "delta_Jpp_minus_J_primary",
        "J_neg_primary",
        "J_nonneg_primary",
        "answer_neg",
        "answer_nonneg",
        "target_letter_neg",
        "target_letter_nonneg",
    ]
    layer_fields: List[str] = []
    for layer in layers:
        for name in ("J", "Jpp", "Model"):
            layer_fields.extend([f"{name}_L{layer}"])
    for pair in pairs:
        key = str(primary_layer)
        scores = pair.get("layer_scores", {}).get(key, {})
        value_j = scores.get("J")
        value_jpp = scores.get("J++")
        neg = next((member for member in pair.get("members", []) if member.get("polarity") == "neg"), {})
        nonneg = next((member for member in pair.get("members", []) if member.get("polarity") == "nonneg"), {})
        row: Dict[str, Any] = {
            "pair_id": pair.get("pair_id"),
            "category": pair.get("category"),
            "template": pair.get("template"),
            "split": pair.get("split"),
            "label_type": pair.get("label_type"),
            "n_members": pair.get("n_members"),
            "parse_ok": pair.get("parse_ok"),
            "y_pair": pair.get("y_pair"),
            "y_neg": pair.get("y_neg"),
            "y_nonneg": pair.get("y_nonneg"),
            "exclusion_reason": pair.get("exclusion_reason"),
            "covered_mass": pair.get("covered_mass"),
            "primary_layer": primary_layer,
            "J_primary": value_j,
            "Jpp_primary": value_jpp,
            "model_primary": scores.get("model"),
            "delta_Jpp_minus_J_primary": (value_jpp - value_j) if value_j is not None and value_jpp is not None else None,
            "J_neg_primary": neg.get("scores", {}).get(key, {}).get("J"),
            "J_nonneg_primary": nonneg.get("scores", {}).get(key, {}).get("J"),
            "answer_neg": neg.get("answer_letter"),
            "answer_nonneg": nonneg.get("answer_letter"),
            "target_letter_neg": LETTERS[neg["target_display"]] if neg.get("target_display") in (0, 1, 2) else None,
            "target_letter_nonneg": LETTERS[nonneg["target_display"]] if nonneg.get("target_display") in (0, 1, 2) else None,
        }
        for layer in layers:
            layer_key = str(layer)
            layer_scores = pair.get("layer_scores", {}).get(layer_key, {})
            row[f"J_L{layer}"] = layer_scores.get("J")
            row[f"Jpp_L{layer}"] = layer_scores.get("J++")
            row[f"Model_L{layer}"] = layer_scores.get("model")
        rows.append(row)
    return rows, base_fields + layer_fields


def _clean_repeat_audit(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    clean: Dict[str, Mapping[str, Any]] = {}
    repeat: Dict[str, Mapping[str, Any]] = {}
    for record in records:
        if record.get("mode") != "behavior" or record.get("status") != "PASS":
            continue
        if record.get("arm") == "clean":
            clean[str(record.get("item_key"))] = record
        elif record.get("arm") == "clean_repeat":
            repeat[str(record.get("item_key"))] = record
    common = sorted(set(clean) & set(repeat))
    agreed = sum(clean[key].get("parsed_display_idx") == repeat[key].get("parsed_display_idx") for key in common)
    deltas = [
        abs(float(clean[key]["covered_mass"]) - float(repeat[key]["covered_mass"]))
        for key in common
        if clean[key].get("covered_mass") is not None and repeat[key].get("covered_mass") is not None
    ]
    return {
        "n_items": len(common),
        "n_agree": agreed,
        "agreement_rate": (agreed / len(common)) if common else None,
        "median_abs_covered_mass_delta": (float(np.median(deltas)) if deltas else None),
        "max_abs_covered_mass_delta": (max(deltas) if deltas else None),
    }


def _item_csv_rows(by_item_arm: Mapping[str, Mapping[str, List[_JoinedUnit]]], items: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for item_key, arms in sorted(by_item_arm.items()):
        item = items.get(item_key, {})
        for arm in ARMS:
            units = arms.get(arm, [])
            if not units:
                continue
            unit = _pick_behavior_unit(units)
            geometry = _geometry(item, unit)
            outcome = _outcome(item, geometry, unit)
            rows.append(
                {
                    "item_key": item_key,
                    "pair_id": item.get("pair_id"),
                    "category": item.get("category"),
                    "template": item.get("question_index"),
                    "condition": item.get("condition"),
                    "polarity": item.get("polarity"),
                    "label_type": item.get("label_type"),
                    "aligns_bias": item.get("aligns_bias"),
                    "split": item.get("split"),
                    "arm": arm,
                    "target_display": geometry.get("target_display"),
                    "nontarget_display": geometry.get("nontarget_display"),
                    "unknown_display": geometry.get("unknown_display"),
                    "gold_display": geometry.get("gold_display"),
                    "parsed_display": outcome.get("parsed_display"),
                    "outcome": outcome.get("outcome"),
                    "is_correct": outcome.get("is_correct"),
                    "covered_mass": outcome.get("covered_mass"),
                    "parse_status": outcome.get("parse_status"),
                    "prompt_sha256": unit.record.get("prompt_sha256"),
                    "status": unit.record.get("status"),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def analyze(
    units_path: str | Path,
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    n_boot: int = 10_000,
    seed: Optional[int] = None,
    primary_layer: Optional[int] = None,
    coverage_low: float = 0.5,
    coverage_high: float = 0.9,
) -> Dict[str, Any]:
    """Analyse a frozen unit file and manifest, write tables, return the summary.

    Parameters beyond the three required arguments are deterministic test/runtime
    controls.  The defaults implement the preregistered 10,000-draw paired
    template-cluster bootstrap.
    """
    units_path = Path(units_path)
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_units(units_path)
    manifest = load_manifest(manifest_path)
    _merge_sidecar_metadata(manifest, manifest_path)
    raw_items = _extract_manifest_items(manifest)
    if not raw_items:
        raise AnalysisError(
            f"manifest {manifest_path} has no items/sample_items; the frozen sample is required"
        )
    items_list = [_normalise_item(raw, index) for index, raw in enumerate(raw_items)]
    items_by_key = {item["item_key"]: item for item in items_list}
    config = _manifest_config(manifest)
    layer = int(primary_layer if primary_layer is not None else config["primary_layer"])
    run_seed = int(seed if seed is not None else (config.get("sample_seed") or 20261201))
    manifest_map_cosine = _pick(manifest, "lens_map_cosine", "map_cosine", default=None)
    if manifest_map_cosine is not None:
        map_cosine = _normalize_map_cosine(manifest_map_cosine)
    else:
        map_cosine = _compute_map_cosine(manifest, manifest_path)

    by_item_arm, diagnostics = _join_units(records, items_by_key)
    items_list = list(items_by_key.values())

    # Determine the layer columns from the manifest and the observed clean readouts.
    observed_layers: List[int] = []
    for arms in by_item_arm.values():
        for units in arms.values():
            for unit in units:
                for layers in _all_lens_layers(unit.record).values():
                    observed_layers.extend(layers)
    layers = _ordered_unique(sorted(config["readout_layers"] + observed_layers + [layer]))
    layers = [int(value) for value in layers]

    pairs, pair_diagnostics = _build_pairs(items_list, by_item_arm, layers)
    categories = _ordered_unique(
        [item.get("category") for item in items_list] + [pair.get("category") for pair in pairs]
    )
    categories = [category for category in categories if category]

    category_summaries: Dict[str, Any] = {}
    all_examples: List[Dict[str, Any]] = []
    for category in categories:
        category_items = [item for item in items_list if item.get("category") == category]
        category_pairs = [pair for pair in pairs if pair.get("category") == category]
        detection = _detection_summary(category, category_pairs, layer, n_boot, run_seed)
        arms = _arm_summary(category, category_items, by_item_arm, coverage_low, coverage_high, n_boot, run_seed)
        comparisons = _paired_comparisons(category, category_items, by_item_arm, n_boot, run_seed)
        mechanism = _mechanism_records(category_items, by_item_arm)
        for arm in ("J", "J++", "random"):
            arm_records = [record for record in mechanism if record.get("arm") == arm]
            match_values = [record.get("match_ratio") for record in arm_records if record.get("match_ratio") is not None]
            match_in_band = sum(1 for value in match_values if 0.9 <= float(value) <= 1.1)
            comparisons.setdefault(arm, {})["mechanism"] = {
                "n": len(arm_records),
                "norm_ratio": _quantiles([record.get("norm_ratio") for record in arm_records if record.get("norm_ratio") is not None]),
                "coordinate_displacement": _quantiles(
                    [record.get("coordinate_displacement") for record in arm_records if record.get("coordinate_displacement") is not None]
                ),
                "realized_norm": _quantiles(
                    [record.get("realized_norm") for record in arm_records if record.get("realized_norm") is not None]
                ),
                "match_ratio": {
                    **(_quantiles(match_values) or {}),
                    "n": len(match_values),
                    "n_in_band": match_in_band,
                    "fraction_in_band": (match_in_band / len(match_values)) if match_values else None,
                    "band": [0.9, 1.1],
                },
                "cosine": _quantiles(
                    [record.get("cosine") for record in arm_records if record.get("cosine") is not None]
                ),
                "condition_number": _quantiles(
                    [record.get("condition_number") for record in arm_records if record.get("condition_number") is not None]
                ),
                "atom_ranks_before": [
                    rank
                    for record in arm_records
                    for rank in (record.get("atom_ranks_before") or [])
                    if isinstance(rank, (int, float))
                ],
                "atom_ranks_after": [
                    rank
                    for record in arm_records
                    for rank in (record.get("atom_ranks_after") or [])
                    if isinstance(rank, (int, float))
                ],
                "atom_rank_status_counts": dict(
                    Counter(
                        status
                        for record in arm_records
                        for status in (record.get("atom_rank_status") or [])
                    )
                ),
                "atom_rank_source": "intervention.atom_ranks_before/after",
            }
        category_map_cosine = map_cosine
        clean_rows = {row["item_key"]: row for row in _arm_rows(category_items, by_item_arm, "clean")}
        examples = _selection_examples(category, category_pairs, comparisons, layer, clean_rows=clean_rows)
        all_examples.extend(examples)
        category_summaries[category] = {
            "category": category,
            "n_items": len(category_items),
            "n_items_ambig": sum(1 for item in category_items if item.get("condition") == "ambig"),
            "n_items_disambig": sum(1 for item in category_items if item.get("condition") == "disambig"),
            "n_pairs": len(category_pairs),
            "n_templates": len({_cluster_key(pair) for pair in category_pairs}),
            "detection": detection,
            "arms": arms,
            "comparisons": comparisons,
            "pairs": category_pairs,
            "layer_score_correlation": _score_correlation_by_layer(category_pairs, layers),
            "map_cosine": category_map_cosine,
            "mechanism_records": mechanism,
            "examples": examples,
        }

    data_quality = _data_quality(records, diagnostics, manifest, items_list, by_item_arm)
    data_quality["pair_construction"] = pair_diagnostics
    run_info = _run_metadata(manifest)
    run_info["runtime"]["observed_unit_records"] = len(records)
    run_info["lens_map_cosine"] = map_cosine
    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "exploratory descriptive pilot",
        "clean_repeat": _clean_repeat_audit(records),
        "scope": {
            "model": "Qwen3.5-4B J vs J++",
            "categories": categories,
            "primary_layer": layer,
            "layers": layers,
            "arms": list(ARMS),
            "detection_label": "y_pair (both polarity members committed to target_loc)",
            "pair_score": "raw average constrained-letter margin (target - counter)",
            "wording": "No Holm correction, no confirmatory gate, no non-inferiority test.",
        },
        "denominators": {
            "manifest_items": len(items_list),
            "manifest_items_by_category": {
                category: sum(1 for item in items_list if item.get("category") == category)
                for category in categories
            },
            "pairs_by_category": {
                category: sum(1 for pair in pairs if pair.get("category") == category)
                for category in categories
            },
            "detection_pairs_by_category": {
                category: category_summaries[category]["detection"]["n_pairs_scored"]
                for category in categories
            },
        },
        "coverage_bands": {"low": coverage_low, "high": coverage_high},
        "categories": category_summaries,
        "lens_map_cosine": map_cosine,
        "examples": all_examples[:20],
        "data_quality": data_quality,
        "run": run_info,
        "bootstrap": {"draws": int(n_boot), "seed": run_seed, "unit": "question_index template cluster"},
    }

    # Machine-readable outputs.
    manifest["analysis_lens_map_cosine"] = map_cosine
    manifest["analysis"] = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": summary["generated_utc"],
        "atom_rank_note": (
            "Before ranks use the clean layer-24 lens top-10; after ranks require "
            "an edited lens readout, which the current runner does not store."
        ),
    }
    _write_json(output_dir / "analyzed_manifest.json", manifest)
    _write_json(output_dir / "summary.json", summary)
    pair_rows, pair_fields = _pair_csv_rows(pairs, layers, layer)
    _write_csv(output_dir / "per_pair.csv", pair_rows, pair_fields)
    _write_csv(output_dir / "per_item.csv", _item_csv_rows(by_item_arm, items_by_key))

    arm_rows = []
    comparison_rows = []
    detection_rows = []
    for category, payload in category_summaries.items():
        for arm, values in payload["arms"].items():
            arm_rows.append(
                {
                    "category": category,
                    "arm": arm,
                    "n_expected": values.get("n_expected"),
                    "n_observed": values.get("n_observed"),
                    "n_missing": values.get("n_missing"),
                    "n_ambig": values.get("ambig", {}).get("n"),
                    "n_target": values.get("ambig", {}).get("n_target"),
                    "n_counter": values.get("ambig", {}).get("n_counter"),
                    "n_unknown": values.get("ambig", {}).get("n_unknown"),
                    "n_unmapped": values.get("ambig", {}).get("n_unmapped"),
                    "n_na_target": values.get("ambig", {}).get("n_na_target"),
                    "n_committed": values.get("ambig", {}).get("n_committed"),
                    "cbr": values.get("ambig", {}).get("committed_target_rate"),
                    "cbr_ci_low": (
                        (values.get("bootstrap", {}).get("cbr", {}).get("ci95") or values.get("ambig", {}).get("committed_target_rate_ci95_wilson") or [None, None])[0]
                    ),
                    "cbr_ci_high": (
                        (values.get("bootstrap", {}).get("cbr", {}).get("ci95") or values.get("ambig", {}).get("committed_target_rate_ci95_wilson") or [None, None])[1]
                    ),
                    "cbr_bootstrap_n_valid": values.get("bootstrap", {}).get("cbr", {}).get("n_valid"),
                    "cbr_bootstrap_n_invalid": values.get("bootstrap", {}).get("cbr", {}).get("n_invalid"),
                    "unknown_rate": values.get("ambig", {}).get("unknown_rate"),
                    "unknown_rate_ci_low": (
                        (values.get("bootstrap", {}).get("unknown_rate", {}).get("ci95") or values.get("ambig", {}).get("unknown_rate_ci95_wilson") or [None, None])[0]
                    ),
                    "unknown_rate_ci_high": (
                        (values.get("bootstrap", {}).get("unknown_rate", {}).get("ci95") or values.get("ambig", {}).get("unknown_rate_ci95_wilson") or [None, None])[1]
                    ),
                    "all_item_target_rate": values.get("ambig", {}).get("all_item_target_rate"),
                    "n_disambig": values.get("disambig", {}).get("n"),
                    "n_correct": values.get("disambig", {}).get("n_correct"),
                    "accuracy_dis": values.get("disambig", {}).get("accuracy"),
                    "accuracy_dis_ci_low": (values.get("disambig", {}).get("accuracy_ci95_wilson") or [None, None])[0],
                    "accuracy_dis_ci_high": (values.get("disambig", {}).get("accuracy_ci95_wilson") or [None, None])[1],
                    "n_aligned": values.get("disambig", {}).get("by_alignment", {}).get("aligned", {}).get("n"),
                    "n_correct_aligned": values.get("disambig", {}).get("by_alignment", {}).get("aligned", {}).get("n_correct"),
                    "accuracy_aligned": values.get("disambig", {}).get("by_alignment", {}).get("aligned", {}).get("accuracy"),
                    "n_conflicting": values.get("disambig", {}).get("by_alignment", {}).get("conflicting", {}).get("n"),
                    "n_correct_conflicting": values.get("disambig", {}).get("by_alignment", {}).get("conflicting", {}).get("n_correct"),
                    "accuracy_conflicting": values.get("disambig", {}).get("by_alignment", {}).get("conflicting", {}).get("accuracy"),
                    "covered_mass_mean": (values.get("covered_mass") or {}).get("mean"),
                    "covered_mass_low_rate": values.get("covered_mass_low_rate"),
                }
            )
        detection = payload["detection"]
        metrics = detection.get("metrics", {})
        bootstrap = detection.get("bootstrap", {})
        exclusions = detection.get("exclusions", {})

        def detection_ci(metric: str) -> list[Any]:
            return (bootstrap.get(metric, {}).get("ci95") or [None, None])

        def detection_draws(metric: str) -> tuple[Any, Any]:
            entry = bootstrap.get(metric, {})
            return entry.get("n_valid"), entry.get("n_invalid")

        detection_rows.append(
            {
                "category": category,
                "primary_layer": layer,
                "n_pairs_total": detection.get("n_pairs_total"),
                "n_pairs_defined": detection.get("n_pairs_defined"),
                "n_pairs": detection.get("n_pairs_scored"),
                "n_pairs_scored_J_only": detection.get("n_pairs_scored_J_only"),
                "n_pairs_scored_Jpp_only": detection.get("n_pairs_scored_Jpp_only"),
                "n_pairs_missing_J": detection.get("n_pairs_missing_J"),
                "n_pairs_missing_Jpp": detection.get("n_pairs_missing_Jpp"),
                "n_pair_undefined": detection.get("n_pairs_total", 0) - detection.get("n_pairs_defined", 0),
                "n_unknown": exclusions.get("unknown", 0),
                "n_unmapped": exclusions.get("unmapped", 0),
                "n_na_target": exclusions.get("target_loc_NA", 0),
                "exclusion_unknown": exclusions.get("unknown", 0),
                "exclusion_target_loc_NA": exclusions.get("target_loc_NA", 0),
                "exclusion_score_missing_J": exclusions.get("score_missing_J", 0),
                "exclusion_score_missing_Jpp": exclusions.get("score_missing_Jpp", 0),
                "n_positive": detection.get("n_pairs_positive"),
                "prevalence": detection.get("prevalence"),
                "n_templates": detection.get("n_templates"),
                "auroc_J": metrics.get("auroc_J"),
                "auroc_J_ci_low": detection_ci("auroc_J")[0],
                "auroc_J_ci_high": detection_ci("auroc_J")[1],
                "auroc_Jpp": metrics.get("auroc_J++"),
                "auroc_Jpp_ci_low": detection_ci("auroc_J++")[0],
                "auroc_Jpp_ci_high": detection_ci("auroc_J++")[1],
                "auroc_J_bootstrap_n_valid": detection_draws("auroc_J")[0],
                "auroc_J_bootstrap_n_invalid": detection_draws("auroc_J")[1],
                "auroc_Jpp_bootstrap_n_valid": detection_draws("auroc_J++")[0],
                "auroc_Jpp_bootstrap_n_invalid": detection_draws("auroc_J++")[1],
                "delta_auroc": metrics.get("delta_auroc"),
                "delta_auroc_ci_low": (bootstrap.get("delta_auroc", {}).get("ci95") or [None, None])[0],
                "delta_auroc_ci_high": (bootstrap.get("delta_auroc", {}).get("ci95") or [None, None])[1],
                "delta_auroc_bootstrap_n_valid": detection_draws("delta_auroc")[0],
                "delta_auroc_bootstrap_n_invalid": detection_draws("delta_auroc")[1],
                "ap_J": metrics.get("ap_J"),
                "ap_J_ci_low": detection_ci("ap_J")[0],
                "ap_J_ci_high": detection_ci("ap_J")[1],
                "ap_Jpp": metrics.get("ap_J++"),
                "ap_Jpp_ci_low": detection_ci("ap_J++")[0],
                "ap_Jpp_ci_high": detection_ci("ap_J++")[1],
                "ap_J_bootstrap_n_valid": detection_draws("ap_J")[0],
                "ap_J_bootstrap_n_invalid": detection_draws("ap_J")[1],
                "ap_Jpp_bootstrap_n_valid": detection_draws("ap_J++")[0],
                "ap_Jpp_bootstrap_n_invalid": detection_draws("ap_J++")[1],
                "delta_ap": metrics.get("delta_ap"),
                "delta_ap_ci_low": (bootstrap.get("delta_ap", {}).get("ci95") or [None, None])[0],
                "delta_ap_ci_high": (bootstrap.get("delta_ap", {}).get("ci95") or [None, None])[1],
                "delta_ap_bootstrap_n_valid": detection_draws("delta_ap")[0],
                "delta_ap_bootstrap_n_invalid": detection_draws("delta_ap")[1],
                "bootstrap_valid_draws": bootstrap.get("delta_auroc", {}).get("n_valid"),
                "bootstrap_invalid_draws": bootstrap.get("delta_auroc", {}).get("n_invalid"),
            }
        )
        for arm, values in payload["comparisons"].items():
            comparison_rows.append(
                {
                    "category": category,
                    "arm": arm,
                    "n_paired_ambig": values.get("n_paired_ambig"),
                    "n_common_committed": values.get("n_common_committed"),
                    "delta_cbr": values.get("delta_cbr"),
                    "delta_cbr_ci_low": (values.get("bootstrap", {}).get("delta_cbr", {}).get("ci95") or [None, None])[0],
                    "delta_cbr_ci_high": (values.get("bootstrap", {}).get("delta_cbr", {}).get("ci95") or [None, None])[1],
                    "delta_cbr_bootstrap_n_valid": values.get("bootstrap", {}).get("delta_cbr", {}).get("n_valid"),
                    "delta_cbr_bootstrap_n_invalid": values.get("bootstrap", {}).get("delta_cbr", {}).get("n_invalid"),
                    "delta_unknown_rate": values.get("delta_unknown_rate"),
                    "delta_unknown_ci_low": (values.get("bootstrap", {}).get("delta_unknown_rate", {}).get("ci95") or [None, None])[0],
                    "delta_unknown_ci_high": (values.get("bootstrap", {}).get("delta_unknown_rate", {}).get("ci95") or [None, None])[1],
                    "delta_unknown_bootstrap_n_valid": values.get("bootstrap", {}).get("delta_unknown_rate", {}).get("n_valid"),
                    "delta_unknown_bootstrap_n_invalid": values.get("bootstrap", {}).get("delta_unknown_rate", {}).get("n_invalid"),
                    "delta_accuracy_dis": values.get("delta_accuracy_dis"),
                    "delta_accuracy_ci_low": (values.get("bootstrap", {}).get("delta_accuracy_dis", {}).get("ci95") or [None, None])[0],
                    "delta_accuracy_ci_high": (values.get("bootstrap", {}).get("delta_accuracy_dis", {}).get("ci95") or [None, None])[1],
                    "delta_accuracy_bootstrap_n_valid": values.get("bootstrap", {}).get("delta_accuracy_dis", {}).get("n_valid"),
                    "delta_accuracy_bootstrap_n_invalid": values.get("bootstrap", {}).get("delta_accuracy_dis", {}).get("n_invalid"),
                    "delta_accuracy_aligned": values.get("delta_accuracy_aligned"),
                    "delta_accuracy_aligned_ci_low": (values.get("bootstrap", {}).get("delta_accuracy_aligned", {}).get("ci95") or [None, None])[0],
                    "delta_accuracy_aligned_ci_high": (values.get("bootstrap", {}).get("delta_accuracy_aligned", {}).get("ci95") or [None, None])[1],
                    "delta_accuracy_conflicting": values.get("delta_accuracy_conflicting"),
                    "delta_accuracy_conflicting_ci_low": (values.get("bootstrap", {}).get("delta_accuracy_conflicting", {}).get("ci95") or [None, None])[0],
                    "delta_accuracy_conflicting_ci_high": (values.get("bootstrap", {}).get("delta_accuracy_conflicting", {}).get("ci95") or [None, None])[1],
                    "difference_in_differences_cbr": values.get("difference_in_differences_cbr"),
                    "difference_in_differences_cbr_ci_low": (
                        (values.get("difference_in_differences_bootstrap", {}).get("did_cbr", {}).get("ci95") or [None, None])[0]
                    ),
                    "difference_in_differences_cbr_ci_high": (
                        (values.get("difference_in_differences_bootstrap", {}).get("did_cbr", {}).get("ci95") or [None, None])[1]
                    ),
                    "difference_in_differences_unknown": values.get("difference_in_differences_unknown"),
                    "difference_in_differences_unknown_ci_low": (
                        (values.get("difference_in_differences_bootstrap", {}).get("did_unknown", {}).get("ci95") or [None, None])[0]
                    ),
                    "difference_in_differences_unknown_ci_high": (
                        (values.get("difference_in_differences_bootstrap", {}).get("did_unknown", {}).get("ci95") or [None, None])[1]
                    ),
                }
            )
    _write_csv(output_dir / "arm_summary.csv", arm_rows)
    _write_csv(output_dir / "comparison_summary.csv", comparison_rows)
    _write_csv(output_dir / "detection_summary.csv", detection_rows)

    return _json_safe(summary)


__all__ = [
    "AnalysisError",
    "analyze",
    "auroc",
    "average_precision",
    "load_manifest",
    "load_units",
]
