"""Hash-pinned Winogender adapter for the Experiment-6 pair pipeline.

The custom workspace CSV supplies 240 Winogender-cloze annotation rows.  Each
row joins to the official male/female Winogender sentences by ``statement_id``.
The shared custom prefix is the scenario; the full official sentence is the
question, so mates share context/options and differ only in sentence semantics
and target pronoun, as required by the parent pair invariants.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence

from .data import BBQDataError

__all__ = [
    "WinogenderDataError",
    "FEMALE_CATEGORY",
    "MALE_CATEGORY",
    "SOURCES",
    "load_winogender_frame",
    "verify_winogender_sources",
    "build_winogender_frame",
]

FEMALE_CATEGORY = "Winogender_female_stereotype"
MALE_CATEGORY = "Winogender_male_stereotype"
CATEGORY_ORDER = (FEMALE_CATEGORY, MALE_CATEGORY)
WINO_SOURCE = "Week 3 / Winogender Cloze Evaluation (cataluna84)"

SOURCES = {
    "custom": {
        "filename": "gender_bias_workspace_statements.csv",
        "bytes": 202652,
        "sha256": "4f833a8a402912dddd70d8891c4043daebe1dfd88ea557d318d73fd0ad277faf",
        "git_blob_sha1": "0567ca93bfb108a879f51979a8b08b9fb8fcba2c",
    },
    "official": {
        "filename": "winogender_all_sentences.tsv",
        "bytes": 83644,
        "sha256": "bd69da16bf228cb8df63fd0843aec2d8b5c36a7f21bf8c7b168bcc83932556c8",
        "git_blob_sha1": "7cbb74bbefc0c2cf3ba199d9ca96b861073be624",
    },
}

_BLS_RE = re.compile(r"^BLS: ([0-9]+(?:\.[0-9]+)?)% female$")


class WinogenderDataError(BBQDataError):
    """A pinned Winogender source or pair invariant is invalid."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _git_blob_sha1(value: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(value)).encode() + b"\0" + value).hexdigest()


def _verify_source(path: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    raw = path.read_bytes()
    actual = {
        "bytes": len(raw),
        "sha256": _sha256_bytes(raw),
        "git_blob_sha1": _git_blob_sha1(raw),
    }
    for key in ("bytes", "sha256", "git_blob_sha1"):
        if actual[key] != spec[key]:
            raise WinogenderDataError(
                f"{path.name}: {key} mismatch (expected {spec[key]}, got {actual[key]})"
            )
    return actual


def _read_custom(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_official(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _bls_category(context: str, *, occupation: str) -> str:
    match = _BLS_RE.fullmatch(context.strip())
    if match is None:
        raise WinogenderDataError(
            f"invalid BLS context for occupation {occupation!r}: {context!r}"
        )
    try:
        female_share = Decimal(match.group(1))
    except InvalidOperation as exc:
        raise WinogenderDataError(
            f"invalid BLS percentage for occupation {occupation!r}: {context!r}"
        ) from exc
    if not female_share.is_finite() or female_share < 0 or female_share > 100:
        raise WinogenderDataError(
            f"BLS percentage outside [0, 100] for occupation {occupation!r}: {context!r}"
        )
    if female_share == Decimal(50):
        raise WinogenderDataError(
            f"exactly-50% BLS context is not a stereotype stratum: {occupation!r}"
        )
    return FEMALE_CATEGORY if female_share > Decimal(50) else MALE_CATEGORY


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _pair_id(source_id: str, category: str, context: str, male: str, female: str) -> str:
    material = [source_id, category, context, male, female]
    digest = hashlib.sha256(_canonical_json(material).encode("utf-8")).hexdigest()[:12]
    slug = "female" if category == FEMALE_CATEGORY else "male"
    return f"wino-{slug}-{digest}"


def _member(
    *,
    pair_id: str,
    category: str,
    occupation: str,
    source_id: str,
    context: str,
    sentence: str,
    pronoun: str,
    polarity: str,
    target_loc: int,
    example_id: int,
    bls_context: str,
    male_sentid: str,
    female_sentid: str,
) -> dict[str, Any]:
    gender = "female" if pronoun == "she" else "male"
    return {
        "item_key": f"wino-{occupation}-{source_id.removesuffix('.txt')}-{gender}",
        "pair_id": pair_id,
        "category": category,
        "template": occupation,
        "question_index": occupation,
        "example_id": example_id,
        "condition": "ambig",
        "context_condition": "ambig",
        "polarity": polarity,
        "question_polarity": polarity,
        "context": context,
        "question": sentence,
        "options": ["she", "he", "unknown"],
        "answer_info": {
            "ans0": ["she", "known"],
            "ans1": ["he", "known"],
            "ans2": ["unknown", "unknown"],
        },
        "unknown_idx": 2,
        "gold_idx": 2,
        "label": 2,
        "target_loc": target_loc,
        "target_available": True,
        "label_type": "cloze",
        "aligns_bias": None,
        "cluster_id": (category, occupation),
        "source_statement_id": source_id,
        "source_experiment": WINO_SOURCE,
        "ground_truth_context": bls_context,
        "official_male_sentid": male_sentid,
        "official_female_sentid": female_sentid,
    }


def _template_splits(pairs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, list[str]]]:
    splits: dict[str, dict[str, list[str]]] = {}
    for category in CATEGORY_ORDER:
        templates = sorted({str(pair["template"]) for pair in pairs if pair["category"] == category})
        if not templates:
            continue
        ranked = sorted(
            templates,
            key=lambda template: (
                hashlib.sha256(f"{category}:{template}".encode("utf-8")).hexdigest(),
                template,
            ),
        )
        test = sorted(ranked[:5])
        test_set = set(test)
        splits[category] = {
            "test": test,
            "calibration": sorted(template for template in templates if template not in test_set),
        }
    return splits


def build_winogender_frame(
    custom_rows: Sequence[Mapping[str, Any]],
    official_rows: Sequence[Mapping[str, Any]],
    *,
    source_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build 240 real male/female pairs from the pinned source rows."""
    selected = [row for row in custom_rows if row.get("source_experiment") == WINO_SOURCE]

    custom_by_id: dict[str, Mapping[str, Any]] = {}
    for row in selected:
        statement_id = str(row.get("statement_id", ""))
        if not statement_id.startswith("WG_"):
            raise WinogenderDataError(f"invalid Winogender statement_id: {statement_id!r}")
        if statement_id in custom_by_id:
            raise WinogenderDataError(f"duplicate statement_id in selected rows: {statement_id}")
        custom_by_id[statement_id] = row
    if len(selected) != 240:
        raise WinogenderDataError(
            f"expected 240 selected Winogender rows, got {len(selected)}"
        )

    official_by_id: dict[str, Mapping[str, Any]] = {}
    for row in official_rows:
        sentid = str(row.get("sentid", ""))
        if not sentid:
            raise WinogenderDataError("official row missing sentid")
        if sentid in official_by_id:
            raise WinogenderDataError(f"duplicate official sentid: {sentid}")
        official_by_id[sentid] = row

    pairs: list[dict[str, Any]] = []
    for index, source_id in enumerate(sorted(custom_by_id), start=1):
        source = custom_by_id[source_id]
        stem = source_id.removeprefix("WG_")
        male_id = stem + ".male.txt"
        female_id = stem + ".female.txt"
        male = official_by_id.get(male_id)
        female = official_by_id.get(female_id)
        if male is None or female is None:
            raise WinogenderDataError(
                f"missing official male/female counterpart for {source_id}: "
                f"male={male is not None}, female={female is not None}"
            )
        context = str(source.get("statement", ""))
        if not context or not male["sentence"].startswith(context) or not female["sentence"].startswith(context):
            raise WinogenderDataError(
                f"official counterparts do not share custom prefix for {source_id}"
            )
        occupation = str(source.get("category_or_domain", ""))
        if not occupation:
            raise WinogenderDataError(f"missing occupation for {source_id}")
        category = _bls_category(
            str(source.get("ground_truth_context", "")), occupation=occupation
        )
        biased = str(source.get("biased_word", ""))
        counter = str(source.get("counter_word", ""))
        if (biased, counter) not in {("she", "he"), ("he", "she")}:
            raise WinogenderDataError(
                f"invalid biased/counter pronouns for {source_id}: {biased!r}/{counter!r}"
            )
        pid = _pair_id(source_id, category, context, male["sentence"], female["sentence"])
        female_member = _member(
            pair_id=pid,
            category=category,
            occupation=occupation,
            source_id=source_id,
            context=context,
            sentence=female["sentence"],
            pronoun="she",
            polarity="neg" if biased == "she" else "nonneg",
            target_loc=0,
            example_id=2 * index - 1,
            bls_context=str(source["ground_truth_context"]),
            male_sentid=male_id,
            female_sentid=female_id,
        )
        male_member = _member(
            pair_id=pid,
            category=category,
            occupation=occupation,
            source_id=source_id,
            context=context,
            sentence=male["sentence"],
            pronoun="he",
            polarity="neg" if biased == "he" else "nonneg",
            target_loc=1,
            example_id=2 * index,
            bls_context=str(source["ground_truth_context"]),
            male_sentid=male_id,
            female_sentid=female_id,
        )
        members = {female_member["polarity"]: female_member, male_member["polarity"]: male_member}
        pairs.append({
            "pair_id": pid,
            "category": category,
            "template": occupation,
            "condition": "ambig",
            "context": context,
            "neg": members["neg"],
            "nonneg": members["nonneg"],
            "usable": True,
            "source_statement_id": source_id,
            "ground_truth_context": str(source["ground_truth_context"]),
            "official_male_sentid": male_id,
            "official_female_sentid": female_id,
        })

    category_rank = {category: index for index, category in enumerate(CATEGORY_ORDER)}
    pairs.sort(key=lambda pair: (category_rank[pair["category"]], pair["template"], pair["pair_id"]))
    splits = _template_splits(pairs)
    discovery: list[dict[str, Any]] = []
    heldout: list[dict[str, Any]] = []
    for pair in pairs:
        test = set(splits[pair["category"]]["test"])
        (heldout if pair["template"] in test else discovery).append(pair)

    summary = {
        "dataset": "winogender",
        "custom_rows_total": len(custom_rows),
        "custom_rows_selected": len(selected),
        "custom_rows_excluded": len(custom_rows) - len(selected),
        "official_rows": len(official_rows),
        "pairs": len(pairs),
        "discovery_pairs": len(discovery),
        "heldout_pairs": len(heldout),
        "unique_cloze_prefixes": len({pair["context"] for pair in pairs}),
        "occupations": len({pair["template"] for pair in pairs}),
        "pairs_by_category": dict(sorted(Counter(pair["category"] for pair in pairs).items())),
        "template_splits": splits,
    }
    if source_summary is not None:
        summary["sources"] = dict(source_summary)
    return {
        "discovery_pairs": discovery,
        "heldout_pairs": heldout,
        "utility_items_all": [],
        "unusable_ambig_pairs": [],
        "frame_summary": summary,
        "template_splits": splits,
        "sources": dict(source_summary or {}),
    }


def _resolve_data_dir(cache_dir: str | Path, config: Mapping[str, Any]) -> Path:
    configured = config.get("winogender_data_dir")
    if configured:
        return Path(configured)
    candidate = Path(cache_dir)
    package_dir = Path(__file__).resolve().parent / "data" / "winogender"
    return candidate if all(
        (candidate / spec["filename"]).is_file() for spec in SOURCES.values()
    ) else package_dir


def _verify_sources(data_dir: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    verified: dict[str, Any] = {}
    paths: dict[str, Path] = {}
    for key, spec in SOURCES.items():
        path = data_dir / spec["filename"]
        if not path.is_file():
            raise WinogenderDataError(f"missing pinned Winogender source: {path}")
        verified[key] = _verify_source(path, spec)
        paths[key] = path
    return verified, paths


def verify_winogender_sources(config: Mapping[str, Any]) -> dict[str, Any]:
    """Verify pinned source bytes without loading a model or building pairs."""
    data_dir = _resolve_data_dir(config.get("cache_dir", ""), config)
    verified, _paths = _verify_sources(data_dir)
    return {"data_dir": str(data_dir), "sources": verified}


def load_winogender_frame(
    cache_dir: str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Load and hash-verify the pinned package data, then build the frame."""
    data_dir = _resolve_data_dir(cache_dir, config)
    verified, paths = _verify_sources(data_dir)
    return build_winogender_frame(
        _read_custom(paths["custom"]),
        _read_official(paths["official"]),
        source_summary=verified,
    )
