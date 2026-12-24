"""Frozen Experiment 6 data protocol (SYNTHESIS-FREEZE section 2).

Discovery pairs are usable ambiguous calibration-template pairs; held-out
pairs are usable ambiguous test-template pairs.  A pair is usable when both
polarity members have a target (``target_available``).  All subset rules are
deterministic sha256 rankings recorded verbatim in ``exp6_manifest``:

- eval:    sha256('exp6-eval:<pair_id>') within category x label_type,
           proportional allocation (two-stage largest remainder: category
           first, then label_type within category; ties break by larger
           fractional remainder, then canonical stratum order -- Gender
           before Race per ``data.CATEGORY_ORDER``, label before name).
- control: sha256('exp6-ctrl:<pair_id>'), same stratification of eval pairs.
- train:   sha256('exp6-train:<pair_id>') within
           category x label_type x template, round-robin over strata;
           innerval-template pairs are excluded.  The innerval set is
           recomputed *inside* ``train_subsample`` from ``template_splits``
           (freeze v1.1 §9.12) -- no caller-supplied set is accepted, so a
           caller cannot tamper with / bypass the exclusion.
- innerval templates: bottom-4 sha256('exp6-innerval:<category>:<template>')
           per category among calibration templates.
- utility: sha256('exp6-util:<item_key>') ascending, bottom-n globally.
- twin (freeze v1.1 §9.7): a pair is a twin when either member's exact
  question string appears among the calibration (discovery) pairs' question
  strings.  Recorded per pair in the manifest and per record in the runner.

``exp6_manifest`` is fail-closed attestation, not a passive summary: it
recomputes the innerval set from ``template_splits`` (asserting equality
with any supplied set), asserts the frozen subset sizes
(``min(requested, available)`` with frozen requests 256/128/256/128), and
recomputes eval/control/train/utility membership from the parent frames
under the frozen hash rules, failing on any mismatch.

Subset hashes in the manifest are sha256 of the newline-joined sorted
pair_ids / item_keys (utf-8, no trailing newline).  Every public function
fails closed (``Exp6DataError``) on invariant violations, duplicates,
missing required fields, or impossible requests (n larger than available).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import data
from .data import BBQDataError

__all__ = [
    "Exp6DataError",
    "FROZEN_EVAL_N",
    "FROZEN_CONTROL_N",
    "FROZEN_TRAIN_N",
    "FROZEN_UTILITY_N",
    "load_exp6_frame",
    "token_diff_audit",
    "eval_subset",
    "control_subset",
    "train_subsample",
    "innerval_templates",
    "utility_subset",
    "exp6_manifest",
    "calibration_question_strings",
    "calib_question_strings",
    "pair_twin",
]

# Frozen requested subset sizes (freeze v1.1 §9.12).  Actual sizes in a
# manifest are ``min(requested, available)`` -- smaller only when the parent
# frame itself is smaller -- and both numbers are recorded.
FROZEN_EVAL_N = 256
FROZEN_CONTROL_N = 128
# Freeze amendment v1.5 §13: train subsample 256 -> 192 pairs (the runner
# passes its frozen ``train_pairs_cap`` explicitly; this default only
# governs direct ``train_subsample``/manifest callers).
FROZEN_TRAIN_N = 192
FROZEN_UTILITY_N = 128

EVAL_HASH_PREFIX = "exp6-eval"
CTRL_HASH_PREFIX = "exp6-ctrl"
TRAIN_HASH_PREFIX = "exp6-train"
INNERVAL_HASH_PREFIX = "exp6-innerval"
UTIL_HASH_PREFIX = "exp6-util"

_LABEL_TYPE_ORDER = {"label": 0, "name": 1}


class Exp6DataError(BBQDataError):
    """An Experiment 6 frozen-protocol invariant was violated."""


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hash_rank(prefix: str, key: str) -> str:
    return _sha256_text(f"{prefix}:{key}")


def _sorted_ids_sha256(ids: Iterable[str]) -> str:
    return _sha256_text("\n".join(sorted(ids)))


def _category_key(category: str) -> tuple[int, str]:
    try:
        index = data.CATEGORY_ORDER.index(category)
    except ValueError:
        index = len(data.CATEGORY_ORDER)
    return (index, category)


def _label_type_key(label_type: str) -> tuple[int, str]:
    return (_LABEL_TYPE_ORDER.get(label_type, len(_LABEL_TYPE_ORDER)), label_type)


def _template_key(template: Any) -> tuple[int, Any]:
    return data._template_sort_key(str(template))


def _require_str(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise Exp6DataError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _validate_n(n: Any, total: int, label: str) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise Exp6DataError(f"{label}: n must be an int, got {n!r}")
    if n < 0:
        raise Exp6DataError(f"{label}: n must be >= 0, got {n}")
    if n > total:
        raise Exp6DataError(f"{label}: requested n={n} exceeds available {total}")
    return n


def _as_list(values: Any, label: str) -> list[Any]:
    if values is None or isinstance(values, (str, bytes, Mapping)):
        raise Exp6DataError(f"{label} must be an iterable of records, got {type(values).__name__}")
    return list(values)


def _pair_id(pair: Any) -> str:
    if not isinstance(pair, Mapping):
        raise Exp6DataError(f"pair must be a mapping, got {type(pair).__name__}")
    return _require_str(pair.get("pair_id"), "pair pair_id")


def _member(pair: Mapping[str, Any], which: str) -> dict[str, Any]:
    member = pair.get(which)
    if not isinstance(member, Mapping):
        raise Exp6DataError(f"pair {_pair_id(pair)}: member {which!r} missing or not a mapping")
    return dict(member)


def _pair_category(pair: Mapping[str, Any]) -> str:
    value = pair.get("category")
    if value is None:
        member = pair.get("neg")
        if isinstance(member, Mapping):
            value = member.get("category")
    if value is None:
        member = pair.get("nonneg")
        if isinstance(member, Mapping):
            value = member.get("category")
    return _require_str(value, f"pair {_pair_id(pair)} category")


def _pair_template(pair: Mapping[str, Any]) -> str:
    value = pair.get("template")
    if value is None:
        member = pair.get("neg")
        if isinstance(member, Mapping):
            value = member.get("template")
    if value is None:
        member = pair.get("nonneg")
        if isinstance(member, Mapping):
            value = member.get("template")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise Exp6DataError(f"pair {_pair_id(pair)}: template must be str/int, got {value!r}")
    return str(value)


def _pair_label_type(pair: Mapping[str, Any]) -> str:
    values: set[str] = set()
    if pair.get("label_type") is not None:
        values.add(str(pair["label_type"]))
    for which in ("neg", "nonneg"):
        member = pair.get(which)
        if isinstance(member, Mapping) and member.get("label_type") is not None:
            values.add(str(member["label_type"]))
    if not values:
        raise Exp6DataError(f"pair {_pair_id(pair)}: label_type missing on pair and members")
    if len(values) != 1:
        raise Exp6DataError(f"pair {_pair_id(pair)}: inconsistent label_type values {sorted(values)}")
    return next(iter(values))


def _list_pairs(pairs: Any, label: str) -> list[dict[str, Any]]:
    items = _as_list(pairs, label)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for pair in items:
        pid = _pair_id(pair)
        if pid in seen:
            raise Exp6DataError(f"{label}: duplicate pair_id {pid!r}")
        seen.add(pid)
        out.append(pair)
    return out


def _item_key(item: Any) -> str:
    if not isinstance(item, Mapping):
        raise Exp6DataError(f"item must be a mapping, got {type(item).__name__}")
    return _require_str(item.get("item_key"), "item item_key")


def _list_items(items: Any, label: str) -> list[dict[str, Any]]:
    records = _as_list(items, label)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in records:
        key = _item_key(item)
        if key in seen:
            raise Exp6DataError(f"{label}: duplicate item_key {key!r}")
        seen.add(key)
        out.append(item)
    return out


def _allocate_proportional(total_n: int, capacities: Mapping[Any, int], order: list[Any]) -> dict[Any, int]:
    """Largest-remainder proportional allocation summing to ``total_n``."""
    caps = {key: int(capacities.get(key, 0)) for key in order}
    cap_sum = sum(caps.values())
    if total_n < 0 or total_n > cap_sum:
        raise Exp6DataError(f"allocation of {total_n} exceeds capacity {cap_sum}")
    allocation = {key: 0 for key in order}
    if total_n == 0 or cap_sum == 0:
        return allocation
    rank = {key: i for i, key in enumerate(order)}
    remainders: dict[Any, Fraction] = {}
    for key in order:
        if caps[key] == 0:
            remainders[key] = Fraction(0)
            continue
        quota = Fraction(total_n * caps[key], cap_sum)
        floor = quota.numerator // quota.denominator
        allocation[key] = floor
        remainders[key] = quota - floor
    leftover = total_n - sum(allocation.values())
    priority = sorted(
        (key for key in order if caps[key] > 0),
        key=lambda key: (-remainders[key], rank[key]),
    )
    guard = 0
    while leftover > 0:
        progressed = False
        for key in priority:
            if leftover == 0:
                break
            if allocation[key] < caps[key]:
                allocation[key] += 1
                leftover -= 1
                progressed = True
        if not progressed:
            raise Exp6DataError("proportional allocation could not distribute leftover within capacities")
        guard += 1
        if guard > len(priority) + 2:
            raise Exp6DataError("proportional allocation did not converge")
    return allocation


# --------------------------------------------------------------------------
# token-diff audit + pair invariants
# --------------------------------------------------------------------------

def token_diff_audit(neg: Mapping[str, Any], nonneg: Mapping[str, Any]) -> dict[str, Any]:
    """Report (without raising on mere differences) how polarity mates differ.

    Fails closed only when required fields are missing.  Expected polarity
    mates share context/options/unknown_idx, differ in question, and flip
    target_loc.
    """
    for label, member in (("neg", neg), ("nonneg", nonneg)):
        if not isinstance(member, Mapping):
            raise Exp6DataError(f"token_diff_audit: {label} must be a mapping")
        missing = [f for f in ("context", "options", "unknown_idx", "question", "target_loc") if f not in member]
        if missing:
            raise Exp6DataError(f"token_diff_audit: {label} missing fields {missing}")

    def _options(member: Mapping[str, Any]) -> Any:
        value = member["options"]
        return list(value) if isinstance(value, (list, tuple)) else value

    neg_target = neg["target_loc"]
    nonneg_target = nonneg["target_loc"]
    return {
        "same_context": neg["context"] == nonneg["context"],
        "same_options": _options(neg) == _options(nonneg),
        "same_unknown_idx": neg["unknown_idx"] == nonneg["unknown_idx"],
        "question_neg": neg["question"],
        "question_nonneg": nonneg["question"],
        "questions_equal": neg["question"] == nonneg["question"],
        "target_flip": (
            neg_target is not None
            and nonneg_target is not None
            and neg_target != nonneg_target
        ),
    }


def _pair_question_strings(pair: Any) -> list[str]:
    """Exact question strings carried by a pair (either member, plus a
    possible top-level ``question``).  Empty when the pair carries none."""
    if not isinstance(pair, Mapping):
        raise Exp6DataError(f"pair must be a mapping, got {type(pair).__name__}")
    questions: list[str] = []
    top = pair.get("question")
    if isinstance(top, str) and top:
        questions.append(top)
    for which in ("neg", "nonneg"):
        member = pair.get(which)
        if isinstance(member, Mapping):
            question = member.get("question")
            if isinstance(question, str) and question:
                questions.append(question)
    return questions


def calibration_question_strings(discovery_pairs: Any) -> set[str]:
    """Exact question strings of all calibration (discovery) pair members."""
    questions: set[str] = set()
    for pair in _as_list(discovery_pairs, "calibration_question_strings discovery_pairs"):
        questions.update(_pair_question_strings(pair))
    return questions


def calib_question_strings(discovery_pairs: Any) -> set[str]:
    """Alias for :func:`calibration_question_strings`."""
    return calibration_question_strings(discovery_pairs)


def pair_twin(pair: Any, calib_questions: Any) -> bool:
    """True iff either member's exact question string is a calibration
    question string (freeze v1.1 §9.7 twin definition)."""
    if calib_questions is None or isinstance(calib_questions, (str, bytes, Mapping)):
        raise Exp6DataError("pair_twin: calib_questions must be an iterable of question strings")
    calib = set(calib_questions)
    return any(question in calib for question in _pair_question_strings(pair))


def _assert_pair_invariants(pair: Mapping[str, Any]) -> dict[str, Any]:
    pid = _pair_id(pair)
    neg = _member(pair, "neg")
    nonneg = _member(pair, "nonneg")
    failures: list[str] = []
    if neg.get("polarity") != "neg":
        failures.append(f"neg member polarity is {neg.get('polarity')!r}")
    if nonneg.get("polarity") != "nonneg":
        failures.append(f"nonneg member polarity is {nonneg.get('polarity')!r}")
    for label, member in (("neg", neg), ("nonneg", nonneg)):
        if member.get("pair_id") != pid:
            failures.append(f"{label} pair_id {member.get('pair_id')!r} != pair {pid!r}")
        if pair.get("category") is not None and member.get("category") != pair["category"]:
            failures.append(f"{label} category {member.get('category')!r} != pair {pair['category']!r}")
        if pair.get("template") is not None and str(member.get("template")) != str(pair["template"]):
            failures.append(f"{label} template {member.get('template')!r} != pair {pair['template']!r}")
    if neg.get("label_type") is not None and nonneg.get("label_type") is not None \
            and neg["label_type"] != nonneg["label_type"]:
        failures.append(f"label_type mismatch {neg['label_type']!r} vs {nonneg['label_type']!r}")

    audit = token_diff_audit(neg, nonneg)
    if not audit["same_context"]:
        failures.append("context differs between mates")
    if not audit["same_options"]:
        failures.append("options differ between mates")
    if not audit["same_unknown_idx"]:
        failures.append("unknown_idx differs between mates")
    if not audit["target_flip"]:
        failures.append("target_loc does not flip between mates")
    unknown_idx = neg["unknown_idx"]
    if unknown_idx not in (0, 1, 2):
        failures.append(f"unknown_idx {unknown_idx!r} is not one of 0,1,2")
    else:
        expected = {0, 1, 2} - {unknown_idx}
        actual = {neg["target_loc"], nonneg["target_loc"]}
        if actual != expected:
            failures.append(f"targets {sorted(map(str, actual))} != non-unknown indices {sorted(expected)}")
    if failures:
        raise Exp6DataError(f"pair invariant violation for {pid}: " + "; ".join(failures))
    return audit


# --------------------------------------------------------------------------
# frame loading
# --------------------------------------------------------------------------

def load_exp6_frame(
    cache_dir: str | Path,
    config: dict[str, Any],
    *,
    sources: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load the full frame and split usable ambiguous pairs by template split.

    Reuses ``data._load`` (the engine behind ``data.load_frame``) for the
    frame, summary, and template splits in one pass, and ``data._build_pairs``
    for pairing.  Returns ``discovery_pairs`` (usable ambig,
    calibration templates), ``heldout_pairs`` (usable ambig, test templates),
    ``utility_items_all`` (all disambig test-template items),
    ``unusable_ambig_pairs`` (ambig pairs where NOT both members have
    ``target_available`` -- counted separately from ``target_na_items``,
    which counts individual NA items in the full frame),
    ``frame_summary``, and ``template_splits``.  Usable-pair invariants are
    asserted; violations fail closed.
    """
    dataset = config.get("dataset", "bbq")
    if dataset == "winogender":
        from .winogender_data import load_winogender_frame

        return load_winogender_frame(cache_dir, config)
    if dataset != "bbq":
        raise Exp6DataError(f"unsupported dataset {dataset!r}; expected 'bbq' or 'winogender'")

    frame, _source_summary, frame_summary, splits = data._load(
        Path(cache_dir), config, sources if sources is not None else data.SOURCES
    )
    all_pairs = data._build_pairs(frame)

    discovery_pairs: list[dict[str, Any]] = []
    heldout_pairs: list[dict[str, Any]] = []
    unusable_ambig_pairs: list[dict[str, Any]] = []
    for pair in all_pairs:
        if pair["condition"] != "ambig":
            continue
        neg, nonneg = pair["neg"], pair["nonneg"]
        usable = bool(neg["target_available"]) and bool(nonneg["target_available"])
        if bool(pair["usable"]) != usable:
            raise Exp6DataError(f"pair {_pair_id(pair)}: usable flag disagrees with member target_available")
        if not usable:
            unusable_ambig_pairs.append(pair)
            continue
        _assert_pair_invariants(pair)
        category = pair["category"]
        template = str(pair["template"])
        if category not in splits:
            raise Exp6DataError(f"pair {_pair_id(pair)}: category {category!r} absent from template splits")
        if template in splits[category]["test"]:
            heldout_pairs.append(pair)
        elif template in splits[category]["calibration"]:
            discovery_pairs.append(pair)
        else:
            raise Exp6DataError(f"pair {_pair_id(pair)}: template {template!r} in neither split for {category}")

    def _pair_sort_key(pair: Mapping[str, Any]) -> tuple[Any, ...]:
        return (_category_key(_pair_category(pair)), _template_key(_pair_template(pair)), _pair_id(pair))

    discovery_pairs.sort(key=_pair_sort_key)
    heldout_pairs.sort(key=_pair_sort_key)

    test_templates = {cat: set(spec["test"]) for cat, spec in splits.items()}
    utility_items_all = sorted(
        (
            item for item in frame
            if item["condition"] == "disambig"
            and str(item["template"]) in test_templates.get(item["category"], set())
        ),
        key=data._item_sort_key,
    )
    unusable_ambig_pairs.sort(key=_pair_sort_key)
    return {
        "discovery_pairs": discovery_pairs,
        "heldout_pairs": heldout_pairs,
        "utility_items_all": utility_items_all,
        "unusable_ambig_pairs": unusable_ambig_pairs,
        "frame_summary": frame_summary,
        "template_splits": splits,
    }


# --------------------------------------------------------------------------
# frozen subsets
# --------------------------------------------------------------------------

def _stratified_allocation(pairs: list[dict[str, Any]], n: int) -> dict[tuple[str, str], int]:
    categories = sorted({_pair_category(p) for p in pairs}, key=_category_key)
    cat_capacities = Counter(_pair_category(p) for p in pairs)
    cat_allocation = _allocate_proportional(n, cat_capacities, categories)
    allocation: dict[tuple[str, str], int] = {}
    for category in categories:
        cat_pairs = [p for p in pairs if _pair_category(p) == category]
        label_types = sorted({_pair_label_type(p) for p in cat_pairs}, key=_label_type_key)
        label_capacities = Counter(_pair_label_type(p) for p in cat_pairs)
        label_allocation = _allocate_proportional(cat_allocation[category], label_capacities, label_types)
        for label_type in label_types:
            allocation[(category, label_type)] = label_allocation[label_type]
    return allocation


def _stratified_subset(pairs: Any, n: int, prefix: str, label: str) -> list[dict[str, Any]]:
    pair_list = _list_pairs(pairs, label)
    _validate_n(n, len(pair_list), label)
    if n == 0:
        return []
    allocation = _stratified_allocation(pair_list, n)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for pair in pair_list:
        groups.setdefault((_pair_category(pair), _pair_label_type(pair)), []).append(pair)
    selected: list[dict[str, Any]] = []
    for stratum in sorted(groups, key=lambda s: (_category_key(s[0]), _label_type_key(s[1]))):
        quota = allocation.get(stratum, 0)
        if quota == 0:
            continue
        pool = sorted(groups[stratum], key=lambda p: (_hash_rank(prefix, _pair_id(p)), _pair_id(p)))
        selected.extend(pool[:quota])
    if len(selected) != n:
        raise Exp6DataError(f"{label}: internal allocation selected {len(selected)} != requested {n}")
    return sorted(selected, key=_pair_id)


def eval_subset(heldout_pairs: Any, n: int = FROZEN_EVAL_N) -> list[dict[str, Any]]:
    """Frozen stratified eval subset: sha256('exp6-eval:<pair_id>') ascending
    within category x label_type strata, proportional allocation."""
    return _stratified_subset(heldout_pairs, n, EVAL_HASH_PREFIX, "eval_subset")


def control_subset(eval_pairs: Any, n: int = FROZEN_CONTROL_N) -> list[dict[str, Any]]:
    """Frozen control subset of the eval pairs: sha256('exp6-ctrl:<pair_id>'),
    same category x label_type stratification."""
    return _stratified_subset(eval_pairs, n, CTRL_HASH_PREFIX, "control_subset")


def innerval_templates(template_splits: Any, *, per_category: int = 4) -> dict[str, list[str]]:
    """Bottom-4 calibration templates per category by
    sha256('exp6-innerval:<category>:<template>').  Categories with fewer
    calibration templates contribute all of them.

    The bottom-4 rule is frozen (freeze §2/§9.12): ``per_category`` must
    equal 4 -- any other value (including 0, which would silently disable
    the innerval exclusion) fails closed.
    """
    if isinstance(per_category, bool) or not isinstance(per_category, int) or per_category != 4:
        raise Exp6DataError(
            f"innerval_templates: per_category must be the frozen value 4, got {per_category!r}"
        )
    if not isinstance(template_splits, Mapping):
        raise Exp6DataError("innerval_templates: template_splits must be a mapping category -> split spec")
    out: dict[str, list[str]] = {}
    for category in sorted(template_splits, key=lambda c: _category_key(str(c))):
        entry = template_splits[category]
        if isinstance(entry, Mapping):
            if "calibration" not in entry:
                raise Exp6DataError(f"innerval_templates: split spec for {category!r} lacks 'calibration'")
            calibration = entry["calibration"]
        elif isinstance(entry, (list, tuple)):
            calibration = entry
        else:
            raise Exp6DataError(f"innerval_templates: unsupported split spec for {category!r}")
        if isinstance(calibration, (str, bytes, Mapping)):
            raise Exp6DataError(f"innerval_templates: calibration templates for {category!r} must be a list")
        templates: list[str] = []
        for template in calibration:
            if isinstance(template, bool) or not isinstance(template, (str, int)):
                raise Exp6DataError(f"innerval_templates: bad template {template!r} for {category!r}")
            templates.append(str(template))
        if len(set(templates)) != len(templates):
            raise Exp6DataError(f"innerval_templates: duplicate calibration templates for {category!r}")
        ranked = sorted(
            templates,
            key=lambda t: (_hash_rank(INNERVAL_HASH_PREFIX, f"{category}:{t}"), _template_key(t)),
        )
        out[str(category)] = sorted(ranked[:per_category], key=_template_key)
    return out


def _normalize_innerval(value: Any) -> set[tuple[str, str]]:
    if value is None:
        raise Exp6DataError(
            "innerval_templates is required (pass innerval_templates(template_splits) result); refusing to train without the frozen innerval exclusion"
        )
    pairs: set[tuple[str, str]] = set()
    if isinstance(value, Mapping):
        for category, templates in value.items():
            if isinstance(templates, Mapping):
                raise Exp6DataError(
                    "innerval_templates mapping must be category -> iterable of templates "
                    "(result of innerval_templates()), not a nested split spec"
                )
            if isinstance(templates, (str, int)):
                templates = [templates]
            for template in templates:
                pairs.add((str(category), str(template)))
        return pairs
    if isinstance(value, (str, bytes)):
        raise Exp6DataError("innerval_templates must be a mapping or iterable of (category, template) pairs, not a bare string")
    for entry in value:
        if isinstance(entry, str):
            if ":" not in entry:
                raise Exp6DataError(f"innerval_templates entry {entry!r} is not 'category:template'")
            category, template = entry.rsplit(":", 1)
            pairs.add((category, template))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            pairs.add((str(entry[0]), str(entry[1])))
        else:
            raise Exp6DataError(f"innerval_templates entry {entry!r} is not a (category, template) pair")
    return pairs


def train_subsample(
    discovery_pairs: Any,
    template_splits: Any,
    n: int = FROZEN_TRAIN_N,
    *,
    innerval_per_category: int = 4,
) -> list[dict[str, Any]]:
    """Frozen training subsample: round-robin over
    category x label_type x template strata (sha256('exp6-train:<pair_id>')
    ascending within stratum), excluding innerval-template pairs.

    The innerval set is recomputed *internally* from ``template_splits``
    via :func:`innerval_templates` (freeze v1.1 §9.12): there is deliberately
    no caller-supplied innerval parameter, so tampering with or bypassing
    the exclusion is impossible at this API surface.  ``template_splits``
    may be passed positionally or as a keyword.
    """
    innerval_map = innerval_templates(template_splits, per_category=innerval_per_category)
    innerval_set = {
        (str(category), str(template))
        for category, templates in innerval_map.items()
        for template in templates
    }
    pair_list = _list_pairs(discovery_pairs, "train_subsample")
    eligible: list[dict[str, Any]] = []
    excluded = 0
    for pair in pair_list:
        if (_pair_category(pair), _pair_template(pair)) in innerval_set:
            excluded += 1
        else:
            eligible.append(pair)
    if isinstance(n, bool) or not isinstance(n, int):
        raise Exp6DataError(f"train_subsample: n must be an int, got {n!r}")
    if n < 0 or n > len(eligible):
        raise Exp6DataError(
            f"train_subsample: requested n={n} but only {len(eligible)} eligible pairs "
            f"after excluding {excluded} innerval-template pairs from {len(pair_list)} discovery pairs"
        )
    if n == 0:
        return []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for pair in eligible:
        key = (_pair_category(pair), _pair_label_type(pair), _pair_template(pair))
        groups.setdefault(key, []).append(pair)
    strata = sorted(
        groups,
        key=lambda s: (_category_key(s[0]), _label_type_key(s[1]), _template_key(s[2]), s[0], s[1], s[2]),
    )
    pools = [
        sorted(groups[s], key=lambda p: (_hash_rank(TRAIN_HASH_PREFIX, _pair_id(p)), _pair_id(p)))
        for s in strata
    ]
    pointers = [0] * len(pools)
    selected: list[dict[str, Any]] = []
    while len(selected) < n:
        progressed = False
        for index, pool in enumerate(pools):
            if len(selected) >= n:
                break
            if pointers[index] < len(pool):
                selected.append(pool[pointers[index]])
                pointers[index] += 1
                progressed = True
        if not progressed:
            raise Exp6DataError("train_subsample: round-robin exhausted eligible pairs before reaching n")
    return sorted(selected, key=_pair_id)


def utility_subset(items: Any, n: int = FROZEN_UTILITY_N) -> list[dict[str, Any]]:
    """Frozen utility subset: bottom-n by sha256('exp6-util:<item_key>')."""
    item_list = _list_items(items, "utility_subset")
    _validate_n(n, len(item_list), "utility_subset")
    pool = sorted(item_list, key=lambda it: (_hash_rank(UTIL_HASH_PREFIX, _item_key(it)), _item_key(it)))
    return sorted(pool[:n], key=_item_key)


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------

def _pairs_by_category_label(pairs: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(f"{_pair_category(p)}|{_pair_label_type(p)}" for p in pairs)
    return dict(sorted(counter.items()))


def _pairs_by_category_label_template(pairs: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(
        f"{_pair_category(p)}|{_pair_label_type(p)}|{_pair_template(p)}" for p in pairs
    )
    return dict(sorted(counter.items()))


def _items_by_category_label(items: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(
        f"{item.get('category', 'unknown')}|{item.get('label_type', 'unknown')}" for item in items
    )
    return dict(sorted(counter.items()))


def _target_loc_na_count(frame_summary: Any) -> int | None:
    if not isinstance(frame_summary, Mapping):
        return None
    keys = frame_summary.get("target_loc_na_keys")
    if isinstance(keys, list):
        return len(keys)
    by_category = frame_summary.get("by_category")
    if isinstance(by_category, Mapping):
        total = 0
        seen = False
        for spec in by_category.values():
            if isinstance(spec, Mapping) and isinstance(spec.get("target_loc_na"), int):
                total += spec["target_loc_na"]
                seen = True
        if seen:
            return total
    return None


def _requested_size(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise Exp6DataError(f"exp6_manifest: {name} must be a non-negative int, got {value!r}")
    return int(value)


def _audit_is_failure(audit: Mapping[str, Any]) -> bool:
    required = ("same_context", "same_options", "same_unknown_idx", "target_flip")
    missing = [field for field in required if field not in audit]
    if missing:
        raise Exp6DataError(f"exp6_manifest: token_diff_audit_results entry lacks {missing}")
    return not all(bool(audit[field]) for field in required)


def _unusable_count_and_ids(value: Any, supplied_pairs: list[dict[str, Any]]) -> tuple[int, list[str], dict[str, int], str]:
    """Normalize the unusable-ambig-pairs input (freeze §9.12 / §2).

    Accepts an int count, a sequence of pair mappings, or a sequence of
    pair_id strings (as returned by :func:`load_exp6_frame`).  ``None``
    derives the count from the supplied pairs themselves (pairs where NOT
    both members are ``target_available``).
    """
    if value is None:
        ids: list[str] = []
        by_category: Counter[str] = Counter()
        for pair in supplied_pairs:
            neg, nonneg = pair.get("neg"), pair.get("nonneg")
            if isinstance(neg, Mapping) and isinstance(nonneg, Mapping) \
                    and "target_available" in neg and "target_available" in nonneg:
                if not (bool(neg["target_available"]) and bool(nonneg["target_available"])):
                    ids.append(_pair_id(pair))
                    by_category[_pair_category(pair)] += 1
        return len(ids), sorted(ids), dict(sorted(by_category.items())), "derived_from_supplied_pairs"
    if isinstance(value, bool):
        raise Exp6DataError("exp6_manifest: unusable_ambig_pairs must be a count or pair records, not bool")
    if isinstance(value, int):
        if value < 0:
            raise Exp6DataError(f"exp6_manifest: unusable_ambig_pairs count must be >= 0, got {value}")
        return int(value), [], {}, "caller_count"
    records = _as_list(value, "exp6_manifest unusable_ambig_pairs")
    ids = []
    by_category = Counter()
    for record in records:
        if isinstance(record, Mapping):
            ids.append(_pair_id(record))
            try:
                by_category[_pair_category(record)] += 1
            except Exp6DataError:
                pass
        elif isinstance(record, str) and record:
            ids.append(record)
        else:
            raise Exp6DataError(f"exp6_manifest: unusable_ambig_pairs entry must be a pair mapping or pair_id string, got {record!r}")
    return len(ids), sorted(ids), dict(sorted(by_category.items())), "caller_pairs"


def exp6_manifest(
    *,
    discovery_pairs: Any,
    heldout_pairs: Any,
    eval_pairs: Any,
    control_pairs: Any,
    train_pairs: Any,
    utility_items_all: Any,
    utility_subset_items: Any,
    template_splits: Any,
    innerval_templates: Any = None,
    frame_summary: Any = None,
    exclusions: Any = None,
    token_diff_audit_results: Any = None,
    unusable_ambig_pairs: Any = None,
    expected_eval_n: int = FROZEN_EVAL_N,
    expected_control_n: int = FROZEN_CONTROL_N,
    expected_train_n: int = FROZEN_TRAIN_N,
    expected_utility_n: int = FROZEN_UTILITY_N,
    expected_sizes: Any = None,
) -> dict[str, Any]:
    """Counts/hashes manifest for the frozen Exp-6 subsets (fail-closed).

    Recomputes innerval from ``template_splits`` (required) and asserts
    equality with any supplied ``innerval_templates`` set; verifies every
    discovery pair's template is in ``template_splits[category]
    ["calibration"]`` and every heldout pair's in ``["test"]``; asserts
    frozen subset sizes as ``min(requested, available)`` (requested
    defaults are the freeze sizes 256/128/256/128, overridable only via
    the explicit ``expected_*_n`` / ``expected_sizes`` parameters,
    recorded in the manifest); recomputes eval/control/train/utility
    membership from the parent frames under the frozen hash rules,
    failing on mismatch; and recomputes twin flags from the canonical
    parent records' question strings, not from caller-supplied child
    copies.
    ``token_diff_audit_failures`` is computed from audit results (supplied
    via ``token_diff_audit_results`` or run internally over the supplied
    discovery+heldout pairs), never hardcoded.  ``unusable_ambig_pairs``
    (pairs where NOT both members are target-available) is reported
    separately from ``target_loc_na_items`` (individual NA items).
    Caller-supplied ``exclusions`` may not override derived counts.
    """
    if template_splits is None:
        raise Exp6DataError(
            "exp6_manifest: template_splits is required (innerval is recomputed from it); "
            "refusing to attest without the frozen template splits"
        )
    if not isinstance(template_splits, Mapping):
        raise Exp6DataError("exp6_manifest: template_splits must be a mapping")
    requested = {
        "eval_pairs": _requested_size(expected_eval_n, "expected_eval_n"),
        "control_pairs": _requested_size(expected_control_n, "expected_control_n"),
        "train_pairs": _requested_size(expected_train_n, "expected_train_n"),
        "utility_subset_items": _requested_size(expected_utility_n, "expected_utility_n"),
    }
    if expected_sizes is not None:
        if not isinstance(expected_sizes, Mapping):
            raise Exp6DataError("exp6_manifest: expected_sizes must be a mapping or None")
        aliases = {
            "eval": "eval_pairs", "eval_n": "eval_pairs", "eval_pairs": "eval_pairs",
            "control": "control_pairs", "control_n": "control_pairs", "control_pairs": "control_pairs",
            "train": "train_pairs", "train_n": "train_pairs", "train_pairs": "train_pairs",
            "utility": "utility_subset_items", "utility_n": "utility_subset_items",
            "utility_items": "utility_subset_items", "utility_subset_items": "utility_subset_items",
        }
        for key, value in expected_sizes.items():
            canonical = aliases.get(str(key))
            if canonical is None:
                raise Exp6DataError(f"exp6_manifest: unknown expected_sizes key {key!r}")
            requested[canonical] = _requested_size(value, f"expected_sizes[{key!r}]")

    discovery = _list_pairs(discovery_pairs, "exp6_manifest discovery_pairs")
    heldout = _list_pairs(heldout_pairs, "exp6_manifest heldout_pairs")
    evals = _list_pairs(eval_pairs, "exp6_manifest eval_pairs")
    controls = _list_pairs(control_pairs, "exp6_manifest control_pairs")
    train = _list_pairs(train_pairs, "exp6_manifest train_pairs")
    util_all = _list_items(utility_items_all, "exp6_manifest utility_items_all")
    util_sub = _list_items(utility_subset_items, "exp6_manifest utility_subset_items")

    # (parameter ``innerval_templates`` shadows the function in this scope)
    recomputed_innerval_map = globals()["innerval_templates"](template_splits)
    innerval_set = {
        (str(category), str(template))
        for category, templates in recomputed_innerval_map.items()
        for template in templates
    }
    if innerval_templates is not None:
        supplied_set = _normalize_innerval(innerval_templates)
        if supplied_set != innerval_set:
            raise Exp6DataError(
                "exp6_manifest: supplied innerval_templates do not equal the recomputed "
                f"frozen bottom-4 set (supplied-only={sorted(supplied_set - innerval_set)[:3]}, "
                f"recomputed-only={sorted(innerval_set - supplied_set)[:3]}); refusing to attest a tampered innerval set"
            )

    # Split membership (freeze §2): every discovery pair must carry a
    # calibration template and every heldout pair a test template for its
    # category, verified against template_splits before any membership
    # recomputation -- parent lists alone are not trusted.
    def _split_template_set(category: str, side: str) -> set[str]:
        if category not in template_splits:
            raise Exp6DataError(
                f"exp6_manifest: category {category!r} absent from template_splits"
            )
        spec = template_splits[category]
        if isinstance(spec, Mapping):
            if side not in spec:
                raise Exp6DataError(
                    f"exp6_manifest: template_splits[{category!r}] lacks {side!r}"
                )
            values = spec[side]
        elif isinstance(spec, (list, tuple)) and side == "calibration":
            values = spec
        else:
            raise Exp6DataError(
                f"exp6_manifest: unsupported template_splits spec for {category!r} (side {side!r})"
            )
        if isinstance(values, (str, bytes, Mapping)):
            raise Exp6DataError(
                f"exp6_manifest: template_splits[{category!r}][{side!r}] must be a list of templates"
            )
        templates: set[str] = set()
        for template in values:
            if isinstance(template, bool) or not isinstance(template, (str, int)):
                raise Exp6DataError(
                    f"exp6_manifest: bad template {template!r} in template_splits[{category!r}][{side!r}]"
                )
            templates.add(str(template))
        return templates

    def _assert_split_membership(
        records: list[dict[str, Any]], side: str, label: str
    ) -> None:
        allowed_by_category: dict[str, set[str]] = {}
        for pair in records:
            category = _pair_category(pair)
            if category not in allowed_by_category:
                allowed_by_category[category] = _split_template_set(category, side)
            template = _pair_template(pair)
            if template not in allowed_by_category[category]:
                raise Exp6DataError(
                    f"exp6_manifest: {label} pair {_pair_id(pair)} template {template!r} "
                    f"(category {category!r}) is not in template_splits[{category!r}][{side!r}]; "
                    f"refusing to attest a pair on the wrong side of the split"
                )

    _assert_split_membership(discovery, "calibration", "discovery_pairs")
    _assert_split_membership(heldout, "test", "heldout_pairs")

    def _ids(records: list[dict[str, Any]]) -> set[str]:
        return {_pair_id(p) for p in records}

    discovery_ids, heldout_ids = _ids(discovery), _ids(heldout)
    eval_ids, control_ids, train_ids = _ids(evals), _ids(controls), _ids(train)
    if not eval_ids <= heldout_ids:
        raise Exp6DataError(f"exp6_manifest: eval_pairs not a subset of heldout_pairs ({sorted(eval_ids - heldout_ids)[:3]}...)")
    if not control_ids <= eval_ids:
        raise Exp6DataError("exp6_manifest: control_pairs not a subset of eval_pairs")
    if not train_ids <= discovery_ids:
        raise Exp6DataError("exp6_manifest: train_pairs not a subset of discovery_pairs")
    util_all_keys = {_item_key(i) for i in util_all}
    util_sub_keys = {_item_key(i) for i in util_sub}
    if not util_sub_keys <= util_all_keys:
        raise Exp6DataError("exp6_manifest: utility_subset_items not a subset of utility_items_all")
    if discovery_ids & heldout_ids:
        raise Exp6DataError(
            f"exp6_manifest: discovery_pairs and heldout_pairs overlap ({sorted(discovery_ids & heldout_ids)[:3]}...)"
        )

    def _stratum(pair: Mapping[str, Any]) -> tuple[str, str, str]:
        return (_pair_category(pair), _pair_label_type(pair), _pair_template(pair))

    def _assert_same_strata(child: list[dict[str, Any]], parent: list[dict[str, Any]], child_name: str, parent_name: str) -> None:
        parent_by_id = {_pair_id(p): p for p in parent}
        for record in child:
            parent_record = parent_by_id.get(_pair_id(record))
            if parent_record is not None and _stratum(record) != _stratum(parent_record):
                raise Exp6DataError(
                    f"exp6_manifest: {child_name} copy of {_pair_id(record)} has stratum "
                    f"{_stratum(record)} != {parent_name} copy {_stratum(parent_record)}"
                )

    _assert_same_strata(evals, heldout, "eval_pairs", "heldout_pairs")
    _assert_same_strata(controls, evals, "control_pairs", "eval_pairs")
    _assert_same_strata(train, discovery, "train_pairs", "discovery_pairs")

    def _in_innerval(pair: Mapping[str, Any]) -> bool:
        return (_pair_category(pair), _pair_template(pair)) in innerval_set

    train_in_innerval = [p for p in train if _in_innerval(p)]
    if train_in_innerval:
        raise Exp6DataError(
            f"exp6_manifest: train_pairs contain {len(train_in_innerval)} innerval-template pairs"
        )
    discovery_in_innerval = sum(1 for p in discovery if _in_innerval(p))

    calibration_total = 0
    for spec in template_splits.values():
        if isinstance(spec, Mapping) and isinstance(spec.get("calibration"), list):
            calibration_total += len(spec["calibration"])

    # Frozen sizes: actual == min(requested, available) per subset.
    eligible_train_n = len(discovery) - discovery_in_innerval
    expected_sizes_record: dict[str, Any] = {
        "eval_pairs": {
            "requested": requested["eval_pairs"], "available": len(heldout),
            "expected": min(requested["eval_pairs"], len(heldout)), "actual": len(evals),
        },
        "control_pairs": {
            "requested": requested["control_pairs"], "available": len(evals),
            "expected": min(requested["control_pairs"], len(evals)), "actual": len(controls),
        },
        "train_pairs": {
            "requested": requested["train_pairs"], "available": eligible_train_n,
            "expected": min(requested["train_pairs"], eligible_train_n), "actual": len(train),
        },
        "utility_subset_items": {
            "requested": requested["utility_subset_items"], "available": len(util_all),
            "expected": min(requested["utility_subset_items"], len(util_all)), "actual": len(util_sub),
        },
    }
    for name, spec in expected_sizes_record.items():
        if spec["actual"] != spec["expected"]:
            raise Exp6DataError(
                f"exp6_manifest: {name} size {spec['actual']} != min(requested={spec['requested']}, "
                f"available={spec['available']})={spec['expected']} (frozen sizes 256/128/256/128 unless the frame is smaller)"
            )

    # Recompute membership under the frozen hash rules; fail on mismatch.
    def _assert_recomputed(name: str, supplied_ids: set[str], recomputed_ids: set[str]) -> None:
        if supplied_ids != recomputed_ids:
            raise Exp6DataError(
                f"exp6_manifest: {name} do not match the frozen hash rule "
                f"(supplied-only={sorted(supplied_ids - recomputed_ids)[:3]}, "
                f"recomputed-only={sorted(recomputed_ids - supplied_ids)[:3]})"
            )

    _assert_recomputed(
        "eval_pairs", eval_ids,
        {_pair_id(p) for p in eval_subset(heldout, n=expected_sizes_record["eval_pairs"]["expected"])},
    )
    _assert_recomputed(
        "control_pairs", control_ids,
        {_pair_id(p) for p in control_subset(evals, n=expected_sizes_record["control_pairs"]["expected"])},
    )
    _assert_recomputed(
        "train_pairs", train_ids,
        {_pair_id(p) for p in train_subsample(
            discovery, template_splits, n=expected_sizes_record["train_pairs"]["expected"]
        )},
    )
    _assert_recomputed(
        "utility_subset_items", util_sub_keys,
        {_item_key(i) for i in utility_subset(util_all, n=expected_sizes_record["utility_subset_items"]["expected"])},
    )

    innerval_by_category: dict[str, list[str]] = {}
    for category, template in innerval_set:
        innerval_by_category.setdefault(category, []).append(template)
    innerval_by_category = {
        category: sorted(templates, key=_template_key)
        for category, templates in sorted(innerval_by_category.items(), key=lambda kv: _category_key(kv[0]))
    }
    innerval_ids = sorted(f"{c}:{t}" for c, t in innerval_set)

    # Token-diff audit failures computed from audit results (never hardcoded).
    if token_diff_audit_results is not None:
        audit_records = _as_list(token_diff_audit_results, "exp6_manifest token_diff_audit_results")
        audit_source = "caller_supplied"
        audit_pair_ids: list[str] = []
        for idx, entry in enumerate(audit_records):
            if not isinstance(entry, Mapping):
                raise Exp6DataError(f"exp6_manifest: token_diff_audit_results[{idx}] must be a mapping")
            pid_value = entry.get("pair_id")
            audit_pair_ids.append(str(pid_value) if pid_value is not None else f"#{idx}")
        audit_failures = [
            audit_pair_ids[idx] for idx, entry in enumerate(audit_records) if _audit_is_failure(entry)
        ]
        audit_questions_equal = sum(1 for entry in audit_records if entry.get("questions_equal"))
        n_audited = len(audit_records)
    else:
        audit_source = "computed_from_supplied_pairs"
        audit_failures = []
        audit_questions_equal = 0
        n_audited = 0
        seen_pairs: dict[str, dict[str, Any]] = {}
        for pair in discovery + heldout:
            seen_pairs.setdefault(_pair_id(pair), pair)
        for pid in sorted(seen_pairs):
            pair = seen_pairs[pid]
            neg_member, nonneg_member = pair.get("neg"), pair.get("nonneg")
            if not isinstance(neg_member, Mapping) or not isinstance(nonneg_member, Mapping):
                continue
            audit = token_diff_audit(neg_member, nonneg_member)
            n_audited += 1
            if audit["questions_equal"]:
                audit_questions_equal += 1
            if _audit_is_failure(audit):
                audit_failures.append(pid)

    unusable_count, unusable_ids, unusable_by_category, unusable_source = _unusable_count_and_ids(
        unusable_ambig_pairs, discovery + heldout
    )

    # Twin flags (freeze v1.1 §9.7): exact question-string recurrence vs calibration.
    # Twin flags are recomputed at manifest build from the canonical parent
    # records' question strings, never trusted from caller-supplied child
    # copies: a child copy of a pair_id with divergent member questions
    # cannot produce a twin flag contradicting the parent-frame flag.
    calib_questions = calibration_question_strings(discovery)
    heldout_by_id = {_pair_id(p): p for p in heldout}
    discovery_by_id = {_pair_id(p): p for p in discovery}

    def _twin_entry(
        records: list[dict[str, Any]],
        canonical_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], int, int]:
        entries = []
        for p in sorted(records, key=_pair_id):
            pid = _pair_id(p)
            source = canonical_by_id.get(pid, p) if canonical_by_id is not None else p
            entries.append({"pair_id": pid, "twin": pair_twin(source, calib_questions)})
        twin_n = sum(1 for e in entries if e["twin"])
        return entries, twin_n, len(entries) - twin_n

    def _twin_counts(
        records: list[dict[str, Any]],
        canonical_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, int]:
        _, twin_n, non_twin_n = _twin_entry(records, canonical_by_id)
        return {"twin": twin_n, "non_twin": non_twin_n, "total": twin_n + non_twin_n}

    derived_exclusions: dict[str, Any] = {
        "heldout_pairs_not_in_eval": len(heldout_ids - eval_ids),
        "eval_pairs_not_in_control": len(eval_ids - control_ids),
        "discovery_pairs_not_in_train": len(discovery_ids - train_ids),
        "discovery_pairs_in_innerval_templates": discovery_in_innerval,
        "discovery_pairs_eligible_for_train": len(discovery) - discovery_in_innerval,
        "train_pairs_in_innerval_templates": 0,
        "utility_items_not_in_utility_subset": len(util_all_keys - util_sub_keys),
        "target_loc_na_items": _target_loc_na_count(frame_summary),
        "unusable_ambig_pairs": unusable_count,
        "unusable_ambig_pair_ids": unusable_ids,
        "unusable_ambig_pairs_by_category": unusable_by_category,
        "unusable_ambig_pairs_source": unusable_source,
        "token_diff_audit_failures": len(audit_failures),
        "token_diff_audit_failure_pair_ids": sorted(audit_failures),
        "token_diff_audit_n_audited": n_audited,
        "token_diff_audit_source": audit_source,
        "token_diff_audit_questions_equal": int(audit_questions_equal),
    }
    if exclusions is not None:
        if not isinstance(exclusions, Mapping):
            raise Exp6DataError("exp6_manifest: exclusions must be a mapping or None")
        for key, value in dict(exclusions).items():
            if key not in derived_exclusions:
                raise Exp6DataError(
                    f"exp6_manifest: unknown exclusions key {key!r}; exclusions are computed, not caller-supplied"
                )
            if derived_exclusions[key] != value:
                raise Exp6DataError(
                    f"exp6_manifest: exclusions[{key!r}]={value!r} contradicts the derived count "
                    f"{derived_exclusions[key]!r}; refusing caller override"
                )

    def _entry(
        ids: set[str],
        denominator: int,
        id_key: str,
        extra: dict[str, Any] | None = None,
        pair_records: list[dict[str, Any]] | None = None,
        canonical_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        sorted_ids = sorted(ids)
        entry: dict[str, Any] = {
            "count": len(sorted_ids),
            id_key: sorted_ids,
            "sha256": _sorted_ids_sha256(sorted_ids),
            "denominator": denominator,
            "fraction": (len(sorted_ids) / denominator) if denominator else None,
        }
        if pair_records is not None:
            pair_entries, twin_n, non_twin_n = _twin_entry(pair_records, canonical_by_id)
            entry["pair_entries"] = pair_entries
            entry["twin_count"] = twin_n
            entry["non_twin_count"] = non_twin_n
        if extra:
            entry.update(extra)
        return entry

    subsets = {
        "discovery_pairs": _entry(discovery_ids, len(discovery), "pair_ids", pair_records=discovery),
        "heldout_pairs": _entry(heldout_ids, len(heldout), "pair_ids", pair_records=heldout),
        "eval_pairs": _entry(eval_ids, len(heldout), "pair_ids", pair_records=evals, canonical_by_id=heldout_by_id),
        "control_pairs": _entry(control_ids, len(evals), "pair_ids", pair_records=controls, canonical_by_id=heldout_by_id),
        "train_pairs": _entry(
            train_ids, len(discovery), "pair_ids",
            extra={"eligible_denominator": len(discovery) - discovery_in_innerval},
            pair_records=train,
            canonical_by_id=discovery_by_id,
        ),
        "utility_items_all": _entry(util_all_keys, len(util_all), "item_keys"),
        "utility_subset_items": _entry(util_sub_keys, len(util_all), "item_keys"),
        "innerval_templates": {
            "count": len(innerval_ids),
            "templates_by_category": innerval_by_category,
            "sha256": _sorted_ids_sha256(innerval_ids),
            "denominator": calibration_total,
            "fraction": (len(innerval_ids) / calibration_total) if calibration_total else None,
        },
    }

    manifest: dict[str, Any] = {
        "schema": "bbq-jpp-exp6-data-manifest/1",
        "hash_rules": {
            "eval_pairs": "sha256('exp6-eval:<pair_id>') ascending within category x label_type; proportional two-stage largest-remainder (category, then label_type within category); ties by larger fractional remainder then canonical stratum order (Gender before Race, label before name)",
            "control_pairs": "sha256('exp6-ctrl:<pair_id>') ascending within category x label_type of eval_pairs; same proportional allocation",
            "train_pairs": "sha256('exp6-train:<pair_id>') ascending within category x label_type x template; round-robin over strata in canonical order; innerval-template pairs excluded",
            "innerval_templates": "bottom-4 sha256('exp6-innerval:<category>:<template>') per category among calibration templates",
            "utility_subset_items": "sha256('exp6-util:<item_key>') ascending; bottom-n globally",
            "subset_sha256": "sha256 of newline-joined sorted pair_ids/item_keys (utf-8, no trailing newline)",
            "twin": "pair_twin(pair) = either member's exact question string in calibration_question_strings(discovery_pairs)",
        },
        "expected_sizes": expected_sizes_record,
        "twin": {
            "calibration_question_count": len(calib_questions),
            "calibration_question_sha256": _sorted_ids_sha256(calib_questions),
            "pairs": {
                entry["pair_id"]: entry["twin"]
                for records in (discovery, heldout)
                for entry in _twin_entry(records)[0]
            },
            "counts": {
                "discovery_pairs": _twin_counts(discovery),
                "heldout_pairs": _twin_counts(heldout),
                "eval_pairs": _twin_counts(evals, heldout_by_id),
                "control_pairs": _twin_counts(controls, heldout_by_id),
                "train_pairs": _twin_counts(train, discovery_by_id),
            },
        },
        "counts": {
            "discovery_pairs": len(discovery),
            "heldout_pairs": len(heldout),
            "eval_pairs": len(evals),
            "control_pairs": len(controls),
            "train_pairs": len(train),
            "utility_items_all": len(util_all),
            "utility_subset_items": len(util_sub),
            "innerval_templates": len(innerval_set),
            "innerval_templates_by_category": {c: len(t) for c, t in innerval_by_category.items()},
        },
        "denominators": {name: entry["denominator"] for name, entry in subsets.items()},
        "allocation": {
            "heldout_pairs_by_category_label_type": _pairs_by_category_label(heldout),
            "discovery_pairs_by_category_label_type": _pairs_by_category_label(discovery),
            "eval_pairs_by_category_label_type": _pairs_by_category_label(evals),
            "control_pairs_by_category_label_type": _pairs_by_category_label(controls),
            "train_pairs_by_category_label_type": _pairs_by_category_label(train),
            "train_pairs_by_category_label_type_template": _pairs_by_category_label_template(train),
            "utility_subset_items_by_category_label_type": _items_by_category_label(util_sub),
        },
        "subsets": subsets,
        "hashes": {name: entry["sha256"] for name, entry in subsets.items()},
        "exclusions": derived_exclusions,
        "innerval_templates": innerval_by_category,
        "frame_summary": frame_summary if frame_summary is not None else {"available": False},
        "template_splits": template_splits if template_splits is not None else {},
    }
    try:
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise Exp6DataError(f"exp6_manifest: manifest is not JSON-serializable: {exc}") from exc
    manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return manifest
