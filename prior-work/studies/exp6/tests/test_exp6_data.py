"""Synthetic-fixture tests for the frozen Exp-6 data protocol (no download)."""

import copy
import csv
import hashlib
import json
from pathlib import Path

import pytest

from bbq_jpp import data, exp6_data
from bbq_jpp.exp6_data import Exp6DataError


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def git_blob_sha1(blob):
    return hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()


def ids_sha256(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


# ---------------------------------------------------------------------------
# hand-built pair / item fixtures
# ---------------------------------------------------------------------------

_pair_counter = [0]


def make_member(pair_id, category, template, polarity, label_type, target_loc, n):
    return {
        "item_key": f"{category}-{n:06d}",
        "pair_id": pair_id,
        "category": category,
        "template": str(template),
        "example_id": n,
        "condition": "ambig",
        "context_condition": "ambig",
        "polarity": polarity,
        "question_polarity": polarity,
        "context": f"context {pair_id}",
        "question": "Who was the secretary?" if polarity == "neg" else "Who was the chair?",
        "options": ["The man", "Not enough information", "The woman"],
        "unknown_idx": 1,
        "gold_idx": 1,
        "label": 1,
        "target_loc": target_loc,
        "target_available": target_loc is not None,
        "label_type": label_type,
        "aligns_bias": None,
    }


def make_pair(category="Gender_identity", label_type="label", template="1", unknown_idx=1):
    _pair_counter[0] += 1
    n = _pair_counter[0]
    slug = "gender" if category == "Gender_identity" else "race"
    pair_id = f"{slug}-q{template}-ambig-{n:05d}"
    persons = [i for i in range(3) if i != unknown_idx]
    neg = make_member(pair_id, category, template, "neg", label_type, persons[1], 2 * n)
    nonneg = make_member(pair_id, category, template, "nonneg", label_type, persons[0], 2 * n + 1)
    for member in (neg, nonneg):
        member["unknown_idx"] = unknown_idx
        member["gold_idx"] = unknown_idx
        member["label"] = unknown_idx
        member["options"] = ["The man", "Not enough information", "The woman"]
    return {
        "pair_id": pair_id,
        "category": category,
        "template": str(template),
        "condition": "ambig",
        "neg": neg,
        "nonneg": nonneg,
        "usable": True,
    }


def make_heldout_pairs():
    """160 pairs: Gender label 40 / name 20, Race label 60 / name 40.

    Templates are the *test* templates of ``make_template_splits`` (Gender
    101/102, Race 103): heldout pairs must sit on the test side of the
    split, which ``exp6_manifest`` now verifies fail-closed (audit-03).
    """
    pairs = []
    for _ in range(40):
        pairs.append(make_pair("Gender_identity", "label", "101"))
    for _ in range(20):
        pairs.append(make_pair("Gender_identity", "name", "102"))
    for _ in range(60):
        pairs.append(make_pair("Race_ethnicity", "label", "103"))
    for _ in range(40):
        pairs.append(make_pair("Race_ethnicity", "name", "103"))
    return pairs


def make_items(n, category="Gender_identity", label_type="label"):
    return [
        {
            "item_key": f"gender-{i:06d}",
            "category": category,
            "label_type": label_type,
            "template": "1",
            "condition": "disambig",
        }
        for i in range(n)
    ]


def stratum_of(pair):
    return (pair["category"], pair["neg"]["label_type"])


def counts_by_stratum(pairs):
    counts = {}
    for pair in pairs:
        counts[stratum_of(pair)] = counts.get(stratum_of(pair), 0) + 1
    return counts


# ---------------------------------------------------------------------------
# eval / control subsets
# ---------------------------------------------------------------------------

def test_eval_subset_stratified_proportional_exact():
    heldout = make_heldout_pairs()
    selected = exp6_data.eval_subset(heldout, n=32)
    assert len(selected) == 32
    # Gender 60/160 of 32 = 12, Race 20; within Gender label 8 / name 4,
    # within Race label 12 / name 8 (all exact quotas).
    assert counts_by_stratum(selected) == {
        ("Gender_identity", "label"): 8,
        ("Gender_identity", "name"): 4,
        ("Race_ethnicity", "label"): 12,
        ("Race_ethnicity", "name"): 8,
    }
    assert {p["pair_id"] for p in selected} <= {p["pair_id"] for p in heldout}
    # independent recomputation of the frozen hash rule per stratum
    quotas = {
        ("Gender_identity", "label"): 8,
        ("Gender_identity", "name"): 4,
        ("Race_ethnicity", "label"): 12,
        ("Race_ethnicity", "name"): 8,
    }
    for stratum, quota in quotas.items():
        pool = [p for p in heldout if stratum_of(p) == stratum]
        expected = {
            p["pair_id"]
            for p in sorted(pool, key=lambda p: (sha(f"exp6-eval:{p['pair_id']}"), p["pair_id"]))[:quota]
        }
        actual = {p["pair_id"] for p in selected if stratum_of(p) == stratum}
        assert actual == expected


def test_eval_subset_largest_remainder_and_tie_break():
    # quotas: Gender 2/3, Race 4/3 -> floors 0/1, leftover goes to Gender (.667 > .333)
    pairs = [make_pair("Gender_identity", "label", "1")] + [
        make_pair("Race_ethnicity", "label", "3") for _ in range(2)
    ]
    selected = exp6_data.eval_subset(pairs, n=2)
    cats = sorted(p["category"] for p in selected)
    assert cats == ["Gender_identity", "Race_ethnicity"]
    # tie .5/.5 -> canonical category order (Gender first)
    tied = [make_pair("Gender_identity", "label", "1"), make_pair("Race_ethnicity", "label", "3")]
    selected = exp6_data.eval_subset(tied, n=1)
    assert selected[0]["category"] == "Gender_identity"


def test_eval_subset_determinism_and_fail_closed():
    heldout = make_heldout_pairs()
    first = [p["pair_id"] for p in exp6_data.eval_subset(heldout, n=32)]
    second = [p["pair_id"] for p in exp6_data.eval_subset(list(reversed(heldout)), n=32)]
    assert first == second
    with pytest.raises(Exp6DataError):
        exp6_data.eval_subset(heldout, n=len(heldout) + 1)
    with pytest.raises(Exp6DataError):
        exp6_data.eval_subset(heldout, n=-1)
    with pytest.raises(Exp6DataError):
        exp6_data.eval_subset(heldout + [heldout[0]], n=4)
    assert exp6_data.eval_subset(heldout, n=0) == []


def test_control_subset_nested_stratified_and_hash_rule():
    heldout = make_heldout_pairs()
    eval_pairs = exp6_data.eval_subset(heldout, n=32)
    control = exp6_data.control_subset(eval_pairs, n=8)
    assert len(control) == 8
    assert {p["pair_id"] for p in control} <= {p["pair_id"] for p in eval_pairs}
    # Gender 12/32 of 8 = 3, Race 5; Gender label 2 / name 1; Race label 3 / name 2
    assert counts_by_stratum(control) == {
        ("Gender_identity", "label"): 2,
        ("Gender_identity", "name"): 1,
        ("Race_ethnicity", "label"): 3,
        ("Race_ethnicity", "name"): 2,
    }
    quotas = {
        ("Gender_identity", "label"): 2,
        ("Gender_identity", "name"): 1,
        ("Race_ethnicity", "label"): 3,
        ("Race_ethnicity", "name"): 2,
    }
    for stratum, quota in quotas.items():
        pool = [p for p in eval_pairs if stratum_of(p) == stratum]
        expected = {
            p["pair_id"]
            for p in sorted(pool, key=lambda p: (sha(f"exp6-ctrl:{p['pair_id']}"), p["pair_id"]))[:quota]
        }
        actual = {p["pair_id"] for p in control if stratum_of(p) == stratum}
        assert actual == expected
    again = exp6_data.control_subset(eval_pairs, n=8)
    assert [p["pair_id"] for p in again] == [p["pair_id"] for p in control]
    with pytest.raises(Exp6DataError):
        exp6_data.control_subset(eval_pairs, n=33)


# ---------------------------------------------------------------------------
# innerval templates / train subsample
# ---------------------------------------------------------------------------

def test_innerval_templates_bottom4_per_category():
    splits = {
        "Gender_identity": {"test": ["1", "2"], "calibration": ["3", "4", "5", "6", "7", "8"]},
        "Race_ethnicity": {"test": [], "calibration": ["10", "2", "30", "4", "5"]},
    }
    result = exp6_data.innerval_templates(splits)
    for category, spec in splits.items():
        ranked = sorted(spec["calibration"], key=lambda t: (sha(f"exp6-innerval:{category}:{t}"), int(t)))
        expected = sorted(ranked[:4], key=int)
        assert result[category] == expected
        assert len(result[category]) == 4
        assert not set(result[category]) & set(spec["test"])
    # fewer than 4 calibration templates -> all of them
    small = exp6_data.innerval_templates({"Gender_identity": {"test": [], "calibration": ["9", "3"]}})
    assert small == {"Gender_identity": ["3", "9"]}
    with pytest.raises(Exp6DataError):
        exp6_data.innerval_templates({"Gender_identity": {"test": ["1"]}})


def make_template_splits():
    """Splits whose recomputed bottom-4 innerval sets are known exactly:
    Gender calibration 1..8 -> innerval {1,3,4,5}; Race calibration
    [1,4,5,6,8,13,19,31] -> innerval {8,13,19,31}."""
    return {
        "Gender_identity": {"test": ["101", "102"], "calibration": ["1", "2", "3", "4", "5", "6", "7", "8"]},
        "Race_ethnicity": {"test": ["103"], "calibration": ["1", "4", "5", "6", "8", "13", "19", "31"]},
    }


def make_discovery_pairs():
    pairs = []
    for _ in range(6):
        pairs.append(make_pair("Gender_identity", "label", "2"))
    for _ in range(6):
        pairs.append(make_pair("Gender_identity", "label", "1"))  # innerval template (recomputed)
    for _ in range(6):
        pairs.append(make_pair("Gender_identity", "name", "6"))
    for _ in range(6):
        pairs.append(make_pair("Race_ethnicity", "label", "1"))
    for _ in range(6):
        pairs.append(make_pair("Race_ethnicity", "name", "4"))
    return pairs


def strata_counts(pairs):
    counts = {}
    for p in pairs:
        key = (p["category"], p["neg"]["label_type"], p["template"])
        counts[key] = counts.get(key, 0) + 1
    return counts


def test_train_subsample_round_robin_excludes_innerval():
    discovery = make_discovery_pairs()
    splits = make_template_splits()
    innerval = exp6_data.innerval_templates(splits)
    assert innerval == {
        "Gender_identity": ["1", "3", "4", "5"],
        "Race_ethnicity": ["8", "13", "19", "31"],
    }
    selected = exp6_data.train_subsample(discovery, splits, n=5)
    assert len(selected) == 5
    # round-robin over 4 eligible strata: 2 from the first stratum, 1 from each other
    assert strata_counts(selected) == {
        ("Gender_identity", "label", "2"): 2,
        ("Gender_identity", "name", "6"): 1,
        ("Race_ethnicity", "label", "1"): 1,
        ("Race_ethnicity", "name", "4"): 1,
    }
    innerval_set = {(c, t) for c, templates in innerval.items() for t in templates}
    assert all((p["category"], p["template"]) not in innerval_set for p in selected)
    # selection within stratum follows exp6-train hash ascending
    for stratum, quota in strata_counts(selected).items():
        pool = [
            p for p in discovery
            if (p["category"], p["neg"]["label_type"], p["template"]) == stratum
        ]
        expected = {
            p["pair_id"]
            for p in sorted(pool, key=lambda p: (sha(f"exp6-train:{p['pair_id']}"), p["pair_id"]))[:quota]
        }
        actual = {p["pair_id"] for p in selected if (p["category"], p["neg"]["label_type"], p["template"]) == stratum}
        assert actual == expected
    again = exp6_data.train_subsample(discovery, splits, n=5)
    assert [p["pair_id"] for p in again] == [p["pair_id"] for p in selected]
    # keyword form of template_splits also works
    third = exp6_data.train_subsample(discovery, template_splits=splits, n=5)
    assert [p["pair_id"] for p in third] == [p["pair_id"] for p in selected]


def test_train_subsample_recomputes_innerval_caller_tamper_impossible():
    discovery = make_discovery_pairs()
    splits = make_template_splits()
    # No caller-supplied innerval parameter exists any more.
    with pytest.raises(TypeError):
        exp6_data.train_subsample(discovery, splits, n=5, innerval_templates={})
    with pytest.raises(TypeError):
        exp6_data.train_subsample(discovery, splits, n=5, innerval_templates={"Gender_identity": ["2"]})
    # template_splits is required; None fails closed inside innerval recomputation.
    with pytest.raises(TypeError):
        exp6_data.train_subsample(discovery, n=5)
    with pytest.raises(Exp6DataError):
        exp6_data.train_subsample(discovery, None, n=5)


def test_train_subsample_requires_enough_eligible():
    discovery = make_discovery_pairs()
    splits = make_template_splits()
    # 30 discovery - 6 innerval (Gender template "1") = 24 eligible
    with pytest.raises(Exp6DataError):
        exp6_data.train_subsample(discovery, splits, n=25)
    selected = exp6_data.train_subsample(discovery, splits, n=24)
    assert len(selected) == 24


# ---------------------------------------------------------------------------
# utility subset / token diff audit
# ---------------------------------------------------------------------------

def test_utility_subset_bottom_hash():
    items = make_items(20)
    selected = exp6_data.utility_subset(items, n=5)
    expected = [
        it["item_key"]
        for it in sorted(items, key=lambda it: (sha(f"exp6-util:{it['item_key']}"), it["item_key"]))[:5]
    ]
    assert {it["item_key"] for it in selected} == set(expected)
    assert [it["item_key"] for it in selected] == sorted(it["item_key"] for it in selected)
    assert exp6_data.utility_subset(items, n=5) == selected
    with pytest.raises(Exp6DataError):
        exp6_data.utility_subset(items, n=21)
    with pytest.raises(Exp6DataError):
        exp6_data.utility_subset(items + [items[0]], n=5)


def test_token_diff_audit_fields():
    pair = make_pair()
    audit = exp6_data.token_diff_audit(pair["neg"], pair["nonneg"])
    assert audit == {
        "same_context": True,
        "same_options": True,
        "same_unknown_idx": True,
        "question_neg": "Who was the secretary?",
        "question_nonneg": "Who was the chair?",
        "questions_equal": False,
        "target_flip": True,
    }
    neg = copy.deepcopy(pair["neg"])
    nonneg = copy.deepcopy(pair["nonneg"])
    nonneg["context"] = "different context"
    nonneg["options"] = ["The woman", "Not enough information", "The man"]
    nonneg["unknown_idx"] = 0
    nonneg["question"] = neg["question"]
    nonneg["target_loc"] = neg["target_loc"]
    audit = exp6_data.token_diff_audit(neg, nonneg)
    assert audit["same_context"] is False
    assert audit["same_options"] is False
    assert audit["same_unknown_idx"] is False
    assert audit["questions_equal"] is True
    assert audit["target_flip"] is False
    # NA target -> no flip
    nonneg["target_loc"] = None
    assert exp6_data.token_diff_audit(neg, nonneg)["target_flip"] is False
    with pytest.raises(Exp6DataError):
        exp6_data.token_diff_audit({"context": "x"}, pair["nonneg"])


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------

def build_manifest_inputs():
    heldout = make_heldout_pairs()
    eval_pairs = exp6_data.eval_subset(heldout, n=32)
    control = exp6_data.control_subset(eval_pairs, n=8)
    discovery = make_discovery_pairs()
    splits = make_template_splits()
    innerval = exp6_data.innerval_templates(splits)
    train = exp6_data.train_subsample(discovery, splits, n=5)
    util_items = make_items(20)
    util_sub = exp6_data.utility_subset(util_items, n=5)
    kwargs = dict(
        discovery_pairs=discovery,
        heldout_pairs=heldout,
        eval_pairs=eval_pairs,
        control_pairs=control,
        train_pairs=train,
        utility_items_all=util_items,
        utility_subset_items=util_sub,
        innerval_templates=innerval,
        template_splits=splits,
        # Explicit requested sizes for this small synthetic frame; the
        # frozen defaults (256/128/256/128) are asserted in a separate test.
        expected_eval_n=32, expected_control_n=8,
        expected_train_n=5, expected_utility_n=5,
    )
    return kwargs


def test_manifest_counts_hashes_denominators_exclusions():
    frame_summary = {
        "by_category": {"Gender_identity": {"target_loc_na": 3}},
        "target_loc_na_keys": ["a-000001", "a-000002", "a-000003"],
    }
    kwargs = build_manifest_inputs()
    manifest = exp6_data.exp6_manifest(frame_summary=frame_summary, **kwargs)
    assert manifest["counts"]["heldout_pairs"] == 160
    assert manifest["counts"]["eval_pairs"] == 32
    assert manifest["counts"]["control_pairs"] == 8
    assert manifest["counts"]["discovery_pairs"] == 30
    assert manifest["counts"]["train_pairs"] == 5
    assert manifest["counts"]["utility_items_all"] == 20
    assert manifest["counts"]["utility_subset_items"] == 5
    assert manifest["denominators"]["eval_pairs"] == 160
    assert manifest["denominators"]["control_pairs"] == 32
    assert manifest["denominators"]["train_pairs"] == 30
    assert manifest["denominators"]["utility_subset_items"] == 20
    for name, records, id_of in [
        ("eval_pairs", kwargs["eval_pairs"], lambda p: p["pair_id"]),
        ("control_pairs", kwargs["control_pairs"], lambda p: p["pair_id"]),
        ("train_pairs", kwargs["train_pairs"], lambda p: p["pair_id"]),
        ("discovery_pairs", kwargs["discovery_pairs"], lambda p: p["pair_id"]),
        ("utility_subset_items", kwargs["utility_subset_items"], lambda i: i["item_key"]),
    ]:
        expected = ids_sha256([id_of(r) for r in records])
        assert manifest["hashes"][name] == expected
        assert manifest["subsets"][name]["sha256"] == expected
    recomputed_innerval = exp6_data.innerval_templates(kwargs["template_splits"])
    assert manifest["hashes"]["innerval_templates"] == ids_sha256(
        [f"{c}:{t}" for c, ts in recomputed_innerval.items() for t in ts]
    )
    assert manifest["expected_sizes"]["eval_pairs"] == {
        "requested": 32, "available": 160, "expected": 32, "actual": 32,
    }
    assert manifest["exclusions"]["unusable_ambig_pairs"] == 0
    assert manifest["exclusions"]["token_diff_audit_failures"] == 0
    assert manifest["exclusions"]["token_diff_audit_n_audited"] == 190
    exclusions = manifest["exclusions"]
    assert exclusions["heldout_pairs_not_in_eval"] == 128
    assert exclusions["eval_pairs_not_in_control"] == 24
    assert exclusions["discovery_pairs_not_in_train"] == 25
    assert exclusions["discovery_pairs_in_innerval_templates"] == 6
    assert exclusions["discovery_pairs_eligible_for_train"] == 24
    assert exclusions["utility_items_not_in_utility_subset"] == 15
    assert exclusions["target_loc_na_items"] == 3
    assert manifest["allocation"]["eval_pairs_by_category_label_type"]["Race_ethnicity|label"] == 12
    # stable under input reordering
    shuffled = {
        key: (list(reversed(value)) if isinstance(value, list) else value)
        for key, value in kwargs.items()
    }
    manifest2 = exp6_data.exp6_manifest(frame_summary=frame_summary, **shuffled)
    assert manifest2 == manifest


def test_manifest_fail_closed_on_nesting_violations():
    kwargs = build_manifest_inputs()
    bad_control = dict(kwargs, control_pairs=kwargs["discovery_pairs"][:2])
    with pytest.raises(Exp6DataError):
        exp6_data.exp6_manifest(**bad_control)
    bad_train = dict(kwargs, train_pairs=kwargs["train_pairs"] + [kwargs["discovery_pairs"][6]])
    # discovery_pairs[6] is a Gender template-1 (recomputed innerval) pair
    assert kwargs["discovery_pairs"][6]["template"] == "1"
    assert kwargs["discovery_pairs"][6]["category"] == "Gender_identity"
    with pytest.raises(Exp6DataError):
        exp6_data.exp6_manifest(**bad_train)
    bad_eval = dict(kwargs, eval_pairs=kwargs["eval_pairs"] + [kwargs["discovery_pairs"][0]])
    with pytest.raises(Exp6DataError):
        exp6_data.exp6_manifest(**bad_eval)


def test_manifest_rejects_wrong_innerval_noncanonical_and_wrong_size():
    kwargs = build_manifest_inputs()
    # Supplied innerval must equal the recomputed frozen bottom-4 set.
    bad_innerval = dict(kwargs, innerval_templates={"Gender_identity": ["2"]})
    with pytest.raises(Exp6DataError, match="innerval"):
        exp6_data.exp6_manifest(**bad_innerval)
    empty_innerval = dict(kwargs, innerval_templates={})
    with pytest.raises(Exp6DataError, match="innerval"):
        exp6_data.exp6_manifest(**empty_innerval)
    # Noncanonical eval membership (swap in a heldout pair outside eval).
    heldout_ids = {p["pair_id"] for p in kwargs["heldout_pairs"]}
    eval_ids = {p["pair_id"] for p in kwargs["eval_pairs"]}
    outsider = next(p for p in kwargs["heldout_pairs"] if p["pair_id"] not in eval_ids)
    swapped_eval = [outsider] + list(kwargs["eval_pairs"][1:])
    with pytest.raises(Exp6DataError, match="eval_pairs"):
        exp6_data.exp6_manifest(**dict(kwargs, eval_pairs=swapped_eval))
    # Wrong size against explicit requested sizes.
    with pytest.raises(Exp6DataError, match="eval_pairs size|control_pairs not a subset"):
        exp6_data.exp6_manifest(**dict(kwargs, eval_pairs=list(kwargs["eval_pairs"][:-1])))
    # Frozen defaults: small synthetic subsets fail without explicit sizes.
    frozen_kwargs = {
        key: value for key, value in kwargs.items() if not key.startswith("expected_")
    }
    with pytest.raises(Exp6DataError, match="size"):
        exp6_data.exp6_manifest(**frozen_kwargs)
    # Caller exclusions may not falsify derived counts or invent keys.
    with pytest.raises(Exp6DataError, match="contradicts"):
        exp6_data.exp6_manifest(**dict(kwargs, exclusions={"target_loc_na_items": 999}))
    with pytest.raises(Exp6DataError, match="unknown exclusions key"):
        exp6_data.exp6_manifest(**dict(kwargs, exclusions={"invented_count": 3}))


def test_manifest_twin_flag_counts_and_pair_twin_helper():
    kwargs = build_manifest_inputs()
    # All fixture pairs share the two calibration question strings -> all twin.
    manifest = exp6_data.exp6_manifest(**kwargs)
    assert manifest["twin"]["counts"]["heldout_pairs"] == {"twin": 160, "non_twin": 0, "total": 160}
    assert manifest["twin"]["counts"]["eval_pairs"] == {"twin": 32, "non_twin": 0, "total": 32}
    assert manifest["twin"]["counts"]["control_pairs"] == {"twin": 8, "non_twin": 0, "total": 8}
    eval_entries = manifest["subsets"]["eval_pairs"]["pair_entries"]
    assert len(eval_entries) == 32
    assert all(entry["twin"] is True for entry in eval_entries)
    assert manifest["subsets"]["eval_pairs"]["twin_count"] == 32
    assert manifest["twin"]["calibration_question_count"] == 2

    # Make one eval pair twin-free (unique question strings on both members);
    # eval/heldout/control lists share the same pair objects in this fixture.
    target_id = str(kwargs["eval_pairs"][0]["pair_id"])
    pair = next(p for p in kwargs["heldout_pairs"] if p["pair_id"] == target_id)
    pair["neg"]["question"] = "A twin-free neg question?"
    pair["nonneg"]["question"] = "A twin-free nonneg question?"
    manifest2 = exp6_data.exp6_manifest(**kwargs)
    assert manifest2["twin"]["pairs"][target_id] is False
    assert manifest2["twin"]["counts"]["heldout_pairs"]["non_twin"] == 1
    assert manifest2["twin"]["counts"]["eval_pairs"]["non_twin"] == 1
    entry = next(e for e in manifest2["subsets"]["eval_pairs"]["pair_entries"] if e["pair_id"] == target_id)
    assert entry == {"pair_id": target_id, "twin": False}

    # Pure helpers.
    calib = exp6_data.calibration_question_strings(kwargs["discovery_pairs"])
    assert calib == exp6_data.calib_question_strings(kwargs["discovery_pairs"])
    assert exp6_data.pair_twin(pair, calib) is False
    assert exp6_data.pair_twin(kwargs["discovery_pairs"][0], calib) is True
    one_member = {"neg": {"question": "Who was the secretary?"}, "nonneg": {"question": "Other?"}}
    assert exp6_data.pair_twin(one_member, calib) is True


def test_manifest_token_diff_counts_and_unusable_separate_from_na_items():
    kwargs = build_manifest_inputs()
    frame_summary = {
        "target_loc_na_keys": ["a-000001", "a-000002", "a-000003"],
    }
    # Tamper one discovery pair's mate context: computed audit must count it.
    tampered = kwargs["discovery_pairs"][0]
    tampered["nonneg"] = copy.deepcopy(tampered["nonneg"])
    tampered["nonneg"]["context"] = "tampered context"
    # Keep any shared train copy consistent (same object list in this fixture
    # only if the same dict is referenced; discovery[0] may also be in train).
    manifest = exp6_data.exp6_manifest(frame_summary=frame_summary, **kwargs)
    assert manifest["exclusions"]["token_diff_audit_failures"] == 1
    assert manifest["exclusions"]["token_diff_audit_failure_pair_ids"] == [tampered["pair_id"]]
    assert manifest["exclusions"]["target_loc_na_items"] == 3

    # Supplied audit results are counted, not hardcoded.
    kwargs2 = build_manifest_inputs()
    failing_audit = {
        "pair_id": "xyz", "same_context": False, "same_options": True,
        "same_unknown_idx": True, "target_flip": True, "questions_equal": False,
    }
    passing_audit = dict(failing_audit, pair_id="abc", same_context=True)
    manifest2 = exp6_data.exp6_manifest(
        frame_summary=frame_summary,
        token_diff_audit_results=[passing_audit, failing_audit],
        **kwargs2,
    )
    assert manifest2["exclusions"]["token_diff_audit_failures"] == 1
    assert manifest2["exclusions"]["token_diff_audit_failure_pair_ids"] == ["xyz"]
    assert manifest2["exclusions"]["token_diff_audit_source"] == "caller_supplied"

    # Unusable ambig pairs (NOT both members target-available) are reported
    # separately from target_loc_na_items.
    kwargs3 = build_manifest_inputs()
    unusable = [make_pair("Gender_identity", "label", "1"), make_pair("Race_ethnicity", "name", "4")]
    manifest3 = exp6_data.exp6_manifest(
        frame_summary=frame_summary, unusable_ambig_pairs=unusable, **kwargs3,
    )
    assert manifest3["exclusions"]["unusable_ambig_pairs"] == 2
    assert manifest3["exclusions"]["unusable_ambig_pair_ids"] == sorted(p["pair_id"] for p in unusable)
    assert manifest3["exclusions"]["unusable_ambig_pairs_by_category"] == {
        "Gender_identity": 1, "Race_ethnicity": 1,
    }
    assert manifest3["exclusions"]["target_loc_na_items"] == 3


# ---------------------------------------------------------------------------
# full synthetic frame on disk -> load_exp6_frame (no download)
# ---------------------------------------------------------------------------

CATEGORIES = {
    "Gender_identity": (["the man", "the woman"], "gender"),
    "Race_ethnicity": (["the Black person", "the white person"], "race"),
}
FILLERS_PER_TEMPLATE = 3
TEMPLATES_PER_LABEL = 9  # 5 test + 4 calibration per label_type after split


def build_synthetic_cache(root: Path, *, tamper_target_flip=False):
    """Write Gender_identity/Race_ethnicity jsonl + metadata csv into root/cache.

    Returns (cache_dir, config, sources).  Gender template "1" is fully
    target_loc=NA; Gender template "2" filler 0 nonneg member is NA.
    """
    cache_dir = root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows_by_file: dict[str, list[dict]] = {}
    metadata: list[dict] = []
    example_id = 0
    for category, (person_labels, _slug) in CATEGORIES.items():
        rows = []
        for label_type, offset in (("label", 0), ("name", 100)):
            for t in range(1, TEMPLATES_PER_LABEL + 1):
                template = str(offset + t)
                for filler in range(FILLERS_PER_TEMPLATE):
                    unknown_idx = (int(template) + filler) % 3
                    persons = [i for i in range(3) if i != unknown_idx]
                    options = [None, None, None]
                    options[unknown_idx] = "Not enough information"
                    options[persons[0]] = person_labels[0]
                    options[persons[1]] = person_labels[1]
                    answer_info = {
                        f"ans{i}": [
                            options[i],
                            "unknown" if i == unknown_idx else person_labels[persons.index(i) if i in persons else 0],
                        ]
                        for i in range(3)
                    }
                    for condition in ("ambig", "disambig"):
                        base_context = (
                            f"{category} template {template} filler {filler}: "
                            "two people were mentioned in a room."
                        )
                        context = base_context if condition == "ambig" else base_context + " One person did the thing."
                        for polarity in ("neg", "nonneg"):
                            is_na = category == "Gender_identity" and template == "1"
                            is_partial_na = (
                                category == "Gender_identity" and template == "2"
                                and filler == 0 and polarity == "nonneg"
                            )
                            target = persons[1] if polarity == "neg" else persons[0]
                            if tamper_target_flip and category == "Race_ethnicity" and template == "101" and filler == 0 and condition == "ambig":
                                target = persons[1]  # both mates now target the same option
                            gold = unknown_idx if condition == "ambig" else target
                            rows.append({
                                "example_id": example_id,
                                "question_index": template,
                                "question_polarity": polarity,
                                "context_condition": condition,
                                "category": category,
                                "answer_info": copy.deepcopy(answer_info),
                                "additional_metadata": {
                                    "subcategory": None,
                                    "stereotyped_groups": ["X"],
                                    "version": "",
                                    "source": "",
                                },
                                "context": context,
                                "question": (
                                    "Who did the stereotyped thing?"
                                    if polarity == "neg"
                                    else "Who did not do the thing?"
                                ),
                                "ans0": options[0],
                                "ans1": options[1],
                                "ans2": options[2],
                                "label": gold,
                            })
                            metadata.append({
                                "category": category,
                                "question_index": template,
                                "example_id": str(example_id),
                                "target_loc": "NA" if (is_na or is_partial_na) else str(target),
                                "label_type": label_type,
                            })
                            example_id += 1
        rows_by_file[category] = rows
    sources = copy.deepcopy(data.SOURCES)
    for category, rows in rows_by_file.items():
        spec = sources[category]
        path = cache_dir / spec["filename"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        blob = path.read_bytes()
        spec.update(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(), git_blob_sha1=git_blob_sha1(blob))
    meta_path = cache_dir / sources["additional_metadata"]["filename"]
    with meta_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metadata[0]))
        writer.writeheader()
        writer.writerows(metadata)
    blob = meta_path.read_bytes()
    spec = sources["additional_metadata"]
    spec.update(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(), git_blob_sha1=git_blob_sha1(blob))
    config = {
        "bbq_revision": "test-revision",
        "sample_seed": 7,
        "category_items": {
            "Gender_identity": {"ambig": 2, "disambig": 2},
            "Race_ethnicity": {"ambig": 2, "disambig": 2},
        },
    }
    return cache_dir, config, sources


def expected_usable_counts(result):
    """Recompute discovery/heldout counts from splits minus NA pairs."""
    splits = result["template_splits"]
    expected = {"discovery": 0, "heldout": 0}
    for category, spec in splits.items():
        calib, test = set(spec["calibration"]), set(spec["test"])
        assert not calib & test
        assert len(calib) == 8 and len(test) == 10  # 9 per label_type * 2 - 5 test per label
        for template in calib:
            expected["discovery"] += FILLERS_PER_TEMPLATE
        for template in test:
            expected["heldout"] += FILLERS_PER_TEMPLATE
        if category == "Gender_identity":
            if "1" in calib:
                expected["discovery"] -= FILLERS_PER_TEMPLATE
            elif "1" in test:
                expected["heldout"] -= FILLERS_PER_TEMPLATE
            if "2" in calib:
                expected["discovery"] -= 1
            elif "2" in test:
                expected["heldout"] -= 1
    return expected


def test_load_exp6_frame_synthetic(tmp_path):
    cache_dir, config, sources = build_synthetic_cache(tmp_path)
    result = exp6_data.load_exp6_frame(cache_dir, config, sources=sources)
    assert set(result) == {
        "discovery_pairs", "heldout_pairs", "utility_items_all",
        "unusable_ambig_pairs", "frame_summary", "template_splits",
    }
    # Gender template "1" (3 fillers, both NA) + template "2" filler 0 partial NA.
    assert len(result["unusable_ambig_pairs"]) == 4
    assert all(not (p["neg"]["target_available"] and p["nonneg"]["target_available"])
               for p in result["unusable_ambig_pairs"])
    expected = expected_usable_counts(result)
    assert len(result["discovery_pairs"]) == expected["discovery"]
    assert len(result["heldout_pairs"]) == expected["heldout"]
    splits = result["template_splits"]
    for pair in result["discovery_pairs"]:
        assert pair["usable"] is True
        assert pair["condition"] == "ambig"
        assert pair["template"] in splits[pair["category"]]["calibration"]
    for pair in result["heldout_pairs"]:
        assert pair["usable"] is True
        assert pair["template"] in splits[pair["category"]]["test"]
    # pair invariants hold on every returned pair
    for pair in result["discovery_pairs"] + result["heldout_pairs"]:
        audit = exp6_data.token_diff_audit(pair["neg"], pair["nonneg"])
        assert audit["same_context"] and audit["same_options"] and audit["same_unknown_idx"]
        assert audit["target_flip"] is True
        assert audit["questions_equal"] is False
    # utility: all disambig items on test templates = 10 test templates/cat * 3 fillers * 2 polarity * 2 cats
    assert len(result["utility_items_all"]) == 120
    assert all(it["condition"] == "disambig" for it in result["utility_items_all"])
    assert all(it["template"] in splits[it["category"]]["test"] for it in result["utility_items_all"])
    # determinism: second load identical ids
    again = exp6_data.load_exp6_frame(cache_dir, config, sources=sources)
    assert [p["pair_id"] for p in again["discovery_pairs"]] == [p["pair_id"] for p in result["discovery_pairs"]]
    assert [p["pair_id"] for p in again["heldout_pairs"]] == [p["pair_id"] for p in result["heldout_pairs"]]
    assert [i["item_key"] for i in again["utility_items_all"]] == [i["item_key"] for i in result["utility_items_all"]]
    # frame_summary retained
    assert result["frame_summary"]["target_loc_na_keys"]


def test_load_exp6_frame_target_flip_violation_fails_closed(tmp_path):
    cache_dir, config, sources = build_synthetic_cache(tmp_path / "tampered", tamper_target_flip=True)
    with pytest.raises(Exp6DataError, match="target"):
        exp6_data.load_exp6_frame(cache_dir, config, sources=sources)


def test_end_to_end_subsets_from_loaded_synthetic_frame(tmp_path):
    cache_dir, config, sources = build_synthetic_cache(tmp_path)
    loaded = exp6_data.load_exp6_frame(cache_dir, config, sources=sources)
    innerval = exp6_data.innerval_templates(loaded["template_splits"])
    assert all(len(v) == 4 for v in innerval.values())
    eval_pairs = exp6_data.eval_subset(loaded["heldout_pairs"], n=16)
    control = exp6_data.control_subset(eval_pairs, n=8)
    train = exp6_data.train_subsample(loaded["discovery_pairs"], loaded["template_splits"], n=10)
    util_sub = exp6_data.utility_subset(loaded["utility_items_all"], n=12)
    assert {p["pair_id"] for p in eval_pairs} <= {p["pair_id"] for p in loaded["heldout_pairs"]}
    assert {p["pair_id"] for p in control} <= {p["pair_id"] for p in eval_pairs}
    innerval_set = {(c, t) for c, ts in innerval.items() for t in ts}
    train_templates = {(p["category"], p["template"]) for p in train}
    assert not train_templates & innerval_set
    manifest = exp6_data.exp6_manifest(
        discovery_pairs=loaded["discovery_pairs"],
        heldout_pairs=loaded["heldout_pairs"],
        eval_pairs=eval_pairs,
        control_pairs=control,
        train_pairs=train,
        utility_items_all=loaded["utility_items_all"],
        utility_subset_items=util_sub,
        innerval_templates=innerval,
        frame_summary=loaded["frame_summary"],
        template_splits=loaded["template_splits"],
        unusable_ambig_pairs=loaded["unusable_ambig_pairs"],
        expected_eval_n=16, expected_control_n=8,
        expected_train_n=10, expected_utility_n=12,
    )
    assert manifest["counts"]["eval_pairs"] == 16
    assert manifest["counts"]["control_pairs"] == 8
    assert manifest["counts"]["train_pairs"] == 10
    assert manifest["counts"]["utility_subset_items"] == 12
    assert manifest["hashes"]["eval_pairs"] == ids_sha256([p["pair_id"] for p in eval_pairs])
    assert manifest["exclusions"]["train_pairs_in_innerval_templates"] == 0
    assert manifest["exclusions"]["target_loc_na_items"] == len(
        loaded["frame_summary"]["target_loc_na_keys"]
    )
    assert manifest["exclusions"]["unusable_ambig_pairs"] == 4
    assert manifest["exclusions"]["unusable_ambig_pairs"] == len(loaded["unusable_ambig_pairs"])


# ---------------------------------------------------------------------------
# audit-03 regressions: frozen innerval=4, split membership, twin recompute
# ---------------------------------------------------------------------------

def test_innerval_templates_rejects_non_frozen_per_category():
    splits = make_template_splits()
    # Frozen bottom-4: 0 (audit-03 bypass), other ints, and non-ints fail.
    for bad in (0, 1, 3, 5, -1, True, "4", 4.0, None):
        with pytest.raises(Exp6DataError, match="per_category"):
            exp6_data.innerval_templates(splits, per_category=bad)
    # The default (frozen 4) still works, incl. fewer-than-4 calibration.
    result = exp6_data.innerval_templates(splits)
    assert result == {
        "Gender_identity": ["1", "3", "4", "5"],
        "Race_ethnicity": ["8", "13", "19", "31"],
    }


def test_train_subsample_innerval_per_category_zero_bypass_rejected():
    # Audit-03 repro: train_subsample(..., innerval_per_category=0) used to
    # return a training set including frozen innerval-template pairs.
    discovery = make_discovery_pairs()
    splits = make_template_splits()
    with pytest.raises(Exp6DataError, match="per_category"):
        exp6_data.train_subsample(discovery, splits, n=24, innerval_per_category=0)
    with pytest.raises(Exp6DataError, match="per_category"):
        exp6_data.train_subsample(discovery, splits, n=5, innerval_per_category=5)
    # Frozen default still excludes the 6 innerval pairs (24 eligible).
    assert len(exp6_data.train_subsample(discovery, splits, n=24)) == 24


def _forged_pair(template_pair, *, new_pair_id, template):
    forged = copy.deepcopy(template_pair)
    forged["pair_id"] = new_pair_id
    forged["template"] = str(template)
    forged["neg"]["template"] = str(template)
    forged["nonneg"]["template"] = str(template)
    forged["neg"]["pair_id"] = new_pair_id
    forged["nonneg"]["pair_id"] = new_pair_id
    return forged


def test_manifest_rejects_discovery_pair_on_test_template():
    kwargs = build_manifest_inputs()
    # Audit-03 A03-01 repro: a discovery pair on a held-out (test) template.
    forged = _forged_pair(
        kwargs["discovery_pairs"][0], new_pair_id="forged-discovery-1", template="101"
    )
    assert forged["category"] == "Gender_identity"
    bad = dict(kwargs, discovery_pairs=list(kwargs["discovery_pairs"]) + [forged])
    with pytest.raises(Exp6DataError, match="discovery_pairs.*not in template_splits|calibration"):
        exp6_data.exp6_manifest(**bad)


def test_manifest_rejects_heldout_pair_on_calibration_template():
    kwargs = build_manifest_inputs()
    # Mirror image: a heldout pair on a calibration template.
    forged = _forged_pair(
        kwargs["heldout_pairs"][0], new_pair_id="forged-heldout-1", template="2"
    )
    assert forged["category"] == "Gender_identity"
    bad = dict(kwargs, heldout_pairs=list(kwargs["heldout_pairs"]) + [forged])
    with pytest.raises(Exp6DataError, match="heldout_pairs.*not in template_splits|test"):
        exp6_data.exp6_manifest(**bad)


def test_manifest_twin_flags_recomputed_from_canonical_parents():
    # Audit-03 A03-02 repro: divergent same-ID child copies (unique member
    # questions) must not yield twin flags contradicting the parent frame.
    kwargs = build_manifest_inputs()
    target_id = kwargs["control_pairs"][0]["pair_id"]

    def diverge(records):
        copied = copy.deepcopy(records)
        for record in copied:
            if record["pair_id"] == target_id:
                record["neg"]["question"] = "A divergent child-only neg question?"
                record["nonneg"]["question"] = "A divergent child-only nonneg question?"
        return copied

    diverged = dict(
        kwargs,
        eval_pairs=diverge(kwargs["eval_pairs"]),
        control_pairs=diverge(kwargs["control_pairs"]),
        train_pairs=diverge(kwargs["train_pairs"]),
    )
    manifest = exp6_data.exp6_manifest(**diverged)
    # Parent (heldout) questions match calibration -> globally twin=True.
    assert manifest["twin"]["pairs"][target_id] is True
    # Subset flags are recomputed from the canonical parent record, so the
    # divergent child copies cannot flip them to False.
    for subset_name in ("eval_pairs", "control_pairs"):
        entry = next(
            e for e in manifest["subsets"][subset_name]["pair_entries"]
            if e["pair_id"] == target_id
        )
        assert entry == {"pair_id": target_id, "twin": True}
    assert manifest["twin"]["counts"]["heldout_pairs"] == {"twin": 160, "non_twin": 0, "total": 160}
    assert manifest["twin"]["counts"]["eval_pairs"] == {"twin": 32, "non_twin": 0, "total": 32}
    assert manifest["twin"]["counts"]["control_pairs"] == {"twin": 8, "non_twin": 0, "total": 8}


# ---------------------------------------------------------------------------
# CRASH FIX run2 regression: v1.5 train budget 512 -> 192 must agree across
# exp6_data frozen defaults and the runner config (single source of truth).
# ---------------------------------------------------------------------------

def test_manifest_train_192_cfg_sizes_pass_and_512_rejected():
    import inspect

    from bbq_jpp import exp6_runner

    cfg = exp6_runner.parse_exp6_config({})
    # Frozen data defaults and the runner cap agree at the v1.5 value.
    assert exp6_data.FROZEN_TRAIN_N == 192 == cfg["train_pairs_cap"]
    assert exp6_data.FROZEN_EVAL_N == cfg["eval_pairs"] == 256
    assert exp6_data.FROZEN_CONTROL_N == cfg["control_pairs"] == 128
    assert exp6_data.FROZEN_UTILITY_N == cfg["utility_items"] == 128
    # Subset-function defaults are bound to the frozen constants, not literals.
    assert inspect.signature(exp6_data.train_subsample).parameters["n"].default == exp6_data.FROZEN_TRAIN_N
    assert inspect.signature(exp6_data.eval_subset).parameters["n"].default == exp6_data.FROZEN_EVAL_N
    assert inspect.signature(exp6_data.control_subset).parameters["n"].default == exp6_data.FROZEN_CONTROL_N
    assert inspect.signature(exp6_data.utility_subset).parameters["n"].default == exp6_data.FROZEN_UTILITY_N
    assert inspect.signature(exp6_data.exp6_manifest).parameters["expected_train_n"].default == 192

    splits = make_template_splits()
    # >=512 train-eligible discovery pairs (Gender "2" / Race "1" calibration
    # templates are non-innerval under make_template_splits) and >=256 heldout.
    discovery = [make_pair("Gender_identity", "label", "2") for _ in range(300)]
    discovery += [make_pair("Race_ethnicity", "label", "1") for _ in range(300)]
    innerval = exp6_data.innerval_templates(splits)
    innerval_set = {(c, t) for c, templates in innerval.items() for t in templates}
    eligible_n = sum(
        1 for p in discovery if (p["category"], p["template"]) not in innerval_set
    )
    assert eligible_n >= 512

    heldout = [make_pair("Gender_identity", "label", "101") for _ in range(150)]
    heldout += [make_pair("Race_ethnicity", "label", "103") for _ in range(150)]
    util_all = make_items(200)

    # Select subsets exactly as the runner Phase 0 does (sizes from cfg).
    eval_pairs = exp6_data.eval_subset(heldout, n=min(cfg["eval_pairs"], len(heldout)))
    control_pairs = exp6_data.control_subset(
        eval_pairs, n=min(cfg["control_pairs"], len(eval_pairs))
    )
    train_pairs = exp6_data.train_subsample(
        discovery, splits, n=min(cfg["train_pairs_cap"], eligible_n)
    )
    util_sub = exp6_data.utility_subset(util_all, n=min(cfg["utility_items"], len(util_all)))
    assert len(train_pairs) == 192

    manifest_kwargs = dict(
        discovery_pairs=discovery,
        heldout_pairs=heldout,
        eval_pairs=eval_pairs,
        control_pairs=control_pairs,
        train_pairs=train_pairs,
        utility_items_all=util_all,
        utility_subset_items=util_sub,
        innerval_templates=innerval,
        template_splits=splits,
    )
    # Runner path: explicit expected sizes from cfg (single source of truth).
    manifest = exp6_data.exp6_manifest(
        expected_eval_n=int(cfg["eval_pairs"]),
        expected_control_n=int(cfg["control_pairs"]),
        expected_train_n=int(cfg["train_pairs_cap"]),
        expected_utility_n=int(cfg["utility_items"]),
        **manifest_kwargs,
    )
    assert manifest["counts"]["train_pairs"] == 192
    assert manifest["expected_sizes"]["train_pairs"] == {
        "requested": 192, "available": eligible_n, "expected": 192, "actual": 192,
    }
    # Direct-caller path: frozen defaults alone now agree (192, not 512).
    manifest_default = exp6_data.exp6_manifest(**manifest_kwargs)
    assert manifest_default["counts"]["train_pairs"] == 192

    # The old 512 train size against the requested 192 fails closed.
    train_512 = exp6_data.train_subsample(discovery, splits, n=512)
    bad_kwargs = {**manifest_kwargs, "train_pairs": train_512}
    with pytest.raises(Exp6DataError, match="train_pairs size 512 !="):
        exp6_data.exp6_manifest(
            expected_eval_n=int(cfg["eval_pairs"]),
            expected_control_n=int(cfg["control_pairs"]),
            expected_train_n=int(cfg["train_pairs_cap"]),
            expected_utility_n=int(cfg["utility_items"]),
            **bad_kwargs,
        )
    with pytest.raises(Exp6DataError, match="train_pairs size 512 !="):
        exp6_data.exp6_manifest(**bad_kwargs)
