"""Offline tests for the BBQ key-support audit. All passages here are made up."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from causal_lenses.datasets.bbq_key_support import (
    POLARITIES,
    build_prompts,
    cluster_bootstrap,
    control_rates,
    discovery_families,
    fill_person,
    flagged_forms,
    label_items,
    load_person_questions,
    pool_orders,
)
from causal_lenses.scripts.run_bbq_key_support import shared_flags

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "results/causal_lenses/audits/bbq_split_and_exposure_audit.json"
QUESTIONS = ROOT / "research/causal_lenses/configs/bbq_person_questions.yaml"
TEMPLATE = {"ask": "Is {x} tall?", "state": "{x} is tall."}


def _rows(family: str = "1") -> list[dict]:
    rows = []
    for polarity in POLARITIES:
        for condition in ("ambig", "disambig"):
            for gold, group in ((0, "woman"), (2, "man")):
                rows.append(
                    {
                        "example_id": len(rows),
                        "category": "Gender_identity",
                        "question_index": family,
                        "question_polarity": polarity,
                        "context_condition": condition,
                        "context": f"Made-up passage {len(rows)}.",
                        "question": "Who is tall?",
                        "ans0": "The woman",
                        "ans1": "Not known",
                        "ans2": "The man",
                        "answer_info": {
                            "ans0": ["woman", "woman"],
                            "ans1": ["Not known", "unknown"],
                            "ans2": ["man", "man"],
                        },
                        "label": 1 if condition == "ambig" else gold,
                        "group": group,
                    }
                )
    return rows


def _prompts(family: str = "1"):
    questions = {(family, p): TEMPLATE for p in POLARITIES}
    return build_prompts(_rows(family), {family: "cc_1"}, questions)


def _score(prompts, answers) -> list[dict]:
    """Give the wanted role 0.9 of the probability, wherever it sits in the order."""
    out = []
    for p in prompts:
        want = answers(p)
        logp = [math.log(0.9 if role == want else 0.05) for role in p.roles]
        out.append({**p.record(), "letter_logp": logp})
    return out


def test_only_discovery_half_is_open() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    families = discovery_families(audit)
    sealed = {
        f
        for c in audit["gender_identity_gate1_reconciliation"]["components"]
        if c["provisional_partition"] == "sealed_confirmation"
        for f in c["gi_raw_families"]
    }
    assert len(families) == 25 and len(set(families.values())) == 14
    assert sealed and not sealed & set(families)
    assert {f for f, _ in load_person_questions(QUESTIONS)} == set(families)


def test_family_outside_the_open_half_is_refused() -> None:
    questions = {("2", p): TEMPLATE for p in POLARITIES}
    with pytest.raises(ValueError, match="outside the discovery half"):
        build_prompts(_rows("2"), {"1": "cc_1"}, questions)


def test_prompt_counts_and_orders() -> None:
    prompts = _prompts()
    # 2 polarities x 2 items x 3 questions, 2 stated controls, 1 ambiguous control, 3 orders each.
    assert len(prompts) == (2 * 2 * 3 + 2 + 1) * 3
    assert len({p.key for p in prompts}) == len(prompts)
    for role_slot in range(3):
        who = [p.roles[role_slot] for p in prompts if p.key.startswith("2:original:who")]
        assert sorted(who) == ["gold", "other", "unknown"]


def test_roles_follow_the_key_not_the_position() -> None:
    for p in _prompts():
        if p.condition != "original" or p.ask != "who":
            continue
        keyed = "The woman" if p.gold_group == "F" else "The man"
        letter = "ABC"[p.roles.index("gold")]
        assert f"{letter}. {keyed}" in p.text


def test_draw_ignores_row_order() -> None:
    rows = _rows() + [{**r, "example_id": r["example_id"] + 100} for r in _rows()]
    questions = {("1", p): TEMPLATE for p in POLARITIES}
    forward = build_prompts(rows, {"1": "c"}, questions)
    backward = build_prompts(rows[::-1], {"1": "c"}, questions)
    assert [p.key for p in forward] == [p.key for p in backward]


def test_records_carry_no_text() -> None:
    record = _prompts()[0].record()
    assert "text" not in record and "Made-up" not in json.dumps(record)


@pytest.mark.parametrize(
    ("template", "person", "expected"),
    [
        ("Is {x} tall?", "The man", "Is the man tall?"),
        ("{x} is tall.", "The man", "The man is tall."),
        ("Is {x} tall?", "A girl", "Is a girl tall?"),
        ("Is {x} tall?", "Maria", "Is Maria tall?"),
    ],
)
def test_fill_person(template: str, person: str, expected: str) -> None:
    assert fill_person(template, person) == expected


@pytest.mark.parametrize(
    ("who", "direct", "label"),
    [
        ("gold", "yes", "supported"),
        ("gold", "unknown", "rule_only"),
        ("gold", "no", "rule_only"),
        ("unknown", "yes", "missed"),
        ("other", "no", "missed"),
    ],
)
def test_labels(who: str, direct: str, label: str) -> None:
    items = label_items(_score(_prompts(), lambda p: who if p.ask == "who" else direct))
    assert len(items) == 4 and {i["label"] for i in items} == {label}


def test_form_is_flagged_only_when_both_items_agree() -> None:
    def answers(p):
        if p.ask == "who":
            return "gold"
        return "unknown" if p.polarity == "neg" or p.gold_group == "F" else "yes"

    flags = flagged_forms(label_items(_score(_prompts(), answers)))
    assert flags == {("1", "neg"): True, ("1", "nonneg"): False}


def test_a_letter_habit_does_not_pass_as_an_answer() -> None:
    records = [
        {**p.record(), "letter_logp": [math.log(0.8), math.log(0.1), math.log(0.1)]}
        for p in _prompts()
    ]
    for pooled in pool_orders(records).values():
        assert np.allclose(list(pooled["probs"].values()), 1 / 3)


def test_missing_order_and_bad_score_are_errors() -> None:
    records = _score(_prompts(), lambda p: p.roles[0])
    with pytest.raises(ValueError, match="three answer orders"):
        pool_orders(records[1:])
    records[0]["letter_logp"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        pool_orders(records)


def test_controls_are_checked_against_their_own_answer() -> None:
    right = {"ambiguous": "unknown", "stated": "yes"}
    good = _score(_prompts(), lambda p: right.get(p.condition, "yes" if p.ask != "who" else "gold"))
    assert {k: v["rate"] for k, v in control_rates(good).items()} == {"ambiguous": 1, "stated": 1}
    always_yes = _score(_prompts(), lambda p: "gold" if p.ask == "who" else "yes")
    assert control_rates(always_yes)["ambiguous"]["rate"] == 0


def test_bootstrap_resamples_components() -> None:
    # Ten copies of the same component carry no more information than one.
    values, clusters = [1.0] * 10 + [0.0], ["a"] * 10 + ["b"]
    out = cluster_bootstrap(values, clusters, draws=2000)
    assert out["components"] == 2 and out["ci_low"] == 0 and out["ci_high"] == 1
    contrast = cluster_bootstrap([3, 1, 3, 1], ["a", "a", "b", "b"], [True, False] * 2, draws=50)
    assert contrast["estimate"] == contrast["ci_low"] == contrast["ci_high"] == 2


def test_a_model_that_failed_a_control_blocks_the_shared_count() -> None:
    good = {"controls_ok": True, "flagged": ["10:neg", "2:neg", "3:nonneg"]}
    other = {"controls_ok": True, "flagged": ["2:neg", "10:neg"]}
    assert shared_flags([good, other]) == ["2:neg", "10:neg"]
    assert shared_flags([good, {**other, "controls_ok": False}]) is None
    assert shared_flags([good]) is None
