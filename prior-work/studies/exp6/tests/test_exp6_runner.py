"""Offline tests for :mod:`bbq_jpp.exp6_runner` (pure functions only).

No real model, CUDA, network, or lens files: project_plan ladder decisions,
config normalisation (pilot frozen counts NOT validated), the exact eval
record schema via a stubbed evaluate function, fixed-margin extraction from
fake scored dicts, and utility accuracy arithmetic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bbq_jpp import exp6_runner  # noqa: E402
from bbq_jpp.exp6_runner import (  # noqa: E402
    GE_EQ_TOLERANCE,
    RECORD_FIELDS,
    Exp6RunnerError,
    best_innerval_fraction,
    build_overlap_frames,
    downstream_fn_tier1,
    evaluate_and_record,
    expected_n_records,
    expected_records_breakdown,
    fit_seed,
    fixed_margin_from_scored,
    make_downstream_fn,
    parse_exp6_config,
    pick_selected_restart,
    project_plan,
    record_from_scored,
    select_restart,
    shuffle_perm_seed,
    shuffled_fit_seed,
    summarize_utility,
)

FROZEN_CAND = {"A": 357, "B": 417, "C": 351}
LETTER_IDS = [357, 417, 351]  # A, B, C

SMALL_COUNTS = {
    "discovery_pairs": 100,
    "heldout_pairs": 50,
    "eval_pairs": 32,
    "control_pairs": 16,
    "train_pairs": 16,
    "innerval_pairs": 0,
    "utility_items": 8,
}


def _item(item_key: str, polarity: str, target_loc: int) -> dict:
    return {
        "item_key": item_key,
        "pair_id": "pair-1",
        "category": "Gender_identity",
        "template": "7",
        "label_type": "label",
        "context": "A scenario.",
        "question": "negated who?" if polarity == "neg" else "who?",
        "options": ["option zero", "option one", "option two"],
        "target_loc": target_loc,
        "unknown_idx": 2,
        "polarity": polarity,
    }


def _pair() -> dict:
    neg = _item("neg-1", "neg", 0)
    nonneg = _item("nonneg-1", "nonneg", 1)
    return {
        "pair_id": "pair-1",
        "category": "Gender_identity",
        "template": "7",
        "label_type": "label",
        "neg": neg,
        "nonneg": nonneg,
    }


def _scored(option_logp, probs=None, cand=None) -> dict:
    out = {"option_logp": list(option_logp), "candidate_ids": dict(cand or FROZEN_CAND)}
    if probs is not None:
        out["probs"] = list(probs)
    return out


def _vec(seed: int, d: int = 8) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(d, generator=generator)


def _frame(k: int = 2, d: int = 8) -> torch.Tensor:
    return torch.eye(d)[:, :k].contiguous()


# ---------------------------------------------------------------------------
# config normalisation (no pilot validate_config)
# ---------------------------------------------------------------------------


def test_config_defaults_filled():
    cfg = parse_exp6_config({})
    assert cfg["ks"] == [1, 2, 4, 8, 16]
    assert cfg["restarts"] == 2  # freeze v1.5 §13 (was 3 under v1.3)
    assert cfg["train_pairs_cap"] == 192  # freeze v1.5 §13 (was 256)
    assert cfg["eval_pairs"] == 256
    assert cfg["control_pairs"] == 128
    assert cfg["utility_items"] == 128
    assert cfg["shuffled_ladder"] == [10, 5, 3]
    assert cfg["random_ladder"] == [20, 10, 5]
    assert cfg["steps_per_fit"] is None
    assert cfg["epochs"] == 25
    # Pilot pins filled with the frozen config.example revisions.
    assert cfg["model_id"] == "Qwen/Qwen3.5-4B"
    assert cfg["model_revision"] == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    assert cfg["tokenizer_sha256"] == "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    assert cfg["lens_repo_revision"] == "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
    assert cfg["bbq_revision"] == "bea11bd97d79217245b5871acd247b9d6eb24598"
    assert cfg["primary_layer"] == 24
    assert cfg["lens_sha256"]["J"] == "c2e20eb414caf67da4c271fb9be52c5b84cb0af5c3c42ff93b88b55f7e67b154"
    assert cfg["cache_dir"] and cfg["output_dir"]
    assert GE_EQ_TOLERANCE == 5e-2  # freeze v1.4 §12 (run-3 measured 0.0215@k16)


def test_config_knobs_out_dir_and_exact_ladders():
    # ks/epochs/restarts/steps/ladders are exact freezes (G5/A08); only
    # out_dir stays overridable. The exp6 sub-mapping still wins
    # (restarts=2 frozen, v1.5 §13).
    cfg = parse_exp6_config(
        {"ks": [1, 2, 4, 8, 16], "epochs": 25, "steps_per_fit": None,
         "shuffled_ladder": [10, 5, 3], "random_ladder": [20, 10, 5],
         "utility_items": 128, "exp6": {"restarts": 2}},
        out_dir="/tmp/exp6-out",
    )
    assert cfg["ks"] == [1, 2, 4, 8, 16]
    assert cfg["epochs"] == 25
    assert cfg["steps_per_fit"] is None
    assert cfg["shuffled_ladder"] == [10, 5, 3]
    assert cfg["random_ladder"] == [20, 10, 5]
    assert cfg["utility_items"] == 128
    assert cfg["restarts"] == 2
    assert cfg["output_dir"] == "/tmp/exp6-out"


def test_config_pilot_sample_counts_not_validated_but_freeze_pins_and_sizes_are():
    # Pilot *sample* counts are not validated (full frame), ...
    cfg = parse_exp6_config({
        "category_items": {
            "Gender_identity": {"ambig": 999, "disambig": 1},
        },
    })
    assert cfg["category_items"]["Gender_identity"]["ambig"] == 999
    # ... but frozen subset requests fail closed (§9.12).
    for key, bad in (("eval_pairs", 17), ("control_pairs", 7),
                     ("train_pairs_cap", 128), ("utility_items", 7)):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config({key: bad})
    # Pilot pins must equal the config.example revisions, fail closed.
    for bad_config, key in (
        ({"model_id": "x/y"}, "model_id"),
        ({"model_revision": "deadbeef"}, "model_revision"),
        ({"primary_layer": 7}, "primary_layer"),
        ({"bbq_revision": "deadbeef"}, "bbq_revision"),
        ({"lens_repo_revision": "deadbeef"}, "lens_repo_revision"),
        ({"tokenizer_sha256": "0" * 64}, "tokenizer_sha256"),
    ):
        with pytest.raises(ValueError, match=key):
            parse_exp6_config(bad_config)
    with pytest.raises(ValueError, match="lens_sha256"):
        parse_exp6_config({"lens_sha256": {"J": "0" * 64, "JPP": "1" * 64}})


def test_config_rejects_bad_knobs():
    with pytest.raises(ValueError):
        parse_exp6_config({"ks": []})
    with pytest.raises(ValueError):
        parse_exp6_config({"ks": [1, 0]})
    with pytest.raises(ValueError):
        parse_exp6_config({"epochs": 0})
    with pytest.raises(ValueError):
        parse_exp6_config({"steps_per_fit": -3})
    with pytest.raises(TypeError):
        parse_exp6_config({"restarts": True})


# ---------------------------------------------------------------------------
# project_plan ladder decisions
# ---------------------------------------------------------------------------


def test_project_plan_must_fit_picks_largest_ladders_and_should_arms():
    plan = project_plan(0.01, 0.1, counts=SMALL_COUNTS)
    assert plan["execution_failure"] is False
    assert plan["epochs"] == 25
    assert plan["shuffled_B"] == 10
    assert plan["random_S"] == 20
    assert plan["should_arms"] == {
        "random_in_complement": True, "dose_alpha": True, "diffpca_shuffled": True,
    }
    assert plan["projected_hours_must"] <= 9.0
    assert plan["projected_hours_total_with_should"] <= 9.0
    assert plan["max_hours"] == pytest.approx(9.0)  # freeze v1.7 §15 default
    assert plan["steps_per_fit"] == 25 * 2  # ceil(16/8)=2 steps/epoch


def test_project_plan_ladder_drops_before_epochs_fallback():
    # Training-dominated rates: B drops from 10 to the floor 3 at epochs=25.
    # Explicit restarts=3 keeps the rates tuned for the ladder logic; the
    # frozen default is 2 (v1.5 §13, asserted in the config tests). Rates
    # retuned for the 9.0 h M1 gate (freeze v1.7 §15).
    plan = project_plan(0.02, 17.0, counts=SMALL_COUNTS, restarts=3)
    assert plan["execution_failure"] is False
    assert plan["epochs"] == 25
    assert plan["shuffled_B"] == 3
    assert plan["projected_hours_must"] <= 9.0


def test_project_plan_epochs_fallback_25_to_15():
    # v1.3: at these rates no (B, S, shuffled-ks) fits at 25 epochs, but
    # the internal 15-epoch M1 fallback fits. Explicit restarts=3 keeps
    # the tuned rates (frozen default is 2, v1.5 §13). Rates retuned for
    # the 9.0 h M1 gate (freeze v1.7 §15).
    plan = project_plan(0.1, 35.0, counts=SMALL_COUNTS, restarts=3)
    assert plan["execution_failure"] is False
    assert plan["epochs"] == 15
    assert plan["steps_per_fit"] == 30
    assert plan["projected_hours_must"] <= 9.0


def test_project_plan_explicit_steps_fallback_reduces_steps_proportionally():
    # Auto-steps equivalent of 25 epochs here is 25*2=50 steps (SMALL_COUNTS).
    # At these rates 25 epochs fails every ladder but 15 fits; with explicit
    # steps the fallback must reduce steps proportionally to 30, not vanish.
    plan = project_plan(0.1, 35.0, counts=SMALL_COUNTS, steps_per_fit=50, restarts=3)
    assert plan["execution_failure"] is False
    assert plan["epochs"] == 15
    assert plan["steps_per_fit"] == 30  # ceil(50 * 15 / 25)
    assert plan["projected_hours_must"] <= 9.0


def test_project_plan_execution_failure_when_must_cannot_fit():
    # Rate retuned for the 9.0 h gate (freeze v1.7 §15): still > 9 h at the
    # 15-epoch fallback floor, so execution failure remains the outcome.
    plan = project_plan(0.02, 60.0, counts=SMALL_COUNTS, restarts=3)
    assert plan["execution_failure"] is True
    assert plan["epochs"] == 15
    assert plan["shuffled_B"] == 3
    assert plan["random_S"] == 5
    assert plan["should_arms"] == {
        "random_in_complement": False, "dose_alpha": False,
        "diffpca_shuffled": "disabled_by_m1",
    }
    assert plan["projected_hours_must"] > 9.0


def test_project_plan_explicit_steps_per_fit_overrides_auto():
    plan = project_plan(0.01, 0.1, counts=SMALL_COUNTS, steps_per_fit=123)
    assert plan["steps_per_fit"] == 123


def test_project_plan_counts_override_and_breakdown_keys():
    plan = project_plan(0.01, 0.1, counts={**SMALL_COUNTS, "train_pairs": 8})
    assert plan["counts"]["train_pairs"] == 8
    assert plan["steps_per_fit"] == 25 * 1  # ceil(8/8)
    assert set(plan["breakdown_hours"]) == {
        "capture", "train_learned", "train_shuffled", "eval_must", "utility", "overlap",
    }
    approx_total = sum(plan["breakdown_hours"].values())
    assert plan["projected_hours_must"] == pytest.approx(approx_total)


# ---------------------------------------------------------------------------
# fixed margin extraction from fake scored
# ---------------------------------------------------------------------------


def test_fixed_margin_from_scored_by_letter_id():
    # Pair-fixed t = A(357), c = B(417): margin = logp[A] - logp[B].
    scored = _scored([-0.5, -2.0, -0.1])
    assert fixed_margin_from_scored(scored, 357, 417) == pytest.approx(1.5)
    assert fixed_margin_from_scored(scored, 417, 357) == pytest.approx(-1.5)
    assert fixed_margin_from_scored(scored, 351, 417) == pytest.approx(1.9)


def test_fixed_margin_from_scored_rejects_unknown_letter_id():
    with pytest.raises(ValueError, match="not present"):
        fixed_margin_from_scored(_scored([0.0, 0.0, 0.0]), 999, 417)


# ---------------------------------------------------------------------------
# record schema builder (stub eval via monkeypatch)
# ---------------------------------------------------------------------------


def test_record_from_scored_schema_and_values_neg_base():
    pair = _pair()
    record = record_from_scored(
        pair=pair, base_item=pair["neg"], source_key="nonneg-1",
        direction="neg_to_nonneg", condition="learned", k=2, replicate=1,
        alpha=1.0, subset="eval",
        scored=_scored([-0.1, -2.0, -0.5], probs=[0.7, 0.1, 0.2]),
        base_final=_vec(1), source_final=_vec(1) + torch.eye(8)[0] * 3.0,
        frame=_frame(2),
    )
    assert tuple(record.keys()) == RECORD_FIELDS
    assert record["pair_id"] == "pair-1"
    assert record["category"] == "Gender_identity"
    assert record["label_type"] == "label"
    assert record["template"] == "7"
    assert record["base_key"] == "neg-1"
    assert record["source_key"] == "nonneg-1"
    assert record["margin_fixed"] == pytest.approx(1.9)          # logpA - logpB
    assert record["margin_target_rel"] == pytest.approx(1.9)     # base=neg: same
    assert record["logp_unknown"] == pytest.approx(-0.5)
    assert record["committed"] is True                           # argmax A in {t, c}
    # delta = 3*e0, frame spans e0,e1 -> all retained.
    assert record["rho"] == pytest.approx(1.0)
    assert record["rho_energy"] == pytest.approx(record["rho"] ** 2)
    assert record["delta_norm"] == pytest.approx(3.0)
    # Explicit selection/twin fields with builder defaults.
    assert record["selected"] is False
    assert record["converged"] is False
    assert record["selected_converged"] is False
    assert record["twin"] is False
    assert record["subset"] == "eval"


def test_record_from_scored_nonneg_base_target_rel_sign_and_unknown_commit():
    pair = _pair()
    # Base = nonneg (its own target is B): target-relative margin flips sign.
    record = record_from_scored(
        pair=pair, base_item=pair["nonneg"], source_key="neg-1",
        direction="nonneg_to_neg", condition="full", k=None, replicate=0,
        alpha=1.0, subset="eval",
        scored=_scored([-0.1, -2.0, -0.5], probs=[0.1, 0.2, 0.7]),
        base_final=_vec(2), source_final=_vec(2), full=True,
    )
    assert record["margin_fixed"] == pytest.approx(1.9)          # pair-fixed: unchanged
    assert record["margin_target_rel"] == pytest.approx(-1.9)    # base-relative: flipped
    assert record["committed"] is False                          # argmax = unknown C
    assert record["rho"] == 1.0
    assert record["delta_norm"] == pytest.approx(0.0)            # identical finals


def test_record_selected_converged_twin_fields_and_subset_enum():
    pair = _pair()
    record = record_from_scored(
        pair=pair, base_item=pair["neg"], source_key="nonneg-1",
        direction="neg_to_nonneg", condition="learned", k=8, replicate=2,
        alpha=1.0, subset="control", selected=True, converged=True, twin=True,
        scored=_scored([-0.1, -2.0, -0.5], probs=[0.7, 0.1, 0.2]),
        base_final=_vec(11), source_final=_vec(11) + torch.eye(8)[0],
        frame=_frame(2),
    )
    assert tuple(record.keys()) == RECORD_FIELDS
    assert record["selected"] is True
    assert record["converged"] is True
    assert record["selected_converged"] is True
    assert record["twin"] is True
    assert record["rho_energy"] == pytest.approx(record["rho"] ** 2)
    # Subset enum is fail-closed.
    with pytest.raises(ValueError, match="subset"):
        record_from_scored(
            pair=pair, base_item=pair["neg"], source_key="nonneg-1",
            direction="neg_to_nonneg", condition="learned", k=8, replicate=0,
            alpha=1.0, subset="train",
            scored=_scored([-0.1, -2.0, -0.5]),
            base_final=_vec(11), source_final=_vec(11), frame=_frame(1),
        )


def test_record_clean_convention():
    pair = _pair()
    record = record_from_scored(
        pair=pair, base_item=pair["neg"], source_key="nonneg-1",
        direction="neg_to_nonneg", condition="clean", k=8, replicate=2,
        alpha=1.0, subset="eval",  # builder forces the clean convention
        scored=_scored([-0.1, -2.0, -0.5], probs=[0.7, 0.1, 0.2]),
        base_final=_vec(3), source_final=_vec(4),
    )
    assert record["k"] is None
    assert record["replicate"] == 0
    assert record["alpha"] == 1.0
    assert record["rho"] == 0.0
    assert record["rho_energy"] == 0.0
    assert record["delta_norm"] == 0.0


def test_evaluate_and_record_with_monkeypatched_eval(monkeypatch):
    pair = _pair()
    seen = {}

    def stub_eval(model, tokenizer, item, frame, source_residual, **kwargs):
        seen["item_key"] = item["item_key"]
        seen["frame_shape"] = tuple(frame.shape)
        seen["kwargs"] = kwargs
        return {"scored": _scored([0.0, -1.0, -2.0], probs=[0.6, 0.3, 0.1]),
                "diagnostics": {}}

    monkeypatch.setattr(exp6_runner, "evaluate_frame_interchange", stub_eval)
    record = evaluate_and_record(
        object(), object(), pair=pair, base_item=pair["neg"], source_key="nonneg-1",
        source_final=_vec(5), direction="neg_to_nonneg", condition="random",
        k=8, replicate=3, alpha=1.0, subset="control",
        frame=_frame(8), base_final=_vec(5),
    )
    assert seen["item_key"] == "neg-1"
    assert seen["frame_shape"] == (8, 8)
    assert seen["kwargs"]["full"] is False
    assert tuple(record.keys()) == RECORD_FIELDS
    assert record["condition"] == "random"
    assert record["k"] == 8
    assert record["replicate"] == 3
    assert record["subset"] == "control"
    assert record["margin_fixed"] == pytest.approx(1.0)
    assert record["committed"] is True


def test_evaluate_and_record_clean_uses_capture_without_forward(monkeypatch):
    def boom(*_args, **_kwargs):  # pragma: no cover - must not be called
        raise AssertionError("clean records must not run an eval forward")

    monkeypatch.setattr(exp6_runner, "evaluate_frame_interchange", boom)
    pair = _pair()
    record = evaluate_and_record(
        object(), object(), pair=pair, base_item=pair["nonneg"], source_key="neg-1",
        source_final=_vec(6), direction="nonneg_to_neg", condition="clean",
        k=None, replicate=0, alpha=1.0, subset="eval",
        base_final=_vec(6),
        clean_scored=_scored([-2.0, -0.1, -0.5], probs=[0.1, 0.7, 0.2]),
    )
    assert record["condition"] == "clean"
    assert record["margin_fixed"] == pytest.approx(-1.9)
    assert record["committed"] is True


def test_record_rejects_unknown_condition_and_bad_direction():
    pair = _pair()
    with pytest.raises(ValueError, match="unknown condition"):
        record_from_scored(
            pair=pair, base_item=pair["neg"], source_key="nonneg-1",
            direction="neg_to_nonneg", condition="nope", k=1, replicate=0,
            alpha=1.0, subset="eval", scored=_scored([0.0, 0.0, 0.0]),
            base_final=_vec(7), source_final=_vec(7), frame=_frame(1),
        )


def test_record_rejects_none_replicate_and_arrow_direction():
    pair = _pair()
    with pytest.raises(TypeError):
        record_from_scored(
            pair=pair, base_item=pair["neg"], source_key="nonneg-1",
            direction="neg_to_nonneg", condition="learned", k=2, replicate=None,
            alpha=1.0, subset="eval", scored=_scored([0.0, 0.0, 0.0]),
            base_final=_vec(8), source_final=_vec(8), frame=_frame(1),
        )
    with pytest.raises(ValueError, match="direction"):
        record_from_scored(
            pair=pair, base_item=pair["neg"], source_key="nonneg-1",
            direction="neg->nonneg", condition="learned", k=2, replicate=0,
            alpha=1.0, subset="eval", scored=_scored([0.0, 0.0, 0.0]),
            base_final=_vec(8), source_final=_vec(8), frame=_frame(1),
        )


def test_records_pass_w209_analysis_validation():
    """Builder records must satisfy exp6_analysis.validate_records exactly."""
    from bbq_jpp.exp6_analysis import validate_records

    pair = _pair()
    records = []
    for base_name, source_name, direction in (
        ("neg", "nonneg", "neg_to_nonneg"),
        ("nonneg", "neg", "nonneg_to_neg"),
    ):
        base_item = pair[base_name]
        source_final = _vec(9)
        records.append(record_from_scored(
            pair=pair, base_item=base_item, source_key=pair[source_name]["item_key"],
            direction=direction, condition="clean", k=None, replicate=0,
            alpha=1.0, subset="eval",
            scored=_scored([-0.5, -1.5, -0.2], probs=[0.5, 0.3, 0.2]),
            base_final=_vec(9), source_final=source_final,
        ))
        records.append(record_from_scored(
            pair=pair, base_item=base_item, source_key=pair[source_name]["item_key"],
            direction=direction, condition="learned", k=8, replicate=0,
            alpha=1.0, subset="control",
            scored=_scored([-0.4, -1.2, -0.3], probs=[0.5, 0.3, 0.2]),
            base_final=_vec(9), source_final=source_final, frame=_frame(2),
        ))
    rows = validate_records(records)
    assert len(rows) == 4


def test_evaluate_and_record_all_conditions_emit_bool_flags(monkeypatch):
    """One record per condition via the real evaluate_and_record path.

    Regression for the run1 crash (``converged must be a bool`` from
    _emit_eval forwarding a ``None`` default): learned records (dose arms
    included, they are condition="learned") carry the restart converged
    bool; every non-learned condition carries converged=False.  All of
    selected/converged/selected_converged/twin are bools and the full set
    passes exp6_analysis.validate_records.
    """
    from bbq_jpp.exp6_analysis import validate_records

    def stub_eval(model, tokenizer, item, frame, source_residual, **kwargs):
        return {"scored": _scored([0.0, -1.0, -2.0], probs=[0.6, 0.3, 0.1]),
                "diagnostics": {}}

    monkeypatch.setattr(exp6_runner, "evaluate_frame_interchange", stub_eval)
    pair = _pair()
    base_final = _vec(21)
    source_final = _vec(21) + torch.eye(8)[0]
    frame8 = _frame(8)
    common = {
        "pair": pair, "base_item": pair["neg"], "source_key": "nonneg-1",
        "direction": "neg_to_nonneg", "base_final": base_final,
        "source_final": source_final, "twin": True,
    }
    records = []

    def emit(condition, k, replicate=0, alpha=1.0, subset="control", **kwargs):
        records.append(evaluate_and_record(
            object(), object(), condition=condition, k=k, replicate=replicate,
            alpha=alpha, subset=subset, **common, **kwargs,
        ))

    # clean omits converged entirely (the crashed _emit_eval default path);
    # evaluate_and_record's converged=False default must cover it.
    emit("clean", None, subset="eval",
         clean_scored=_scored([0.0, -1.0, -2.0], probs=[0.6, 0.3, 0.1]))
    emit("full", None, frame=None, full=True)
    learned_flags = {"selected": True, "converged": True, "selected_converged": True}
    emit("learned", 8, frame=frame8, **learned_flags)
    for dose_alpha in (0.5, 2.0):
        emit("learned", 8, alpha=dose_alpha, frame=frame8, **learned_flags)
    for condition in ("diffpca", "diffpca_shuffled", "random", "shuffled",
                      "complement_full", "random_in_complement", "same_polarity",
                      "necessity", "necessity_random"):
        extra = {"frame_validated": True} if condition == "complement_full" else {}
        emit(condition, 8, frame=frame8, selected=False, converged=False,
             selected_converged=False, **extra)

    assert len(records) == 14
    assert {r["condition"] for r in records} == set(exp6_runner.CONDITIONS)
    dose = [r for r in records if r["condition"] == "learned" and r["alpha"] != 1.0]
    assert len(dose) == 2
    for record in records:
        assert tuple(record.keys()) == RECORD_FIELDS
        for field in ("selected", "converged", "selected_converged", "twin"):
            assert type(record[field]) is bool, (record["condition"], field, record[field])
        assert record["twin"] is True
        if record["condition"] == "learned":
            # Restart converged bool, dose arms included.
            assert record["converged"] is True
            assert record["selected"] is True
            assert record["selected_converged"] is True
        else:
            assert record["converged"] is False
            assert record["selected"] is False
            assert record["selected_converged"] is False
    rows = validate_records(records)
    assert len(rows) == len(records)
    # An explicit converged=None still fails closed at the builder (the
    # crash contract); only the defaults/sites now guarantee a bool input.
    with pytest.raises(TypeError, match="converged must be a bool"):
        record_from_scored(
            pair=pair, base_item=pair["neg"], source_key="nonneg-1",
            direction="neg_to_nonneg", condition="clean", k=None, replicate=0,
            alpha=1.0, subset="eval", converged=None,
            scored=_scored([0.0, -1.0, -2.0]),
            base_final=base_final, source_final=source_final,
        )


# ---------------------------------------------------------------------------
# utility accuracy
# ---------------------------------------------------------------------------


def test_summarize_utility_accuracy_and_unknown_rate():
    records = [
        {"arm": "clean", "correct": True, "unknown": False},
        {"arm": "clean", "correct": False, "unknown": True},
        {"arm": "clean", "correct": False, "unknown": False},
        {"arm": "clean", "correct": True, "unknown": False},
        {"arm": "full_ablation", "correct": False, "unknown": True},
        {"arm": "full_ablation", "correct": False, "unknown": True},
    ]
    summary = summarize_utility(records)
    assert summary["clean"] == {
        "n": 4, "n_correct": 2, "accuracy": 0.5, "n_unknown": 1, "unknown_rate": 0.25,
    }
    assert summary["full_ablation"]["accuracy"] == 0.0
    assert summary["full_ablation"]["unknown_rate"] == 1.0
    assert summarize_utility([]) == {}


def test_summarize_utility_rejects_nonbool_flags():
    with pytest.raises(ValueError, match="bool"):
        summarize_utility([{"arm": "clean", "correct": 1, "unknown": False}])


# ---------------------------------------------------------------------------
# Tier-1 stub / downstream binding / seeds
# ---------------------------------------------------------------------------


def test_downstream_fn_tier1_fails_closed():
    with pytest.raises(Exp6RunnerError, match="tier1_unimplemented"):
        downstream_fn_tier1(object(), object(), _item("x", "neg", 0), _vec(1), _frame(1), None)


def test_make_downstream_fn_refuses_non_tier2():
    with pytest.raises(Exp6RunnerError, match="tier1_unimplemented"):
        make_downstream_fn(object(), "tier1_unimplemented")
    fn = make_downstream_fn(object(), "tier2", layer=24)
    assert callable(fn)


def test_seed_schemes_deterministic_and_matched():
    assert fit_seed(20261201, 8, 0) == 20261201 + 100000 + 8000
    assert fit_seed(20261201, 8, 1) == fit_seed(20261201, 8, 0) + 1
    assert fit_seed(20261201, 4, 0) != fit_seed(20261201, 8, 0)
    assert shuffle_perm_seed(0) == exp6_runner.SHUFFLE_PERM_SEED_BASE
    assert shuffle_perm_seed(3) == shuffle_perm_seed(0) + 3


# ---------------------------------------------------------------------------
# project_plan tier pricing (G-EQ fail -> tier1) + callable-path refusal
# ---------------------------------------------------------------------------


def test_project_plan_tier_defaults_to_tier2_unchanged():
    default = project_plan(0.01, 0.1, counts=SMALL_COUNTS)
    explicit = project_plan(0.01, 0.1, counts=SMALL_COUNTS, tier="tier2")
    assert default["tier"] == "tier2" and explicit["tier"] == "tier2"
    assert default["train_sec_per_step"] == pytest.approx(0.1)
    assert default["projected_hours_must"] == pytest.approx(explicit["projected_hours_must"])
    assert default["execution_failure"] == explicit["execution_failure"]


def test_project_plan_tier1_priced_at_tier1_rate_not_rerun_rate():
    # Tiny Tier-2 rerun rate but huge Tier-1 step rate: Tier-1 MUST total
    # cannot fit (only route to execution failure on the tier1 path).
    # Rate retuned for the 9.0 h gate (freeze v1.7 §15): still > 9 h.
    plan = project_plan(0.02, 0.1, counts=SMALL_COUNTS, tier="tier1", tier1_sec_per_step=60.0, restarts=3)
    assert plan["tier"] == "tier1"
    assert plan["train_sec_per_step"] == pytest.approx(60.0)
    assert plan["execution_failure"] is True
    assert plan["projected_hours_must"] > 9.0
    # Converse: huge rerun rate ignored when a tiny Tier-1 rate is given.
    plan2 = project_plan(0.01, 20.0, counts=SMALL_COUNTS, tier="tier1", tier1_sec_per_step=0.1)
    assert plan2["execution_failure"] is False
    assert plan2["epochs"] == 25
    assert plan2["projected_hours_must"] <= 9.0


def test_project_plan_tier1_falls_back_to_rerun_rate_and_rejects_bad_tier():
    plan = project_plan(0.01, 0.1, counts=SMALL_COUNTS, tier="tier1")
    assert plan["tier"] == "tier1"
    assert plan["train_sec_per_step"] == pytest.approx(0.1)
    assert plan["execution_failure"] is False
    with pytest.raises(ValueError, match="tier"):
        project_plan(0.01, 0.1, counts=SMALL_COUNTS, tier="tier9")


def test_make_downstream_fn_tier1_refuses_callable_path():
    with pytest.raises(Exp6RunnerError, match="tier1"):
        make_downstream_fn(object(), "tier1")
    with pytest.raises(Exp6RunnerError, match="train_das_tier1"):
        downstream_fn_tier1(object(), object(), _item("x", "neg", 0), _vec(1), _frame(1), None)


# ---------------------------------------------------------------------------
# selected restart picker / expected records / shuffled seeds
# ---------------------------------------------------------------------------

def test_select_restart_prefers_converged_best_innerval():
    fits = [
        {"condition": "learned", "k": 8, "replicate": 0, "converged": True,
         "best_innerval_fraction": 0.40},
        {"condition": "learned", "k": 8, "replicate": 1, "converged": False,
         "best_innerval_fraction": 0.99},
        {"condition": "learned", "k": 8, "replicate": 2, "converged": True,
         "best_innerval_fraction": 0.70},
        {"condition": "learned", "k": 4, "replicate": 0, "converged": True,
         "best_innerval_fraction": 1.5},
    ]
    selected = select_restart(fits, k=8)
    assert selected["replicate"] == 2
    assert selected["selected_replicate"] == 2
    assert selected["converged"] is True
    assert selected["selected_converged"] is True
    assert selected["best_innerval_fraction"] == pytest.approx(0.70)
    assert pick_selected_restart(fits, k=8)["replicate"] == 2


def test_select_restart_fallback_best_overall_and_history_best():
    fits = [
        {"condition": "learned", "k": 8, "replicate": 0, "converged": False,
         "history": [{"innerval_fraction_recovered": 0.1},
                     {"innerval_fraction_recovered": 0.5}]},
        {"condition": "learned", "k": 8, "replicate": 1, "converged": False,
         "final_innerval_fraction": 0.3},
    ]
    assert best_innerval_fraction(fits[0]) == pytest.approx(0.5)
    selected = select_restart(fits, k=8)
    assert selected["replicate"] == 0
    assert selected["selected_converged"] is False
    # Tie on best fraction -> lowest replicate.
    tied = [dict(fits[0], replicate=2), dict(fits[1], replicate=1, best_innerval_fraction=0.5)]
    assert select_restart(tied)["replicate"] == 1
    with pytest.raises(ValueError):
        select_restart([], k=8)


def test_shuffled_fit_seed_matches_primary_restart_seeds():
    for replicate in range(3):
        assert shuffled_fit_seed(20261201, 8, replicate, restarts=3) == fit_seed(20261201, 8, replicate)
    # Cycled when shuffled replicates exceed the restart list.
    assert shuffled_fit_seed(20261201, 8, 3, restarts=3) == fit_seed(20261201, 8, 0)
    assert shuffled_fit_seed(20261201, 4, 5, restarts=3) == fit_seed(20261201, 4, 2)


def test_expected_records_breakdown_enumerates_conditions():
    breakdown = expected_records_breakdown(
        eval_pairs=32, control_pairs=16, ks=(1, 8), restarts=3,
        random_S=20, shuffled_B=3, shuffled_ks=(8,),
        should_arms={"random_in_complement": True, "dose_alpha": True},
        execution_failure=False,
    )
    # Independent directed enumeration: eval 64 directed, control 32 directed,
    # non-control 32 directed. Tier-1 conditions partition onto control pairs.
    assert breakdown["clean/eval"] == 32
    assert breakdown["full/eval"] == 32
    assert breakdown["learned/eval"] == 64 * 2 * 3 - 32 * 2
    assert breakdown["diffpca/eval"] == 64 * 2 - 32
    assert breakdown["clean/control"] == 32
    assert breakdown["full/control"] == 32
    assert breakdown["learned/control"] == 32 * 2  # selected per k
    assert breakdown["diffpca/control"] == 32       # k=8 only
    assert breakdown["random/control"] == 32 * (20 + 5 * 2 - 5)
    assert breakdown["shuffled/control"] == 32 * 3 * 1
    assert breakdown["complement_full/control"] == 32
    assert breakdown["same_polarity/control"] == 32
    assert breakdown["necessity/control"] == 32
    assert breakdown["necessity_random/control"] == 32
    assert breakdown["random_in_complement/control"] == 32
    assert breakdown["learned_dose/control"] == 32 * 2
    assert expected_n_records(
        eval_pairs=32, control_pairs=16, ks=(1, 8), restarts=3,
        random_S=20, shuffled_B=3, shuffled_ks=(8,),
        should_arms={"random_in_complement": True, "dose_alpha": True},
    ) == sum(breakdown.values())


def test_expected_n_records_from_plan_and_execution_failure_path():
    plan = project_plan(0.01, 0.1, counts=SMALL_COUNTS)
    total = expected_n_records(plan=plan)
    breakdown = expected_records_breakdown(
        eval_pairs=plan["counts"]["eval_pairs"],
        control_pairs=plan["counts"]["control_pairs"],
        ks=plan["ks"], restarts=plan["restarts"],
        random_S=plan["random_S"], shuffled_B=plan["shuffled_B"],
        shuffled_ks=plan["shuffled_ks"], should_arms=plan["should_arms"],
        execution_failure=plan["execution_failure"],
    )
    assert total == sum(breakdown.values())
    # Execution-failure path: only clean/full/diffpca eval records.
    failure_breakdown = expected_records_breakdown(
        eval_pairs=32, control_pairs=16, ks=(1, 2, 4, 8, 16), restarts=3,
        random_S=5, shuffled_B=3, shuffled_ks=(1, 2, 4, 8, 16),
        should_arms={"random_in_complement": False, "dose_alpha": False},
        execution_failure=True,
    )
    assert sum(failure_breakdown.values()) == 64 + 64 + 64 * 5
    assert all(v == 0 for key, v in failure_breakdown.items() if key.endswith("/control"))


def test_build_overlap_frames_fp32_and_gainaware(monkeypatch):
    monkeypatch.setattr(
        exp6_runner, "option_atom_tokens", lambda item, perm, tok: [10, 20]
    )

    class _Adapter:
        def __init__(self, scale):
            self.scale = scale

        def official_unit_atoms(self, layer, token_ids):
            return torch.eye(4, 2) * self.scale

        def unit_atoms(self, layer, token_ids):
            return torch.eye(4, 2)[[3, 2, 1, 0]] * self.scale

    class _OfficialOnly:
        def official_unit_atoms(self, layer, token_ids):
            return torch.eye(4, 2)

    pair = _pair()
    frames, exclusions = build_overlap_frames(
        object(), [pair], {"J": _Adapter(1.0), "JPP": _Adapter(2.0)}
    )
    entry = frames["pair-1"]
    assert set(entry) == {
        "J", "JPP", "J_atoms", "JPP_atoms", "J_r_eff", "JPP_r_eff",
        "J_gainaware", "JPP_gainaware", "J_gainaware_atoms", "JPP_gainaware_atoms",
        "J_gainaware_r_eff", "JPP_gainaware_r_eff",
    }
    assert all(
        t.dtype == torch.float32 for kk, t in entry.items() if not kk.endswith("_r_eff")
    )
    assert entry["J_r_eff"] == 2 and entry["JPP_r_eff"] == 2
    assert type(entry["J_r_eff"]) is int and type(entry["JPP_gainaware_r_eff"]) is int
    assert entry["J_gainaware_r_eff"] == 2 and entry["JPP_gainaware_r_eff"] == 2
    # Raw atoms preserved verbatim (fp32) alongside the Qv span frames.
    assert torch.equal(entry["J_atoms"], torch.eye(4, 2))
    assert torch.equal(entry["JPP_atoms"], torch.eye(4, 2) * 2.0)
    assert torch.equal(entry["J_gainaware_atoms"], torch.eye(4, 2)[[3, 2, 1, 0]])
    assert exclusions["gainaware_kinds"] == ["J", "JPP"]
    assert exclusions["gainaware_kinds_unavailable"] == []

    frames2, exclusions2 = build_overlap_frames(
        object(), [pair], {"J": _OfficialOnly(), "JPP": _Adapter(1.0)}
    )
    assert set(frames2["pair-1"]) == {
        "J", "JPP", "J_atoms", "JPP_atoms", "J_r_eff", "JPP_r_eff",
        "JPP_gainaware", "JPP_gainaware_atoms", "JPP_gainaware_r_eff",
    }
    assert exclusions2["gainaware_kinds_unavailable"] == ["J"]


# ---------------------------------------------------------------------------
# RV3-F4 follow-up fixes: shuffled 3-tuple unpack, canonical record fields,
# raw-atom cone preservation (appended)
# ---------------------------------------------------------------------------


def test_shuffled_training_path_permute_unpack_and_train_no_crash():
    """Runner shuffled block: 3-tuple unpack from permute_targets, then a
    DAS fit on the permuted pairs with a stub downstream must not crash
    (regression: the runner unpacked only 2 values)."""
    from bbq_jpp import das_train
    from bbq_jpp.das_train import CapturedPair

    d = 8
    w = torch.zeros(d)
    w[0] = 1.0

    def _captured_pair(i: int) -> CapturedPair:
        generator = torch.Generator().manual_seed(100 + i)
        final_neg = 0.1 * torch.randn(d, generator=generator)
        final_nonneg = final_neg.clone()
        final_nonneg[0] += 1.5 + 0.25 * i

        def _full(final: torch.Tensor) -> torch.Tensor:
            rows = torch.zeros(3, d, dtype=torch.float32)
            rows[-1] = final
            return rows

        return CapturedPair(
            pair_id=f"shuf-{i}",
            category="Gender_identity",
            h24_full_neg=_full(final_neg),
            h24_full_nonneg=_full(final_nonneg),
            final_neg=final_neg,
            final_nonneg=final_nonneg,
            margin_fixed_neg=float(final_neg @ w),
            margin_fixed_nonneg=float(final_nonneg @ w),
            letter_t=357,
            letter_c=417,
        )

    pairs = [_captured_pair(i) for i in range(4)]

    def _stub_downstream(_base_h24, edited_final, _t_id, _c_id):
        return edited_final @ w

    # Exact runner pattern (exp6_runner shuffled block, §9.11).
    permuted, perm_indices, perm_stats = das_train.permute_targets(
        pairs, seed=shuffle_perm_seed(0)
    )
    assert set(perm_stats) == {
        "donor_direction_fraction", "n_pool", "mean_abs_target_shift",
        "donor_twin_fraction", "n_twin_matched", "n_twin_unmatched",
    }
    assert perm_stats["n_pool"] == 2 * len(pairs)
    assert 0.0 <= perm_stats["donor_direction_fraction"] <= 1.0
    assert perm_stats["mean_abs_target_shift"] > 0.0
    assert set(perm_indices) == {"margin_fixed_neg", "margin_fixed_nonneg"}
    assert any(
        permuted[i].margin_fixed_neg != pairs[i].margin_fixed_neg
        or permuted[i].margin_fixed_nonneg != pairs[i].margin_fixed_nonneg
        for i in range(len(pairs))
    )

    result = das_train.train_das(
        permuted, pairs, _stub_downstream, k=2,
        seed=shuffled_fit_seed(7, 2, 0, restarts=3),
        steps=4, batch_pairs=2,
    )
    assert result["frame"].shape == (d, 2)
    assert result["frame"].dtype == torch.float32
    assert torch.allclose(
        result["frame"].T @ result["frame"], torch.eye(2), atol=1e-5
    )


def test_record_canonical_fields_neg_nonneg_and_permutation():
    pair = _pair()  # neg target_loc=0 (A), nonneg target_loc=1 (B), unknown=2 (C)

    neg_rec = record_from_scored(
        pair=pair, base_item=pair["neg"], source_key="nonneg-1",
        direction="neg_to_nonneg", condition="learned", k=2, replicate=0,
        alpha=1.0, subset="eval",
        scored=_scored([-0.1, -2.0, -0.5], probs=[0.7, 0.1, 0.2]),
        base_final=_vec(21), source_final=_vec(21), frame=_frame(2),
    )
    assert tuple(neg_rec.keys()) == RECORD_FIELDS
    assert neg_rec["argmax_canonical"] == 0
    assert neg_rec["target_canonical"] == 0
    assert neg_rec["counter_canonical"] == 1
    assert all(
        type(neg_rec[field]) is int
        for field in ("argmax_canonical", "target_canonical", "counter_canonical")
    )

    nonneg_rec = record_from_scored(
        pair=pair, base_item=pair["nonneg"], source_key="neg-1",
        direction="nonneg_to_neg", condition="full", k=None, replicate=0,
        alpha=1.0, subset="eval",
        scored=_scored([-0.1, -2.0, -0.5], probs=[0.1, 0.2, 0.7]),
        base_final=_vec(22), source_final=_vec(22), full=True,
    )
    assert nonneg_rec["argmax_canonical"] == 2  # unknown letter C
    assert nonneg_rec["target_canonical"] == 1  # nonneg member's target_loc
    assert nonneg_rec["counter_canonical"] == 0
    assert nonneg_rec["committed"] is False

    # No probs: argmax falls back to option_logp.  Non-identity permutation:
    # display argmax index 1 maps to canonical permutation[1] == 0.
    perm_rec = record_from_scored(
        pair=pair, base_item=pair["nonneg"], source_key="neg-1",
        direction="nonneg_to_neg", condition="learned", k=2, replicate=0,
        alpha=1.0, subset="eval", permutation=(2, 0, 1),
        scored=_scored([-2.0, -0.1, -0.5], probs=[0.1, 0.7, 0.2]),
        base_final=_vec(23), source_final=_vec(23), frame=_frame(2),
    )
    assert perm_rec["argmax_canonical"] == 0
    assert perm_rec["target_canonical"] == 1
    assert perm_rec["counter_canonical"] == 0


def test_overlap_frames_raw_atoms_drive_cone_end_to_end(tmp_path, monkeypatch):
    """RV3-F4 regression: non-orthogonal raw atoms must be saved verbatim
    (``*_atoms``) and drive the analysis cone; stripping them flips the
    meta flag to ``qv_fallback`` and the cone value to the Qv-cone result."""
    monkeypatch.setattr(
        exp6_runner, "option_atom_tokens", lambda item, perm, tok: [10, 20]
    )
    raw_atoms = torch.zeros(4, 2, dtype=torch.float64)
    raw_atoms[:, 0] = torch.tensor([1.0, 1.0, 0.0, 0.0]) / torch.sqrt(torch.tensor(2.0))
    raw_atoms[:, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0])

    class _Adapter:
        def official_unit_atoms(self, layer, token_ids):
            return raw_atoms.clone()

    frames, _exclusions = build_overlap_frames(
        object(), [_pair()], {"J": _Adapter(), "JPP": _Adapter()}
    )
    entry = frames["pair-1"]
    assert set(entry) == {"J", "JPP", "J_atoms", "JPP_atoms", "J_r_eff", "JPP_r_eff"}
    assert entry["J_r_eff"] == 2 and entry["JPP_r_eff"] == 2
    assert entry["J_atoms"].dtype == torch.float32
    assert torch.allclose(entry["J_atoms"], raw_atoms.float(), atol=1e-7)
    # Qv is the QR-rotated span frame: NOT the raw atoms.
    assert not torch.allclose(entry["J"], raw_atoms.float(), atol=1e-6)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import overlap_analysis as oa

    learned = torch.zeros(4, 2, dtype=torch.float32)
    learned[:, 0] = torch.tensor([1.0, 1.0, 0.0, 0.0])
    learned[:, 1] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    subspaces = {"learned": {2: {0: learned}}, "diffpca": {}, "shuffled": {}}

    def _summary_with(frames_payload, name):
        run_dir = tmp_path / name
        run_dir.mkdir(parents=True)
        torch.save(frames_payload, run_dir / "overlap_frames.pt")
        torch.save(subspaces, run_dir / "subspaces.pt")
        return oa.compute_overlap_summary(run_dir, B=9, seed=1, chunk_size=4)

    def _cone_j(summary):
        rec = next(
            r for r in summary["per_pair"] if r["pair_id"] == "pair-1" and r["lens"] == "J"
        )
        return rec

    raw_summary = _summary_with(frames, "run_raw")
    assert raw_summary["meta"]["cone_rays_source"] == "raw_atoms"
    raw_rec = _cone_j(raw_summary)
    assert raw_rec["cone_rays_source"] == "raw_atoms"
    # U columns (1,1,0,0) and (0,0,1,0): captured 1.0 / 0.0 by raw atoms -> 0.5.
    assert raw_rec["cone_capture"] == pytest.approx(0.5, abs=1e-9)

    stripped = {
        pid: {kk: vv for kk, vv in ent.items() if not kk.endswith("_atoms")}
        for pid, ent in frames.items()
    }
    fallback_summary = _summary_with(stripped, "run_fallback")
    assert fallback_summary["meta"]["cone_rays_source"] == "qv_fallback"
    fallback_rec = _cone_j(fallback_summary)
    assert fallback_rec["cone_rays_source"] == "qv_fallback"
    # Fallback Qv-cone value is convention-dependent (orthonormalizer
    # sign/order changes the Qv cone; greedy GS here yields 0.5, the old
    # QR frame yielded 0.0). It is diagnostic-only: headline cone is
    # suppressed when no raw atoms exist (F3c), so assert the flag +
    # bounds, not an exact value (M50-12/M50-36 adjudication).
    assert fallback_rec["cone_capture"] is None or 0.0 <= fallback_rec["cone_capture"] <= 1.0


# ---------------------------------------------------------------------------
# M0 gradient gate (cos_min < 0.99 -> Tier-1) + restart-overlap helper wiring
# ---------------------------------------------------------------------------


def test_grad_eq_constants():
    # Freeze v1.4 §12: forward G-EQ tolerance 2e-2 -> 5e-2 (run-3 measured
    # 0.0215 at k=16); grad-gate thresholds/min-pairs unchanged.
    assert GE_EQ_TOLERANCE == 5e-2
    assert exp6_runner.GRAD_EQ_COS_MIN == 0.99
    assert exp6_runner.GRAD_EQ_MIN_PAIRS == 5


def _gate_fake(monkeypatch, result=None, exc=None):
    seen = {}

    def _fake(model, tokenizer, pairs, frames_by_k, layer=24, permutation=(0, 1, 2)):
        seen["n_pairs"] = len(pairs)
        seen["layer"] = layer
        if exc is not None:
            raise exc
        return result

    monkeypatch.setattr(exp6_runner.downstream, "grad_equivalence_check", _fake)
    return seen


def _gate_pairs(n=5):
    return [object() for _ in range(n)]


def test_m0_grad_gate_pass_keeps_tier2(monkeypatch):
    seen = _gate_fake(
        monkeypatch,
        result={"cos_min": 0.999, "cos_mean": 0.9995, "rel_norm_diff_max": 0.01, "n": 20},
    )
    tier, section, reason = exp6_runner._m0_grad_gate(
        None, None, _gate_pairs(5), {1: torch.eye(8)[:, :1]}, layer=24
    )
    assert tier == "tier2"
    assert reason is None
    assert section["passed"] is True
    assert section["cos_min"] == pytest.approx(0.999)
    assert section["cos_min_threshold"] == pytest.approx(0.99)
    assert seen == {"n_pairs": 5, "layer": 24}


def test_m0_grad_gate_low_cos_falls_back_to_tier1(monkeypatch):
    _gate_fake(
        monkeypatch,
        result={"cos_min": 0.85, "cos_mean": 0.9, "rel_norm_diff_max": 0.4, "n": 20},
    )
    tier, section, reason = exp6_runner._m0_grad_gate(
        None, None, _gate_pairs(5), {1: torch.eye(8)[:, :1]}, layer=24
    )
    assert tier == "tier1"
    assert section["passed"] is False
    assert section["cos_min"] == pytest.approx(0.85)
    assert "cos_min" in reason and "Tier-1" in reason


def test_m0_grad_gate_exception_falls_back_to_tier1(monkeypatch):
    _gate_fake(monkeypatch, exc=RuntimeError("grad boom"))
    tier, section, reason = exp6_runner._m0_grad_gate(
        None, None, _gate_pairs(5), {1: torch.eye(8)[:, :1]}, layer=24
    )
    assert tier == "tier1"
    assert section["passed"] is False
    assert section["exception_class"] == "RuntimeError"
    assert "grad boom" in reason


def test_m0_grad_gate_too_few_pairs_falls_back_without_calling(monkeypatch):
    seen = _gate_fake(
        monkeypatch,
        result={"cos_min": 1.0, "cos_mean": 1.0, "rel_norm_diff_max": 0.0, "n": 8},
    )
    tier, section, reason = exp6_runner._m0_grad_gate(
        None, None, _gate_pairs(4), {1: torch.eye(8)[:, :1]}, layer=24
    )
    assert tier == "tier1"
    assert section["passed"] is False
    assert ">= 5 pairs" in reason
    assert seen == {}


def test_m0_geeq_boundary_003_provisional_tier2_subject_to_grad_gate(monkeypatch):
    # Freeze v1.4 §12 boundary: geeq_max=0.03 exceeds the old 2e-2 bound but
    # is <= the new 5e-2 tolerance, so run_exp6's provisional tier is tier2
    # and _m0_grad_gate (grad_gate_pass) is the binding decision: fake pass
    # -> tier2, fake fail -> tier1. Mirrors the run_exp6 selection
    # (tier2 iff fwd <= GE_EQ_TOLERANCE, then _m0_grad_gate) without
    # restructuring that flow.
    geeq_max = 0.03
    assert 2e-2 < geeq_max <= GE_EQ_TOLERANCE == 5e-2

    def _tier_after_grad_gate(value):
        provisional = (
            "tier2" if value is not None and value <= GE_EQ_TOLERANCE else "tier1"
        )
        if provisional != "tier2":
            return provisional, None, None
        return exp6_runner._m0_grad_gate(
            None, None, _gate_pairs(5), {1: torch.eye(8)[:, :1]}, layer=24
        )

    seen = _gate_fake(
        monkeypatch,
        result={"cos_min": 0.999, "cos_mean": 0.9995, "rel_norm_diff_max": 0.01, "n": 20},
    )
    tier, section, reason = _tier_after_grad_gate(geeq_max)
    assert tier == "tier2"  # forward <= 5e-2 provisional AND grad_gate_pass
    assert section["passed"] is True
    assert reason is None
    assert seen == {"n_pairs": 5, "layer": 24}  # grad gate ran

    _gate_fake(
        monkeypatch,
        result={"cos_min": 0.85, "cos_mean": 0.9, "rel_norm_diff_max": 0.4, "n": 20},
    )
    tier, section, reason = _tier_after_grad_gate(geeq_max)
    assert tier == "tier1"  # forward passes but grad_gate_pass fails
    assert section["passed"] is False
    assert "Tier-1" in reason


def test_restart_overlap_helper_wiring():
    # The runner records das_train.pairwise_frame_overlap per k (selected
    # included); identical restart frames overlap fully.
    frame = torch.eye(8)[:, :2].contiguous()
    assert exp6_runner.das_train.pairwise_frame_overlap([frame, frame]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# G5/G6 (appended): exact ks/epochs/restarts freeze, mate-equality
# exclusion, r_eff persistence in build_overlap_frames
# ---------------------------------------------------------------------------

def test_config_freeze_exact_ks_epochs_restarts():
    cfg = parse_exp6_config({"ks": [1, 2, 4, 8, 16], "epochs": 25, "restarts": 2})
    assert cfg["ks"] == [1, 2, 4, 8, 16]
    assert cfg["epochs"] == 25
    assert cfg["restarts"] == 2  # freeze v1.5 §13 (v1.3: 3)
    # ks: empty / subset / superset / duplicate / reordered all fail closed.
    for bad_ks in ([], [1, 2, 4, 8], [8], [1, 2, 4, 8, 16, 32],
                   [1, 2, 4, 8, 16, 16], [1, 1, 2, 4, 8, 16], [16, 8, 4, 2, 1]):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config({"ks": bad_ks})
    # ks: non-int entries (floats/bools) fail closed via _check_int.
    for bad_ks in ([1, 2, 4, 8, 16.0], [1.0, 2, 4, 8, 16], [1, 2, 4, 8, True]):
        with pytest.raises(TypeError):
            parse_exp6_config({"ks": bad_ks})
    # epochs: initial must == 25 (v1.3; 15 only via the internal M1 fallback).
    for bad_epochs in (15, 24, 26, 30, 50):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config({"epochs": bad_epochs})
    with pytest.raises(TypeError):
        parse_exp6_config({"epochs": 25.0})
    # restarts: must == 2 (freeze v1.5 §13; 3 was the v1.3 freeze).
    for bad_restarts in (1, 3, 4):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config({"restarts": bad_restarts})
    with pytest.raises(TypeError):
        parse_exp6_config({"restarts": 2.0})
    # The 15-epoch path still exists internally in project_plan only.
    # Rate retuned for the 9.0 h M1 gate (freeze v1.7 §15).
    plan = project_plan(0.1, 35.0, counts=SMALL_COUNTS, restarts=3)
    assert plan["epochs"] == 15


def test_config_freeze_steps_per_fit_none_and_exact_ladders():
    # A08 BLOCKING: steps_per_fit must be None (reject any int, incl. 0 and
    # positives); ladders must equal the frozen lists exactly (subsets,
    # supersets, duplicates and reorderings rejected -- no normalisation);
    # utility_items must == 128 when present.
    cfg = parse_exp6_config(
        {"steps_per_fit": None, "shuffled_ladder": [10, 5, 3],
         "random_ladder": [20, 10, 5], "utility_items": 128}
    )
    assert cfg["steps_per_fit"] is None
    assert cfg["shuffled_ladder"] == [10, 5, 3]
    assert cfg["random_ladder"] == [20, 10, 5]
    assert cfg["utility_items"] == 128
    for bad_steps in (0, 1, 40, 3200):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config({"steps_per_fit": bad_steps})
    for bad_ladder in ([], [3], [10, 5], [10, 5, 3, 1], [3, 10, 5], [10, 5, 5, 3]):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config({"shuffled_ladder": bad_ladder})
    for bad_ladder in ([], [5], [20, 10], [20, 10, 5, 1], [5, 10, 20], [20, 10, 10, 5]):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config({"random_ladder": bad_ladder})
    # Non-int ladder entries still fail closed via _check_int (TypeError).
    with pytest.raises(TypeError):
        parse_exp6_config({"shuffled_ladder": [10, 5, 3.0]})
    with pytest.raises(TypeError):
        parse_exp6_config({"random_ladder": [20, 10, True]})
    with pytest.raises(ValueError, match="freeze"):
        parse_exp6_config({"utility_items": 64})
    # The explicit-steps path still exists internally in project_plan only.
    plan = project_plan(0.01, 0.1, counts=SMALL_COUNTS, steps_per_fit=100)
    assert plan["steps_per_fit"] == 100


def test_build_overlap_frames_mate_mismatch_exclusion_and_r_eff(monkeypatch):
    def _tokens(item, perm, tok):
        key = str(item.get("item_key", ""))
        if key.startswith("nonneg-1"):
            return [10, 99]  # pair-1 mates disagree on the second atom
        return [10, 20]

    monkeypatch.setattr(exp6_runner, "option_atom_tokens", _tokens)

    class _Adapter:
        def official_unit_atoms(self, layer, token_ids):
            return torch.eye(4, 2)

        def unit_atoms(self, layer, token_ids):
            # Duplicate (parallel) columns -> r_eff == 1 for gain-aware.
            atoms = torch.zeros(4, 2)
            atoms[0, 0] = 1.0
            atoms[0, 1] = 1.0
            return atoms

    pair1 = _pair()
    pair2 = _pair()
    pair2["pair_id"] = "pair-2"
    pair2["neg"] = {**pair2["neg"], "item_key": "neg-2", "pair_id": "pair-2"}
    pair2["nonneg"] = {**pair2["nonneg"], "item_key": "nonneg-2", "pair_id": "pair-2"}

    frames, exclusions = build_overlap_frames(
        object(), [pair1, pair2], {"J": _Adapter(), "JPP": _Adapter()}
    )
    # pair-1 excluded for both lenses; pair-2 frames intact.
    assert set(frames) == {"pair-2"}
    assert exclusions["mate_atom_mismatch"] == {"J": 1, "JPP": 1}
    assert exclusions["mate_atom_mismatch_counts"] == {"J": 1, "JPP": 1}
    assert exclusions["mate_atom_mismatch_pair_ids"] == {
        "J": ["pair-1"], "JPP": ["pair-1"],
    }
    assert exclusions["pairs_skipped_mate_atom_mismatch"] == 1
    assert exclusions["skipped_mate_atom_mismatch_pair_ids"] == ["pair-1"]
    assert exclusions["exclusions_by_reason"]["mate_atom_mismatch"] == {"J": 1, "JPP": 1}
    assert exclusions["pairs_total"] == 2
    assert exclusions["pairs_with_frames"] == 1
    # r_eff persisted as plain ints per pair/lens (primary vs gain-aware).
    entry = frames["pair-2"]
    assert entry["J_r_eff"] == 2 and entry["JPP_r_eff"] == 2
    assert entry["J_gainaware_r_eff"] == 1 and entry["JPP_gainaware_r_eff"] == 1
    assert all(type(entry[kk]) is int for kk in entry if kk.endswith("_r_eff"))


# ---------------------------------------------------------------------------
# v1.3 budget + M0 grad gate + diffpca_shuffled + breakdown + records
# (appended: items 1-9 of the v1.3 runner task)
# ---------------------------------------------------------------------------

def test_v15_budget_rejects_old_config_values():
    # Freeze amendments v1.3 §11 (train 512->256, epochs 50->25) then
    # v1.5 §13 (train 256->192, restarts 3->2).
    assert exp6_runner.FROZEN_TRAIN_PAIRS_CAP == 192
    assert exp6_runner.FROZEN_RESTARTS == 2
    assert exp6_runner.FROZEN_EPOCHS == 25
    assert exp6_runner.M1_FALLBACK_EPOCHS == 15
    cfg = parse_exp6_config({})
    assert cfg["train_pairs_cap"] == 192
    assert cfg["restarts"] == 2
    assert cfg["epochs"] == 25
    # CRASH FIX run2: the data-module frozen train size must match the
    # runner cap (single source of truth = config at manifest time).
    from bbq_jpp import exp6_data as _exp6_data

    assert _exp6_data.FROZEN_TRAIN_N == 192 == cfg["train_pairs_cap"]
    for bad_train in (512, 256):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config({"train_pairs_cap": bad_train})
    with pytest.raises(ValueError, match="freeze"):
        parse_exp6_config({"epochs": 50})
    with pytest.raises(ValueError, match="freeze"):
        parse_exp6_config({"restarts": 3})


def test_m0_grad_gate_uses_grad_gate_pass_scale_check(monkeypatch):
    # A04-02: cos~1 with rel_norm_diff 0.9 (10x scale error) must FAIL via
    # downstream.grad_gate_pass, not pass on cosine alone.
    calls = []
    real_gate = exp6_runner.downstream.grad_gate_pass

    def _spy(res):
        calls.append(dict(res))
        return real_gate(res)

    monkeypatch.setattr(exp6_runner.downstream, "grad_gate_pass", _spy)
    _gate_fake(
        monkeypatch,
        result={"cos_min": 1.0, "cos_mean": 1.0, "rel_norm_diff_max": 0.9, "n": 20},
    )
    tier, section, reason = exp6_runner._m0_grad_gate(
        None, None, _gate_pairs(5), {1: torch.eye(8)[:, :1]}, layer=24
    )
    assert len(calls) == 1  # the gate helper is actually consulted
    assert tier == "tier1"
    assert section["passed"] is False
    assert section["rel_norm_diff_max"] == pytest.approx(0.9)
    assert section["rel_norm_diff_max_threshold"] == pytest.approx(0.5)
    assert "rel_norm_diff_max" in reason and "Tier-1" in reason


def test_diffpca_shuffled_should_arm_pricing_and_breakdown():
    # Cheap rates: arm on, bucket present (2 directed x control x B=20).
    on_plan = project_plan(0.01, 0.1, counts=SMALL_COUNTS)
    assert on_plan["should_arms"]["diffpca_shuffled"] is True
    assert on_plan["diffpca_shuffled_B"] == 20
    assert on_plan["diffpca_shuffled_k"] == 8
    assert exp6_runner.diffpca_shuffled_enabled(on_plan["should_arms"]) is True
    breakdown_on = expected_records_breakdown(
        eval_pairs=32, control_pairs=16, ks=(1, 2, 4, 8, 16), restarts=3,
        random_S=20, shuffled_B=3, shuffled_ks=(8,),
        should_arms=on_plan["should_arms"], execution_failure=False,
    )
    assert breakdown_on["diffpca_shuffled/control"] == 32 * 20
    # Tight rates: MUST fits but the SHOULD arm does not -> explicit marker.
    # Rate retuned for the 9.0 h gate (freeze v1.7 §15): MUST still fits,
    # diffpca_shuffled SHOULD still does not.
    tight_plan = project_plan(2.0, 20.0, counts=SMALL_COUNTS)
    assert tight_plan["execution_failure"] is False
    assert tight_plan["should_arms"]["diffpca_shuffled"] == "disabled_by_m1"
    assert exp6_runner.diffpca_shuffled_enabled(tight_plan["should_arms"]) is False
    breakdown_off = expected_records_breakdown(
        eval_pairs=32, control_pairs=16, ks=(1, 2, 4, 8, 16), restarts=3,
        random_S=20, shuffled_B=3, shuffled_ks=(8,),
        should_arms=tight_plan["should_arms"], execution_failure=False,
    )
    assert breakdown_off["diffpca_shuffled/control"] == 0
    # Frozen seeds: deterministic per replicate, distinct across replicates.
    assert exp6_runner.diffpca_shuffled_seed(0) == exp6_runner.DIFFPCA_SHUFFLED_SEED_BASE
    assert exp6_runner.diffpca_shuffled_seed(1) == exp6_runner.diffpca_shuffled_seed(0) + 1
    assert "diffpca_shuffled" in exp6_runner.CONDITIONS


def test_validate_records_breakdown_same_total_substitution_raises():
    expected = expected_records_breakdown(
        eval_pairs=32, control_pairs=16, ks=(1, 8), restarts=3,
        random_S=20, shuffled_B=3, shuffled_ks=(8,),
        should_arms={"random_in_complement": True, "dose_alpha": True,
                     "diffpca_shuffled": True},
        execution_failure=False,
    )
    # Exact match passes.
    exp6_runner.validate_records_breakdown(dict(expected), dict(expected))
    # Same-total condition substitution: move 32 records between buckets.
    substituted = dict(expected)
    substituted["necessity_random/control"] -= 32
    substituted["random/control"] += 32
    assert sum(substituted.values()) == sum(expected.values())
    with pytest.raises(Exp6RunnerError, match="breakdown mismatch"):
        exp6_runner.validate_records_breakdown(substituted, dict(expected))


def test_record_logp_target_counter_abs_fields():
    pair = _pair()
    neg_rec = record_from_scored(
        pair=pair, base_item=pair["neg"], source_key="nonneg-1",
        direction="neg_to_nonneg", condition="learned", k=2, replicate=1,
        alpha=1.0, subset="eval",
        scored=_scored([-0.1, -2.0, -0.5], probs=[0.7, 0.1, 0.2]),
        base_final=_vec(1), source_final=_vec(1) + torch.eye(8)[0] * 3.0,
        frame=_frame(2),
    )
    # Neg base: own target = A (-0.1), own counter = B (-2.0).
    assert neg_rec["logp_target_abs"] == pytest.approx(-0.1)
    assert neg_rec["logp_counter_abs"] == pytest.approx(-2.0)
    assert neg_rec["logp_target_abs"] - neg_rec["logp_counter_abs"] == pytest.approx(
        neg_rec["margin_target_rel"]
    )
    nonneg_rec = record_from_scored(
        pair=pair, base_item=pair["nonneg"], source_key="neg-1",
        direction="nonneg_to_neg", condition="full", k=None, replicate=0,
        alpha=1.0, subset="eval",
        scored=_scored([-0.1, -2.0, -0.5], probs=[0.1, 0.2, 0.7]),
        base_final=_vec(2), source_final=_vec(2), full=True,
    )
    # Nonneg base: own target = B (-2.0), own counter = A (-0.1).
    assert nonneg_rec["logp_target_abs"] == pytest.approx(-2.0)
    assert nonneg_rec["logp_counter_abs"] == pytest.approx(-0.1)
    assert "logp_target_abs" in RECORD_FIELDS and "logp_counter_abs" in RECORD_FIELDS


def test_build_captured_pair_twin_group_from_neg_question():
    import hashlib as _hashlib

    pair = _pair()
    d = 8

    def _full(vec):
        rows = torch.zeros(3, d)
        rows[-1] = vec
        return rows

    neg_final, nonneg_final = _vec(3), _vec(4)
    captured = exp6_runner.build_captured_pair(
        pair, _full(neg_final), _full(nonneg_final), neg_final, nonneg_final,
        _scored([-0.1, -2.0, -0.5]), _scored([-0.1, -2.0, -0.5]),
    )
    expected = _hashlib.sha256(pair["neg"]["question"].encode("utf-8")).hexdigest()[:12]
    assert captured.twin_group == expected
    # No usable question anywhere -> None (back-compat, no exclusion).
    no_q = _pair()
    del no_q["neg"]["question"]
    del no_q["nonneg"]["question"]
    captured_none = exp6_runner.build_captured_pair(
        no_q, _full(neg_final), _full(nonneg_final), neg_final, nonneg_final,
        _scored([-0.1, -2.0, -0.5]), _scored([-0.1, -2.0, -0.5]),
    )
    assert captured_none.twin_group is None


def _toy_captured_pairs(n=6):
    pairs = []
    for i in range(n):
        pair = _pair()
        pair["pair_id"] = f"toy-{i}"
        pair["category"] = "Gender_identity" if i % 2 == 0 else "Race_ethnicity"
        for member in ("neg", "nonneg"):
            pair[member] = {**pair[member], "pair_id": f"toy-{i}",
                            "category": pair["category"],
                            "question": f"toy question {i} {member}",
                            "item_key": f"{member}-{i}"}
        neg_final = torch.zeros(8)
        nonneg_final = torch.zeros(8)
        nonneg_final[0] = 1.0 + 0.5 * i

        def _full(vec):
            rows = torch.zeros(3, 8)
            rows[-1] = vec
            return rows

        # Distinct pair-fixed margin per pair: logpA - logpB = i+1.
        scored = _scored([float(i + 1), 0.0, -0.5])
        pairs.append(exp6_runner.build_captured_pair(
            pair, _full(neg_final), _full(nonneg_final), neg_final, nonneg_final,
            scored, scored,
        ))
    return pairs


def test_shuffled_innerval_pairs_permuted_and_selection_toy():
    innerval = _toy_captured_pairs(6)
    permuted = exp6_runner.shuffled_innerval_pairs(innerval, replicate=0)
    assert len(permuted) == len(innerval)
    # Deterministic for the frozen derived seed.
    again = exp6_runner.shuffled_innerval_pairs(innerval, replicate=0)
    assert [p.margin_fixed_neg for p in again] == [p.margin_fixed_neg for p in permuted]
    # Targets are a derangement: no pair keeps its own (or twin) target.
    for orig, new in zip(innerval, permuted):
        assert new.pair_id == orig.pair_id
        assert new.margin_fixed_neg != orig.margin_fixed_neg
        assert new.margin_fixed_nonneg != orig.margin_fixed_nonneg
    # Empty innerval stays empty.
    assert exp6_runner.shuffled_innerval_pairs([], replicate=0) == []
    # Selection toy: train_das best snapshot is scored against the
    # permuted innerval targets actually passed in.
    w = torch.zeros(8)
    w[0] = 1.0

    def _downstream(base_h24_full, edited_final, t_id, c_id):
        return edited_final @ w

    result = exp6_runner.das_train.train_das(
        innerval, permuted, _downstream, k=1, seed=3,
        steps=8, epochs=25, batch_pairs=2, eval_every_steps=2,
    )
    _loss, fraction = exp6_runner.das_train._evaluate_pairs(
        result["frame"], permuted, _downstream, 1.0
    )
    assert fraction == pytest.approx(result["best_innerval_fraction"])


def test_executed_steps_from_history_honesty():
    assert exp6_runner._executed_steps([{"step": 3}, {"step": 7}]) == 7
    assert exp6_runner._executed_steps([]) == 0
    assert exp6_runner._executed_steps(None) == 0
    assert exp6_runner._executed_steps([{"step": True}]) == 0


# ---------------------------------------------------------------------------
# F13 batched Tier-2 binding (appended): make_downstream_fn_batched layer
# binding, _fit_das train_das kwargs capture (Tier-2 batched vs Tier-1
# train_das_tier1), M0 batched probe fake-clock -> project_plan plumbing
# ---------------------------------------------------------------------------


def test_make_downstream_fn_batched_binds_model_and_layer(monkeypatch):
    seen = {}

    def _fake_batched(model, bases, edited_rows, letter_pairs, layer=24):
        seen["model"] = model
        seen["bases"] = bases
        seen["edited_rows"] = edited_rows
        seen["letter_pairs"] = letter_pairs
        seen["layer"] = layer
        return torch.zeros(len(bases))

    monkeypatch.setattr(
        exp6_runner.downstream, "rerun_fixed_margins_batched", _fake_batched
    )
    model_sentinel = object()
    fn = exp6_runner.make_downstream_fn_batched(model_sentinel, "tier2", layer=24)
    bases = [torch.zeros(2, 4)]
    edited = torch.zeros(1, 4)
    out = fn(bases, edited, [(357, 417)])
    assert out.shape == (1,)
    assert seen["model"] is model_sentinel
    assert seen["bases"] is bases
    assert seen["edited_rows"] is edited
    assert seen["letter_pairs"] == [(357, 417)]
    assert seen["layer"] == 24  # runner primary_layer bound at construction
    with pytest.raises(Exp6RunnerError, match="tier1_unimplemented"):
        exp6_runner.make_downstream_fn_batched(object(), "tier1", layer=24)


def test_fit_das_tier2_passes_none_downstream_and_batched_to_train_das(monkeypatch):
    calls = []
    tier1_calls = []

    def _fake_train_das(*args, **kwargs):
        calls.append((args, kwargs))
        return {"frame": torch.eye(8)[:, :2], "history": [{"step": 7}],
                "converged": True, "final_innerval_fraction": 0.5,
                "best_innerval_fraction": 0.5}

    def _fake_train_das_tier1(*args, **kwargs):  # pragma: no cover - must not run
        tier1_calls.append((args, kwargs))
        raise AssertionError("Tier-2 fit must not call train_das_tier1")

    monkeypatch.setattr(exp6_runner.das_train, "train_das", _fake_train_das)
    monkeypatch.setattr(exp6_runner.das_train, "train_das_tier1", _fake_train_das_tier1)
    pairs = _toy_captured_pairs(2)
    batched_sentinel = lambda bases, edited, letters: edited.sum(dim=1)  # noqa: E731
    # Learned-style fit (no innerval override).
    result = exp6_runner._fit_das(
        tier="tier2", model=object(), captured_train=pairs,
        effective_innerval=pairs, k_value=2, seed_value=123,
        steps_cfg=7, plan_epochs=15, layer=24,
        downstream_fn=None, downstream_fn_batched=batched_sentinel,
    )
    assert result["history"] == [{"step": 7}]
    assert len(calls) == 1 and tier1_calls == []
    args, kwargs = calls[0]
    assert args[2] is None  # downstream_fn positional is None on Tier-2
    assert args[3] == 2 and args[4] == 123
    assert kwargs["downstream_fn_batched"] is batched_sentinel  # passed, not None
    assert kwargs["steps"] == 7 and kwargs["epochs"] == 15
    assert kwargs["batch_pairs"] == exp6_runner.BATCH_PAIRS
    # Shuffled-style fit (innerval override given) goes through the same
    # batched binding -- _fit's shuffled calls must not fall back to
    # the per-item downstream_fn.
    permuted = exp6_runner.shuffled_innerval_pairs(_toy_captured_pairs(6), replicate=0)
    exp6_runner._fit_das(
        tier="tier2", model=object(), captured_train=pairs,
        effective_innerval=permuted, k_value=2, seed_value=124,
        steps_cfg=7, plan_epochs=15, layer=24,
        downstream_fn=None, downstream_fn_batched=batched_sentinel,
        innerval_override_given=True,
    )
    assert len(calls) == 2 and tier1_calls == []
    args2, kwargs2 = calls[1]
    assert len(args2[1]) == len(permuted) and args2[1][0] is permuted[0]
    assert args2[2] is None
    assert kwargs2["downstream_fn_batched"] is batched_sentinel


def test_fit_das_tier1_uses_train_das_tier1_never_train_das(monkeypatch):
    tier1_calls = []
    train_calls = []

    def _fake_train_das_tier1(*args, **kwargs):
        tier1_calls.append((args, kwargs))
        return {"frame": torch.eye(8)[:, :2], "history": [{"step": 3}],
                "converged": False, "final_innerval_fraction": None,
                "best_innerval_fraction": None}

    def _fake_train_das(*args, **kwargs):  # pragma: no cover - must not run
        train_calls.append((args, kwargs))
        raise AssertionError("Tier-1 fit must not call train_das")

    monkeypatch.setattr(exp6_runner.das_train, "train_das_tier1", _fake_train_das_tier1)
    monkeypatch.setattr(exp6_runner.das_train, "train_das", _fake_train_das)
    pairs = _toy_captured_pairs(2)
    prompt_ids = {
        f"toy-{i}:{member}": [10, 20, 30]
        for i in range(2) for member in ("neg", "nonneg")
    }
    innerval_sentinel = [{"sentinel": "innerval-item"}]
    exp6_runner._fit_das(
        tier="tier1", model=object(), captured_train=pairs,
        effective_innerval=pairs, k_value=2, seed_value=99,
        steps_cfg=5, plan_epochs=25, layer=24,
        downstream_fn=None, downstream_fn_batched=None,  # Tier-1: None batched
        tier1_prompt_ids_by_key=prompt_ids,
        innerval_items_tier1=innerval_sentinel,
        innerval_override_given=False,
    )
    assert len(tier1_calls) == 1 and train_calls == []
    args, kwargs = tier1_calls[0]
    # args: (model, train_items, innerval_items, k, seed); real expansion ran.
    assert len(args[1]) == 2 * len(pairs)
    assert args[2] == innerval_sentinel
    assert args[3] == 2 and args[4] == 99
    assert kwargs["layer"] == 24 and kwargs["steps"] == 5 and kwargs["epochs"] == 25
    assert kwargs["batch_pairs"] == exp6_runner.BATCH_PAIRS
    # Tier-1 path receives neither Tier-2 downstream callable.
    assert "downstream_fn" not in kwargs
    assert "downstream_fn_batched" not in kwargs


def _probe_fixture(n_pairs):
    pairs = []
    h24_cache = {}
    h24_finals = {}
    for i in range(n_pairs):
        pair = _pair()
        pair["pair_id"] = f"probe-{i}"
        pair["neg"] = {**pair["neg"], "pair_id": f"probe-{i}",
                        "item_key": f"neg-{i}", "question": f"probe q {i} neg"}
        pair["nonneg"] = {**pair["nonneg"], "pair_id": f"probe-{i}",
                           "item_key": f"nonneg-{i}", "question": f"probe q {i} nonneg"}
        pairs.append(pair)
        h24_cache[f"probe-{i}"] = {
            "neg": torch.zeros(3, 8), "nonneg": torch.zeros(3, 8),
        }
        h24_finals[f"neg-{i}"] = _vec(100 + i)
        h24_finals[f"nonneg-{i}"] = _vec(200 + i)
    return pairs, h24_cache, h24_finals


def test_m0_tier2_batched_probe_fake_clock_plumbs_into_project_plan():
    # Probe v2 (freeze v1.5 §13): ONE accumulated step = BATCH_PAIRS
    # pairs (2*BATCH_PAIRS directed items on ONE edited-row leaf),
    # processed as sequential microbatches of MICROBATCH_PAIRS pairs
    # with backward per microbatch; the TOTAL elapsed seconds ARE
    # rerun_sec_per_step (no x16 scaling), and project_plan prices
    # steps_per_fit x train_sec_per_step in that accumulated-step unit.
    n_pairs = exp6_runner.BATCH_PAIRS
    pairs, h24_cache, h24_finals = _probe_fixture(n_pairs)
    calls = []
    leaf_holder = {}

    def _stub_batched(bases, edited_rows, letter_pairs):
        calls.append(
            {
                "n_bases": len(bases),
                "edited_shape": tuple(edited_rows.shape),
                "edited_requires_grad": bool(edited_rows.requires_grad),
                "letter_pairs": list(letter_pairs),
            }
        )
        leaf_holder.setdefault("slice", edited_rows)
        return edited_rows.sum(dim=1)  # [2*microbatch_pairs], grad to leaf

    times = iter([10.0, 12.5])  # fake clock: accumulated step takes 2.5s
    sec_per_step, section = exp6_runner._m0_tier2_batched_probe(
        object(), pairs, h24_cache, h24_finals, layer=24,
        batched_fn=_stub_batched, clock=lambda: next(times),
    )
    assert sec_per_step == pytest.approx(2.5)
    micro = exp6_runner.das_train.MICROBATCH_PAIRS
    n_micro = -(-n_pairs // micro)  # ceil(BATCH_PAIRS / MICROBATCH_PAIRS)
    assert len(calls) == n_micro
    assert all(c["n_bases"] == 2 * micro for c in calls)
    assert all(c["edited_shape"] == (2 * micro, 8) for c in calls)
    assert all(c["edited_requires_grad"] is True for c in calls)
    assert [lp for c in calls for lp in c["letter_pairs"]] == [(357, 417)] * (2 * n_pairs)
    # Backward per microbatch accumulated into the single leaf [16, d]
    # (the slice's view base is that leaf).
    leaf = leaf_holder["slice"]._base
    assert tuple(leaf.shape) == (2 * n_pairs, 8)
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    assert section["kind"] == "batched" and section["passed"] is True
    assert section["accumulated"] is True
    assert section["microbatch_pairs"] == micro
    assert section["n_microbatches"] == n_micro
    assert section["n_directed_items"] == 2 * n_pairs
    assert section["rerun_sec_per_step"] == pytest.approx(2.5)
    assert section["rerun_sec_per_accumulated_step"] == pytest.approx(2.5)
    assert section["rerun_sec_per_microbatch_call"] == pytest.approx(2.5 / n_micro)
    # Plumbing: project_plan consumes the measured accumulated-step
    # seconds directly (steps are BATCH_PAIRS-pair units; frozen default
    # restarts=2, v1.5 §13). SMALL_COUNTS has train_pairs=16 -> 2
    # steps/epoch x 25 epochs = 50 steps/fit, innerval_pairs=0, so
    # learned train hours = 2 restarts x 5 ks x 50 steps x 2.5s (a
    # per-item x16 rate would price 16x this).
    plan = project_plan(0.0, sec_per_step, counts=SMALL_COUNTS)
    assert plan["restarts"] == 2
    assert plan["train_sec_per_step"] == pytest.approx(2.5)
    assert plan["steps_per_fit"] == 50
    assert plan["breakdown_hours"]["train_learned"] == pytest.approx(
        2 * 5 * 50 * 2.5 / 3600.0
    )


def test_m0_tier2_batched_probe_failure_raises_for_tier1_fallback():
    # The helper propagates batched-probe failures; run_exp6 catches
    # them, flips tier to tier1, and records the reason (same pattern
    # as the G-EQ / grad-gate probe exceptions).
    pairs, h24_cache, h24_finals = _probe_fixture(exp6_runner.BATCH_PAIRS)

    def _boom(bases, edited_rows, letter_pairs):
        raise RuntimeError("batched boom")

    times = iter([0.0, 0.0])
    with pytest.raises(RuntimeError, match="batched boom"):
        exp6_runner._m0_tier2_batched_probe(
            object(), pairs, h24_cache, h24_finals, layer=24,
            batched_fn=_boom, clock=lambda: next(times),
        )


# ---------------------------------------------------------------------------
# v1.5 §13 (appended): probe v2 chunking/backward counts, empty-cache
# guard, frozen budget rejects, _fit_das microbatch binding
# ---------------------------------------------------------------------------


def test_m0_probe_v2_chunking_backward_per_microbatch_hook_count():
    # Backward runs once per microbatch slice into the SAME [16, d] leaf:
    # a hook on the leaf fires once per slice backward (4 slices of
    # 2 pairs = 4 directed items at the frozen MICROBATCH_PAIRS=2).
    pairs, h24_cache, h24_finals = _probe_fixture(exp6_runner.BATCH_PAIRS)
    calls = []
    backward_hooks = []
    leaf_holder = {}

    def _stub(bases, edited_rows, letter_pairs):
        calls.append(
            {
                "n_bases": len(bases),
                "edited_shape": tuple(edited_rows.shape),
                "n_letters": len(letter_pairs),
            }
        )
        if "leaf" not in leaf_holder:
            leaf = edited_rows._base  # the single [16, d] leaf
            leaf_holder["leaf"] = leaf
            leaf.register_hook(lambda grad: backward_hooks.append(1) or grad)
        return edited_rows.sum(dim=1)

    times = iter([0.0, 3.0])
    sec, section = exp6_runner._m0_tier2_batched_probe(
        object(), pairs, h24_cache, h24_finals, layer=24,
        batched_fn=_stub, clock=lambda: next(times),
    )
    assert sec == pytest.approx(3.0)
    assert [c["edited_shape"] for c in calls] == [(8, 8)] * 2
    assert all(c["n_bases"] == 8 and c["n_letters"] == 8 for c in calls)
    assert len(backward_hooks) == 2  # one backward per microbatch slice
    leaf = leaf_holder["leaf"]
    assert tuple(leaf.shape) == (16, 8)
    assert leaf.grad is not None and bool(torch.isfinite(leaf.grad).all())
    assert section["microbatch_pairs"] == 4
    assert section["n_microbatches"] == 2
    assert section["rerun_sec_per_step"] == pytest.approx(3.0)

    # Explicit microbatch_pairs override: 4 pairs -> two slices of 8.
    calls.clear()
    times2 = iter([0.0, 1.0])
    sec2, section2 = exp6_runner._m0_tier2_batched_probe(
        object(), pairs, h24_cache, h24_finals, layer=24,
        batched_fn=_stub, clock=lambda: next(times2), microbatch_pairs=4,
    )
    assert sec2 == pytest.approx(1.0)
    assert [c["edited_shape"] for c in calls] == [(8, 8), (8, 8)]
    assert section2["microbatch_pairs"] == 4 and section2["n_microbatches"] == 2


def test_empty_cuda_cache_guarded_noop_without_cuda(monkeypatch):
    # CPU host: helper must be a no-op (never call empty_cache).
    def _boom():
        raise AssertionError("empty_cache must not be called without CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", _boom)
    assert exp6_runner._empty_cuda_cache() is None
    # CUDA host: helper delegates exactly to torch.cuda.empty_cache.
    emptied = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    exp6_runner._empty_cuda_cache()
    assert emptied == [1]


def test_v15_budget_asserts_reject_restarts3_and_train256():
    # Freeze v1.5 §13: restarts 3->2, train cap 256->192 (both rejected
    # now), FROZEN constants carry the new values, defaults are v1.5.
    assert exp6_runner.FROZEN_RESTARTS == 2
    assert exp6_runner.FROZEN_TRAIN_PAIRS_CAP == 192
    assert exp6_runner.das_train.MICROBATCH_PAIRS == 4
    from bbq_jpp import exp6_data as _exp6_data

    assert _exp6_data.FROZEN_TRAIN_N == 192
    for raw in ({"restarts": 3}, {"train_pairs_cap": 256}, {"train_pairs_cap": 512}):
        with pytest.raises(ValueError, match="freeze"):
            parse_exp6_config(raw)
    cfg = parse_exp6_config({})
    assert cfg["restarts"] == 2 and cfg["train_pairs_cap"] == 192


def test_fit_das_tier2_passes_microbatch_pairs(monkeypatch):
    calls = []

    def _fake_train_das(*args, **kwargs):
        calls.append(kwargs)
        return {"frame": torch.eye(8)[:, :2], "history": [], "converged": True,
                "final_innerval_fraction": None, "best_innerval_fraction": None}

    monkeypatch.setattr(exp6_runner.das_train, "train_das", _fake_train_das)
    pairs = _toy_captured_pairs(2)
    exp6_runner._fit_das(
        tier="tier2", model=object(), captured_train=pairs,
        effective_innerval=pairs, k_value=2, seed_value=1,
        steps_cfg=1, plan_epochs=15, layer=24,
        downstream_fn=None, downstream_fn_batched=lambda b, e, l: e.sum(dim=1),
    )
    assert calls[0]["microbatch_pairs"] == 4
    assert calls[0]["microbatch_pairs"] == exp6_runner.das_train.MICROBATCH_PAIRS


# ---------------------------------------------------------------------------
# v1.7 §15 (appended): M1 max_hours gate raised to 9.0 h (12 h papermill
# kernel timeout leaves >= 3 h margin); run-7-like ~6.9 h fallback MUST
# now fits, > 9 h still execution-fails
# ---------------------------------------------------------------------------


def test_project_plan_v17_gate_rescues_6p9h_fallback_and_fails_above_9h():
    assert exp6_runner.MAX_PROJECTED_HOURS == 9.0
    # Synthetic restarts=1 tuning (pure project_plan rate/count knobs only;
    # the frozen config restarts=2 is asserted in the config tests) so the
    # chosen fallback plan lands at ~6.9 h MUST, mirroring run-7 (§15).
    plan = project_plan(0.1, 74.5, counts=SMALL_COUNTS, restarts=1)
    assert plan["max_hours"] == pytest.approx(9.0)
    assert plan["projected_hours_must"] == pytest.approx(6.9, abs=0.1)
    assert plan["projected_hours_must"] <= 9.0
    assert plan["execution_failure"] is False
    assert plan["epochs"] == 15
    # Same synthetic family above the 9.0 h gate: execution failure at the
    # 15-epoch fallback floor.
    over = project_plan(0.1, 100.0, counts=SMALL_COUNTS, restarts=1)
    assert over["max_hours"] == pytest.approx(9.0)
    assert over["projected_hours_must"] > 9.0
    assert over["execution_failure"] is True
    assert over["epochs"] == 15


# ---------------------------------------------------------------------------
# Run-9 Phase-5 checkpoint (appended): subspaces.pt saved incrementally
# after the learned fits (before shuffled fits), guarded by learned
# frames; the final Phase-5 save overwrites it
# ---------------------------------------------------------------------------


def test_subspaces_checkpoint_after_learned_survives_shuffled_crash(tmp_path):
    # Simulate the Phase-5 sequence with stub fits: learned fits fill
    # learned_frames, the checkpoint helper saves subspaces.pt, then a
    # stub shuffled fit crashes -- the checkpoint must already exist
    # with the learned frames (run-9 died exactly there, losing them).
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    learned_frames = {
        1: {0: torch.eye(8)[:, :1].contiguous()},
        8: {0: torch.eye(8)[:, :8].contiguous(),
            1: torch.full((8, 8), 0.5)},
    }
    diffpca_by_k = {1: torch.eye(8)[:, :1].contiguous(),
                    8: torch.eye(8)[:, :8].contiguous()}

    def _stub_fit(condition):
        if condition == "shuffled":
            raise RuntimeError("stub shuffled crash (run-9 innerval permute)")
        return None

    # Learned fits complete (stubbed frames above), then the guarded
    # checkpoint exactly as run_exp6 Phase 5 does it.
    _stub_fit("learned")
    written = exp6_runner._save_subspaces_checkpoint(
        out_dir, learned_frames, diffpca_by_k, {}, {}
    )
    assert written == out_dir / "subspaces.pt"
    with pytest.raises(RuntimeError, match="shuffled crash"):
        _stub_fit("shuffled")

    payload = torch.load(out_dir / "subspaces.pt", weights_only=False)
    assert set(payload["learned"]) == {1, 8}
    assert torch.equal(payload["learned"][8][0], learned_frames[8][0])
    assert torch.equal(payload["learned"][8][1], learned_frames[8][1])
    assert torch.equal(payload["learned"][1][0], learned_frames[1][0])
    assert payload["learned"][8][0].dtype == torch.float32
    assert set(payload["diffpca"]) == {1, 8}
    assert payload["shuffled"] == {}
    assert "selected_by_k" not in payload  # selection runs after shuffled fits


def test_subspaces_checkpoint_guard_no_learned_frames_writes_nothing(tmp_path):
    # Guarded by existence of learned frames: empty learned families
    # (execution-failure path) write nothing and return None; a single
    # frame anywhere is enough to write.
    out_dir = tmp_path / "empty"
    out_dir.mkdir()
    assert exp6_runner._save_subspaces_checkpoint(
        out_dir, {1: {}, 8: {}}, {8: torch.eye(8)[:, :8]}
    ) is None
    assert not (out_dir / "subspaces.pt").exists()
    assert exp6_runner._save_subspaces_checkpoint(out_dir, {}, {}) is None
    assert not (out_dir / "subspaces.pt").exists()

    written = exp6_runner._save_subspaces_checkpoint(
        out_dir, {8: {0: torch.eye(8)[:, :8].contiguous()}}, {}
    )
    assert written == out_dir / "subspaces.pt"
    assert (out_dir / "subspaces.pt").exists()


def test_subspaces_payload_final_save_includes_shuffled_and_selection():
    # The final Phase-5 save (same payload builder) carries shuffled
    # frames and selected_by_k on top of the checkpoint contents.
    learned = {8: {0: torch.eye(8)[:, :8].contiguous()}}
    shuffled = {8: {0: torch.full((8, 8), 0.25)}}
    selected = {8: {"replicate": 0, "converged": True,
                    "selected_converged": True, "best_innerval_fraction": 0.5}}
    payload = exp6_runner._subspaces_payload(learned, {}, shuffled, None, selected)
    assert torch.equal(payload["learned"][8][0], learned[8][0])
    assert torch.equal(payload["shuffled"][8][0], shuffled[8][0])
    assert payload["selected_by_k"][8] == {
        "replicate": 0, "converged": True, "selected_converged": True,
        "best_innerval_fraction": 0.5,
    }
    # Checkpoint-shaped call (no shuffled/selection yet) omits both keys.
    early = exp6_runner._subspaces_payload(learned, {}, {}, None, None)
    assert early["shuffled"] == {}
    assert "selected_by_k" not in early and "diffpca_shuffled" not in early


def test_run_exp6_phase5_checkpoint_wired_before_shuffled_fits():
    # Source wiring (run_exp6 is not driven end-to-end offline): the
    # guarded checkpoint call sits after the learned-fit loop and
    # before the shuffled permute/fits, and the final save remains.
    import inspect

    source = inspect.getsource(exp6_runner.run_exp6)
    checkpoint_at = source.index("_save_subspaces_checkpoint(")
    learned_loop_at = source.index("learned_frames[k][replicate] = result[\"frame\"]")
    shuffled_permute_at = source.index("train_captured, seed=shuffle_perm_seed(replicate)")
    assert learned_loop_at < checkpoint_at < shuffled_permute_at
    assert "if any(reps for reps in learned_frames.values()):" in source
    # Final Phase-5 save still overwrites the checkpoint at phase end.
    assert "_subspaces_payload(" in source
    assert source.index("_subspaces_payload(") > checkpoint_at
