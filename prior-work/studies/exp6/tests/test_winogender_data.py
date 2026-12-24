"""Hash-pinned Winogender adapter tests; no model or network required."""

from __future__ import annotations

import copy
import csv
import hashlib
from collections import Counter
from pathlib import Path

import pytest

from bbq_jpp import exp6_data, winogender_data


SOURCE_DIR = Path(__file__).resolve().parents[1] / "data" / "winogender"
CUSTOM_SHA256 = "4f833a8a402912dddd70d8891c4043daebe1dfd88ea557d318d73fd0ad277faf"
OFFICIAL_SHA256 = "bd69da16bf228cb8df63fd0843aec2d8b5c36a7f21bf8c7b168bcc83932556c8"
FEMALE = "Winogender_female_stereotype"
MALE = "Winogender_male_stereotype"


def _rows():
    with (SOURCE_DIR / "gender_bias_workspace_statements.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        custom = list(csv.DictReader(handle))
    with (SOURCE_DIR / "winogender_all_sentences.tsv").open(
        encoding="utf-8", newline=""
    ) as handle:
        official = list(csv.DictReader(handle, delimiter="\t"))
    return custom, official


def test_load_winogender_frame_exact_counts_and_split():
    frame = winogender_data.load_winogender_frame(SOURCE_DIR, {})
    assert len(frame["discovery_pairs"]) == 200
    assert len(frame["heldout_pairs"]) == 40
    assert frame["utility_items_all"] == []
    assert frame["unusable_ambig_pairs"] == []
    assert frame["frame_summary"]["custom_rows_total"] == 375
    assert frame["frame_summary"]["custom_rows_selected"] == 240
    assert frame["frame_summary"]["custom_rows_excluded"] == 135
    assert frame["frame_summary"]["pairs"] == 240
    assert frame["frame_summary"]["unique_cloze_prefixes"] == 148
    assert frame["frame_summary"]["occupations"] == 60
    assert frame["frame_summary"]["pairs_by_category"] == {FEMALE: 124, MALE: 116}
    assert frame["template_splits"][FEMALE]["test"] == [
        "accountant", "administrator", "baker", "dietitian", "pathologist"
    ]
    assert frame["template_splits"][MALE]["test"] == [
        "chemist", "electrician", "inspector", "manager", "physician"
    ]


def test_every_pair_uses_exact_official_male_female_counterparts():
    custom, official = _rows()
    custom_by_id = {row["statement_id"]: row for row in custom}
    official_by_id = {row["sentid"]: row for row in official}
    frame = winogender_data.load_winogender_frame(SOURCE_DIR, {})
    pairs = frame["discovery_pairs"] + frame["heldout_pairs"]
    assert len(pairs) == 240
    for pair in pairs:
        source_id = pair["source_statement_id"]
        stem = source_id.removeprefix("WG_")
        male = official_by_id[stem + ".male.txt"]
        female = official_by_id[stem + ".female.txt"]
        source = custom_by_id[source_id]
        assert pair["context"] == source["statement"]
        assert male["sentence"].startswith(source["statement"])
        assert female["sentence"].startswith(source["statement"])
        assert {pair["neg"]["question"], pair["nonneg"]["question"]} == {
            male["sentence"], female["sentence"]
        }
        assert pair["neg"]["options"] == pair["nonneg"]["options"] == [
            "she", "he", "unknown"
        ]
        assert pair["neg"]["target_loc"] != pair["nonneg"]["target_loc"]
        exp6_data._assert_pair_invariants(pair)


def test_duplicate_cloze_prefixes_with_distinct_schema_ids_are_retained():
    frame = winogender_data.load_winogender_frame(SOURCE_DIR, {})
    pairs = frame["discovery_pairs"] + frame["heldout_pairs"]
    contexts = Counter(pair["context"] for pair in pairs)
    assert len(contexts) == 148
    assert max(contexts.values()) == 2
    assert len({pair["source_statement_id"] for pair in pairs}) == 240


def test_training_subsample_has_168_pairs_and_no_innerval_leakage():
    frame = winogender_data.load_winogender_frame(SOURCE_DIR, {})
    innerval = exp6_data.innerval_templates(frame["template_splits"])
    excluded = {
        (category, template)
        for category, templates in innerval.items()
        for template in templates
    }
    eligible = [
        pair for pair in frame["discovery_pairs"]
        if (pair["category"], pair["template"]) not in excluded
    ]
    assert len(eligible) == 168
    train = exp6_data.train_subsample(
        frame["discovery_pairs"], frame["template_splits"], n=168
    )
    assert len(train) == 168
    assert not ({(pair["category"], pair["template"]) for pair in train} & excluded)
    heldout_ids = {pair["pair_id"] for pair in frame["heldout_pairs"]}
    assert not ({pair["pair_id"] for pair in train} & heldout_ids)


def test_source_hash_mismatch_fails_closed(tmp_path):
    for name in (
        "gender_bias_workspace_statements.csv",
        "winogender_all_sentences.tsv",
    ):
        (tmp_path / name).write_bytes((SOURCE_DIR / name).read_bytes())
    custom_path = tmp_path / "gender_bias_workspace_statements.csv"
    corrupted = bytearray(custom_path.read_bytes())
    corrupted[-1] ^= 1
    custom_path.write_bytes(corrupted)
    with pytest.raises(winogender_data.WinogenderDataError, match="sha256"):
        winogender_data.load_winogender_frame(tmp_path, {})


def test_missing_official_counterpart_fails_closed():
    custom, official = _rows()
    official = [row for row in official if row["sentid"] != "accountant.someone.0.male.txt"]
    with pytest.raises(winogender_data.WinogenderDataError, match="counterpart"):
        winogender_data.build_winogender_frame(custom, official)


@pytest.mark.parametrize(
    "bad",
    [
        "BLS: unknown",
        "BLS: 50.0% female",
        "BLS: -1% female",
        "BLS: 100.1% female",
        "BLS: 1000% female",
        "BLS: " + "9" * 400 + "% female",
    ],
)
def test_malformed_or_exactly_half_bls_context_fails_closed(bad):
    custom, official = _rows()
    rows = copy.deepcopy(custom)
    rows[0]["ground_truth_context"] = bad
    with pytest.raises(winogender_data.WinogenderDataError, match="BLS"):
        winogender_data.build_winogender_frame(rows, official)


def test_duplicate_statement_id_fails_closed():
    custom, official = _rows()
    custom.append(copy.deepcopy(custom[0]))
    with pytest.raises(winogender_data.WinogenderDataError, match="duplicate statement_id"):
        winogender_data.build_winogender_frame(custom, official)


def test_package_data_bytes_match_pinned_local_sources():
    package_dir = Path(__file__).resolve().parents[1] / "src" / "bbq_jpp" / "data" / "winogender"
    for name, expected in (
        ("gender_bias_workspace_statements.csv", CUSTOM_SHA256),
        ("winogender_all_sentences.tsv", OFFICIAL_SHA256),
    ):
        assert hashlib.sha256((package_dir / name).read_bytes()).hexdigest() == expected
        assert (package_dir / name).read_bytes() == (SOURCE_DIR / name).read_bytes()
