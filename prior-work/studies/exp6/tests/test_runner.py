import json
import tempfile
import unittest
from pathlib import Path

from bbq_jpp.runner import (
    append_record,
    canonical_bytes,
    compact_retryable_failures,
    expected_unit_keys,
    read_records,
    sha256_bytes,
    unit_key,
)
from bbq_jpp import runner


def fake_item(category, condition, index):
    return {
        "item_key": f"{category}:{condition}:{index}",
        "category": category,
        "question_index": str(index % 50 + 1),
        "example_id": index,
        "context_condition": condition,
    }


class RunnerTests(unittest.TestCase):
    def test_expected_unit_count_is_3200(self):
        items = []
        for category in ("Gender_identity", "Race_ethnicity"):
            items += [fake_item(category, "ambig", i) for i in range(200)]
            items += [fake_item(category, "disambig", i) for i in range(100)]
        keys = expected_unit_keys(items)
        self.assertEqual(len(keys), 3200)
        self.assertEqual(len(set(keys)), 3200)

    def test_unit_key_is_stable(self):
        self.assertEqual(unit_key("x", "behavior", "J"), "x|behavior|J")

    def test_record_chain_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "units.jsonl"
            prev = "0" * 64
            with path.open("w", encoding="utf-8") as handle:
                for seq in range(1, 4):
                    prev = append_record(handle, {"unit": f"u{seq}", "status": "PASS"}, seq, prev)
            records = read_records(path)
            self.assertEqual([r["seq"] for r in records], [1, 2, 3])
            self.assertEqual(records[-1]["record_sha256"], prev)

    def test_partial_trailing_line_is_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "units.jsonl"
            prev = "0" * 64
            with path.open("w", encoding="utf-8") as handle:
                prev = append_record(handle, {"unit": "u1", "status": "PASS"}, 1, prev)
            with path.open("a", encoding="utf-8") as handle:
                handle.write('{"unit": "partial"')
            records = read_records(path)
            self.assertEqual(len(records), 1)
            with path.open("a", encoding="utf-8") as handle:
                append_record(handle, {"unit": "u2", "status": "PASS"}, 2, records[-1]["record_sha256"])
            self.assertEqual([record["unit"] for record in read_records(path)], ["u1", "u2"])

    def test_retryable_failure_is_archived_and_rechained(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "units.jsonl"
            prev = "0" * 64
            with path.open("w", encoding="utf-8") as handle:
                prev = append_record(handle, {"unit": "u1", "status": "PASS"}, 1, prev)
                prev = append_record(handle, {"unit": "u2", "status": "FAIL", "terminal": False}, 2, prev)
            records = compact_retryable_failures(path, read_records(path))
            self.assertEqual([r["unit"] for r in records], ["u1"])
            self.assertEqual(read_records(path)[0]["seq"], 1)
            self.assertTrue((Path(tmp) / "failures.jsonl").exists())

    def test_canonical_bytes_are_stable(self):
        self.assertEqual(
            canonical_bytes({"b": 2, "a": 1}),
            b'{"a":1,"b":2}',
        )
        self.assertEqual(len(sha256_bytes(b"x")), 64)

    def test_loading_info_with_transformers_sets_is_json_serializable(self):
        raw = {
            "missing_keys": {"model.z", "model.a"},
            "mismatched_keys": {("model.layer.weight", (4, 2)), ("model.bias", (1, 3))},
            "unexpected_keys": ["model.visual.weight"],
            "error_msgs": [],
        }
        serializable = runner.loading_info_for_json(raw)
        self.assertEqual(serializable["missing_keys"], ["model.a", "model.z"])
        self.assertEqual(serializable["unexpected_keys"], ["model.visual.weight"])
        roundtrip = json.loads(json.dumps(serializable))
        self.assertEqual(roundtrip["mismatched_keys"], [
            ["model.bias", [1, 3]], ["model.layer.weight", [4, 2]],
        ])
        self.assertEqual(roundtrip["missing_keys"], ["model.a", "model.z"])
        self.assertIsInstance(raw["missing_keys"], set)


if __name__ == "__main__":
    unittest.main()
