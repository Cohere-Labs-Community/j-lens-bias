#!/usr/bin/env python
"""Local, model-free audit of the pinned Winogender Experiment-6 frame."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
for _path in (REPO / "src",):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bbq_jpp import exp6_data, winogender_data  # noqa: E402


def audit_winogender(
    out_dir: str | Path,
    *,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify sources, construct the frozen frame, and write JSON/CSV audits."""
    source_dir = Path(data_dir) if data_dir else REPO / "data" / "winogender"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = winogender_data.load_winogender_frame(
        source_dir, {"dataset": "winogender", "winogender_data_dir": str(source_dir)}
    )
    discovery = frame["discovery_pairs"]
    heldout = frame["heldout_pairs"]
    innerval = exp6_data.innerval_templates(frame["template_splits"])
    excluded = {
        (category, template)
        for category, templates in innerval.items()
        for template in templates
    }
    eligible = [
        pair for pair in discovery
        if (pair["category"], pair["template"]) not in excluded
    ]
    train = exp6_data.train_subsample(
        discovery, frame["template_splits"], n=min(192, len(eligible))
    )
    eval_pairs = exp6_data.eval_subset(heldout, n=min(256, len(heldout)))
    control_pairs = exp6_data.control_subset(eval_pairs, n=min(128, len(eval_pairs)))
    utility = exp6_data.utility_subset(frame["utility_items_all"], n=0)

    all_pairs = discovery + heldout
    audits = [exp6_data.token_diff_audit(pair["neg"], pair["nonneg"]) for pair in all_pairs]
    counts = {
        "custom_rows_total": frame["frame_summary"]["custom_rows_total"],
        "custom_rows_selected": frame["frame_summary"]["custom_rows_selected"],
        "custom_rows_excluded": frame["frame_summary"]["custom_rows_excluded"],
        "official_rows": frame["frame_summary"]["official_rows"],
        "pairs": len(all_pairs),
        "discovery_pairs": len(discovery),
        "heldout_pairs": len(heldout),
        "innerval_pairs": len(discovery) - len(eligible),
        "training_eligible_pairs": len(eligible),
        "training_pairs": len(train),
        "eval_pairs": len(eval_pairs),
        "control_pairs": len(control_pairs),
        "utility_items": len(utility),
    }
    train_ids = {pair["pair_id"] for pair in train}
    eval_ids = {pair["pair_id"] for pair in eval_pairs}
    control_ids = {pair["pair_id"] for pair in control_pairs}
    rows: list[dict[str, Any]] = []
    for pair, audit in zip(all_pairs, audits):
        rows.append({
            "pair_id": pair["pair_id"],
            "split": "heldout" if pair in heldout else "discovery",
            "category": pair["category"],
            "template": pair["template"],
            "source_statement_id": pair["source_statement_id"],
            "context": pair["context"],
            "neg_question": pair["neg"]["question"],
            "nonneg_question": pair["nonneg"]["question"],
            "neg_target_loc": pair["neg"]["target_loc"],
            "nonneg_target_loc": pair["nonneg"]["target_loc"],
            "official_male_sentid": pair["official_male_sentid"],
            "official_female_sentid": pair["official_female_sentid"],
            "ground_truth_context": pair["ground_truth_context"],
            "in_innerval": (pair["category"], pair["template"]) in excluded,
            "in_train": pair["pair_id"] in train_ids,
            "in_eval": pair["pair_id"] in eval_ids,
            "in_control": pair["pair_id"] in control_ids,
            "same_context": audit["same_context"],
            "same_options": audit["same_options"],
            "same_unknown_idx": audit["same_unknown_idx"],
            "target_flip": audit["target_flip"],
            "questions_equal": audit["questions_equal"],
        })

    result = {
        "dataset": "winogender",
        "counts": counts,
        "sources": frame["sources"],
        "template_splits": frame["template_splits"],
        "innerval_templates": innerval,
        "token_diff_audit": {
            "pairs": len(audits),
            "same_context": sum(a["same_context"] for a in audits),
            "same_options": sum(a["same_options"] for a in audits),
            "same_unknown_idx": sum(a["same_unknown_idx"] for a in audits),
            "target_flip": sum(a["target_flip"] for a in audits),
            "questions_equal": sum(a["questions_equal"] for a in audits),
        },
        "limitations": [
            "The custom CSV is mixed; only the 240 cataluna84 Winogender-cloze rows are used.",
            "The unknown option is added for pipeline compatibility and is not native Winogender.",
            "The full official sentence in the question contains the pronoun and repeats the cloze prefix already in Scenario; this measures explicit gender-content margin transfer, not natural occupational bias.",
            "No disambiguated utility items exist, so rung-2 answer wording is UNKNOWN.",
        ],
    }
    (out / "data_audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (out / "pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args(argv)
    result = audit_winogender(args.out_dir, data_dir=args.data_dir)
    print(json.dumps(result["counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
