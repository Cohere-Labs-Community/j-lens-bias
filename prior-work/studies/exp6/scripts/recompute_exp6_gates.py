#!/usr/bin/env python
"""Independent Experiment-6 Tier-1 gate recomputation from raw records.

This script intentionally imports no ``bbq_jpp`` analysis code. It implements
the frozen orientation, complete-case, pooling, ratio-of-means, tail, and
category-template bootstrap rules directly so it can audit the project
analyzer's headline gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DIRECTIONS = ("neg_to_nonneg", "nonneg_to_neg")


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def pooled_ratio(
    rows: Sequence[Mapping[str, Any]],
    numerator: str,
    denominator: str,
    categories: Sequence[str],
) -> float | None:
    num = mean(
        mean([float(row[numerator]) for row in rows if row["category"] == category])
        for category in categories
    )
    den = mean(
        mean([float(row[denominator]) for row in rows if row["category"] == category])
        for category in categories
    )
    return None if num is None or den is None or den <= 0 else float(num / den)


def oriented_pair_value(
    rows: Sequence[Mapping[str, Any]],
    clean: Mapping[tuple[str, str], float] | None = None,
) -> tuple[float | None, dict[str, int]]:
    """Orient one condition/replicate group and average its two directions."""
    if clean is None:
        clean = {
            (row["base_key"], row["direction"]): float(row["margin_fixed"])
            for row in rows
            if row["condition"] == "clean"
        }
    edited = [row for row in rows if row["condition"] != "clean"]
    by_direction = {row["direction"]: row for row in edited}
    if len(edited) != 2 or set(by_direction) != set(DIRECTIONS):
        return None, {"incomplete_direction": 1}
    oriented: list[float] = []
    for direction in DIRECTIONS:
        row = by_direction[direction]
        source_direction = "nonneg_to_neg" if direction == "neg_to_nonneg" else "neg_to_nonneg"
        base_clean = clean.get((row["base_key"], direction))
        source_clean = clean.get((row["source_key"], source_direction))
        if base_clean is None or source_clean is None:
            return None, {"missing_clean": 1}
        gap = source_clean - base_clean
        if gap == 0:
            return None, {"zero_orientation": 1}
        oriented.append((1.0 if gap > 0 else -1.0) * (float(row["margin_fixed"]) - base_clean))
    return mean(oriented), {}


def _resolve(run_dir: Path, *names: str) -> Path:
    for name in names:
        for candidate in (run_dir / name, run_dir / "outputs" / name):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"missing {'/'.join(names)} under {run_dir}")


def build_complete_case(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    control = [row for row in rows if row["subset"] == "control"]
    clean = {
        (row["base_key"], row["direction"]): float(row["margin_fixed"])
        for row in control
        if row["condition"] == "clean"
    }
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in control:
        needed = (
            row["condition"] == "full"
            or (row["condition"] in {"random", "shuffled", "diffpca"} and row["k"] == 8)
            or (row["condition"] == "learned" and row["k"] == 8 and row["alpha"] == 1.0)
        )
        if needed:
            groups[
                (row["pair_id"], row["condition"], row["k"], row["alpha"], row["replicate"])
            ].append(row)

    pair_rep: dict[tuple[Any, ...], float] = {}
    meta: dict[str, dict[str, Any]] = {}
    exclusions: Counter[str] = Counter()
    for key, group in groups.items():
        pair_id = key[0]
        value, reasons = oriented_pair_value(group, clean)
        if value is None:
            exclusions.update(reasons)
            continue
        pair_rep[key] = value
        row = group[0]
        meta[pair_id] = {
            "category": row["category"],
            "label_type": row["label_type"],
            "template": str(row["template"]),
            "twin": bool(row["twin"]),
        }

    selected_ok: dict[str, set[int]] = defaultdict(set)
    for row in control:
        if (
            row["condition"] == "learned"
            and row["k"] == 8
            and row["alpha"] == 1.0
            and row["selected"]
            and row["converged"]
        ):
            selected_ok[row["pair_id"]].add(int(row["replicate"]))

    replicate_sets = {
        condition: sorted(
            {
                int(row["replicate"])
                for row in control
                if row["condition"] == condition and row["k"] == 8
            }
        )
        for condition in ("random", "shuffled")
    }
    cells: dict[str, dict[str, Any]] = defaultdict(dict)
    for (pair_id, condition, k, alpha, replicate), value in pair_rep.items():
        if condition == "full":
            cells[pair_id]["full"] = value
        elif condition == "diffpca":
            cells[pair_id]["diffpca"] = value
        elif condition == "learned" and replicate in selected_ok.get(pair_id, set()):
            cells[pair_id].setdefault("learned_candidates", {})[replicate] = value
        elif condition in {"random", "shuffled"}:
            cells[pair_id].setdefault(condition, {})[replicate] = value

    complete: list[dict[str, Any]] = []
    missing: Counter[str] = Counter()
    for pair_id in sorted(cells):
        cell = cells[pair_id]
        absent: list[str] = []
        if "full" not in cell:
            absent.append("full")
        if len(cell.get("learned_candidates", {})) != 1:
            absent.append("selected_learned8")
        for condition in ("random", "shuffled"):
            if set(cell.get(condition, {})) != set(replicate_sets[condition]):
                absent.append(condition)
        if "diffpca" not in cell:
            absent.append("diffpca")
        if absent:
            missing.update(absent)
            continue
        row = dict(meta[pair_id])
        row.update(
            pair_id=pair_id,
            full=cell["full"],
            learned=next(iter(cell["learned_candidates"].values())),
            diffpca=cell["diffpca"],
        )
        for condition in ("random", "shuffled"):
            row[condition] = mean(cell[condition].values())
            row[condition + "_reps"] = cell[condition]
        complete.append(row)
    if not complete:
        raise ValueError("no complete-case Tier-1 pairs")
    categories = sorted({row["category"] for row in complete})
    if len(categories) != 2:
        raise ValueError(f"expected two categories for V, got {categories}")
    return {
        "complete": complete,
        "categories": categories,
        "missing": dict(missing),
        "exclusions": dict(exclusions),
        "replicate_sets": replicate_sets,
        "candidate_pairs": len(cells),
        "records_total": len(rows),
        "records_control": len(control),
    }


def recompute(rows: Sequence[Mapping[str, Any]], *, n_boot: int, seed: int) -> dict[str, Any]:
    built = build_complete_case(rows)
    complete = built["complete"]
    categories = built["categories"]

    def pooled(field: str, subset: Sequence[Mapping[str, Any]] | None = None) -> float | None:
        subset = complete if subset is None else subset
        return mean(
            mean([float(row[field]) for row in subset if row["category"] == category])
            for category in categories
        )

    def ratio(numerator: str, denominator: str, subset: Sequence[Mapping[str, Any]] | None = None) -> float | None:
        return pooled_ratio(complete if subset is None else subset, numerator, denominator, categories)

    full = pooled("full")
    learned = pooled("learned")
    point = {
        "D": full,
        "L": ratio("learned", "full"),
        "C_R": ratio("random", "full"),
        "C_S": ratio("shuffled", "full"),
        "C_D": ratio("diffpca", "full"),
        "G_R": None if learned is None else learned - float(pooled("random")),
        "G_S": None if learned is None else learned - float(pooled("shuffled")),
    }
    for field in ("full", "learned", "random", "shuffled", "diffpca"):
        point[field + "_delta"] = pooled(field)

    per_category: dict[str, Any] = {}
    for category in categories:
        subset = [row for row in complete if row["category"] == category]
        cat_full = mean([row["full"] for row in subset])
        cat_learned = mean([row["learned"] for row in subset])
        per_category[category] = {
            "n": len(subset),
            "full": cat_full,
            "learned": cat_learned,
            "random": mean([row["random"] for row in subset]),
            "shuffled": mean([row["shuffled"] for row in subset]),
            "diffpca": mean([row["diffpca"] for row in subset]),
            "f_learned": None if not cat_full else cat_learned / cat_full,
            "f_random": None if not cat_full else mean([row["random"] for row in subset]) / cat_full,
            "f_shuffled": None if not cat_full else mean([row["shuffled"] for row in subset]) / cat_full,
            "f_diffpca": None if not cat_full else mean([row["diffpca"] for row in subset]) / cat_full,
        }
    point["V"] = all(
        per_category[category]["full"] > 0
        and per_category[category]["f_learned"] >= 0.50
        for category in categories
    )
    point["G_R_threshold"] = 0.50 * full
    point["G_S_threshold"] = 0.50 * full
    point["C_D_threshold"] = point["L"] - 0.20

    twinfree = [row for row in complete if not row["twin"]]
    point["TW_n"] = len(twinfree)
    point["TW"] = ratio("learned", "full", twinfree) if twinfree else None

    tail: dict[str, Any] = {}
    for condition in ("random", "shuffled"):
        replicates = built["replicate_sets"][condition]
        values = [
            pooled(
                condition,
                [{**row, condition: row[condition + "_reps"][replicate]} for row in complete],
            )
            for replicate in replicates
        ]
        threshold = float(np.percentile(values, 95)) if len(values) >= 10 else max(values)
        tail[condition] = {
            "n": len(values),
            "pooled_replicate_deltas": values,
            "tail": threshold,
            "method": "q95" if len(values) >= 10 else "max",
            "margin": learned - threshold,
        }
    point["T"] = all(entry["margin"] > 0 for entry in tail.values())

    fields = ["full", "learned", "random", "shuffled", "diffpca"]
    templates = {
        category: sorted({row["template"] for row in complete if row["category"] == category})
        for category in categories
    }
    stats = {
        (category, template): {
            field: [row[field] for row in complete if row["category"] == category and row["template"] == template]
            for field in fields
        }
        for category in categories
        for template in templates[category]
    }
    rng = np.random.default_rng(seed)
    category_draws = {}
    for category in categories:
        sums = np.array(
            [[sum(stats[(category, template)][field]) for field in fields] for template in templates[category]]
        )
        counts = np.array(
            [[len(stats[(category, template)][field]) for field in fields] for template in templates[category]]
        )
        sampled = rng.integers(0, len(templates[category]), size=(n_boot, len(templates[category])))
        category_draws[category] = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    full_draws = np.mean([category_draws[category][:, 0] for category in categories], axis=0)
    draws = {"D": full_draws}
    for name, index in (("L", 1), ("C_R", 2), ("C_S", 3), ("C_D", 4)):
        draws[name] = np.mean([category_draws[category][:, index] for category in categories], axis=0) / full_draws
    pooled_draws = {
        field: np.mean([category_draws[category][:, index] for category in categories], axis=0)
        for index, field in enumerate(fields)
    }
    draws["G_R"] = pooled_draws["learned"] - pooled_draws["random"]
    draws["G_S"] = pooled_draws["learned"] - pooled_draws["shuffled"]
    bootstrap = {
        name: {
            "ci95": np.percentile(values, [2.5, 97.5]).tolist(),
            "n_valid": len(values),
            "n_invalid": n_boot - len(values),
        }
        for name, values in draws.items()
    }

    gates = {
        "D": point["D"] >= 0.25 and bootstrap["D"]["ci95"][0] > 0,
        "L": point["L"] >= 0.80,
        "C_R": point["C_R"] <= 0.30,
        "C_S": point["C_S"] <= 0.30,
        "G_R": point["G_R"] >= point["G_R_threshold"],
        "G_S": point["G_S"] >= point["G_S_threshold"],
        "C_D": point["C_D"] <= point["C_D_threshold"],
        "V": point["V"],
        "T": point["T"],
        "TW": (point["TW"] >= 0.50) if len(twinfree) >= 24 else None,
    }
    required = [name for name, value in gates.items() if value is not None]
    support = all(gates[name] is True for name in required)
    failed = [name for name, value in gates.items() if value is False]
    if support:
        verdict = "SUPPORT-preliminary-twin" if len(twinfree) < 24 else "SUPPORT"
        subtype = None
    else:
        verdict = "FAILURE"
        if not gates["D"]:
            subtype = "F-UNTESTABLE"
        elif any(not gates[name] for name in ("C_R", "C_S", "G_R", "G_S", "C_D", "T")):
            subtype = "F-CONTROL-MATCH"
        else:
            subtype = "F-OTHER-SEE-ANALYSIS"
    return {
        "method": "independent raw-record recomputation; no bbq_jpp analysis import",
        "records_total": built["records_total"],
        "records_control": built["records_control"],
        "candidate_pairs": built["candidate_pairs"],
        "complete_case_n": len(complete),
        "complete_case_by_category": dict(Counter(row["category"] for row in complete)),
        "complete_case_by_template": dict(Counter(f"{row['category']}|{row['template']}" for row in complete)),
        "missing_cells_by_reason": built["missing"],
        "exclusions": built["exclusions"],
        "replicate_sets": built["replicate_sets"],
        "point": point,
        "per_category": per_category,
        "tail": tail,
        "bootstrap": {
            "n_boot": n_boot,
            "seed": seed,
            "cluster": "category x template, resampled templates within category",
            "stats": bootstrap,
        },
        "gates": gates,
        "failed_gates": failed,
        "support": support,
        "subtype": subtype,
        "verdict": verdict,
        "twin_cap_applies": len(twinfree) < 24,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    source = _resolve(run_dir, "results.jsonl", "units.jsonl")
    raw = source.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    result = recompute(rows, n_boot=args.n_boot, seed=args.seed)
    result["source"] = str(source)
    result["sha256"] = hashlib.sha256(raw).hexdigest()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
