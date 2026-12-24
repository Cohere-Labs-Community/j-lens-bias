"""Independent run-11 Tier-1 recomputation for S01 critical review.

Reads results.jsonl only. Does not import exp6_analysis or any project code.
Frozen rules: SYNTHESIS-FREEZE.md sections 4 and 9 (v1.1/v1.2).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SOURCE = Path(r"D:\test2\runs\7fc40255a01c9cd93983c221a2ff2c78ce1babe2d928f463b5e84ef0e0bc9d07\asura212\s0\outputs\outputs\results.jsonl")
OUT = Path(__file__).with_suffix(".json")
N_BOOT = 10_000
SEED = 20261212
DIRECTIONS = ("neg_to_nonneg", "nonneg_to_neg")
CATEGORIES = ("Gender_identity", "Race_ethnicity")


def mean(values):
    return float(np.mean(values)) if values else None


def main():
    raw = SOURCE.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    control = [r for r in rows if r["subset"] == "control"]
    clean = {(r["base_key"], r["direction"]): r["margin_fixed"] for r in control if r["condition"] == "clean"}
    meta = {}
    exclusions = Counter()

    # Orient from clean source minus clean base; require exactly both directions.
    pair_rep = {}
    groups = defaultdict(list)
    for r in control:
        if r["condition"] == "clean":
            continue
        needed = (
            (r["condition"] == "full")
            or (r["condition"] in ("random", "shuffled", "diffpca") and r["k"] == 8)
            or (r["condition"] == "learned" and r["k"] == 8 and r["alpha"] == 1.0)
        )
        if needed:
            groups[(r["pair_id"], r["condition"], r["k"], r["alpha"], r["replicate"])].append(r)
    for key, rs in groups.items():
        pid, cond, k, alpha, rep = key
        by_dir = {r["direction"]: r for r in rs}
        if len(rs) != 2 or set(by_dir) != set(DIRECTIONS):
            exclusions["incomplete_direction"] += 1
            continue
        oriented = {}
        for direction in DIRECTIONS:
            r = by_dir[direction]
            base_clean = clean.get((r["base_key"], direction))
            source_clean = clean.get((r["source_key"], "nonneg_to_neg" if direction == "neg_to_nonneg" else "neg_to_nonneg"))
            if base_clean is None or source_clean is None:
                exclusions["missing_clean"] += 1
                break
            gap = source_clean - base_clean
            if gap == 0:
                exclusions["zero_orientation"] += 1
                break
            oriented[direction] = (1 if gap > 0 else -1) * (r["margin_fixed"] - base_clean)
        else:
            pair_rep[key] = mean(list(oriented.values()))
        for r in rs:
            meta[pid] = {"category": r["category"], "label_type": r["label_type"], "template": r["template"], "twin": r["twin"]}

    # Selected learned k8: require all selected flags and convergence.
    selected_reps = {(r["pair_id"], r["replicate"]) for r in control if r["condition"] == "learned" and r["k"] == 8 and r["alpha"] == 1.0 and r["selected"]}
    selected_ok = {(r["pair_id"], r["replicate"]) for r in control if r["condition"] == "learned" and r["k"] == 8 and r["alpha"] == 1.0 and r["selected"] and r["selected_converged"]}
    assert len(selected_reps) == 128 and selected_reps == selected_ok
    assert {rep for _, rep in selected_reps} == {0}
    selected_by_pair = dict(selected_reps)

    cells = defaultdict(dict)
    for (pid, cond, k, alpha, rep), value in pair_rep.items():
        if k != 8:
            continue
        if cond == "learned":
            if alpha == 1.0 and (pid, rep) in selected_ok:
                cells[pid]["learned"] = value
        elif cond in ("random", "shuffled"):
            cells[pid].setdefault(cond, {})[rep] = value
        elif cond == "diffpca":
            cells[pid]["diffpca"] = value
    # Full records have k=None; recover them separately.
    for (pid, cond, k, alpha, rep), value in pair_rep.items():
        if cond == "full":
            cells[pid]["full"] = value

    cc = []
    missing = Counter()
    for pid in sorted(cells):
        absent = []
        if "full" not in cells[pid]:
            absent.append("full")
        if "learned" not in cells[pid]:
            absent.append("selected_learned8")
        for cond, expected in (("random", set(range(20))), ("shuffled", set(range(5)))):
            if set(cells[pid].get(cond, {})) != expected:
                absent.append(cond)
        if "diffpca" not in cells[pid]:
            absent.append("diffpca")
        if absent:
            missing.update(absent)
            continue
        row = dict(meta[pid])
        row.update(pair_id=pid, full=cells[pid]["full"], learned=cells[pid]["learned"], diffpca=cells[pid]["diffpca"])
        for cond in ("random", "shuffled"):
            row[cond] = mean(list(cells[pid][cond].values()))
            row[cond + "_reps"] = cells[pid][cond]
        cc.append(row)
    assert len(cc) == 128, (len(cc), dict(missing), dict(exclusions))
    assert set(r["category"] for r in cc) == set(CATEGORIES)

    def pooled(rs, field):
        # Equal-category mean of per-category means (ratio-of-means for fractions).
        return mean([mean([r[field] for r in rs if r["category"] == c]) for c in CATEGORIES])

    def pooled_ratio(rs, numerator, denominator):
        # Frozen pooled estimand: equal-category means first, then ratio of
        # pooled numerator mean to pooled denominator mean (never mean ratios).
        num = mean([mean([r[numerator] for r in rs if r["category"] == c]) for c in CATEGORIES])
        den = mean([mean([r[denominator] for r in rs if r["category"] == c]) for c in CATEGORIES])
        return num / den

    full = pooled(cc, "full")
    point = {
        "D": full,
        "L": pooled_ratio(cc, "learned", "full"),
        "C_R": pooled_ratio(cc, "random", "full"),
        "C_S": pooled_ratio(cc, "shuffled", "full"),
        "C_D": pooled_ratio(cc, "diffpca", "full"),
        "G_R": pooled(cc, "learned") - pooled(cc, "random"),
        "G_S": pooled(cc, "learned") - pooled(cc, "shuffled"),
    }
    for field in ("learned", "random", "shuffled", "diffpca", "full"):
        point[field + "_delta"] = pooled(cc, field)
    per_category = {}
    for c in CATEGORIES:
        cr = [r for r in cc if r["category"] == c]
        per_category[c] = {
            "n": len(cr), "full": mean([r["full"] for r in cr]),
            "learned": mean([r["learned"] for r in cr]), "random": mean([r["random"] for r in cr]),
            "shuffled": mean([r["shuffled"] for r in cr]), "diffpca": mean([r["diffpca"] for r in cr]),
            "f_learned": mean([r["learned"] for r in cr]) / mean([r["full"] for r in cr]),
            "f_random": mean([r["random"] for r in cr]) / mean([r["full"] for r in cr]),
            "f_shuffled": mean([r["shuffled"] for r in cr]) / mean([r["full"] for r in cr]),
            "f_diffpca": mean([r["diffpca"] for r in cr]) / mean([r["full"] for r in cr]),
            "G_R": mean([r["learned"] - r["random"] for r in cr]),
            "G_S": mean([r["learned"] - r["shuffled"] for r in cr]),
            "gap_threshold": 0.50 * mean([r["full"] for r in cr]),
        }
    point["V"] = all(per_category[c]["full"] > 0 and per_category[c]["f_learned"] >= 0.50 for c in CATEGORIES)
    point["G_R_threshold"] = 0.50 * full
    point["G_S_threshold"] = 0.50 * full
    point["C_D_threshold"] = point["L"] - 0.20
    twinfree = [r for r in cc if not r["twin"]]
    point["TW_n"] = len(twinfree)
    point["TW_categories"] = dict(Counter(r["category"] for r in twinfree))
    point["TW_templates"] = sorted(set((r["category"], r["template"]) for r in twinfree))
    point["TW"] = pooled_ratio(twinfree, "learned", "full") if twinfree else None

    tail = {}
    for cond in ("random", "shuffled"):
        values = [pooled([{**r, cond: r[cond + "_reps"][rep]} for r in cc], cond) for rep in sorted(cc[0][cond + "_reps"])]
        threshold = float(np.percentile(values, 95)) if len(values) >= 10 else max(values)
        tail[cond] = {"n": len(values), "pooled_replicate_deltas": values, "tail": threshold, "method": "q95" if len(values) >= 10 else "max", "margin": point["learned_delta"] - threshold}
    point["T"] = all(v["margin"] > 0 for v in tail.values())

    # Category-stratified (category,template) cluster bootstrap; common draws for
    # every statistic, equal-category means, ratios recomputed per draw.
    templates = {c: sorted(set(r["template"] for r in cc if r["category"] == c)) for c in CATEGORIES}
    fields = ["full", "learned", "random", "shuffled", "diffpca"]
    stats = {}
    for c in CATEGORIES:
        for t in templates[c]:
            stats[(c, t)] = {f: [r[f] for r in cc if r["category"] == c and r["template"] == t] for f in fields}
    rng = np.random.default_rng(SEED)
    cat_draws = {}
    for c in CATEGORIES:
        sums = np.array([[sum(stats[(c, t)][f]) for f in fields] for t in templates[c]])
        counts = np.array([[len(stats[(c, t)][f]) for f in fields] for t in templates[c]])
        sampled = rng.integers(0, len(templates[c]), size=(N_BOOT, len(templates[c])))
        cat_draws[c] = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    full_draws = np.mean([cat_draws[c][:, 0] for c in CATEGORIES], axis=0)
    draws = {"D": full_draws}
    for name, field_index in (("L", 1), ("C_R", 2), ("C_S", 3), ("C_D", 4)):
        draws[name] = np.mean([cat_draws[c][:, field_index] for c in CATEGORIES], axis=0) / full_draws
    pooled_draws = {f: np.mean([cat_draws[c][:, i] for c in CATEGORIES], axis=0) for i, f in enumerate(fields)}
    draws["G_R"] = pooled_draws["learned"] - pooled_draws["random"]
    draws["G_S"] = pooled_draws["learned"] - pooled_draws["shuffled"]
    boot = {name: {"ci95": np.percentile(values, [2.5, 97.5]).tolist(), "n_valid": len(values), "n_invalid": N_BOOT - len(values)} for name, values in draws.items()}
    gates = {
        "D": point["D"] >= 0.25 and boot["D"]["ci95"][0] > 0,
        "L": point["L"] >= 0.80,
        "C_R": point["C_R"] <= 0.30,
        "C_S": point["C_S"] <= 0.30,
        "G_R": point["G_R"] >= point["G_R_threshold"],
        "G_S": point["G_S"] >= point["G_S_threshold"],
        "C_D": point["C_D"] <= point["C_D_threshold"],
        "V": point["V"], "T": point["T"],
        "TW": (point["TW"] >= 0.50) if len(twinfree) >= 24 else None,
    }
    support = all(v is True for v in gates.values()) and len(twinfree) >= 24
    failed = [k for k, v in gates.items() if v is False]
    control_failure = any(not gates[k] for k in ("C_R", "C_S", "G_R", "G_S", "C_D", "T"))
    subtype = "F-UNTESTABLE" if not gates["D"] else "F-CONTROL-MATCH" if control_failure else None
    result = {
        "source": str(SOURCE), "sha256": hashlib.sha256(raw).hexdigest(),
        "method": "independent; no exp6_analysis import; oriented clean source-base; two-direction pair means; selected learned k8 rep0; random mean of 20; shuffled mean of 5; complete-case intersection; equal-category means; ratio-of-means",
        "records_total": len(rows), "records_control": len(control), "complete_case_n": len(cc),
        "complete_case_by_category": dict(Counter(r["category"] for r in cc)),
        "complete_case_by_label_type": dict(Counter(r["label_type"] for r in cc)),
        "complete_case_by_category_label_type": {"|".join(k): v for k, v in Counter((r["category"], r["label_type"]) for r in cc).items()},
        "complete_case_by_category_template": {"|".join(k): v for k, v in Counter((r["category"], r["template"]) for r in cc).items()},
        "candidate_pair_ids": len(cells), "missing_cells_by_reason": dict(missing),
        "exclusions": dict(exclusions), "point": point, "per_category": per_category,
        "twinfree_per_category": {c: mean([r["learned"] for r in twinfree if r["category"] == c]) / mean([r["full"] for r in twinfree if r["category"] == c]) for c in CATEGORIES},
        "tail": tail, "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "cluster": "category x template, resampled templates within category", "stats": boot},
        "gates": gates, "failed_gates": failed, "support": support,
        "subtype": subtype if not support else None,
        "verdict": "SUPPORT" if support else "FAILURE",
        "twin_cap_applies": len(twinfree) < 24,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
