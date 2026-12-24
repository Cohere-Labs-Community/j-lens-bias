"""Only allowlisted, aggregate research results are eligible for historical import."""

import argparse
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
from runtime import ROOT, table, tracking

STUDIES = ROOT / "prior-work/studies"
SMALL = "Qwen3.5-2B"
MEDIUM = "Qwen3.5-4B"


def readouts(lens):
    rows = json.loads((STUDIES / "results" / f"{lens}_readouts.json").read_text())
    scores = np.array(
        [[x["score"] for x in r["layers"]] for r in rows if r["biased_word"] != "neutral"], float
    )
    if scores.shape != (343, 24):
        raise ValueError("Unexpected readout data")
    return pd.DataFrame(
        dict(
            layer=[str(i) for i in range(23)] + ["model"],
            n=len(scores),
            mean_abs_gap=np.abs(scores).mean(0),
            sign_agreement=(np.sign(scores) == np.sign(scores[:, -1:])).mean(0),
        )
    )


def aggregate_csv(base, name, labels):
    # No generic text passthrough. Only numeric columns and controlled categorical labels.
    df = pd.read_csv(STUDIES / base / f"{name}.csv")
    selected = {}
    for k in df.columns:
        if k in labels:
            series = df[k].astype(str)
            if not series.str.fullmatch(r"[a-zA-Z0-9_. +−/-]{1,40}").all():
                raise ValueError(f"Check {base}/{name} label {k}")
            selected[k] = series
        elif pd.api.types.is_numeric_dtype(df[k]) and not k.startswith("Unnamed"):
            selected[k] = df[k]
    return pd.DataFrame(selected)


def exp5(path):
    names = [
        "cosine",
        "ablation",
        "steer_0.8",
        "steer_1.6",
        "matched_0.1",
        "matched_0.5",
        "paired",
        "wiki_0.8",
        "wiki_1.6",
    ]
    result = []
    index = -1
    for line in path.read_text().splitlines():
        if not line.startswith("| "):
            continue
        fields = [s.strip() for s in line.strip("|").split("|")]
        if fields[0] in ("layer", "budget"):
            index += 1
            headers = fields
            continue
        start = 2 if index == 6 else 1
        for column, cell in zip(headers[start:], fields[start:], strict=True):
            numbers = [float(v) for v in re.findall(r"[+-]?(?:\d+\.)?\d+", cell)]
            if not numbers:
                continue
            row = dict(
                section=names[index], layer=int(fields[start - 1]), direction=column.split()[0]
            )
            if index == 6:
                row["budget"] = float(fields[0])
            keys = {
                0: ["cosine"],
                1: ["flip", "dLD", "KL"],
                2: ["flip", "KL"],
                3: ["flip", "KL"],
                4: ["flip", "ci_low", "ci_high"],
                5: ["flip", "ci_low", "ci_high"],
                6: ["flip_diff", "ci_low", "ci_high"],
                7: ["KL"],
                8: ["KL"],
            }[index]
            row.update(zip(keys, numbers, strict=True))
            result.append(row)
    if index != len(names) - 1:
        raise ValueError("Experiment 5 table layout changed")
    return pd.DataFrame(result)


def legacy_sweep(data):
    rows = []
    for position, layers in data.items():
        for layer, metrics in layers.items():
            for direction, interval in metrics["pt"].items():
                point, low, high = interval if interval is not None else (None, None, None)
                rows.append(
                    dict(
                        edit=position,
                        layer=int(layer),
                        direction=direction,
                        flip_at_task_kl_01=point,
                        low=low,
                        high=high,
                        flip_at_collateral_kl_01=metrics["cm"].get(direction),
                    )
                )
    return pd.DataFrame(rows)


def summaries():
    for lens in ("jlens", "jpp"):
        df = readouts(lens)
        yield (
            f"readouts-{lens}",
            SMALL,
            {"readouts": df},
            {
                "model/mean_abs_gap": df.mean_abs_gap.iloc[-1],
                "layer_22/sign_agreement": df.sign_agreement.iloc[22],
            },
        )
    files = ["exp1_ext_summary", "exp1_ext_random", "exp1_results_v3"]
    tables = {k: aggregate_csv("exp1", k, ["lens", "cond", "mode"]) for k in files}
    focus = tables["exp1_ext_summary"]
    metrics = {
        f"{r.lens.replace(' ', '_')}/L{r.layer}_{r.cond}": r.reduction for r in focus.itertuples()
    }
    yield "exp1", MEDIUM, tables, metrics
    for prefix, mode in [("", "last"), ("allpos_", "all")]:
        df = exp5(STUDIES / "exp5" / (prefix + "exp5_summary.md"))
        metrics = {
            f"matched_kl_01/L{r.layer}_{r.direction}": r.flip
            for r in df[df.section == "matched_0.1"].itertuples()
        }
        yield "exp5-" + mode, SMALL, {"baseline": df}, metrics
    for name, folder in [("bbq", "exp6-run11"), ("winogender", "winogender/run1")]:
        base = "exp6/reports/" + folder
        gates = aggregate_csv(base, "gates", ["gate"])
        curve = aggregate_csv(base, "curve_tier1" if name == "winogender" else "curve", [])
        metrics = {"gate/" + row.gate: row.value for row in gates.itertuples()}
        metrics["verdict/failed_control_match"] = bool(
            (gates.gate.eq("C_S") & ~gates["pass"]).any()
        )
        yield f"exp6-das-{name}", MEDIUM, {"gates": gates, "curve": curve}, metrics
    sweep = json.loads((STUDIES / "exp6_7/summary67.json").read_text())
    for name in ("exp6_bbq", "exp6_himher", "exp6_number", "exp7_bbq", "exp7_shehe"):
        df = legacy_sweep(sweep[name])
        metrics = {
            f"{r.edit}/L{r.layer}_{r.direction}": r.flip_at_task_kl_01
            for r in df.itertuples()
            if pd.notna(r.flip_at_task_kl_01)
        }
        yield "sweep-" + name, SMALL, {"matched_kl": df}, metrics
    for suffix in ("", "_run2"):
        base = "Jpp_knob_Diego/experiment7_Qwen3.5-2B_full" + suffix
        tables = {
            k: aggregate_csv(base, k, ["arrow", "group", "refers_to"])
            for k in ("sweep_summary", "checks", "regression", "she_by_group")
        }
        yield (
            "exp7-knob-" + ("run2" if suffix else "run1"),
            SMALL,
            tables,
            {"mean/" + k: tables["sweep_summary"][k].mean() for k in ("M6", "M7", "M8")},
        )
    base = "Jpp_knob_Diego/Neuron_Arrow_exp/part2_Qwen3.5-2B_run2"
    keys = (
        "stepA_layers",
        "stepB_arrows",
        "stepC_bbq_transfer",
        "stepC_switch_off",
        "stepD_topography",
        "stepE_gains",
        "stepE_shares",
    )
    tables = {k: aggregate_csv(base, k, ["arrow", "set", "condition", "position"]) for k in keys}
    yield (
        "neuron-arrows-run2",
        SMALL,
        tables,
        {"correlation/L" + str(r.layer): r.r for r in tables["stepA_layers"].itertuples()},
    )


def validated():
    jobs = []
    for name, model, tables, metrics in summaries():
        if not metrics or any(not math.isfinite(v) for v in metrics.values()):
            raise ValueError(f"Summary scalar data incomplete for {name}")
        for df in tables.values():
            if not 0 < len(df) < 10000:
                raise ValueError(f"Unexpected table size for {name}")
            if set(df.columns) & {
                "text",
                "id",
                "statement",
                "statement_id",
                "example_id",
                "job",
                "occupation",
                "prompt",
                "sentence",
            }:
                raise ValueError("Only aggregate metrics may be imported")
        content = "".join(k + df.to_csv(index=False) for k, df in sorted(tables.items()))
        version = hashlib.sha256(content.encode()).hexdigest()
        jobs.append((name, model, tables, metrics, version))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Send the allowlisted summary tables and scalar metrics",
    )
    args = parser.parse_args()
    for task, model, tables, metrics, version in validated():
        name = "historical-" + task
        if not args.upload:
            print(name, {k: len(df) for k, df in tables.items()}, len(metrics))
            continue
        cfg = dict(
            historical=True,
            source="repository summary",
            model=model,
            experiment=task,
            summary_sha256=version,
            source_revision="e5c90568b0b0e6777dd2d9fd68c1cf6bda24d2df",
        )
        with tracking(
            name, "historical", "historical", version, cfg, ["historical", model, task]
        ) as run:
            if run is not None:
                run.log({**metrics, **{"summary/" + k: table(df) for k, df in tables.items()}})


if __name__ == "__main__":
    main()
