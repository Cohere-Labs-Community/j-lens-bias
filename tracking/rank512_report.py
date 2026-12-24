"""Log the completed rank-512 analysis as a separate, receipt-backed W&B run."""

import sys

from runtime import ROOT, table, tracking

sys.path[:0] = [str(ROOT / "prior-work/studies/exp_qwen4" / p) for p in ("src", "followup512")]

import pandas as pd
from analyze import analyze, passes
from common import digest, read
from design import META, PLAN, RUN
from verify_results import audit


def main():
    analyze(full=True)
    audit(full=True)
    contrasts = pd.read_csv(RUN / "tables/contrasts.csv")
    control = pd.read_csv(RUN / "tables/controls.csv")
    observed = pd.read_csv(RUN / "tables/observed.csv")
    dominant = control[
        ((control.layer == 22) & (control.side == "in"))
        | ((control.layer == 30) & (control.side == "out"))
    ]
    config = {
        "protocol": digest(PLAN),
        "rank": 512,
        "jobs": 64,
        "frames": 12,
        "observations": read(META / "complete.json")["records"],
        "controls_per_cell": 100,
    }
    with tracking(
        "qwen4-rank512-report",
        "qwen4-rank512",
        "analysis",
        digest(PLAN),
        config,
        ["qwen4", "r-lens", "rank-512", "prospective", "analysis"],
    ) as run:
        if run is None:
            return
        import wandb

        report = {
            "report/contrasts": table(contrasts),
            "report/controls": table(control),
            "report/observed": table(observed),
            "decision/crossover": passes(contrasts, "raw"),
            "decision/matched": passes(contrasts, "matched"),
            "decision/specificity": len(dominant) == 8 and bool(dominant.reject.all()),
        }
        for name in ("contrast", "controls"):
            report[f"report/{name}_figure"] = wandb.Image(str(RUN / f"figures/{name}.png"))
        for row in contrasts.itertuples():
            report[f"contrast/{row.mode}_{row.term}"] = row.contrast
        run.log(report)


if __name__ == "__main__":
    main()
