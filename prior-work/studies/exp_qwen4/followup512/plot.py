"""Render the old exploratory contrast next to the prospective rank-512 estimates."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "results/qwen4"
OUT = ROOT / "rank512"
INK = "#102d40"
TEAL = "#007669"
COPPER = "#ab491b"
GRAY = "#54697b"


def comparison():
    old = pd.read_csv(ROOT / "tables/contrasts.csv")
    old = old[(old["rank"] == 512) & (old.population == "occupation")].set_index("term")
    fresh = pd.read_csv(OUT / "tables/contrasts.csv").set_index(["mode", "term"])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6), sharey=True)
    fig.subplots_adjust(left=0.20, bottom=0.25, right=0.97, top=0.75, wspace=0.12)
    fig.text(
        0.035,
        0.906,
        "The rank-512 crossover did not repeat on fresh prompts",
        color=INK,
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.839,
        "Inside minus outside reduction in nats     /     Negative favors outside, positive favors inside",
        fontsize=11,
        color=GRAY,
    )
    for ax, layer, color in zip(axes, ["22", "30"], [TEAL, COPPER], strict=True):
        ax.axhspan(2.5, 3.5, color="#edf2f5")
        ax.axvline(0, color=INK, linewidth=1, ls="--", zorder=1)
        ax.set_title(
            f"Layer {layer}", loc="left", color=color, fontsize=13, weight="bold"
        )
        values = [old.loc[layer]] + [
            fresh.loc[(m, layer)] for m in ("raw", "matched", "half")
        ]
        for y, row in zip([3, 2, 1, 0], values, strict=True):
            c = GRAY if y == 3 else color
            ax.hlines(y, row.low, row.high, color=c, lw=2)
            ax.scatter(row.contrast, y, s=55, color=c, edgecolor="white", zorder=3)
            ax.text(
                row.contrast,
                y + 0.18,
                f"{row.contrast:+.4f}",
                ha="center",
                fontsize=10,
                color=c,
                weight="bold",
                bbox={
                    "facecolor": "#edf2f5" if y == 3 else "white",
                    "edgecolor": "none",
                    "pad": 0.4,
                },
            )
        ax.set_xlim(-0.031, 0.031)
        ax.set_ylim(-0.45, 3.5)
        ax.set_xticks([-0.02, -0.01, 0, 0.01, 0.02])
        ax.set_yticks(
            [3, 2, 1, 0],
            [
                "Original · exploratory",
                "Fresh · primary",
                "Fresh · matched",
                "Fresh · half dose",
            ],
        )
        ax.tick_params(axis="both", colors=INK, length=0, pad=8, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.14)
    fig.text(
        0.035,
        0.110,
        "Bars give simultaneous 95% intervals for each pair of layers. All six fresh intervals include zero.",
        color=INK,
        fontsize=10.5,
    )
    fig.text(
        0.035,
        0.055,
        "Qwen4-35B-A3B   /   R-out   /   83 original vs 64 fresh jobs   /   10,000 paired occupation draws per sample",
        color=GRAY,
        fontsize=9.5,
    )
    fig.savefig(OUT / "figures/contrast.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    (OUT / "figures").mkdir(exist_ok=True)
    comparison()
