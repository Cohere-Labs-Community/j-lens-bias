"""Show every null draw and mark the corresponding observed direction."""

import numpy as np
import pandas as pd
from plot import COPPER, GRAY, INK, OUT, TEAL, plt

FAMILIES = [
    ("random", "Gaussian"),
    ("shuffle", "Label shuffle"),
    ("matched_random", "Matched Gaussian"),
    ("matched_shuffle", "Matched shuffle"),
]


def plot():
    controls = pd.read_csv(OUT / "tables/controls.csv").set_index(
        ["family", "layer", "side"]
    )
    effects = pd.read_csv(OUT / "tables/all_effects.csv").set_index("condition")
    extent = max(0.01, abs(effects.reduction).max() * 1.08)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8))
    fig.subplots_adjust(
        left=0.172, right=0.926, top=0.79, bottom=0.175, wspace=0.34, hspace=0.58
    )
    rng = np.random.default_rng(5122026)
    fig.text(
        0.03,
        0.924,
        "How often did a control match or exceed the observed reduction?",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.03,
        0.865,
        "Each dot is one control direction. Diamonds mark observed edits. Counts at right include ties, out of 100.",
        fontsize=11,
        color=GRAY,
    )
    for i, (layer, color) in enumerate([(22, TEAL), (30, COPPER)]):
        for j, (side, desc) in enumerate([("in", "inside"), ("out", "outside")]):
            ax = axes[i, j]
            ax.set_title(
                f"Layer {layer}  /  {desc} R-space",
                loc="left",
                color=INK,
                fontsize=12,
                weight="bold",
                pad=11,
            )
            ax.axvline(0, color=GRAY, lw=0.8, ls="--", zorder=1)
            for y, (fam, _) in enumerate(FAMILIES):
                row = controls.loc[(fam, layer, side)]
                v = effects.loc[
                    [f"{layer}-{fam}_{side}_{d:02}" for d in range(100)], "reduction"
                ]
                ax.scatter(
                    v,
                    rng.uniform(y - 0.20, y + 0.20, 100),
                    s=13,
                    color="#8193a9",
                    alpha=0.54,
                    edgecolors="none",
                )
                ax.scatter(
                    row.real,
                    y,
                    s=86,
                    marker="D",
                    color=color,
                    edgecolors="white",
                    lw=1.1,
                    zorder=4,
                )
                ax.text(
                    1.015,
                    y,
                    f"{int(row.equal_or_larger)}/100",
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    color=color,
                    weight="bold",
                    fontsize=10,
                )
            ax.set_yticks(range(4), [n for _, n in FAMILIES] if j == 0 else [""] * 4)
            ax.set_xlim(-extent, extent)
            ax.set_ylim(3.5, -0.5)
            ax.tick_params(axis="both", length=0, pad=6, colors=INK, labelsize=10)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", alpha=0.16)
            ax.set_axisbelow(True)
            ax.locator_params(axis="x", nbins=5)
            if i == 1:
                ax.set_xlabel(
                    "Gap reduction (nats)", fontsize=10, color=INK, labelpad=6
                )
    fig.text(
        0.03,
        0.055,
        "Qwen4-35B-A3B   /   Rank 512   /   64 held-out occupations   /   1,600 control edits   /   Positive reductions narrow the gap",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(OUT / "figures/controls.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
