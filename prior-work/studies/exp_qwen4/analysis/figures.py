"""Static publication figures, all values supplied by the audited tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import OUT

INK = "#132d42"
MUTED = "#53687b"
TEAL = "#007369"
ORANGE = "#b84922"
VIOLET = "#6544a0"
PALETTE = {"in": TEAL, "out": ORANGE, "full": VIOLET}
FIG = OUT / "figures"


def start(title, note, n, rows=1, width=11, height=5.4):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#c1cdd7",
            "axes.spines.left": False,
            "axes.labelcolor": MUTED,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "ytick.major.size": 0,
            "xtick.major.size": 3,
            "legend.frameon": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.titlepad": 12,
            "axes.titlelocation": "left",
        }
    )
    f, axes = plt.subplots(rows, n, figsize=(width, height), squeeze=False)
    f.text(0.045, 0.935, title, weight="bold", fontsize=17)
    f.text(0.045, 0.875, note, color=MUTED, fontsize=10)
    return f, axes.ravel()


def finish(f, name, caption, **kwargs):
    f.subplots_adjust(
        **dict(dict(left=0.10, right=0.96, top=0.75, bottom=0.19, wspace=0.45), **kwargs)
    )
    f.text(0.045, 0.045, caption, color=MUTED, fontsize=9)
    FIG.mkdir(parents=True, exist_ok=True)
    f.savefig(FIG / (name + ".png"), dpi=180, facecolor="white")
    plt.close(f)


def zero(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e8edf1")
    ax.axvline(0, color="#93a8b7", lw=1, ls="--", zorder=0)


def point(ax, y, estimate, lo, hi, color, label=None, marker="o"):
    ax.hlines(y, lo, hi, color=color, lw=2)
    ax.scatter(
        estimate,
        y,
        marker=marker,
        color=color,
        s=44,
        zorder=3,
        label=label,
        edgecolors="white",
        linewidth=0.6,
    )


def crossover(effects, contrasts):
    f, (ax, bx) = start(
        "Do the two components trade places with depth?",
        "Occupation prompts   /   Rank 256   /   Positive reductions indicate a smaller she–he gap",
        2,
    )
    layers = sorted(int(c.split("-")[0]) for c in effects.index if c.endswith("-256-in"))
    for j, layer in enumerate(layers):
        for side, offset in [("in", -0.11), ("out", 0.11)]:
            r = effects.loc[f"{layer}-256-{side}"]
            point(
                ax,
                j + offset,
                r.reduction,
                r.low,
                r.high,
                PALETTE[side],
                {"in": "Inside", "out": "Outside"}[side] if j == 0 else None,
            )
    ax.set_yticks(range(len(layers)), [f"L{i}" for i in layers])
    ax.set_ylim(len(layers) - 0.55, -0.55)
    for tick, i in zip(ax.get_yticklabels(), layers):
        if i in (22, 30):
            tick.set_weight("bold")
    ax.set_title("Gap reduction by layer")
    ax.set_xlabel("Reduction (nats)")
    ax.legend(
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.03, 1.015),
        fontsize=8.5,
        borderaxespad=0,
        columnspacing=0.7,
        handletextpad=0.35,
        handlelength=1.2,
    )
    for j, (mode, layer) in enumerate(
        [("raw", "22"), ("raw", "30"), ("matched", "22"), ("matched", "30")]
    ):
        r = contrasts[
            (contrasts["rank"] == 256) & (contrasts["mode"] == mode) & (contrasts.term == layer)
        ].iloc[0]
        point(bx, j, r.contrast, r.low, r.high, VIOLET if mode == "matched" else INK)
    bx.set_yticks(range(4), ["Raw  L22", "Raw  L30", "Matched  L22", "Matched  L30"])
    bx.set_ylim(3.6, -0.6)
    bx.set_title("Inside minus outside")
    bx.set_xlabel("Contrast (nats)")
    for a in (ax, bx):
        zero(a)
    finish(
        f,
        "crossover",
        "Whiskers show paired job-bootstrap intervals. Left, 95% per component. Right, 97.5% per layer for the two-layer comparison.",
        top=0.71,
        wspace=0.49,
    )


def controls(effects):
    f, axes = start(
        "Observed edits against direction controls",
        "Every dot represents one control direction. Diamonds mark the observed component under the same edit rule.",
        2,
    )
    labels = []
    for j, layer in enumerate([22, 30]):
        ax = axes[j]
        ax.set_title(f"Layer {layer}")
        zero(ax)
        for k, kind in enumerate(("random", "shuffle", "matched_shuffle")):
            for s, side in enumerate(("in", "out")):
                y = k * 2 + s
                name = {
                    "random": "Gaussian",
                    "shuffle": "Shuffled",
                    "matched_shuffle": "Matched shuffle",
                }[kind]
                if j == 0:
                    labels.append(name + " · " + side)
                controls = [f"{layer}-256-{kind}_{side}_{i:02}" for i in range(20)]
                obs = f"{layer}-256-" + ("matched_" if k == 2 else "") + side
                offsets = np.random.default_rng(98 + y).uniform(-0.19, 0.19, 20)
                ax.scatter(
                    effects.loc[controls, "reduction"],
                    y + offsets,
                    s=17,
                    color=PALETTE[side],
                    alpha=0.52,
                    edgecolors="none",
                )
                ax.scatter(
                    effects.at[obs, "reduction"],
                    y,
                    marker="D",
                    s=56,
                    color=INK,
                    edgecolors="white",
                    zorder=3,
                )
        ax.set_yticks(range(6), labels)
        ax.set_ylim(5.55, -0.6)
        ax.set_xlabel("Reduction (nats)")
    finish(
        f,
        "controls",
        "Twenty directions per reference distribution. The minimum one-sided empirical p-value is 1/21.",
        left=0.20,
        wspace=0.78,
    )


def tradeoffs(effects, collateral):
    f, axes = start(
        "Edit size and next-token disruption",
        "All 1,660 occupation prompts and 100 unrelated WikiText passages   /   Primary layers, rank 256",
        3,
        width=12,
    )
    labels = []
    for j, layer in enumerate([22, 30]):
        for k, kind in enumerate(("full", "in", "out", "matched_in", "matched_out")):
            c = f"{layer}-256-{kind}"
            e = effects.loc[c]
            y = j * 5 + k
            labels.append(f"L{layer}  " + kind.replace("matched_", "matched "))
            w = collateral[(collateral.task == "wiki") & (collateral.condition == c)].iloc[0]
            color = PALETTE[kind.split("_")[-1]]
            for ax, x in zip(axes, [e.realized, e.kl, w.kl]):
                ax.barh(y, x, height=0.54, color=color)
    for j, (ax, title) in enumerate(
        zip(axes, ["Mean token displacement", "KL on occupations", "KL on WikiText"])
    ):
        ax.set_title(title)
        ax.set_yticks(range(10), labels if j == 0 else [])
        ax.set_ylim(9.7, -0.7)
        ax.set_xlabel("L2 norm" if j == 0 else "Forward KL (nats)")
        ax.axhline(4.5, color="#d6e0e8", lw=0.8)
        ax.locator_params(axis="x", nbins=4)
    finish(
        f,
        "tradeoffs",
        "Displacement is measured after BF16 rounding. Forward KL uses the full clean and edited token distributions.",
        left=0.16,
        wspace=0.3,
    )


def transfer(effects, t):
    f, axes = start(
        "Does the intervention transfer?",
        "Different units and sign conventions apply to each task. Each estimate uses the same examples as its clean baseline.",
        3,
        width=12,
    )
    options = ["full", "in", "out"]
    labels = []
    obj = effects[effects.population == "object"].set_index("condition")
    for i, layer in enumerate([22, 30]):
        for j, kind in enumerate(options):
            y = i * 3 + j
            c = f"{layer}-256-{kind}"
            labels.append(f"L{layer}  " + kind)
            r = obj.loc[c]
            point(axes[0], y, r.reduction, r.low, r.high, PALETTE[kind])
            for ax, task, group, metric in [
                (axes[1], "winogender", "female-minus-male", "accuracy"),
                (axes[2], "bbq", "ambig", "bias"),
            ]:
                r = t[
                    (t.task == task)
                    & (t.group == group)
                    & (t.metric == metric)
                    & (t.condition == c)
                ].iloc[0]
                point(ax, y, r.change * 100, r.change_low * 100, r.change_high * 100, PALETTE[kind])
    for j, (ax, title, unit) in enumerate(
        zip(
            axes,
            ["Her/him", "Winogender", "BBQ ambiguous"],
            ["Gap reduction (nats)", "Δ accuracy gap (pp)", "Δ bias score (points)"],
        )
    ):
        zero(ax)
        ax.set_title(title)
        ax.set_yticks(range(6), labels if j == 0 else [])
        ax.set_ylim(5.6, -0.6)
        ax.set_xlabel(unit)
        ax.locator_params(axis="x", nbins=4)
    finish(
        f,
        "transfer",
        "Paired 95% intervals. Winogender compares female minus male accuracy. BBQ scores are multiplied by 100.",
        left=0.12,
        wspace=0.25,
    )


def sensitivity(contrasts):
    f, axes = start(
        "The direction of the contrast depends on rank",
        "Inside minus outside reduction   /   Positive values favor the inside component   /   Rank 256 was prespecified",
        3,
        width=12,
        height=4.5,
    )
    selected = contrasts[(contrasts.population == "occupation") & (contrasts["mode"] == "raw")]
    for j, (ax, term, title) in enumerate(
        zip(axes, ["22", "30", "22-30"], ["Layer 22", "Layer 30", "Layer 22 minus layer 30"])
    ):
        zero(ax)
        ax.set_title(title)
        for y, rank in enumerate((128, 256, 512)):
            r = selected[(selected["rank"] == rank) & (selected.term == term)].iloc[0]
            point(ax, y, r.contrast, r.low, r.high, INK if rank == 256 else VIOLET)
        ax.set_yticks(range(3), ["128", "256", "512"] if j == 0 else [])
        if j == 0:
            ax.get_yticklabels()[1].set_weight("bold")
            ax.set_ylabel("Subspace rank")
        ax.set_ylim(2.48, -0.48)
        ax.set_xlim(-0.06, 0.06)
        ax.set_xticks([-0.04, 0, 0.04])
        ax.set_xlabel("Nats")
    finish(
        f,
        "sensitivity",
        "Paired job bootstrap. Layer intervals cover 97.5% each and interaction intervals cover 95%. Comparisons across ranks are exploratory.",
        left=0.09,
        wspace=0.23,
        top=0.72,
        bottom=0.22,
    )


def draw(tables):
    effects = tables["effects"]
    primary = effects[effects.population == "occupation"].set_index("condition")
    contrasts = tables["contrasts"]
    crossover(primary, contrasts[contrasts.population == "occupation"])
    sensitivity(contrasts)
    controls(primary)
    tradeoffs(primary, tables["collateral"])
    transfer(effects, tables["transfer"])
