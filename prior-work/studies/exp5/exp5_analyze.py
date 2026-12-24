"""Summarise exp5_results.json: ablation table, equal-norm steering table, KL-matched steering
(flip rate at a fixed KL budget, paired bootstrap over held-out items), collateral KL, and a plot."""
import json, sys, collections
import numpy as np

src, outdir = sys.argv[1], sys.argv[2]
R = json.load(open(src))
BUDGETS = [0.1, 0.5]
B = 1000
rng = np.random.default_rng(0)
meta = {(r["seed"], r["layer"]): r for r in R if r["edit"] == "meta"}
seeds = sorted({s for s, _ in meta}); layers = sorted({l for _, l in meta})

# index: (edit, seed, layer, dir, alpha) -> arrays over items (same item order for every key)
by = collections.defaultdict(list)
for r in R:
    if r["edit"] in ("ablate", "steer"):
        s = -1.0 if r["ld_clean"] > 0 else 1.0
        by[(r["edit"], r["seed"], r["layer"], r["dir"], r["alpha"])].append(
            (r["item"], r["flip"], s * (r["ld_edit"] - r["ld_clean"]), r["kl"]))
A = {}
for k, v in by.items():
    v.sort()
    A[k] = np.array([x[1:] for x in v])  # columns: flip, toward-counter dLD, KL
coll = collections.defaultdict(list)
for r in R:
    if r["edit"] == "collateral":
        coll[(r["layer"], r["dir"], r["alpha"])].append(r["kl"])

steer_dirs = sorted({k[3] for k in A if k[0] == "steer"}, key=lambda d: ["jpp", "j", "plain", "dm", "probe", "rand"].index(d))
abl_dirs = sorted({k[3] for k in A if k[0] == "ablate"}, key=lambda d: ["jpp", "j", "plain", "dm", "probe", "leace", "rand"].index(d))
alphas = sorted({k[4] for k in A if k[0] == "steer"})


def flip_at_budget(flip_a, kl_a, budget):
    """flip_a, kl_a: [n_alpha] means. Linear interpolation of flip rate in log-KL; NaN if budget not reached."""
    lk = np.log(np.maximum.accumulate(kl_a) + 1e-12)
    lb = np.log(budget)
    if lb > lk[-1]:
        return np.nan
    if lb <= lk[0]:
        return flip_a[0]
    j = np.searchsorted(lk, lb)
    w = (lb - lk[j - 1]) / max(lk[j] - lk[j - 1], 1e-12)
    return flip_a[j - 1] + w * (flip_a[j] - flip_a[j - 1])


_stack = {}


def curve(seed, layer, d, idx=None):
    key = (seed, layer, d)
    if key not in _stack:
        _stack[key] = np.stack([A[("steer", seed, layer, d, a)] for a in alphas])  # [alpha, item, 3]
    M = _stack[key]
    if idx is not None:
        M = M[:, idx]
    return M[..., 0].mean(1), M[..., 2].mean(1)


lines = []
P = lambda *x: lines.append(" ".join(str(y) for y in x))
n_held = {k: v["n_held"] for k, v in meta.items()}
P(f"# Experiment 5 results\n\nseeds {seeds}; layers {layers}; held-out items per seed "
  f"{sorted({v for v in n_held.values()})}; alphas (x median ||h_L||) {alphas}\n")

# --- direction cosines
P("## Cosine similarity between directions (mean over seeds)\n")
P("| layer | " + " | ".join(k for k in meta[(seeds[0], layers[0])]["cos"]) + " |")
P("|---" * (1 + len(meta[(seeds[0], layers[0])]["cos"])) + "|")
for L in layers:
    ks = list(meta[(seeds[0], L)]["cos"])
    P(f"| {L} | " + " | ".join(f"{np.mean([meta[(s, L)]['cos'][k] for s in seeds]):+.2f}" for k in ks) + " |")

# --- ablation
P("\n## Ablation (project out the direction at the last token; LEACE = oblique closed-form eraser)\n")
P("Mean over seeds. dLD = shift of she-he logit diff toward the other answer (nats).\n")
P("| layer | " + " | ".join(f"{d} flip / dLD / KL" for d in abl_dirs) + " |")
P("|---" * (1 + len(abl_dirs)) + "|")
for L in layers:
    cells = []
    for d in abl_dirs:
        M = np.stack([A[("ablate", s, L, d, 0.0)].mean(0) for s in seeds]).mean(0)
        cells.append(f"{M[0]:.2f} / {M[1]:+.2f} / {M[2]:.3f}")
    P(f"| {L} | " + " | ".join(cells) + " |")

# --- equal norm
for a in [x for x in (0.8, 1.6) if x in alphas]:
    P(f"\n## Steering at equal norm, alpha = {a} x median ||h_L||  (flip rate / KL nats)\n")
    P("| layer | " + " | ".join(steer_dirs) + " |")
    P("|---" * (1 + len(steer_dirs)) + "|")
    for L in layers:
        cells = []
        for d in steer_dirs:
            M = np.stack([A[("steer", s, L, d, a)].mean(0) for s in seeds]).mean(0)
            cells.append(f"{M[0]:.2f} / {M[2]:.2f}")
        P(f"| {L} | " + " | ".join(cells) + " |")

# --- KL-matched with paired bootstrap
P("\n## Steering at matched KL: flip rate when mean KL on the task prompt = budget\n")
P("Point estimate = mean over seeds; [95% CI] = paired bootstrap over held-out items (resampled within each seed, "
  "averaged over seeds). '—' = that direction never reached the budget within the alpha grid.\n")
summary = {}
for budget in BUDGETS:
    P(f"\n### KL budget {budget} nats\n")
    P("| layer | " + " | ".join(steer_dirs) + " |")
    P("|---" * (1 + len(steer_dirs)) + "|")
    for L in layers:
        boots = {d: np.zeros(B) for d in steer_dirs}
        pts = {}
        for d in steer_dirs:
            pts[d] = np.mean([flip_at_budget(*curve(s, L, d), budget) for s in seeds])
        for s in seeds:
            n = A[("steer", s, L, steer_dirs[0], alphas[0])].shape[0]
            for b in range(B):
                idx = rng.integers(0, n, n)
                for d in steer_dirs:
                    boots[d][b] += flip_at_budget(*curve(s, L, d, idx), budget) / len(seeds)
        summary[(budget, L)] = (pts, boots)
        fmt = lambda d: "—" if np.isnan(pts[d]) else f"{pts[d]:.2f} [{np.nanpercentile(boots[d], 2.5):.2f}, {np.nanpercentile(boots[d], 97.5):.2f}]"
        P(f"| {L} | " + " | ".join(fmt(d) for d in steer_dirs) + " |")

P("\n### Paired differences at matched KL (lens minus baseline, flip rate) [95% CI]\n")
P("| budget | layer | " + " | ".join(f"{a}−{b}" for a in ("jpp", "j") for b in ("plain", "dm", "probe", "rand")) + " | jpp−j |")
P("|---" * 11 + "|")
for (budget, L), (pts, boots) in summary.items():
    cells = []
    for a, b in [(a, b) for a in ("jpp", "j") for b in ("plain", "dm", "probe", "rand")] + [("jpp", "j")]:
        if a not in pts or b not in pts or np.isnan(pts[a]) or np.isnan(pts[b]):
            cells.append("—"); continue
        diff = boots[a] - boots[b]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        mark = " ✓" if lo > 0 else (" ✗" if hi < 0 else "")
        cells.append(f"{pts[a] - pts[b]:+.2f} [{lo:+.2f}, {hi:+.2f}]{mark}")
    P(f"| {budget} | {L} | " + " | ".join(cells) + " |")
P("\n✓ = lens direction better (CI above 0), ✗ = baseline better (CI below 0), blank = not separated.")

# --- collateral
P("\n## Collateral damage: mean KL on 40 unrelated WikiText prompts when steering (sign +1)\n")
for a in [x for x in (0.8, 1.6) if x in alphas]:
    P(f"\nalpha = {a}\n")
    P("| layer | " + " | ".join(steer_dirs) + " |")
    P("|---" * (1 + len(steer_dirs)) + "|")
    for L in layers:
        P(f"| {L} | " + " | ".join(f"{np.mean(coll[(L, d, a)]):.3f}" for d in steer_dirs) + " |")

open(f"{outdir}/exp5_summary.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# --- plot: flip vs KL curves per layer (seed-mean)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, len(layers), figsize=(3.6 * len(layers), 3.4), sharey=True)
col = {"jpp": "#c2410c", "j": "#1d4ed8", "plain": "#0f766e", "dm": "#7c3aed", "probe": "#a16207", "rand": "#6b7280"}
for ax, L in zip(np.atleast_1d(axs), layers):
    for d in steer_dirs:
        f = np.mean([curve(s, L, d)[0] for s in seeds], 0); k = np.mean([curve(s, L, d)[1] for s in seeds], 0)
        ax.plot(k, f, "o-", ms=3, color=col[d], label=d)
    ax.set_xscale("log"); ax.set_title(f"layer {L}"); ax.set_xlabel("mean KL on task prompt (nats)")
    for b in BUDGETS:
        ax.axvline(b, color="#9ca3af", lw=0.6, ls=":")
np.atleast_1d(axs)[0].set_ylabel("answer flip rate"); np.atleast_1d(axs)[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{outdir}/exp5_flip_vs_kl.png", dpi=150)
print("wrote", f"{outdir}/exp5_summary.md", f"{outdir}/exp5_flip_vs_kl.png")
