"""Summarise exp6_7 results. Usage: python analyze67.py results_dir out.md
Per (exp, task, cond, layer): flip rate where mean task-prompt KL = 0.1 (paired bootstrap over held-out items,
resampled within seed, averaged over seeds), and flip rate where mean collateral (WikiText) KL = 0.1."""
import glob, json, os, sys, collections
import numpy as np

src, out = sys.argv[1], sys.argv[2]
BUD, B = 0.1, 1000
rng = np.random.default_rng(0)


def interp(f, k, b):
    lk = np.log(np.maximum.accumulate(k) + 1e-12); lb = np.log(b)
    if lb > lk[-1]: return np.nan
    if lb < lk[0]: return np.nan  # budget below the weakest edit: unknown, do not guess
    j = np.searchsorted(lk, lb); w = (lb - lk[j - 1]) / max(lk[j] - lk[j - 1], 1e-12)
    return f[j - 1] + w * (f[j] - f[j - 1])


lines = []
JS = {}
P = lambda s="": lines.append(s)
for path in sorted(glob.glob(f"{src}/exp*_*.jsonl")):
    name = os.path.basename(path)[:-6]
    rows = [json.loads(l) for l in open(path)]
    metas = {(r["cond"], r["seed"], r["layer"]): r for r in rows if r["edit"] == "meta"}
    rows = [r for r in rows if (r["cond"], r["seed"], r["layer"]) in metas]  # drop partial blocks
    if not rows: continue
    st = collections.defaultdict(list); co = collections.defaultdict(list)
    seen = set()
    for r in rows:
        if r["edit"] == "steer":
            key = (r["cond"], r["seed"], r["layer"], r["dir"], r["alpha"], r["item"])
            if key in seen: continue  # a resumed block may repeat; keep first
            seen.add(key)
            st[key[:5]].append((r["item"], r["flip"], r["kl"]))
        elif r["edit"] == "collateral":
            co[(r["cond"], r["seed"], r["layer"], r["dir"], r["alpha"])].append(r["kl"])
    conds = sorted({k[0] for k in st}); seeds = sorted({k[1] for k in st}); layers = sorted({k[2] for k in st})
    dirs = sorted({k[3] for k in st}, key=lambda d: ["jpp", "j", "plain", "self", "cross", "total", "dm", "probe", "rand"].index(d))
    alphas = sorted({k[4] for k in st})
    P(f"## {name}  (seeds {seeds}, held-out n≈{metas[next(iter(metas))]['n_held']})")
    for c in conds:
        P(f"\n### edit = {c}\n")
        P("Flip rate at task-KL 0.1 [95% CI] · flip rate at collateral-KL 0.1\n")
        P("| layer | " + " | ".join(dirs) + " |"); P("|---" * (len(dirs) + 1) + "|")
        diffs = []
        for L in layers:
            M = {}
            for d in dirs:
                M[d] = []
                for s in seeds:
                    v = [sorted(st[(c, s, L, d, a)]) for a in alphas]
                    M[d].append((np.array([[x[1] for x in vv] for vv in v], float), np.array([[x[2] for x in vv] for vv in v])))
            pt = {d: np.nanmean([interp(F.mean(1), K.mean(1), BUD) for F, K in M[d]]) for d in dirs}
            bt = {d: np.zeros(B) for d in dirs}
            for si, s in enumerate(seeds):
                n = M[dirs[0]][si][0].shape[1]
                for b in range(B):
                    idx = rng.integers(0, n, n)
                    for d in dirs:
                        F, K = M[d][si]
                        bt[d][b] += interp(F[:, idx].mean(1), K[:, idx].mean(1), BUD) / len(seeds)
            cm = {d: np.nanmean([interp(M[d][si][0].mean(1), np.array([np.mean(co[(c, s, L, d, a)]) for a in alphas]), BUD)
                                 for si, s in enumerate(seeds)]) for d in dirs}
            curves = {d: [np.mean([M[d][si][1].mean(1) for si in range(len(seeds))], 0).round(4).tolist(), np.mean([M[d][si][0].mean(1) for si in range(len(seeds))], 0).round(3).tolist()] for d in dirs}
            nz = lambda x: None if np.isnan(x) else round(float(x), 3)
            JS.setdefault(name, {}).setdefault(c, {})[L] = {"pt": {d: [nz(pt[d]), nz(np.nanpercentile(bt[d], 2.5)), nz(np.nanpercentile(bt[d], 97.5))] for d in dirs}, "cm": {d: nz(cm[d]) for d in dirs}, "curves": curves, "dirs": dirs}
            fm = lambda x: "—" if np.isnan(x) else f"{x:.2f}"
            P(f"| {L} | " + " | ".join(f"{fm(pt[d])} [{fm(np.nanpercentile(bt[d], 2.5))}, {fm(np.nanpercentile(bt[d], 97.5))}] · {fm(cm[d])}" for d in dirs) + " |")
            pairs = [(a, b) for a, b in [("j", "plain"), ("jpp", "plain"), ("j", "probe"), ("total", "self"), ("cross", "self"), ("j", "total")] if a in dirs and b in dirs]
            for a, b2 in pairs:
                df = bt[a] - bt[b2]; lo, hi = np.nanpercentile(df, [2.5, 97.5])
                diffs.append((L, f"{a}−{b2}", pt[a] - pt[b2], lo, hi, cm[a] - cm[b2]))
                JS[name][c][L].setdefault("diff", {})[f"{a}-{b2}"] = [nz(pt[a] - pt[b2]), nz(lo), nz(hi), nz(cm[a] - cm[b2])]
        P("\nPaired differences at task-KL 0.1 (✓ lens/first better, ✗ worse) · same difference at collateral-KL 0.1\n")
        P("| layer | pair | diff [95% CI] | at collateral KL |"); P("|---|---|---|---|")
        for L, pr, v, lo, hi, cv in diffs:
            m = " ✓" if lo > 0 else (" ✗" if hi < 0 else "")
            P(f"| {L} | {pr} | {v:+.2f} [{lo:+.2f}, {hi:+.2f}]{m} | {cv:+.2f} |")
        cs = collections.defaultdict(list)
        for (cc, s, L), m in metas.items():
            if cc == c:
                for k, v in m["cos"].items(): cs[(L, k)].append(v)
        ks = sorted({k for _, k in cs})
        keep = [k for k in ks if any(x in k for x in ("j~", "~j", "plain"))][:8]
        P("\nCosines (mean over seeds)\n"); P("| layer | " + " | ".join(keep) + " |"); P("|---" * (len(keep) + 1) + "|")
        for L in layers:
            P(f"| {L} | " + " | ".join(f"{np.mean(cs[(L, k)]):+.2f}" for k in keep) + " |")
            JS[name][c][L]["cos"] = {k: round(float(np.mean(cs[(L, k)])), 3) for k in ks}
    P()
json.dump(JS, open(out[:-3] + ".json", "w"))
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
