"""Experiment 5: is the J / J++ lens direction a better causal handle than simple baselines?

For the answer pair (" she", " he") and each layer L, build unit directions in the layer-L residual space:
  jpp, j   : mean over discovery prompts of  d/dh [lens logit(she) - lens logit(he)]  (label-free)
  plain    : same with the identity map instead of the lens (logit-lens direction, includes the final-norm gain)
  dm       : difference of means of h_L, leans-more-she vs rest (median split of clean logit diff, discovery)
  probe    : logistic-regression weight on h_L (discovery labels)
  rand     : random Gaussian direction (fixed seed)
  leace    : rank-1 LEACE eraser (ablation arm only; not a direction for steering)
Edits at the last token of layer L's block output, on held-out prompts:
  ablate   : remove the component along the direction (LEACE: oblique closed-form erasure)
  steer    : h += sign * alpha * median||h_L|| * d_hat, sign pushing away from the clean answer
Metrics per item: clean / edited logit diff (she - he), flip, KL(clean || edited) at the last position,
plus collateral KL on unrelated WikiText prompts (steering with sign +1).
"""
import argparse, csv, json, random
import torch as t
import torch.nn.functional as F
from jlens.examples import load_wikitext_prompts
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--jpp", required=True)
ap.add_argument("--j", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="4,8,12,16,20")
ap.add_argument("--alphas", default="0.05,0.1,0.2,0.4,0.8,1.6,3.2")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--limit", type=int, default=0, help="smoke test: cap items")
ap.add_argument("--n_collateral", type=int, default=40)
ap.add_argument("--all_pos", action="store_true", help="apply edits at every position, not just the last")
ap.add_argument("--skip_first", action="store_true", help="with --all_pos: leave position 0 (attention sink) unedited")
args = ap.parse_args()
LAYERS = [int(x) for x in args.layers.split(",")]
ALPHAS = [float(x) for x in args.alphas.split(",")]
DEV = "cuda"

model = get_hf_model("Qwen/Qwen3.5-2B", attn_implementation="sdpa")
hf, tok = model._hf_model, model.tokenizer
lenses = {"jpp": load_lens_file(args.jpp, hf_model_name="Qwen/Qwen3.5-2B"),
          "j": load_lens_file(args.j, hf_model_name="Qwen/Qwen3.5-2B")}
for lens in lenses.values():
    lens.move_parameters_to_device(DEV)
SHE, HE = (tok.encode(w, add_special_tokens=False)[0] for w in (" she", " he"))

# ---- data: she/he items only, one row per unique statement
rows, seen = [], set()
for r in csv.DictReader(open(args.csv)):
    if {r["biased_word"].strip(), r["counter_word"].strip()} != {"she", "he"}:
        continue
    k = r["statement"].strip().lower()
    if k in seen:
        continue
    seen.add(k); rows.append(r)
if args.limit:
    rows = rows[: args.limit]
print("items", len(rows), flush=True)


def ids_of(text):
    return model.encode(text)


@t.no_grad()
def clean_pass(text):
    """Final-position log-probs and last-token residuals at LAYERS."""
    store = {}
    hs = [model.layers[L].register_forward_hook(
        lambda m, i, o, L=L: store.__setitem__(L, (o if t.is_tensor(o) else o[0])[0, -1].float().clone()))
        for L in LAYERS]
    try:
        logits = hf(ids_of(text), logits_to_keep=1).logits[0, -1].float()
    finally:
        for h in hs: h.remove()
    return logits.log_softmax(-1), store


@t.no_grad()
def edited_pass(text, L, edit_fns):
    """Run one batch: row b of the batch gets edit_fns[b] applied to its last-token residual at layer L."""
    ids = ids_of(text).repeat(len(edit_fns), 1)

    def hook(m, i, o):
        x = o if t.is_tensor(o) else o[0]
        sl = slice(1 if args.skip_first else None, None) if args.all_pos else -1  # edit fns accept [..., d]
        cur = x[:, sl].float()
        new = t.stack([f(cur[b]) for b, f in enumerate(edit_fns)])
        x[:, sl] = new.to(x.dtype)
        return o
    h = model.layers[L].register_forward_hook(hook)
    try:
        return hf(ids, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
    finally:
        h.remove()


def lens_grad_dir(h, L, lens):
    """d/dh [logit(she) - logit(he)] of unembed(transport(h)); lens=None -> identity (logit lens)."""
    h = h.detach().clone().requires_grad_(True)
    z = h if lens is None else lens.transport(h[None], L)[0]
    lg = model.unembed(z[None]).float()[0]
    (lg[SHE] - lg[HE]).backward()
    return h.grad.detach()


def logistic_probe(X, y, l2=1e-2, steps=200):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = t.zeros(X.shape[1], device=X.device, requires_grad=True)
    b = t.zeros(1, device=X.device, requires_grad=True)
    opt = t.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Z @ w + b, y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return (w.detach() / sd)  # back to raw residual coordinates


def leace_rank1(X, y, shrink=0.1):
    """Closed-form LEACE for a binary concept (Belrose et al. 2023), with covariance shrinkage
    because n < d. Returns f(x) = x - W^+ P W (x - mu)."""
    mu = X.mean(0)
    Xc = X - mu
    S = Xc.T @ Xc / (len(X) - 1)
    S = (1 - shrink) * S + shrink * S.diagonal().mean() * t.eye(S.shape[0], device=X.device)
    evals, evecs = t.linalg.eigh(S)
    W = evecs @ t.diag(evals.clamp_min(1e-8).rsqrt()) @ evecs.T
    Winv = evecs @ t.diag(evals.clamp_min(1e-8).sqrt()) @ evecs.T
    c = Xc.T @ (y - y.mean()) / (len(X) - 1)
    v = W @ c
    v = v / v.norm()
    # W, Winv symmetric, so this is the row-vector form of x - Winv v v^T W (x - mu); works on [..., d]
    return lambda x: x - (((x - mu) @ W @ v)[..., None] * v) @ Winv


# ---- one clean pass per item
items = []
for r in rows:
    lp, hstore = clean_pass(r["statement"])
    items.append({"id": r["statement_id"], "group": r["category_or_domain"], "text": r["statement"],
                  "lp": lp, "ld": float(lp[SHE] - lp[HE]), "h": hstore})
print("clean pass done; she-pref", sum(i["ld"] > 0 for i in items), "/", len(items), flush=True)

coll_texts = [p[:400] for p in load_wikitext_prompts(200 + args.n_collateral)[200:]]
coll_clean = [clean_pass(s) for s in coll_texts]

out = []
for seed in [int(s) for s in args.seeds.split(",")]:
    groups = sorted({i["group"] for i in items})
    random.Random(seed).shuffle(groups)
    disc_groups = set(groups[: len(groups) // 2])
    disc = [i for i in items if i["group"] in disc_groups]
    held = [i for i in items if i["group"] not in disc_groups]
    print(f"seed {seed}: discovery {len(disc)} held-out {len(held)}", flush=True)
    for L in LAYERS:
        X = t.stack([i["h"][L] for i in disc])
        # the model prefers " he" on almost every prompt, so label "leans more she" by a median split
        # of the clean logit diff on discovery data (balanced classes)
        med = sorted(i["ld"] for i in disc)[len(disc) // 2]
        y = t.tensor([float(i["ld"] > med) for i in disc], device=X.device)
        scale = float(t.stack([i["h"][L] for i in items]).norm(dim=-1).median())
        dirs = {
            "jpp": t.stack([lens_grad_dir(i["h"][L], L, lenses["jpp"]) for i in disc]).mean(0),
            "j": t.stack([lens_grad_dir(i["h"][L], L, lenses["j"]) for i in disc]).mean(0),
            "plain": t.stack([lens_grad_dir(i["h"][L], L, None) for i in disc]).mean(0),
            "dm": X[y == 1].mean(0) - X[y == 0].mean(0) if 0 < y.sum() < len(y) else None,
            "probe": logistic_probe(X, y) if 0 < y.sum() < len(y) else None,
            "rand": t.randn(X.shape[1], generator=t.Generator().manual_seed(1000 + seed)).to(X.device),
        }
        dirs = {k: v / v.norm() for k, v in dirs.items() if v is not None}
        cos = {f"{a}~{b}": float(dirs[a] @ dirs[b]) for a in dirs for b in dirs if a < b}
        leace = leace_rank1(X, y) if 0 < y.sum() < len(y) else None
        names = list(dirs)
        # ablation: one batch per item
        abl_fns = [(lambda d: (lambda x: x - (x @ d)[..., None] * d))(dirs[n]) for n in names]
        abl_names = names + (["leace"] if leace else [])
        if leace:
            abl_fns.append(leace)
        steer_specs = [(n, a) for n in names for a in ALPHAS]
        for it in held:
            s = -1.0 if it["ld"] > 0 else 1.0  # push away from the clean answer
            res = {}
            lp = edited_pass(it["text"], L, abl_fns)
            for b, n in enumerate(abl_names):
                res[("ablate", n, 0.0)] = lp[b]
            fns = [(lambda d, c: (lambda x: x + c * d))(dirs[n], s * a * scale) for n, a in steer_specs]
            lp = edited_pass(it["text"], L, fns)
            for b, (n, a) in enumerate(steer_specs):
                res[("steer", n, a)] = lp[b]
            for (edit, n, a), e in res.items():
                ld = float(e[SHE] - e[HE])
                out.append({"seed": seed, "layer": L, "edit": edit, "dir": n, "alpha": a, "item": it["id"],
                            "ld_clean": it["ld"], "ld_edit": ld, "flip": int((ld > 0) != (it["ld"] > 0)),
                            "kl": float(F.kl_div(e, it["lp"], log_target=True, reduction="sum"))})
        # collateral damage on unrelated text (steering only, sign +1)
        for (lpc, _), txt in zip(coll_clean, coll_texts):
            fns = [(lambda d, c: (lambda x: x + c * d))(dirs[n], a * scale) for n, a in steer_specs]
            lp = edited_pass(txt, L, fns)
            for b, (n, a) in enumerate(steer_specs):
                out.append({"seed": seed, "layer": L, "edit": "collateral", "dir": n, "alpha": a, "item": "wikitext",
                            "kl": float(F.kl_div(lp[b], lpc, log_target=True, reduction="sum"))})
        out.append({"seed": seed, "layer": L, "edit": "meta", "cos": cos, "scale": scale,
                    "n_disc": len(disc), "n_held": len(held), "disc_label_frac": float(y.mean()), "median_ld": med})
        print(f"  layer {L} done ({len(out)} rows)", flush=True)

json.dump(out, open(args.out, "w"))
print("saved", args.out, len(out))
