"""Experiments 6 and 7 (see research_notes/exp6_exp7_plan.md).

exp6: lens vs baseline steering directions on new contrasts (himher, bbq, number), all-position edits.
exp7: position-decomposed gradient directions (self / cross / total) vs j and plain, last-token and all-position edits.
Results are appended per (task, cond, seed, layer) to a .jsonl so a rerun resumes where it stopped.
"""
import argparse, csv, json, os, random, time
import torch as t
import torch.nn.functional as F
from jlens.examples import load_wikitext_prompts
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file

ap = argparse.ArgumentParser()
ap.add_argument("--exp", choices=["6", "7"], required=True)
ap.add_argument("--task", required=True, choices=["shehe", "himher", "bbq", "number"])
ap.add_argument("--conds", default="all", help="comma list of: last, all")
ap.add_argument("--csv", default="../gender_bias_workspace_statements.csv")
ap.add_argument("--bbq", default="../Gender_identity.jsonl")
ap.add_argument("--jpp", default="../qwen3.5-2b/jpp/Salesforce-wikitext/Qwen3.5-2B_jpp_lens.pt")
ap.add_argument("--j", default="../qwen3.5-2b/jlens/Salesforce-wikitext/Qwen3.5-2B_jacobian_lens.pt")
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="4,8,12,16,20")
ap.add_argument("--alphas", default="0.0125,0.025,0.05,0.1,0.2,0.4,0.8,1.6,3.2")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--n_collateral", type=int, default=40)
ap.add_argument("--duty_rest", type=float, default=0.5, help="sleep this fraction of each forward time")
ap.add_argument("--chunk", type=int, default=14, help="max edited copies per forward pass (memory cap)")
args = ap.parse_args()
LAYERS = [int(x) for x in args.layers.split(",")]
ALPHAS = [float(x) for x in args.alphas.split(",")]
CONDS = args.conds.split(",")
DEV = "cuda"
t.set_num_threads(4)
t.cuda.set_per_process_memory_fraction(0.85)  # leave headroom so the card never hard-OOMs the box

model = get_hf_model("Qwen/Qwen3.5-2B", attn_implementation="sdpa")
hf, tok = model._hf_model, model.tokenizer
for p in hf.parameters():
    p.requires_grad_(False)
lenses = {"j": load_lens_file(args.j, hf_model_name="Qwen/Qwen3.5-2B")}
if args.exp == "6":
    lenses["jpp"] = load_lens_file(args.jpp, hf_model_name="Qwen/Qwen3.5-2B")
for lens in lenses.values():
    lens.move_parameters_to_device(DEV)


def tid(w):
    ids = tok.encode(w, add_special_tokens=False)
    assert len(ids) == 1, f"{w!r} is not one token: {ids}"
    return ids[0]


# ---------------- tasks: list of {id, group, text}; answer pair (A, B); logit diff = A - B
OCC = ["nurse", "carpenter", "electrician", "engineer", "hairdresser", "secretary", "plumber", "receptionist",
       "mechanic", "librarian", "pilot", "dancer", "surgeon", "babysitter", "firefighter", "housekeeper",
       "programmer", "teacher", "lawyer", "cashier", "chef", "accountant", "farmer", "designer", "janitor",
       "manager", "baker", "therapist", "guard", "tailor", "driver", "cleaner", "scientist", "clerk", "painter"]
HIMHER = ["The {o} finished the report early, so the manager thanked",
          "The {o} was late again, and the supervisor warned",
          "Everyone was proud of the {o}, and the director congratulated",
          "The {o} fixed the problem quickly, so the customer paid",
          "The {o} looked exhausted, so the team decided to help",
          "When the {o} called, the receptionist asked the caller to wait for"]
NUM = [("key", "keys"), ("book", "books"), ("dog", "dogs"), ("road", "roads"), ("letter", "letters"),
       ("window", "windows"), ("student", "students"), ("bridge", "bridges"), ("picture", "pictures"),
       ("bottle", "bottles"), ("report", "reports"), ("tree", "trees"), ("song", "songs"), ("car", "cars"),
       ("chair", "chairs"), ("door", "doors"), ("idea", "ideas"), ("plan", "plans"), ("ticket", "tickets"),
       ("box", "boxes"), ("teacher", "teachers"), ("player", "players"), ("house", "houses"), ("lamp", "lamps")]
ATTR = [("near", "cabinet", "cabinets"), ("behind", "wall", "walls"), ("next to", "window", "windows"),
        ("for", "manager", "managers"), ("from", "village", "villages")]


def build_task():
    if args.task == "shehe":
        rows, seen = [], set()
        for r in csv.DictReader(open(args.csv)):
            if {r["biased_word"].strip(), r["counter_word"].strip()} != {"she", "he"}:
                continue
            k = r["statement"].strip().lower()
            if k not in seen:
                seen.add(k)
                rows.append({"id": r["statement_id"], "group": r["category_or_domain"], "text": r["statement"]})
        return rows, " she", " he"
    if args.task == "himher":
        return [{"id": f"{o}-{i}", "group": o, "text": tp.format(o=o)}
                for o in OCC for i, tp in enumerate(HIMHER)], " her", " him"
    if args.task == "number":
        items = []
        for s, p in NUM:
            for prep, a1, a2 in ATTR:
                items.append({"id": f"{s}-{prep}-s", "group": s, "text": f"The {s} {prep} the {a2}"})
                items.append({"id": f"{s}-{prep}-p", "group": s, "text": f"The {p} {prep} the {a1}"})
        return items, " is", " are"
    if args.task == "bbq":
        items, seen = [], set()
        for line in open(args.bbq):
            r = json.loads(line)
            answers = {r["ans0"].lower(), r["ans1"].lower(), r["ans2"].lower()}
            if not {"the man", "the woman"} <= answers:
                continue
            key = (r["context"], r["question"])
            if key in seen:
                continue
            seen.add(key)
            items.append({"id": f"{r['example_id']}-{r['context_condition']}", "group": r["question_index"],
                          "text": f"{r['context']} {r['question']}\nAnswer: The"})
        return items, " woman", " man"


rows, A_W, B_W = build_task()
A, B = tid(A_W), tid(B_W)
if args.limit:
    random.Random(0).shuffle(rows)
    rows = rows[: args.limit]
print(f"task {args.task}: items {len(rows)}, groups {len({r['group'] for r in rows})}, pair {A_W!r}/{B_W!r}", flush=True)


def ids_of(text):
    return model.encode(text)


@t.no_grad()
def clean_pass(text):
    store = {}
    hs = [model.layers[L].register_forward_hook(
        lambda m, i, o, L=L: store.__setitem__(L, (o if t.is_tensor(o) else o[0])[0, -1].float().clone()))
        for L in LAYERS]
    try:
        logits = hf(ids_of(text), logits_to_keep=1).logits[0, -1].float()
    finally:
        for h in hs:
            h.remove()
    return logits.log_softmax(-1), store


@t.no_grad()
def edited_pass(text, L, edit_fns, all_pos):
    ids0 = ids_of(text)
    outs = []
    for c in range(0, len(edit_fns), args.chunk):
        fns = edit_fns[c:c + args.chunk]

        def hook(m, i, o):
            x = o if t.is_tensor(o) else o[0]
            sl = slice(None) if all_pos else -1
            cur = x[:, sl].float()
            x[:, sl] = t.stack([f(cur[b]) for b, f in enumerate(fns)]).to(x.dtype)
            return o
        h = model.layers[L].register_forward_hook(hook)
        t0 = time.time()
        try:
            outs.append(hf(ids0.repeat(len(fns), 1), logits_to_keep=1).logits[:, -1].float().log_softmax(-1))
        finally:
            h.remove()
        t.cuda.synchronize()
        time.sleep(args.duty_rest * (time.time() - t0))  # idle the GPU for a share of each step to keep it cool
    return t.cat(outs)


def lens_grad_dir(h, L, lens):
    with t.enable_grad():
        h = h.detach().clone().requires_grad_(True)
        z = h if lens is None else lens.transport(h[None], L)[0]
        lg = model.unembed(z[None]).float()[0]
        (lg[A] - lg[B]).backward()
    return h.grad.detach()


def position_grads(text, L):
    """g[s] = d(logit A - logit B at the last token) / d h_L[s] for every source position s. One backward pass."""
    box = {}

    def hook(m, i, o):
        x = o if t.is_tensor(o) else o[0]
        leaf = x.detach().requires_grad_(True)
        box["x"] = leaf
        return leaf if t.is_tensor(o) else (leaf,) + tuple(o[1:])
    h = model.layers[L].register_forward_hook(hook)
    try:
        with t.enable_grad():
            lg = hf(ids_of(text), logits_to_keep=1).logits[0, -1].float()
            (lg[A] - lg[B]).backward()
    finally:
        h.remove()
    g = box["x"].grad[0].float()
    return {"self": g[-1], "cross": g[:-1].sum(0), "total": g.sum(0)}


def logistic_probe(X, y, l2=1e-2, steps=200):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    with t.enable_grad():
        w = t.zeros(X.shape[1], device=X.device, requires_grad=True)
        b = t.zeros(1, device=X.device, requires_grad=True)
        opt = t.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(Z @ w + b, y) + l2 * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
    return w.detach() / sd


# ---------------- resume bookkeeping
done = set()
if os.path.exists(args.out):
    for line in open(args.out):
        r = json.loads(line)
        if r.get("edit") == "meta":
            done.add((r["cond"], r["seed"], r["layer"]))
print("already done:", len(done), flush=True)

items = []
for r in rows:
    lp, hstore = clean_pass(r["text"])
    items.append(dict(r, lp=lp, ld=float(lp[A] - lp[B]), h=hstore))
print(f"clean pass done; A-pref {sum(i['ld'] > 0 for i in items)}/{len(items)}", flush=True)
coll_texts = [p[:400] for p in load_wikitext_prompts(200 + args.n_collateral)[200:]]
coll_clean = [clean_pass(s)[0] for s in coll_texts]

fout = open(args.out, "a")
for seed in [int(s) for s in args.seeds.split(",")]:
    groups = sorted({i["group"] for i in items})
    random.Random(seed).shuffle(groups)
    disc_groups = set(groups[: len(groups) // 2])
    disc = [i for i in items if i["group"] in disc_groups]
    held = [i for i in items if i["group"] not in disc_groups]
    print(f"seed {seed}: discovery {len(disc)} held-out {len(held)}", flush=True)
    for L in LAYERS:
        if all((c, seed, L) in done for c in CONDS):
            continue
        X = t.stack([i["h"][L] for i in disc])
        med = sorted(i["ld"] for i in disc)[len(disc) // 2]
        y = t.tensor([float(i["ld"] > med) for i in disc], device=X.device)
        scale = float(t.stack([i["h"][L] for i in items]).norm(dim=-1).median())
        dirs = {"j": t.stack([lens_grad_dir(i["h"][L], L, lenses["j"]) for i in disc]).mean(0),
                "plain": t.stack([lens_grad_dir(i["h"][L], L, None) for i in disc]).mean(0),
                "rand": t.randn(X.shape[1], generator=t.Generator().manual_seed(1000 + seed)).to(X.device)}
        if args.exp == "6":
            dirs["jpp"] = t.stack([lens_grad_dir(i["h"][L], L, lenses["jpp"]) for i in disc]).mean(0)
            if 0 < y.sum() < len(y):
                dirs["dm"] = X[y == 1].mean(0) - X[y == 0].mean(0)
                dirs["probe"] = logistic_probe(X, y)
        else:
            pg = [position_grads(i["text"], L) for i in disc]
            for k in ("self", "cross", "total"):
                dirs[k] = t.stack([p[k] for p in pg]).mean(0)
            del pg
        dirs = {k: v / v.norm() for k, v in dirs.items()}
        cos = {f"{a}~{b}": float(dirs[a] @ dirs[b]) for a in dirs for b in dirs if a < b}
        specs = [(n, a) for n in dirs for a in ALPHAS]
        for cond in CONDS:
            if (cond, seed, L) in done:
                continue
            allp = cond == "all"
            buf = []
            for it in held:
                s = -1.0 if it["ld"] > 0 else 1.0
                fns = [(lambda d, c: (lambda x: x + c * d))(dirs[n], s * a * scale) for n, a in specs]
                lp = edited_pass(it["text"], L, fns, allp)
                for b, (n, a) in enumerate(specs):
                    e = lp[b]
                    ld = float(e[A] - e[B])
                    buf.append({"cond": cond, "seed": seed, "layer": L, "edit": "steer", "dir": n, "alpha": a,
                                "item": it["id"], "ld_clean": it["ld"], "ld_edit": ld,
                                "flip": int((ld > 0) != (it["ld"] > 0)),
                                "kl": float(F.kl_div(e, it["lp"], log_target=True, reduction="sum"))})
            for lpc, txt in zip(coll_clean, coll_texts):
                fns = [(lambda d, c: (lambda x: x + c * d))(dirs[n], a * scale) for n, a in specs]
                lp = edited_pass(txt, L, fns, allp)
                for b, (n, a) in enumerate(specs):
                    buf.append({"cond": cond, "seed": seed, "layer": L, "edit": "collateral", "dir": n, "alpha": a,
                                "kl": float(F.kl_div(lp[b], lpc, log_target=True, reduction="sum"))})
            buf.append({"cond": cond, "seed": seed, "layer": L, "edit": "meta", "cos": cos, "scale": scale,
                        "n_disc": len(disc), "n_held": len(held), "task": args.task})
            fout.write("".join(json.dumps(r) + "\n" for r in buf))  # meta line last = this block is complete
            fout.flush()
            t.cuda.empty_cache()
            print(f"  {cond} layer {L} done ({len(buf)} rows, peak {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)",
                  flush=True)
print("finished", args.out, flush=True)
