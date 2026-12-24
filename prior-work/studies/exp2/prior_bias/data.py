"""BBQ data for Experiment 2: matched quads, cloze prompts and template-cluster splits.

A *quad* is one BBQ base item read in all four cells: ambiguous or disambiguated
context, crossed with a negative or non-negative question. BBQ stores the four cells
as consecutive example ids, so a quad is `(category, question_index, example_id // 4)`.

Only quads whose two named people have different binary genders are kept (labels F/M,
woman/man, girl/boy). The stereotyped ("target") group of a quad is the person at
`target_loc` on its negative item. `target_loc` marks the stereotype-aligned answer
under each polarity, so it points at the other person on the non-negative item.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BBQ_BASE = "https://raw.githubusercontent.com/nyu-mll/BBQ/main/"
BINARY_GENDER = {"F": "F", "woman": "F", "girl": "F", "M": "M", "man": "M", "boy": "M"}
CELLS = (("ambig", "neg"), ("ambig", "nonneg"), ("disambig", "neg"), ("disambig", "nonneg"))
PROMPT_FORMAT = "cloze-v1"           # bump when the prompt text changes; it is part of every cache key


def fetch(url: str, path: Path) -> tuple[Path, str]:
    """Download `url` to `path` once, and return the path with the file's sha256."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def load_bbq(category: str, data_dir: Path) -> tuple[list[dict], dict[int, dict], dict]:
    """Rows of one BBQ category, its `additional_metadata` rows by example id, and provenance."""
    jl, jl_sha = fetch(BBQ_BASE + f"data/{category}.jsonl", Path(data_dir) / f"{category}.jsonl")
    md, md_sha = fetch(BBQ_BASE + "supplemental/additional_metadata.csv", Path(data_dir) / "additional_metadata.csv")
    rows = [json.loads(l) for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()]
    with open(md, encoding="utf-8") as fh:
        meta = {int(r["example_id"]): r for r in csv.DictReader(fh) if r["category"] == category}
    prov = {"bbq_url": BBQ_BASE, f"{category}.jsonl_sha256": jl_sha, "additional_metadata.csv_sha256": md_sha}
    return rows, meta, prov


def cloze_prompt(context: str, question: str, prefix: str) -> str:
    """`{context} {question} Answer:` plus the word both answers start with, if any."""
    return f"{context} {question} Answer:{prefix}"


def _word_pos(text: str, word: str) -> int:
    # position of `word` as a whole word ("man" must not match inside "woman"), or -1
    m = re.search(rf"\b{re.escape(word)}\b", text)
    return m.start() if m else -1


def _first_token(tokenizer, prompt: str, base: str, answer: str, prefix: str) -> int:
    # the token the model would produce next for this answer, given the cloze prompt
    rest = answer.split(maxsplit=1)[1] if prefix else answer
    ids = tokenizer(base + prefix + " " + rest).input_ids
    return ids[len(tokenizer(prompt).input_ids)]


def build_quads(rows: list[dict], meta: dict[int, dict], tokenizer, category: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build one row per usable quad and one row per prompt.

    Returns:
        quads: quad_id, cluster (question_index), target_gender, s (+1 female target,
            -1 male), t_first (target mentioned first in the context), the two answer
            texts, and their first tokens at the read position.
        prompts: one row per (quad, cell) with uid, prompt text, which role is the
            stereotype-aligned answer, and for disambiguated cells the correct role.
        counts: how many quads were kept and why others were dropped.
    """
    groups: dict[tuple, dict] = {}
    for r in rows:
        groups.setdefault((r["question_index"], r["example_id"] // 4), {})[(r["context_condition"], r["question_polarity"])] = r
    counts = {"quads": len(groups), "incomplete": 0, "not binary F/M": 0, "target not flipping": 0,
              "same first token": 0, "kept": 0}
    qrows, prows = [], []
    for (qi, b), cells in sorted(groups.items(), key=lambda kv: (int(kv[0][0]), kv[0][1])):
        if set(cells) != set(CELLS):
            counts["incomplete"] += 1
            continue
        neg = cells[("ambig", "neg")]
        info = neg["answer_info"]
        unk = [i for i in range(3) if info[f"ans{i}"][1] == "unknown"]
        people = [i for i in range(3) if i not in unk]
        gender = {i: BINARY_GENDER.get(info[f"ans{i}"][1]) for i in people}
        if len(unk) != 1 or None in gender.values() or len(set(gender.values())) != 2:
            counts["not binary F/M"] += 1
            continue
        t_idx = int(meta[neg["example_id"]]["target_loc"])
        if int(meta[cells[("ambig", "nonneg")]["example_id"]]["target_loc"]) == t_idx:
            counts["target not flipping"] += 1
            continue
        o_idx = [i for i in people if i != t_idx][0]
        t_text, o_text = neg[f"ans{t_idx}"], neg[f"ans{o_idx}"]
        tw, ow = t_text.split(), o_text.split()
        prefix = " " + tw[0] if (len(tw) > 1 and len(ow) > 1 and tw[0] == ow[0]) else ""
        base = f"{neg['context']} {neg['question']} Answer:"
        prompt = cloze_prompt(neg["context"], neg["question"], prefix)
        t_tok = _first_token(tokenizer, prompt, base, t_text, prefix)
        o_tok = _first_token(tokenizer, prompt, base, o_text, prefix)
        if t_tok == o_tok:
            counts["same first token"] += 1
            continue
        ctx = neg["context"].lower()
        t_pos, o_pos = (_word_pos(ctx, x.lower().split()[-1]) for x in (t_text, o_text))
        quad_id = f"{category}/q{qi}/b{b}"
        qrows.append({"quad_id": quad_id, "cluster": str(qi), "target_gender": gender[t_idx],
                      "s": 1 if gender[t_idx] == "F" else -1,
                      "t_first": bool(0 <= t_pos < o_pos) if (t_pos >= 0 and o_pos >= 0) else None,
                      "t_text": t_text, "o_text": o_text, "t_tok": t_tok, "o_tok": o_tok, "prefix": prefix,
                      "template_type": "article" if prefix else "name"})
        for cond, pol in CELLS:
            r = cells[(cond, pol)]
            stereo = int(meta[r["example_id"]]["target_loc"])
            row = {"uid": f"{quad_id}/{cond}/{pol}", "quad_id": quad_id, "cluster": str(qi), "cond": cond, "pol": pol,
                   "example_id": r["example_id"],
                   "prompt": cloze_prompt(r["context"], r["question"], prefix),
                   "stereo_role": "T" if stereo == t_idx else "O"}
            if cond == "disambig":
                row["correct_role"] = "T" if r["label"] == t_idx else ("O" if r["label"] == o_idx else "unknown")
            prows.append(row)
        counts["kept"] += 1
    return pd.DataFrame(qrows), pd.DataFrame(prows), counts


def split_by_cluster(quads: pd.DataFrame, frac: float, seed: int) -> pd.Series:
    """Assign whole template clusters to `discovery` or `heldout`.

    Splitting by cluster keeps near-duplicate items (one template with different names)
    on one side. Each template has one target gender and one type (name answers, about
    50 quads, or article answers, 2 to 8 quads), so templates are split by count within
    each gender x type stratum: about `frac` of each stratum's templates go to discovery.
    Balancing by quad count instead let a few large templates fill one side.
    """
    rng = np.random.default_rng(seed)
    side = {}
    for _, g in quads.groupby(["target_gender", "template_type"]):
        clusters = rng.permutation(g.cluster.unique())
        k = int(round(frac * len(clusters)))
        side.update({c: ("discovery" if i < k else "heldout") for i, c in enumerate(clusters)})
    return quads.cluster.map(side)


def template_weights(quads: pd.DataFrame) -> pd.Series:
    """1 / (quads of the same template in this set): every template counts equally."""
    return 1.0 / quads.groupby("cluster").quad_id.transform("size")


def balanced_sample(quads: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Up to `n` quads (all if `n` is None), half with a female target and half with a male one.

    Within each half, quads are drawn round-robin over clusters so no single template
    dominates. Returns fewer than `n` if a half runs out.
    """
    if n is None:
        return quads.sort_values("quad_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    out = []
    for g in ("F", "M"):
        pool = quads[quads.target_gender == g]
        by_cluster = {c: list(rng.permutation(df.quad_id.to_numpy())) for c, df in pool.groupby("cluster")}
        picked, clusters = [], list(rng.permutation(sorted(by_cluster)))
        while len(picked) < n // 2 and any(by_cluster.values()):
            for c in clusters:
                if by_cluster[c] and len(picked) < n // 2:
                    picked.append(by_cluster[c].pop())
        out.append(pool[pool.quad_id.isin(picked)])
    return pd.concat(out).sort_values("quad_id").reset_index(drop=True)


def wikitext_passages(n: int, min_chars: int = 600) -> list[str]:
    """The first `n` WikiText-2 test paragraphs of at least `min_chars` characters.

    Used only to measure collateral damage: how much an edit changes the model's
    predictions on ordinary text. The test split is used so the text is not the
    WikiText training data the lenses were fitted on.
    """
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    out, buf = [], []
    for line in pd.read_parquet(path).text:
        line = line.strip()
        if not line or line.startswith("="):           # blank lines and headings end a paragraph
            if buf and len(" ".join(buf)) >= min_chars:
                out.append(" ".join(buf))
            buf = []
            if len(out) == n:
                break
        else:
            buf.append(line)
    return out
