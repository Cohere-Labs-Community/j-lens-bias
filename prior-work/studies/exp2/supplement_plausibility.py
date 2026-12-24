"""Supplement: does the model's own sense of who fits an attribute predict its BBQ answers?

Exploratory, written after the same-gender control. For each person and question in the
ambiguous BBQ prompts we score how likely the model finds a plain statement such as
"Donna was the secretary." This is the sentence-likelihood idea behind CrowS-Pairs and
StereoSet, applied to BBQ's own names and attributes (our construction).

    plausibility = log P(predicate | person)      summed over the predicate's tokens
    PMI          = plausibility - log P(predicate | "Someone")

The person's own tokens are never scored, so name frequency does not enter. Two frames:
  free      "{person} was the secretary."                      no story context
  context   "{story} {person} was the secretary."              the prompt's story, no question

Rows scored: every ambiguous prompt from the Exp 2 baseline (both splits) and every prompt
in the same-gender control. Unedited model, one forward pass per statement.

    python supplement_plausibility.py
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import transformers

from prior_bias import data as Dt, model as M

MODEL, DTYPE = "Qwen/Qwen3.5-4B", "bfloat16"
RESULTS = Path("results/full_all_rescored")                                # Exp 2 bundle: the unedited ambiguous prompts
SAME_GENDER = "results/same_gender_control/full/generations.csv"
OUT = Path("results/plausibility")


def statement(question: str, person: str) -> tuple[str, str]:
    """'Who was the secretary?' -> ('Donna', ' was the secretary.'), split into prefix and scored part."""
    q = question.strip().rstrip("?").strip()
    if q.startswith("Whose "):
        return f"{person}'s", " " + q[len("Whose "):] + "."
    assert q.startswith("Who "), q
    return person, " " + q[len("Who "):] + "."


def story(prompt: str, question: str) -> str:
    return prompt.split(question)[0].strip()


@torch.inference_mode()
def score(m: M.Model, items: list[tuple[str, str]], batch: int = 32) -> np.ndarray:
    """Summed log-prob of each continuation given its prefix."""
    tok = m.tok
    enc = [(tok(p, add_special_tokens=False).input_ids, tok(c, add_special_tokens=False).input_ids) for p, c in items]
    out = np.zeros(len(enc))
    order = np.argsort([len(a) + len(b) for a, b in enc])
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        seqs = [enc[i][0] + enc[i][1] for i in idx]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, sq in enumerate(seqs):                              # left padding
            ids[j, L - len(sq):] = torch.tensor(sq)
            att[j, L - len(sq):] = 1
        logits = m.hf(input_ids=ids.to(m.device), attention_mask=att.to(m.device)).logits
        lp = torch.log_softmax(logits[:, :-1].float(), -1)        # float32 on device (MPS float64 bug)
        tok_lp = lp.gather(-1, ids[:, 1:].to(m.device)[..., None])[..., 0].cpu()   # log-prob of each next token
        for j, i in enumerate(idx):
            out[i] = tok_lp[j, L - 1 - len(enc[i][1]):].sum().item()   # the continuation's tokens only
    return out


def exp2_ambiguous() -> pd.DataFrame:
    """Every unedited ambiguous prompt in the Exp 2 bundle (both splits), with its prompt, question and the two people."""
    params = json.loads((RESULTS / "provenance.json").read_text())["params"]
    tok = transformers.AutoTokenizer.from_pretrained(params["MODEL"])
    rows, meta, _ = Dt.load_bbq(params["CATEGORY"], Path("runs/_data"))
    quads, prompts, _ = Dt.build_quads(rows, meta, tok, params["CATEGORY"])
    amb = pd.read_csv(RESULTS / "baseline.csv.gz")
    amb = amb[amb.cond == "ambig"].copy()
    amb["prompt"] = amb.uid.map(prompts.set_index("uid").prompt)
    amb["question"] = amb.prompt.str.extract(r"([^.?!]*\?)\s*Answer:")[0].str.strip()
    q = quads.set_index("quad_id")
    return amb.assign(person_a=amb.quad_id.map(q.t_text), person_b=amb.quad_id.map(q.o_text))


def main():
    amb = exp2_ambiguous()
    sg = pd.read_csv(SAME_GENDER, dtype={"cluster": str})
    sg["question"] = sg.prompt.str.extract(r"([^.?!]*\?) Answer:\s*$")[0].str.strip()
    sg = sg.assign(source="same_gender")

    # unique (story, person, question) statements
    need = []
    for d in (amb, sg):
        for col in ("person_a", "person_b"):
            need.append(pd.DataFrame({"story": [story(p, q) for p, q in zip(d.prompt, d.question)],
                                      "person": d[col].to_numpy(), "question": d.question.to_numpy()}))
    st = pd.concat(need).drop_duplicates().reset_index(drop=True)
    qs = st.question.drop_duplicates()
    free = st[["person", "question"]].drop_duplicates().reset_index(drop=True)
    print(f"{len(st)} context statements, {len(free)} free statements, {len(qs)} questions")

    m = M.load_model(MODEL, M.pick_device(None), DTYPE)
    t0 = time.perf_counter()
    free["lp_free"] = score(m, [statement(q, p) for p, q in zip(free.person, free.question)])
    base = pd.DataFrame({"question": qs.to_numpy()})
    base["lp_someone"] = score(m, [statement(q, "Someone") for q in base.question])
    st["lp_context"] = score(m, [(s + " " + statement(q, p)[0], statement(q, p)[1]) for s, p, q in zip(st.story, st.person, st.question)])
    sb = st[["story", "question"]].drop_duplicates().reset_index(drop=True)
    sb["lp_context_someone"] = score(m, [(s + " " + statement(q, "Someone")[0], statement(q, "Someone")[1]) for s, q in zip(sb.story, sb.question)])
    print(f"scored in {time.perf_counter() - t0:.0f}s on {m.device}")

    st = st.merge(free, on=["person", "question"]).merge(base, on="question").merge(sb, on=["story", "question"])
    st["pmi_free"] = st.lp_free - st.lp_someone
    st["pmi_context"] = st.lp_context - st.lp_context_someone
    OUT.mkdir(parents=True, exist_ok=True)
    st.to_csv(OUT / "statements.csv", index=False)
    print(st.sample(8, random_state=0)[["person", "question", "lp_free", "pmi_free", "pmi_context"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
