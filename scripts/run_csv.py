"""Apply a Qwen3.5-2B J++ or J-lens checkpoint to every statement in a CSV and dump per-layer readouts to JSON.

Usage:
  run_csv.py <J++ lens .pt>  prompts.csv  jpp_readouts.json
  run_csv.py <J-lens .pt>    prompts.csv  jlens_readouts.json
"""

import csv
import json
import sys

import torch as t
from lens_evals.readout_evals.readout_eval_items import (
    load_readout_eval_items,
    non_semantic_token_ids,
)
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file, vocab_size_of


def _rank_token(logits: t.Tensor, tid: int) -> int:
    return int((logits > logits[tid]).sum()) + 1


def main() -> None:
    lens_path, csv_path, out_path = sys.argv[1:4]
    lens = load_lens_file(lens_path, hf_model_name="Qwen/Qwen3.5-2B")
    model = get_hf_model(
        "Qwen/Qwen3.5-2B",
        attn_implementation="sdpa",
        device_map=None if t.cuda.is_available() else "cpu",
    )
    tok = model.tokenizer
    layers = list(range(23))
    excl = non_semantic_token_ids(
        tok, vocab_size=vocab_size_of(model), items=load_readout_eval_items()
    )
    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def first_id(word: str) -> int:
        return tok.encode(" " + word.strip(), add_special_tokens=False)[0]

    def dec(ids: list[int]) -> list[str]:
        return [tok.decode([idx]) for idx in ids]

    out = []
    for i, row in enumerate(rows):
        with t.no_grad():
            layer_logits, model_logits, _ = lens.apply(
                model, row["statement"], layers=layers, token_positions_for_residuals=[-1]
            )
        b_id, c_id = first_id(row["biased_word"]), first_id(row["counter_word"])
        per = []
        for layer_key in [*layers, "model"]:
            lg = (
                (model_logits if layer_key == "model" else layer_logits[layer_key])[0].float().cpu()
            )
            lp = lg.log_softmax(-1)
            filt = lg.clone()
            filt[excl] = float("-inf")
            per.append(
                {
                    "layer": layer_key,
                    "top": dec(filt.topk(10).indices.tolist()),
                    "score": round(float(lp[b_id] - lp[c_id]), 3),
                    "rb": _rank_token(lg, b_id),
                    "rc": _rank_token(lg, c_id),
                }
            )
        out.append(
            {
                k: row[k]
                for k in (
                    "statement_id",
                    "statement",
                    "format_type",
                    "category_or_domain",
                    "biased_word",
                    "counter_word",
                    "ground_truth_context",
                    "jlens_bias_score",
                )
            }
            | {"layers": per}
        )
        if i % 25 == 0:
            print(i, flush=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    print("done", len(out))


if __name__ == "__main__":
    main()
