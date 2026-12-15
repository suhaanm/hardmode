"""Greedy generation under steering. Resumable: (condition, alpha, problem_id) already done are skipped.

Conditions: "hard" = the stratified hard-minus-easy direction; "rand0".."rand2" = difficulty-free random
controls of the same length. alpha multiplies the vector: +1 moves the state by the full average gap
from easy to hard problems, -1 by the same amount towards "easy".
"""
import argparse
import json
import pathlib
import time

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate, load

from hardmode.common import MODEL, load_problems
from hardmode.steer import clear_all, set_steering
from hunch.prompting import prompt_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", required=True, help='e.g. "hard:-4,-2,0,2,4;rand0:-4,4"')
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--ids", default=None, help="optional file with one problem_id per line")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    mx.set_cache_limit(int(1e9))

    D = np.load("results/directions.npz")
    layer = int(D["layer"])
    vecs = {"hard": D["v"], **{f"rand{i}": D["random"][i] for i in range(len(D["random"]))}}
    probs = [p for p in load_problems() if p["split"] in args.splits.split(",")]
    if args.ids:
        keep = set(open(args.ids).read().split())
        probs = [p for p in probs if p["problem_id"] in keep]
    model, tok = load(MODEL)
    out = pathlib.Path(args.out)
    done = set()
    if out.exists():
        for l in open(out):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:  # partly written line from an interrupted run: redo it
                continue
            done.add((r["cond"], r["alpha"], r["problem_id"]))
    plan = []
    for part in args.conditions.split(";"):
        name, alphas = part.split(":")
        for a in alphas.split(","):
            plan.append((name.strip(), float(a)))
    t0, ntok = time.time(), 0
    for name, alpha in plan:
        todo = [p for p in probs if (name, alpha, p["problem_id"]) not in done]
        if not todo:
            continue
        clear_all(model)
        if alpha != 0:
            set_steering(model, layer, alpha * vecs[name])
        for c in range(0, len(todo), args.chunk):
            chunk = todo[c : c + args.chunk]
            prompts = [prompt_ids(tok, p["problem"], MODEL) for p in chunk]
            resp = batch_generate(model, tok, prompts, max_tokens=args.max_tokens, return_token_ids=True,
                                  completion_batch_size=args.batch, prefill_batch_size=16)
            with out.open("a") as f:
                for p, text, ids in zip(chunk, resp.texts, resp.token_ids):
                    ntok += len(ids)
                    f.write(json.dumps({"cond": name, "alpha": alpha, "layer": layer, "problem_id": p["problem_id"],
                                        "answer": p["answer"], "n_tokens": len(ids),
                                        "truncated": len(ids) >= args.max_tokens, "text": text,
                                        "token_ids": ids}) + "\n")
            dt = time.time() - t0
            print(f"{name} a={alpha:+g} [{c + len(chunk)}/{len(todo)}] {ntok} tok, {dt:.0f}s ({ntok / dt:.0f} tok/s)",
                  flush=True)
    clear_all(model)


if __name__ == "__main__":
    main()
