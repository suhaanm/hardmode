"""Text-quality guard: average negative log-likelihood of each steered solution under the *unsteered*
model, on a fixed random subset of evaluation problems (seed 0)."""
import argparse
import json
from collections import defaultdict

import mlx.core as mx
import numpy as np
from mlx_lm import load

from hardmode.common import MODEL, load_problems
from hunch.model_io import forward_capture, token_stats
from hunch.prompting import prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--gens", default="data/main.jsonl")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--out", default="results/fluency.json")
args = ap.parse_args()
mx.set_cache_limit(int(1e9))
probs = {p["problem_id"]: p for p in load_problems() if p["split"] in ("val", "test")}
subset = set(np.random.default_rng(0).choice(sorted(probs), args.n, replace=False))  # fixed random sample
model, tok = load(MODEL)
nll = defaultdict(list)
for l in open(args.gens):
    r = json.loads(l)
    if r["problem_id"] not in subset or not r["token_ids"]:
        continue
    p_ids = prompt_ids(tok, probs[r["problem_id"]]["problem"], MODEL)
    _, logits = forward_capture(model, p_ids + r["token_ids"], [1])
    P, n = len(p_ids), len(r["token_ids"])
    lp, _ = token_stats(logits[P - 1 : P + n - 1], mx.array(r["token_ids"]))
    mx.eval(lp)
    nll[f"{r['cond']}:{r['alpha']:+g}"].append(float(-lp.mean().item()))
res = {k: {"n": len(v), "mean_nll": float(np.mean(v)), "median_nll": float(np.median(v))} for k, v in nll.items()}
json.dump({"subset_size": args.n, "conditions": res}, open(args.out, "w"), indent=1)
for k in sorted(res, key=lambda z: (z.split(":")[0], float(z.split(":")[1]))):
    print(f"{k:<10} n={res[k]['n']:>3} mean NLL {res[k]['mean_nll']:.3f}")
