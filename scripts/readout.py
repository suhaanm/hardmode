"""Manipulation check: steer at layer 17, read the layer-24 P(correct) probe at the last prompt token.

The probe was trained on unsteered training states (scripts/directions.py). If the hard direction is the
model's own sense of difficulty, steering along it should move this downstream estimate; random
directions of the same length should move it much less.
"""
import argparse
import json

import mlx.core as mx
import numpy as np
from mlx_lm import load

from hardmode.common import MODEL, load_problems
from hardmode.steer import clear_all, set_steering
from hunch.model_io import forward_capture
from hunch.prompting import prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--conditions", default="hard:-4,-2,-1,0,1,2,4;rand0:-4,-2,2,4;rand1:-4,4")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
mx.set_cache_limit(int(1e9))
D = np.load("results/directions.npz")
layer, RL = int(D["layer"]), int(D["readout_layer"])
vecs = {"hard": D["v"], **{f"rand{i}": D["random"][i] for i in range(len(D["random"]))}}
probs = [p for p in load_problems() if p["split"] in ("val", "test")]
if args.limit:
    probs = probs[: args.limit]
model, tok = load(MODEL)
ids = [prompt_ids(tok, p["problem"], MODEL) for p in probs]


W = D["readout_coef"] / D["readout_scale"]  # probe weight in raw-state units


def logit(h):
    return float(((h - D["readout_mean"]) / D["readout_scale"]) @ D["readout_coef"] + D["readout_intercept"][0])


out = {"layer": layer, "readout_layer": RL, "n": len(probs), "conditions": {}}
for part in args.conditions.split(";"):
    name, alphas = part.split(":")
    for a in [float(x) for x in alphas.split(",")]:
        clear_all(model)
        if a != 0:
            set_steering(model, layer, a * vecs[name])
        zs = []
        for x in ids:
            hidden, _ = forward_capture(model, x, [RL])
            h = hidden[RL][-1].astype(mx.float32)
            mx.eval(h)
            zs.append(logit(np.array(h)))
        zs = np.array(zs)
        ps = 1 / (1 + np.exp(-zs))
        # if the added vector simply passed through blocks 18..24 unchanged, the logit would move by
        # a * (w . v); the measured shift beyond that is what the intervening layers did with it
        out["conditions"][f"{name}:{a:+g}"] = {"mean_p_correct": float(ps.mean()), "mean_logit": float(zs.mean()),
                                               "passthrough_logit_shift": float(a * (W @ vecs[name])),
                                               "p": ps.tolist(), "logit": zs.tolist()}
        print(f"{name} a={a:+g}: mean P(correct) at layer {RL} = {ps.mean():.3f}, mean logit {zs.mean():+.2f}, "
              f"pass-through shift {a * (W @ vecs[name]):+.2f}", flush=True)
clear_all(model)
if not args.limit:
    json.dump(out, open("results/readout.json", "w"))
