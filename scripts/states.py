"""Residual stream at the last prompt token (before any generated token), every layer, all 1,000 problems."""
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from hardmode.common import MODEL, load_problems
from hunch.model_io import forward_capture
from hunch.prompting import prompt_ids

mx.set_cache_limit(int(1e9))
model, tok = load(MODEL)
probs = load_problems()
L = len(model.model.layers)
out = np.zeros((len(probs), L, model.args.hidden_size), np.float32)
t0 = time.time()
for i, p in enumerate(probs):
    ids = prompt_ids(tok, p["problem"], MODEL)
    hidden, _ = forward_capture(model, ids, list(range(1, L + 1)))
    h = mx.stack([hidden[l][-1] for l in range(1, L + 1)]).astype(mx.float32)
    mx.eval(h)
    out[i] = np.array(h)
np.save("data/states_t0.npy", out)
print(f"saved {out.shape} in {time.time() - t0:.0f}s; finite={np.isfinite(out).all()}")
