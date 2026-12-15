"""Estimate the "this problem is hard" direction and pick the steering layer.

* Training problems only (hunch's split): hard = the model solved 0 of 4 attempts, easy = 4 of 4.
* Plain difference of means (hard - easy), and a stratified version: differences computed inside
  each (subject, level) group that has both easy and hard problems, then averaged, so the direction
  cannot simply encode topic or official difficulty level.
* Layer: the one whose direction best ranks *validation* problems by how often the model solves
  them (attempt-level AUROC), among layers 8-24.
* Controls: random directions with the same length, drawn from the activations' own covariance
  (so they look like natural directions) and made orthogonal to the hard direction.
* Readout: a logistic-regression probe for P(correct) at a later layer (24), trained on unsteered
  training states, used later to check whether steering moves the model's own downstream estimate.
"""
import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hardmode.common import load_problems

READOUT_LAYER = 24
probs = load_problems()
S = np.load("data/states_t0.npy")  # [n, 28, d]
split = np.array([p["split"] for p in probs])
nc = np.array([p["n_correct"] for p in probs])
na = np.array([p["n_attempts"] for p in probs])
strat = np.array([f'{p["subject"]}|{p["level"]}' for p in probs])
tr, va, te = split == "train", split == "val", split == "test"
hard, easy = tr & (nc == 0), tr & (nc == na)


def attempt_auroc(score_easy, mask):
    """AUROC over attempts: each problem contributes its attempts' labels with its own score."""
    y = np.concatenate([[1] * nc[i] + [0] * (na[i] - nc[i]) for i in np.where(mask)[0]])
    s = np.concatenate([[score_easy[i]] * na[i] for i in np.where(mask)[0]])
    return float(roc_auc_score(y, s))


def dim_plain(X):
    return X[hard].mean(0) - X[easy].mean(0)


def dim_stratified(X):
    num, wsum, used = 0, 0, 0
    for s in np.unique(strat[tr]):
        h, e = hard & (strat == s), easy & (strat == s)
        if h.sum() and e.sum():
            w = h.sum() * e.sum() / (h.sum() + e.sum())
            num = num + w * (X[h].mean(0) - X[e].mean(0))
            wsum += w
            used += 1
    return num / wsum, used


res = {"n_hard_train": int(hard.sum()), "n_easy_train": int(easy.sum()), "layers": {}}
for L in range(1, S.shape[1] + 1):
    X = S[:, L - 1]
    vp = dim_plain(X)
    vs, used = dim_stratified(X)
    e = {"norm_plain": float(np.linalg.norm(vp)), "norm_strat": float(np.linalg.norm(vs)),
         "cos_plain_strat": float(vp @ vs / np.linalg.norm(vp) / np.linalg.norm(vs)),
         "mean_state_norm": float(np.linalg.norm(X[tr], axis=1).mean()), "strata_used": used}
    for name, v in [("plain", vp), ("strat", vs)]:
        proj = X @ v / np.linalg.norm(v)
        e[f"val_auroc_{name}"] = attempt_auroc(-proj, va)
        e[f"test_auroc_{name}"] = attempt_auroc(-proj, te)
    res["layers"][L] = e

cands = [L for L in range(8, 25)]
best = max(cands, key=lambda L: res["layers"][L]["val_auroc_strat"])
res["chosen_layer"] = best
X = S[:, best - 1]
v, _ = dim_stratified(X)
res["chosen"] = res["layers"][best]

# covariance-matched random controls, orthogonal to v, same norm as v
rng = np.random.default_rng(0)
Xc = X[tr] - X[tr].mean(0)
u = v / np.linalg.norm(v)
# keep only candidates that carry no difficulty signal on *training* problems (|AUROC - 0.5| < 0.05):
# difficulty is spread over many directions, so a random direction can carry some by chance
rand, tried = [], 0
while len(rand) < 3:
    tried += 1
    r = Xc.T @ rng.standard_normal(Xc.shape[0])
    r -= (r @ u) * u
    r = r / np.linalg.norm(r) * np.linalg.norm(v)
    if abs(attempt_auroc(-(X @ r), tr) - 0.5) < 0.05:
        rand.append(r)
rand = np.stack(rand)
res["random_candidates_tried"] = tried
res["random_cos_with_v"] = [float(r @ u / np.linalg.norm(r)) for r in rand]
res["random_train_auroc"] = [attempt_auroc(-(X @ r), tr) for r in rand]
res["random_val_auroc"] = [attempt_auroc(-(X @ r), va) for r in rand]

# downstream readout probe (attempt-level labels), trained on unsteered train states
XR = S[:, READOUT_LAYER - 1]
rows = np.concatenate([[i] * na[i] for i in np.where(tr)[0]])
ys = np.concatenate([[1] * nc[i] + [0] * (na[i] - nc[i]) for i in np.where(tr)[0]])
best_c, best_a, best_m = None, -1, None
for C in [1e-3, 1e-2, 1e-1]:
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(XR[rows], ys)
    a = attempt_auroc(m.predict_proba(XR)[:, 1], va)
    if a > best_a:
        best_c, best_a, best_m = C, a, m
res["readout"] = {"layer": READOUT_LAYER, "C": best_c, "val_auroc": best_a,
                  "test_auroc": attempt_auroc(best_m.predict_proba(XR)[:, 1], te)}
sc, lr = best_m[0], best_m[-1]
np.savez("results/directions.npz", layer=best, v=v.astype(np.float32), random=rand.astype(np.float32),
         readout_layer=READOUT_LAYER, readout_mean=sc.mean_, readout_scale=sc.scale_,
         readout_coef=lr.coef_[0], readout_intercept=lr.intercept_)
json.dump(res, open("results/directions.json", "w"), indent=1)
print(f"hard={hard.sum()} easy={easy.sum()}  chosen layer {best}")
for L in [4, 8, 12, 14, 16, 18, 20, 24, 28]:
    e = res["layers"][L]
    print(f"  L{L:>2} val AUROC strat {e['val_auroc_strat']:.3f} plain {e['val_auroc_plain']:.3f}  "
          f"cos(plain,strat) {e['cos_plain_strat']:.2f}  |v|/|h| {e['norm_strat'] / e['mean_state_norm']:.3f}")
print("chosen:", {k: round(v_, 3) if isinstance(v_, float) else v_ for k, v_ in res["chosen"].items()})
print("random dirs: tried", tried, "cos with v", np.round(res["random_cos_with_v"], 3),
      "train AUROC", np.round(res["random_train_auroc"], 3), "val AUROC", np.round(res["random_val_auroc"], 3))
print("readout:", res["readout"])
