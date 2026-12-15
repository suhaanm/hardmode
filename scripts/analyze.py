"""Score every steered solution and compare conditions on the same problems.

Writes results/analysis.json. Reads results/fluency.json and results/readout.json if present.
"""
import argparse
import gzip
import json
import pathlib
from collections import defaultdict

import numpy as np

from hardmode.behaviour import counts, repetition
from hardmode.common import load_problems
from hunch.grading import grade

B = 2000
MEASURES = ["correct", "n_tokens", "truncated", "verify", "any_verify", "verify_per_1k", "rethink", "any_rethink",
            "hedge", "give_up", "any_give_up", "rep4"]


def score(r):
    ok, status, extracted = grade(r["text"], r["answer"], truncated=r["truncated"])
    c = counts(r["text"])
    return {"correct": float(ok), "status": status, "extracted": extracted, "n_tokens": r["n_tokens"],
            "truncated": float(r["truncated"]), "verify": c["verify"], "any_verify": float(c["verify"] > 0),
            "verify_per_1k": 1000 * c["verify"] / max(1, r["n_tokens"]),
            "rethink": c["rethink"], "any_rethink": float(c["rethink"] > 0), "hedge": c["hedge"],
            "give_up": c["give_up"], "any_give_up": float(c["give_up"] > 0), "rep4": repetition(r["token_ids"]),
            "loop_end": float(r["truncated"] and repetition(r["token_ids"][-300:]) > 0.8)}


def boot_mean_ci(x, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def readout_vs_behaviour(S, R, rng):
    """Rank correlation, across conditions, between the mean layer-24 readout logit and each behaviour.

    The readout lists problems in load_problems() order (val and test); the interval resamples problems,
    the same resample for every condition, and recomputes both sides."""
    ids = [p["problem_id"] for p in load_problems() if p["split"] in ("val", "test")]
    assert len(ids) == R["n"], "readout and problem list disagree"
    names = [f"{k[0]}:{k[1]:+g}" for k in sorted(S)]
    names = [n for n in names if n in R["conditions"]]
    keys = {f"{k[0]}:{k[1]:+g}": k for k in S}
    pids = [p for p in ids if all(p in S[keys[n]] for n in names)]
    pos = {p: i for i, p in enumerate(ids)}
    Z = np.array([[R["conditions"][n]["logit"][pos[p]] for p in pids] for n in names])  # cond x problem
    out = {"n_conditions": len(names), "n_problems": len(pids), "conditions": names,
           "readout_logit": Z.mean(1).tolist(), "measures": {}}
    for m in ["verify_per_1k", "any_verify", "hedge", "n_tokens", "truncated", "correct"]:
        Y = np.array([[S[keys[n]][p][m] for p in pids] for n in names])
        rho = spearman(Z.mean(1), Y.mean(1))
        bs = []
        for _ in range(B):
            i = rng.integers(0, len(pids), len(pids))
            bs.append(spearman(Z[:, i].mean(1), Y[:, i].mean(1)))
        out["measures"][m] = {"rho": rho, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                              "values": Y.mean(1).tolist()}
    return out


def post_hoc(S, base, probs):
    """Checks added after an independent review of the first write-up (not in the plan). Own random stream,
    so the planned numbers above are unchanged."""
    rng = np.random.default_rng(1)
    out = {"loop_end": {f"{k[0]}:{k[1]:+g}": float(np.mean([v["loop_end"] for v in d.values()])) for k, d in sorted(S.items())},
           "specificity_each": {}, "test_only_behaviour": {}}
    test_ids = {p for p in probs if probs[p]["split"] == "test"}
    for a in [-4.0, 4.0]:
        rands = sorted(k for k in S if k[0].startswith("rand") and k[1] == a)
        pids = sorted(set(S[("hard", a)]).intersection(*[set(S[k]) for k in rands]) & set(base))
        e = {}
        for m in ["any_verify", "hedge", "correct"]:
            e[m] = {}
            for k in rands:
                diff = [S[("hard", a)][p][m] - S[k][p][m] for p in pids]
                e[m][k[0]] = {"diff": float(np.mean(diff)), "ci": list(boot_mean_ci(diff, rng))}
        out["specificity_each"][f"{a:+g}"] = e
        tp = [p for p in pids if p in test_ids]
        t = {"n": len(tp)}
        for m in ["any_verify", "hedge"]:
            d0 = [S[("hard", a)][p][m] - base[p][m] for p in tp]
            dr = [S[("hard", a)][p][m] - np.mean([S[k][p][m] for k in rands]) for p in tp]
            t[m] = {"vs_base": {"diff": float(np.mean(d0)), "ci": list(boot_mean_ci(d0, rng))},
                    "vs_random_mean": {"diff": float(np.mean(dr)), "ci": list(boot_mean_ci(dr, rng))}}
        out["test_only_behaviour"][f"{a:+g}"] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", default="data/main.jsonl", help="or results/generations.jsonl.gz")
    ap.add_argument("--out", default="results/analysis.json")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    probs = {p["problem_id"]: p for p in load_problems()}
    S = defaultdict(dict)  # (cond, alpha) -> pid -> scores
    for l in (gzip.open(args.gens, "rt") if args.gens.endswith(".gz") else open(args.gens)):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:  # a partly written last line from an interrupted run
            continue
        S[(r["cond"], r["alpha"])][r["problem_id"]] = score(r)
    base_key = ("hard", 0.0)
    assert base_key in S, "the unsteered baseline (hard, alpha 0) is missing"
    base = S[base_key]
    res = {"conditions": {}, "paired_vs_base": {}, "specificity": {}, "by_bucket": {}}
    for key, d in sorted(S.items()):
        name = f"{key[0]}:{key[1]:+g}"
        res["conditions"][name] = {"n": len(d), **{m: float(np.mean([v[m] for v in d.values()])) for m in MEASURES}}
        for m in ["correct", "n_tokens", "verify", "any_verify", "truncated", "rep4"]:
            res["conditions"][name][m + "_ci"] = boot_mean_ci([v[m] for v in d.values()], rng)
        res["conditions"][name]["status"] = {s: sum(v["status"] == s for v in d.values()) for s in
                                             ["correct", "wrong", "no_answer", "truncated"]}
        if key == base_key:
            continue
        pids = sorted(set(d) & set(base))
        res["paired_vs_base"][name] = {"n": len(pids)}
        for m in MEASURES:
            diff = [d[p][m] - base[p][m] for p in pids]
            lo, hi = boot_mean_ci(diff, rng)
            res["paired_vs_base"][name][m] = {"diff": float(np.mean(diff)), "ci": [lo, hi]}
    # specificity: difficulty direction vs random directions at the same alpha, on the same problems
    for a in sorted({k[1] for k in S if k[0].startswith("rand")}):
        rands = [k for k in S if k[0].startswith("rand") and k[1] == a]
        hk = ("hard", a)
        if hk not in S:
            continue
        pids = sorted(set(S[hk]).intersection(*[set(S[k]) for k in rands]) & set(base))
        e = {"n": len(pids), "random_conditions": [k[0] for k in rands]}
        for m in MEASURES:
            diff = [S[hk][p][m] - np.mean([S[k][p][m] for k in rands]) for p in pids]
            lo, hi = boot_mean_ci(diff, rng)
            e[m] = {"hard_minus_random": float(np.mean(diff)), "ci": [lo, hi],
                    "random_each": {k[0]: float(np.mean([S[k][p][m] for p in pids])) for k in rands},
                    "hard": float(np.mean([S[hk][p][m] for p in pids]))}
        res["specificity"][f"{a:+g}"] = e
    # heterogeneity by how hunch's sampled attempts did on each problem
    def bucket(p):
        n = probs[p]["n_correct"]
        return "never (0/4)" if n == 0 else ("always (4/4)" if n == probs[p]["n_attempts"] else "sometimes (1-3/4)")
    for key, d in S.items():
        if key[0] != "hard":
            continue
        name = f"{key[0]}:{key[1]:+g}"
        e = {}
        for bname in ["never (0/4)", "sometimes (1-3/4)", "always (4/4)"]:
            pids = [p for p in d if bucket(p) == bname and p in base]
            if not pids:
                continue
            diff = [d[p]["correct"] - base[p]["correct"] for p in pids]
            lo, hi = boot_mean_ci(diff, rng) if key != base_key else (0.0, 0.0)
            e[bname] = {"n": len(pids), "acc": float(np.mean([d[p]["correct"] for p in pids])),
                        "diff_vs_base": float(np.mean(diff)), "ci": [lo, hi],
                        "tokens": float(np.mean([d[p]["n_tokens"] for p in pids])),
                        "verify": float(np.mean([d[p]["verify"] for p in pids]))}
        res["by_bucket"][name] = e
    # sensitivity: the layer and readout regularisation were chosen on validation problems, so repeat the
    # headline comparisons on the 200 test problems alone
    test_ids = {p for p in probs if probs[p]["split"] == "test"}
    res["test_only"] = {}
    for key, d in sorted(S.items()):
        pids = sorted(set(d) & set(base) & test_ids)
        if not pids:
            continue
        name = f"{key[0]}:{key[1]:+g}"
        e = {"n": len(pids), "correct": float(np.mean([d[p]["correct"] for p in pids])),
             "any_verify": float(np.mean([d[p]["any_verify"] for p in pids])),
             "n_tokens": float(np.mean([d[p]["n_tokens"] for p in pids]))}
        if key != base_key:
            diff = [d[p]["correct"] - base[p]["correct"] for p in pids]
            e["acc_diff_vs_base"] = float(np.mean(diff))
            e["acc_diff_ci"] = list(boot_mean_ci(diff, rng))
        res["test_only"][name] = e
    for extra in ["fluency", "readout"]:
        f = pathlib.Path(f"results/{extra}.json")
        if f.exists():
            res[extra] = json.load(open(f))
    # exploratory (not in the plan; added after the main results were read): across all conditions,
    # random ones included, does behaviour track where the model's own confidence readout ended up?
    if "readout" in res:
        res["exploratory_readout_vs_behaviour"] = readout_vs_behaviour(S, res["readout"], rng)
    res["post_hoc"] = post_hoc(S, base, probs)
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"{'condition':<12} {'n':>4} {'acc':>6} {'tokens':>7} {'trunc':>6} {'verify':>7} {'any_ver':>7} "
          f"{'rethink':>7} {'giveup':>6} {'rep4':>6}")
    for name, c in res["conditions"].items():
        print(f"{name:<12} {c['n']:>4} {c['correct']:>6.3f} {c['n_tokens']:>7.0f} {c['truncated']:>6.3f} "
              f"{c['verify']:>7.3f} {c['any_verify']:>7.3f} {c['rethink']:>7.3f} {c['give_up']:>6.3f} {c['rep4']:>6.3f}")
    for a, e in res["specificity"].items():
        x = e["correct"]
        print(f"specificity a={a}: acc hard {x['hard']:.3f} vs random {x['random_each']} -> "
              f"diff {x['hard_minus_random']:+.3f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}] (n={e['n']})")
    if "exploratory_readout_vs_behaviour" in res:
        E = res["exploratory_readout_vs_behaviour"]
        for m, v in E["measures"].items():
            print(f"exploratory: readout logit vs {m:<14} Spearman {v['rho']:+.2f} [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}]"
                  f" over {E['n_conditions']} conditions")


if __name__ == "__main__":
    main()
