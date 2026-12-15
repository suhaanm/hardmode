"""One-off: derive per-problem labels from hunch's run (kept in static/ so this repo stands alone).

For each of the 1,000 problems hunch sampled, record how many of its 4 attempts were right (with
hunch's re-graded labels) and hunch's problem-level split (seed 0). The direction is estimated on
hunch's train problems only; steering is evaluated on its validation and test problems.
"""
import collections
import json
import sys

from hunch.features import problem_split

meta = json.load(open(sys.argv[1]))  # hunch/data/feats_qwen25/gens_meta.json
by = collections.defaultdict(list)
for m in meta:
    by[m["problem_id"]].append(m)
split = problem_split([m["problem_id"] for m in meta], seed=0)
rows = []
for pid, ms in sorted(by.items()):
    rows.append({"problem_id": pid, "subject": ms[0]["subject"], "level": ms[0]["level"],
                 "answer": ms[0]["answer"], "n_attempts": len(ms), "n_correct": sum(m["correct"] for m in ms),
                 "mean_tokens": sum(m["n_tokens"] for m in ms) / len(ms), "split": split[pid]})
json.dump(rows, open("static/hunch_labels.json", "w"), indent=0)
c = collections.Counter((r["split"], r["n_correct"]) for r in rows)
print(len(rows), "problems;", {s: {k: c[(s, k)] for k in range(5)} for s in ["train", "val", "test"]})
