"""Fetch the MATH problem text for the 1,000 problems in static/hunch_labels.json -> data/problems.jsonl."""
import json

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

labels = {r["problem_id"]: r for r in json.load(open("static/hunch_labels.json"))}
out = open("data/problems.jsonl", "w")
found = 0
for split in ["test", "train"]:
    for subj in sorted({r["subject"] for r in labels.values()}):
        path = hf_hub_download("EleutherAI/hendrycks_math", f"{subj}/{split}-00000-of-00001.parquet",
                               repo_type="dataset")
        for i, r in enumerate(pq.read_table(path).to_pylist()):
            pid = f"{split}/{subj}/{i}"  # same id scheme as hunch
            if pid in labels:
                row = dict(labels[pid])
                row["problem"] = r["problem"]
                out.write(json.dumps(row) + "\n")
                found += 1
out.close()
assert found == len(labels), (found, len(labels))
print("wrote", found, "problems")
