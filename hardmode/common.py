from __future__ import annotations

import json

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def load_problems(path="data/problems.jsonl") -> list[dict]:
    return [json.loads(l) for l in open(path)]
