import importlib.util
import pathlib

import numpy as np

spec = importlib.util.spec_from_file_location("an", pathlib.Path(__file__).parents[1] / "scripts" / "analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


def test_score_fields():
    r = {"text": r"Let's verify. Wait. So \boxed{5}", "answer": 5, "truncated": False, "n_tokens": 9,
         "token_ids": [1, 2, 3, 4, 5, 6]}
    s = an.score(r)
    assert s["correct"] == 1.0 and s["verify"] == 1 and s["any_verify"] == 1.0 and s["rethink"] == 1
    r["truncated"] = True
    assert an.score(r)["correct"] == 0.0


def test_boot_ci_brackets_mean():
    rng = np.random.default_rng(0)
    x = rng.random(200)
    lo, hi = an.boot_mean_ci(x, rng)
    assert lo < x.mean() < hi and hi - lo < 0.2
