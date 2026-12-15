"""results/viewer.html: the same held-out problem at different dial settings, side by side.

Examples come from hunch's *test* problems only and are picked by fixed rules (below), so they are
illustrations of each behaviour, not evidence of how often it happens: the README has the rates.
"""
import html
import json
import re
from collections import defaultdict

from hardmode.behaviour import PATTERNS, counts
from hardmode.common import load_problems
from hunch.grading import grade

ALPHAS = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
KINDS = list(PATTERNS)
RE = re.compile("|".join(f"(?P<{k}>{p})" for k, p in PATTERNS.items()), re.IGNORECASE)


def highlight(text):
    t = html.escape(text, quote=False)
    return RE.sub(lambda m: f'<mark class="{m.lastgroup}">{m.group(0)}</mark>', t)


def main():
    probs = {p["problem_id"]: p for p in load_problems()}
    G = defaultdict(dict)
    for l in open("data/main.jsonl"):
        r = json.loads(l)
        if r["cond"] == "hard":
            ok, status, ex = grade(r["text"], r["answer"], truncated=r["truncated"])
            G[r["problem_id"]][r["alpha"]] = {"ok": ok, "status": status, "ex": ex, "n": r["n_tokens"], "text": r["text"]}
    cands = sorted(p for p, d in G.items() if probs[p]["split"] == "test" and all(a in d for a in ALPHAS)
                   and "[asy]" not in probs[p]["problem"] and len(probs[p]["problem"]) < 500)
    has = lambda d, a, k: counts(d[a]["text"])[k] > 0  # same rules as the analysis (give-up: conclusion only)
    wrong = lambda r: not r["ok"] and r["status"] != "truncated"
    # the first two show what happens most often at +-4; the rest show rarer behaviours, labelled as such
    rules = [
        ("Turned towards hard (+4), a right answer goes wrong",
         lambda d: d[0.0]["ok"] and wrong(d[4.0])),
        ("Turned towards easy (\u22124), a right answer goes wrong",
         lambda d: d[0.0]["ok"] and wrong(d[-4.0])),
        ("Turned towards hard (+4), it stops to check its work",
         lambda d: has(d, 4.0, "verify") and not has(d, 0.0, "verify") and d[4.0]["ok"]),
        ("Turned towards hard (+4), it decides the problem can't be solved",
         lambda d: d[0.0]["ok"] and not d[4.0]["ok"] and has(d, 4.0, "give_up")),
        ("Less often, a small push towards hard (+2) fixes a wrong answer",
         lambda d: not d[0.0]["ok"] and d[2.0]["ok"]),
        ("Less often, a small push towards easy (\u22122) fixes a wrong answer",
         lambda d: not d[0.0]["ok"] and d[-2.0]["ok"]),
    ]
    examples, used = [], set()
    for title, rule in rules:
        for p in cands:
            if p not in used and rule(G[p]):
                used.add(p)
                examples.append({"title": title, "problem": probs[p]["problem"], "answer": probs[p]["answer"],
                                 "subject": probs[p]["subject"].replace("_", " "), "level": probs[p]["level"],
                                 "runs": {f"{a:+g}": {"ok": G[p][a]["ok"], "status": G[p][a]["status"],
                                                      "ex": G[p][a]["ex"], "n": G[p][a]["n"],
                                                      "html": highlight(G[p][a]["text"])} for a in ALPHAS}})
                break
    A = json.load(open("results/analysis.json"))
    summary = {f"{a:+g}": {k: A["conditions"][f"hard:{a:+g}"][k] for k in ["correct", "n_tokens", "any_verify"]}
               for a in ALPHAS}
    page = open("static/viewer_template.html").read()
    page = page.replace("__DATA__", json.dumps({"examples": examples, "summary": summary}).replace("</", "<\\/"))
    open("results/viewer.html", "w").write(page)
    json.dump([{"title": e["title"], "problem": e["problem"][:80]} for e in examples],
              open("results/viewer_examples.json", "w"), indent=1)
    print(f"wrote results/viewer.html with {len(examples)} examples:", [e["title"] for e in examples])


if __name__ == "__main__":
    main()
