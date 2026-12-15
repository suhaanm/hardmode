"""Simple, transparent text measures of how a solution behaves (regexes, case-insensitive).

Tightened after a code review of pilot outputs, before any main-run output was read (see PLAN.md):
* verify needs explicit verification vocabulary or "check" + an object such as "the answer";
  bare "let's check" is mostly trial and error ("let's check each value") and is not counted.
* rethink lists its verbs explicitly (no catch-all "let's re-...", which matched "let's rewrite").
* give_up is only looked for in the conclusion (last 400 characters), since phrases such as
  "no integer solutions" are routine in case analysis earlier in a solution.
"""
from __future__ import annotations

import re

PATTERNS = {
    # explicitly checking its own work
    "verify": r"\b(verif(?:y|ies|ied|ying|ication)|double[- ]?check(?:s|ed|ing)?|re-?check(?:s|ed|ing)?|"
              r"sanity check|check(?:s|ed|ing)? (?:our|the|my|this|that|these) (?:final )?"
              r"(?:answer|work|solution|result|calculation)s?)\b",
    # second thoughts / self-correction
    "rethink": r"\b(wait|oops|(?:a|an|my|the) mistake|re-?evaluat\w*|re-?examin\w*|reconsider\w*|"
               r"recalculat\w*|re-?think\w*)\b",
    # hedging
    "hedge": r"\b(perhaps|possibly|might|seems|not sure|uncertain\w*|likely)\b",
    # declaring the problem unsolvable or ill-posed (conclusion only, see GIVE_UP_TAIL)
    "give_up": r"\b(cannot be (?:determined|found|solved)|can't be (?:determined|found|solved)|"
               r"not enough information|insufficient information|(?:this|it|that|the problem|the (?:task|question|condition)) is impossible|"
               r"(?:has|have) no (?:valid |real |possible )?solutions?|no (?:valid |possible )?solution exists|"
               r"there (?:is|are) no (?:such|valid|possible))\b",
}
GIVE_UP_TAIL = 400
_RE = {k: re.compile(v, re.IGNORECASE) for k, v in PATTERNS.items()}


def counts(text: str) -> dict[str, int]:
    out = {k: len(r.findall(text)) for k, r in _RE.items() if k != "give_up"}
    out["give_up"] = len(_RE["give_up"].findall(text[-GIVE_UP_TAIL:]))
    return out


def matches(text: str, kind: str) -> list[str]:
    """The matched phrases of one kind, with a little context (for auditing)."""
    src = text[-GIVE_UP_TAIL:] if kind == "give_up" else text
    return [src[max(0, m.start() - 40) : m.end() + 40].replace("\n", " ") for m in _RE[kind].finditer(src)]


def repetition(token_ids: list[int], n: int = 4) -> float:
    """Share of n-grams that already appeared earlier in the same text (0 = no repeats)."""
    if len(token_ids) <= n:
        return 0.0
    seen, rep, total = set(), 0, 0
    for i in range(len(token_ids) - n + 1):
        g = tuple(token_ids[i : i + n])
        rep += g in seen
        seen.add(g)
        total += 1
    return rep / total
