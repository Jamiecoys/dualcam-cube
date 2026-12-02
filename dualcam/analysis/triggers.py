"""Common triggers in the written moves, to show them in brackets: sexy (R U R' U'), inverse sexy (U R U' R'),
sledgehammer (R' F R F'), hedgeslammer (F R' F' R), and their left-hand mirrors. A trigger done twice or more in a
row is one group with a count. Matched on the moves as written (the cuber's own frame), within one step.
"""

from __future__ import annotations

TRIGGERS = {
    "sexy": "R U R' U'",
    "inverse sexy": "U R U' R'",
    "sledgehammer": "R' F R F'",
    "hedgeslammer": "F R' F' R",
    "left sexy": "L' U' L U",
    "left inverse sexy": "U' L' U L",
    "left sledgehammer": "L F' L' F",
    "left hedgeslammer": "F' L F L'",
}
_PATTERNS = [(name, alg.split()) for name, alg in TRIGGERS.items()]


def find_triggers(events: list[dict], stages: list[dict]) -> list[dict]:
    """Groups of event indices: [{"start", "end" (inclusive), "name", "times"}], turns only, never across steps."""
    out: list[dict] = []
    prev_end = -float("inf")
    for st in stages:
        idx = [k for k, e in enumerate(events) if prev_end < e["t"] <= st["end_ms"] + 1 and e["kind"] != "rotation"]
        prev_end = st["end_ms"]
        toks = [events[k]["token"] for k in idx]
        i = 0
        while i < len(toks):
            hit = next((n for n, p in _PATTERNS if toks[i : i + len(p)] == p), None)
            if hit is None:
                i += 1
                continue
            n = len(TRIGGERS[hit].split())
            times = 1
            while toks[i + times * n : i + (times + 1) * n] == toks[i : i + n]:
                times += 1
            out.append({"start": idx[i], "end": idx[i + times * n - 1], "name": hit, "times": times})
            i += times * n
    return out
