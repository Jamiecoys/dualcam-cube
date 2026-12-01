"""The case library: every OLL and PLL case of the cuber's algs, with how each went in real solves (how often it came
up, recognition and execution times, 2-look, whether the alg was done cleanly) and in practice (the trainer)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def case_library(rows: list[dict], practice: list[dict] | None = None) -> dict:
    """`rows`: solve rows (trends.solve_rows); `practice`: trainer results ({kind, case, mode, ms, ok}: mode
    "recognition" (naming the case from its picture) or "execution" (doing the alg, timed))."""
    seen: dict[str, dict[str, list[dict]]] = {"OLL": defaultdict(list), "PLL": defaultdict(list)}
    for r in rows:
        if r.get("dnf"):
            continue
        a = r["a"]
        ll = a.get("last_layer") or {}
        for st in a["cfop"]["stages"]:
            step = st["name"]
            if step not in seen or not st["moves"]:
                continue
            case = a.get(f"{step.lower()}_case")
            if not case or case == "skip":
                continue
            info = ll.get(step) or {}
            looks = info.get("looks") or []
            seen[step][case].append(
                {
                    "id": r["id"],
                    "look": st["recognition_ms"],
                    "exec": st["time_ms"] - st["recognition_ms"],
                    "two_look": bool(info.get("two_look")),
                    "verdict": looks[0]["verdict"] if len(looks) == 1 else None,
                }
            )
    drills: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in practice or []:
        drills[(p["kind"].upper(), p["case"])].append(p)
    out = {}
    for step, algs in (("OLL", OLL_ALGS), ("PLL", PLL_ALGS)):
        cases = []
        for name, alg in algs.items():
            v = seen[step].get(name, [])
            d = drills.get((step, name), [])
            rec = [x["ms"] for x in d if x.get("mode") == "recognition" and x.get("ok")]
            exe = [x["ms"] for x in d if x.get("mode") == "execution" and x.get("ok", True)]
            tries = [x for x in d if x.get("mode") == "recognition"]
            verdicts = defaultdict(int)
            for x in v:
                if x["verdict"]:
                    verdicts[x["verdict"]] += 1
            cases.append(
                {
                    "case": name,
                    "alg": alg,
                    "n": len(v),
                    "look": _mean([x["look"] for x in v]),
                    "exec": _mean([x["exec"] for x in v if not x["two_look"]]),
                    "best": min((x["look"] + x["exec"] for x in v), default=None),
                    "two_look": sum(x["two_look"] for x in v),
                    "verdicts": dict(verdicts),
                    "solves": [x["id"] for x in v],
                    "practice": {
                        "n": len(d),
                        "named": len(tries),
                        "named_right": len(rec),
                        "look": _mean(rec),
                        "exec": _mean(exe),
                        "best_exec": min(exe, default=None),
                    },
                }
            )
        out[step] = cases
    return out


def practice_log(root: Path) -> Path:
    """Where the trainer's results are kept (one JSON line per attempt), next to the sessions."""
    return root.parent / "practice.jsonl"


def setup_for(kind: str, case: str, auf: str = "") -> str | None:
    """Face turns that make the case from solved, held yellow top / green front (rotations worked out of the alg),
    then a U turn so the case does not always show the same way."""
    from dualcam.analysis.lastlayer import face_turns_of
    from dualcam.cube.notation import format_alg, invert, simplify

    algs = OLL_ALGS if kind.upper() == "OLL" else PLL_ALGS if kind.upper() == "PLL" else {}
    if case not in algs:
        return None
    inverse = format_alg(invert(algs[case].replace("’", "'")))
    turns = " ".join(f + {1: "", 2: "2", 3: "'"}[n] for f, n in face_turns_of(inverse))
    return format_alg(simplify(f"{turns} {auf}"))


def add_practice(root: Path, entry: dict) -> dict:
    """Validate and append one trainer result."""
    kind = str(entry.get("kind", "")).upper()
    case = str(entry.get("case", ""))
    mode = entry.get("mode")
    algs = OLL_ALGS if kind == "OLL" else PLL_ALGS if kind == "PLL" else None
    if algs is None or case not in algs or mode not in ("recognition", "execution"):
        raise ValueError("unknown case or mode")
    ms = float(entry.get("ms", -1))
    if not 0 < ms < 120_000:
        raise ValueError("time out of range")
    row = {"kind": kind, "case": case, "mode": mode, "ms": round(ms, 1), "ok": bool(entry.get("ok", True))}
    if mode == "recognition":
        row["answer"] = str(entry.get("answer", ""))[:80]
    import time

    row["at"] = round(time.time(), 3)
    path = practice_log(root)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def read_practice(root: Path) -> list[dict]:
    path = practice_log(root)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
