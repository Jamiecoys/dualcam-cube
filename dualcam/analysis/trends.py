"""Across solves: averages, where the time goes, each step and each OLL / PLL case, and what to work on overall."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def solve_rows(root: Path) -> list[dict]:
    """One row per analysed solve, oldest first."""
    rows = []
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        f = p / "moves.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        a = d.get("analysis")
        if not a or not a.get("cfop", {}).get("stages"):
            continue
        meta = json.loads((p / "session.json").read_text())
        if meta.get("invalid"):
            continue  # marked invalid by the cuber: in no statistic
        timer = meta.get("timer") or {}
        timed = "start" in timer and "stop" in timer
        total = (timer["stop"] - timer["start"]) if timed else a["cfop"]["total_ms"]
        if meta.get("penalty") == "+2":
            total += 2000
        rows.append({"id": p.name, "total_ms": total, "dnf": meta.get("penalty") == "DNF", "timed": timed, "a": a})
    return rows


def summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["dnf"]]
    if not ok:
        return {"solves": len(rows)}
    stage_names = ["cross", "F2L 1", "F2L 2", "F2L 3", "F2L 4", "OLL", "PLL"]
    per_stage = {n: defaultdict(list) for n in stage_names}
    cases = {"OLL": defaultdict(list), "PLL": defaultdict(list)}
    tips = defaultdict(lambda: {"saves_ms": 0.0, "count": 0, "drill": ""})
    two_look = {"OLL": 0, "PLL": 0}
    for r in ok:
        a = r["a"]
        for st in a["cfop"]["stages"]:
            if st["name"] in per_stage:
                d = per_stage[st["name"]]
                d["time"].append(st["time_ms"])
                d["look"].append(st["recognition_ms"])
                d["moves"].append(len(st["moves"]))
            if st["name"] in cases and st["moves"]:
                name = a.get(f"{st['name'].lower()}_case") or "not recognised"
                cases[st["name"]][name].append(
                    {
                        "look": st["recognition_ms"],
                        "exec": st["time_ms"] - st["recognition_ms"],
                        "moves": len(st["moves"]),
                        "id": r["id"],
                    }
                )
        for step, label in (a.get("step_labels") or {}).items():
            if step in two_look and label.startswith("2-look"):
                two_look[step] += 1
        for t in (a.get("coach") or {}).get("tips", []):
            tips[t["area"]]["saves_ms"] += t["saves_ms"]
            tips[t["area"]]["count"] += 1
            tips[t["area"]]["drill"] = t["drill"]
    n = len(ok)
    mean = lambda xs: float(np.mean(xs)) if xs else None  # noqa: E731
    metrics = [r["a"].get("coach", {}).get("metrics", {}) for r in ok]
    looks = [sum(st["recognition_ms"] for st in r["a"]["cfop"]["stages"]) for r in ok]
    paused = [m.get("paused_ms", 0.0) for m in metrics]
    totals = [r["total_ms"] for r in ok]
    return {
        "solves": len(rows),
        "mean_ms": mean(totals),
        "best_ms": min(totals),
        "mean_moves": mean([r["a"]["cfop"]["moves"] for r in ok]),
        "mean_tps": mean([r["a"]["cfop"]["moves"] / r["total_ms"] * 1000 for r in ok if r["total_ms"]]),
        "time_split": {
            "looking": mean(looks),
            "paused": mean(paused),
            "turning": mean([t - lk - p for t, lk, p in zip(totals, looks, paused, strict=True)]),
        },
        "stages": {
            k: {"time": mean(v["time"]), "look": mean(v["look"]), "moves": mean(v["moves"]), "n": len(v["time"])}
            for k, v in per_stage.items()
            if v["time"]
        },
        "cases": {
            step: sorted(
                (
                    {
                        "case": c,
                        "n": len(v),
                        "look": mean([x["look"] for x in v]),
                        "exec": mean([x["exec"] for x in v]),
                        "moves": mean([x["moves"] for x in v]),
                        "solves": [x["id"] for x in v],
                    }
                    for c, v in d.items()
                ),
                key=lambda x: -(x["look"] + x["exec"]),
            )
            for step, d in cases.items()
        },
        "two_look": two_look,
        "tips": sorted(
            (
                {"area": k, "saves_ms_per_solve": v["saves_ms"] / n, "in_solves": v["count"], "drill": v["drill"]}
                for k, v in tips.items()
            ),
            key=lambda x: -x["saves_ms_per_solve"],
        ),
        "history": [{"id": r["id"], "ms": None if r["dnf"] else r["total_ms"], "timed": r["timed"]} for r in rows],
    }
