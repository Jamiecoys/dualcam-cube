"""A solve looked at the way a coach would: what took the time, and what to work on, ranked by the time it would save.

Metrics follow what solve critiques and studies look at: pauses (look-ahead), recognition before each step, move
counts against targets and against the optimal cross, rotations, last-layer recognition and execution. Finer CFOP step
labels (XCross, several pairs at once, 2-look OLL / PLL, skips) after solution-analyzer's (MIT, see NOTICE).

Targets (rough, from published guidance; see docs/analysis.md): cross ≤ 8 moves, F2L about 30, a full CFOP solve
55–60 moves.
"""

from __future__ import annotations

import numpy as np

from dualcam.analysis.cfop import FACES, OPPOSITE, _perm, cross_solved, slots_solved

PAUSE_MS = 300.0  # stillness this long counts as a pause (camera motion)
GAP_MS = 500.0  # a gap this long between two turns counts as a pause (decoded moves)
CROSS_TARGET = 8
F2L_TARGET = 30
TOTAL_TARGET = 60
ROTATION_TARGET = 3
RECOGNITION_SLOW_MS = 900.0


def pauses(records: list[dict], cam: int | None, start_ms: float, end_ms: float) -> list[dict]:
    """Stretches of at least PAUSE_MS where camera `cam` saw nothing move, within the solve."""
    frames = [r for r in records if (cam is None or r["cam"] == cam) and start_ms <= r["t"] <= end_ms]
    frames.sort(key=lambda r: r["t"])
    out, run = [], None
    for r in frames:
        still = r.get("still") is True
        if still and run is None:
            run = r["t"]
        elif not still and run is not None:
            if r["t"] - run >= PAUSE_MS:
                out.append({"start": run, "end": r["t"], "ms": round(r["t"] - run, 1)})
            run = None
    if run is not None and frames and frames[-1]["t"] - run >= PAUSE_MS:
        out.append({"start": run, "end": frames[-1]["t"], "ms": round(frames[-1]["t"] - run, 1)})
    return out


def gaps(turn_times: list[float], stage_starts: list[float]) -> list[dict]:
    """Pauses from the decoded turns: gaps of at least GAP_MS between two turns of one step (the gap before a step's
    first turn is its recognition, counted apart). The hands keep moving while the cuber looks, so the cameras' motion
    does not tell pauses from turning; the turns' times do (to within a frame or two)."""
    starts = set(stage_starts)
    out = []
    for a, b in zip(turn_times, turn_times[1:], strict=False):
        if b - a >= GAP_MS and b not in starts:
            out.append({"start": a, "end": b, "ms": round(b - a, 1)})
    return out


def _ll_state(colours: np.ndarray, last: str) -> tuple[bool, bool, bool, bool]:
    """(edges oriented, all oriented, corners permuted, solved) of the last layer on face `last`."""
    k = FACES.index(last)
    face = colours[k * 9 : k * 9 + 9]
    top = colours[k * 9 + 4]
    edges_or = bool(all(face[i] == top for i in (1, 3, 5, 7)))
    oriented = bool(np.all(face == top))
    c = colours.reshape(6, 9)
    solved = bool(np.all(c == c[:, 4:5]))
    # corners permuted (up to a U turn): every side face's two last-layer corners share a colour
    corners = True
    for f in FACES:
        if f in (last, FACES[OPPOSITE[k]]):
            continue
        row = _row_towards(f, last)
        if c[FACES.index(f)][row[0]] != c[FACES.index(f)][row[2]]:
            corners = False
    return edges_or, oriented, corners, solved


def _row_towards(face: str, last: str) -> tuple[int, int, int]:
    """The three cells of side `face` in the layer next to face `last` (the side's last-layer row)."""
    from dualcam.cube.state import NORMAL, stickers

    n = NORMAL[last]
    k = FACES.index(face)
    return tuple(i for i in range(9) if sum(a * b for a, b in zip(stickers()[k * 9 + i][0], n, strict=True)) == 1)


def step_labels(start: np.ndarray, cfop: dict) -> dict:
    """Finer labels for the solve's steps: XCross, pairs done together, 2-look OLL / PLL, skips."""
    if not cfop.get("stages"):
        return {}
    face = cfop["cross_face"]
    last = FACES[OPPOSITE[FACES.index(face)]]
    state = start.copy()
    labels: dict[str, str] = {}
    for st in cfop["stages"]:
        before = state.copy()
        seen_eo = seen_cp = False
        for tok in st["moves"]:
            state = state[_perm(tok)]
            eo, oriented, cp, solved = _ll_state(state, last)
            if st["name"] == "OLL" and eo and not oriented:
                seen_eo = True
            if st["name"] == "PLL" and cp and not solved:
                seen_cp = True
        name = st["name"]
        if not st["moves"]:
            labels[name] = f"{name} skip" if name in ("OLL", "PLL") else f"{name} (done with the step before)"
        elif name == "cross" and slots_solved(state, face) > 0 and cross_solved(state, face):
            labels[name] = "X" * slots_solved(state, face) + "Cross"
        elif name == "OLL":
            labels[name] = "2-look OLL (edges, then corners)" if seen_eo and not _ll_state(before, last)[0] else "OLL"
        elif name == "PLL":
            labels[name] = "2-look PLL (corners, then edges)" if seen_cp and not _ll_state(before, last)[2] else "PLL"
        else:
            labels[name] = name
    return labels


def coach_solve(analysis: dict, pause_list: list[dict], total_ms: float | None = None) -> dict:
    """Metrics and ranked tips for one analysed solve (`analysis` as written by analysis.solve.analyse)."""
    cfop = analysis["cfop"]
    stages = cfop["stages"]
    total = total_ms or cfop.get("total_ms") or 0.0
    moves = cfop.get("moves", 0)
    rotations = sum(1 for e in analysis.get("events", []) if e["kind"] == "rotation")
    paused = sum(p["ms"] for p in pause_list)

    def stage_of(t: float) -> str | None:
        prev_end = stages[0]["start_ms"] - stages[0]["recognition_ms"] if stages else 0
        for st in stages:
            if prev_end <= t <= st["end_ms"]:
                return st["name"]
            prev_end = st["end_ms"]
        return None

    per_stage: dict[str, float] = {}
    for p in pause_list:
        s = stage_of((p["start"] + p["end"]) / 2)
        if s:
            per_stage[s] = per_stage.get(s, 0.0) + p["ms"]
    f2l = [s for s in stages if s["name"].startswith("F2L")]
    f2l_moves = sum(len(s["moves"]) for s in f2l)
    f2l_ms = sum(s["time_ms"] for s in f2l)
    f2l_paused = sum(v for k, v in per_stage.items() if k.startswith("F2L"))
    execution_ms = max(1.0, total - sum(s["recognition_ms"] for s in stages) - paused)
    metrics = {
        "total_ms": total,
        "moves": moves,
        "tps": moves / total * 1000 if total else 0.0,
        "execution_tps": moves / execution_ms * 1000,
        "rotations": rotations,
        "paused_ms": round(paused, 1),
        "pauses": len(pause_list),
        "pause_by_stage": per_stage,
        "f2l_moves": f2l_moves,
        "f2l_ms": f2l_ms,
        "f2l_paused_ms": round(f2l_paused, 1),
        "no_pause_ms": round(total - paused, 1),
    }
    sec_per_move = (execution_ms / moves) if moves else 0.0
    tips = []

    def tip(area: str, text: str, saves_ms: float, drill: str) -> None:
        if saves_ms > 50:
            tips.append({"area": area, "text": text, "saves_ms": round(saves_ms), "drill": drill})

    cross = analysis.get("cross") or {}
    if cross.get("your_moves") is not None and cross.get("optimal_moves") is not None:
        extra = cross["your_moves"] - cross["optimal_moves"]
        if extra >= 2:
            tip(
                "Cross",
                f"Your cross took {cross['your_moves']} moves; the shortest {cross['colour']} cross was "
                f"{cross['optimal_moves']} ({cross['optimal']}).",
                extra * sec_per_move,
                "Plan the whole cross in inspection; check it against the optimal one afterwards.",
            )
        better = [c for c, n in cross.get("by_colour", {}).items() if n < cross["optimal_moves"]]
        if better:
            tip(
                "Cross",
                f"A shorter cross was possible on {', '.join(better)}: worth it only if you are colour neutral.",
                sec_per_move,
                "Practise crosses on a second colour.",
            )
    cross_paused = per_stage.get("cross", 0.0)
    if cross_paused > 500:
        tip(
            "Cross",
            f"{cross_paused / 1000:.1f} s of pauses during the cross.",
            cross_paused * 0.8,
            "Plan the whole cross in inspection, then turn it without stopping.",
        )
    if stages and stages[0]["name"] == "cross" and stages[0]["recognition_ms"] > 600:
        tip(
            "Cross",
            f"{stages[0]['recognition_ms'] / 1000:.1f} s before the first turn.",
            stages[0]["recognition_ms"] - 300,
            "Finish planning in inspection, and start turning as the timer starts.",
        )
    if f2l_paused > 500:
        n = sum(1 for p in pause_list if (stage_of((p["start"] + p["end"]) / 2) or "").startswith("F2L"))
        tip(
            "F2L look-ahead",
            f"{f2l_paused / 1000:.1f} s of F2L was spent paused ({n} pauses).",
            f2l_paused * 0.7,
            "Slow F2L down so you never stop: find the next pair while inserting this one.",
        )
    slow_pairs = [s for s in f2l if s["recognition_ms"] > 700]
    if slow_pairs:
        tip(
            "F2L look-ahead",
            "Slow starts on "
            + ", ".join(f"{s['name']} ({s['recognition_ms'] / 1000:.1f} s)" for s in slow_pairs)
            + ".",
            sum(s["recognition_ms"] - 300 for s in slow_pairs),
            "Look for the next pair's pieces during the insertion before.",
        )
    if f2l_moves > F2L_TARGET + 5:
        tip(
            "F2L efficiency",
            f"F2L took {f2l_moves} moves (a common target is about {F2L_TARGET}).",
            (f2l_moves - F2L_TARGET) * sec_per_move,
            "Learn the efficient inserts for your common cases; avoid pulling pairs out twice.",
        )
    if rotations > ROTATION_TARGET:
        tip(
            "Rotations",
            f"{rotations} cube rotations.",
            (rotations - ROTATION_TARGET) * 250,
            "Solve back slots without rotating (d moves, back-slot inserts).",
        )
    for name in ("OLL", "PLL"):
        st = next((s for s in stages if s["name"] == name), None)
        case = analysis.get(f"{name.lower()}_case")
        if st and st["moves"] and st["recognition_ms"] > RECOGNITION_SLOW_MS:
            tip(
                name,
                f"{st['recognition_ms'] / 1000:.1f} s to recognise {name}{f' ({case})' if case else ''}.",
                st["recognition_ms"] - 500,
                f"Drill {name} recognition{f' for {case}' if case else ''}.",
            )
    tips.sort(key=lambda t: -t["saves_ms"])
    return {"metrics": metrics, "tips": tips}
