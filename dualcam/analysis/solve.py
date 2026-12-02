"""A decoded solve, analysed: the cuber's notation (holds from the cameras' orientation output), CFOP stages, and the
OLL / PLL cases by the cuber's own algs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dualcam.analysis.cases import name_oll, name_pll
from dualcam.analysis.cfop import FACES, OPPOSITE, _perm, split
from dualcam.cube.state import Cube
from dualcam.decode.orientation import as_text, cuber_notation, hold_at, hold_spans, learn_camera, rotation_between
from dualcam.decode.sequences import MOVES, token_name, tokens

# A camera facing the cuber (the laptop's): the cuber's right is the camera's left, the cuber's front faces it
FACING = np.array([[-1.0, 0, 0], [0, 1, 0], [0, 0, -1]])


def face_turns(moves: list[dict]) -> list[tuple[str, float]]:
    """Decoded moves (faces by colour, slices as M E S) → face turns, a slice's two faces at the same time."""
    by_name = {token_name(t): t for t in range(len(tokens()))}
    out = []
    for m in moves:
        for x in tokens()[by_name[m["token"]]]:
            out.append((MOVES[x], m["t"]))
    return out


def camera_orientations(records: list[dict]) -> dict[int, list[tuple[float, np.ndarray]]]:
    """Per camera, (t, O) for frames whose reading was used (a face read): the orientation is then trustworthy."""
    out: dict[int, list[tuple[float, np.ndarray]]] = {}
    for r in records:
        o = (r.get("out") or {}).get("orientation")
        if o is None or not r["faces"]:
            continue
        out.setdefault(r["cam"], []).append((r["t"], np.asarray(o, float).reshape(3, 3)))
    return out


def holds_over_time(
    records: list[dict], hold: str, learn_from: tuple[float, float] | None, saved: dict[int, np.ndarray] | None = None
) -> dict:
    """Each camera's rotation, learnt over `learn_from` (ms) where the cube was held in `hold` (else assumed facing the
    cuber); the camera whose orientation fits the known hold most consistently there drives the holds, the other only
    fills stretches the first does not see (300 ms or more)."""
    from dualcam.decode.orientation import ACCEPT, snap

    cams = camera_orientations(records)
    ks, quality = {}, {}
    for c, samples in cams.items():
        k = None
        if learn_from is not None:
            lo, hi = learn_from
            known = [o for t, o in samples if lo <= t < hi]
            k = learn_camera(known, hold)
            if k is not None:
                quality[c] = float(np.mean([snap(k.T @ o)[1] < ACCEPT for o in known]))
        if k is None and saved and c in saved:  # no scramble footage: the camera's saved calibration
            k = saved[c]
            quality[c] = float(np.mean([snap(k.T @ o)[1] < ACCEPT for _, o in samples])) if samples else 0.0
        ks[c] = k if k is not None else FACING
        quality.setdefault(c, 0.0)
    order = sorted(cams, key=lambda c: (-quality[c], c))
    primary = order[0] if order else None
    merged: list[tuple[float, np.ndarray]] = []
    if primary is not None:
        mine = [(t, ks[primary].T @ o) for t, o in cams[primary]]
        times = np.array([t for t, _ in mine])
        merged = list(mine)
        for c in order[1:]:
            for t, o in cams[c]:
                near = times.size and np.min(np.abs(times - t)) < 300
                if not near:
                    merged.append((t, ks[c].T @ o))
        merged.sort(key=lambda x: x[0])
    spans = hold_spans(merged, hold)
    return {
        "cameras": {c: k.round(3).tolist() for c, k in ks.items()},
        "spans": spans,
        "primary": primary,
        "quality": quality,
    }


MERGE_PAUSE_MS = 250.0  # same-layer turns this far apart are not merged into one (R' R' stays two turns)


def simplify_timed(turns: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Face turns with times, merged as notation.simplify merges them (same layer across moves on one axis, which
    commute): a merged turn takes the later time; turns that cancel go; turns a pause apart stay apart."""
    axis = {"U": 0, "D": 0, "R": 1, "L": 1, "F": 2, "B": 2}
    q = {"": 1, "2": 2, "'": 3}
    out: list[list] = []  # [face, quarter turns, t]
    for tok, t in turns:
        f, n = tok[0], q[tok[1:]]
        k = len(out) - 1
        while k >= 0 and axis[out[k][0]] == axis[f] and out[k][0] != f:
            k -= 1
        # Two turns of one layer a pause apart are two actions (the end of one alg, the start of the next: R' | R'),
        # kept apart so a step can end between them; a turn and its undo cancel whatever the pause
        apart = k >= 0 and t - out[k][2] >= MERGE_PAUSE_MS and (out[k][1] + n) % 4 != 0
        if k >= 0 and out[k][0] == f and axis[out[k][0]] == axis[f] and not apart:
            out[k][1] = (out[k][1] + n) % 4
            out[k][2] = t
            if out[k][1] == 0:
                del out[k]
        else:
            out.append([f, n, t])
    return [(f + {1: "", 2: "2", 3: "'"}[n], t) for f, n, t in out]


def _stage_cases(start_colours: np.ndarray, stages: dict) -> tuple[str | None, str | None]:
    if not stages.get("cross_face"):
        return None, None
    last = FACES[OPPOSITE[FACES.index(stages["cross_face"])]]
    state = start_colours.copy()
    names: dict[str, str | None] = {}
    for st in stages["stages"]:
        if st["name"] in ("OLL", "PLL"):
            names[st["name"]] = (name_oll if st["name"] == "OLL" else name_pll)(state, last)
        for tok in st["moves"]:
            state = state[_perm(tok)]
    return names.get("OLL"), names.get("PLL")


def _simplify_by_stage(raw: list[tuple[str, float]], raw_stages: dict) -> list[tuple[str, float]]:
    """Simplify moves inside each CFOP stage independently so cancellations never erase a stage boundary."""
    out: list[tuple[str, float]] = []
    pos = 0
    for st in raw_stages["stages"]:
        n = len(st["moves"])
        out.extend(simplify_timed(raw[pos : pos + n]))
        pos += n
    if pos < len(raw):
        out.extend(simplify_timed(raw[pos:]))
    return out


def analyse(
    records: list[dict],
    solve_part: dict,
    start_colours: np.ndarray,
    hold: str,
    learn_from: tuple[float, float] | None,
    scramble: str = "",
    saved: dict[int, np.ndarray] | None = None,
    extra_algs: dict | None = None,
    fronts: dict[str, int] | None = None,
    f2l_root: Path | None = None,
) -> dict:
    """`fronts`: per step name, the colour the cuber set as their front for it (from the solves page)."""
    raw = face_turns(solve_part["moves"])
    turns = simplify_timed(raw)
    stages = split(start_colours, turns, solve_start_ms=turns[0][1] if turns else None)
    # Double-check when OLL or PLL looks missing/skipped: global simplify_timed can cancel the last move of one
    # stage against the first move of the next (e.g. B' | B between OLL and PLL), erasing the boundary state.
    simp_oll, simp_pll = _stage_cases(start_colours, stages)
    if simp_oll in (None, "skip") or simp_pll in (None, "skip"):
        raw_stages = split(start_colours, raw, solve_start_ms=raw[0][1] if raw else None)
        raw_oll, raw_pll = _stage_cases(start_colours, raw_stages)
        rescued_oll = simp_oll in (None, "skip") and raw_oll not in (None, "skip")
        rescued_pll = simp_pll in (None, "skip") and raw_pll not in (None, "skip")
        if rescued_oll or rescued_pll:
            turns = _simplify_by_stage(raw, raw_stages)
            stages = split(start_colours, turns, solve_start_ms=turns[0][1] if turns else None)
    holds = holds_over_time(records, hold, learn_from, saved)
    spans = [s for s in holds["spans"] if s.end >= solve_part["start_ms"]] or holds["spans"][-1:]
    events = cuber_notation(turns, spans)
    pll_found = None
    if stages.get("cross_face"):
        from dualcam.analysis.lastlayer import pll_in_oll

        # a PLL alg of the cuber's whole inside the OLL step (a misread turn kept the top from showing oriented)
        last_face = FACES[OPPOSITE[FACES.index(stages["cross_face"])]]
        pll_found = pll_in_oll(stages["stages"], turns, last_face, extra_algs)
    # The replay: the scramble in its hold, the rotation to the first hold of the solve, then the moves as written.
    # It must end solved, whatever the holds found: checked here on the cube model (which matches cubing.js)
    inspection = rotation_between(hold, spans[0].hold) if spans else ""
    written = " ".join(e.token for e in events)
    out = {
        "cuber": as_text(events),
        "inspection": inspection,
        "replay_solves": Cube.solved().apply(f"{hold} {scramble} {inspection} {written}").is_solved(),
        "events": [{"t": e.t, "token": e.token, "kind": e.kind} for e in events],
        "hold_at_start": hold_at(spans, turns[0][1]) if turns else hold,
        "camera_rotations": holds["cameras"],
        "orientation_camera": holds["primary"],
        "calibration_source": "this recording's scramble" if learn_from else "saved" if saved else "assumed",
        "orientation_quality": holds["quality"],
        "cfop": stages,
    }
    if stages.get("cross_face"):
        last = FACES[OPPOSITE[FACES.index(stages["cross_face"])]]
        state = start_colours.copy()
        names = {}
        for st in stages["stages"]:
            if st["name"] in ("OLL", "PLL"):
                names[st["name"]] = (name_oll if st["name"] == "OLL" else name_pll)(state, last)
            for tok in st["moves"]:
                state = state[_perm(tok)]
        out["oll_case"], out["pll_case"] = names.get("OLL"), names.get("PLL")
        if pll_found:
            out["pll_case"] = pll_found["case"]
            out["pll_from_alg"] = True
        out["cross"] = cross_summary(start_colours, stages, spans, turns)
        from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS
        from dualcam.analysis.cfop import COLOUR_NAMES
        from dualcam.analysis.frame import check, rewrite
        from dualcam.analysis.view import cuber_view

        # The moves as the cuber faces the cube (the cameras' front can be off by a turn): cross colour down, each
        # step in the hold its moves fit (a last-layer step: where it reads as the cuber's alg)
        cross_i = COLOUR_NAMES.index(stages["cross_colour"])
        mine = {
            "OLL": [a for n, a in OLL_ALGS.items()]
            + [a for v in (extra_algs or {}).get("OLL", {}).values() for a in v],
            "PLL": [a for n, a in PLL_ALGS.items()]
            + [a for v in (extra_algs or {}).get("PLL", {}).values() for a in v],
        }
        setup = f"{hold} {scramble} {inspection}"
        rw = rewrite(setup, out["events"], stages["stages"], cross_i, mine, fronts)
        rewritten = check(setup, rw["start"], rw["events"])
        if rewritten:
            inspection = f"{inspection} {rw['start']}".strip()
            out["inspection"] = inspection
            out["events"] = rw["events"]
            out["cuber"] = " ".join(e["token"] for e in rw["events"])
            out["step_fronts"] = rw["fronts"]

        # the replay as the cuber sees it: cross colour on the bottom, their front in front
        out["view"] = cuber_view(f"{hold} {scramble} {inspection}", out["events"], cross_i, rewritten)
        if rewritten:
            # F2L advice: the cuber's known solutions (data/f2l_algs.json) tried on each pair as it was
            from dualcam.analysis.f2l_advice import advise, library

            lib = library(f2l_root) if f2l_root is not None else ()
            if lib:
                out["f2l_advice"] = advise(
                    f"{hold} {scramble} {inspection}", out["events"], stages["stages"], lib, COLOUR_NAMES
                )
        from dualcam.analysis.triggers import find_triggers

        out["triggers"] = find_triggers(out["events"], stages["stages"])
        out["stage_details"] = stage_details(start_colours, stages)
        from dualcam.analysis.coach import step_labels

        out["step_labels"] = step_labels(start_colours, stages)
        from dualcam.analysis.lastlayer import last_layer

        out["last_layer"] = last_layer(start_colours, stages, turns, extra_algs)
        if pll_found:
            # the states around it are off by the misread turn: the PLL is the alg found, as the cuber did it
            out["step_labels"]["PLL"] = "PLL"
            out["last_layer"]["PLL"] = {
                "two_look": False,
                "looks": [
                    {
                        "case": pll_found["case"],
                        "alg": pll_found["alg"],
                        "verdict": "clean",
                        "text": "your alg (found in the moves: the cameras misread a turn just before it)",
                        "part": "PLL",
                        "turns": len(next(s for s in stages["stages"] if s["name"] == "PLL")["moves"]),
                    }
                ],
            }
        from dualcam.analysis.coach import coach_solve, gaps

        pause_list = gaps([t for _, t in turns], [st["start_ms"] for st in stages["stages"] if st["moves"]])
        out["pauses"] = pause_list
        out["coach"] = coach_solve(out, pause_list)
    return out


def cross_summary(start: np.ndarray, stages: dict, spans, turns) -> dict:
    """The cross as done against the shortest possible, for its colour and for every colour (colour neutrality)."""
    from dualcam.analysis.cfop import COLOUR_NAMES
    from dualcam.analysis.cross import cross_report, optimal_cross
    from dualcam.decode.orientation import to_cuber

    colour = COLOUR_NAMES.index(stages["cross_colour"])
    done = next((len(st["moves"]) for st in stages["stages"] if st["name"] == "cross"), None)
    hold = hold_at(spans, turns[0][1]) if turns else ""
    best = optimal_cross(start, colour)
    return {
        "colour": stages["cross_colour"],
        "your_moves": done,
        "optimal_moves": len(best),
        "optimal": " ".join(to_cuber(t, hold) for t in best),
        "by_colour": cross_report(start),
    }


# cubing.js piece order, for the replay's sticker masks (pieces named by their solved place, white U / green F)
EDGE_ORDER = ["UF", "UR", "UB", "UL", "DF", "DR", "DB", "DL", "FR", "FL", "BR", "BL"]
CORNER_ORDER = ["UFR", "URB", "UBL", "ULF", "DRF", "DFL", "DLB", "DBR"]
COLOUR_NAMES = ["white", "red", "green", "yellow", "orange", "blue"]


def _piece_name(colours: set[int], order: list[str]) -> str:
    """A piece by its colours (centres' frame: colour k is face URFDLB[k] when solved) → its cubing.js name."""
    letters = {"URFDLB"[c] for c in colours}
    return next(n for n in order if set(n) == letters)


def _solved_slots(state: np.ndarray, face: str) -> set[frozenset[int]]:
    """The F2L slots solved around the cross on `face`, each as the colours of its two side faces."""
    from dualcam.analysis.cfop import _adjacent, _cubie_slots

    out = set()
    sides = _adjacent(face)
    for i, a in enumerate(sides):
        for b in sides[i + 1 :]:
            if OPPOSITE[FACES.index(a)] == FACES.index(b):
                continue
            pieces = [(face, a, b), (a, b)]
            if all(
                state[s] == state[FACES.index(f) * 9 + 4]
                for cubie in pieces
                for s, f in zip(_cubie_slots(cubie), cubie, strict=True)
            ):
                out.add(frozenset({FACES.index(a), FACES.index(b)}))
    return out


def stage_details(start: np.ndarray, cfop: dict) -> list[dict]:
    """Per stage, what it worked on, for the replay: a title ("F2L 2 · red–green pair") and a sticker mask that
    highlights the pieces it solved, dims those already solved, and greys the rest."""
    if not cfop.get("stages"):
        return []
    cross = FACES.index(cfop["cross_face"])
    last = OPPOSITE[cross]
    cross_edges = {_piece_name({cross, s}, EDGE_ORDER) for s in range(6) if s not in (cross, last)}
    ll_edges = {_piece_name({last, s}, EDGE_ORDER) for s in range(6) if s not in (cross, last)}
    ll_corners = {n for n in CORNER_ORDER if "URFDLB"[last] in n}
    state = start.copy()
    solved_e, solved_c = set(), set()
    out = []
    for st in cfop["stages"]:
        before = _solved_slots(state, cfop["cross_face"])
        for tok in st["moves"]:
            state = state[_perm(tok)]
        title, focus_e, focus_c = st["name"], set(), set()
        if st["name"] == "cross":
            focus_e = set(cross_edges)
            title = f"Cross · {COLOUR_NAMES[cross]}"
        elif st["name"].startswith("F2L"):
            new = _solved_slots(state, cfop["cross_face"]) - before
            for slot in new:
                a, b = sorted(slot)
                focus_e.add(_piece_name({a, b}, EDGE_ORDER))
                focus_c.add(_piece_name({cross, a, b}, CORNER_ORDER))
            names = " + ".join(f"{COLOUR_NAMES[min(s)]}–{COLOUR_NAMES[max(s)]}" for s in new)
            title = f"{st['name']} · {names} pair" if names else st["name"]
        else:
            focus_e, focus_c = set(ll_edges), set(ll_corners)
            title = st["name"]

        def mask(order, focus, solved):
            return "".join("-" if n in focus else "D" if n in solved else "I" for n in order)

        out.append(
            {
                "name": st["name"],
                "title": title,
                "mask": f"EDGES:{mask(EDGE_ORDER, focus_e, solved_e)},"
                f"CORNERS:{mask(CORNER_ORDER, focus_c, solved_c)},CENTERS:------",
            }
        )
        solved_e |= focus_e
        solved_c |= focus_c
    return out
