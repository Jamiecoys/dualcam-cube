"""A decoded solve, analysed: the cuber's notation (holds from the cameras' orientation output), CFOP stages, and the
OLL / PLL cases by the cuber's own algs."""

from __future__ import annotations

import numpy as np

from dualcam.analysis.cases import name_oll, name_pll
from dualcam.analysis.cfop import FACES, OPPOSITE, _perm, split
from dualcam.decode.orientation import as_text, cuber_notation, hold_at, hold_spans, learn_camera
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


def holds_over_time(records: list[dict], hold: str, learn_from: tuple[float, float] | None) -> dict:
    """Each camera's rotation, learnt over `learn_from` (ms) where the cube was held in `hold`, else assumed facing the
    cuber; then the holds over time from every camera's frames."""
    cams = camera_orientations(records)
    ks = {}
    for c, samples in cams.items():
        k = None
        if learn_from is not None:
            lo, hi = learn_from
            k = learn_camera([o for t, o in samples if lo <= t < hi], hold)
        ks[c] = k if k is not None else FACING
    merged = sorted(((t, ks[c].T @ o) for c, samples in cams.items() for t, o in samples), key=lambda x: x[0])
    spans = hold_spans(merged, hold)
    return {"cameras": {c: k.round(3).tolist() for c, k in ks.items()}, "spans": spans}


def analyse(
    records: list[dict], solve_part: dict, start_colours: np.ndarray, hold: str, learn_from: tuple[float, float] | None
) -> dict:
    turns = face_turns(solve_part["moves"])
    holds = holds_over_time(records, hold, learn_from)
    spans = [s for s in holds["spans"] if s.end >= solve_part["start_ms"]] or holds["spans"][-1:]
    events = cuber_notation(turns, spans)
    stages = split(start_colours, turns, solve_start_ms=turns[0][1] if turns else None)
    out = {
        "cuber": as_text(events),
        "events": [{"t": e.t, "token": e.token, "kind": e.kind} for e in events],
        "hold_at_start": hold_at(spans, turns[0][1]) if turns else hold,
        "camera_rotations": holds["cameras"],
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
    return out
