"""A solve split into CFOP stages by simulating it: cross, the four F2L pairs, OLL, PLL. For each stage: its moves,
time, turns per second, and the recognition time (the pause before its first move).

Works in the centres' frame (faces named by centre colour), so the cross colour is found, not assumed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from dualcam.cube.state import NORMAL, Cube, stickers

FACES = "URFDLB"
COLOUR_NAMES = ["white", "red", "green", "yellow", "orange", "blue"]
OPPOSITE = {0: 3, 1: 4, 2: 5, 3: 0, 4: 1, 5: 2}


def _slot_index() -> dict:
    return {s: k for k, s in enumerate(stickers())}


def _cubie_slots(faces: tuple[str, ...]) -> list[int]:
    """Sticker slots of the cubie touching the given faces (one sticker per face)."""
    index = _slot_index()
    pos = tuple(sum(NORMAL[f][i] for f in faces) for i in range(3))
    return [index[(pos, NORMAL[f])] for f in faces]


def _adjacent(face: str) -> list[str]:
    n = NORMAL[face]
    return [f for f in FACES if f != face and NORMAL[f] != tuple(-x for x in n)]


def cross_solved(colours: np.ndarray, face: str) -> bool:
    """The four edges around `face` in place: each sticker matches its face's centre colour."""
    for side in _adjacent(face):
        for s, f in zip(_cubie_slots((face, side)), (face, side), strict=True):
            if colours[s] != colours[FACES.index(f) * 9 + 4]:
                return False
    return True


def slots_solved(colours: np.ndarray, face: str) -> int:
    """F2L slots solved around the cross on `face`: corner and middle-layer edge in place."""
    sides = _adjacent(face)
    count = 0
    for i, a in enumerate(sides):
        for b in sides[i + 1 :]:
            if NORMAL[a] == tuple(-x for x in NORMAL[b]):
                continue  # opposite sides share no slot
            pieces = [(face, a, b), (a, b)]
            ok = all(
                colours[s] == colours[FACES.index(f) * 9 + 4]
                for cubie in pieces
                for s, f in zip(_cubie_slots(cubie), cubie, strict=True)
            )
            count += ok
    return count


def last_face_oriented(colours: np.ndarray, face: str) -> bool:
    k = FACES.index(face)
    return bool(np.all(colours[k * 9 : k * 9 + 9] == colours[k * 9 + 4]))


@dataclass
class Stage:
    name: str
    moves: list[str]
    start_ms: float  # first move
    end_ms: float  # last move
    recognition_ms: float  # pause before the first move
    time_ms: float  # from the end of the stage before to the end of this one
    tps: float  # moves per second while turning (first to last move)


def split(start: np.ndarray, moves: list[tuple[str, float]], solve_start_ms: float | None = None) -> dict:
    """Stages of a solve from `start` (54 colours) and its timed face turns [(token, t_ms)]. The solve starts at
    `solve_start_ms` (default: the first move)."""
    if not moves:
        return {"cross_colour": None, "stages": [], "solved": bool(Cube(np.arange(54)).is_solved())}
    states = [start.copy()]
    cube_colours = start.copy()
    for token, _ in moves:
        cube_colours = cube_colours[_perm(token)]
        states.append(cube_colours)
    # Cross colour: the one whose cross is done first
    firsts = {}
    for f in FACES:
        for i, s in enumerate(states):
            if cross_solved(s, f):
                firsts[f] = i
                break
    if not firsts:
        return {"cross_colour": None, "stages": [], "solved": False}
    # Ties (several crosses done at once, e.g. a last-layer-only case): the one whose F2L completes first
    earliest = min(firsts.values())

    def f2l_done(f: str) -> int:
        return next(
            (
                i
                for i in range(firsts[f], len(states))
                if cross_solved(states[i], f) and slots_solved(states[i], f) == 4
            ),
            len(states),
        )

    face = min((f for f in firsts if firsts[f] == earliest), key=lambda f: (f2l_done(f), FACES.index(f)))
    last = FACES[OPPOSITE[FACES.index(face)]]
    marks = [("cross", firsts[face])]
    done_pairs = 0
    i = firsts[face]
    for i in range(firsts[face], len(states)):
        s = states[i]
        if not cross_solved(s, face):
            continue
        n = slots_solved(s, face)
        while done_pairs < n and done_pairs < 4:
            done_pairs += 1
            marks.append((f"F2L {done_pairs}", i))
        if done_pairs == 4:
            break
    oll_at = next(
        (
            j
            for j in range(i, len(states))
            if done_pairs == 4
            and slots_solved(states[j], face) == 4
            and cross_solved(states[j], face)
            and last_face_oriented(states[j], last)
        ),
        None,
    )
    if oll_at is not None:
        marks.append(("OLL", oll_at))
        pll_at = next((j for j in range(oll_at, len(states)) if _solved(states[j])), None)
        if pll_at is not None:
            marks.append(("PLL", pll_at))
    t0 = moves[0][1] if solve_start_ms is None else solve_start_ms
    stages, prev_i, prev_end = [], 0, t0
    for name, i in marks:
        seg = moves[prev_i:i]
        if seg:
            first, end = seg[0][1], seg[-1][1]
            turning = (end - first) / 1000
            stages.append(
                Stage(
                    name,
                    [m for m, _ in seg],
                    first,
                    end,
                    max(0.0, first - prev_end),
                    end - prev_end,
                    len(seg) / turning if turning > 0 else 0.0,
                )
            )
            prev_end = end
        else:  # done already (a skip): no moves of its own
            stages.append(Stage(name, [], prev_end, prev_end, 0.0, 0.0, 0.0))
        prev_i = i
    return {
        "cross_colour": COLOUR_NAMES[int(start[FACES.index(face) * 9 + 4])],
        "cross_face": face,
        "solved": _solved(states[-1]),
        "stages": [asdict(s) for s in stages],
        "total_ms": (moves[-1][1] - t0),
        "moves": len(moves),
    }


def _solved(colours: np.ndarray) -> bool:
    c = colours.reshape(6, 9)
    return bool(np.all(c == c[:, 4:5]))


_PERMS: dict[str, np.ndarray] = {}


def _perm(token: str) -> np.ndarray:
    """A face turn in the centres' frame (U R F D L B with 2 or '): slices must be given as their two faces."""
    if token not in _PERMS:
        if token[:1] not in FACES or token[1:] not in ("", "2", "'"):
            raise ValueError(f"not a face turn: {token!r} (give slices as their two face turns)")
        from dualcam.cube.notation import parse_alg
        from dualcam.cube.state import move_sources

        p = np.arange(54)
        for m in parse_alg(token):
            p = p[move_sources(m)]
        _PERMS[token] = p
    return _PERMS[token]
