"""The solve's moves written as the cuber faces the cube: the cross colour on the bottom and, per step, the front the
moves fit best. The cameras' idea of which face is in front can be off by a turn (moves written L, B where the cuber
turned R, F); the moves themselves tell: a last-layer step is written in the hold where it reads as one of the cuber's
algs, the other steps in the hold with the fewest unusual turns (B rarely after the cross); a back slot stays a
back slot unless the moves clearly say the cube was turned. A y turn is written only where the front changes
between steps; tilts the cameras saw (x, z) are left out, the cross colour staying down. A wide move left unbalanced
(a lone l) tilts the frame: the next step starts with the rotation that puts the cross colour back down.
"""

from __future__ import annotations

from dualcam.analysis.view import _centres, _relabel, _settle
from dualcam.cube.notation import format_alg, parse_alg
from dualcam.cube.state import Cube

_Y = ["", "y", "y2", "y'"]
# How unusual a turn of each face is for a cuber holding the cross on the bottom (R, U, F the usual ones). B turns come
# up only in the cross (the cuber's own words): after it, a B means the front was taken wrong
_COST = {"R": 0.0, "U": 0.0, "F": 0.3, "L": 0.3, "D": 0.6, "B": 6.0}  # left-hand pairs are normal
_COST_CROSS = {**_COST, "B": 0.6}
# A y between steps must be earned: cubers often solve a pair in a back slot without turning the cube
ROTATE_COST = 0.5
# The cameras' front (the hold they saw during the step) is the default: a step is written facing another way only
# when the moves say so clearly (a B turn after the cross, or a last-layer alg that reads right only in that hold)
CAMERA_COST = 2.5


def _face(tok: str) -> str:
    h = tok[0]
    return {"M": "L", "E": "D", "S": "F"}.get(h, h.upper())


def _norm(alg: str) -> list[str]:
    return [str(m) for m in parse_alg(alg.replace("’", "'"))]


def _core(tokens: list[str]) -> list[str]:
    a, b = 0, len(tokens)
    while a < b and tokens[a][0] in "Uy":
        a += 1
    while b > a and tokens[b - 1][0] in "Uy":
        b -= 1
    return tokens[a:b]


def _distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _score(tokens: list[str], algs: list[list[str]], cross: bool = False) -> float:
    """Lower is better: 0 for exactly one of the cuber's algs (AUF aside), else the unusual turns."""
    if algs:
        core = _core(tokens)
        best = min((_distance(core, _core(a)) for a in algs), default=99)
        if best == 0:
            return -100.0
        if best <= 2:
            return -50.0 + best
    cost = _COST_CROSS if cross else _COST
    return sum(cost[_face(t)] for t in tokens)


def _write(cuber: Cube, view: Cube, events: list[dict], plain: bool = False) -> tuple[list[str], Cube, Cube]:
    """The events' turns named in the frame of `view` (rotation events only move the cuber's frame). `plain`: wide
    moves and slices written as their outer-layer turns (a lone l as R), so they cannot tilt the frame: in the cross
    and F2L they are mostly the decoder's way of writing a turn with a tilt it imagined."""
    from dualcam.analysis.lastlayer import _as_faces

    out = []
    for e in events:
        tok = e["token"]
        if e["kind"] == "rotation" or tok[0] in "xyz":
            cuber = cuber.apply(tok)
            out.append("")
            continue
        outer = tok[0] in "URFDLB" and "w" not in tok
        parts = [tok] if outer or not plain else [f + {1: "", 2: "2", 3: "'"}[n] for f, n in _as_faces(tok)[0]]
        k = _centres(cuber)
        written = []
        for part in parts:
            vt = _relabel(part, k, _centres(view))
            view = view.apply(vt)
            written.append(vt)
        cuber = cuber.apply(tok)
        out.append(" ".join(written))
    return out, cuber, view


def _camera_front(cuber: Cube, seg: list[dict], side) -> int | None:
    """The colour the cameras had in front for most of the step's turns (None: tilted all the way through)."""
    counts: dict[int, int] = {}
    for e in seg:
        tok = e["token"]
        if e["kind"] != "rotation" and tok[0] not in "xyz":
            f = _centres(cuber)["F"]
            if side(f):
                counts[f] = counts.get(f, 0) + 1
        cuber = cuber.apply(tok)
    return max(counts, key=counts.get) if counts else None


def rewrite(setup: str, events: list[dict], stages: list[dict], cross: int, algs: dict[str, list[str]]) -> dict:
    """`setup`: the replay's start (hold, scramble, inspection rotation); `events`: the moves as the cameras gave them;
    `stages`: the CFOP steps (end_ms); `algs`: per step name ("OLL", "PLL") the cuber's algs. Returns the start
    rotation into the cuber's frame and the events rewritten (y turns inserted where the front changes)."""
    cuber = Cube.solved().apply(setup)
    side = lambda c: c not in (cross, (cross + 3) % 6)  # noqa: E731
    f0 = _centres(cuber)["F"]
    start = _settle(cuber, cross, f0 if side(f0) else None)
    view = cuber.apply(start)
    parsed = {k: [_norm(a) for a in v] for k, v in algs.items()}
    out: list[dict] = []
    k = 0
    for i, st in enumerate(stages):
        last = i == len(stages) - 1
        seg = [e for e in events[k:] if e["t"] <= st["end_ms"] + 1 or last]
        k += len(seg)
        if not seg:
            continue
        # a wide move left unbalanced may have tilted the frame: the cross colour back down first
        f = _centres(view)["F"]
        upright = _settle(view, cross, f if side(f) else None)
        base = view.apply(upright) if upright else view
        cam_front = _camera_front(cuber, seg, side)
        best = None
        last_layer = st["name"] in ("OLL", "PLL")
        # the last layer keeps wide moves and slices as written when that reads as one of the cuber's algs (which
        # use r, M, f); otherwise, and in the cross and F2L, they are written plainly
        for y, plain in [(y, p) for y in _Y for p in ((False, True) if last_layer else (True,))]:
            toks, c2, v2 = _write(cuber, base.apply(y) if y else base, seg, plain)
            score = _score(" ".join(toks).split(), parsed.get(st["name"], []), st["name"] == "cross")
            score += ROTATE_COST if y else 0.0
            v0 = base.apply(y) if y else base
            if cam_front is not None and _centres(v0)["F"] != cam_front:
                score += CAMERA_COST
            if last_layer and not plain and score > -40:
                score += 0.5  # not one of the cuber's algs: no reason to keep a wide move that tilts the frame
            if best is None or score < best[0]:
                best = (score, y, toks, c2, v2)
        _, y, toks, cuber, view = best
        turn = format_alg(parse_alg(f"{upright} {y}")) if upright or y else ""
        if turn:
            out.append({"t": seg[0]["t"] - 1.0, "token": turn, "kind": "rotation"})
        for e, tok in zip(seg, toks, strict=True):
            for part in tok.split():  # a slice written plainly is two turns, at the same moment
                out.append({"t": e["t"], "token": part, "kind": e["kind"]})
    return {"start": start, "events": out}


def check(setup: str, start: str, events: list[dict]) -> bool:
    """The rewritten moves still solve the cube from the replay's start."""
    alg = format_alg(parse_alg(" ".join(e["token"] for e in events)))
    return Cube.solved().apply(f"{setup} {start} {alg}").is_solved()
