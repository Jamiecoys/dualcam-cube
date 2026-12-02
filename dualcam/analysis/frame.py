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
_ROTS = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]
# How unusual a turn of each face is for a cuber holding the cross on the bottom (R, U, F the usual ones). B turns come
# up only in the cross (the cuber's own words): after it, a B means the front was taken wrong
_COST = {"R": 0.0, "U": 0.0, "F": 0.3, "L": 0.3, "D": 0.6, "B": 6.0}  # left-hand pairs are normal
_COST_CROSS = {**_COST, "B": 0.6}
# A y between steps must be earned: cubers often solve a pair in a back slot without turning the cube
ROTATE_COST = 0.5
# The cameras' front (the hold they saw during the step) is the default: a step is written facing another way only
# when the moves say so clearly (a B turn after the cross, or a last-layer alg that reads right only in that hold)
CAMERA_COST = 2.5
# Once the cameras' front is overruled the cuber turned the cube, and they turn it to bring the pair's slot to the front
# (U L' U2 L on the front-left, not U R' U2 R on the back-right): a back slot in a hold the cameras did not see costs
BACK_SLOT_COST = 1.5
# Facelets (URFDLB, 9 each) of each F2L slot: edge, then corner, with the cross on the bottom
_SLOTS = {
    "FR": (23, 12, 26, 15, 29),
    "FL": (21, 41, 24, 44, 27),
    "BR": (14, 48, 17, 51, 35),
    "BL": (50, 39, 53, 42, 33),
}
_CENTRE = {i: 9 * (i // 9) + 4 for s in _SLOTS.values() for i in s}


def _slots_solved(c: Cube) -> set[str]:
    f = c.facelets()
    return {k for k, idx in _SLOTS.items() if all(f[i] == f[_CENTRE[i]] for i in idx)}


def _back_slot(before: Cube, after: Cube) -> bool:
    """The F2L step put its pair in a back slot of this hold (and none at the front)."""
    new = _slots_solved(after) - _slots_solved(before)
    return bool(new) and all(k[0] == "B" for k in new)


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
    """Lower is better: the unusual turns, less a little when the moves read as one of the cuber's algs. Only a
    little: it chooses wide moves over plain ones within a hold, but does not turn the cube against the cameras'
    front (the cuber does an AUF with the top layer; turning the whole cube instead would show what they did not)."""
    cost = _COST_CROSS if cross else _COST
    total = sum(cost[_face(t)] for t in tokens)
    if algs:
        core = _core(tokens)
        best = min((_distance(core, _core(a)) for a in algs), default=99)
        if best == 0:
            total -= 1.5
        elif best <= 2:
            total -= 0.5
    return total


_WIDE = [w + sfx for w in "rludfbMES" for sfx in ("", "'", "2")]


def _wide_of(first: str, second: str) -> str | None:
    """The wide move (or slice) two moves make together, an outer turn and a whole-cube rotation in either order:
    L' then x' is r'. None if they do not make one."""
    both = Cube.solved().apply(f"{first} {second}")
    return next((w for w in _WIDE if Cube.solved().apply(w) == both), None)


def _rejoin_wide(seg: list[dict]) -> list[dict]:
    """The decoder writes a wide move as an outer turn and a rotation next to it (r' as L' x'): put them back
    together, so the turns after it keep the cuber's hold (by the corners) instead of the centres'."""
    out: list[dict] = []
    i = 0
    while i < len(seg):
        e = seg[i]
        if i + 1 < len(seg):
            a, b = e, seg[i + 1]
            if (a["kind"] == "rotation") != (b["kind"] == "rotation"):
                w = _wide_of(a["token"], b["token"])
                if w is not None:
                    turn = a if a["kind"] != "rotation" else b
                    out.append({**turn, "token": w, "kind": "turn"})
                    i += 2
                    continue
        out.append(e)
        i += 1
    return out


def _reads_as_alg(toks: list[str], algs: list[list[str]]) -> bool:
    core = _core(" ".join(toks).split())
    return any(_distance(core, _core(a)) <= 2 for a in algs)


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


def rewrite(
    setup: str,
    events: list[dict],
    stages: list[dict],
    cross: int,
    algs: dict[str, list[str]],
    fronts: dict[str, int] | None = None,
) -> dict:
    """`setup`: the replay's start (hold, scramble, inspection rotation); `events`: the moves as the cameras gave them;
    `stages`: the CFOP steps (end_ms); `algs`: per step name ("OLL", "PLL") the cuber's algs; `fronts`: per step name
    the colour the cuber says was in front (their word over everything else). Returns the start rotation into the
    cuber's frame, the events rewritten (y turns inserted where the front changes) and the front colour per step."""
    cuber = Cube.solved().apply(setup)
    side = lambda c: c not in (cross, (cross + 3) % 6)  # noqa: E731
    f0 = _centres(cuber)["F"]
    start = _settle(cuber, cross, f0 if side(f0) else None)
    view = cuber.apply(start)
    parsed = {k: [_norm(a) for a in v] for k, v in algs.items()}
    out: list[dict] = []
    used: dict[str, int] = {}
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
        if st["name"] in ("OLL", "PLL"):
            seg = _rejoin_wide(seg)
        cam_front = _camera_front(cuber, seg, side)
        forced = (fronts or {}).get(st["name"])
        forced = forced if forced is not None and side(forced) else None
        allowed = [y for y in _Y if forced is None or _centres(base.apply(y) if y else base)["F"] == forced]
        cuber_before = cuber
        best = None
        last_layer = st["name"] in ("OLL", "PLL")
        # the last layer keeps wide moves and slices as written when that reads as one of the cuber's algs (which
        # use r, M, f); otherwise, and in the cross and F2L, they are written plainly
        for y, plain in [(y, p) for y in allowed for p in ((False, True) if last_layer else (True,))]:
            toks, c2, v2 = _write(cuber, base.apply(y) if y else base, seg, plain)
            score = _score(" ".join(toks).split(), parsed.get(st["name"], []), st["name"] == "cross")
            score += (ROTATE_COST + (0.1 if y == "y2" else 0.0)) if y else 0.0  # a half turn: the less likely miss
            v0 = base.apply(y) if y else base
            if cam_front is not None and _centres(v0)["F"] != cam_front:
                score += CAMERA_COST
                if st["name"].startswith("F2L") and _back_slot(v0, v2):
                    score += BACK_SLOT_COST
            if last_layer and not plain and not _reads_as_alg(toks, parsed.get(st["name"], [])):
                score += 0.5  # not one of the cuber's algs: no reason to keep a wide move that tilts the frame
            if best is None or score < best[0]:
                best = (score, y, toks, c2, v2)
        _, y, toks, cuber, view = best
        snapped = None
        if last_layer:
            # one of the cuber's algs: read in the hold needing the fewest U turns around it, a rotation counting as
            # one U turn and facing away from the cameras a little more (an AUF is a U turn, not a turned cube)
            options = []
            for y2 in allowed:
                v0 = base.apply(y2) if y2 else base
                _, c2, v2 = _write(cuber_before, v0, seg, True)
                got = _snap(v0, v2, algs.get(st["name"], []))
                if got is not None:
                    away = cam_front is not None and _centres(v0)["F"] != cam_front
                    options.append((got[2] + (1.0 if y2 else 0) + (0.25 if away else 0), y2, c2, got[:2]))
            if options:
                _, y, cuber, snapped = min(options, key=lambda o: o[0])
        used[st["name"]] = _centres(base.apply(y) if y else base)["F"]
        turn = format_alg(parse_alg(f"{upright} {y}")) if upright or y else ""
        if turn:
            out.append({"t": seg[0]["t"] - 1.0, "token": turn, "kind": "rotation"})
        if snapped is not None:
            # the step did exactly one of the cuber's algs: written (and replayed) as the alg, over the step's time
            alg_toks, view = snapped
            times = [e["t"] for e in seg if e["kind"] != "rotation"] or [seg[0]["t"]]
            for j, tok in enumerate(alg_toks):
                at = times[0] + (times[-1] - times[0]) * (j / max(1, len(alg_toks) - 1))
                out.append({"t": at, "token": tok, "kind": "rotation" if tok[0] in "xyz" else "turn"})
            continue
        for e, tok in zip(seg, toks, strict=True):
            for part in tok.split():  # a slice written plainly is two turns, at the same moment
                out.append({"t": e["t"], "token": part, "kind": e["kind"]})
    return {"start": start, "events": out, "fronts": used}


def _snap(before: Cube, after: Cube, algs: list[str]) -> tuple[list[str], Cube, int] | None:
    """The cuber's alg (with U turns before and after) that takes `before` to `after` exactly, up to how the whole cube
    ends up turned, with the fewest U turns: (its moves, the cube as the alg leaves it, how many U turns). None when
    the step was not one alg."""
    target = _centres(after)
    best = None
    for alg in algs:
        moves = format_alg(parse_alg(alg.replace("’", "'"))).split()
        for pre in ("", "U", "U2", "U'"):
            for post in ("", "U", "U2", "U'"):
                seq = [m for m in (pre, *moves, post) if m]
                got = before.apply(" ".join(seq))
                k = _centres(got)
                # turn the result to the centres of `after` (24 holds), then compare every sticker
                fix = next((r for r in _ROTS if _centres(got.apply(r)) == target), None) if k != target else ""
                if fix is not None and (got.apply(fix) if fix else got) == after:
                    aufs = (pre != "") + (post != "")
                    if best is None or aufs < best[2]:
                        best = (seq, got, aufs)
    return best


def check(setup: str, start: str, events: list[dict]) -> bool:
    """The rewritten moves still solve the cube from the replay's start."""
    alg = format_alg(parse_alg(" ".join(e["token"] for e in events)))
    return Cube.solved().apply(f"{setup} {start} {alg}").is_solved()
