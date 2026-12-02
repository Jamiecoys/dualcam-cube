"""The 3D replay as the cuber sees the cube: the cross colour kept on the bottom, the front the face the cuber looks
at. Each move of the solve is written in that view's frame; a turn of the whole cube about the vertical (y) turns
the view with the cuber, while tilts (x, z, or a slice or wide move that moves the centres) are undone, so the cross
colour never leaves the bottom: slices and wide moves are shown as their outer-layer turns (M' as R' L).
"""

from __future__ import annotations

from functools import cache

from dualcam.cube.state import Cube

FACES = "URFDLB"
_ROTATIONS = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]
_SLICE = {"M": "L", "E": "D", "S": "F"}  # a slice turns like the face it follows
_ROT = {"x": "R", "y": "U", "z": "F"}
_SUFFIX = {1: "", 2: "2", 3: "'"}
_OPP = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}


def _centres(c: Cube) -> dict[str, int]:
    cols = c.colors()
    return {f: int(cols[k * 9 + 4]) for k, f in enumerate(FACES)}


def _flip(suffix: str) -> str:
    return {"": "'", "'": "", "2": "2"}.get(suffix, suffix)


def _relabel(token: str, cuber: dict[str, int], view: dict[str, int]) -> str:
    """The same physical move named in the view's frame (faces matched by their centre colour)."""
    head = token[0]
    wide = len(token) > 1 and token[1] == "w"
    suffix = token[2:] if wide else token[1:]
    base = head.upper() if head.upper() in FACES else _SLICE.get(head) or _ROT.get(head)
    colour = cuber[base]
    to = next(f for f in FACES if view[f] == colour)
    if head in _SLICE or head in _ROT:
        kind = _SLICE if head in _SLICE else _ROT
        # the view's slice / rotation along that axis, and whether it turns the other way
        for name, follows in kind.items():
            if follows == to:
                return name + suffix
            if _OPP[follows] == to:
                return name + _flip(suffix)
    if head.islower():
        return to.lower() + suffix
    return to + ("w" if wide else "") + suffix


@cache
def _orientations() -> list[tuple[str, dict[str, int]]]:
    return [(r, _centres(Cube.solved().apply(r))) for r in _ROTATIONS]


def _settle(view: Cube, cross: int, front: int | None) -> str:
    """The rotation (possibly none) that puts the cross colour on D, with `front` in front when it can."""
    now = _centres(view)
    if now["D"] == cross and (front is None or now["F"] == front):
        return ""
    best = None
    for r in _ROTATIONS:
        k = _centres(view.apply(r))
        if k["D"] != cross:
            continue
        score = (front is not None and k["F"] == front, k["F"] == now["F"], -len(r))
        if best is None or score > best[0]:
            best = (score, r)
    return best[1] if best else ""


def cuber_view(setup: str, events: list[dict], cross_colour: int, as_written: bool = False) -> dict:
    """`setup`: the replay's start (hold, scramble, rotation to the first hold of the solve); `events`: the moves in
    the cuber's notation. Returns the rotation that brings the start into the view and, per event, the view's tokens
    (a rotation event gives none or a y turn; a centre-moving move may be followed by the rotation that undoes the
    tilt)."""
    cuber = Cube.solved().apply(setup)
    view = cuber
    side = lambda c: c not in (cross_colour, (cross_colour + 3) % 6)  # noqa: E731
    front = _centres(cuber)["F"]
    start = _settle(view, cross_colour, front if side(front) else None)
    view = view.apply(start)
    if as_written:
        # the moves are already written as the cuber faces the cube (frame.rewrite): shown as written, wide moves
        # and slices turning their layers as the cuber turned them, the cube turned only where they turned it
        return {"setup": start, "moves": [[e["token"]] for e in events]}
    out = []
    for e in events:
        tok = e["token"]
        toks: list[str] = []
        if e.get("kind") == "rotation" or tok[0] in _ROT:
            cuber = cuber.apply(tok)
        else:
            # A slice or wide move shown as its outer-layer turns (M' as R' L): the view's centres stay put
            from dualcam.analysis.lastlayer import _as_faces

            k = _centres(cuber)
            parts = [tok] if tok[0] in FACES and "w" not in tok else [f + _SUFFIX[n] for f, n in _as_faces(tok)[0]]
            for part in parts:
                vt = _relabel(part, k, _centres(view))
                view = view.apply(vt)
                toks.append(vt)
            cuber = cuber.apply(tok)
        f = _centres(cuber)["F"]
        fix = _settle(view, cross_colour, f if side(f) else None)
        if fix:
            view = view.apply(fix)
            toks.extend(fix.split())
        out.append(toks)
    return {"setup": start, "moves": out}
