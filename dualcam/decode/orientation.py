"""From face turns named by colour to the cuber's notation: which hold (colour on top, colour in front) the cube was in
at each moment, rotations between holds, and wide moves and slices (a turn and a rotation together). After cubevision
`crates/cube-decode/src/orientation.rs` (Apache-2.0, see NOTICE), for two cameras.

The reader gives, per frame, O: the rotation taking the colours' directions (white +y, red +x, green +z) to the
camera's frame. With H the hold (colours' directions → the cuber's frame: x right, y up, z towards the cuber) and K the
camera's fixed rotation (cuber's frame → camera's frame), O = K·H. Each camera's K is learnt over a stretch where the
hold is known (the scramble, done in the hold it was found in); then H = Kᵀ·O, snapped to the 24 holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from dualcam.cube.notation import format_alg, parse_alg, simplify
from dualcam.cube.state import NORMAL, Cube

# A hold is accepted within this angle of the orientation seen, degrees
ACCEPT = 35.0
# A new hold must be seen this long to count, ms
MIN_HOLD = 150.0
# A rotation this close to a turn makes a wide move or a slice with it, ms
TOGETHER = 250.0

_ROTATIONS = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]
# The colours' directions in the WCA frame: white +y, red +x, green +z (yellow, orange, blue opposite)
_COLOUR_DIR = {0: (0, 1, 0), 1: (1, 0, 0), 2: (0, 0, 1), 3: (0, -1, 0), 4: (-1, 0, 0), 5: (0, 0, -1)}


@cache
def hold_matrix(hold: str) -> np.ndarray:
    """H for a hold given as rotations from white top, green front: column c of the colours' frame goes to the
    cuber-frame normal of the face where that colour's centre is."""
    centres = Cube.solved().apply(hold).stickers[4::9] // 9  # colour at each face U R F D L B
    h = np.zeros((3, 3))
    for face, colour in zip("URFDLB", centres.tolist(), strict=True):
        d = np.array(_COLOUR_DIR[colour], float)
        n = np.array(NORMAL[face], float)
        h += np.outer(n, d)
    return h / 2  # each colour axis appears twice (both signs)


def holds() -> list[str]:
    return list(_ROTATIONS)


def nearest_rotation(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def angle(a: np.ndarray, b: np.ndarray) -> float:
    c = (np.trace(a.T @ b) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def snap(h: np.ndarray) -> tuple[str, float]:
    """The nearest of the 24 holds, and how far (degrees)."""
    best = min(_ROTATIONS, key=lambda r: angle(hold_matrix(r), h))
    return best, angle(hold_matrix(best), h)


def learn_camera(orientations: list[np.ndarray], hold: str) -> np.ndarray | None:
    """K for one camera from frames where the cube was held in `hold`: the mean of O·Hᵀ."""
    if not orientations:
        return None
    h = hold_matrix(hold)
    return nearest_rotation(sum(o @ h.T for o in orientations))


@dataclass
class HoldSpan:
    hold: str
    start: float
    end: float


def hold_spans(samples: list[tuple[float, np.ndarray]], initial: str) -> list[HoldSpan]:
    """Holds over time from (t, H estimate) samples (any camera, time order), with hysteresis: a new hold must be
    within ACCEPT degrees for MIN_HOLD ms."""
    spans = [HoldSpan(initial, samples[0][0] if samples else 0.0, samples[0][0] if samples else 0.0)]
    cand, cand_since = None, None
    for t, h in samples:
        name, dist = snap(h)
        cur = spans[-1]
        if name == cur.hold or dist > ACCEPT:
            cand = cand_since = None
            cur.end = t
            continue
        if name != cand:
            cand, cand_since = name, t
        if t - cand_since >= MIN_HOLD:
            spans.append(HoldSpan(name, cand_since, t))
            cand = cand_since = None
    return spans


def hold_at(spans: list[HoldSpan], t: float) -> str:
    current = spans[0].hold
    for s in spans:
        if s.start <= t:
            current = s.hold
    return current


@cache
def _face_of_colour(hold: str) -> dict[int, str]:
    """Which face (in the cuber's view) each colour's centre is on, in a hold."""
    centres = Cube.solved().apply(hold).stickers[4::9] // 9
    return {int(c): f for f, c in zip("URFDLB", centres.tolist(), strict=True)}


def to_cuber(token: str, hold: str) -> str:
    """A face turn named by centre colour (U = white face …) as the cuber sees it in `hold`."""
    colour = "URFDLB".index(token[0])
    return _face_of_colour(hold)[colour] + token[1:]


@cache
def rotation_between(a: str, b: str) -> str:
    """The shortest rotation (x y z tokens) taking hold a to hold b."""
    target = Cube.solved().apply(b).stickers[4::9] // 9
    singles = [r + s for r in "xyz" for s in ("", "2", "'")]
    for cand in [""] + singles + [f"{p} {q}" for p in singles for q in singles if p[0] != q[0]]:
        if np.array_equal(Cube.solved().apply(f"{a} {cand}").stickers[4::9] // 9, target):
            return cand
    raise ValueError(f"no rotation from {a!r} to {b!r}")


_WIDE_OR_SLICE = [f + "w" + a for f in "URFDLB" for a in ("", "2", "'")] + [
    m + a for m in "MES" for a in ("", "2", "'")
]


@cache
def _combined(alg: str) -> str | None:
    """A single wide move (written lowercase, r) or slice equal to `alg` (turns and a rotation), if there is one."""
    target = Cube.solved().apply(alg)
    for cand in _WIDE_OR_SLICE:
        if Cube.solved().apply(cand) == target:
            return cand[0].lower() + cand[2:] if "w" in cand else cand
    return None


@dataclass
class Event:
    t: float
    token: str
    kind: str  # "turn" or "rotation"


def cuber_notation(turns: list[tuple[str, float]], spans: list[HoldSpan]) -> list[Event]:
    """Face turns by colour [(token, t)] and the holds → the cuber's moves: turns in the hold of their time, rotations
    between holds, a rotation merged with turns on its axis within TOGETHER ms into a wide move or a slice."""
    events = [Event(t, to_cuber(tok, hold_at(spans, t)), "turn") for tok, t in turns]
    for prev, nxt in zip(spans, spans[1:], strict=False):
        rot = rotation_between(prev.hold, nxt.hold)
        if rot:
            for r in rot.split():
                events.append(Event(nxt.start, r, "rotation"))
    events.sort(key=lambda e: (e.t, e.kind == "rotation"))
    # A rotation merges only with turns right next to it in the sequence (nothing in between), within TOGETHER ms:
    # every turn keeps the hold it was named in, so the written moves stay equal to the decoded ones
    out: list[Event] = []
    i = 0
    while i < len(events):
        e = events[i]
        if e.kind != "rotation":
            out.append(e)
            i += 1
            continue
        merged = False
        # before it: two turns at one moment (a slice by colour), or one turn
        for n in (2, 1):
            prev = out[-n:] if len(out) >= n else []
            if (
                len(prev) == n
                and all(p.kind == "turn" and e.t - p.t <= TOGETHER for p in prev)
                and (n == 1 or prev[0].t == prev[1].t)
            ):
                c = _combined(" ".join(p.token for p in prev) + " " + e.token)
                if c:
                    t0 = prev[0].t
                    del out[-n:]
                    out.append(Event(t0, c, "turn"))
                    merged = True
                    break
        if not merged:
            # after it
            for n in (2, 1):
                nxt = events[i + 1 : i + 1 + n]
                if (
                    len(nxt) == n
                    and all(x.kind == "turn" and x.t - e.t <= TOGETHER for x in nxt)
                    and (n == 1 or nxt[0].t == nxt[1].t)
                ):
                    c = _combined(e.token + " " + " ".join(x.token for x in nxt))
                    if c:
                        out.append(Event(nxt[0].t, c, "turn"))
                        i += n
                        merged = True
                        break
        if not merged:
            out.append(e)
        i += 1
    return out


def _pairs(xs: list[int]) -> list[tuple[int, int]]:
    return [(a, b) for i, a in enumerate(xs) for b in xs[i + 1 :]]


def as_text(events: list[Event]) -> str:
    """The moves as a cuber would write them, consecutive same-layer moves merged."""
    return format_alg(simplify(" ".join(e.token for e in events))) if events else ""


__all__ = ["hold_matrix", "snap", "learn_camera", "hold_spans", "cuber_notation", "as_text", "parse_alg"]
