"""Optimal crosses: the fewest face turns that solve a cross, for each colour, by an exact table (breadth-first over
the four cross edges' places, 24⁴ states). The idea of an exact cross table comes from CFOP Coach (no code reused).

Works in the centres' frame (faces named by centre colour); a cross of another colour is looked up by turning the
cube so that colour is on U and renaming colours to match.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from dualcam.cube.state import Cube
from dualcam.decode.sequences import MOVES, move_perm

# The 24 edge stickers (cells 1 3 5 7 of each face)
EDGE_STICKERS = [f * 9 + c for f in range(6) for c in (1, 3, 5, 7)]
_SLOT = {s: k for k, s in enumerate(EDGE_STICKERS)}


@cache
def _move_tables() -> np.ndarray:
    """(18, 24): where an edge sticker in each slot goes under each face turn."""
    out = np.empty((18, 24), np.int64)
    for m in range(18):
        src = move_perm(m)  # after the turn, sticker i holds what sticker src[i] held
        dest = np.empty(54, np.int64)
        dest[src] = np.arange(54)
        out[m] = [_SLOT[int(dest[s])] for s in EDGE_STICKERS]
    return out


def _white_edges(colours: np.ndarray) -> list[int]:
    """Slots of the white stickers of the four white edges, ordered by the edge's other colour (red green orange
    blue): the table's coordinates."""
    partner = _partners()
    found = {}
    for s in EDGE_STICKERS:
        if colours[s] == 0:
            found[int(colours[partner[s]])] = _SLOT[s]
    return [found[c] for c in (1, 2, 4, 5)]


@cache
def _partners() -> dict[int, int]:
    """The other sticker of each edge sticker's edge."""
    from dualcam.cube.state import stickers

    pos = {k: p for k, (p, _) in enumerate(stickers())}
    return {s: next(t for t in EDGE_STICKERS if t != s and pos[t] == pos[s]) for s in EDGE_STICKERS}


def _index(slots) -> np.ndarray:
    s = np.asarray(slots)
    return s[..., 0] + 24 * s[..., 1] + 576 * s[..., 2] + 13824 * s[..., 3]


@cache
def white_table() -> np.ndarray:
    """Fewest turns to the white cross (on U) from every placement of its four edges (−1: impossible)."""
    goal = _white_edges(Cube.solved().colors())
    dist = np.full(24**4, -1, np.int8)
    frontier = np.array([goal])
    dist[_index(frontier)] = 0
    mt = _move_tables()
    depth = 0
    while frontier.size:
        depth += 1
        nxt = mt[:, frontier]  # (18, n, 4)
        nxt = nxt.reshape(-1, 4)
        idx = _index(nxt)
        new = dist[idx] < 0
        idx, nxt = idx[new], nxt[new]
        idx, first = np.unique(idx, return_index=True)
        dist[idx] = depth
        frontier = nxt[first]
    return dist


_ROTS = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]


@cache
def _to_white_on_top(colour: int) -> tuple[np.ndarray, np.ndarray, str]:
    """A whole-cube rotation that brings `colour`'s face to U: the sticker gather, the colour renaming, and the
    rotation (to rename the solution's faces back)."""
    for r in _ROTS:
        c = Cube.solved().apply(r)
        centres = c.stickers[4::9] // 9  # colour now on each face
        if int(centres[0]) == colour:
            rename = np.empty(6, np.int64)
            rename[centres] = np.arange(6)  # colour now on face f → the colour face f has when solved
            return c.stickers, rename, r
    raise ValueError(colour)


def cross_distance(colours: np.ndarray, colour: int) -> int:
    perm, rename, _ = _to_white_on_top(colour)
    turned = rename[colours[perm]]
    return int(white_table()[_index(_white_edges(turned))])


def optimal_cross(colours: np.ndarray, colour: int) -> list[str]:
    """One shortest cross for `colour`, as face turns in the centres' frame."""
    perm, rename, rot = _to_white_on_top(colour)
    state = rename[colours[perm]]
    table, mt = white_table(), _move_tables()
    slots = np.array(_white_edges(state))
    d = int(table[_index(slots)])
    path = []
    while d > 0:
        for m in range(18):
            nxt = mt[m, slots]
            if int(table[_index(nxt)]) == d - 1:
                path.append(m)
                slots, d = nxt, d - 1
                break
    # Faces of the turned cube back to the real one: the face on U of the turned cube is `colour`'s
    centres = Cube.solved().apply(rot).stickers[4::9] // 9
    face_of = {f: "URFDLB"[int(centres[k])] for k, f in enumerate("URFDLB")}
    return [face_of[MOVES[m][0]] + MOVES[m][1:] for m in path]


def cross_report(start: np.ndarray) -> dict[str, int]:
    """Optimal cross length for each colour from a scrambled state."""
    names = ["white", "red", "green", "yellow", "orange", "blue"]
    return {names[c]: cross_distance(start, c) for c in range(6)}
