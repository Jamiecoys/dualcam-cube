"""The 3x3 as 54 stickers, every move derived from 3D geometry (no hand-written tables).

Layout (cubevision's StickerCube, the reader's order): faces U R F D L B, 9 stickers each, row by row as seen from
outside; U with B at the top, D with F at the top, side faces with U at the top. Sticker s starts on face s // 9, so
its colour in the WCA scrambling orientation (white U, green F) is s // 9: 0..5 = white red green yellow orange blue.

Axes: x towards R, y towards U, z towards F. A clockwise turn of a layer (as seen from outside, along the axis's
direction) is a rotation by −90° about that axis.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from dualcam.cube.notation import FACES, Move, parse_alg

Vec = tuple[int, int, int]

# Per face: outward normal, the "right" and "up" directions as seen from outside
_FRAME: dict[str, tuple[Vec, Vec, Vec]] = {
    "U": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    "R": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "F": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "D": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    "L": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "B": ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
}
NORMAL = {f: _FRAME[f][0] for f in FACES}


def _add(*vs: Vec) -> Vec:
    return tuple(sum(c) for c in zip(*vs, strict=True))  # type: ignore[return-value]


def _scale(k: int, v: Vec) -> Vec:
    return (k * v[0], k * v[1], k * v[2])


def _dot(a: Vec, b: Vec) -> int:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _clockwise(axis: Vec, v: Vec) -> Vec:
    """v rotated by −90° about the unit `axis` (Rodrigues with cos 0, sin −1)."""
    return _add(_scale(-1, _cross(axis, v)), _scale(_dot(axis, v), axis))


@cache
def stickers() -> list[tuple[Vec, Vec]]:
    """Each sticker's (cubie position, normal), positions in {−1, 0, 1}³."""
    out = []
    for f in FACES:
        n, right, up = _FRAME[f]
        for i in range(3):
            for j in range(3):
                out.append((_add(n, _scale(j - 1, right), _scale(1 - i, up)), n))
    return out


# What turns in each family: the axis (clockwise as seen from that side), and which layers along it
_TURNS: dict[str, tuple[Vec, set[int]]] = {
    **{f: (NORMAL[f], {1}) for f in FACES},
    "M": (NORMAL["L"], {0}),
    "E": (NORMAL["D"], {0}),
    "S": (NORMAL["F"], {0}),
    "x": (NORMAL["R"], {-1, 0, 1}),
    "y": (NORMAL["U"], {-1, 0, 1}),
    "z": (NORMAL["F"], {-1, 0, 1}),
}


@cache
def _quarter(family: str, wide: bool) -> np.ndarray:
    """Sources of a clockwise quarter turn: after it, sticker slot t holds what slot src[t] held."""
    axis, layers = _TURNS[family]
    if wide:
        layers = {0, 1}
    index = {s: k for k, s in enumerate(stickers())}
    src = np.empty(54, np.int64)
    for k, (p, n) in enumerate(stickers()):
        if _dot(p, axis) in layers:
            p, n = _clockwise(axis, p), _clockwise(axis, n)
        src[index[(p, n)]] = k
    return src


@cache
def move_sources(move: Move) -> np.ndarray:
    """Sources of a whole move (1–3 quarter turns)."""
    q = _quarter(move.family, move.wide)
    src = np.arange(54)
    for _ in range(move.turns % 4):
        src = src[q]
    src.setflags(write=False)
    return src


class Cube:
    """A cube state: which original sticker sits in each of the 54 slots."""

    __slots__ = ("stickers",)

    def __init__(self, stickers_: np.ndarray | None = None):
        s = np.arange(54, dtype=np.int64) if stickers_ is None else np.asarray(stickers_, np.int64)
        if s.shape != (54,) or sorted(s.tolist()) != list(range(54)):
            raise ValueError("a cube state is a permutation of the 54 stickers")
        self.stickers = s

    @staticmethod
    def solved() -> Cube:
        return Cube()

    def apply(self, alg: str | list[Move]) -> Cube:
        s = self.stickers
        for m in parse_alg(alg):
            s = s[move_sources(m)]
        return Cube(s)

    def colors(self) -> np.ndarray:
        """Colour of each slot (0..5, white red green yellow orange blue)."""
        return self.stickers // 9

    def facelets(self) -> str:
        """The 54 colours as letters of the face each colour starts on, URFDLB order (Kociemba-style)."""
        return "".join(FACES[c] for c in self.colors())

    def is_solved(self) -> bool:
        """Every face one colour, however the cube is held."""
        c = self.colors().reshape(6, 9)
        return bool(np.all(c == c[:, :1]))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Cube) and np.array_equal(self.stickers, other.stickers)

    def __hash__(self) -> int:
        return hash(self.stickers.tobytes())

    def __repr__(self) -> str:
        return f"Cube({self.facelets()})"


def order(alg: str | list[Move], limit: int = 1260) -> int:
    """How many times the alg must be applied to come back to where it started (1260: the largest order)."""
    cube = Cube.solved().apply(alg)
    n = 1
    while not cube == Cube.solved():
        cube = cube.apply(alg)
        n += 1
        if n > limit:
            raise ValueError("order beyond the cube group's largest")
    return n
