"""Move notation for a 3x3: parsing, formatting, inverting and simplifying algs.

Families: faces U R F D L B (outer layer), wide moves (Rw or r: two layers), slices M E S, rotations x y z.
Amounts: none = quarter clockwise, 2 (or 2'), ' = quarter anticlockwise, 3 = three quarters (= ', as Cube Academy
writes "R3"), 3' = a quarter clockwise. Parentheses only group: "(R U R' U')".
A curly apostrophe (’) counts as a prime, as on some alg sites.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FACES = "URFDLB"
SLICES = "MES"
ROTATIONS = "xyz"
# The axis each family turns about (x: R–L, y: U–D, z: F–B)
AXIS = {
    "U": "y",
    "D": "y",
    "E": "y",
    "y": "y",
    "R": "x",
    "L": "x",
    "M": "x",
    "x": "x",
    "F": "z",
    "B": "z",
    "S": "z",
    "z": "z",
}

_TOKEN = re.compile(
    r"^(?:(?P<face>[URFDLB])(?P<w>w)?|(?P<lower>[urfdlb])|(?P<slice>[MES])|(?P<rot>[xyz]))"
    r"(?P<amount>2'?|'2?|3'?|')?$"
)


class NotationError(ValueError):
    """An alg holds something that is not a move."""


@dataclass(frozen=True)
class Move:
    family: str  # U R F D L B M E S x y z
    turns: int  # 1, 2 or 3 quarter turns clockwise (3 = prime)
    wide: bool = False  # two layers (faces only)
    lower: bool = False  # written as a lowercase letter (r) rather than Rw: same move, kept for display

    @property
    def axis(self) -> str:
        return AXIS[self.family]

    @property
    def key(self) -> tuple[str, bool]:
        """What turns: two moves with the same key merge (r and Rw included)."""
        return self.family, self.wide

    def inverse(self) -> Move:
        return Move(self.family, (4 - self.turns) % 4, self.wide, self.lower)

    def __str__(self) -> str:
        if self.wide:
            base = self.family.lower() if self.lower else self.family + "w"
        else:
            base = self.family
        return base + {1: "", 2: "2", 3: "'"}[self.turns]


def parse_move(token: str) -> Move:
    t = token.strip().replace("’", "'").replace("‘", "'")
    m = _TOKEN.match(t)
    if not m:
        raise NotationError(f"not a move: {token!r}")
    amount = m["amount"] or ""
    if "2" in amount:
        turns = 2
    elif "3" in amount:
        turns = 1 if "'" in amount else 3
    else:
        turns = 3 if "'" in amount else 1
    if m["face"]:
        return Move(m["face"], turns, wide=bool(m["w"]))
    if m["lower"]:
        return Move(m["lower"].upper(), turns, wide=True, lower=True)
    return Move(m["slice"] or m["rot"], turns)


def tokenize(alg: str) -> list[str]:
    """The tokens of an alg: parentheses only group; `//` starts a comment to the end of the line."""
    lines = [line.split("//")[0] for line in alg.replace("’", "'").splitlines()]
    text = " ".join(lines).replace("(", " ").replace(")", " ")
    return text.split()


def parse_alg(alg: str | list[Move]) -> list[Move]:
    if isinstance(alg, list):
        return alg
    return [parse_move(t) for t in tokenize(alg)]


def format_alg(moves: list[Move]) -> str:
    return " ".join(str(m) for m in moves)


def invert(alg: str | list[Move]) -> list[Move]:
    return [m.inverse() for m in reversed(parse_alg(alg))]


def simplify(alg: str | list[Move]) -> list[Move]:
    """Merge moves that turn the same layers, across moves on the same axis (which commute): U D U' → D,
    R R → R2, R L R' L' → nothing. Rotations, slices and wide moves merge only with their own kind."""
    out: list[Move] = []
    for m in parse_alg(alg):
        if m.turns % 4 == 0:
            continue
        k = len(out) - 1
        while k >= 0 and out[k].axis == m.axis and out[k].key != m.key:
            k -= 1
        if k >= 0 and out[k].axis == m.axis and out[k].key == m.key:
            turns = (out[k].turns + m.turns) % 4
            if turns == 0:
                del out[k]
            else:
                out[k] = Move(m.family, turns, m.wide, out[k].lower)
        else:
            out.append(m)
    return out
