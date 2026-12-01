"""Scrambles: random moves, 20 of them, no two turns of one face in a row and no three on one axis (R L R).

Not random-state (the WCA's): a random-move scramble of 20 is close to uniform for practice, and needs no solver.
"""

from __future__ import annotations

import random

_AXIS = {"U": 0, "D": 0, "R": 1, "L": 1, "F": 2, "B": 2}


def random_scramble(length: int = 20, rng: random.Random | None = None) -> str:
    rng = rng or random.SystemRandom()
    out: list[str] = []
    while len(out) < length:
        f = rng.choice("URFDLB")
        if out and out[-1][0] == f:
            continue
        if len(out) >= 2 and _AXIS[out[-1][0]] == _AXIS[f] == _AXIS[out[-2][0]]:
            continue
        out.append(f + rng.choice(["", "'", "2"]))
    return " ".join(out)
