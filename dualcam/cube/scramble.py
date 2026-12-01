"""Scrambles. `random_scramble`: WCA-style random-state — a uniformly random cube state (any of the 43 quintillion
reachable ones, equally likely), solved by Kociemba's two-phase algorithm (the `kociemba` package); the scramble is
that solution undone. States solvable in fewer than 2 moves are drawn again (as the WCA's scrambler does).

`random_move_scramble`: the earlier 20 random moves (no two turns of one face in a row, no three on one axis), kept as
a fallback if the solver is not installed.
"""

from __future__ import annotations

import random

from dualcam.cube.notation import format_alg, invert

_AXIS = {"U": 0, "D": 0, "R": 1, "L": 1, "F": 2, "B": 2}

# Facelet positions (0..53, faces U R F D L B as in state.py / Kociemba) of each corner and edge place, and the
# colours (face letters) of the piece that belongs there, in the same order (Kociemba's cubie definitions)
_U, _R, _F, _D, _L, _B = 0, 9, 18, 27, 36, 45
CORNER_FACELETS = [
    (_U + 8, _R + 0, _F + 2), (_U + 6, _F + 0, _L + 2), (_U + 0, _L + 0, _B + 2), (_U + 2, _B + 0, _R + 2),
    (_D + 2, _F + 8, _R + 6), (_D + 0, _L + 8, _F + 6), (_D + 6, _B + 8, _L + 6), (_D + 8, _R + 8, _B + 6),
]  # fmt: skip
CORNER_COLOURS = ["URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB"]
EDGE_FACELETS = [
    (_U + 5, _R + 1), (_U + 7, _F + 1), (_U + 3, _L + 1), (_U + 1, _B + 1),
    (_D + 5, _R + 7), (_D + 1, _F + 7), (_D + 3, _L + 7), (_D + 7, _B + 7),
    (_F + 5, _R + 3), (_F + 3, _L + 5), (_B + 5, _L + 3), (_B + 3, _R + 5),
]  # fmt: skip
EDGE_COLOURS = ["UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR"]


def _parity(perm: list[int]) -> int:
    seen, p = set(), 0
    for i in range(len(perm)):
        n, j = 0, i
        while j not in seen:
            seen.add(j)
            j = perm[j]
            n += 1
        if n:
            p ^= (n - 1) & 1
    return p


def random_state(rng: random.Random) -> str:
    """A uniformly random solvable state as 54 facelets (Kociemba's string)."""
    cp = list(range(8))
    ep = list(range(12))
    rng.shuffle(cp)
    rng.shuffle(ep)
    if _parity(cp) != _parity(ep):  # corner and edge permutations must have the same parity
        ep[0], ep[1] = ep[1], ep[0]
    co = [rng.randrange(3) for _ in range(7)]
    co.append(-sum(co) % 3)  # twists add up to a multiple of 3
    eo = [rng.randrange(2) for _ in range(11)]
    eo.append(sum(eo) % 2)  # flips add up to an even number
    f = ["U"] * 9 + ["R"] * 9 + ["F"] * 9 + ["D"] * 9 + ["L"] * 9 + ["B"] * 9
    for i in range(8):
        for n in range(3):
            f[CORNER_FACELETS[i][(n + co[i]) % 3]] = CORNER_COLOURS[cp[i]][n]
    for i in range(12):
        for n in range(2):
            f[EDGE_FACELETS[i][(n + eo[i]) % 2]] = EDGE_COLOURS[ep[i]][n]
    return "".join(f)


def random_scramble(rng: random.Random | None = None) -> str:
    """A WCA-style random-state scramble (falls back to random moves without the solver)."""
    try:
        import kociemba
    except ImportError:
        return random_move_scramble(rng=rng)
    rng = rng or random.SystemRandom()
    while True:
        solution = kociemba.solve(random_state(rng))
        if len(solution.split()) >= 2:
            return format_alg(invert(solution))


def random_move_scramble(length: int = 20, rng: random.Random | None = None) -> str:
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
