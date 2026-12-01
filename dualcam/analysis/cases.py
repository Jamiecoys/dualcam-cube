"""Which OLL / PLL case a last layer is, recognised by simulation: the cuber's own algs (Cube Academy, see
docs/cube-academy-algs.md) are tried in every hold and with every U turn before and after; the one that solves it names
the case. The PLL names were settled by simulation against one standard alg per case (tests/test_cases.py), not by
the site's page order, which put four of them off by one.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from dualcam.cube.notation import parse_alg
from dualcam.cube.state import NORMAL, Cube, move_sources, stickers

# Cube Academy PLL algs (cube.academy/pll-algs, 2026-12-01), named by simulation
PLL_ALGS = {
    "Ua": "(R U R' U) R' U' (R2 U' R') U R' U R",
    "Ub": "R' U R' U' (R3 U') R' U (R U R2)",
    "H": "M2 U' (M2 U2 M2) U' M2",
    "Z": "M' U' (M2 U') (M2 U') M' U2 M2",
    "Aa": "x (R' U R') D2 (R U' R') D2 R2 x'",
    "Ab": "x R2 D2 (R U R') D2 (R U' R) x'",
    "E": "x' (R U' R') D (R U R') D' (R U R') D (R U' R') D' x",
    "T": "(R U R' U') R' F (R2 U' R') U' (R U R' F')",
    "F": "R' U' F' (R U R' U') R' F (R2 U' R') U' (R U R') U R",
    "Ra": "(R U' R' U') R U R D (R' U' R D') R' U2 R'",
    "Rb": "(R' U2 R U2) R' F (R U R' U') R' F' R2",
    "Ja": "x R2 (F R F' R) U2 (r' U r) U2 x'",
    "Jb": "R U R' F' (R U R' U') R' F (R2 U' R')",
    "Y": "F (R U' R' U') R U R' F' (R U R' U') R' F R F'",
    "Na": "(R U R' U) R U R' F' (R U R' U') R' F (R2 U' R') U2 R U' R'",
    "Nb": "(R' U R U') R' (F' U' F) R U (R' U' R U') f R f'",
    "V": "(R' U R' U') R D' R' D R' U D' R2 U' R2 D R2",
    "Ga": "R2 (U R' U R') U' R U' R2 (D U') R' U R D'",
    "Gb": "D R' U' R (U D') R2 U R' U (R U' R U') R2",
    "Gc": "D R2 (U' R U' R) U R' U R2 (D' U) R U' R'",
    "Gd": "R U R' (U' D) R2 U' R U' (R' U R' U) R2 D'",
}

# Cube Academy OLL algs (cube.academy/oll-algs, all 57, read in Chrome 2026-12-01), named by the site's group and
# position in it (the site gives no OLL numbers)
OLL_ALGS = {
    "Solved Cross 1 (Sune)": "R U R' U (R U2 R')",
    "Solved Cross 2 (Anti-Sune)": "(R U2 R') U' R U' R'",
    "Solved Cross 3 (H)": "R U R' U (R U' R' U) R U2 R'",
    "Solved Cross 4 (Pi)": "R U2 (R2 U') (R2 U') R2 U2 R",
    "Solved Cross 5": "(R U R) D (R' U' R) D' R2",
    "Solved Cross 6": "R2 D' (R U' R') D (R U R)",
    "Solved Cross 7 (Headlights)": "R2 D (R' U2 R) D' (R' U2 R')",
    "T 1": "F (R U R' U') F'",
    "T 2": "(R U R' U') (R' F R F')",
    "Block 1": "(r U2 R') U' R U' r'",
    "Block 2": "(r' U2 R) U R' U r",
    "Edges Only 1": "(r U R' U') M (U R U' R')",
    "Edges Only 2": "(R U R' U') M' (U R U' r')",
    "Lightning 1": "r U R' U (R U2 r')",
    "Lightning 2": "R' F' (r U' r') F2 R",
    "Lightning 3": "r' (R2 U R' U R U2 R') U M'",
    "Lightning 4": "r (R2 U' R U' R' U2 R) U' M",
    "Lightning 5": "(f R' F' R) (U R U' R') S'",
    "Lightning 6": "f' (r U r' U') (r' F r S)",
    "P 1": "F (U R U' R') F'",
    "P 2": "R' (U' F' U F) R",
    "P 3": "R' U' F (U R U' R') F' R",
    "P 4": "S (R U R' U') (R' F R f')",
    "C 1": "R' U' (R' F R F') U R",
    "C 2": "f R f' U' r' U' R U M'",
    "Fish 1": "(F R' F' R) (U R U' R')",
    "Fish 2": "R U2 R2’ (F R F' R) U2 R'",
    "Fish 3": "(R U R' U') R' F (R2 U R' U') F'",
    "Fish 4": "R U R' U (R' F R F') R U2 R'",
    "W 1": "(R U R' U) R U' R' U' (R' F R F')",
    "W 2": "(L' U' L U') L' U L U (r U’ r’ F)",
    "Hook 1": "F (R U R' U') (R U R' U') F'",
    "Hook 2": "(F R' F' R) U2 (R U' R' U) R U2 R'",
    "Hook 3": "r U R' U (R U' R' U) R U2 r'",
    "Hook 4": "r' U' R U' (R' U R U') R' U2 r",
    "Hook 5": "r U' (r2’ U) (r2 U) r2’ U' r",
    "Hook 6": "r' U (r2 U') (r2’ U') r2 U r'",
    "Line 1": "F (U R U' R') (U R U' R') F'",
    "Line 2": "R' (F' U' F U') R U R' U R",
    "Line 3": "r U r' (U R U' R') (U R U' R') r U' r'",
    "Line 4": "R' F (R U R U') R2 F' R2 U' R' U (R U R')",
    "L 1": "r U r' (R U R' U') r U' r'",
    "L 2": "R' F' R (L' U' L U) R' F R",
    "L 3": "(F U R U') R2 F' R (U R U' R')",
    "L 4": "R' F (R U R') F' R (F U' F')",
    "Awkward 1": "r2 D' (r U r') D r2 U' (r' U' r)",
    "Awkward 2": "F U (R U2 R' U') (R U2 R' U') F'",
    "Awkward 3": "(R U R' U R U2 R') F (R U R' U') F'",
    "Awkward 4": "R' U' F2 u' (R U R') D R2 B",
    "Dot 1": "R U2 (R2 F R F') U2 (R' F R F')",
    "Dot 2": "f (U R U' R') S' (U R U' R') F'",
    "Dot 3": "(F R' F' R) U S' (R U' R') S",
    "Dot 4": "S' (R U R') S U' (R' F R F')",
    "Dot 5": "(r U R' U R U2 r’) (r’ U' R U' R' U2 r)",
    "Dot 6": "(R' F2 R2 U2 R') F’ (R U2 R2 F2 R)",
    "Dot 7": "S R' U' (R U) (R U) R U' R' S'",
    "Dot 8": "(R' F2 R2 U2 R') F (R U2 R2 F2 R)",
}


def _perm_of(alg: str) -> np.ndarray:
    p = np.arange(54)
    for m in parse_alg(alg):
        p = p[move_sources(m)]
    return p


@cache
def _holds_with_top(face: str) -> list[str]:
    """Holds (rotations from white top, green front) that bring `face` on top."""
    out = []
    for a in ["", "x", "x2", "x'", "z", "z'"]:
        for b in ["", "y", "y2", "y'"]:
            h = f"{a} {b}".strip()
            c = Cube.solved().apply(h)
            if int(c.stickers[4]) // 9 == "URFDLB".index(face):
                out.append(h)
    return out


@cache
def _held_perms(alg: str, face: str) -> list[np.ndarray]:
    """The alg done with `face` on top (each of 4 fronts), with every pre- and post-AUF, as sticker sources in the
    centres' frame. Rotations inside the alg are undone: what is left turns layers only."""
    out = []
    rotations = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]
    for h in _holds_with_top(face):
        for pre in ("", "U", "U2", "U'"):
            for post in ("", "U", "U2", "U'"):
                full = f"{h} {pre} {alg} {post}"
                # Undo the whole-cube rotation the alg ends in: centres back where they were
                p = _perm_of(full)
                end = Cube(p)
                fix = next(
                    x for x in rotations if all(int(s) // 9 == k for k, s in enumerate(end.apply(x).stickers[4::9]))
                )
                out.append(_perm_of(f"{full} {fix}"))
    return out


def _solves(colours: np.ndarray, perms: list[np.ndarray]) -> bool:
    for p in perms:
        c = colours[p].reshape(6, 9)
        if np.all(c == c[:, 4:5]):
            return True
    return False


def name_pll(colours: np.ndarray, last_face: str) -> str | None:
    """The PLL label of the cuber's alg that solves this last layer (None: none of them)."""
    if _solves(colours, _held_perms("", last_face)):
        return "skip"
    for name, alg in PLL_ALGS.items():
        if _solves(colours, _held_perms(alg, last_face)):
            return name
    return None


def name_oll(colours: np.ndarray, last_face: str) -> str | None:
    """The OLL label of the cuber's alg that orients this last layer (None: not one of the ~25 read)."""
    k = "URFDLB".index(last_face)

    def oriented(c):
        return bool(np.all(c[k * 9 : k * 9 + 9] == c[k * 9 + 4]))

    if oriented(colours):
        return "skip"
    for name, alg in OLL_ALGS.items():
        if any(oriented(colours[p]) for p in _held_perms(alg, last_face)):
            return name
    return None


# --- structure of a PLL from the pieces ---


def _ll_pieces(face: str) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    n = NORMAL[face]
    sides = [f for f in "URFDLB" if NORMAL[f] != n and NORMAL[f] != tuple(-x for x in n)]
    edges = [(face, s) for s in sides]
    corners = []
    for i, a in enumerate(sides):
        for b in sides[i + 1 :]:
            if NORMAL[a] != tuple(-x for x in NORMAL[b]):
                corners.append((face, a, b))
    return edges, corners


def _cycles(colours: np.ndarray, pieces: list[tuple[str, ...]]) -> list[int]:
    """Lengths (> 1) of the cycles the pieces are permuted in, pieces told apart by their colours."""
    index = {st: k for k, st in enumerate(stickers())}
    centre = {f: int(colours["URFDLB".index(f) * 9 + 4]) for f in "URFDLB"}
    home = [frozenset(centre[f] for f in cubie) for cubie in pieces]
    where = []
    for cubie in pieces:
        pos = tuple(sum(NORMAL[f][i] for f in cubie) for i in range(3))
        where.append(home.index(frozenset(int(colours[index[(pos, NORMAL[f])]]) for f in cubie)))
    seen, lengths = set(), []
    for s0 in range(len(where)):
        n, x = 0, s0
        while x not in seen:
            seen.add(x)
            x = where[x]
            n += 1
        if n > 1:
            lengths.append(n)
    return sorted(lengths)


def pll_cycles(colours: np.ndarray, last_face: str) -> tuple[list[int], list[int]]:
    """How the last layer's corners and edges are permuted (cycle lengths), after the U turn that leaves the fewest
    out of place: a check on a case name (U: edges [3]; A: corners [3]; E: corners [2, 2]; H, Z: edges [2, 2]…)."""
    from dualcam.decode.session import in_hold

    edges, corners = _ll_pieces(last_face)
    held = _holds_with_top(last_face)[0]
    best = None
    for auf in ("", "U", "U2", "U'"):
        c = colours
        for t in in_hold(auf, held) if auf else []:
            c = c[_perm_of(t)]
        k, e = _cycles(c, corners), _cycles(c, edges)
        if best is None or sum(k) + sum(e) < sum(best[0]) + sum(best[1]):
            best = (k, e)
    return best
