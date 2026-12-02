"""Top-view pictures of OLL / PLL cases, as cubing sites draw them: the last layer seen from above (yellow on top,
green in front) with the side stickers around it. The case is set up by undoing the cuber's own alg for it (Cube
Academy, see cases.py), so the picture shows exactly the case that alg solves, without a U turn before. OLL pictures
show only the yellow stickers; PLL pictures show every colour and arrows from each piece to where it goes.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS
from dualcam.cube.notation import invert
from dualcam.cube.state import Cube

# white red green yellow orange blue, then grey for "not the top colour"
PALETTE = ["#ffffff", "#d62d20", "#18a558", "#ffd500", "#ff8c1a", "#1f5fd6", "#4a4f57"]
GREY = 6
YELLOW, GREEN = 3, 2
_ROTATIONS = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]


def case_colours(alg: str) -> np.ndarray:
    """The 54 colours of the case `alg` solves, yellow top and green front (rotations in the alg undone)."""
    c = Cube.solved().apply("z2").apply(invert(alg))
    fix = next(r for r in _ROTATIONS if (k := c.apply(r).colors())[4] == YELLOW and k[22] == GREEN)
    return c.apply(fix).colors()


def _layout(colours: np.ndarray) -> dict[str, list[int]]:
    """The last layer as seen from above: U's 3x3 (back row first) and the side rows around it, each listed in
    drawing order (back left→right, front left→right, left back→front, right back→front)."""
    face = colours.reshape(6, 9)
    u, r, f, _d, lft, b = face
    return {
        "top": u.tolist(),
        "back": b[2::-1].tolist(),  # B's top row is seen from behind: reversed
        "front": f[0:3].tolist(),
        "left": lft[0:3].tolist(),  # L's right is towards the front
        "right": r[2::-1].tolist(),  # R's right is towards the back
    }


def _pll_arrows(colours: np.ndarray) -> list[tuple[int, int]]:
    """For each last-layer piece out of place: (cell it is in, cell it goes to), cells numbered 0..8 on U."""
    lay = _layout(colours)
    side_of_cell = {  # U cell -> the side stickers of that piece, as (side, index in its drawing order)
        0: [("back", 0), ("left", 0)], 1: [("back", 1)], 2: [("back", 2), ("right", 0)],
        3: [("left", 1)], 5: [("right", 1)],
        6: [("front", 0), ("left", 2)], 7: [("front", 1)], 8: [("front", 2), ("right", 2)],
    }  # fmt: skip
    centre = {"back": 5, "front": 2, "left": 1, "right": 4}  # side colours when solved (yellow top, green front)
    home = {frozenset(centre[s] for s, _ in sides): cell for cell, sides in side_of_cell.items()}
    out = []
    for cell, sides in side_of_cell.items():
        goes = home[frozenset(lay[s][i] for s, i in sides)]
        if goes != cell:
            out.append((cell, goes))
    return out


def case_svg(kind: str, name: str, size: int = 120, arrows: bool = True) -> str | None:
    """SVG picture of an OLL ("oll") or PLL ("pll") case by its name in cases.py (None: unknown name). Without
    arrows, a PLL is told only by its side stickers (as in recognition practice)."""
    algs = OLL_ALGS if kind == "oll" else PLL_ALGS if kind == "pll" else {}
    if name not in algs:
        return None
    return _svg(kind, algs[name], size, arrows)


def pll_colours(alg: str) -> np.ndarray:
    """A PLL case as drawn: the U turn after the alg (some algs end with one) chosen to leave the fewest pieces out
    of place, so the arrows show the case, not the case plus a U turn."""
    return min(
        (case_colours(f"{alg} {auf}") for auf in ("", "U", "U2", "U'")),
        key=lambda c: len(_pll_arrows(c)),
    )


@cache
def _svg(kind: str, alg: str, size: int, arrows: bool = True) -> str:
    colours = case_colours(alg) if kind == "oll" else pll_colours(alg)
    if kind == "oll":
        colours = np.where(colours == YELLOW, YELLOW, GREY)
    lay = _layout(colours)
    cell, strip, gap = 30, 9, 3  # units: the picture is drawn in a 120 box then scaled
    o = strip + gap  # top-left of the 3x3

    def rect(x, y, w, h, c):
        style = 'stroke="#222" stroke-width="1"'
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{PALETTE[c]}" {style}/>'

    parts = []
    for i, c in enumerate(lay["top"]):
        parts.append(rect(o + (i % 3) * (cell + 1), o + (i // 3) * (cell + 1), cell, cell, c))
    span = o + 3 * (cell + 1) + gap - 1
    for i in range(3):
        x = o + i * (cell + 1)
        parts.append(rect(x, 0, cell, strip, lay["back"][i]))
        parts.append(rect(x, span, cell, strip, lay["front"][i]))
        parts.append(rect(0, x, strip, cell, lay["left"][i]))
        parts.append(rect(span, x, strip, cell, lay["right"][i]))
    if kind == "pll" and arrows:
        parts.append(
            '<defs><marker id="h" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#111"/></marker></defs>'
        )
        moves = _pll_arrows(colours)
        pairs = {(a, b) for a, b in moves}
        for a, b in moves:
            if (b, a) in pairs and a > b:
                continue  # a swap: one arrow with two heads
            both = (b, a) in pairs
            ax, ay = o + (a % 3) * (cell + 1) + cell / 2, o + (a // 3) * (cell + 1) + cell / 2
            bx, by = o + (b % 3) * (cell + 1) + cell / 2, o + (b // 3) * (cell + 1) + cell / 2
            # stop short of the centres so the heads sit inside the cells
            dx, dy = bx - ax, by - ay
            n = (dx * dx + dy * dy) ** 0.5 or 1
            k = 7 / n
            start = ' marker-start="url(#h)"' if both else ""
            parts.append(
                f'<line x1="{ax + dx * k:.1f}" y1="{ay + dy * k:.1f}" x2="{bx - dx * k:.1f}" y2="{by - dy * k:.1f}" '
                f'stroke="#111" stroke-width="2.5" marker-end="url(#h)"{start}/>'
            )
    total = span + strip
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" width="{size}" height="{size}">'
        + "".join(parts)
        + "</svg>"
    )


def net_svg(alg: str, cell: int = 14) -> str:
    """The cube after `alg` (white on top, green in front) unfolded around the top face, like opening a box: each side
    face turned so the edge it shares with the top is drawn against the top (blue above, orange left, red right,
    green below), and the bottom hanging off the front."""
    c = Cube.solved().apply(alg).colors().reshape(6, 9)
    u, r, f, d, lft, b = (face.reshape(3, 3) for face in c)
    blocks = {
        (1, 0): np.rot90(b, 2),  # its top edge (against white) turned down
        (0, 1): np.rot90(lft, -1),  # top edge turned right
        (1, 1): u,
        (2, 1): np.rot90(r, 1),  # top edge turned left
        (1, 2): f,
        (1, 3): d,  # its top edge is the one against the front
    }
    gap = 3
    size = 3 * cell + gap
    parts = []
    for (bx, by), face in blocks.items():
        for i in range(3):
            for j in range(3):
                x, y = bx * size + j * cell, by * size + i * cell
                parts.append(
                    f'<rect x="{x}" y="{y}" width="{cell - 1}" height="{cell - 1}" rx="2" '
                    f'fill="{PALETTE[int(face[i, j])]}" stroke="#222" stroke-width="0.6"/>'
                )
    w, h = 3 * size - gap, 4 * size - gap
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
        + "".join(parts)
        + "</svg>"
    )
