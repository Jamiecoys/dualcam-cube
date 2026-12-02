"""F2L advice: at each pair, which pair the cuber's known solutions would have solved in the fewest moves, and how
their own solution of the pair they chose compares with the shortest known one.

The known solutions are the cuber's F2L algs (data/f2l_algs.json, kept out of git: theirs, for personal use), written
for the front slots. Every slot's version is derived: the mirror (R and L swapped, turns reversed) and the back slots
(the cube's front and back swapped, as done without a rotation). No case recognition is needed: each solution, with a
U turn before it or not, is tried on the cube as it was, and counts for a pair when it solves that pair while keeping
the cross and the pairs already solved."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from dualcam.cube.notation import format_alg, parse_alg
from dualcam.cube.state import Cube

# Facelets (URFDLB, 9 each) of each slot's edge and corner, the cross on the bottom
SLOTS = {
    "FR": (23, 12, 26, 15, 29),
    "FL": (21, 41, 24, 44, 27),
    "BR": (14, 48, 17, 51, 35),
    "BL": (50, 39, 53, 42, 33),
}
# The cross: the bottom face's edges and the side stickers next to them
CROSS = (28, 30, 32, 34, 25, 16, 52, 43)
# The two side faces of each slot (for its colours)
SLOT_FACES = {"FR": ("F", "R"), "FL": ("F", "L"), "BR": ("B", "R"), "BL": ("B", "L")}
_FACE_INDEX = {f: k for k, f in enumerate("URFDLB")}
_PRE = ("", "U", "U'", "U2")


def _centre(i: int) -> int:
    return 9 * (i // 9) + 4


def slots_solved(c: Cube) -> set[str]:
    f = c.facelets()
    return {k for k, idx in SLOTS.items() if all(f[i] == f[_centre(i)] for i in idx)}


def pair_of(c: Cube, slot: str) -> frozenset[str]:
    """The slot's pair by its two colours (a d move turns the slots under their names: colours stay right)."""
    f = c.facelets()
    return frozenset(f[_FACE_INDEX[x] * 9 + 4] for x in SLOT_FACES[slot])


def pairs_solved(c: Cube) -> set[frozenset[str]]:
    return {pair_of(c, k) for k in slots_solved(c)}


def cross_solved(c: Cube) -> bool:
    f = c.facelets()
    return all(f[i] == f[_centre(i)] for i in CROSS)


def _turn(tok: str, faces: dict[str, str], reverse: bool) -> str:
    head, tail = tok[0], tok[1:]
    head = faces.get(head, head)
    if reverse:
        tail = {"": "'", "'": "", "2": "2"}.get(tail, tail)
    return head + tail


_MIRROR = {"R": "L", "L": "R", "r": "l", "l": "r"}  # through the M plane: every turn reversed
_BACK = {"R": "L", "L": "R", "F": "B", "B": "F", "r": "l", "l": "r", "f": "b", "b": "f"}  # y2: same turn directions


def variants(alg: str) -> set[str]:
    """The alg for its own slot, the mirrored slot, and both back slots."""
    toks = [str(m) for m in parse_alg(alg)]
    out = set()
    for mirror in (False, True):
        for back in (False, True):
            t = [_turn(x, _MIRROR, True) if mirror else x for x in toks]
            # turned to the back (y2): faces swap, turns keep their direction; S and M follow F and L, which swap
            t = [_turn(x, _BACK, x[0] in "SM") if back else x for x in t]
            out.add(" ".join(t))
    return out


def candidates(algs: dict[str, list[str]]) -> tuple[tuple[int, str, str], ...]:
    """(moves, alg, case) for every known solution in every slot's version, with a U turn before it or not, shortest
    first (so the first that works is the best)."""
    seen: dict[str, tuple[int, str]] = {}
    for case, lst in algs.items():
        if case.startswith("_"):
            continue
        for alg in lst:
            for v in variants(alg):
                for pre in _PRE:
                    seq = merge(f"{pre} {v}")
                    if seq not in seen:
                        seen[seq] = (count(seq), case)
    return tuple(sorted(((n, a, c) for a, (n, c) in seen.items()), key=lambda x: (x[0], "B" in x[1], x[1])))


@lru_cache(maxsize=4)
def _library(path: str, mtime: float) -> tuple[tuple[int, str, str], ...]:
    return candidates(json.loads(Path(path).read_text()))


def library(root: Path) -> tuple[tuple[int, str, str], ...]:
    """Every known solution as candidates (see `candidates`); empty without the cuber's file."""
    path = root.parent / "f2l_algs.json"
    if not path.exists():
        return ()
    return _library(str(path), path.stat().st_mtime)


def merge(alg: str) -> str:
    """Neighbouring turns of the same layer joined (U' U2 → U, U U' → nothing)."""
    out: list[tuple[str, int]] = []
    for tok in str(format_alg(parse_alg(alg))).split():
        face, q = tok[0], {"": 1, "2": 2, "'": 3}[tok[1:]] if tok[1:] in ("", "2", "'") else 0
        if q and out and out[-1][0] == face and face not in "xyz":
            q = (out[-1][1] + q) % 4
            out.pop()
            if q:
                out.append((face, q))
            continue
        out.append((face, q) if q else (tok, -1))
    return " ".join(f if q < 0 else f + {1: "", 2: "2", 3: "'"}[q] for f, q in out)


def count(alg: str) -> int:
    """Moves in the outer-turn metric (a half turn is one move; rotations are not moves)."""
    return sum(1 for m in str(format_alg(parse_alg(alg))).split() if m[0] not in "xyz")


def best_for(state: Cube, slot: str, lib) -> tuple[int, str, str] | None:
    """The shortest known solution solving the pair of `slot` on `state` while keeping the cross and the pairs
    solved already: (moves, alg, case)."""
    target, keep = pair_of(state, slot), pairs_solved(state)
    for n, seq, case in lib:  # shortest first: the first that works is the best
        c = state.apply(seq)
        done = pairs_solved(c)
        if target in done and keep <= done and cross_solved(c):
            return n, seq, case
    return None


def pair_name(state: Cube, slot: str, colour_names: list[str]) -> str:
    cols = state.colors()
    a, b = (int(cols[_FACE_INDEX[f] * 9 + 4]) for f in SLOT_FACES[slot])
    return f"{colour_names[a]}–{colour_names[b]}"


def advise(setup: str, events: list[dict], stages: list[dict], lib, colour_names: list[str]) -> dict:
    """Per F2L step (of the solve as written for the cuber: cross on the bottom): the pair they solved and their
    move count, the shortest known solution of that pair, and of each other pair still open then."""
    if not lib:
        return {}
    cube = Cube.solved().apply(setup)
    out: dict[str, dict] = {}
    k = 0
    for i, st in enumerate(stages):
        last = i == len(stages) - 1
        seg = [e for e in events[k:] if e["t"] <= st["end_ms"] + 1 or last]
        k += len(seg)
        if st["name"].startswith("F2L") and cross_solved(cube):
            before = cube
            rotations = [e["token"] for e in seg if e["kind"] == "rotation"]
            # the pairs as they were when the step began, in the hold it was done in (its first rotation)
            lead = []
            for e in seg:
                if e["kind"] != "rotation":
                    break
                lead.append(e["token"])
            view = before.apply(" ".join(lead)) if lead else before
            turns = [e["token"] for e in seg if e["kind"] != "rotation"]
            after = cube.apply(" ".join(e["token"] for e in seg)) if seg else cube
            had = slots_solved(view)
            made = slots_solved(view.apply(" ".join(turns))) - had if turns else set()
            if len(made) != 1:  # no pair, or several at once (a misread stretch): nothing sound to compare
                out[st["name"]] = {
                    "note": "the moves read here finish no pair: some were misread, so no advice"
                    if not made
                    else f"the moves read here finish {len(made)} pairs at once: some were misread, so no advice"
                }
                cube = after
                continue
            options = {}
            for slot in SLOTS:
                if slot in had:
                    continue
                got = best_for(view, slot, lib)
                options[slot] = {
                    "pair": pair_name(view, slot, colour_names),
                    "moves": got[0] if got else None,
                    "alg": got[1] if got else None,
                    "case": got[2] if got else None,
                }
            done = sorted(made)[0] if made else None
            mine = options.get(done) if done else None
            ranked = sorted((v["moves"], s) for s, v in options.items() if v["moves"] is not None)
            out[st["name"]] = {
                "slot": done,
                "pair": mine["pair"] if mine else None,
                "your_moves": count(merge(" ".join(turns))) if turns else 0,  # counted as the known ones
                "rotations": len(rotations) - len(lead),
                "known_best": mine if mine and mine["moves"] is not None else None,
                "cheapest": {"slot": ranked[0][1], **options[ranked[0][1]]} if ranked else None,
                "options": options,
            }
            cube = after
        else:
            cube = cube.apply(" ".join(e["token"] for e in seg)) if seg else cube
    return out
