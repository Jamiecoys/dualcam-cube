"""The last layer looked at alg by alg: how many looks each step took (2-look OLL / PLL), which case each look was,
and whether the moves done were the cuber's own alg for that case (Cube Academy, see cases.py).

Moves are compared as face turns in the centres' frame (wide moves, slices and rotations worked out), under each of
the four holds with the last layer on top, so the hold, a rotation the notation got wrong, or writing r for L x do
not count as differences. U turns before and after an alg (AUF) are free.

Verdicts per look:
- "clean": the cuber's alg for the case;
- "wrong alg": the cuber's alg for another case (a recognition mistake);
- "slip": close to the right alg but a few turns differ (a wrong turn inside the alg, or a misread by the cameras);
- "other": not one of the cuber's algs.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS, name_oll, name_pll
from dualcam.analysis.cfop import FACES, OPPOSITE, _perm
from dualcam.analysis.coach import _ll_state, _row_towards
from dualcam.cube.notation import parse_alg
from dualcam.cube.state import Cube

LOOK_PAUSE_MS = 250.0  # a second look needs at least this pause between two turns
_ROTATIONS = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]
_SUFFIX = {1: "", 2: "2", 3: "'"}


@cache
def _centre_source(rotation: str) -> dict[str, str]:
    """After `rotation`, which face's centre sits on each face."""
    c = Cube.solved().apply(rotation).stickers
    return {f: FACES[int(c[k * 9 + 4]) // 9] for k, f in enumerate(FACES)}


@cache
def _as_faces(token: str) -> tuple[tuple[tuple[str, int], ...], str]:
    """A move as (face turns, whole-cube rotation) with the same effect: R → ((R, 1),), ''; r → ((L, 1),), x; M →
    ((R, 1), (L, 3)), x'. Found by search on the cube model, so no identity is written by hand."""
    target = Cube.solved().apply(token)
    for rot in _ROTATIONS:
        for a in FACES[:3]:
            b = FACES[OPPOSITE[FACES.index(a)]]
            for na in range(4):
                for nb in range(4):
                    seq = " ".join(f + _SUFFIX[n] for f, n in ((a, na), (b, nb)) if n)
                    if Cube.solved().apply(f"{seq} {rot}") == target:
                        return tuple((f, n) for f, n in ((a, na), (b, nb)) if n), rot
    raise ValueError(f"no face-turn form for {token}")


def face_turns_of(alg: str | list[str]) -> list[tuple[str, int]]:
    """An alg (cuber's notation) as face turns in the frame of its starting hold: rotations followed through."""
    tokens = alg if isinstance(alg, list) else [str(m) for m in parse_alg(alg.replace("’", "'"))]
    where = {f: f for f in FACES}  # cuber's face → the face of the starting hold it is on now
    out = []
    for tok in tokens:
        turns, rot = _as_faces(tok)
        out.extend((where[f], n) for f, n in turns)
        if rot:
            src = _centre_source(rot)
            where = {f: where[src[f]] for f in FACES}
    return out


def _canon(turns: list[tuple[str, int]], top: str) -> list[str]:
    """Face turns merged per axis run (turns on one axis commute; a slice is two of them), U-layer turns at both ends
    dropped (the AUF), as tokens."""
    runs: list[tuple[str, dict[str, int]]] = []
    for f, n in turns:
        axis = min(f, FACES[OPPOSITE[FACES.index(f)]])
        if runs and runs[-1][0] == axis:
            runs[-1][1][f] = (runs[-1][1].get(f, 0) + n) % 4
        else:
            runs.append((axis, {f: n % 4}))
    out = []
    for _, faces in runs:
        out.append([f + _SUFFIX[n] for f in FACES if (n := faces.get(f, 0))])
    out = [r for r in out if r]
    for end in (0, -1):  # the top's own turns in the first and last runs (a D turn with them stays)
        while out:
            out[end] = [t for t in out[end] if t[0] != top]
            if out[end]:
                break
            out.pop(end)
    return [t for run in out for t in run]


def _distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@cache
def _alg_forms(alg: str, mirrored: bool = False) -> tuple[tuple[str, ...], ...]:
    """The alg's canonical face turns in each of the 4 holds with U on top (relabelled into the centres' frame with
    the last layer on U), so a done step is compared in its own frame. Mirrored: done with the other hand (left and
    right swapped, every turn the other way)."""
    base = face_turns_of(alg)
    if mirrored:
        base = [({"R": "L", "L": "R"}.get(f, f), 4 - n) for f, n in base]
    forms = []
    for y in ("", "y", "y2", "y'"):
        src = _centre_source(y)
        forms.append(tuple(_canon([(src[f], n) for f, n in base], "U")))
    return tuple(forms)


@cache
def _to_u_top(last: str) -> dict[str, str]:
    """Relabelling of faces that puts face `last` on U (any one of the holds; the 4 alg forms cover the rest)."""
    for rot in _ROTATIONS:
        src = _centre_source(rot)
        if src["U"] == last:
            return {v: k for k, v in src.items()}
    raise ValueError(last)


Algs = dict[str, str | list[str]]  # case → the cuber's alg, or several (the main one first)


def _each(v: str | list[str]) -> list[str]:
    return [v] if isinstance(v, str) else list(v)


def _score(done: list[str], alg: str | list[str]) -> tuple[int, bool, str]:
    """Turns between the done look and the closest of the case's algs (either hand): (turns, mirrored, that alg)."""
    return min((_distance(done, list(f)), m, a) for a in _each(alg) for m in (False, True) for f in _alg_forms(a, m))


def _prefix(done: list[str], alg: str | list[str]) -> tuple[int, bool] | None:
    """If the look starts with a whole alg of the case (either hand) and goes on: (turns after it, mirrored)."""
    for m, a in ((m, a) for a in _each(alg) for m in (False, True)):
        for f in _alg_forms(a, m):
            if len(done) > len(f) and tuple(done[: len(f)]) == f:
                return len(done) - len(f), m
    return None


def _sequence(done: list[str], algs: Algs) -> list[tuple[str, bool]] | None:
    """The look as two or more of the cuber's algs in a row (U turns between them free), fewest algs; None if not."""
    forms = [
        (name, m, f) for name, v in algs.items() for a in _each(v) for m in (False, True) for f in _alg_forms(a, m)
    ]
    best: dict[int, list[tuple[str, bool]]] = {0: []}
    for i in range(len(done) + 1):
        if i not in best:
            continue
        j = i
        while j < len(done) and done[j][0] == "U":
            j += 1
        if j == len(done):
            if len(best[i]) >= 2 and (len(done) not in best or len(best[i]) < len(best[len(done)])):
                best[len(done)] = best[i]
            continue
        for name, m, f in forms:
            k = j + len(f)
            if f and tuple(done[j:k]) == f and (k not in best or len(best[i]) + 1 < len(best[k])):
                best[k] = best[i] + [(name, m)]
    seq = best.get(len(done))
    return seq if seq and len(seq) >= 2 else None


def judge(done_turns: list[str], last: str, case: str | None, algs: Algs) -> dict:
    """Compare one look's face turns (centres' frame) with the cuber's algs; `case`: the case it was."""
    relabel = _to_u_top(last)
    core = _canon([(relabel[t[0]], {"": 1, "2": 2, "'": 3}[t[1:]]) for t in done_turns], "U")
    scored = sorted((*_score(core, alg), name) for name, alg in algs.items())
    best_d, best_m, best_alg, best = scored[0]
    own_d, own_m, own_alg = _score(core, algs[case]) if case in algs else (None, False, None)
    # the case's alg shown: the one matched (one of several), else its main one
    out = {"case": case, "alg": own_alg if own_d == 0 else _each(algs[case])[0] if case in algs else None}
    out["turns"] = len(core)

    def hand(m: bool) -> str:
        return " mirrored (other hand)" if m else ""

    if own_d == 0:
        return {**out, "verdict": "clean", "mirrored": own_m, "text": f"your alg{hand(own_m)}"}
    if best_d == 0:  # another of the cuber's algs that solves this case too (e.g. a left-hand Sune for Anti-Sune)
        return {
            **out,
            "verdict": "clean",
            "via": best,
            "via_alg": best_alg,
            "mirrored": best_m,
            "text": f"your {best} alg{hand(best_m)}",
        }
    if (seq := _sequence(core, algs)) is not None:
        names = ", then ".join(f"your {n} alg{hand(m)}" for n, m in seq)
        return {**out, "verdict": "several algs", "sequence": [n for n, _ in seq], "text": names}
    # A whole alg for another case first, then more turns: the case was misrecognised
    for name, alg in algs.items():
        if name != case and (pre := _prefix(core, alg)) is not None:
            extra, m = pre
            return {
                **out,
                "verdict": "wrong alg",
                "did": name,
                "extra": extra,
                "text": f"did your {name} alg{hand(m)} first, then {extra} turns to fix it",
            }
    own_len = min(len(_alg_forms(a)[0]) for a in _each(algs[case])) if case in algs else 0
    if own_d is not None and own_d <= max(2, own_len // 4):
        s = "s" if own_d > 1 else ""
        return {**out, "verdict": "slip", "off": own_d, "text": f"{own_d} turn{s} off your alg: a slip or a misread"}
    return {**out, "verdict": "other", "text": "not one of your algs"}


def _edge_shape(colours: np.ndarray, last: str) -> str:
    """Which edges are oriented on the last face: dot, L (two adjacent), line (two opposite)."""
    k = FACES.index(last)
    face, top = colours[k * 9 : k * 9 + 9], colours[k * 9 + 4]
    up = {i for i in (1, 3, 5, 7) if face[i] == top}
    if len(up) == 2:
        return "line" if up in ({1, 7}, {3, 5}) else "L"
    return "dot" if not up else "cross"


def _corner_shape(colours: np.ndarray, last: str) -> str:
    """How the last layer's corners are permuted: headlights (one side's two corners match: an adjacent swap) or
    diagonal (no side matches)."""
    c = colours.reshape(6, 9)
    k = FACES.index(last)
    sides = [f for i, f in enumerate(FACES) if i not in (k, OPPOSITE[k])]
    rows = {f: _row_towards(f, last) for f in sides}
    matching = sum(int(c[FACES.index(f)][rows[f][0]] == c[FACES.index(f)][rows[f][2]]) for f in sides)
    return "solved" if matching == 4 else "headlights" if matching else "diagonal"


def _first_look_end(name: str, before: np.ndarray, moves: list[str], times: list[float], last: str) -> int | None:
    """Where a 2-look step's first look ends (index of its last turn): a point where the first look's goal is met
    (edges oriented / corners permuted) but the step's is not, followed by a pause; the longest such pause."""
    if _ll_state(before, last)[0 if name == "OLL" else 2]:
        return None  # nothing for a first look to do
    s, best = before.copy(), None
    for i, tok in enumerate(moves[:-1]):
        s = s[_perm(tok)]
        eo, oriented, cp, solved = _ll_state(s, last)
        done_first = (eo and not oriented) if name == "OLL" else (cp and name_pll(s, last) not in (None, "skip"))
        if not done_first:
            continue
        gap = times[i + 1] - times[i]
        if gap >= LOOK_PAUSE_MS and (best is None or gap > best[0]):
            best = (gap, i)
    return None if best is None else best[1]


def with_extra(main: dict[str, str], extra: dict[str, list[str]] | None) -> Algs:
    """The cuber's algs per case: the Cube Academy one first, then any they added (cases library)."""
    return {name: [alg, *(extra or {}).get(name, [])] for name, alg in main.items()}


def last_layer(
    start: np.ndarray, cfop: dict, turns: list[tuple[str, float]], extra: dict[str, dict[str, list[str]]] | None = None
) -> dict:
    """Per OLL / PLL step: its looks, each look's case, shape (first looks) and verdict. `turns`: the solve's face
    turns with times, the stages' moves in order; `extra`: algs the cuber added ({"OLL": {case: [alg…]}, "PLL": …})."""
    if not cfop.get("cross_face"):
        return {}
    last = FACES[OPPOSITE[FACES.index(cfop["cross_face"])]]
    state = start.copy()
    k0 = next((i for i, (_, t) in enumerate(turns) if cfop["stages"] and t >= cfop["stages"][0]["start_ms"]), 0)
    out: dict[str, dict] = {}
    for st in cfop["stages"]:
        before, moves = state.copy(), st["moves"]
        times = [t for _, t in turns[k0 : k0 + len(moves)]]
        k0 += len(moves)
        for tok in moves:
            state = state[_perm(tok)]
        if st["name"] not in ("OLL", "PLL") or not moves:
            continue
        name = st["name"]
        algs = with_extra(OLL_ALGS if name == "OLL" else PLL_ALGS, (extra or {}).get(name))
        namer = name_oll if name == "OLL" else name_pll
        if len(times) != len(moves):
            times = [st["start_ms"] + i for i in range(len(moves))]  # no pauses known: one look
        split = _first_look_end(name, before, moves, times, last)
        if split is None:
            looks = [{**judge(moves, last, namer(before, last), algs), "part": name}]
        else:
            mid = before.copy()
            for tok in moves[: split + 1]:
                mid = mid[_perm(tok)]
            first = judge(moves[: split + 1], last, None, algs)
            if first.get("via"):  # a first look has no case of its own: name it by the alg it was
                first["case"] = first["via"]
                first["alg"] = first.pop("via_alg", None) or _each(algs[first["case"]])[0]
            shape = _edge_shape(before, last) if name == "OLL" else _corner_shape(before, last)
            looks = [
                {**first, "part": "edges" if name == "OLL" else "corners", "shape": shape},
                {
                    **judge(moves[split + 1 :], last, namer(mid, last), algs),
                    "part": "corners" if name == "OLL" else "edges",
                },
            ]
            looks[1]["start_ms"] = times[split + 1]
        looks[0]["start_ms"] = times[0]
        out[name] = {"looks": looks, "two_look": split is not None}
    return out


def _find_alg(moves: list[str], last: str, algs: Algs, min_start: int = 4) -> tuple[int, str, str] | None:
    """The first place (index into the face turns) where a whole alg of the cuber's starts, matched exactly as face
    turns in any hold, either hand: (index, case, that alg). The cameras can miss or misplace a turn just before."""
    relabel = _to_u_top(last)
    lens = {a: len(_alg_forms(a)[0]) for v in algs.values() for a in _each(v)}
    for i in range(min_start, len(moves)):
        if moves[i][0] == last:
            continue  # an alg does not start with a U turn (that is the AUF)
        for name, v in algs.items():
            for a in _each(v):
                n = lens[a]
                for j in range(i + max(1, n - 1), min(len(moves), i + n + 3) + 1):
                    core = _canon([(relabel[t[0]], {"": 1, "2": 2, "'": 3}[t[1:]]) for t in moves[i:j]], "U")
                    if any(tuple(core) == f for m in (False, True) for f in _alg_forms(a, m)):
                        return i, name, a
    return None


def pll_in_oll(stages: list[dict], turns: list[tuple[str, float]], last: str, extra: dict | None = None) -> dict | None:
    """A PLL the cameras ran into the OLL step: PLL came out empty (a skip) but the OLL step's turns contain one of
    the cuber's PLL algs whole, a misread turn before it having kept the top from ever showing oriented. The steps
    are split where that alg starts; returns {"case", "alg"} (and changes `stages` in place), or None."""
    names = [s["name"] for s in stages]
    if "OLL" not in names:
        return None
    o = names.index("OLL")
    p = o + 1 if o + 1 < len(stages) and stages[o + 1]["name"] == "PLL" else None
    if p is not None and len(stages[p]["moves"]) > 1:
        return None  # a PLL was found the ordinary way
    oll = stages[o]
    hit = _find_alg(oll["moves"], last, with_extra(PLL_ALGS, (extra or {}).get("PLL")))
    if hit is None:
        return None
    i, case, alg = hit
    offset = sum(len(s["moves"]) for s in stages[:o])
    times = [t for _, t in turns[offset : offset + len(oll["moves"])]]
    if len(times) != len(oll["moves"]):
        return None
    prev_end = stages[o - 1]["end_ms"] if o else oll["start_ms"] - oll["recognition_ms"]
    end = stages[p]["end_ms"] if p is not None else oll["end_ms"]
    pll_moves = oll["moves"][i:] + (stages[p]["moves"] if p is not None else [])
    new_oll = {**oll, "moves": oll["moves"][:i], "end_ms": times[i - 1], "time_ms": times[i - 1] - prev_end}
    new_oll["tps"] = len(new_oll["moves"]) / max((times[i - 1] - oll["start_ms"]) / 1000, 1e-3)
    new_pll = {
        "name": "PLL",
        "moves": pll_moves,
        "start_ms": times[i],
        "end_ms": end,
        "recognition_ms": times[i] - times[i - 1],
        "time_ms": end - times[i - 1],
        "tps": len(pll_moves) / max((end - times[i]) / 1000, 1e-3),
    }
    stages[o] = new_oll
    if p is not None:
        stages[p] = new_pll
    else:
        stages.insert(o + 1, new_pll)
    return {"case": case, "alg": alg}
