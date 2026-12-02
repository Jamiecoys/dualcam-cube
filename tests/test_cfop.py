import numpy as np

from dualcam.analysis.cfop import cross_solved, slots_solved, split
from dualcam.cube.notation import format_alg, invert, parse_alg
from dualcam.cube.state import Cube

T_PERM = "R U R' U' R' F R2 U' R' U' R U R' F'"
SUNE = "R U R' U R U2 R'"


def timed(alg: str, t0=1000.0, dt=150.0):
    return [(str(m), t0 + k * dt) for k, m in enumerate(parse_alg(alg))]


def test_solved_cube_has_cross_and_slots_everywhere():
    c = Cube.solved().colors()
    assert all(cross_solved(c, f) for f in "URFDLB")
    assert all(slots_solved(c, f) == 4 for f in "URFDLB")
    r = Cube.solved().apply("R").colors()
    assert not cross_solved(r, "U") and cross_solved(r, "L")
    assert slots_solved(r, "L") == 4 and slots_solved(r, "U") == 2


def test_pll_only():
    start = Cube.solved().apply(format_alg(invert(T_PERM))).colors()
    out = split(start, timed(T_PERM))
    names = [s["name"] for s in out["stages"]]
    assert names == ["cross", "F2L 1", "F2L 2", "F2L 3", "F2L 4", "OLL", "PLL"]
    assert out["stages"][-1]["moves"] == T_PERM.split()
    assert all(s["moves"] == [] for s in out["stages"][:-1])
    assert out["solved"]


def test_oll_then_pll_skip():
    start = Cube.solved().apply(format_alg(invert(SUNE))).colors()
    out = split(start, timed(SUNE))
    stages = {s["name"]: s for s in out["stages"]}
    assert stages["OLL"]["moves"] == SUNE.split() and stages["PLL"]["moves"] == []


def test_cross_then_rest_with_times():
    # A cross that takes two moves, then a pair, from a state built backwards
    solution = "D R' F R U R U' R'"
    start = Cube.solved().apply(format_alg(invert(solution))).colors()
    moves = timed(solution, t0=500.0, dt=200.0)
    out = split(start, moves, solve_start_ms=0.0)
    assert out["solved"]
    first = out["stages"][0]
    assert first["name"] == "cross" and first["recognition_ms"] == 500.0
    assert sum(len(s["moves"]) for s in out["stages"]) == len(moves)
    assert out["total_ms"] == moves[-1][1]
    assert np.isclose(sum(s["time_ms"] for s in out["stages"]), moves[-1][1])


def test_simplify_timed_keeps_times_and_state():
    from dualcam.analysis.solve import simplify_timed

    turns = [("R", 100.0), ("U", 200.0), ("U'", 250.0), ("R", 300.0), ("L", 350.0), ("R", 400.0), ("F", 500.0)]
    got = simplify_timed(turns)
    assert got == [("R'", 400.0), ("L", 350.0), ("F", 500.0)] or got == [("L", 350.0), ("R'", 400.0), ("F", 500.0)]
    before = Cube.solved().apply(" ".join(t for t, _ in turns))
    assert Cube.solved().apply(" ".join(t for t, _ in got)) == before


def test_analyse_does_not_merge_oll_and_pll_on_cancelling_boundary():
    """An OLL ending in R' followed by a PLL starting in R must stay two separate stages."""
    from dualcam.analysis.solve import analyse
    from dualcam.cube.notation import format_alg, invert

    oll = "R U R' U R U2 R'"  # Sune, ends with R'
    pll = "R U R' F' R U R' U' R' F R2 U' R' U'"  # Jb perm, starts with R
    full = f"{oll} {pll}"
    scramble = format_alg(invert(full))
    start = Cube.solved().apply(scramble).colors().astype(np.uint8)
    moves = [{"token": tok, "t": 1000.0 + i * 120.0} for i, tok in enumerate(full.split())]
    part = {"name": "solve", "start_ms": 0.0, "end_ms": 5000.0, "moves": moves, "met": True}
    out = analyse([], part, start, "", None, scramble=scramble)
    assert out["oll_case"] == "Solved Cross 1 (Sune)"
    assert out["pll_case"] == "Jb"
    assert out["replay_solves"] is True
