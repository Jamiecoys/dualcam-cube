import numpy as np

from dualcam.cube.state import Cube
from dualcam.decode.readings import prepare
from dualcam.decode.session import detect_hold, edit_distance, holds, in_hold, scrambled, state_window
from tests.test_decoder import simulate

SCRAMBLE = "D2 F' L2 U R2 B2 D' L2 F2 U2 R' B L' D F2 R U' B2 L"


def test_24_distinct_holds():
    hs = holds()
    assert len(hs) == 24
    assert len({Cube.solved().apply(h) for h in hs}) == 24


def test_in_hold_maps_faces():
    assert in_hold("U R F", "") == ["U", "R", "F"]
    # yellow on top, green in front (z2 = x2 y2): U and D swap, R and L swap
    assert in_hold("U R' F2 D L B", "x2 y2") == ["D", "L'", "F2", "U", "R", "B"]


def test_scrambled_state_under_hold():
    # Turning faces by colour as the hold says gives the same colours as scrambling the held cube, then turning it back
    for h in ["", "x2 y2", "z y'", "x'"]:
        undo = Cube.solved().apply(h)
        rotated_back = None
        for back in holds():
            if Cube.solved().apply(f"{h} {back}") == Cube.solved():
                rotated_back = back
        assert rotated_back is not None and undo is not None
        want = Cube.solved().apply(f"{h} {SCRAMBLE} {rotated_back}").colors()
        assert np.array_equal(scrambled(SCRAMBLE, h), want)


def test_edit_distance():
    assert edit_distance("R U R'".split(), "R U R'".split()) == 0
    assert edit_distance("R U".split(), "R U2 F".split()) == 2
    assert edit_distance([], "R U".split()) == 2


def test_finds_the_hold_and_the_scrambled_window():
    rng = np.random.default_rng(0)
    hold = "x2 y2"
    moves = in_hold("R U F' L2 D B", hold)
    readings, times = simulate(moves, {0: [0, 2, 1], 1: [3, 5, 4]}, rng, turn_ms=(200, 260))
    prepared = [p for p in (prepare(r, 0.5) for r in readings) if p is not None]
    h, fit = detect_hold(prepared, "R U F' L2 D B", 0.5)
    assert Cube.solved().apply(" ".join(in_hold("R U F' L2 D B", h))) == Cube.solved().apply(" ".join(moves))
    w = state_window(prepared, scrambled("R U F' L2 D B", h), 0.5)
    assert w is not None and w.start >= times[-1] - 300


def test_paused_same_layer_turns_stay_apart():
    from dualcam.analysis.solve import simplify_timed

    # the end of one alg and the start of the next, a look apart: two turns, not R2
    assert simplify_timed([("R'", 0.0), ("R'", 400.0)]) == [("R'", 0.0), ("R'", 400.0)]
    assert simplify_timed([("R'", 0.0), ("R'", 100.0)]) == [("R2", 100.0)]
    assert simplify_timed([("R", 0.0), ("R'", 900.0)]) == []  # a turn and its undo cancel whatever the pause


def test_scramble_for_a_state_in_any_hold():
    import numpy as np

    from dualcam.decode.session import scramble_for, scrambled

    for hold in ("", "x2 y2", "y'", "z2"):
        state = scrambled("R U F' D2 L B' R2 U' B2", hold)
        s = scramble_for(state, hold)
        assert s is not None and np.array_equal(scrambled(s, hold), state)
