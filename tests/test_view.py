"""The replay in the cuber's view: the cross colour never leaves the bottom, the moves still solve the cube."""

from dualcam.analysis.view import _centres, cuber_view
from dualcam.cube.notation import format_alg, invert, parse_alg
from dualcam.cube.state import Cube

WHITE = 0


def test_tilts_are_undone_and_y_turns_kept():
    alg = "R U x M' U2 y R' F r E2 z' S U' y' L"
    events = [{"token": str(m), "kind": "rotation" if str(m)[0] in "xyz" else "turn"} for m in parse_alg(alg)]
    setup = f"z2 {format_alg(invert(alg))}"  # held white on the bottom, then the case the alg solves
    v = cuber_view(setup, events, WHITE)
    c = Cube.solved().apply(f"{setup} {v['setup']}")
    assert _centres(c)["D"] == WHITE
    for toks in v["moves"]:
        for t in toks:
            c = c.apply(t)
        assert _centres(c)["D"] == WHITE
    assert c.is_solved()
    flat = [t for toks in v["moves"] for t in toks]
    assert not any(t[0] in "xz" for t in flat)  # no tilts shown
    assert len(v["moves"]) == len(events)


def test_cross_on_top_is_turned_down_at_the_start():
    v = cuber_view("", [{"token": "R", "kind": "turn"}], WHITE)  # white on top as held
    assert _centres(Cube.solved().apply(v["setup"]))["D"] == WHITE
