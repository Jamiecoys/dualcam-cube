"""F2L advice: known solutions tried on each pair, every slot's version derived from the front-slot ones."""

from dualcam.analysis.cfop import COLOUR_NAMES
from dualcam.analysis.f2l_advice import advise, candidates, merge, variants
from dualcam.cube.state import Cube

LIB = candidates({"right insert": ["R U R'"], "right pair": ["U R U' R'"]})


def test_variants_cover_the_mirror_and_the_back_slots():
    assert variants("R U R'") == {"R U R'", "L' U' L", "L U L'", "R' U' R"}


def test_merge_joins_turns_of_the_same_layer():
    assert merge("U' U2 L' U' L") == "U L' U' L" and merge("U U' R") == "R"


def test_the_shortest_known_solution_and_the_cheapest_pair():
    # two pairs taken out (the cross kept): the solve puts them back, FR with U U' R U R' (a wasted U U')
    setup = "L U' L' R U' R'"
    moves = "U U' R U R' L U L'".split()
    events = [{"t": 10.0 * i, "token": t, "kind": "turn"} for i, t in enumerate(moves)]
    stages = [{"name": "F2L 1", "end_ms": 45.0}, {"name": "F2L 2", "end_ms": 100.0}]
    out = advise(setup, events, stages, LIB, COLOUR_NAMES)
    first = out["F2L 1"]
    assert first["slot"] == "FR" and first["your_moves"] == 3  # U U' cancel
    assert first["known_best"]["moves"] == 3 and first["known_best"]["alg"] == "R U R'"
    assert first["cheapest"]["moves"] == 3
    assert out["F2L 2"]["your_moves"] == 3 and out["F2L 2"]["known_best"]["alg"] == "L U L'"
    assert Cube.solved().apply(f"{setup} {' '.join(moves)}").is_solved()
