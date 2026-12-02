"""Moves written as the cuber faces the cube, whatever front the cameras thought."""

from dualcam.analysis.cases import PLL_ALGS
from dualcam.analysis.frame import check, rewrite
from dualcam.cube.notation import format_alg, invert

JB = "R U R' F' R U R' U' R' F R2 U' R'"


def test_a_pll_seen_from_the_back_is_written_as_the_alg():
    # the cameras thought the cuber faced the back: Jb came out as L U L' B' …
    seen = "L U L' B' L U L' U' L' B L2 U' L'"
    events = [{"t": float(i), "token": t, "kind": "turn"} for i, t in enumerate(seen.split())]
    setup = f"z2 {format_alg(invert(seen))}"  # white (cross colour) on the bottom, the case as it was
    stages = [{"name": "PLL", "end_ms": 100.0}]
    rw = rewrite(setup, events, stages, 0, {"PLL": list(PLL_ALGS.values())})
    written = [e["token"] for e in rw["events"] if e["kind"] != "rotation"]
    assert " ".join(written) == JB
    assert check(setup, rw["start"], rw["events"])
