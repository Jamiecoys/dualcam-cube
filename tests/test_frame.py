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


def test_the_cubers_front_for_one_step_overrules_the_app_for_that_step_only():
    # a pair the cameras saw as B turns: the app picks a front; the cuber sets another for that step
    seen = "U B' U2 B U B' U' B"
    events = [{"t": float(i), "token": t, "kind": "turn"} for i, t in enumerate(seen.split() + ["R", "U"])]
    setup = f"z2 {format_alg(invert(seen + ' R U'))}"
    stages = [{"name": "F2L 3", "end_ms": 7.0}, {"name": "F2L 4", "end_ms": 100.0}]
    auto = rewrite(setup, events, stages, 0, {})
    other = next(c for c in (1, 2, 4, 5) if c != auto["fronts"]["F2L 3"])
    mine = rewrite(setup, events, stages, 0, {}, {"F2L 3": other})
    assert mine["fronts"]["F2L 3"] == other
    assert check(setup, mine["start"], mine["events"])
    # the next step is the app's own pick again, the same physical face as without the override
    assert mine["fronts"]["F2L 4"] == auto["fronts"]["F2L 4"]
    # a colour that cannot be a front (the cross colour) is ignored
    assert rewrite(setup, events, stages, 0, {}, {"F2L 3": 0})["fronts"] == auto["fronts"]
