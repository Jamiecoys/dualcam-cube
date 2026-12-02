"""Last-layer looks and verdicts: 2-look found at the pause, the cuber's alg recognised in any hold, either hand."""

from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS
from dualcam.analysis.lastlayer import face_turns_of, judge, last_layer
from dualcam.cube.notation import invert
from dualcam.cube.state import Cube

SUFFIX = {1: "", 2: "2", 3: "'"}
SUNE, ANTI = "Solved Cross 1 (Sune)", "Solved Cross 2 (Anti-Sune)"


def turns(alg: str) -> list[str]:
    return [f + SUFFIX[n] for f, n in face_turns_of(alg)]


def test_face_turn_forms_have_the_algs_effect():
    rots = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]
    for alg in list(OLL_ALGS.values()) + list(PLL_ALGS.values()):
        target = Cube.solved().apply(alg.replace("’", "'"))
        done = Cube.solved().apply(" ".join(turns(alg)))
        assert any(done.apply(r) == target for r in rots), alg


def test_own_alg_in_another_hold_with_aufs():
    done = turns(f"U2 y {OLL_ALGS[SUNE]} U'")
    assert judge(done, "U", SUNE, OLL_ALGS)["verdict"] == "clean"
    # last layer on D (white top, yellow bottom held upside down in the centres' frame)
    assert judge(turns(f"x2 {PLL_ALGS['T']}"), "D", "T", PLL_ALGS)["verdict"] == "clean"


def test_left_hand_sune_for_anti_sune():
    left = "L' U' L U' L' U2 L"
    v = judge(turns(left), "U", ANTI, OLL_ALGS)
    assert v["verdict"] == "clean" and v["via"] == SUNE and v["mirrored"]


def test_slip_inside_the_alg():
    t = turns(PLL_ALGS["T"])
    t[4] = "R2"  # one turn wrong
    assert judge(t, "U", "T", PLL_ALGS)["verdict"] == "slip"


def test_wrong_alg_then_a_fix():
    done = turns(OLL_ALGS[SUNE]) + ["F", "R", "F'", "R'", "B"]
    v = judge(done, "U", ANTI, OLL_ALGS)
    assert v["verdict"] == "wrong alg" and v["did"] == SUNE and v["extra"] == 5


def _case(alg: str) -> tuple:
    start = Cube.solved().apply(invert(alg.replace("’", "'"))).colors()
    return start, turns(alg)


def test_two_look_oll_split_at_the_pause():
    edges, corners = OLL_ALGS["T 1"], OLL_ALGS[SUNE]
    start, moves = _case(f"{edges} U {corners}")
    n1 = len(turns(edges))
    times = [i * 150.0 for i in range(n1)] + [n1 * 150.0 + 900 + i * 150.0 for i in range(len(moves) - n1)]
    cfop = {"cross_face": "D", "stages": [{"name": "OLL", "moves": moves, "start_ms": 0.0, "end_ms": times[-1]}]}
    out = last_layer(start, cfop, list(zip(moves, times, strict=True)))["OLL"]
    assert out["two_look"]
    first, second = out["looks"]
    assert first["part"] == "edges" and first["case"] == "T 1" and first["verdict"] == "clean"
    assert second["case"] == SUNE and second["verdict"] == "clean"


def test_one_look_without_a_pause():
    start, moves = _case(OLL_ALGS["T 1"] + " U " + OLL_ALGS[SUNE])
    times = [i * 150.0 for i in range(len(moves))]
    cfop = {"cross_face": "D", "stages": [{"name": "OLL", "moves": moves, "start_ms": 0.0, "end_ms": times[-1]}]}
    out = last_layer(start, cfop, list(zip(moves, times, strict=True)))["OLL"]
    assert not out["two_look"]
    assert out["looks"][0]["verdict"] == "several algs"


def test_a_pll_alg_inside_the_oll_step_is_split_off():
    from dualcam.analysis.lastlayer import pll_in_oll

    oll = turns(OLL_ALGS[SUNE]) + ["U"]
    jb = turns(PLL_ALGS["Jb"])
    moves = ["D"] + oll + jb
    t = [float(100 * i) for i in range(len(moves))]
    stages = [
        {"name": "cross", "moves": ["D"], "start_ms": 0.0, "end_ms": 0.0, "recognition_ms": 0.0, "time_ms": 0.0, "tps": 0},
        {"name": "OLL", "moves": oll + jb, "start_ms": 100.0, "end_ms": t[-1], "recognition_ms": 100.0,
         "time_ms": t[-1], "tps": 1.0},
        {"name": "PLL", "moves": [], "start_ms": t[-1], "end_ms": t[-1], "recognition_ms": 0, "time_ms": 0, "tps": 0},
    ]  # fmt: skip
    found = pll_in_oll(stages, list(zip(moves, t, strict=True)), "U")
    assert found and found["case"] == "Jb"
    assert stages[1]["moves"] == oll and stages[2]["moves"] == jb
    assert stages[2]["start_ms"] == t[1 + len(oll)]
