from dualcam.analysis.cfop import split
from dualcam.analysis.coach import _ll_state, coach_solve, pauses, step_labels
from dualcam.cube.notation import format_alg, invert, parse_alg
from dualcam.cube.state import Cube

SUNE = "R U R' U R U2 R'"
T_PERM = "R U R' U' R' F R2 U' R' U' R U R' F'"


def timed(alg, t0=1000.0, dt=150.0):
    return [(str(m), t0 + k * dt) for k, m in enumerate(parse_alg(alg))]


def test_ll_state_of_cases():
    # last layer on U (white): solved cube with the LL messed up by algs done backwards
    assert _ll_state(Cube.solved().colors(), "U") == (True, True, True, True)
    eo, oriented, cp, solved = _ll_state(Cube.solved().apply(format_alg(invert(SUNE))).colors(), "U")
    assert eo and not oriented and not solved
    eo, oriented, cp, solved = _ll_state(Cube.solved().apply(format_alg(invert(T_PERM))).colors(), "U")
    assert eo and oriented and not cp and not solved


def test_step_labels_skip_and_two_look():
    start = Cube.solved().apply(format_alg(invert(SUNE))).colors()
    cfop = split(start, timed(SUNE))
    labels = step_labels(start, cfop)
    assert labels["PLL"] == "PLL skip"
    # 2-look PLL: corners first (an A perm), then edges (a U perm)
    a_perm, u_perm = "R' F R' B2 R F' R' B2 R2", "R U' R U R U R U' R' U' R2"
    solve = f"{a_perm} {u_perm}".split()
    start = Cube.solved().apply(format_alg(invert(" ".join(solve)))).colors()
    cfop = split(start, timed(" ".join(solve)))
    assert step_labels(start, cfop)["PLL"].startswith("2-look PLL")


def test_pauses_from_still_frames():
    recs = [{"cam": 0, "t": t, "still": 300 <= t < 900} for t in range(0, 1500, 33)]
    got = pauses(recs, 0, 0, 1500)
    assert len(got) == 1 and 550 < got[0]["ms"] < 650


def test_coach_ranks_tips_by_time_saved():
    analysis = {
        "cfop": {
            "total_ms": 20000,
            "moves": 60,
            "stages": [
                {
                    "name": "cross",
                    "moves": ["R"] * 10,
                    "start_ms": 1200,
                    "end_ms": 3000,
                    "recognition_ms": 1200,
                    "time_ms": 3000,
                    "tps": 5,
                },
                {
                    "name": "F2L 1",
                    "moves": ["R"] * 12,
                    "start_ms": 4000,
                    "end_ms": 7000,
                    "recognition_ms": 1000,
                    "time_ms": 4000,
                    "tps": 4,
                },
                {
                    "name": "OLL",
                    "moves": ["R"] * 9,
                    "start_ms": 9000,
                    "end_ms": 10000,
                    "recognition_ms": 2000,
                    "time_ms": 3000,
                    "tps": 9,
                },
            ],
        },
        "cross": {
            "your_moves": 10,
            "optimal_moves": 6,
            "optimal": "R U F D",
            "colour": "white",
            "by_colour": {"white": 6, "red": 5},
        },
        "events": [{"kind": "rotation", "t": 0, "token": "y"}] * 5,
        "oll_case": "Sune",
    }
    out = coach_solve(analysis, [{"start": 4500, "end": 5600, "ms": 1100}])
    areas = [t["area"] for t in out["tips"]]
    assert {"Cross", "F2L look-ahead", "Rotations", "OLL"} <= set(areas)
    saves = [t["saves_ms"] for t in out["tips"]]
    assert saves == sorted(saves, reverse=True)
    assert out["metrics"]["f2l_paused_ms"] == 1100 and out["metrics"]["rotations"] == 5


def test_gaps_between_turns_are_pauses_but_step_starts_are_recognition():
    from dualcam.analysis.coach import gaps

    times = [0, 150, 300, 1100, 1250, 2400, 2550]
    got = gaps(times, stage_starts=[0, 2400])
    assert [g["ms"] for g in got] == [800]
