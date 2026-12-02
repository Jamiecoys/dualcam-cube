import json

import numpy as np

from dualcam.cube.state import Cube
from dualcam.decode.beam import Options
from dualcam.decode.decoder import DecodeResult, TimedMove
from dualcam.decode.readings import ROT, Face, Reading, prepare
from dualcam.decode.session import (
    SCRAMBLE_FIT,
    _recover_scramble,
    decode_session,
    detect_hold,
    edit_distance,
    holds,
    in_hold,
    scrambled,
    state_window,
)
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


def _readings_for_state(state: np.ndarray, start_ms: float = 0.0, count: int = 5) -> list[Reading]:
    readings = []
    for k in range(count):
        t = start_ms + k * 50.0
        faces = []
        for f in range(6):
            cells = []
            for i in range(9):
                c = int(state[f * 9 + ROT[0][i]])
                p = np.full(6, 0.02, np.float32)
                p[c] = 0.90
                cells.append(p)
            faces.append(Face(f, cells, None))
        readings.append(Reading(0, t, t, faces, False))
    return readings


def test_recover_scramble_one_move_edits():
    written = "R U F' D2 L"
    hold = "x2 y2"
    variants = [
        "R U D2 L",  # dropped 1 move
        "R U2 F' D2 L",  # changed 1 move's amount
        "R U F' D2 L B'",  # appended 1 face turn
    ]
    for actual in variants:
        true_state = scrambled(actual, hold)
        prepared_pre = [p for p in (prepare(r, 0.05) for r in _readings_for_state(true_state)) if p is not None]
        recovered = _recover_scramble(prepared_pre, written, hold, 0.05)
        assert recovered is not None
        best_state, best_fit = recovered
        assert best_fit >= SCRAMBLE_FIT
        assert np.array_equal(best_state, true_state)

    assert _recover_scramble([], written, hold, 0.05) is None


def test_decode_session_recovers_one_move_scramble(tmp_path, monkeypatch):
    import dualcam.decode.session as sess_mod

    written = "R U F' D2 L"
    actual = "R U2 F' D2 L"
    hold = ""
    true_state = scrambled(actual, hold)
    written_state = scrambled(written, hold)

    # Build frame records: 0..1000ms inspection (true_state), 1000..2000ms solve
    def frame_records(state: np.ndarray, cam: int, faces: list[int], t_start: float, n: int) -> list[dict]:
        out = []
        for k in range(n):
            t = t_start + k * 100.0
            fs = []
            for f in faces:
                cells = []
                for i in range(9):
                    c = int(state[f * 9 + i])
                    p = [0.02] * 6
                    p[c] = 0.90
                    cells.append(p)
                fs.append({"center": f, "stickers": cells})
            out.append({"cam": cam, "frame": k, "t": t, "crop": [0, 0, 10, 10], "motion": 0.0, "faces": fs})
        return out

    records = frame_records(true_state, 0, [0, 1, 2], 100.0, 6) + frame_records(
        Cube.solved().colors().astype(np.uint8), 0, [0, 1, 2], 1200.0, 5
    )
    with (tmp_path / "readings.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    meta = {
        "scramble": written,
        "cameras": [{"id": 0, "name": "cam0"}],
        "timer": {"start": 1000.0, "stop": 1800.0},
    }
    (tmp_path / "session.json").write_text(json.dumps(meta))

    # Fail backward_states and initial solve decodes, succeed only when starting from true_state
    def fake_backward(end, readings, o=None, k=3):
        return [written_state]

    def fake_decode(start, end, readings, o=None, on_progress=None):
        if np.array_equal(start, true_state):
            return DecodeResult([TimedMove("L'", 1200.0)], True, 0.85, [], len(readings))
        return DecodeResult([], False, 0.40, [1200.0], len(readings))

    monkeypatch.setattr(sess_mod, "backward_states", fake_backward)
    monkeypatch.setattr(sess_mod, "decode", fake_decode)
    monkeypatch.setattr(
        "dualcam.analysis.solve.analyse",
        lambda *args, **kwargs: {"cuber": "L'", "camera_rotations": {}, "orientation_quality": {}},
    )

    res = decode_session(tmp_path, o=Options(beam=64), hold=hold, includes_scramble=False, progress=lambda *_: None)
    assert res["scramble_as_written"] is False
    assert res["scramble_differences"] == int((true_state != written_state).sum())
    assert res["scramble_mismatch"] is False
    assert res["parts"][0]["met"] is True
    assert res["parts"][0]["agreement"] == 0.85
