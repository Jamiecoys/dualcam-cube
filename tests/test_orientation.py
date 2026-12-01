import numpy as np
import pytest

from dualcam.decode.orientation import (
    HoldSpan,
    angle,
    as_text,
    cuber_notation,
    hold_matrix,
    hold_spans,
    holds,
    learn_camera,
    rotation_between,
    snap,
    to_cuber,
)


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_hold_matrices_are_24_distinct_rotations():
    ms = [hold_matrix(h) for h in holds()]
    for m in ms:
        assert np.allclose(m @ m.T, np.eye(3)) and np.isclose(np.linalg.det(m), 1)
    assert all(angle(a, b) > 80 for i, a in enumerate(ms) for b in ms[i + 1 :])
    assert np.allclose(hold_matrix(""), np.eye(3))


def test_learn_camera_and_snap_back():
    k = rot("y", 180) @ rot("x", 25)  # a camera facing the cuber, looking down a little
    rng = np.random.default_rng(0)
    obs = [k @ hold_matrix("x2 y2") @ rot("z", rng.normal(0, 6)) for _ in range(30)]
    learnt = learn_camera(obs, "x2 y2")
    assert angle(learnt, k) < 5
    for h in ["", "y", "x2 y2", "z' y"]:
        name, dist = snap(learnt.T @ (k @ hold_matrix(h)))
        assert dist < 1 and np.allclose(hold_matrix(name), hold_matrix(h))


def test_colour_turns_in_the_cuber_view():
    # yellow on top, green in front: the yellow face (D by colour) is the cuber's U, red (R by colour) is on the left
    assert to_cuber("D", "x2 y2") == "U" and to_cuber("R'", "x2 y2") == "L'" and to_cuber("F2", "x2 y2") == "F2"
    assert to_cuber("U", "") == "U"


def test_rotation_between_holds():
    assert rotation_between("", "y") == "y"
    assert rotation_between("x2 y2", "x2 y2") == ""
    assert rotation_between("", "x2 y2") in ("z2", "x2 y2", "y2 x2")


def test_spans_need_a_clear_and_steady_hold():
    h0, h1 = hold_matrix(""), hold_matrix("y")
    samples = [(t, h0) for t in range(0, 500, 33)] + [(500, h1)] + [(t, h0) for t in range(533, 800, 33)]
    assert [s.hold for s in hold_spans(samples, "")] == [""]  # a single frame is not a new hold
    samples = [(t, h0) for t in range(0, 500, 33)] + [(t, h1) for t in range(500, 900, 33)]
    spans = hold_spans(samples, "")
    assert [s.hold for s in spans] == ["", "y"] and spans[1].start == 500


@pytest.mark.parametrize(
    "turns,rotation,want",
    [
        ([("L", 1000.0)], "x", "r"),  # L + x = Rw
        ([("R", 1000.0), ("L'", 1000.0)], "x'", "M"),  # R L' + x' = M
    ],
)
def test_turn_and_rotation_make_wide_moves_and_slices(turns, rotation, want):
    spans = [HoldSpan("", 0, 1000), HoldSpan(rotation, 1010, 2000)]
    events = cuber_notation(turns, spans)
    assert [e.token for e in events] == [want]


def test_rotation_alone_stays_a_rotation():
    spans = [HoldSpan("", 0, 1000), HoldSpan("y", 1500, 3000)]
    events = cuber_notation([("R", 500.0), ("U", 2500.0)], spans)
    assert [e.token for e in events] == ["R", "y", "U"] and as_text(events) == "R y U"


@pytest.mark.parametrize("seed", range(20))
def test_written_moves_always_replay_the_decoded_solve(seed):
    """Whatever holds are found and whenever they change, the cuber's notation turns the same layers as the decoded
    colour-frame moves: scramble in its hold, rotate to the first hold, play the written moves: solved."""
    from dualcam.cube.state import Cube
    from dualcam.decode.session import in_hold

    rng = np.random.default_rng(seed)
    faces = [f + a for f in "URFDLB" for a in ("", "2", "'")]
    scramble = " ".join(faces[i] for i in rng.integers(0, 18, 15))
    hold = holds()[rng.integers(24)]
    colour = in_hold(scramble, hold)
    solution = [m for m in reversed(colour)]
    solution = [m[0] + {"": "'", "'": "", "2": "2"}[m[1:]] for m in solution]
    # some turns at the same moment (slices by colour), times 100 ms apart otherwise
    times, t = [], 1000.0
    for _ in solution:
        t += 0 if rng.random() < 0.15 else 100
        times.append(t)
    spans, start = [], 0.0
    for _ in range(rng.integers(1, 6)):
        h = holds()[rng.integers(24)]
        spans.append(HoldSpan(h, start, start + 1))
        start += rng.uniform(100, 600)
    events = cuber_notation(list(zip(solution, times, strict=True)), spans)
    inspection = rotation_between(hold, spans[0].hold)
    written = " ".join(e.token for e in events)
    assert Cube.solved().apply(f"{hold} {scramble} {inspection} {written}").is_solved()
