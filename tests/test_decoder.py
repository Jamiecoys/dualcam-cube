"""The decoder on synthetic readings: known moves, two simulated cameras that each see only some faces, noisy
colours, hidden stickers, misread faces."""

import numpy as np
import pytest

from dualcam.cube.state import Cube
from dualcam.decode.beam import Options
from dualcam.decode.decoder import decode, face_tokens
from dualcam.decode.readings import ROT, Face, Reading
from dualcam.decode.sequences import MOVES

SOLVED = Cube.solved().colors().astype(np.uint8)


def simulate(
    alg: list[str],
    cams: dict[int, list[int]],
    rng,
    noise=0.15,
    hide=0.2,
    misread=0.05,
    turn_ms=(180, 320),
    fps=30.0,
    offset=(0.0, 13.0),
):
    """Readings of the cube as `alg` is turned, from cameras that each see the faces listed. An entry of `alg` may be
    several face turns made at once ("R' L": a slice in the centres' frame). Returns readings and the true times."""
    state = Cube.solved()
    states, t, times = [(0.0, state.colors())], 400.0, []
    for m in alg:
        t += rng.uniform(*turn_ms)
        state = state.apply(m)
        times.append(t)
        states.append((t, state.colors()))
    end = t + 500
    readings = []
    for cam, faces in cams.items():
        ft = offset[cam]
        while ft < end:
            # the state shown: the last one turned to before this frame; frames within 60 ms of a turn show nothing
            near = any(abs(ft - x) < 60 for x in times)
            if not near:
                colours = [c for (tt, c) in states if tt <= ft][-1]
                fs = []
                for f in faces:
                    if rng.random() < 0.15:
                        continue  # face not read in this frame
                    rot = rng.integers(4)
                    wrong = rng.random() < misread
                    cells = []
                    for i in range(9):
                        if i != 4 and rng.random() < hide:
                            cells.append(None)
                            continue
                        true = int(colours[f * 9 + ROT[rot][i]])
                        seen = int(rng.integers(6)) if (wrong or rng.random() < noise) else true
                        p = np.full(6, 0.04, np.float32)
                        p[seen] = 0.8
                        cells.append(p)
                    fs.append(Face(f, cells, None))
                if fs:
                    readings.append(Reading(cam, round(ft, 1), round(ft, 1), fs, None))
            ft += 1000 / fps
    readings.sort(key=lambda r: (r.start, r.cam))
    return readings, times


def random_alg(rng, n):
    out = []
    while len(out) < n:
        m = MOVES[rng.integers(18)]
        if out and out[-1][0] == m[0]:
            continue
        out.append(m)
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_two_cameras_recover_a_scramble(seed):
    rng = np.random.default_rng(seed)
    alg = random_alg(rng, 12)
    end = Cube.solved().apply(" ".join(alg)).colors().astype(np.uint8)
    # cam0 sees U F R, cam1 sees D B L: together every face
    readings, _ = simulate(alg, {0: [0, 2, 1], 1: [3, 5, 4]}, rng)
    got = decode(SOLVED, end, readings, Options(beam=256, slices=False))
    assert got.solved
    assert face_tokens(got.moves) == alg


def test_move_times_are_near_the_truth():
    rng = np.random.default_rng(5)
    alg = random_alg(rng, 8)
    end = Cube.solved().apply(" ".join(alg)).colors().astype(np.uint8)
    readings, times = simulate(alg, {0: [0, 2, 1], 1: [3, 5, 4]}, rng)
    got = decode(SOLVED, end, readings, Options(beam=256, slices=False))
    assert face_tokens(got.moves) == alg
    assert max(abs(m.t - t) for m, t in zip(got.moves, times, strict=True)) < 100


def _axis_groups(tokens: list[str]) -> list[frozenset]:
    """Consecutive turns on one axis commute: compare them as sets."""
    axis = {"U": 0, "D": 0, "R": 1, "L": 1, "F": 2, "B": 2}
    groups: list[list[str]] = []
    for t in tokens:
        if groups and axis[groups[-1][-1][0]] == axis[t[0]]:
            groups[-1].append(t)
        else:
            groups.append([t])
    return [frozenset(g) for g in groups]


def test_slices_are_found_as_their_face_turns():
    """A slice turned with time for two turns comes out as its two face turns (cheaper than a slice, as in
    cubevision); the orientation step turns R' L back into M'."""
    rng = np.random.default_rng(3)
    # In the centres' frame M' is R' L turned at once, M is R L'
    centre_alg = ["R", "U", "R' L", "U2", "R L'", "F"]
    readings, _ = simulate(centre_alg, {0: [0, 2, 1], 1: [3, 5, 4]}, rng, turn_ms=(200, 300))
    end = Cube.solved().apply(" ".join(centre_alg)).colors().astype(np.uint8)
    got = decode(SOLVED, end, readings, Options(beam=256))
    assert got.solved
    want = ["R", "U", "R'", "L", "U2", "R", "L'", "F"]
    assert _axis_groups(face_tokens(got.moves)) == _axis_groups(want)


def test_forward_states_find_where_a_mistaken_scramble_led():
    from dualcam.decode.decoder import forward_states

    rng = np.random.default_rng(9)
    written = random_alg(rng, 10)
    done = list(written)
    done[4] = done[4][0] + ("'" if done[4][1:] == "" else "")  # one turn the wrong way
    readings, _ = simulate(done, {0: [0, 2, 1], 1: [3, 5, 4]}, rng)
    best = forward_states(SOLVED, readings, Options(beam=256, slices=False), k=3)
    actual = Cube.solved().apply(" ".join(done)).colors()
    assert any(np.array_equal(s, actual) for s in best)
