import numpy as np
import pytest

from dualcam.cube.state import Cube
from dualcam.decode.sequences import MOVES, hashes, sequences, token_name, tokens

# Each slice is a face pair plus a whole-cube rotation; the rotation is what the centres' frame removes
ROTATION_OF = {"M": "x'", "E": "y'", "S": "z"}


@pytest.mark.parametrize("t", range(18, 27))
def test_slice_names_match_the_cube_model(t):
    name = token_name(t)
    family, amount = name[0], name[1:]
    rot = ROTATION_OF[family]
    k = {"": 1, "2": 2, "'": 3}[amount]
    # slice^k = (faces)^k · rot^k, so slice^k · rot^-k = the face pair
    undo = " ".join([rot.replace("'", "") if "'" in rot else rot + "'"] * k)
    faces = " ".join(MOVES[m] for m in tokens()[t])
    assert Cube.solved().apply(name + " " + undo) == Cube.solved().apply(faces), name


def test_sequences_apply_like_the_cube():
    s2 = sequences(2)
    solved = Cube.solved().colors()
    rng = np.random.default_rng(0)
    for s in rng.integers(0, len(s2.moves), 50):
        names = [token_name(t) for t in s2.moves[s]]
        faces = " ".join(MOVES[m] for t in s2.moves[s] for m in tokens()[t])
        assert np.array_equal(solved[s2.perms[s]], Cube.solved().apply(faces).colors()), names
        assert np.array_equal(solved[s2.perms[s]][s2.inverse[s]], solved)


def test_sequences_are_distinct_permutations():
    # (from the solved cube a few give the same colours: same-coloured stickers are interchangeable). The only repeats
    # are half-turn slices on two axes, which commute (E2 M2 = M2 E2), as in cubevision; the beam merges them by hash
    from collections import defaultdict

    s = sequences(2)
    groups = defaultdict(list)
    for seq, row in zip(s.moves, s.perms, strict=True):
        groups[row.tobytes()].append(tuple(token_name(t) for t in seq))
    repeats = sorted(sorted(g) for g in groups.values() if len(g) > 1)
    assert repeats == [[("E2", "M2"), ("M2", "E2")], [("E2", "S2"), ("S2", "E2")], [("M2", "S2"), ("S2", "M2")]]


def test_hashes_tell_states_apart():
    states = np.random.default_rng(1).integers(0, 6, (5000, 54))
    assert len(set(hashes(states).tolist())) == len({r.tobytes() for r in states})


def test_counts():
    assert [len(sequences(n).moves) for n in range(5)] == [1, 27, 513, 9720, 43254]
