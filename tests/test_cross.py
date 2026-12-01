import itertools

import numpy as np
import pytest

from dualcam.analysis.cfop import cross_solved
from dualcam.analysis.cross import cross_distance, cross_report, optimal_cross, white_table
from dualcam.cube.state import Cube

FACES = [f + a for f in "URFDLB" for a in ("", "2", "'")]


def test_table_basics():
    t = white_table()
    assert t.max() == 8  # every cross is solvable in at most 8 face turns
    assert cross_distance(Cube.solved().colors(), 0) == 0
    assert cross_distance(Cube.solved().apply("R").colors(), 0) == 1
    assert cross_distance(Cube.solved().apply("D").colors(), 0) == 0  # D does not touch the white (U) cross


@pytest.mark.parametrize("seed", range(10))
def test_optimal_cross_solves_it_at_that_length(seed):
    rng = np.random.default_rng(seed)
    start = Cube.solved().apply(" ".join(FACES[i] for i in rng.integers(0, 18, 25)))
    for colour, face in enumerate("URFDLB"):
        sol = optimal_cross(start.colors(), colour)
        assert len(sol) == cross_distance(start.colors(), colour)
        assert cross_solved(start.apply(" ".join(sol)).colors(), face)


def test_matches_brute_force_on_short_cases():
    rng = np.random.default_rng(1)
    for _ in range(15):
        start = Cube.solved().apply(" ".join(FACES[i] for i in rng.integers(0, 18, 4)))
        best = None
        for n in range(0, 5):
            for seq in itertools.product(FACES, repeat=n):
                if cross_solved(start.apply(" ".join(seq)).colors(), "D"):
                    best = n
                    break
            if best is not None:
                break
        assert cross_distance(start.colors(), 3) == best


def test_report_names_colours():
    r = cross_report(Cube.solved().apply("R U F").colors())
    assert set(r) == {"white", "red", "green", "yellow", "orange", "blue"} and all(0 <= v <= 8 for v in r.values())
