"""Every Cube Academy PLL alg is recognised as itself, in every hold of the last layer; families are consistent."""

import numpy as np
import pytest

from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS, _held_perms, _solves, name_oll, name_pll, pll_cycles
from dualcam.cube.notation import format_alg, invert
from dualcam.cube.state import Cube


def case_state(alg: str, last_hold: str = "x2", auf: str = "") -> np.ndarray:
    """The last layer the alg solves, with the last layer on the face `last_hold` brings up (x2: yellow, as a cuber
    with a white cross), in the centres' frame."""
    c = Cube.solved().apply(f"{last_hold} {auf} {format_alg(invert(alg))}")
    # back to centres home
    for r in [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]:
        d = c.apply(r)
        if all(int(s) // 9 == k for k, s in enumerate(d.stickers[4::9])):
            return d.colors()
    raise AssertionError


# One standard alg per PLL case (widely published forms), to name the cuber's algs by what they do
STANDARD = {
    "Ua": "R U' R U R U R U' R' U' R2",
    "Ub": "R2 U R U R' U' R' U' R' U R'",
    "H": "M2 U M2 U2 M2 U M2",
    "Z": "M' U M2 U M2 U M' U2 M2",
    "Aa": "x R' U R' D2 R U' R' D2 R2 x'",
    "Ab": "x R2 D2 R U R' D2 R U' R x'",
    "E": "x' R U' R' D R U R' D' R U R' D R U' R' D' x",
    "T": "R U R' U' R' F R2 U' R' U' R U R' F'",
    "F": "R' U' F' R U R' U' R' F R2 U' R' U' R U R' U R",
    "Ja": "x R2 F R F' R U2 r' U r U2 x'",
    "Jb": "R U R' F' R U R' U' R' F R2 U' R'",
    "Ra": "R U' R' U' R U R D R' U' R D' R' U2 R'",
    "Rb": "R' U2 R U2 R' F R U R' U' R' F' R2",
    "Y": "F R U' R' U' R U R' F' R U R' U' R' F R F'",
    "V": "R' U R' U' R D' R' D R' U D' R2 U' R2 D R2",
    "Na": "R U R' U R U R' F' R U R' U' R' F R2 U' R' U2 R U' R'",
    "Nb": "R' U R U' R' F' U' F R U R' F R' F' R U' R",
    "Ga": "R2 U R' U R' U' R U' R2 U' D R' U R D'",
    "Gb": "R' U' R U D' R2 U R' U R U' R U' R2 D",
    "Gc": "R2 U' R U' R U R' U R2 U D' R U' R' D",
    "Gd": "R U R' U' D R2 U' R U' R' U R' U R2 D'",
}


def test_standard_algs_are_21_distinct_cases():
    for a in STANDARD:
        for b in STANDARD:
            if a < b:
                assert not _solves(case_state(STANDARD[a]), _held_perms(STANDARD[b], "D")), (a, b)


@pytest.mark.parametrize("name", list(PLL_ALGS))
def test_cuber_alg_names_match_what_they_do(name):
    """Each Cube Academy alg solves exactly the case of the standard alg of the same name."""
    state = case_state(PLL_ALGS[name], "x2", "U")
    assert [n for n in STANDARD if _solves(state, _held_perms(STANDARD[n], "D"))] == [name]
    assert name_pll(state, "D") == name


def test_pll_skip_and_cycles():
    assert name_pll(Cube.solved().colors(), "D") == "skip"
    assert pll_cycles(case_state(PLL_ALGS["Ua"]), "D") == ([], [3])
    assert pll_cycles(case_state(PLL_ALGS["Aa"]), "D") == ([3], [])
    assert pll_cycles(case_state(PLL_ALGS["E"]), "D") == ([2, 2], [])
    assert pll_cycles(case_state(PLL_ALGS["H"]), "D") == ([], [2, 2])
    assert pll_cycles(case_state(PLL_ALGS["T"]), "D") == ([2], [2])


@pytest.mark.parametrize("name", list(OLL_ALGS))
def test_every_oll_alg_is_recognised(name):
    assert name_oll(case_state(OLL_ALGS[name], "x2", "U2"), "D") is not None


def test_57_oll_algs_are_57_distinct_cases_touching_only_the_last_layer():
    from dualcam.analysis.cases import _held_perms

    assert len(OLL_ALGS) == 57
    states = {}
    rotations = [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]
    for name, alg in OLL_ALGS.items():
        c = Cube.solved().apply(alg)
        # an alg may end turned as a whole (a wide move in it): centres back home first
        c = next(
            c.apply(r) for r in rotations if all(int(x) // 9 == k for k, x in enumerate(c.apply(r).stickers[4::9]))
        )
        moved = set(np.nonzero(c.stickers != np.arange(54))[0].tolist())
        ll = set(range(9)) | {s for f in (1, 2, 4, 5) for s in range(f * 9, f * 9 + 3)}
        assert moved <= ll, name
        states[name] = case_state(alg, "x2")
        # the case is not oriented, and the alg orients it
        assert name_oll(states[name], "D") is not None
    for a in OLL_ALGS:
        orients = [
            b
            for b in OLL_ALGS
            if any(np.all((states[a][p])[27:36] == states[a][p][31]) for p in _held_perms(OLL_ALGS[b], "D"))
        ]
        assert orients == [a], (a, orients)


def test_pll_skip_with_auf():
    for auf in ("", "U", "U2", "U'"):
        assert name_pll(case_state(auf, "x2") if auf else Cube.solved().colors(), "D") == "skip"
