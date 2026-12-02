"""Camera-timed practice: the states the cube should show, and the watch over synthetic readings (no camera)."""

import numpy as np
import pytest

from dualcam.analysis.library import setup_for
from dualcam.decode.readings import Face
from dualcam.vision.practice_track import Tracker, classify, held_state, mismatches, targets

TOP_FRONT_RIGHT = (3, 2, 1)  # yellow, green, red: what the laptop camera sees of the cube held yellow top, green front


def faces(state, centres=TOP_FRONT_RIGHT, hide=(), wrong=()):
    """Faces read off a state: confident stickers, `hide`: (centre, cell) not seen, `wrong`: (centre, cell) misread."""
    out = []
    for c in centres:
        cells = []
        for i in range(9):
            if (c, i) in hide:
                cells.append(None)
                continue
            colour = int(state[c * 9 + i])
            if (c, i) in wrong:
                colour = (colour + 1) % 6
            p = np.full(6, 0.02, np.float32)
            p[colour] = 0.9
            cells.append(p)
        out.append(Face(c, cells, None))
    return out


def feed(tr, t, state, **kw):
    return tr.feed(t, faces(state, **kw))


def test_solved_reads_solved_and_a_misread_is_tolerated():
    solved = held_state("")
    mis, n = mismatches(faces(solved, wrong={(2, 0)}), solved)
    assert n == 24 and mis[0] == 1


@pytest.mark.parametrize("kind,case", [("OLL", "T 1"), ("PLL", "T"), ("PLL", "Ua")])
def test_setup_then_first_turn_then_done(kind, case):
    setup = setup_for(kind, case, "U")
    tg = targets(kind, case, setup)
    tr = Tracker(tg)
    first = setup.split()[0]
    assert feed(tr, 0.0, held_state("")) == "waiting"  # solved: not set up yet
    feed(tr, 0.2, held_state(first))  # the set-up under way
    feed(tr, 0.4, held_state(first))
    assert tr.feed(0.5, None) == "waiting"  # no cube in view: nothing said
    feed(tr, 1.0, tg.setup)
    assert feed(tr, 1.1, tg.setup) == "ready" and tr.t0 == 1.0
    feed(tr, 1.5, tg.setup, hide={(3, 0), (3, 1)})  # a hand over the top: still the set-up
    assert tr.feed(1.9, [], turning=True) == "ready"  # mid-turn
    mid = held_state(f"{setup} R")
    feed(tr, 2.0, mid)
    assert feed(tr, 2.1, mid) == "executing" and tr.t1 == 1.9
    done = held_state("U2") if kind == "PLL" else held_state(setup_for("PLL", "Ga", "U'"))
    feed(tr, 3.0, done)
    assert feed(tr, 3.1, done) == "executing"  # done needs DONE_AGREE frames
    assert feed(tr, 3.2, done) == "done" and tr.t2 == 3.0
    rec, exe = tr.times_ms()
    assert rec == pytest.approx(900) and exe == pytest.approx(1100)
    assert tr.sure


def test_pll_set_up_only_told_from_solved_after_the_setup_was_seen_under_way():
    # Ua with the solved bar in front: top and front alone look like solved
    for auf in ("", "U", "U2", "U'"):
        setup = setup_for("PLL", "Ua", auf)
        tg = targets("PLL", "Ua", setup)
        if classify(0, faces(tg.setup, (3, 2)), False, tg).label == "setup?":
            break
    else:
        pytest.skip("no ambiguous hold")
    tr = Tracker(tg)
    feed(tr, 0.0, tg.setup, centres=(3, 2))
    assert feed(tr, 0.1, tg.setup, centres=(3, 2)) == "waiting"  # could be the solved cube
    first = held_state(setup.split()[0])
    feed(tr, 0.3, first, centres=(3, 2, 1))
    feed(tr, 0.4, first, centres=(3, 2, 1))
    feed(tr, 1.0, tg.setup, centres=(3, 2))
    assert feed(tr, 1.1, tg.setup, centres=(3, 2)) == "ready"


def _executing(kind, case):
    setup = setup_for(kind, case, "")
    tg = targets(kind, case, setup)
    tr = Tracker(tg)
    feed(tr, 0.0, tg.setup)
    feed(tr, 0.1, tg.setup)
    mid = held_state(f"{setup} F")
    feed(tr, 0.5, mid)
    assert feed(tr, 0.6, mid) == "executing"
    return tr, setup


def test_a_wrong_finish_held_still_is_a_miss():
    tr, setup = _executing("OLL", "T 1")
    wrong = held_state(f"{setup} R U R' U'")
    for k in range(30):
        if feed(tr, 1.0 + 0.125 * k, wrong) == "miss":
            break
    assert tr.state == "miss" and tr.reason == "the top is not all yellow"
    assert tr.t2 == pytest.approx(1.0) and 2.0 <= 0.125 * k <= 2.3


def test_pll_ending_as_another_case_is_named():
    tr, setup = _executing("PLL", "T")
    other = held_state(setup_for("PLL", "Ub", "U2"))
    for k in range(30):
        feed(tr, 1.0 + 0.125 * k, other)
    assert tr.state == "miss" and tr.reason == "ended as Ub"


def test_one_sticker_off_solved_is_never_done():
    # Ub with only one edge sticker of the front and right rows wrong: one sticker away from solved
    tr, setup = _executing("PLL", "T")
    near = held_state(setup_for("PLL", "Ub", ""))
    for k in range(30):
        feed(tr, 1.0 + 0.125 * k, near)
    assert tr.state == "executing"


def test_back_to_the_setup_waits_for_the_next_turn():
    tr, setup = _executing("OLL", "T 1")
    s = held_state(setup)
    feed(tr, 1.0, s)
    assert feed(tr, 1.1, s) == "ready" and tr.t1 is None and tr.t0 == 0.0


def test_moving_cube_is_never_a_miss_and_times_out():
    tr, setup = _executing("PLL", "T")
    moves = "R U R' U' R' F R2 U' R' U' R U R' F'".split()
    t = 1.0
    for k in range(400):
        t = 1.0 + 0.125 * k
        if feed(tr, t, held_state(f"{setup} {' '.join(moves[: k % 7 + 1])}")) != "executing":
            break
    assert tr.state == "miss" and tr.reason == "not done in time" and t > 30
