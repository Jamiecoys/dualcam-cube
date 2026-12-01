"""The cube model: properties, known algs, cubevision's sticker fixtures, and cubing.js on random algs."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dualcam.cube.notation import Move, NotationError, format_alg, invert, parse_alg, parse_move, simplify, tokenize
from dualcam.cube.state import Cube, order

FIXTURES = Path(__file__).parent / "fixtures" / "cubevision"
ROOT = Path(__file__).parent.parent

FAMILIES = [*"URFDLB", "Uw", "Rw", "Fw", "Dw", "Lw", "Bw", *"MESxyz"]
ALL_MOVES = [f + a for f in FAMILIES for a in ("", "2", "'")]

# Algs as Cube Academy writes them (cube.academy/pll-algs, /oll-algs, read 2026-12-01)
T_PERM = "(R U R' U') R' F (R2 U' R') U' (R U R' F')"
SUNE = "R U R' U (R U2 R')"
ANTISUNE = "(R U2 R') U' R U' R'"
SEXY = "R U R' U'"
H_PERM = "M2 U' (M2 U2 M2) U' M2"
Z_PERM = "M' U' (M2 U') (M2 U') M' U2 M2"
UA_PERM = "(R U R' U) R' U' (R2 U' R') U R' U R"
UB_PERM = "R' U R' U' (R3 U') R' U (R U R2)"
AA_PERM = "x' (R U' R') D (R U R') D' (R U R') D (R U' R') D' x"


def last_layer_only(cube: Cube) -> bool:
    """Only U-layer stickers moved (cross, F2L and middle layer untouched), centres in place."""
    moved = np.nonzero(cube.stickers != np.arange(54))[0]
    u_layer = set(range(9)) | {s for f in range(1, 6) if f != 3 for s in range(f * 9, f * 9 + 3)}
    return set(moved.tolist()) <= u_layer and set(moved.tolist()) != set()


# --- properties ---


@pytest.mark.parametrize("m", ALL_MOVES)
def test_every_move_to_the_fourth_is_identity(m):
    assert Cube.solved().apply(" ".join([m] * 4)) == Cube.solved()
    assert Cube.solved().apply(m) != Cube.solved()


@pytest.mark.parametrize("m", ALL_MOVES)
def test_move_then_inverse_is_identity(m):
    assert Cube.solved().apply([parse_move(m), parse_move(m).inverse()]) == Cube.solved()


def test_random_alg_then_inverse_is_identity():
    rng = random.Random(4)
    for _ in range(200):
        alg = " ".join(rng.choice(ALL_MOVES) for _ in range(30))
        assert Cube.solved().apply(alg).apply(invert(alg)) == Cube.solved()


def test_known_orders():
    assert order(SEXY) == 6
    assert order(SUNE) == 6
    assert order(T_PERM) == 2
    assert order("R") == 4 and order("R U") == 105 and order("R2 U2") == 6


@pytest.mark.parametrize("alg", [T_PERM, SUNE, ANTISUNE, H_PERM, Z_PERM, UA_PERM, UB_PERM, AA_PERM])
def test_last_layer_algs_touch_only_the_last_layer(alg):
    assert last_layer_only(Cube.solved().apply(alg)), alg


def test_t_perm_swaps_two_corners_and_two_edges():
    c = Cube.solved().apply(T_PERM)
    moved = set(np.nonzero(c.stickers != np.arange(54))[0].tolist())
    # UFR↔UBR corners (3 stickers each) and UL↔UR edges (2 each)
    assert len(moved) == 10


def test_equivalences():
    s = Cube.solved()
    assert s.apply("Rw") == s.apply("L x") == s.apply("r")
    assert s.apply("M") == s.apply("R L' x'")
    assert s.apply("E") == s.apply("U D' y'")
    assert s.apply("S") == s.apply("F' B z")
    assert s.apply("Uw") == s.apply("D y") and s.apply("Fw") == s.apply("B z")
    assert s.apply("x") == s.apply("R M' L'") and s.apply("y") == s.apply("U E' D'")
    assert s.apply("z") == s.apply("F S B'")


def test_scramble_then_solved_check():
    s = Cube.solved()
    assert s.is_solved() and s.apply("x y2 z'").is_solved() and not s.apply("R").is_solved()
    assert s.apply("M2 E2 S2").is_solved() is False


# --- notation ---


def test_parse_and_format():
    assert [str(m) for m in parse_alg("R U2' r' Lw2 M' x y2 z' F’")] == [
        "R",
        "U2",
        "r'",
        "Lw2",
        "M'",
        "x",
        "y2",
        "z'",
        "F'",
    ]
    assert parse_move("r") == Move("R", 1, wide=True, lower=True)
    assert tokenize("(R U) R' // comment\nU") == ["R", "U", "R'", "U"]
    assert parse_move("R3") == parse_move("R'") and parse_move("R3'") == parse_move("R")
    for bad in ["R4", "Q", "Mw", "xw", "U''", "2R"]:
        with pytest.raises(NotationError):
            parse_move(bad)


def test_invert():
    assert format_alg(invert("R U2 r' x")) == "x' r U2 R'"


@pytest.mark.parametrize(
    "alg,want",
    [
        ("R R", "R2"),
        ("R R'", ""),
        ("U D U'", "D"),
        ("R L R' L'", ""),
        ("R U U' R'", ""),
        ("R2 R2", ""),
        ("R r", "R r"),
        ("r Rw", "r2"),
        ("x x x", "x'"),
        ("F B F B2", "F2 B'"),
        ("R M R'", "M"),
    ],
)
def test_simplify(alg, want):
    assert format_alg(simplify(alg)) == want
    assert Cube.solved().apply(simplify(alg)) == Cube.solved().apply(alg)


def test_simplify_keeps_the_state_on_random_algs():
    rng = random.Random(7)
    for _ in range(300):
        alg = " ".join(rng.choice(ALL_MOVES) for _ in range(rng.randint(1, 25)))
        assert Cube.solved().apply(simplify(alg)) == Cube.solved().apply(alg), alg
        assert len(simplify(alg)) <= len(parse_alg(alg))


# --- cubevision's sticker fixtures (ChronoCube's StickerCube, the reader's layout) ---


def test_matches_stickercube_fixture():
    d = json.loads((FIXTURES / "stickercube.json").read_text())
    for case in d["states"]:
        assert Cube.solved().apply(case["alg"]).stickers.tolist() == case["stickers"], case["alg"]


def test_matches_core_fixture_where_notation_is_3x3():
    """core.json is mostly a fuzz set for ChronoCube's big-cube parser (3-2U, F3, M5…); only its few plain 3x3
    algs apply here. stickercube.json above is the real check."""
    cases = json.loads((FIXTURES / "core.json").read_text())["cubes"]
    checked = 0
    for case in cases:
        try:
            moves = parse_alg(case["alg"])
        except NotationError:
            continue  # big-cube layer ranges (3-2L0 …): not 3x3 notation
        assert Cube.solved().apply(moves).stickers.tolist() == case["stickers"], case["alg"]
        checked += 1
    assert checked >= 3, checked


# --- cubing.js on random algs ---

ORACLE = ROOT / "scripts" / "cubingjs"
EDGES = ["UF", "UR", "UB", "UL", "DF", "DR", "DB", "DL", "FR", "FL", "BR", "BL"]
CORNERS = ["UFR", "URB", "UBL", "ULF", "DRF", "DFL", "DLB", "DBR"]
CENTERS = ["U", "L", "F", "R", "B", "D"]


def to_pattern(cube: Cube, flip: bool) -> dict:
    """The state as cubing.js pattern data (pieces, orientation; centre orientation left out)."""
    from dualcam.cube.state import NORMAL, stickers

    slot = {s: k for k, s in enumerate(stickers())}
    letters = cube.facelets()

    def orbit(names):
        pieces, orient = [], []
        for name in names:
            pos = tuple(sum(NORMAL[f][i] for f in name) for i in range(3))
            seen = [letters[slot[(pos, NORMAL[f])]] for f in name]
            piece = next(k for k, n in enumerate(names) if set(n) == set(seen))
            o = seen.index(names[piece][0])
            pieces.append(piece)
            orient.append((len(name) - o) % len(name) if flip else o)
        return pieces, orient

    e, eo = orbit(EDGES)
    c, co = orbit(CORNERS)
    centres, _ = orbit(CENTERS)
    return {"EDGES": [e, eo], "CORNERS": [c, co], "CENTERS": centres}


def from_cubing(p: dict) -> dict:
    return {
        "EDGES": [p["EDGES"]["pieces"], p["EDGES"]["orientation"]],
        "CORNERS": [p["CORNERS"]["pieces"], p["CORNERS"]["orientation"]],
        "CENTERS": p["CENTERS"]["pieces"],
    }


@pytest.mark.skipif(
    shutil.which("node") is None or not (ORACLE / "node_modules" / "cubing").exists(),
    reason="cubing.js not installed (cd scripts/cubingjs && npm install)",
)
def test_matches_cubingjs_on_random_algs():
    rng = random.Random(11)
    algs = [m for m in ALL_MOVES] + [" ".join(rng.choice(ALL_MOVES) for _ in range(25)) for _ in range(300)]
    out = subprocess.run(
        ["node", "states.mjs"],
        cwd=ORACLE,
        input=json.dumps(algs),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    theirs = [from_cubing(p) for p in json.loads(out.stdout)]
    # One orientation convention must explain every single move; then it must explain every random alg too
    conventions = [
        flip
        for flip in (False, True)
        if all(
            to_pattern(Cube.solved().apply(a), flip) == t for a, t in zip(algs[: len(ALL_MOVES)], theirs, strict=False)
        )
    ]
    assert len(conventions) == 1, "no single convention matches cubing.js on the single moves"
    for alg, t in zip(algs, theirs, strict=True):
        assert to_pattern(Cube.solved().apply(alg), conventions[0]) == t, alg
