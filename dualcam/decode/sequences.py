"""Turn sequences for the decoder, as gathers of the 54 stickers. Ported from cubevision
`crates/cube-decode/src/decode/sequences.rs` (Apache-2.0, see NOTICE), built on dualcam's own cube model.

States are in the frame of the centres (faces named by centre colour), so a slice is the two faces of its axis turned
the other way at once (M = R L', E = U D', S = F' B), and rotations do not exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from dualcam.cube.notation import parse_move
from dualcam.cube.state import move_sources

# The 18 face turns, U R F D L B, each as X, X2, X'
MOVES = [f + a for f in "URFDLB" for a in ("", "2", "'")]
# Sequences up to this length take slices too (longer ones would hold too many)
SLICE_DEPTH = 3


@cache
def tokens() -> list[tuple[int, ...]]:
    """What the hands do in one turn: the 18 face turns, then the 9 slices (two face turns each)."""
    out: list[tuple[int, ...]] = [(m,) for m in range(18)]
    for axis in range(3):
        for k in range(3):
            out.append((axis * 3 + k, (axis + 3) * 3 + 2 - k))
    return out


# How a slice token reads to a cuber: (U D') = E, (R L') = M, (F B') = S' (in the centres' frame; checked against the
# cube model in tests/test_decode.py)
SLICE_NAMES = {
    (0, 11): "E",
    (1, 10): "E2",
    (2, 9): "E'",
    (3, 14): "M",
    (4, 13): "M2",
    (5, 12): "M'",
    (6, 17): "S'",
    (7, 16): "S2",
    (8, 15): "S",
}


def token_name(t: int) -> str:
    tok = tokens()[t]
    return MOVES[tok[0]] if len(tok) == 1 else SLICE_NAMES[tok]


def _axis(t: int) -> int:
    return tokens()[t][0] // 3 % 3


def _is_slice(t: int) -> bool:
    return len(tokens()[t]) > 1


@cache
def move_perm(m: int) -> np.ndarray:
    return move_sources(parse_move(MOVES[m]))


@cache
def token_perm(t: int) -> np.ndarray:
    p = np.arange(54)
    for m in tokens()[t]:
        p = p[move_perm(m)]
    return p


@dataclass(frozen=True)
class Sequences:
    moves: list[tuple[int, ...]]  # token indexes of each sequence
    slices: np.ndarray  # (S,) slices in each sequence
    perms: np.ndarray  # (S, 54): after the turns, sticker i holds what sticker perms[s, i] held
    inverse: np.ndarray  # (S, 54): the state before, from the state after


@cache
def sequences(length: int, slices: bool = True) -> Sequences:
    """Sequences of `length` turns, without two turns of one face in a row, both orders of opposite faces, nor a slice
    next to a turn of its axis (as cubevision)."""
    if not 0 <= length <= 4:
        raise ValueError("sequences of up to four turns")
    with_slices = slices and length <= SLICE_DEPTH
    if length == 0:
        ident = np.arange(54)[None]
        return Sequences([()], np.zeros(1, np.int64), ident, ident)
    shorter = sequences(length - 1, with_slices)
    count = len(tokens()) - (0 if with_slices else 9)
    moves, parents = [], []
    for s, seq in enumerate(shorter.moves):
        for t in range(count):
            if seq:
                last = seq[-1]
                face, before = t // 3, last // 3
                if _axis(t) == _axis(last) and (_is_slice(t) or _is_slice(last)):
                    continue
                if (
                    not _is_slice(t)
                    and not _is_slice(last)
                    and (face == before or (face % 3 == before % 3 and before > face))
                ):
                    continue
            moves.append((*seq, t))
            parents.append(s)
    tp = np.stack([token_perm(seq[-1]) for seq in moves])  # (S, 54)
    perms = np.take_along_axis(shorter.perms[parents], tp, axis=1)
    inverse = np.empty_like(perms)
    np.put_along_axis(inverse, perms, np.broadcast_to(np.arange(54), perms.shape), axis=1)
    n_slices = np.array([sum(_is_slice(t) for t in seq) for seq in moves])
    return Sequences(moves, n_slices, perms, inverse)


@cache
def zobrist_table() -> np.ndarray:
    """A random 64-bit number per (sticker, colour): a state's hash is their sum (mod 2⁶⁴)."""
    return np.random.default_rng(0x9E3779B9).integers(0, 2**63, size=(54, 6), dtype=np.uint64)


def hashes(states: np.ndarray) -> np.ndarray:
    """Zobrist hash of each state (rows of 54 colours)."""
    z = zobrist_table()
    with np.errstate(over="ignore"):
        return z[np.arange(54), states.astype(np.int64)].sum(axis=-1, dtype=np.uint64)
