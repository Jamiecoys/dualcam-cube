"""One beam through the readings, forwards from the start state or backwards from the end state. A numpy port of
cubevision `crates/cube-decode/src/decode/pass.rs` (Apache-2.0, see NOTICE): every state kept goes on by no turn,
one turn, or a few when the time allows; equal states merge (the best way to each kept); each reading scores them;
the best `beam` stay. Candidates that cannot enter the beam even if read perfectly are not scored.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from dualcam.decode.readings import Prepared
from dualcam.decode.sequences import hashes, sequences, zobrist_table


@dataclass(frozen=True)
class Options:
    beam: int = 1024  # states kept after each reading
    deep: int = 64  # states that also try three turns in a row
    deeper: int = 8  # states that also try four
    move_cost: float = 1.8  # log-likelihood a turn must earn
    slices: bool = True  # slices as one turn of the hands (M rather than R L')
    slice_cost: float = 2.2
    misread: float = 0.5  # probability that a face read is wrong altogether
    correlation: float = 300.0  # a view counts fully once this many ms of video back it
    fresh: float = 0.5  # weight of a reading unlike the camera's one before
    alike_share: float = 0.5
    still: bool = True  # no turn while a camera saw nothing move
    min_turn_ms: float = 70.0  # the fastest turns of a person


@dataclass
class Step:
    states: np.ndarray  # (m, 54) uint8, best first
    hashes: np.ndarray  # (m,) uint64
    scores: np.ndarray  # (m,) total so far
    emitted: np.ndarray  # (m,) this reading's own part
    parent: np.ndarray  # (m,) index in the step before
    length: np.ndarray  # (m,) turns since the step before
    seq: np.ndarray  # (m,) which sequence of that length


class _FaceSpec(ctypes.Structure):
    _fields_ = [
        ("n_cells", ctypes.c_int32),
        ("logs", ctypes.POINTER(ctypes.c_double)),
        ("stickers", ctypes.POINTER(ctypes.c_uint8)),
        ("turns", ctypes.POINTER(ctypes.c_double)),
        ("garbage", ctypes.c_double),
    ]


@cache
def _load_c_beam():
    so = Path(__file__).with_name("_beam.so")
    if not so.exists():
        return None
    lib = ctypes.CDLL(str(so))
    fn = lib.beam_step
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),  # states
        ctypes.POINTER(ctypes.c_double),  # scores
        ctypes.c_int32,  # n_states
        ctypes.c_int32,  # beam
        ctypes.c_int32,  # top
        ctypes.POINTER(ctypes.c_int32),  # tries
        ctypes.POINTER(ctypes.c_int32),  # n_seqs
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),  # gathers
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),  # slices
        ctypes.c_double,  # move_cost
        ctypes.c_double,  # slice_cost
        ctypes.POINTER(ctypes.c_uint64),  # zobrist
        ctypes.c_int32,  # n_faces
        ctypes.POINTER(_FaceSpec),  # faces
        ctypes.c_double,  # keep
        ctypes.c_double,  # weight
        ctypes.c_double,  # bound_val
        ctypes.POINTER(ctypes.c_uint8),  # out_states
        ctypes.POINTER(ctypes.c_uint64),  # out_hashes
        ctypes.POINTER(ctypes.c_double),  # out_scores
        ctypes.POINTER(ctypes.c_double),  # out_emitted
        ctypes.POINTER(ctypes.c_int32),  # out_parent
        ctypes.POINTER(ctypes.c_int32),  # out_length
        ctypes.POINTER(ctypes.c_int32),  # out_seq
    ]
    fn.restype = ctypes.c_int32
    return fn


@cache
def _seq_c_buffers(length: int, slices: bool, backwards: bool):
    q = sequences(length, slices)
    g = np.ascontiguousarray(q.inverse if backwards else q.perms, dtype=np.uint8)
    s = np.ascontiguousarray(q.slices, dtype=np.int32)
    return len(q.moves), g, s


def _tries(o: Options, length: int, n: int) -> int:
    return min(n, o.deeper) if length == 4 else min(n, o.deep) if length == 3 else n


def _run_pass_c(
    fn,
    start: np.ndarray,
    readings: list[Prepared],
    fits: list[int | None],
    weights: list[float],
    o: Options,
    backwards: bool,
    on_step=None,
) -> list[Step]:
    keep = float(np.log(1 - o.misread))
    z = np.ascontiguousarray(zobrist_table(), dtype=np.uint64)
    z_ptr = z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    states = np.ascontiguousarray(start, dtype=np.uint8)[None]
    scores = np.zeros(1, dtype=np.float64)
    steps: list[Step] = []

    for k, reading in enumerate(readings):
        top = 3 if fits[k] is None else min(fits[k], 4)
        n = len(scores)
        tries_arr = np.array([_tries(o, L, n) for L in range(top + 1)], dtype=np.int32)
        n_seqs_arr = np.empty(top + 1, dtype=np.int32)
        g_refs, s_refs = [], []
        g_ptrs = (ctypes.POINTER(ctypes.c_uint8) * (top + 1))()
        s_ptrs = (ctypes.POINTER(ctypes.c_int32) * (top + 1))()
        for L in range(top + 1):
            S, g_buf, s_buf = _seq_c_buffers(L, o.slices, backwards)
            n_seqs_arr[L] = S
            g_refs.append(g_buf)
            s_refs.append(s_buf)
            g_ptrs[L] = g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            s_ptrs[L] = s_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        nf = len(reading.logs)
        faces_arr = (_FaceSpec * max(nf, 1))()
        face_refs = []
        for fi, (lg, st, tr, gb) in enumerate(
            zip(reading.logs, reading.stickers, reading.turns, reading.garbage, strict=True)
        ):
            lg_c = np.ascontiguousarray(lg, dtype=np.float64)
            st_c = np.ascontiguousarray(st, dtype=np.uint8)
            tr_c = np.ascontiguousarray(tr, dtype=np.float64)
            face_refs.append((lg_c, st_c, tr_c))
            faces_arr[fi] = _FaceSpec(
                st_c.shape[1],
                lg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                st_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                tr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                float(gb),
            )

        w = float(weights[k])
        bound_val = w * reading.bound(keep)

        out_states = np.empty((o.beam, 54), dtype=np.uint8)
        out_hashes = np.empty(o.beam, dtype=np.uint64)
        out_scores = np.empty(o.beam, dtype=np.float64)
        out_emitted = np.empty(o.beam, dtype=np.float64)
        out_parent = np.empty(o.beam, dtype=np.int32)
        out_length = np.empty(o.beam, dtype=np.int32)
        out_seq = np.empty(o.beam, dtype=np.int32)

        out_n = fn(
            states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            o.beam,
            top,
            tries_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_seqs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            g_ptrs,
            s_ptrs,
            float(o.move_cost),
            float(o.slice_cost),
            z_ptr,
            nf,
            faces_arr,
            keep,
            w,
            bound_val,
            out_states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_hashes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_emitted.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_parent.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_length.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if out_n < 0:
            raise MemoryError("beam_step out of memory")
        step = Step(
            out_states[:out_n],
            out_hashes[:out_n],
            out_scores[:out_n],
            out_emitted[:out_n],
            out_parent[:out_n],
            out_length[:out_n],
            out_seq[:out_n],
        )
        steps.append(step)
        if on_step is not None and (k % 25 == 0 or k == len(readings) - 1):
            on_step((k + 1) / len(readings))
        states, scores = step.states, step.scores
    return steps


def run_pass(
    start: np.ndarray,
    readings: list[Prepared],
    fits: list[int | None],
    weights: list[float],
    o: Options,
    backwards: bool,
    on_step=None,
) -> list[Step]:
    """`fits[k]`: turns that fit before reading k (None: up to three). `backwards`: turns are undone (from the end
    state, readings reversed)."""
    fn = _load_c_beam()
    if fn is not None:
        return _run_pass_c(fn, start, readings, fits, weights, o, backwards, on_step)
    keep = float(np.log(1 - o.misread))
    states = np.asarray(start, np.uint8)[None]
    scores = np.zeros(1)
    steps: list[Step] = []
    for k, reading in enumerate(readings):
        top = 3 if fits[k] is None else min(fits[k], 4)
        n = len(scores)
        cands, base, parent, length, seq = [], [], [], [], []
        for L in range(top + 1):
            t = _tries(o, L, n)
            if t == 0:
                continue
            q = sequences(L, o.slices)
            gather = q.inverse if backwards else q.perms
            S = len(q.moves)
            cands.append(states[:t][:, gather].reshape(t * S, 54))
            base.append((scores[:t, None] - o.move_cost * L - o.slice_cost * q.slices[None, :]).reshape(-1))
            parent.append(np.repeat(np.arange(t), S))
            length.append(np.full(t * S, L))
            seq.append(np.tile(np.arange(S), t))
        cand = np.concatenate(cands)
        b = np.concatenate(base)
        par, ln, sq = np.concatenate(parent), np.concatenate(length), np.concatenate(seq)
        # The best way to each state: best base first, then the first of each hash
        order = np.argsort(-b, kind="stable")
        h = hashes(cand[order])
        _, first = np.unique(h, return_index=True)
        first.sort()
        idx = order[first]
        cand, b, par, ln, sq, h = cand[idx], b[idx], par[idx], ln[idx], sq[idx], h[first]
        w = weights[k]
        # Score the best `beam` by base first; whatever cannot beat the worst of them even read perfectly is left out
        emitted = np.full(len(b), -np.inf)
        head = min(len(b), o.beam)
        emitted[:head] = w * reading.score(cand[:head], keep)
        if len(b) > head:
            floor = np.sort(b[:head] + emitted[:head])[-o.beam] if head >= o.beam else -np.inf
            rest = np.nonzero(b[head:] + w * reading.bound(keep) + 1e-6 > floor)[0] + head
            if rest.size:
                emitted[rest] = w * reading.score(cand[rest], keep)
        total = b + emitted
        best = np.argsort(-total, kind="stable")[: o.beam]
        best = best[np.isfinite(total[best])]
        step = Step(cand[best], h[best], total[best], emitted[best], par[best], ln[best], sq[best])
        steps.append(step)
        if on_step is not None and (k % 25 == 0 or k == len(readings) - 1):
            on_step((k + 1) / len(readings))
        states, scores = step.states, step.scores
    return steps


def chain(steps: list[Step], k: int, index: int) -> list[tuple[int, int, int]]:
    """(step, length, sequence) of the turns that led to state `index` at step `k`, from the first step."""
    out = []
    for i in range(k, -1, -1):
        s = steps[i]
        out.append((i, int(s.length[index]), int(s.seq[index])))
        index = int(s.parent[index])
    out.reverse()
    return out
