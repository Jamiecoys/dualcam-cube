"""The moves between two known states from the readings of one or two cameras. After cubevision
`crates/cube-decode/src/decode/mod.rs` (Apache-2.0, see NOTICE): a beam forwards from the start state, one backwards
from the end state, joined where both hold the same state; when they never meet, joined across a gap by a few turns.

Two cameras: each camera's readings keep cubevision's rules against that camera's own readings (weights, "nothing
moved" gates); interleaved, consecutive readings from different cameras always allow at least one turn (a merged
reading's span only says *its* faces did not change), and a camera that saw nothing move between two of its readings
forbids turns across every reading in between, the other camera's too.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from dualcam.decode.beam import Options, Step, chain, run_pass
from dualcam.decode.readings import Prepared, Reading, alike, prepare
from dualcam.decode.sequences import MOVES, hashes, sequences, token_name, tokens


@dataclass
class TimedMove:
    token: str  # a face turn (faces named by centre colour) or a slice (M E S)
    t: float  # ms


@dataclass
class DecodeResult:
    moves: list[TimedMove]
    solved: bool  # the two beams met (or were bridged): a path from start to end
    agreement: float  # share of the stickers read that the path explains
    gaps: list[float] = field(default_factory=list)  # times where the turns could not be followed
    readings: int = 0
    gated: bool = True


@dataclass
class _Plan:
    kept: list[Reading]
    prepared: list[Prepared]
    fits: list[int]
    weights: list[float]


def _plan(readings: list[Reading], o: Options) -> _Plan | None:
    kept, prepared = [], []
    for r in readings:
        p = prepare(r, o.misread)
        if p is not None:
            kept.append(r)
            prepared.append(p)
    if not prepared:
        return None
    # Weights: against the same camera's reading before
    weights, last_of = [], {}
    for r in kept:
        prev = last_of.get(r.cam)
        gap = r.start - (prev.end if prev is not None else 0.0)
        backed = min(1.0, (r.end - r.start + gap + 1.0) / o.correlation) if o.correlation > 0 else 1.0
        weights.append(backed if prev is not None and alike(prev, r, o.alike_share) else max(backed, o.fresh))
        last_of[r.cam] = r
    # Turns that fit before each reading
    fits = []
    for k, r in enumerate(kept):
        if k == 0:
            gap = r.start
        else:
            gap = r.start - kept[k - 1].end
        fit = int(max(0.0, 1.0 + np.floor(gap / o.min_turn_ms)))
        if k > 0 and kept[k - 1].cam != r.cam:
            fit = max(fit, 1)
        fits.append(min(fit, 10**9))
    # A camera that saw nothing move between two of its readings: no turn across anything between them,
    # unless another camera saw movement in between (a turn on the side the first camera cannot see)
    if o.still:
        prev_k: dict[int, int] = {}
        for k, r in enumerate(kept):
            p = prev_k.get(r.cam)
            if p is not None and r.moved is False:
                other_moved = any(kept[j].cam != r.cam and kept[j].moved is not False for j in range(p + 1, k))
                if not other_moved:
                    for j in range(p + 1, k + 1):
                        fits[j] = 0
            prev_k[r.cam] = k
    return _Plan(kept, prepared, fits, weights)


def _seq_tokens(length: int, seq: int, o: Options) -> list[int]:
    return list(sequences(length, o.slices).moves[seq])


def _span(prepared: list[Prepared], k: int) -> tuple[float, float]:
    """When the turns before reading k happened: after the reading before, up to this one."""
    hi = prepared[k].start
    if k == 0:
        return max(0.0, hi - 100.0), hi
    lo = prepared[k - 1].end if prepared[k - 1].end <= hi else prepared[k - 1].start
    return lo, hi


def _timed(tokens_: list[int], lo: float, hi: float) -> list[TimedMove]:
    out = []
    for j, t in enumerate(tokens_):
        out.append(TimedMove(token_name(t), round(lo + (hi - lo) * (j + 1) / len(tokens_), 1)))
    return out


def _forward_moves(fwd: list[Step], prepared: list[Prepared], k: int, i: int, o: Options) -> list[TimedMove]:
    out = []
    for step, length, seq in chain(fwd, k, i):
        if length:
            out += _timed(_seq_tokens(length, seq, o), *_span(prepared, step))
    return out


def _backward_moves(bwd: list[Step], prepared: list[Prepared], k: int, j: int, o: Options) -> list[TimedMove]:
    """The turns after reading k, from backward step n−1−k: each backward step holds the turns made after its
    reading (before the next one, or after the last)."""
    n = len(prepared)
    out = []
    for step, length, seq in reversed(chain(bwd, n - 1 - k, j)):
        if not length:
            continue
        r = n - 1 - step
        lo = prepared[r].end
        hi = prepared[r + 1].start if r + 1 < n else prepared[r].end + 150.0 * length
        if hi < lo:
            lo = prepared[r].start
        out += _timed(_seq_tokens(length, seq, o), lo, hi)
    return out


def _bridge(fwd_states, fwd_scores, bwd_states, bwd_scores, o: Options, most: int):
    """Turns joining one of the best states before a gap to one of the best after: up to 3 turns from each side."""
    depth = min(3, most)
    reach: dict[int, tuple[float, int, int, int]] = {}
    for b, (state, score) in enumerate(zip(bwd_states, bwd_scores, strict=True)):
        for L in range(depth + 1):
            q = sequences(L, o.slices)
            back = state[q.inverse]  # states L turns before this one
            sc = score - o.move_cost * L - o.slice_cost * q.slices
            for s, (h, v) in enumerate(zip(hashes(back).tolist(), sc.tolist(), strict=True)):
                if h not in reach or reach[h][0] < v:
                    reach[h] = (v, b, L, s)
    best = None
    for a, (state, score) in enumerate(zip(fwd_states, fwd_scores, strict=True)):
        for L in range(depth + 1):
            q = sequences(L, o.slices)
            ahead = state[q.perms]
            sc = score - o.move_cost * L - o.slice_cost * q.slices
            for s, (h, v) in enumerate(zip(hashes(ahead).tolist(), sc.tolist(), strict=True)):
                hit = reach.get(h)
                if hit is None or L + hit[2] > most:
                    continue
                total = v + hit[0]
                if best is None or total > best[0]:
                    best = (total, a, hit[1], (L, s), (hit[2], hit[3]))
    return best


def _decode_with(start: np.ndarray, end: np.ndarray, plan: _Plan, o: Options, on_progress=None) -> DecodeResult:
    pre = plan.prepared
    n = len(pre)
    report = on_progress or (lambda f: None)
    fwd = run_pass(start, pre, plan.fits, plan.weights, o, backwards=False, on_step=lambda f: report(f / 2))
    bwd_fits = [None] + [plan.fits[k] for k in range(n - 1, 0, -1)]
    bwd = run_pass(
        end, pre[::-1], bwd_fits, plan.weights[::-1], o, backwards=True, on_step=lambda f: report(0.5 + f / 2)
    )
    best = None
    for k in range(n):
        f, b = fwd[k], bwd[n - 1 - k]
        common, fi, bi = np.intersect1d(f.hashes, b.hashes, return_indices=True)
        if common.size == 0:
            continue
        totals = f.scores[fi] + b.scores[bi] - f.emitted[fi]
        m = int(np.argmax(totals))
        if best is None or totals[m] > best[0]:
            best = (float(totals[m]), k, int(fi[m]), int(bi[m]))
    if best is not None:
        _, k, i, j = best
        moves = _forward_moves(fwd, pre, k, i, o) + _backward_moves(bwd, pre, k, j, o)
        return _explain(start, plan, moves, True, [])
    # The beams never meet: join them across the longest gaps, best first
    if n >= 2:
        order = sorted(range(1, n), key=lambda k: pre[k - 1].end - pre[k].start)[:6]
        joined = None
        for k in order:
            f, b = fwd[k - 1], bwd[n - 1 - k]
            top_f, top_b = min(16, len(f.scores)), min(16, len(b.scores))
            most = max(1, min(6, plan.fits[k] if plan.fits[k] else 6))
            got = _bridge(f.states[:top_f], f.scores[:top_f], b.states[:top_b], b.scores[:top_b], o, most)
            if got is not None and (joined is None or got[0] > joined[0][0]):
                joined = (got, k)
        if joined is not None:
            (total, a, bb, (la, sa), (lb, sb)), k = joined
            lo, hi = _span(pre, k)
            middle = _seq_tokens(la, sa, o) + _seq_tokens(lb, sb, o)
            moves = _forward_moves(fwd, pre, k - 1, a, o)
            if middle:
                moves += _timed(middle, lo, hi)
            moves += _backward_moves(bwd, pre, k, bb, o)
            return _explain(start, plan, moves, True, [])
    # Not even so: the turns on each side, the gap left unknown
    k = max(range(1, n), key=lambda c: fwd[c - 1].scores[0] + bwd[n - 1 - c].scores[0]) if n >= 2 else 1
    moves = _forward_moves(fwd, pre, k - 1, 0, o)
    if n >= 2:
        moves += _backward_moves(bwd, pre, k, 0, o)
    return _explain(start, plan, moves, False, [pre[min(k, n - 1)].start])


def _explain(start: np.ndarray, plan: _Plan, moves: list[TimedMove], solved: bool, gaps: list[float]) -> DecodeResult:
    """Replay the moves against the readings: the share of the stickers read whose likeliest colour the path shows."""
    q1 = sequences(1, True)
    by_name = {token_name(t): t for t in range(len(tokens()))}
    state = start.copy()
    m = agree = total = 0
    for p in plan.prepared:
        while m < len(moves) and moves[m].t <= p.start:
            state = state[q1.perms[by_name[moves[m].token]]]
            m += 1
        for logs, st in zip(p.logs, p.stickers, strict=True):
            colours = state[st]  # (4, cells)
            sums = logs[np.arange(st.shape[1]), colours].sum(axis=1)
            rot = int(np.argmax(sums))
            top = logs.argmax(axis=1)
            agree += int((colours[rot] == top).sum())
            total += st.shape[1]
    return DecodeResult(moves, solved, agree / total if total else 0.0, gaps, len(plan.prepared))


def decode(
    start: np.ndarray, end: np.ndarray, readings: list[Reading], o: Options | None = None, on_progress=None
) -> DecodeResult:
    """The moves from `start` to `end` (54 colours each, faces by centre colour) that best explain the readings.
    With "nothing moved" gates when the cameras give them, and without when that leaves the path unjoined."""
    o = o or Options()
    gated_plan = _plan(readings, o)
    if gated_plan is None:
        return DecodeResult([], bool(np.array_equal(start, end)), 0.0)
    report = on_progress or (lambda f: None)
    # The gated decode first; the free one (when the gated one leaves the path unjoined) takes the bar's last part
    gated = _decode_with(start, end, gated_plan, o, lambda f: report(0.6 * f))
    if not o.still or gated.solved:
        return gated
    free_o = replace(o, still=False)
    free = _decode_with(start, end, _plan(readings, free_o), free_o, lambda f: report(0.6 + 0.4 * f))
    free.gated = False
    if free.solved or free.agreement > gated.agreement:
        return free
    return gated


def face_tokens(moves: list[TimedMove]) -> list[str]:
    """Moves as face turns in the centres' frame (a slice as its two faces), for comparing with a typed alg."""
    out = []
    by_name = {token_name(t): t for t in range(len(tokens()))}
    for m in moves:
        out += [MOVES[x] for x in tokens()[by_name[m.token]]]
    return out


def forward_states(
    start: np.ndarray, readings: list[Reading], o: Options | None = None, k: int = 3
) -> list[np.ndarray]:
    """The best `k` states the cube may be in after the readings, following them forwards from `start` with no end
    fixed: where a scramble actually led, when it was not done exactly as written."""
    o = o or Options()
    plan = _plan(readings, o)
    if plan is None:
        return [start]
    fwd = run_pass(start, plan.prepared, plan.fits, plan.weights, o, backwards=False)
    return [fwd[-1].states[i] for i in range(min(k, len(fwd[-1].states)))]


def backward_states(end: np.ndarray, readings: list[Reading], o: Options | None = None, k: int = 3) -> list[np.ndarray]:
    """The best `k` states the cube may have been in at the first reading, following the readings backwards from
    `end` with no start fixed: where a solve really started, when the cube was not scrambled as written."""
    o = o or Options()
    plan = _plan(readings, o)
    if plan is None:
        return [end]
    n = len(plan.prepared)
    bwd_fits = [None] + [plan.fits[i] for i in range(n - 1, 0, -1)]
    bwd = run_pass(end, plan.prepared[::-1], bwd_fits, plan.weights[::-1], o, backwards=True)
    return [bwd[-1].states[i] for i in range(min(k, len(bwd[-1].states)))]
