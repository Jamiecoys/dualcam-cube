"""A recorded session to moves: which hold the scramble was done in, whether the recording holds the scramble too
(it starts solved) or only the solve, where the scramble ends, and each part decoded.

Faces are named by centre colour throughout (white U, red R, green F, yellow D, orange L, blue B). A scramble done
holding the cube another way (e.g. yellow on top) turns other colours: the hold is found from the readings.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from dualcam.cube.notation import format_alg, invert, parse_alg, simplify
from dualcam.cube.state import Cube
from dualcam.decode.beam import Options
from dualcam.decode.decoder import DecodeResult, backward_states, decode, face_tokens, forward_states
from dualcam.decode.fit import best_fit, fit_bins, state_window
from dualcam.decode.readings import Prepared, Reading, merge_session, prepare
from dualcam.decode.sequences import MOVES, hashes
from dualcam.vision.read_session import load_readings

SOLVED = Cube.solved().colors().astype(np.uint8)
# A hold whose scrambled state fits no better than this was not what the cube showed: the scramble was not done as
# written (a turn missed or turned the other way). The fit of a state shown is about −3; of one not shown, −9
SCRAMBLE_FIT = -6.0
# A followed solve this doubtful is tried again allowing turns this quick, ms (see `decode_session`)
DOUBTFUL_AGREEMENT = 0.78
QUICK_TURN_MS = 55.0


def holds() -> list[str]:
    """The 24 ways to hold a cube, as rotations from white top, green front."""
    return [f"{a} {b}".strip() for a in ["", "x", "x2", "x'", "z", "z'"] for b in ["", "y", "y2", "y'"]]


def in_hold(alg: str, hold: str) -> list[str]:
    """An alg done holding the cube in `hold`, as face turns named by centre colour."""
    out = []
    back = format_alg(invert(hold)) if hold else ""
    for m in parse_alg(alg):
        target = Cube.solved().apply(f"{hold} {m} {back}")
        out.append(next(f + a for f in "URFDLB" for a in ("", "2", "'") if Cube.solved().apply(f + a) == target))
    return out


def scrambled(scramble: str, hold: str) -> np.ndarray:
    return Cube.solved().apply(" ".join(in_hold(scramble, hold))).colors().astype(np.uint8)


def scramble_for(state: np.ndarray, hold: str) -> str | None:
    """A scramble, in the cuber's hold, that leads to `state` (colours as `scrambled` gives them): the cube's real
    start when it was not scrambled as written. None without the solver or for an impossible state."""
    try:
        import kociemba
    except ImportError:
        return None
    from dualcam.cube.notation import format_alg, invert

    try:
        solution = kociemba.solve("".join("URFDLB"[int(c)] for c in state))
    except ValueError:
        return None
    moves = format_alg(invert(solution)).split()
    # in_hold relabels faces for the hold; undo that relabelling
    relabel = dict(zip(in_hold("U R F D L B", hold), "URFDLB", strict=True))
    out = " ".join(relabel[m[0]] + m[1:] for m in moves)
    return out if np.array_equal(scrambled(out, hold), state) else None


def detect_hold(prepared: list[Prepared], scramble: str, misread: float) -> tuple[str, float]:
    """The hold whose scrambled state some second of the recording fits best."""
    best = ("", -np.inf)
    for h in holds():
        fit = best_fit(*fit_bins(prepared, scrambled(scramble, h), misread))
        if fit > best[1]:
            best = (h, fit)
    return best


def _recover_scramble(
    prepared_pre: list[Prepared], scramble: str, hold: str, misread: float
) -> tuple[np.ndarray, float] | None:
    """Best state 1 move edit away from `scramble` in `hold` (drop, change amount, or append) against pre-solve
    readings."""
    if not prepared_pre:
        return None
    moves = in_hold(scramble, hold)
    seen: set[int] = set()
    states: list[np.ndarray] = []

    def add(alg: list[str]) -> None:
        state = Cube.solved().apply(" ".join(alg)).colors().astype(np.uint8)
        h = int(hashes(state[None])[0])
        if h not in seen:
            seen.add(h)
            states.append(state)

    for i in range(len(moves)):
        add(moves[:i] + moves[i + 1 :])
        face, amt = moves[i][0], moves[i][1:]
        for new_amt in ("", "2", "'"):
            if new_amt != amt:
                add([*moves[:i], face + new_amt, *moves[i + 1 :]])
    for m in MOVES:
        add([*moves, m])

    keep = float(np.log(1 - misread))
    batch = np.stack(states)
    scores = np.zeros(len(states), dtype=np.float64)
    for p in prepared_pre:
        scores += p.score(batch, keep) - p.bound(keep)
    scores /= len(prepared_pre)
    k = int(np.argmax(scores))
    return states[k], float(scores[k])


@dataclass
class Part:
    name: str  # "scramble" or "solve"
    start_ms: float
    end_ms: float
    moves: list[dict]  # {"token", "t"} as decoded (faces by centre colour, slices when timing says so)
    simplified: str  # face turns, simplified
    met: bool
    agreement: float
    gaps: list[float] = field(default_factory=list)
    expected: str | None = None  # the scramble in centre colours, when known
    edit_distance: int | None = None


def edit_distance(a: list[str], b: list[str]) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def _part(name: str, res: DecodeResult, lo: float, hi: float, expected: list[str] | None) -> Part:
    simple = format_alg(simplify(" ".join(face_tokens(res.moves))))
    p = Part(
        name, lo, hi, [{"token": m.token, "t": m.t} for m in res.moves], simple, res.solved, res.agreement, res.gaps
    )
    if expected is not None:
        p.expected = " ".join(expected)
        p.edit_distance = edit_distance(simple.split(), format_alg(simplify(" ".join(expected))).split())
    return p


def decode_session(
    session: Path,
    cams: set[int] | None = None,
    o: Options | None = None,
    hold: str | None = None,
    includes_scramble: bool | None = None,
    progress=print,
    scramble_part: bool = True,
) -> dict:
    """Decode a session; returns (and the caller may save) the parts and how they were found."""
    o = o or Options()
    meta = json.loads((session / "session.json").read_text())
    scramble = meta["scramble"]
    records = load_readings(session)
    readings = merge_session(records, cams)
    prepared = [p for p in (prepare(r, o.misread) for r in readings) if p is not None]
    hold_auto = hold is None
    if hold_auto:
        hold, hold_fit = detect_hold(prepared, scramble, o.misread)
    else:
        f, counts = fit_bins(prepared, scrambled(scramble, hold), o.misread)
        hold_fit = best_fit(f, counts) if len(f) else None
    if hold_fit is not None:
        progress(f"  hold: {hold or 'white top, green front'} (fit {hold_fit:.1f})")
    w_state = scrambled(scramble, hold)
    window = state_window(prepared, w_state, o.misread)
    if includes_scramble is None:
        # The recording starts solved (scramble included) when its first seconds fit solved better than scrambled
        early = [p for p in prepared if p.start < (window.start if window else 3000.0)][:60]
        keep = float(np.log(1 - o.misread))
        fit_solved = np.mean([p.score(SOLVED[None], keep)[0] - p.bound(keep) for p in early]) if early else -np.inf
        fit_w = np.mean([p.score(w_state[None], keep)[0] - p.bound(keep) for p in early]) if early else -np.inf
        includes_scramble = bool(fit_solved > fit_w + 2.0)
    scramble_mismatch = bool(not includes_scramble and hold_fit is not None and hold_fit < SCRAMBLE_FIT)
    if scramble_mismatch and hold_auto:
        progress(
            f"  warning: scrambled cube did not match the written scramble (fit {hold_fit:.1f}); assuming default hold"
        )
        hold = ""
        w_state = scrambled(scramble, hold)
    written_state = w_state
    result = {
        "session": str(session),
        "cams": sorted(cams) if cams else "all",
        "hold": hold,
        "hold_fit": None if hold_fit is None else round(hold_fit, 2),
        "scramble_mismatch": scramble_mismatch,
        "includes_scramble": includes_scramble,
        "scramble": scramble,
        "options": asdict(o),
        "parts": [],
    }
    end_t = max(r.end for r in readings) if readings else 0.0
    timer = meta.get("timer") or {}
    if "start" in timer and "stop" in timer:
        # Timed in the app: the solve is exactly from the timer's start to its stop (a little after, for the last
        # turn's frames); the scramble part, when recorded, ends where the solve starts
        start, stop = float(timer["start"]), float(timer["stop"]) + 500.0
        result["timer"] = {"start": start, "stop": float(timer["stop"])}
        progress(f"  timer: solve from {start / 1000:.2f} to {timer['stop'] / 1000:.2f} s")
        segs = []
        if includes_scramble:
            segs.append(("scramble", SOLVED, w_state, 0.0, start, in_hold(scramble, hold)))
        segs.append(("solve", w_state, SOLVED, start, stop, None))
        split = start
    elif includes_scramble:
        if window is None:
            raise ValueError("the scrambled state is never seen: cannot tell where the scramble ends")
        split = (window.start + window.end) / 2
        result["scrambled_window"] = asdict(window)
        progress(f"  scrambled from {window.start / 1000:.2f} to {window.end / 1000:.2f} s (fit {window.fit:.1f})")
        segs = [
            ("scramble", SOLVED, w_state, 0.0, split, in_hold(scramble, hold)),
            ("solve", w_state, SOLVED, split, end_t + 1, None),
        ]
    else:
        segs = [("solve", w_state, SOLVED, 0.0, end_t + 1, None)]
        split = 0.0
    from concurrent.futures import ProcessPoolExecutor

    from dualcam.progress import READ_SHARE, Progress

    bar = Progress(session, "decoding", READ_SHARE, 1.0)
    sizes = [sum(1 for r in readings if lo <= r.start < hi) for _, _, _, lo, hi, _ in segs]
    total = sum(sizes) or 1
    done_before = 0
    # A scramble not done as written: follow it forwards from solved to see where it really led, and solve from there
    if includes_scramble and hold_fit is not None and hold_fit < SCRAMBLE_FIT and len(segs) == 2:
        progress(f"  the scrambled state is never clearly seen (fit {hold_fit:.1f}): following the scramble as done")
        lo, hi = segs[0][3], segs[0][4]
        candidates = forward_states(SOLVED, [r for r in readings if lo <= r.start < hi], o, k=3)
        best = None
        sl = [r for r in readings if segs[1][3] <= r.start < segs[1][4]]
        # The written scramble stays a candidate: a poor fit may only be a poor view of it (20261201-172915 was
        # followed from it, agreement 0.79, and from none of the states followed forwards)
        for cand in [*candidates, w_state]:
            res = decode(cand, SOLVED, sl, o)
            if best is None or (res.solved, res.agreement) > (best[1].solved, best[1].agreement):
                best = (cand, res)
        if best[0] is w_state:
            progress("  the solve is followed best from the scramble as written")
        else:
            w_state = best[0]
            result["scramble_as_written"] = False
            diff = int((w_state != scrambled(scramble, hold)).sum())
            result["scramble_differences"] = diff
            result["start_scramble"] = scramble_for(w_state, hold)
            progress(f"  scrambled state as done differs from the written one in {diff} stickers")
            segs = [(segs[0][0], SOLVED, w_state, segs[0][3], segs[0][4], None), (segs[1][0], w_state, *segs[1][2:])]
        a_solve = best[1]
    elif scramble_mismatch and "start" in timer and not includes_scramble:
        # Timed, scramble not seen done, and the cube at the start is not the written scramble: follow the solve
        # (and the inspection before it, cube held still) backwards from solved to where it really started
        progress(f"  the cube was not scrambled as written (fit {hold_fit:.1f}): finding where the solve started")
        best = _find_start(readings, segs[-1][3], segs[-1][4], o, [w_state])
        w_state = best[0]
        result["scramble_differences"] = int((w_state != scrambled(scramble, hold)).sum())
        result["start_scramble"] = scramble_for(w_state, hold)
        progress(f"  the solve started {result['scramble_differences']} stickers away from the written scramble")
        segs = [(*segs[-1][:1], w_state, *segs[-1][2:])]
        a_solve = best[1]
    else:
        a_solve = None
    # The scramble part is only for measuring accuracy: skipped on request (the app), else decoded in its own process
    # while this one decodes the solve
    pool, pending = None, {}
    if not scramble_part:
        keep = [(seg, size) for seg, size in zip(segs, sizes, strict=True) if seg[0] != "scramble"]
        segs, sizes = [k[0] for k in keep], [k[1] for k in keep]
        total = sum(sizes) or 1
    elif len(segs) == 2 and segs[0][0] == "scramble":
        name0, a0, b0, lo0, hi0, _ = segs[0]
        pool = ProcessPoolExecutor(max_workers=1)
        pending["scramble"] = pool.submit(decode, a0, b0, [r for r in readings if lo0 <= r.start < hi0], o)
        total = sizes[1] or 1
        sizes = [0, sizes[1]]
    # Parts decoded elsewhere are collected last (the solve meanwhile), then put back in recording order
    order = sorted(range(len(segs)), key=lambda i: segs[i][0] in pending)
    found: dict[int, dict] = {}
    for i in order:
        (name, a, b, lo, hi, expected), size = segs[i], sizes[i]
        part_readings: list[Reading] = [r for r in readings if lo <= r.start < hi]

        def on_progress(f: float, before=done_before, size=size, name=name) -> None:
            bar.update((before + f * size) / total, f"{name}: {f:.0%}")

        if name in pending:
            res = pending[name].result()
        elif name == "solve" and a_solve is not None:
            res = a_solve
        else:
            res = decode(a, b, part_readings, o, on_progress)
        # A camera reading badly (out of focus, cube cut off) can stop the two together from following the solve:
        # then each camera alone too, keeping the one that follows it best
        used_cams = sorted({r.cam for r in part_readings})
        if name == "solve" and not res.solved and len(used_cams) > 1:
            for c in used_cams:
                alone = decode(a, b, [r for r in part_readings if r.cam == c], o)
                progress(f"  solve with camera {c} alone: followed {alone.solved}, agreement {alone.agreement:.2f}")
                if (alone.solved, alone.agreement) > (res.solved, res.agreement):
                    res = alone
                    result["solve_cameras"] = [c]
        res_readings, res_o = part_readings, o  # what the result kept was decoded from
        if name == "solve" and result.get("solve_cameras"):
            res_readings = [r for r in part_readings if r.cam in result["solve_cameras"]]
        # Still not followed: once more with a beam four times as wide (the right state may have fallen out of it
        # before a hard stretch; this followed 1 of 4 broken solves, 2026-12-02)
        if name == "solve" and not res.solved:
            wide = decode(a, b, part_readings, replace(o, beam=o.beam * 4))
            progress(f"  solve with a wider beam: followed {wide.solved}, agreement {wide.agreement:.2f}")
            if (wide.solved, wide.agreement) > (res.solved, res.agreement):
                res, res_readings, res_o = wide, part_readings, replace(o, beam=o.beam * 4)
                result["wide_beam"] = True
        # Timed and still not followed from the written scramble, though its fit did not say it was not done as
        # written: look for where the solve really started too (followed 20261202-142305 once the fit ignored the
        # empty bins before the timer)
        if name == "solve" and not res.solved and "start" in timer and not includes_scramble and a_solve is None:
            progress("  solve not followed from the written scramble: finding where it started")
            cand, back = _find_start(readings, lo, hi, o, [])
            if (back.solved, back.agreement) > (res.solved, res.agreement):
                res, a, res_readings, res_o = back, cand, part_readings, o
                result.pop("solve_cameras", None)
                result.pop("wide_beam", None)
                result["scramble_differences"] = int((cand != written_state).sum())
                result["start_scramble"] = scramble_for(cand, hold)
        if name == "solve" and not includes_scramble and scramble_mismatch and not res.solved:
            prepared_pre = [p for p in prepared if p.start < split]
            recovered = _recover_scramble(prepared_pre, scramble, hold, o.misread)
            if recovered is not None and recovered[1] >= SCRAMBLE_FIT:
                best_state, edit_fit = recovered
                retry = decode(best_state, SOLVED, part_readings, o)
                progress(
                    f"  solve from 1-edit scramble (fit {edit_fit:.1f}): "
                    f"followed {retry.solved}, agreement {retry.agreement:.2f}"
                )
                if retry.solved:
                    res, a, res_readings, res_o = retry, best_state, part_readings, o
                    result.pop("solve_cameras", None)
                    result.pop("wide_beam", None)
                    result["scramble_as_written"] = False
                    result["scramble_differences"] = int((best_state != written_state).sum())
                    result["start_scramble"] = scramble_for(best_state, hold)
                    result["scramble_mismatch"] = False
        done_before += size
        part = _part(name, res, lo, hi, expected)
        learn = (0.0, split) if includes_scramble else None

        def analysis_of(part: Part, a=a, learn=learn) -> dict:
            from dualcam.analysis.solve import analyse

            return analyse(
                records if cams is None else [r for r in records if r["cam"] in cams],
                asdict(part),
                a,
                hold,
                learn,
                result.get("start_scramble") or scramble,
                _saved_calibration(session, meta),
                _user_algs(session),
                meta.get("fronts"),
                session.parent,
            )

        if name == "solve" and part.met:
            result["analysis"] = analysis_of(part)
            # Followed, but doubtfully (low agreement, or both OLL and PLL skipped: turns run together into a long
            # cross): once more letting turns be as quick as 55 ms, kept only when clearly better and still followed
            if res_o.min_turn_ms > QUICK_TURN_MS and (
                res.agreement < DOUBTFUL_AGREEMENT or _ll_skipped(result["analysis"])
            ):
                quick = decode(a, b, res_readings, replace(res_o, min_turn_ms=QUICK_TURN_MS))
                progress(f"  solve with quicker turns: followed {quick.solved}, agreement {quick.agreement:.2f}")
                if quick.solved:
                    q_part = _part(name, quick, lo, hi, expected)
                    q_analysis = analysis_of(q_part)
                    named = _ll_skipped(result["analysis"]) and _ll_named(q_analysis)
                    if quick.agreement >= res.agreement + 0.01 or named:
                        res, part, result["analysis"] = quick, q_part, q_analysis
                        result["retry"] = "min_turn_55"
        found[i] = asdict(part)
        extra = f", edit distance {part.edit_distance} to the scramble" if part.edit_distance is not None else ""
        progress(
            f"  {name}: {len(part.simplified.split())} moves, met {part.met}, agreement {part.agreement:.2f}{extra}"
        )
        if name == "solve" and part.met:
            if learn:  # a scramble watched in a known hold: keep its camera rotations for timer-only recordings
                _keep_calibration(session, meta, result["analysis"])
            progress(f"  solve as written: {result['analysis']['cuber']}")
    if pool is not None:
        pool.shutdown()
    result["parts"] = [found[i] for i in range(len(segs))]
    bar.update(1.0, "done", force=True)
    return result


def _find_start(
    readings: list[Reading], lo: float, hi: float, o: Options, others: list[np.ndarray]
) -> tuple[np.ndarray, DecodeResult]:
    """Where a timed solve (from `lo` to `hi`) really started: the solve and the inspection before it (cube held
    still) followed backwards from solved; each start found, and `others`, decoded forwards, the best kept."""
    candidates = backward_states(SOLVED, [r for r in readings if r.start < hi], o, k=3)
    sl = [r for r in readings if lo <= r.start < hi]
    best = None
    for cand in [*candidates, *others]:
        res = decode(cand, SOLVED, sl, o)
        if best is None or (res.solved, res.agreement) > (best[1].solved, best[1].agreement):
            best = (cand, res)
    return best


def _ll_skipped(analysis: dict) -> bool:
    return analysis.get("oll_case") in (None, "skip") and analysis.get("pll_case") in (None, "skip")


def _ll_named(analysis: dict) -> bool:
    return analysis.get("oll_case") not in (None, "skip") and analysis.get("pll_case") not in (None, "skip")


def _saved_calibration(session: Path, meta: dict) -> dict[int, np.ndarray]:
    from dualcam.capture import calibration

    by_name = calibration.load(session.parent)
    return {c["id"]: by_name[c["name"]] for c in meta["cameras"] if c["name"] in by_name}


def _keep_calibration(session: Path, meta: dict, analysis: dict, min_quality: float = 0.6) -> None:
    """Save each camera's rotation learnt from this recording's scramble, when its orientation fitted that hold
    consistently (keys may be ints, or strings once read back from JSON)."""
    from dualcam.capture import calibration

    def get(d: dict, cid: int):
        return d.get(cid, d.get(str(cid)))

    good = {}
    for c in meta["cameras"]:
        k = get(analysis.get("camera_rotations", {}), c["id"])
        q = get(analysis.get("orientation_quality", {}), c["id"]) or 0.0
        if k is not None and q >= min_quality:
            good[c["name"]] = np.asarray(k, float)
    if good:
        calibration.save(session.parent, good, f"scramble in {session.name}")


def _user_algs(session: Path) -> dict:
    """The algs the cuber added in the cases library (kept next to the sessions folder)."""
    from dualcam.analysis.library import user_algs

    return user_algs(session.parent)


def reanalyse(session: Path, progress=print) -> dict:
    """Redo the solve's analysis (notation, CFOP, cases) from a saved moves.json, without decoding again."""
    from dualcam.analysis.solve import analyse

    result = json.loads((session / "moves.json").read_text())
    solve = next((p for p in result["parts"] if p["name"] == "solve"), None)
    if solve is None or not solve["met"]:
        raise ValueError("no followed solve in this session's moves.json")
    records = load_readings(session)
    meta = json.loads((session / "session.json").read_text())
    cams = result.get("cams")
    if isinstance(cams, list):
        records = [r for r in records if r["cam"] in cams]
    start = scrambled(result.get("start_scramble") or result["scramble"], result["hold"])
    learn = (0.0, solve["start_ms"]) if result["includes_scramble"] else None
    # A solve analysed with the saved calibration keeps the one it was analysed with: the saved one changes when
    # the cameras are moved and calibrated again, and would turn the frame of every solve recorded before
    prior = result.get("analysis") or {}
    saved = _saved_calibration(session, meta)
    if prior.get("calibration_source") == "saved" and prior.get("camera_rotations"):
        saved = {int(c): np.asarray(k, float) for c, k in prior["camera_rotations"].items()}
    result["analysis"] = analyse(
        records,
        solve,
        start,
        result["hold"],
        learn,
        result.get("start_scramble") or result["scramble"],
        saved,
        _user_algs(session),
        meta.get("fronts"),
        session.parent,
    )
    progress(f"  solve as written: {result['analysis']['cuber']}")
    return result
