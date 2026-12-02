"""Camera-timed OLL / PLL practice: what the cube should look like (set up, done, another case), how one frame's faces
compare with those states, and the watch over time that finds the set-up (T0, recognition starts), the first turn
(T1, execution starts) and the case done (T2), or a miss.

States are 54 colours keyed by centre colour, as the decoder scores them (sticker `c * 9 + i` is cell i of the face
whose centre is colour c, the cells as in the white-top, green-front model): which way the cube is held does not change
them, and a face read is compared in its likeliest of the 4 rotations.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from dualcam.cube.state import Cube

# The practice hold, from the model's white top / green front: yellow top, green front
HOLD = "z2"
# A sticker counts only when the reader is this sure of its colour (probabilities are floored: at most ~0.9)
CONFIDENT = 0.75
# Fewer confident stickers than this in a frame: nothing is said about it
MIN_SEEN = 6
# A state fits a frame with at most this many confident stickers against it (one misread)
TOLERANCE = 1
# One state is told from another when it fits by this many stickers more
MARGIN = 2
# Each transition needs this many readable frames in a row saying the same
AGREE = 2
# Done, this many (tuned on 30 recorded solves: with 2, the top read all yellow mid-OLL fired early in 3 of 30)
DONE_AGREE = 3
# Done but another case could look the same from here (PLL, one side face in view): done once read so, with no sticker
# against it, this many frames in a row
UNSURE_DONE = 3
# After the first turn, a cube read unchanged this long but not done: a miss
STILL_S = 2.0
# After the first turn, not done within this long: a miss
TIMEOUT_S = 30.0

# A face read in rotation r: cell i of the reading is sticker ROT[r][i] of the face (as dualcam.decode.readings)
ROT = np.array(
    [[0, 1, 2, 3, 4, 5, 6, 7, 8], [6, 3, 0, 7, 4, 1, 8, 5, 2], [8, 7, 6, 5, 4, 3, 2, 1, 0], [2, 5, 8, 1, 4, 7, 0, 3, 6]]
)


@cache
def _relabel() -> dict[str, str]:
    """Each face turn done in the practice hold, as the face turn of the white-top model that does the same."""
    from dualcam.cube.notation import format_alg, invert

    back = format_alg(invert(HOLD))
    turns = [f + a for f in "URFDLB" for a in ("", "2", "'")]
    out = {}
    for m in turns:
        target = Cube.solved().apply(f"{HOLD} {m} {back}")
        out[m] = next(t for t in turns if Cube.solved().apply(t) == target)
    return out


def held_state(alg: str) -> np.ndarray:
    """The colours (keyed by centre colour) after `alg`, face turns done from solved in the practice hold."""
    relabel = _relabel()
    return Cube.solved().apply(" ".join(relabel[m] for m in alg.split())).colors().astype(np.uint8)


@dataclass
class Targets:
    kind: str
    case: str
    setup: np.ndarray  # (54,) the case set up
    done: np.ndarray  # (n, 54) any state that counts as done
    other: np.ndarray  # (m, 54) other states worth naming (PLL: the other PLL cases), maybe empty
    other_names: list[str]


@cache
def _ll_states() -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Every PLL state with any U turn before and after: (solved with a U turn (4, 54), the others, their names)."""
    from dualcam.analysis.cases import PLL_ALGS
    from dualcam.analysis.library import setup_for

    aufs = ["", "U", "U2", "U'"]
    solved = np.array([held_state(a) for a in aufs])
    seen = {s.tobytes() for s in solved}
    others, names = [], []
    for name in PLL_ALGS:
        for post in aufs:
            setup = setup_for("PLL", name, post) or ""
            for pre in aufs:
                s = held_state(f"{pre} {setup}".strip())
                if s.tobytes() not in seen:
                    seen.add(s.tobytes())
                    others.append(s)
                    names.append(name)
    return solved, np.array(others), tuple(names)


def targets(kind: str, case: str, setup: str) -> Targets:
    """OLL done: the top all yellow, the first two layers intact (any PLL state). PLL done: solved up to a U turn;
    another PLL case is named."""
    solved, ll, names = _ll_states()
    s = held_state(setup)
    if kind.upper() == "OLL":
        return Targets("OLL", case, s, np.concatenate([solved, ll]), np.zeros((0, 54), np.uint8), [])
    return Targets("PLL", case, s, solved, ll, list(names))


def _seen(faces) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Per face with confident stickers: (centre, the cells read (centre aside), their log-probabilities, the
    rotations' log-probabilities)."""
    out = []
    for f in faces:
        cells = [i for i in range(9) if i != 4 and f.stickers[i] is not None]
        if not cells:
            continue
        p = np.array([np.maximum(np.asarray(f.stickers[i], np.float64), 1e-6) for i in cells])
        p = p / p.sum(axis=1, keepdims=True)
        rot = getattr(f, "rotation", None)
        # the reader tells the rotation (several faces read together, in the cube's order): held to it, a state is not
        # fitted by turning a face; told nothing: the likeliest rotation for each state
        turns = np.zeros(4) if rot is None else np.where(np.arange(4) == int(np.argmax(rot)), 0.0, -1e9)
        out.append((int(f.center), np.array(cells), np.log(p), turns))
    return out


def mismatches(faces, states: np.ndarray) -> tuple[np.ndarray, int]:
    """Per state, the confident stickers read against it (each face in its likeliest rotation for that state), and
    how many confident stickers there are."""
    states = np.atleast_2d(states)
    mis = np.zeros(len(states), np.int64)
    n = 0
    for centre, cells, logs, turns in _seen(faces):
        conf = np.exp(logs.max(axis=1)) >= CONFIDENT
        if not conf.any():
            continue
        n += int(conf.sum())
        read = logs.argmax(axis=1)
        idx = centre * 9 + ROT[:, cells]  # (4, cells)
        expected = states[:, idx]  # (N, 4, cells)
        fit = logs[np.arange(len(cells)), expected].sum(axis=-1) + turns  # (N, 4)
        best = fit.argmax(axis=1)
        exp_best = expected[np.arange(len(states)), best]  # (N, cells)
        mis += ((exp_best != read) & conf).sum(axis=1)
    return mis, n


def signature(faces) -> dict[tuple[int, int], int]:
    """The confident stickers' colours, by (centre, cell): to tell whether the cube changed."""
    out = {}
    for centre, cells, logs, _ in _seen(faces):
        for c, lg in zip(cells, logs, strict=True):
            if np.exp(lg.max()) >= CONFIDENT:
                out[(centre, int(c))] = int(lg.argmax())
    return out


def alike(a: dict, b: dict, share: float = 0.85) -> bool:
    common = a.keys() & b.keys()
    return len(common) >= 4 and sum(a[k] == b[k] for k in common) >= share * len(common)


@dataclass
class Look:
    """One frame, as the watch saw it."""

    t: float
    label: str  # setup, setup? (fits but could be done), done, done? (could be another case), other, changed,
    # turning, unclear (no cube, or too few stickers)
    n: int = 0
    m_setup: int = 0
    m_done: int = 0
    other: str | None = None
    sig: dict = field(default_factory=dict)


def classify(t: float, faces, turning: bool, tg: Targets) -> Look:
    if turning:
        return Look(t, "turning")
    if not faces:
        return Look(t, "unclear")
    m_s, n = mismatches(faces, tg.setup)
    if n < MIN_SEEN:
        return Look(t, "unclear", n)
    m_s = int(m_s[0])
    m_d = int(mismatches(faces, tg.done)[0].min())
    m_o, other = 10**6, None
    if len(tg.other):
        mo = mismatches(faces, tg.other)[0]
        m_o, other = int(mo.min()), tg.other_names[int(mo.argmin())]
    look = Look(t, "changed", n, m_s, m_d, None, signature(faces))
    if m_s <= TOLERANCE and m_d >= m_s + MARGIN:
        look.label = "setup"
    elif m_d <= TOLERANCE and m_s >= m_d + MARGIN and m_o >= m_d + 1:
        look.label = "done"
    elif m_o <= TOLERANCE and m_o + MARGIN <= min(m_s, m_d):
        look.label, look.other = "other", other
    elif m_s <= TOLERANCE and m_s <= m_d:
        look.label = "setup?"
    elif m_d <= TOLERANCE:
        look.label = "done?"
    return look


CHANGED = {"changed", "done", "done?", "other"}  # the set-up no longer fits (at least MARGIN stickers against it)


class Tracker:
    """waiting (for the set-up) → ready (T0: the case is on the cube) → executing (T1: first turn) → done (T2) or
    miss. Times in seconds on the frames' clock."""

    def __init__(self, tg: Targets, still_s: float = STILL_S, timeout_s: float = TIMEOUT_S):
        self.tg = tg
        self.still_s = still_s
        self.timeout_s = timeout_s
        self.state = "waiting"
        self.t0: float | None = None
        self.t1: float | None = None
        self.t2: float | None = None
        self.reason = ""
        self.last: Look | None = None
        self.recent: deque[Look] = deque(maxlen=max(AGREE, DONE_AGREE))  # the last readable frames
        self.left_start = False  # the cube was seen away from done (the set-up under way)
        self.first_off: float | None = None
        self.anchor: Look | None = None
        self.still_since: float | None = None
        self.done_run: list[float] = []  # the readable frames in a row read done or done?
        self.sure = True  # done told apart from every other case (False: done? held a few frames)

    def _run(self, labels: set[str], n: int = 0) -> bool:
        n = n or AGREE
        last = list(self.recent)[-n:]
        return len(last) == n and all(lk.label in labels for lk in last)

    def _first(self, n: int = 0) -> float:
        """When the run of the last `n` (AGREE) readable frames began."""
        return list(self.recent)[-(n or AGREE)].t

    def feed(self, t: float, faces, turning: bool = False) -> str:
        """One frame's faces (None or []: no cube) and whether the reader saw a layer mid-turn; the state after it."""
        if self.state in ("done", "miss"):
            return self.state
        look = classify(t, faces, turning, self.tg)
        self.last = look
        if look.label != "unclear":
            self.recent.append(look)
        getattr(self, "_" + self.state)(t, look)
        return self.state

    def _waiting(self, t: float, look: Look) -> None:
        if self._run(CHANGED | {"setup", "setup?"}) and all(lk.m_done >= MARGIN for lk in list(self.recent)[-AGREE:]):
            self.left_start = True
        if self._run({"setup"}) or (self.left_start and self._run({"setup", "setup?"})):
            self.state, self.t0 = "ready", self._first()
            self.first_off = None

    def _ready(self, t: float, look: Look) -> None:
        if look.label in ("setup", "setup?"):
            self.first_off = None
        elif look.label in CHANGED | {"turning"} and self.first_off is None:
            self.first_off = t
        if self._run(CHANGED):
            self.state = "executing"
            self.t1 = self.first_off if self.first_off is not None else self._first()
            self.anchor, self.still_since = None, None

    def _executing(self, t: float, look: Look) -> None:
        if look.label == "done" or (look.label == "done?" and look.m_done == 0):
            self.done_run.append(t)
        elif look.label != "unclear":
            self.done_run = []
        sure = self._run({"done"}, DONE_AGREE)
        if sure or len(self.done_run) >= UNSURE_DONE:
            self.sure = sure
            self.state, self.t2 = "done", self.done_run[0] if self.done_run else self._first(DONE_AGREE)
            return
        if self._run({"setup"}):  # turned back to the set-up: the clock waits for the next first turn
            self.state, self.t1, self.first_off, self.done_run = "ready", None, None, []
            return
        if look.label not in ("unclear", "turning"):
            if self.anchor is None or not alike(self.anchor.sig, look.sig):
                self.anchor, self.still_since = look, t
            elif t - self.still_since >= self.still_s and look.m_done >= 1 and look.label not in ("done", "done?"):
                self.state, self.t2 = "miss", self.still_since
                if look.label == "other":
                    self.reason = f"ended as {look.other}" if look.other != self.tg.case else f"still {look.other}"
                else:
                    self.reason = (
                        "the top is not all yellow" if self.tg.kind == "OLL" else "the top layer is not solved"
                    )
                return
        if self.t1 is not None and t - self.t1 > self.timeout_s:
            self.state, self.t2, self.reason = "miss", t, "not done in time"

    def times_ms(self) -> tuple[float | None, float | None]:
        """(recognition, execution) once known."""
        rec = None if self.t0 is None or self.t1 is None else (self.t1 - self.t0) * 1000
        exe = None if self.t1 is None or self.t2 is None else (self.t2 - self.t1) * 1000
        return rec, exe


def read_cube(image: np.ndarray, detector, reader, follower=None) -> tuple[list | None, bool]:
    """One BGR frame read: (the faces read, None when no cube is found; whether a layer is mid-turn). `follower`: a
    CubeFollower kept from frame to frame (the box kept a few frames when the detector misses the cube)."""
    import cv2

    from dualcam.vision.follow import CubeFollower, FrameRef
    from dualcam.vision.geometry import square_crop
    from dualcam.vision.readings import TURNING, readings_from_output

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    box = (follower or CubeFollower(detector)).crop_batch([FrameRef(w, h, rgb)])[0]
    if box is None:
        return None, False
    out = reader.read([square_crop(rgb, box, reader.size)])[0]
    if out.turning > TURNING:
        return [], True
    return readings_from_output(out, reader.ordered, still=True), False
