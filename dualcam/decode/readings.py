"""Readings for the decoder: frames that read alike merged into one reading, per camera, and each reading prepared to
score many cube states at once. Ported from cubevision `pipeline.rs::merge_readings`, `decode/prepare.rs`
(Apache-2.0, see NOTICE), vectorized with numpy, and extended to two cameras: each camera's frames merge on their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dualcam.vision.readings import MOTION, STILL_TURNING

# A face read in rotation r: cell i of the reading is sticker ROT[r][i] of the face
ROT = np.array(
    [[0, 1, 2, 3, 4, 5, 6, 7, 8], [6, 3, 0, 7, 4, 1, 8, 5, 2], [8, 7, 6, 5, 4, 3, 2, 1, 0], [2, 5, 8, 1, 4, 7, 0, 3, 6]]
)


@dataclass
class Face:
    center: int
    stickers: list[np.ndarray | None]  # per cell, 6 colour probabilities; None: hidden
    rotation: np.ndarray | None = None  # probability of each of the 4 rotations


@dataclass
class Reading:
    cam: int
    start: float  # first and last frame (ms) showing this
    end: float
    faces: list[Face]
    # Anything moved since this camera's reading before began (False: no turn between them; None: not known)
    moved: bool | None
    frames: int = 1
    orientations: list[np.ndarray] = field(default_factory=list)


def _face(d: dict) -> Face:
    st = [None if p is None else np.asarray(p, np.float32) for p in d["stickers"]]
    r = d.get("rotation")
    return Face(d["center"], st, None if r is None else np.asarray(r, np.float32))


def _signature(faces: list[Face]) -> tuple:
    return tuple((f.center, tuple(-1 if p is None else int(np.argmax(p)) for p in f.stickers)) for f in faces)


def merge_camera(records: list[dict]) -> list[Reading]:
    """One camera's frame records (time order) → readings: consecutive frames that read alike merged, probabilities
    averaged; `moved` from the motion between them."""
    readings: list[Reading] = []
    sums: list[list[list[np.ndarray | None]]] = []
    last_sig = None
    moving = False
    for r in records:
        if r["crop"] is None:
            still = None
        elif r["motion"] is None:
            still = False  # the cube just found again: unknown, counts as moving
        else:
            turning = r["out"]["turning"] if r.get("out") else 0.0
            still = r["motion"] <= MOTION and turning <= STILL_TURNING
        faces = sorted((_face(f) for f in r["faces"]), key=lambda f: f.center)
        if not faces:
            moving = True
            continue
        sig = _signature(faces)
        orientation = None
        if r.get("out") and r["out"].get("orientation") is not None:
            orientation = np.asarray(r["out"]["orientation"], np.float64).reshape(3, 3)
        if sig == last_sig:
            cur = readings[-1]
            cur.end = r["t"]
            cur.frames += 1
            for i, f in enumerate(faces):
                for k, p in enumerate(f.stickers):
                    if p is not None:
                        sums[-1][i][k] = sums[-1][i][k] + p
            if still is False:
                moving = True
        else:
            moved = None if not readings or still is None else (moving or not still)
            readings.append(Reading(r["cam"], r["t"], r["t"], faces, moved))
            sums.append([[None if p is None else p.astype(np.float64) for p in f.stickers] for f in faces])
            moving = still is False and r["motion"] is not None
            last_sig = sig
        if orientation is not None:
            readings[-1].orientations.append(orientation)
    for reading, s in zip(readings, sums, strict=True):
        for f, cells in zip(reading.faces, s, strict=True):
            f.stickers = [None if c is None else (c / reading.frames).astype(np.float32) for c in cells]
    return readings


def merge_session(records: list[dict], cams: set[int] | None = None) -> list[Reading]:
    """Every camera's readings (or only `cams`'), merged per camera, then interleaved by start time."""
    by_cam: dict[int, list[dict]] = {}
    for r in records:
        if cams is None or r["cam"] in cams:
            by_cam.setdefault(r["cam"], []).append(r)
    out: list[Reading] = []
    for c in sorted(by_cam):
        out += merge_camera(sorted(by_cam[c], key=lambda r: r["t"]))
    out.sort(key=lambda r: (r.start, r.cam))
    return out


@dataclass
class Prepared:
    """A reading ready to score states: per face, the log-probabilities of each seen cell's colours, the sticker each
    cell is in each of the 4 rotations, the rotations' log-probabilities, and a misreading's score."""

    start: float
    end: float
    logs: list[np.ndarray]  # per face (cells, 6)
    stickers: list[np.ndarray]  # per face (4, cells): sticker index in the state
    turns: list[np.ndarray]  # per face (4,)
    garbage: list[float]
    best: list[float]  # per face, the best its cells could score

    def bound(self, keep: float) -> float:
        return float(sum(np.logaddexp(b + keep, g) for b, g in zip(self.best, self.garbage, strict=True)))

    def score(self, states: np.ndarray, keep: float) -> np.ndarray:
        """Log-likelihood of the reading for each state (rows of 54 colours): per face the best of its 4 rotations,
        or a misreading."""
        total = np.zeros(len(states))
        for logs, st, turns, garbage in zip(self.logs, self.stickers, self.turns, self.garbage, strict=True):
            colours = states[:, st]  # (n, 4, cells)
            cells = np.arange(st.shape[1])
            sums = logs[cells, colours].sum(axis=-1) + turns  # (n, 4)
            total += np.logaddexp(sums.max(axis=1) + keep, garbage)
        return total


def prepare(reading: Reading, misread: float) -> Prepared | None:
    logs, stickers, turns, garbage, best = [], [], [], [], []
    for f in reading.faces:
        seen = [i for i in range(9) if i != 4 and f.stickers[i] is not None]
        if not seen:
            continue
        p = np.array([np.maximum(f.stickers[i].astype(np.float64), 1e-6) for i in seen])
        lg = np.log(p / p.sum(axis=1, keepdims=True))
        t = np.zeros(4) if f.rotation is None else np.log(np.maximum(f.rotation.astype(np.float64), 1e-6))
        logs.append(lg)
        stickers.append(f.center * 9 + ROT[:, seen])
        turns.append(t)
        garbage.append(float(np.log(misread) + len(seen) * np.log(1 / 6)))
        best.append(float(t.max() + lg.max(axis=1).sum()))
    if not logs:
        return None
    return Prepared(reading.start, reading.end, logs, stickers, turns, garbage, best)


def alike(a: Reading, b: Reading, share: float) -> bool:
    """Two readings agree on at least `share` of the stickers both show (by likeliest colour, centres aside), over at
    least 4 of them."""
    fa = {f.center: f for f in a.faces}
    same = total = 0
    for f in b.faces:
        g = fa.get(f.center)
        if g is None:
            continue
        for i, (p, q) in enumerate(zip(f.stickers, g.stickers, strict=True)):
            if p is None or q is None or i == 4:
                continue
            total += 1
            same += int(np.argmax(p)) == int(np.argmax(q))
    return total >= 4 and same >= share * total
