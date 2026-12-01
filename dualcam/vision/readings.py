"""From the reader's outputs to readings the decoder takes, and how much the crop moved. Ported from cubevision
`crates/cube-infer/src/output.rs`, `crates/cube-decode/src/motion.rs` and `pipeline.rs` (Apache-2.0, see NOTICE).

Faces are named by their centre's colour: 0..5 = U R F D L B = white red green yellow orange blue.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

HIDDEN = 6
CLASSES = 7
CELLS = 9
# A face below this probability of being readable is left out
PRESENT = 0.5
# Nor a face whose stickers are read, on average, below this probability
MIN_CONFIDENCE = 0.6
# A frame above this probability of a layer mid-turn is not read (unless the crop is still)
TURNING = 0.5
# Floor on a colour's probability: one confident mistake must never rule the true state out
FLOOR = 0.02
# How often an ordered reader's stickers come in the cube's order when several faces are read together
IN_ORDER = 0.97
# A crop that changed more than this since the frame before moved (pipeline.rs MOTION)
MOTION = 0.02
# Nor did one the reader thinks this likely mid-turn (pipeline.rs STILL_TURNING)
STILL_TURNING = 0.15

COLOURS = "WRGYOB"
FACES = "URFDLB"


@dataclass
class ReaderOutput:
    present: np.ndarray  # (6,) float32
    stickers: np.ndarray  # (6, 9, 7) float32
    turning: float
    orientation: np.ndarray | None = None  # (3, 3) float32

    def to_json(self, digits: int = 5) -> dict:
        r = lambda a: np.round(np.asarray(a, np.float64), digits).tolist()  # noqa: E731
        return {
            "present": r(self.present),
            "stickers": r(self.stickers),
            "turning": round(float(self.turning), digits),
            "orientation": None if self.orientation is None else r(self.orientation),
        }

    @staticmethod
    def from_json(d: dict) -> ReaderOutput:
        o = d.get("orientation")
        return ReaderOutput(
            present=np.array(d["present"], np.float32),
            stickers=np.array(d["stickers"], np.float32).reshape(6, 9, 7),
            turning=float(d["turning"]),
            orientation=None if o is None else np.array(o, np.float32).reshape(3, 3),
        )


@dataclass
class FaceReading:
    center: int
    # Per cell, the probability of each of the 6 colours (float32), None: hidden
    stickers: list[np.ndarray | None]
    # Probability that the stickers come turned by each of the 4 rotations, when the reader tells
    rotation: np.ndarray | None = None

    def to_json(self, digits: int = 4) -> dict:
        return {
            "center": self.center,
            "stickers": [None if p is None else np.round(p.astype(np.float64), digits).tolist() for p in self.stickers],
            "rotation": None if self.rotation is None else np.round(self.rotation.astype(np.float64), digits).tolist(),
        }

    def letters(self) -> str:
        """The likeliest colour of each cell, '.' for hidden: for people and debug pictures."""
        return "".join("." if p is None else COLOURS[int(np.argmax(p))] for p in self.stickers)


def _clean(p: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(p)) and np.all(p >= 0))


def confidence(stickers: list[np.ndarray | None]) -> float:
    """Mean, over the stickers seen (centre aside), of their likeliest colour's probability."""
    seen = [float(np.max(p)) for i, p in enumerate(stickers) if p is not None and i != 4]
    return sum(seen) / len(seen) if seen else 0.0


def readings_from_output(out: ReaderOutput, ordered: bool, still: bool) -> list[FaceReading]:
    """Model outputs → the faces read. `still`: the crop did not move since the frame before, so the reader's
    "turning" is not heeded."""
    stickers = np.asarray(out.stickers, np.float32).reshape(-1)
    if (out.turning > TURNING and not still) or stickers.size < 6 * CELLS * CLASSES:
        return []
    faces = []
    for face in range(6):
        pres = np.float32(out.present[face])
        if not math.isfinite(pres) or pres < PRESENT:
            continue
        cells: list[np.ndarray | None] = []
        for cell in range(CELLS):
            base = (face * CELLS + cell) * CLASSES
            hidden = float(stickers[base + HIDDEN])
            if hidden > 0.5:
                cells.append(None)
                continue
            seen = 1.0 if 1.0 - hidden == 0.0 else 1.0 - hidden
            p = (FLOOR + (1.0 - 6.0 * FLOOR) * (stickers[base : base + 6].astype(np.float64) / seen)).astype(np.float32)
            cells.append(p if _clean(p) else None)
        if confidence(cells) < MIN_CONFIDENCE:
            continue
        faces.append(FaceReading(face, cells))
    if ordered and len(faces) > 1:
        turned = np.float32((1.0 - IN_ORDER) / 3.0)
        for f in faces:
            f.rotation = np.array([IN_ORDER, turned, turned, turned], np.float32)
    return faces


SIDE = 24
PER_MS = 1000.0 / 30.0


def thumbnail(crop: np.ndarray) -> np.ndarray:
    """The crop (RGB) as a grey SIDE × SIDE thumbnail, every second pixel both ways, the mean of each cell."""
    h, w = crop.shape[:2]
    ys, xs = np.arange(0, h, 2), np.arange(0, w, 2)
    sub = crop[::2, ::2, :3].astype(np.float64)
    grey = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
    rows = np.minimum(SIDE - 1, ys * SIDE // h)
    cols = np.minimum(SIDE - 1, xs * SIDE // w)
    cell = (rows[:, None] * SIDE + cols[None, :]).ravel()
    sums = np.bincount(cell, weights=grey.ravel(), minlength=SIDE * SIDE)
    counts = np.bincount(cell, minlength=SIDE * SIDE)
    return (sums / (np.maximum(counts, 1) * 255.0)).astype(np.float32)


@dataclass
class MotionMeter:
    """The change from one crop to the next: mean |Δ| of their thumbnails (0..1) per 1/30 s; None without both."""

    _last: tuple[np.ndarray, float] | None = field(default=None)

    def measure(self, crop: np.ndarray | None, t_ms: float) -> float | None:
        if crop is None:
            self._last = None
            return None
        thumb = thumbnail(crop)
        last, self._last = self._last, (thumb, t_ms)
        if last is None:
            return None
        diff = float(np.abs(thumb.astype(np.float64) - last[0].astype(np.float64)).mean())
        return diff * (PER_MS / max(t_ms - last[1], 1.0))
