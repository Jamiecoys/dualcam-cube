"""Frames into the models' squares. Ported from cubevision `crates/cube-infer/src/geometry.rs` (Apache-2.0, see
NOTICE), checked bit for bit against its fixtures (tests/fixtures/cubevision/geometry.json).

Frames here are RGB uint8 arrays, H × W × 3 (cubevision's are RGBA; the alpha is never read).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# A box so much larger than the frame that averaging it is all edge: read as black
FAR_TOO_LARGE = 64.0


@dataclass(frozen=True)
class BoxF:
    """A box in frame pixels (it may pass the frame's edges)."""

    x: float
    y: float
    w: float
    h: float

    def is_real(self) -> bool:
        return all(math.isfinite(v) for v in (self.x, self.y, self.w, self.h)) and self.w > 0 and self.h > 0

    def as_list(self) -> list[float]:
        return [self.x, self.y, self.w, self.h]


@dataclass(frozen=True)
class Letterbox:
    """Where a frame, or a region of it, sits in the detector's square."""

    scale: float
    ox: int
    oy: int
    rx: float  # the region's corner in the frame
    ry: float


def js_round(v):
    """JavaScript's Math.round: halves go up."""
    return np.floor(np.asarray(v, dtype=np.float64) + 0.5)


def _jsr(v: float) -> float:
    return math.floor(v + 0.5)


def _integral(frame: np.ndarray) -> np.ndarray:
    """Summed-area table, (H+1) × (W+1) × 3: OpenCV's (exact integer sums, much faster), else numpy's."""
    rgb = np.ascontiguousarray(frame[..., :3])
    try:
        import cv2

        if rgb.dtype == np.uint8 and rgb.shape[0] * rgb.shape[1] * 255 < 2**31:
            return cv2.integral(rgb, sdepth=cv2.CV_32S)
    except ImportError:
        pass
    s = np.zeros((frame.shape[0] + 1, frame.shape[1] + 1, 3), np.int64)
    s[1:, 1:] = rgb.astype(np.int64).cumsum(0).cumsum(1)
    return s


def letterbox(frame: np.ndarray, size: int, pad: float, region: BoxF | None = None) -> tuple[np.ndarray, Letterbox]:
    """The frame (or a region of it, which may pass its edges) fitted into a `size` square, pixels averaged, the bands
    and what lies past the frame filled with `pad`: (3, size, size) float32 planes R, G, B in 0..1."""
    height, width = frame.shape[:2]
    region = region or BoxF(0.0, 0.0, float(width), float(height))
    out = np.full((3, size, size), pad, np.float32)
    longer = max(region.w, region.h)
    scale = size / longer if longer != 0 else math.inf
    lb = Letterbox(scale, 0, 0, region.x, region.y)
    span_f = max(_jsr(1.0 / scale), 1.0) if math.isfinite(scale) and scale != 0 else math.inf
    if not region.is_real() or not math.isfinite(scale) or span_f > width or span_f > height:
        return out, lb
    span = int(span_f)
    w = int(max(_jsr(region.w * scale), 1.0))
    h = int(max(_jsr(region.h * scale), 1.0))
    ox, oy = (size - w) // 2, (size - h) // 2
    half = span / 2.0
    n = float(span * span * 255)

    xs = np.arange(w, dtype=np.float64)
    left = js_round(region.x + (xs + 0.5) / scale - half)
    col_ok = (left + span > 0) & (left < width)
    sx = np.minimum(width - span, np.maximum(left, 0)).astype(np.int64)
    ys = np.arange(h, dtype=np.float64)
    top = js_round(region.y + (ys + 0.5) / scale - half)
    row_ok = (top + span > 0) & (top < height)
    sy = np.minimum(height - span, np.maximum(top, 0)).astype(np.int64)

    yi, xi = np.nonzero(row_ok)[0], np.nonzero(col_ok)[0]
    if yi.size and xi.size:
        s = _integral(frame)
        y0, x0 = sy[yi][:, None], sx[xi][None, :]
        block = s[y0 + span, x0 + span].astype(np.int64) - s[y0, x0 + span] - s[y0 + span, x0] + s[y0, x0]
        vals = (block.astype(np.float64) / n).astype(np.float32)
        out[:, (oy + yi)[:, None], (ox + xi)[None, :]] = np.moveaxis(vals, 2, 0)
    return out, Letterbox(scale, ox, oy, region.x, region.y)


def unletterbox(boxed, size: int, lb: Letterbox) -> BoxF:
    """A box of the square (shares, x0 y0 x1 y1, float32) back in frame pixels."""
    b = [float(np.float32(v)) for v in boxed]

    def fx(v: float) -> float:
        return (v * size - lb.ox) / lb.scale + lb.rx

    def fy(v: float) -> float:
        return (v * size - lb.oy) / lb.scale + lb.ry

    return BoxF(fx(b[0]), fy(b[1]), fx(b[2]) - fx(b[0]), fy(b[3]) - fy(b[1]))


def reader_crop(boxed: BoxF, margin: float) -> BoxF:
    """The reader's crop: a square of the box's longer side times `margin` around its centre."""
    side = max(boxed.w, boxed.h) * margin
    return BoxF(boxed.x + boxed.w / 2.0 - side / 2.0, boxed.y + boxed.h / 2.0 - side / 2.0, side, side)


def square_crop(frame: np.ndarray, boxed: BoxF, size: int) -> np.ndarray:
    """The square around the box resampled to size × size RGB uint8, as the reader was trained: an area average when
    shrinking, a box cut by the frame's edge completed by repeating the edge pixels. A box that is not finite, or more
    than 64 times the frame, gives a black square."""
    height, width = frame.shape[:2]
    out = np.zeros((size, size, 3), np.uint8)
    side = max(boxed.w, boxed.h)
    finite = all(math.isfinite(v) for v in (boxed.x, boxed.y, boxed.w, boxed.h))
    if not finite or abs(side) > FAR_TOO_LARGE * max(width, height):
        return out
    left = boxed.x + boxed.w / 2.0 - side / 2.0
    top = boxed.y + boxed.h / 2.0 - side / 2.0
    scale = side / size
    span = int(max(_jsr(scale), 1.0))
    half = span / 2.0
    n = float(span * span)
    pos = (np.arange(size, dtype=np.float64) + 0.5) * scale - half
    offs = np.arange(span, dtype=np.float64)
    cols = np.clip(js_round(left + pos[:, None] + offs[None, :]), 0, width - 1).astype(np.int64)  # (size, span)
    rows = np.clip(js_round(top + pos[:, None] + offs[None, :]), 0, height - 1).astype(np.int64)
    # Only the block of rows and columns sampled is widened to int64 (the same sums, 3x faster than the whole frame)
    r0, c0 = int(rows.min()), int(cols.min())
    img = frame[r0 : int(rows.max()) + 1, c0 : int(cols.max()) + 1, :3].astype(np.int64)
    by_rows = img[rows - r0].sum(axis=1)  # (size, block W, 3)
    sums = by_rows[:, cols - c0].sum(axis=2)  # (size, size, 3)
    # As a Uint8ClampedArray takes a number: to the nearest, halves to the even one
    out[:] = np.rint(sums.astype(np.float64) / n).astype(np.uint8)
    return out


def tensor(rgb: np.ndarray) -> np.ndarray:
    """An RGB uint8 image (H × W × 3) as three float32 planes in 0..1, the models' input."""
    return np.ascontiguousarray(np.moveaxis(rgb[..., :3].astype(np.float64) / 255.0, 2, 0).astype(np.float32))
