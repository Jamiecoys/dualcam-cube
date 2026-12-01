"""Where the cube is, frame after frame, in a recorded video. Ported from cubevision
`crates/cube-infer/src/follow.rs` (Apache-2.0, see NOTICE): the detector's box, a second and closer look at a small
cube, the box smoothed and kept a few frames when the cube is lost, and the square the reader reads.

Only the video path (the detector looks at every frame, in batches) is ported; the live path comes with live mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from dualcam.vision.geometry import BoxF, reader_crop

# Below this share of the frame's longer side, a cube is looked at a second time, closer
SMALL_CUBE = 0.25
# The closer look: a square of the box's longer side times this, around the box
ZOOM = 4.0


@dataclass(frozen=True)
class Detection:
    boxed: BoxF  # frame pixels
    score: float


@dataclass(frozen=True)
class FrameRef:
    """A frame as the follower sees it: its size, and whatever the detector needs to look at it."""

    width: int
    height: int
    image: Any


@dataclass(frozen=True)
class Look:
    frame: FrameRef
    region: BoxF | None


class Detector(Protocol):
    crop_margin: float

    def look(self, looks: list[Look]) -> list[Detection | None]: ...


def is_small(frame: FrameRef, boxed: BoxF) -> bool:
    return max(boxed.w, boxed.h) < SMALL_CUBE * max(frame.width, frame.height)


def zoom_region(near: BoxF) -> BoxF:
    side = max(near.w, near.h) * ZOOM
    return BoxF(near.x + near.w / 2.0 - side / 2.0, near.y + near.h / 2.0 - side / 2.0, side, side)


def _iou(a: BoxF, b: BoxF) -> float:
    ix = max(min(a.x + a.w, b.x + b.w) - max(a.x, b.x), 0.0)
    iy = max(min(a.y + a.h, b.y + b.h) - max(a.y, b.y), 0.0)
    union = a.w * a.h + b.w * b.h - ix * iy
    return (ix * iy) / (1.0 if union == 0 else union)


class BoxTracker:
    """The box followed from frame to frame: smoothed, kept `keep` frames when the cube is lost."""

    def __init__(self, keep: int = 8, follow: float = 0.6):
        self.keep = keep
        self.follow = follow
        self.boxed: BoxF | None = None
        self.missed = 0

    def update(self, found: BoxF | None) -> BoxF | None:
        if found is None or not found.is_real():
            if self.boxed is not None:
                self.missed += 1
                if self.missed <= self.keep:
                    return self.boxed
            self.boxed = None
            return None
        self.missed = 0
        last = self.boxed
        if last is not None and _iou(last, found) >= 0.3:

            def ease(a: float, b: float) -> float:
                return a + (b - a) * self.follow

            self.boxed = BoxF(
                ease(last.x, found.x), ease(last.y, found.y), ease(last.w, found.w), ease(last.h, found.h)
            )
        else:  # a jump (another place, a new cube): follow it at once
            self.boxed = found
        return self.boxed

    def current(self) -> BoxF | None:
        return self.boxed

    def reset(self) -> None:
        self.boxed = None
        self.missed = 0


class CubeFollower:
    """The reader's square in each frame of a video, the detector looking at every frame."""

    def __init__(self, detector: Detector, track_hint: bool = False, detect_every: int = 1):
        self.detector = detector
        self.track_hint = track_hint
        self.detect_every = max(1, detect_every)
        self.boxes = BoxTracker()

    def _square(self, boxed: BoxF | None) -> BoxF | None:
        return None if boxed is None else reader_crop(boxed, self.detector.crop_margin)

    def _detect_frames(self, frames: list[FrameRef]) -> list[Detection | None]:
        hint0 = self.boxes.current() if self.track_hint else None
        if hint0 is not None and is_small(frames[0], hint0):
            region = zoom_region(hint0)
            zoomed = self.detector.look([Look(f, region) for f in frames])
            missed = [i for i, d in enumerate(zoomed) if d is None]
            if missed:
                fallback = self.detector.look([Look(frames[i], None) for i in missed])
                for i, d in zip(missed, fallback, strict=True):
                    zoomed[i] = d
            return zoomed
        found = self.detector.look([Look(f, None) for f in frames])
        ahead = [
            Look(f, zoom_region(d.boxed)) for f, d in zip(frames, found, strict=True) if d and is_small(f, d.boxed)
        ]
        closer = iter(self.detector.look(ahead) if ahead else [])
        out: list[Detection | None] = []
        for frame, first in zip(frames, found, strict=True):
            if first is not None and is_small(frame, first.boxed):
                out.append(next(closer) or first)
            elif first is not None:
                out.append(first)
            else:
                hint = self.boxes.current()
                if hint is not None and is_small(frame, hint):
                    out.append(self.detector.look([Look(frame, zoom_region(hint))])[0])
                else:
                    out.append(None)
        return out

    def crop_batch(self, frames: list[FrameRef]) -> list[BoxF | None]:
        """Every frame looked at in one run, then the small cubes again, closer, in a second run. Where the cube was
        lost, the closer look goes where the box followed so far is (one look each, in order)."""
        if not frames:
            return []
        if self.detect_every > 1 and len(frames) > 1:
            keys = list(range(0, len(frames), self.detect_every))
            dets = self._detect_frames([frames[i] for i in keys])
            key_boxes = [self.boxes.update(None if d is None else d.boxed) for d in dets]
            out: list[BoxF | None] = [None] * len(frames)
            for idx, (ki, kb) in enumerate(zip(keys, key_boxes, strict=True)):
                out[ki] = self._square(kb)
                nxt_i = keys[idx + 1] if idx + 1 < len(keys) else len(frames)
                nxt_b = key_boxes[idx + 1] if idx + 1 < len(keys) else kb
                span = nxt_i - ki
                for j in range(ki + 1, nxt_i):
                    if kb is not None and nxt_b is not None and idx + 1 < len(keys):
                        t = (j - ki) / span
                        interp = BoxF(
                            kb.x + (nxt_b.x - kb.x) * t,
                            kb.y + (nxt_b.y - kb.y) * t,
                            kb.w + (nxt_b.w - kb.w) * t,
                            kb.h + (nxt_b.h - kb.h) * t,
                        )
                        out[j] = self._square(interp)
                    else:
                        out[j] = self._square(kb)
            return out
        if self.track_hint and self.boxes.current() is not None and is_small(frames[0], self.boxes.current()):
            dets = self._detect_frames(frames)
            return [self._square(self.boxes.update(None if d is None else d.boxed)) for d in dets]
        found = self.detector.look([Look(f, None) for f in frames])
        ahead = [
            Look(f, zoom_region(d.boxed)) for f, d in zip(frames, found, strict=True) if d and is_small(f, d.boxed)
        ]
        closer = iter(self.detector.look(ahead) if ahead else [])
        out = []
        for frame, first in zip(frames, found, strict=True):
            if first is not None and is_small(frame, first.boxed):
                detection = next(closer) or first
            elif first is not None:
                detection = first
            else:
                hint = self.boxes.current()
                if hint is not None and is_small(frame, hint):
                    detection = self.detector.look([Look(frame, zoom_region(hint))])[0]
                else:
                    detection = None
            boxed = self.boxes.update(None if detection is None else detection.boxed)
            out.append(self._square(boxed))
        return out
