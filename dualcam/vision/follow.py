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

    def __init__(self, detector: Detector):
        self.detector = detector
        self.boxes = BoxTracker()

    def _square(self, boxed: BoxF | None) -> BoxF | None:
        return None if boxed is None else reader_crop(boxed, self.detector.crop_margin)

    def crop_batch(self, frames: list[FrameRef]) -> list[BoxF | None]:
        """Every frame looked at in one run, then the small cubes again, closer, in a second run. Where the cube was
        lost, the closer look goes where the box followed so far is (one look each, in order)."""
        found = self.detector.look([Look(f, None) for f in frames]) if frames else []
        ahead = [
            Look(f, zoom_region(d.boxed)) for f, d in zip(frames, found, strict=True) if d and is_small(f, d.boxed)
        ]
        closer = iter(self.detector.look(ahead) if ahead else [])
        out: list[BoxF | None] = []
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
