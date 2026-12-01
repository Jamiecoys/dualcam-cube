"""Are the cameras set up well? For each camera's latest frame: is the cube found, big enough, inside the picture,
lit well enough, and which faces can be read; together: which faces at least one camera reads. Plain advice for each
problem, so the cuber can fix it before solving."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from dualcam.vision.follow import CubeFollower, FrameRef
from dualcam.vision.geometry import square_crop
from dualcam.vision.readings import FACES, readings_from_output

COLOUR_NAMES = ["white", "red", "green", "yellow", "orange", "blue"]
# The cube's box (longer side) as a share of the frame's shorter side
TOO_SMALL = 0.12
TOO_BIG = 0.75
# A box this close (share of the frame) to an edge may be cut off by a hand movement
EDGE = 0.03
DARK = 60  # mean grey (0–255) of the cube's crop
MIN_FPS = 24.0


@dataclass
class CameraCheck:
    cam: int
    name: str
    ok: bool
    found: bool = False
    size: float | None = None  # box's longer side / frame's shorter side
    brightness: float | None = None
    fps: float | None = None
    faces: list[str] = field(default_factory=list)  # colours of the faces it can read now
    advice: list[str] = field(default_factory=list)


def check_camera(cam: int, name: str, image: np.ndarray | None, fps: float | None, detector, reader) -> CameraCheck:
    c = CameraCheck(cam, name, ok=False, fps=fps)
    if image is None:
        c.advice.append("no picture from this camera")
        return c
    if fps is not None and fps < MIN_FPS:
        c.advice.append(f"only {fps:.0f} frames a second: close other apps using the camera, or move closer to Wi-Fi")
    import cv2

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    follower = CubeFollower(detector)
    crop_box = follower.crop_batch([FrameRef(w, h, rgb)])[0]
    raw = follower.boxes.current()
    if crop_box is None or raw is None:
        c.advice.append("cube not found: hold it in view, about where you solve")
        return c
    c.found = True
    c.size = round(max(raw.w, raw.h) / min(w, h), 3)
    if c.size < TOO_SMALL:
        c.advice.append("cube looks small: move this camera closer or zoom in")
    elif c.size > TOO_BIG:
        c.advice.append("cube fills the picture: move this camera back, hands will push it out of view")
    margin = EDGE * max(w, h)
    sides = []
    if raw.x < margin:
        sides.append("left")
    if raw.x + raw.w > w - margin:
        sides.append("right")
    if raw.y < margin:
        sides.append("top")
    if raw.y + raw.h > h - margin:
        sides.append("bottom")
    if sides:
        c.advice.append(f"cube touches the {' and '.join(sides)} edge: aim the camera so the cube is in the middle")
    crop = square_crop(rgb, crop_box, reader.size)
    c.brightness = round(float(crop.mean()), 1)
    if c.brightness < DARK:
        c.advice.append("too dark around the cube: add light in front of it")
    out = reader.read([crop])[0]
    faces = readings_from_output(out, reader.ordered, still=True)
    c.faces = [COLOUR_NAMES[f.center] for f in faces]
    if not faces:
        c.advice.append("no face can be read yet: turn the camera so it sees one or two faces squarely")
    c.ok = c.found and not c.advice
    return c


def check_rig(images: dict[int, tuple[str, np.ndarray | None, float | None]], detector, reader) -> dict:
    """All cameras, and what they see together."""
    cams = [check_camera(cid, name, img, fps, detector, reader) for cid, (name, img, fps) in sorted(images.items())]
    seen = sorted({f for c in cams for f in c.faces}, key=COLOUR_NAMES.index)
    advice = []
    if len(cams) >= 2 and all(c.found for c in cams):
        a, b = set(cams[0].faces), set(cams[1].faces)
        if b and b <= a:
            advice.append(
                f"{cams[1].name} sees only faces {cams[0].name} already sees: place it lower and to one "
                "side, so it sees the bottom and back"
            )
    if len(seen) < 3:
        advice.append("fewer than 3 faces readable between the cameras: the decoder works best with 3 or more")
    ready = all(c.ok for c in cams) and not advice
    return {
        "ready": ready,
        "cameras": [asdict(c) for c in cams],
        "faces_seen": seen,
        "advice": advice,
        "faces": list(FACES),
    }
