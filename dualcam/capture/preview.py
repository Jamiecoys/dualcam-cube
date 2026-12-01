"""The preview window: both feeds side by side. Space starts and stops the recording; q or Esc quits."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from dualcam.capture.camera import CameraThread
from dualcam.capture.recorder import CameraMeta, Recording, new_session_dir

PREVIEW_HEIGHT = 360
WINDOW = "dualcam: space = record / stop, q = quit"


def _tile(cam: CameraThread, label: str) -> np.ndarray:
    import cv2

    frame = cam.latest()
    if frame is None:
        tile = np.zeros((PREVIEW_HEIGHT, PREVIEW_HEIGHT * 16 // 9, 3), np.uint8)
    else:
        h, w = frame.image.shape[:2]
        tile = cv2.resize(frame.image, (max(1, w * PREVIEW_HEIGHT // h), PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA)
        size = f"{w}x{h}"
        label = f"{label}  {size}  {cam.fps():.1f} fps"
    if cam.error:
        label += f"  ERROR: {cam.error}"
    cv2.putText(tile, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tile, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def run(
    cams: list[CameraThread], indices: list[int], root: Path, scramble: str, fps: float, size: tuple[int, int]
) -> Path | None:
    """Show the preview until a recording is made and stopped (returns its folder) or the window is quit (None)."""
    import cv2

    recording: Recording | None = None
    try:
        while True:
            tiles = [_tile(c, f"cam{c.cam_id} {c.name}") for c in cams]
            view = np.hstack(tiles)
            if recording is not None:
                secs = (time.monotonic_ns() - recording.start_ns) / 1e9
                cv2.circle(view, (view.shape[1] - 30, 25), 10, (0, 0, 255), -1)
                cv2.putText(
                    view,
                    f"REC {secs:5.1f}s",
                    (view.shape[1] - 150, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    view,
                    f"scramble: {scramble}",
                    (10, view.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(15) & 0xFF
            if key == ord(" "):
                if recording is None:
                    recording = Recording(
                        dir=new_session_dir(root),
                        scramble=scramble,
                        cameras=[CameraMeta(c.cam_id, i, c.name) for c, i in zip(cams, indices, strict=True)],
                        nominal_fps=fps,
                        requested_size=size,
                    )
                    for c in cams:
                        c.attach(recording.sink(c.cam_id))
                else:
                    return _finish(cams, recording)
            elif key in (ord("q"), 27):
                return _finish(cams, recording) if recording is not None else None
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def _finish(cams: list[CameraThread], recording: Recording) -> Path:
    for c in cams:
        c.attach(None)
    recording.finish()
    return recording.dir
