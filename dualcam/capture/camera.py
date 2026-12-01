"""One camera on its own thread: every frame stamped on the process's monotonic clock as it arrives, the latest kept
for the preview, and every frame handed to a sink (the recorder) while one is attached."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class FrameSource(Protocol):
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


def open_opencv(index: int, width: int, height: int, fps: int) -> FrameSource:
    import cv2

    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise RuntimeError(
            f"camera {index} did not open (camera permission for this terminal app? "
            "System Settings → Privacy & Security → Camera)"
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def now_ns() -> int:
    return time.monotonic_ns()


@dataclass
class Frame:
    seq: int  # frame number since the camera started
    t_ns: int  # monotonic clock when the frame was delivered
    image: np.ndarray


Sink = Callable[[Frame], None]


class CameraThread:
    def __init__(self, cam_id: int, source: FrameSource, name: str = "", clock: Callable[[], int] = now_ns):
        self.cam_id = cam_id
        self.name = name
        self._source = source
        self._clock = clock
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._sink: Sink | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"cam{cam_id}", daemon=True)
        self._arrivals: list[int] = []  # recent arrival times, for the live fps
        self.error: str | None = None

    def start(self) -> CameraThread:
        self._thread.start()
        return self

    def _run(self) -> None:
        seq = 0
        failures = 0
        while not self._stop.is_set():
            ok, image = self._source.read()
            t = self._clock()
            if not ok or image is None:
                failures += 1
                if failures > 100:
                    self.error = "camera stopped delivering frames"
                    return
                time.sleep(0.005)
                continue
            failures = 0
            frame = Frame(seq, t, image)
            seq += 1
            with self._lock:
                self._latest = frame
                self._arrivals.append(t)
                if len(self._arrivals) > 60:
                    del self._arrivals[0]
                sink = self._sink
            if sink is not None:
                sink(frame)

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def fps(self) -> float:
        with self._lock:
            a = self._arrivals
            return (len(a) - 1) / ((a[-1] - a[0]) / 1e9) if len(a) > 1 and a[-1] > a[0] else 0.0

    def attach(self, sink: Sink | None) -> None:
        """Hand every following frame to `sink` (None: stop)."""
        with self._lock:
            self._sink = sink

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._source.release()
