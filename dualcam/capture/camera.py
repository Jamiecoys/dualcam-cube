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


def _first_picture(cap: FrameSource, wait_s: float) -> np.ndarray | None:
    """The first frame that is not black within `wait_s` (None: nothing, or only black). A camera listed but not
    streaming (an iPhone whose camera Camo has taken) blocks in read(): the reads run on a thread left behind."""
    got: list[np.ndarray] = []
    done = threading.Event()

    def run() -> None:
        end = time.monotonic() + wait_s
        while time.monotonic() < end and not done.is_set():
            ok, image = cap.read()
            if ok and image is not None and float(image.mean()) > 8:
                got.append(image)
                break
        done.set()

    threading.Thread(target=run, daemon=True).start()
    done.wait(wait_s)
    done.set()
    return got[0] if got else None


def same_view(a: np.ndarray, b: np.ndarray) -> bool:
    """Two frames from the same camera (opened twice under two numbers), by how alike they look."""
    import cv2

    g = [cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (160, 90)).astype(float).ravel() for x in (a, b)]
    if g[0].std() < 1 or g[1].std() < 1:
        return False
    return float(np.corrcoef(g[0], g[1])[0, 1]) > 0.85


def open_checked(
    first: int, others: list[np.ndarray], width: int, height: int, fps: int, wait_s: float = 10.0, count: int = 4
) -> tuple[int, FrameSource, np.ndarray]:
    """Open the camera macOS numbers `first`, checked: it must send a picture (not black) that is not one of `others`
    (the cameras already open). The numbers shift as an iPhone's Continuity camera comes and goes from the list, so
    when that one fails the other numbers are tried. Returns (its number, the camera, its first picture)."""
    for index in [first] + [i for i in range(count) if i != first]:
        try:
            cap = open_opencv(index, width, height, fps)
        except RuntimeError:
            continue
        picture = _first_picture(cap, wait_s)
        if picture is not None and not any(same_view(picture, o) for o in others):
            return index, cap, picture
        if picture is not None:  # a working camera, the wrong one: let it go (a stuck one is left alone)
            cap.release()
    raise RuntimeError(f"no camera sent a picture (tried camera {first} and the others)")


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
