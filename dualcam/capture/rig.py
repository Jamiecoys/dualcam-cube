"""Both cameras kept open for the app: live previews, recordings started and stopped by the timer, and the timer's
marks on the recording's clock (the frames' monotonic clock, read when each mark arrives)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dualcam.capture.camera import CameraThread, FrameSource
from dualcam.capture.recorder import CameraMeta, Recording, new_session_dir

# A recording left running (the cuber walked away) stops by itself after this long
MAX_RECORDING_S = 180.0


@dataclass
class Take:
    recording: Recording
    marks: dict[str, float] = field(default_factory=dict)  # ms from the recording's start


class Rig:
    def __init__(
        self,
        sources: list[tuple[str, int, Callable[[], FrameSource]]],
        root: Path,
        fps: float = 30,
        size: tuple[int, int] = (1280, 720),
    ):
        """`sources`: per camera (name, OpenCV index, a function that opens it)."""
        self.root = root
        self.fps = fps
        self.size = size
        self.cams: list[CameraThread] = []
        self.indices: list[int] = []
        self.errors: list[str] = []
        for cam_id, (name, index, open_source) in enumerate(sources):
            try:
                self.cams.append(CameraThread(cam_id, open_source(), name).start())
                self.indices.append(index)
            except Exception as e:  # a camera that will not open is reported, the other still works
                self.errors.append(f"{name}: {e}")
        self._lock = threading.Lock()
        self.take: Take | None = None

    def latest(self, cam_id: int) -> np.ndarray | None:
        for c in self.cams:
            if c.cam_id == cam_id:
                f = c.latest()
                return None if f is None else f.image
        return None

    def status(self) -> dict:
        with self._lock:
            take = self.take
        return {
            "cameras": [
                {"id": c.cam_id, "name": c.name, "fps": round(c.fps(), 1), "error": c.error} for c in self.cams
            ],
            "errors": self.errors,
            "recording": None
            if take is None
            else {
                "dir": take.recording.dir.name,
                "marks": take.marks,
                "seconds": round(self._elapsed_ms(take) / 1000, 1),
            },
        }

    @staticmethod
    def _elapsed_ms(take: Take) -> float:
        return (time.monotonic_ns() - take.recording.start_ns) / 1e6

    def start(self, scramble: str) -> str:
        """Start recording for a new scramble (stopping one left running, unsaved marks and all)."""
        with self._lock:
            if self.take is not None:
                self._finish(self.take)
            rec = Recording(
                dir=new_session_dir(self.root),
                scramble=scramble,
                cameras=[CameraMeta(c.cam_id, i, c.name) for c, i in zip(self.cams, self.indices, strict=True)],
                nominal_fps=self.fps,
                requested_size=self.size,
            )
            for c in self.cams:
                c.attach(rec.sink(c.cam_id))
            self.take = Take(rec)
            return rec.dir.name

    def mark(self, name: str) -> float | None:
        """A timer event (inspection, start, stop) at the moment it arrives, ms on the recording's clock."""
        with self._lock:
            if self.take is None:
                return None
            t = round(self._elapsed_ms(self.take), 1)
            self.take.marks[name] = t
            return t

    def stop(self, extra: dict | None = None) -> Path | None:
        """Stop recording; the timer's marks and `extra` (e.g. the penalty) go into session.json."""
        with self._lock:
            take, self.take = self.take, None
        if take is None:
            return None
        return self._finish(take, extra)

    def _finish(self, take: Take, extra: dict | None = None) -> Path:
        """Close the recording. One the timer never started (a new scramble, a page reload, left idle) is moved to
        `.trash/` in the sessions folder (kept, out of the way)."""
        for c in self.cams:
            c.attach(None)
        take.recording.extra = {"timer": dict(take.marks), **(extra or {})}
        take.recording.finish()
        path = take.recording.dir
        if "start" not in take.marks:
            bin_ = self.root / ".trash"
            bin_.mkdir(exist_ok=True)
            target, n = bin_ / path.name, 1
            while target.exists():
                n += 1
                target = bin_ / f"{path.name}-{n}"
            path = path.rename(target)
        return path

    def tick(self) -> None:
        """Stop a recording left running too long (called from the app's status polling)."""
        with self._lock:
            take = self.take
        if take is not None and self._elapsed_ms(take) > MAX_RECORDING_S * 1000:
            self.stop({"abandoned": True})

    def close(self) -> None:
        self.stop()
        for c in self.cams:
            c.stop()
