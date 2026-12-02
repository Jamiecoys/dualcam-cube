"""Both cameras kept open for the app: live previews, the last couple of seconds always kept, recordings started
by the timer (space pressed) and opening with those seconds (the scrambled cube, to check it and find the hold),
and the timer's marks on the recording's clock (the frames' monotonic clock, read when each mark arrives)."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dualcam.capture.camera import CameraThread, Frame, FrameSource
from dualcam.capture.recorder import CameraMeta, Recording, new_session_dir

# A recording left running (the cuber walked away) stops by itself after this long
MAX_RECORDING_S = 180.0
# Seconds before the space press that every recording opens with (the scrambled cube, inspection)
PREROLL_S = 2.0
# The kept seconds are JPEGs (raw 720p frames would take ~300 MB for two seconds of two cameras)
PREROLL_QUALITY = 92


@dataclass
class Take:
    recording: Recording
    marks: dict[str, float] = field(default_factory=dict)  # ms from the recording's start


class Preroll:
    """The last PREROLL_S seconds of one camera, as JPEGs."""

    def __init__(self, seconds: float = PREROLL_S):
        self.seconds = seconds
        self.frames: deque[tuple[int, int, bytes]] = deque()
        self.lock = threading.Lock()

    def __call__(self, frame: Frame) -> None:
        import cv2

        ok, jpg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, PREROLL_QUALITY])
        if not ok:
            return
        with self.lock:
            self.frames.append((frame.seq, frame.t_ns, jpg.tobytes()))
            while self.frames and frame.t_ns - self.frames[0][1] > self.seconds * 1e9:
                self.frames.popleft()

    def take(self) -> list[Frame]:
        import cv2

        with self.lock:
            kept = list(self.frames)
            self.frames.clear()
        return [Frame(seq, t, cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)) for seq, t, b in kept]


class Rig:
    def __init__(
        self,
        sources: list[tuple[str, int, Callable[[], FrameSource]]],
        root: Path,
        fps: float = 30,
        size: tuple[int, int] = (1280, 720),
        preroll_s: float = PREROLL_S,
        reopen: Callable[[str], tuple[int, FrameSource, str]] | None = None,
    ):
        """`sources`: per camera (name, OpenCV index, a function that opens it). `reopen(name)`: find a camera again
        by its name (indexes change when a camera comes and goes) and open it: (index, source, its full name)."""
        self.root = root
        self.fps = fps
        self.size = size
        self.cams: list[CameraThread] = []
        self.indices: list[int] = []
        self.errors: list[str] = []
        self.missing: dict[int, str] = {}  # cameras asked for that did not open, by their id: reconnect may add them
        for cam_id, (name, index, open_source) in enumerate(sources):
            try:
                self.cams.append(CameraThread(cam_id, open_source(), name).start())
                self.indices.append(index)
            except Exception as e:  # a camera that will not open is reported, the other still works
                self.errors.append(f"{name}: {e}")
                self.missing[cam_id] = name
        self._lock = threading.Lock()
        # one change to the camera list at a time: the status polling's reconnects run beside the buttons' turn on/off
        self._cams_lock = threading.RLock()
        self.take: Take | None = None
        self.scramble: str = ""
        self.preroll_s = preroll_s
        self.prerolls = {c.cam_id: Preroll(preroll_s) for c in self.cams}
        for c in self.cams:
            c.attach(self.prerolls[c.cam_id])
        self._reopen = reopen
        self._last_try: dict[int, float] = {c.cam_id: time.monotonic() for c in self.cams}  # each just opened
        self.reconnects: dict[int, str] = {}  # what the last reconnect of each camera did
        self.off: dict[int, str] = {}  # cameras the cuber turned off, by id: closed, not recorded, not reopened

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
                {
                    "id": c.cam_id,
                    "name": c.name,
                    "fps": round(c.fps() if self.silent_s(c) < 2 else 0.0, 1),
                    "error": c.error,
                    "silent_s": round(min(self.silent_s(c), 9999), 1),
                    "reconnect": self.reconnects.get(c.cam_id),
                }
                for c in self.cams
            ],
            "errors": self.errors,
            "missing": [{"id": i, "name": n, "reconnect": self.reconnects.get(i)} for i, n in self.missing.items()],
            "off": [{"id": i, "name": n} for i, n in sorted(self.off.items())],
            "scramble": self.scramble,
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

    def set_scramble(self, scramble: str) -> None:
        """A new scramble to do: a recording still open (never timed) is put away."""
        with self._lock:
            take, self.take = self.take, None
            self.scramble = scramble
        if take is not None:
            self._finish(take)

    def start(self, scramble: str | None = None) -> str:
        """Start recording now (space pressed), opening with the seconds just kept. Already recording: the same one."""
        with self._lock:
            if scramble is not None:
                self.scramble = scramble
            if self.take is not None:
                return self.take.recording.dir.name
            kept = {c.cam_id: self.prerolls[c.cam_id].take() for c in self.cams}
            oldest = [f[0].t_ns for f in kept.values() if f]
            rec = Recording(
                dir=new_session_dir(self.root),
                scramble=self.scramble,
                cameras=[CameraMeta(c.cam_id, i, c.name) for c, i in zip(self.cams, self.indices, strict=True)],
                nominal_fps=self.fps,
                requested_size=self.size,
                start_ns=min(oldest) if oldest else time.monotonic_ns(),
            )
            for c in self.cams:
                sink = rec.sink(c.cam_id)
                for f in kept[c.cam_id]:
                    sink(f)
                last = kept[c.cam_id][-1].seq if kept[c.cam_id] else -1

                def live(frame: Frame, sink=sink, last=last) -> None:
                    if frame.seq > last:  # a frame already in the kept seconds is not written twice
                        sink(frame)

                c.attach(live)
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
        """Close the recording and go back to keeping the last seconds. One the timer never started (space let go
        too early, a new scramble, left idle) is moved to `.trash/` in the sessions folder (kept, out of the way)."""
        for c in self.cams:
            c.attach(self.prerolls[c.cam_id])
        take.recording.extra = {"timer": dict(take.marks), "preroll_s": PREROLL_S, **(extra or {})}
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

    def silent_s(self, cam: CameraThread) -> float:
        """Seconds since the camera's last frame (infinite: never one)."""
        f = cam.latest()
        return float("inf") if f is None else (time.monotonic_ns() - f.t_ns) / 1e9

    def reconnect(self, cam_id: int) -> str:
        with self._cams_lock:
            return self._reconnect(cam_id)

    def _reconnect(self, cam_id: int) -> str:
        """Close a camera and open it again, found by its name: wakes an iPhone's Continuity Camera that dropped.
        Not while recording."""
        if self._reopen is None:
            return "can't reconnect cameras here"
        with self._lock:
            if self.take is not None:
                return "not while recording"
        self._last_try[cam_id] = time.monotonic()
        pos = next((i for i, c in enumerate(self.cams) if c.cam_id == cam_id), None)
        if pos is None and cam_id not in self.missing:
            return "no such camera"
        if pos is not None:
            name = self.cams[pos].name
            self.cams[pos].attach(None)
            self.cams[pos].stop()
        else:
            name = self.missing[cam_id]
        try:
            index, source, name = self._reopen(name)
        except Exception as e:
            self.reconnects[cam_id] = f"{name} not found: {e}"
            return self.reconnects[cam_id]
        new = CameraThread(cam_id, source, name).start()
        self.prerolls.setdefault(cam_id, Preroll(self.preroll_s))
        new.attach(self.prerolls[cam_id])
        if pos is not None:
            self.cams[pos], self.indices[pos] = new, index
        else:  # a camera missing at start: in its place, ids in order
            self.missing.pop(cam_id)
            self.errors = [e for e in self.errors if not e.startswith(f"{name}:")]
            self.cams.append(new)
            self.indices.append(index)
            order = sorted(range(len(self.cams)), key=lambda i: self.cams[i].cam_id)
            self.cams = [self.cams[i] for i in order]
            self.indices = [self.indices[i] for i in order]
        self.reconnects[cam_id] = f"reopened {name} (camera {index})"
        return self.reconnects[cam_id]

    def turn_off(self, cam_id: int) -> str:
        with self._cams_lock:
            return self._turn_off(cam_id)

    def _turn_off(self, cam_id: int) -> str:
        """Close a camera and leave it closed: later recordings use the other cameras. Not while recording."""
        with self._lock:
            if self.take is not None:
                return "not while recording"
        pos = next((i for i, c in enumerate(self.cams) if c.cam_id == cam_id), None)
        if pos is None:
            if cam_id in self.missing:
                self.off[cam_id] = self.missing.pop(cam_id)
                return f"turned off {self.off[cam_id]}"
            return "no such camera"
        cam = self.cams.pop(pos)
        self.indices.pop(pos)
        cam.attach(None)
        cam.stop()
        self.off[cam_id] = cam.name
        return f"turned off {cam.name}"

    def turn_on(self, cam_id: int) -> str:
        with self._cams_lock:
            return self._turn_on(cam_id)

    def _turn_on(self, cam_id: int) -> str:
        """Open a camera turned off again (by its name, as a reconnect does)."""
        if cam_id not in self.off:
            return "not turned off"
        self.missing[cam_id] = self.off.pop(cam_id)
        result = self.reconnect(cam_id)
        return result if result.startswith("reopened") else f"{result} (it will be tried again)"

    def _free(self) -> bool:
        """No camera-list change under way (a reopen can take seconds)."""
        if not self._cams_lock.acquire(blocking=False):
            return False
        self._cams_lock.release()
        return True

    def tick(self) -> None:
        """Called from the app's status polling: stop a recording left running too long, and reopen a camera that
        has sent nothing for 5 s (at most every 10 s, never while recording)."""
        with self._lock:
            take = self.take
        if take is not None and self._elapsed_ms(take) > MAX_RECORDING_S * 1000:
            self.stop({"abandoned": True})
            take = None
        if take is None and self._reopen is not None:
            stale = [c.cam_id for c in self.cams if self.silent_s(c) > 5] + list(self.missing)
            for cam_id in stale:
                # a camera just opened gets time to send its first picture (Camo can take seconds); the reopen runs
                # on its own thread so the status polling that called this keeps answering
                if time.monotonic() - self._last_try.get(cam_id, 0) > 15 and self._free():
                    self._last_try[cam_id] = time.monotonic()
                    threading.Thread(target=self.reconnect, args=(cam_id,), daemon=True).start()

    def close(self) -> None:
        self.stop()
        for c in self.cams:
            c.attach(None)
            c.stop()
