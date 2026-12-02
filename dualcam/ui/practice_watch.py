"""The camera-timed practice: one camera watched while a case is practised (the cube read several times a second,
the times found by dualcam.vision.practice_track), and a clip of the attempt from the set-up to done."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from dualcam.analysis.library import clip_dir, clip_name
from dualcam.vision.practice_track import Targets, Tracker, read_cube, targets

READ_HZ = 8.0  # reads a second (each takes a few tens of ms)
PRE_S = 0.5  # the clip opens this long before T0
POST_S = 0.3  # and ends this long after T2
BUFFER_S = 1.5  # frames kept before T0 is known (it is found a few reads late)
CLIP_WIDTH = 720  # clips downscaled to this width
IDLE_STOP_S = 20.0  # the page stopped asking: the watch stops


class Start(BaseModel):
    kind: str
    case: str
    auf: str = ""


def pick_camera(cams: list) -> object | None:
    """The Mac's own camera (its name has "FaceTime"), else the first camera giving pictures."""
    live = [c for c in cams if c.latest() is not None]
    return next((c for c in live if "facetime" in c.name.lower()), live[0] if live else None)


class Clip:
    """One camera's frames, the last BUFFER_S kept until `begin`, then written until `end` + POST_S."""

    def __init__(self, path: Path, fps: float):
        self.path = path
        self.fps = max(5.0, min(fps or 30.0, 60.0))
        self.kept: deque[tuple[float, np.ndarray]] = deque()
        self.writer = None
        self.until: float | None = None
        self.closed = False
        self.lock = threading.Lock()

    def add(self, t: float, image: np.ndarray) -> None:
        import cv2

        h, w = image.shape[:2]
        if w > CLIP_WIDTH:
            image = cv2.resize(image, (CLIP_WIDTH, h * CLIP_WIDTH // w // 2 * 2), interpolation=cv2.INTER_AREA)
        with self.lock:
            if self.closed:
                return
            if self.writer is None:
                self.kept.append((t, image))
                while self.kept and t - self.kept[0][0] > BUFFER_S:
                    self.kept.popleft()
                return
            if self.until is not None and t > self.until:
                self._close()
                return
            self.writer.write(image)

    def begin(self, t0: float) -> None:
        import cv2

        with self.lock:
            if self.writer is not None or self.closed or not self.kept:
                return
            h, w = self.kept[-1][1].shape[:2]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            for codec in ("avc1", "mp4v"):
                writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, (w, h))
                if writer.isOpened():
                    self.writer = writer
                    break
            if self.writer is None:
                self.closed = True
                return
            for t, img in self.kept:
                if t >= t0 - PRE_S:
                    self.writer.write(img)
            self.kept.clear()

    def end(self, t2: float, now: bool = False) -> None:
        with self.lock:
            self.until = t2 + POST_S
            if now:
                self._close()

    def _close(self) -> None:
        if self.writer is not None:
            self.writer.release()
        self.closed = True
        self.kept.clear()

    def discard(self) -> None:
        with self.lock:
            self._close()
            self.path.unlink(missing_ok=True)

    @property
    def written(self) -> bool:
        return self.writer is not None


class Watch:
    """One attempt: a reading thread (the tracker) and a frame thread (the clip)."""

    def __init__(self, rig, cam, tg: Targets, models: Callable, lock: threading.Lock, clips: Path):
        self.rig, self.cam, self.tg = rig, cam, tg
        self.models, self.lock = models, lock
        self.tracker = Tracker(tg)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.clip = Clip(clips / clip_name(stamp, tg.kind, tg.case), cam.fps())
        self.status = "starting"  # starting (loading the models), watching, stopped
        self.why = ""
        self.polled = time.monotonic()
        self.reads = 0
        self.follower = None  # the cube's box kept from read to read
        self._stop = threading.Event()
        self._mu = threading.Lock()
        self.threads = [
            threading.Thread(target=self._frames, name="practice-frames", daemon=True),
            threading.Thread(target=self._watch, name="practice-watch", daemon=True),
        ]
        for th in self.threads:
            th.start()

    def _live(self) -> bool:
        return not self._stop.is_set() and self.cam in self.rig.cams

    def _frames(self) -> None:
        last = -1
        while self._live() and not self.clip.closed:
            f = self.cam.latest()
            if f is not None and f.seq != last:
                last = f.seq
                self.clip.add(f.t_ns / 1e9, f.image)
            time.sleep(0.005)

    def _watch(self) -> None:
        try:
            self.models()
        except Exception as e:  # models missing or broken: say so, the page falls back to the spacebar
            self._halt(f"the reader could not start: {e}")
            return
        self.status = "watching"
        period = 1.0 / READ_HZ
        while not self._stop.is_set():
            began = time.monotonic()
            if not self._live():
                self._halt("the camera went away")
                return
            if self.rig.take is not None:
                self._halt("a solve is recording")
                return
            if began - self.polled > IDLE_STOP_S:
                self._halt("the page stopped watching")
                return
            frame = self.cam.latest()
            if frame is not None and self.lock.acquire(blocking=False):  # the set-up check has the models: skip
                try:
                    det, rdr = self.models()
                    if self.follower is None:
                        from dualcam.vision.follow import CubeFollower

                        self.follower = CubeFollower(det)
                    faces, turning = read_cube(frame.image, det, rdr, self.follower)
                finally:
                    self.lock.release()
                self._feed(frame.t_ns / 1e9, faces, turning)
                if self.tracker.state in ("done", "miss"):
                    return
            time.sleep(max(0.0, period - (time.monotonic() - began)))

    def _feed(self, t: float, faces, turning: bool) -> None:
        with self._mu:
            before = self.tracker.state
            state = self.tracker.feed(t, faces, turning)
            self.reads += 1
        if before == "waiting" and state != "waiting":
            self.clip.begin(self.tracker.t0)
        if state == "done":
            self.clip.end(self.tracker.t2)
        elif state == "miss":
            self.clip.end(self.tracker.t2, now=True)

    def _halt(self, why: str) -> None:
        self.status, self.why = "stopped", why
        if self.tracker.state not in ("done", "miss"):
            self.clip.discard()

    def stop(self) -> None:
        self._stop.set()
        if self.tracker.state not in ("done", "miss"):
            self.clip.discard()
        else:
            self.clip.end(self.tracker.t2 or 0.0, now=True)

    def snapshot(self) -> dict:
        self.polled = time.monotonic()
        with self._mu:
            tr = self.tracker
            rec, exe = tr.times_ms()
            last = tr.last
            state = tr.state if self.status == "watching" or tr.state in ("done", "miss") else self.status
            out = {
                "state": state,  # starting, waiting, ready, executing, done, miss, stopped
                "kind": self.tg.kind,
                "case": self.tg.case,
                "camera": self.cam.name,
                "reason": tr.reason or self.why,
                "rec_ms": None if rec is None else round(rec, 1),
                "exec_ms": None if exe is None else round(exe, 1),
                "since_t0_ms": None if tr.t0 is None else round((time.monotonic() - tr.t0) * 1000, 1),
                "since_t1_ms": None if tr.t1 is None else round((time.monotonic() - tr.t1) * 1000, 1),
                "sure": tr.sure,
                "seen": None if last is None else {"label": last.label, "stickers": last.n},
                "reads": self.reads,
                "clip": self.clip.path.name if tr.state in ("done", "miss") and self.clip.written else None,
            }
        return out


def add_practice_routes(app: FastAPI, rig, root: Path, models: Callable, lock: threading.Lock) -> None:
    """`models()`: the (detector, reader), loaded once; `lock`: held while they run (shared with the set-up check)."""
    from dualcam.analysis.library import setup_for

    current: dict[str, Watch | None] = {"w": None}

    def stop_current() -> None:
        w, current["w"] = current["w"], None
        if w is not None:
            w.stop()

    @app.post("/api/live/practice/start")
    def start(s: Start) -> dict:
        kind = s.kind.upper()
        if s.auf not in ("", "U", "U2", "U'"):
            raise HTTPException(400, "auf must be one of U, U2, U'")
        setup = setup_for(kind, s.case, s.auf)
        if setup is None:
            raise HTTPException(404, "no such case")
        if rig.take is not None:
            raise HTTPException(409, "a solve is recording")
        cam = pick_camera(list(rig.cams))
        if cam is None:
            raise HTTPException(404, "no camera")
        stop_current()
        current["w"] = Watch(rig, cam, targets(kind, s.case, setup), models, lock, clip_dir(root))
        return {"state": "starting", "camera": cam.name, "setup": setup}

    @app.get("/api/live/practice/state")
    def state() -> dict:
        w = current["w"]
        if w is None:
            cam = pick_camera(list(rig.cams))
            return {"state": "idle", "camera": None if cam is None else cam.name}
        return w.snapshot()

    @app.post("/api/live/practice/stop")
    def stop() -> dict:
        stop_current()
        return {"state": "idle"}
