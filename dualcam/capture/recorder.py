"""Recording a session: one video per camera, every frame's timestamp, and session.json.

Layout of ``data/sessions/<timestamp>/``:
  cam0.mp4, cam1.mp4     every frame delivered while recording (the container's frame rate is nominal: use the CSV)
  timestamps.csv         camera,frame,t_ms: frame k of camW.mp4 arrived at t_ms after the recording started
  session.json           scramble, cameras, resolution, nominal and measured fps, start time
"""

from __future__ import annotations

import csv
import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dualcam.capture.camera import Frame

# One WCA-style move: faces, wide (Rw or r), slices, rotations, with 2 / ' / 2'
_MOVE = re.compile(r"^(?:[URFDLB]w?|[urfdlbMESxyz])(?:2'?|'2?|)$")


def validate_scramble(scramble: str) -> str:
    """The scramble with spacing normalized; ValueError on anything that is not a move."""
    tokens = scramble.replace("’", "'").split()
    bad = [t for t in tokens if not _MOVE.match(t)]
    if bad:
        raise ValueError(f"not moves: {' '.join(bad)}")
    if len(tokens) > 200:
        raise ValueError("scramble too long")
    return " ".join(tokens)


def new_session_dir(root: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = root / stamp
    n = 1
    while path.exists() or (root / ".trash" / path.name).exists():  # never a name already used, trash included
        n += 1
        path = root / f"{stamp}-{n}"
    path.mkdir(parents=True)
    return path


class _Writer:
    """Encodes one camera's frames on its own thread, so encoding never holds up capture."""

    def __init__(self, path: Path, fps: float):
        self.path = path
        self.fps = fps
        self.queue: queue.Queue[Frame | None] = queue.Queue()
        self.frames: list[tuple[int, int]] = []  # (seq, t_ns) of each frame written, in order
        self.size: tuple[int, int] | None = None
        self.codec = ""
        self.max_backlog = 0
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, name=f"writer-{path.stem}", daemon=True)
        self._thread.start()

    def put(self, frame: Frame) -> None:
        self.queue.put(frame)
        self.max_backlog = max(self.max_backlog, self.queue.qsize())

    def _open(self, image: np.ndarray):
        import cv2

        h, w = image.shape[:2]
        self.size = (w, h)
        for codec in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, (w, h))
            if writer.isOpened():
                self.codec = codec
                return writer
        raise RuntimeError(f"no video encoder could open {self.path}")

    def _run(self) -> None:
        writer = None
        try:
            while (frame := self.queue.get()) is not None:
                if writer is None:
                    writer = self._open(frame.image)
                if (frame.image.shape[1], frame.image.shape[0]) != self.size:
                    continue  # a camera that changes size mid-recording: frame left out (and not in the CSV)
                writer.write(frame.image)
                self.frames.append((frame.seq, frame.t_ns))
        except Exception as e:  # reported in session.json and by the report
            self.error = repr(e)
        finally:
            if writer is not None:
                writer.release()

    def close(self) -> None:
        self.queue.put(None)
        self._thread.join()


@dataclass
class CameraMeta:
    id: int
    index: int
    name: str


@dataclass
class Recording:
    """One recording of every attached camera. `sink(cam_id)` gives the function to hand that camera's frames to."""

    dir: Path
    scramble: str
    cameras: list[CameraMeta]
    nominal_fps: float
    requested_size: tuple[int, int]
    start_ns: int = field(default_factory=time.monotonic_ns)
    started_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    extra: dict = field(default_factory=dict)  # merged into session.json (the timer's marks, a penalty…)

    def __post_init__(self) -> None:
        self._writers = {c.id: _Writer(self.dir / f"cam{c.id}.mp4", self.nominal_fps) for c in self.cameras}

    def sink(self, cam_id: int):
        writer = self._writers[cam_id]

        def put(frame: Frame) -> None:
            if frame.t_ns >= self.start_ns:
                writer.put(frame)

        return put

    def finish(self) -> dict:
        """Close the videos, write timestamps.csv and session.json; returns the session's metadata."""
        stop_ns = time.monotonic_ns()
        for w in self._writers.values():
            w.close()
        with (self.dir / "timestamps.csv").open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["camera", "frame", "t_ms"])
            for cam_id, w in self._writers.items():
                for k, (_, t_ns) in enumerate(w.frames):
                    out.writerow([cam_id, k, f"{(t_ns - self.start_ns) / 1e6:.3f}"])
        meta = {
            "scramble": self.scramble,
            "started_at": self.started_at,
            "duration_ms": round((stop_ns - self.start_ns) / 1e6, 1),
            "clock": "time.monotonic_ns at frame delivery, ms from recording start",
            "nominal_fps": self.nominal_fps,
            "requested_size": list(self.requested_size),
            "cameras": [
                {
                    "id": c.id,
                    "index": c.index,
                    "name": c.name,
                    "file": f"cam{c.id}.mp4",
                    "size": list(self._writers[c.id].size or (0, 0)),
                    "codec": self._writers[c.id].codec,
                    "frames": len(self._writers[c.id].frames),
                    "dropped_by_camera_seq": _seq_gaps(self._writers[c.id].frames),
                    "max_writer_backlog": self._writers[c.id].max_backlog,
                    "error": self._writers[c.id].error,
                }
                for c in self.cameras
            ],
        }
        meta.update(self.extra)
        (self.dir / "session.json").write_text(json.dumps(meta, indent=2))
        return meta


def _seq_gaps(frames: list[tuple[int, int]]) -> int:
    """Frames the camera thread received but that never reached the video (should be 0)."""
    if not frames:
        return 0
    seqs = [s for s, _ in frames]
    return (seqs[-1] - seqs[0] + 1) - len(seqs)


def load_timestamps(session: Path) -> dict[int, np.ndarray]:
    rows: dict[int, list[float]] = {}
    with (session / "timestamps.csv").open() as f:
        for r in csv.DictReader(f):
            rows.setdefault(int(r["camera"]), []).append(float(r["t_ms"]))
    return {k: np.array(v) for k, v in rows.items()}
