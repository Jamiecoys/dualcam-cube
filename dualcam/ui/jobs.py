"""Sessions recorded in the app are read and decoded one after another in the background, in a separate, lower
priority process (the models are heavy; the cameras keep their CPU)."""

from __future__ import annotations

import subprocess
import sys
import threading
from collections import deque
from pathlib import Path


class Jobs:
    def __init__(self, run=None):
        self._queue: deque[Path] = deque()
        self._state: dict[str, str] = {}  # session id → queued / reading / decoding / done / failed
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._run = run or self._subprocess
        self._thread = threading.Thread(target=self._loop, name="jobs", daemon=True)
        self._thread.start()

    def add(self, session: Path) -> None:
        with self._lock:
            self._queue.append(session)
            self._state[session.name] = "queued"
        self._wake.set()

    def state(self, session_id: str) -> str | None:
        with self._lock:
            return self._state.get(session_id)

    def all(self) -> dict[str, str]:
        with self._lock:
            return dict(self._state)

    @staticmethod
    def _subprocess(step: str, session: Path) -> bool:
        if step == "read" and (session / "readings.jsonl").exists():
            return True  # already read (e.g. by `dualcam read`): only decode
        cmd = ["nice", "-n", "10", sys.executable, "-m", "dualcam", step, str(session)]
        if step == "read":
            cmd.append("--no-debug")
        if step == "decode":
            cmd.append("--solve-only")  # the scramble part only measures accuracy: not needed for the replay
        return subprocess.run(cmd, capture_output=True, text=True).returncode == 0

    def _loop(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                session = self._queue.popleft() if self._queue else None
                if session is None:
                    self._wake.clear()
                    continue
            ok = True
            for step, label in (("read", "reading"), ("decode", "decoding")):
                with self._lock:
                    self._state[session.name] = label
                if not self._run(step, session):
                    ok = False
                    break
            with self._lock:
                self._state[session.name] = "done" if ok else "failed"
