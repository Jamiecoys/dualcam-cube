"""Sessions recorded in the app are read and decoded one after another in the background, in a separate, lower
priority process (the models are heavy; the cameras keep their CPU). Any of them can be skipped: taken out of the
queue, or its processing stopped."""

from __future__ import annotations

import subprocess
import sys
import threading
from collections import deque
from pathlib import Path


class Jobs:
    def __init__(self, run=None):
        self._queue: deque[Path] = deque()
        self._state: dict[str, str] = {}  # session id → queued / reading / decoding / done / failed / skipped
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._run = run or self._subprocess
        self._current: subprocess.Popen | None = None  # the step running now
        self._current_id: str | None = None
        self._skip: set[str] = set()
        self._dirs: dict[str, Path] = {}
        self._thread = threading.Thread(target=self._loop, name="jobs", daemon=True)
        self._thread.start()

    def add(self, session: Path) -> None:
        (session / "skipped").unlink(missing_ok=True)  # processing asked for: no longer skipped
        with self._lock:
            self._dirs[session.name] = session
            self._skip.discard(session.name)
            self._queue.append(session)
            self._state[session.name] = "queued"
        self._wake.set()

    def skip(self, session_id: str) -> str | None:
        """Take a session out of the queue, or stop its processing now. Returns its state before (None: unknown)."""
        with self._lock:
            before = self._state.get(session_id)
            if before not in ("queued", "reading", "decoding"):
                return before
            self._skip.add(session_id)
            dirs = [s for s in self._queue if s.name == session_id]
            self._queue = deque(s for s in self._queue if s.name != session_id)
            self._state[session_id] = "skipped"
            proc = self._current if self._current_id == session_id else None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        for d in dirs + ([self._dirs[session_id]] if session_id in self._dirs else []):
            if d.is_dir():
                (d / "skipped").touch(exist_ok=True)  # remembered across restarts of the app
        return before

    def resume(self, root: Path) -> list[str]:
        """Queue every timed solve in `root` not processed yet (a restart of the app lost its queue), oldest first;
        ones skipped stay skipped."""
        import json

        found = []
        for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
            try:
                timer = json.loads((d / "session.json").read_text()).get("timer") or {}
            except (OSError, ValueError):
                continue
            if (
                "start" in timer
                and "stop" in timer
                and not (d / "moves.json").exists()
                and not (d / "skipped").exists()
            ):
                self.add(d)
                found.append(d.name)
        return found

    def state(self, session_id: str) -> str | None:
        with self._lock:
            return self._state.get(session_id)

    def all(self) -> dict[str, str]:
        with self._lock:
            return dict(self._state)

    def _subprocess(self, step: str, session: Path) -> bool:
        if step == "read" and (session / "readings.jsonl").exists():
            return True  # already read (e.g. by `dualcam read`): only decode
        cmd = ["nice", "-n", "10", sys.executable, "-m", "dualcam", step, str(session)]
        if step == "read":
            cmd.append("--no-debug")
        if step == "decode":
            cmd.append("--solve-only")  # the scramble part only measures accuracy: not needed for the replay
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with self._lock:
            self._current, self._current_id = proc, session.name
        code = proc.wait()
        with self._lock:
            self._current = self._current_id = None
        return code == 0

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
                    if session.name in self._skip:
                        break
                    self._state[session.name] = label
                if not self._run(step, session):
                    ok = False
                    break
            with self._lock:
                if session.name in self._skip:
                    self._state[session.name] = "skipped"
                else:
                    self._state[session.name] = "done" if ok else "failed"
