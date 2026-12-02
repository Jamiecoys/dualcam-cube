"""Sessions recorded in the app are read and decoded one after another in the background, in a separate, lower
priority process (the models are heavy; the cameras keep their CPU). Any of them can be skipped: taken out of the
queue, or its processing stopped."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path


class Jobs:
    def __init__(self, run=None):
        self._queue: deque[Path] = deque()
        self._state: dict[str, str] = {}  # session id → queued / reading / decoding / done / failed / skipped
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._run = run or self._subprocess
        self._worker: subprocess.Popen | None = None
        self._current: subprocess.Popen | None = None  # the step running now
        self._current_id: str | None = None
        self._skip: set[str] = set()
        self._dirs: dict[str, Path] = {}
        self._queued_at: dict[str, float] = {}  # when each was queued: its wait is saved with its processing time
        self._thread = threading.Thread(target=self._loop, name="jobs", daemon=True)
        self._thread.start()

    def add(self, session: Path) -> None:
        (session / "skipped").unlink(missing_ok=True)  # processing asked for: no longer skipped
        with self._lock:
            self._dirs[session.name] = session
            self._skip.discard(session.name)
            self._queue.append(session)
            self._queued_at[session.name] = time.time()
            self._state[session.name] = "queued"
        self._wake.set()

    def prioritise(self, session: Path) -> str:
        """Process this session next: to the front of the queue (added there when not queued). The one being processed
        now carries on. Returns its state."""
        (session / "skipped").unlink(missing_ok=True)
        with self._lock:
            state = self._state.get(session.name)
            if state in ("reading", "decoding"):
                return state
            self._dirs[session.name] = session
            self._skip.discard(session.name)
            self._queue = deque(s for s in self._queue if s.name != session.name)
            self._queue.appendleft(session)
            self._queued_at.setdefault(session.name, time.time())
            self._state[session.name] = "queued"
        self._wake.set()
        return "queued"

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

    def _ensure_worker(self) -> subprocess.Popen:
        if self._worker is None or self._worker.poll() is not None:
            self._worker = subprocess.Popen(
                ["nice", "-n", "10", sys.executable, "-m", "dualcam.ui.worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        return self._worker

    def close(self) -> None:
        with self._lock:
            proc = self._worker
            self._worker = None
        if proc is not None and proc.poll() is None:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _subprocess(self, step: str, session: Path) -> bool:
        if step == "read" and (session / "readings.jsonl").exists():
            return True  # already read (e.g. by `dualcam read`): only decode
        proc = self._ensure_worker()
        with self._lock:
            self._current, self._current_id = proc, session.name
        ok = False
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"step": step, "session": str(session)}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if line:
                ok = bool(json.loads(line).get("ok"))
            else:
                self._worker = None
        except (OSError, ValueError):
            self._worker = None
        finally:
            with self._lock:
                self._current = self._current_id = None
        return ok

    def _loop(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                session = self._queue.popleft() if self._queue else None
                if session is None:
                    self._wake.clear()
                    continue
            ok = True
            began = time.time()
            took: dict[str, float] = {}
            for step, label in (("read", "reading"), ("decode", "decoding")):
                with self._lock:
                    if session.name in self._skip:
                        break
                    self._state[session.name] = label
                t = time.time()
                if not self._run(step, session):
                    ok = False
                    break
                took[f"{step}_s"] = round(time.time() - t, 1)
            if ok and len(took) == 2 and session.is_dir():
                # how long it took (shown on the solve's page): each step, and the wait in the queue before
                with self._lock:
                    queued = self._queued_at.pop(session.name, began)
                (session / "processing.json").write_text(
                    json.dumps({**took, "total_s": round(time.time() - began, 1), "waited_s": round(began - queued, 1)})
                )
            with self._lock:
                if session.name in self._skip:
                    self._state[session.name] = "skipped"
                else:
                    self._state[session.name] = "done" if ok else "failed"
