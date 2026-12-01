"""How far processing a session has got, in `progress.json` next to it: for the app's progress bar.

Reading counts for the first 60 % (it is most of the time), decoding for the rest.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

READ_SHARE = 0.6


class Progress:
    def __init__(self, session: Path | None, step: str, start: float, end: float):
        """Report this step's progress as the share [start, end] of the whole."""
        self.path = None if session is None else session / "progress.json"
        self.step, self.start, self.end = step, start, end
        self._last = 0.0

    def update(self, fraction: float, detail: str = "", force: bool = False) -> None:
        if self.path is None:
            return
        now = time.monotonic()
        if not force and now - self._last < 0.5:  # at most twice a second
            return
        self._last = now
        f = self.start + (self.end - self.start) * max(0.0, min(1.0, fraction))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"step": self.step, "fraction": round(f, 3), "detail": detail, "updated": time.time()})
        )
        tmp.replace(self.path)


def read_progress(session: Path) -> dict | None:
    try:
        return json.loads((session / "progress.json").read_text())
    except (OSError, ValueError):
        return None
