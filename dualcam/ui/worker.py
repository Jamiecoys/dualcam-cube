"""Persistent background worker for processing recorded sessions without reloading Python or ONNX models."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dualcam.decode.beam import Options
from dualcam.decode.session import decode_session
from dualcam.vision.infer import OnnxDetector, OnnxReader
from dualcam.vision.models import DEFAULT_DIR
from dualcam.vision.read_session import read_session


def main() -> int:
    # The app reads one JSON reply per request on stdout: anything else printed while working (a model's fallback
    # warning, a progress line) goes to stderr instead, so it can never be taken for a reply
    replies = sys.stdout
    sys.stdout = sys.stderr
    model: tuple[OnnxDetector, OnnxReader] | None = None
    threads = max(1, os.cpu_count() or 4)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            step = req["step"]
            session = Path(req["session"])
            if step == "read":
                if model is None:
                    model = (OnnxDetector(DEFAULT_DIR, "cpu", threads), OnnxReader(DEFAULT_DIR, "auto", threads))
                read_session(
                    session, DEFAULT_DIR, debug=False, parallel=False, models=[model], progress=lambda *_: None
                )
            elif step == "decode":
                result = decode_session(session, None, Options(), scramble_part=False, progress=lambda *_: None)
                (session / "moves.json").write_text(json.dumps(result, indent=2))
            else:
                raise ValueError(f"unknown step: {step}")
            replies.write(json.dumps({"ok": True}) + "\n")
        except Exception as e:
            replies.write(json.dumps({"ok": False, "error": str(e)}) + "\n")
        replies.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
