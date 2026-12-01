"""Each camera's fixed rotation (the cuber's frame → the camera's frame), saved once and reused: the cameras do not
move between solves, and a recording that starts at the timer has no scramble footage to learn it from.

Stored in `calibration.json` next to the sessions folder, per camera name."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def path_for(root: Path) -> Path:
    return root.parent / "calibration.json"


def load(root: Path) -> dict[str, np.ndarray]:
    p = path_for(root)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text())
        return {name: np.asarray(v["K"], float).reshape(3, 3) for name, v in data.items()}
    except (ValueError, KeyError):
        return {}


def save(root: Path, cameras: dict[str, np.ndarray], source: str) -> None:
    p = path_for(root)
    data = json.loads(p.read_text()) if p.exists() else {}
    for name, k in cameras.items():
        data[name] = {"K": np.round(k, 5).tolist(), "learned": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "from": source}
    p.write_text(json.dumps(data, indent=2))
