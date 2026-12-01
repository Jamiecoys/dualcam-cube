"""The local replay app: `dualcam ui` serves a page listing the sessions; for each, both videos in sync, the solve on a
3D cube, the moves in the cuber's notation, CFOP splits and the OLL / PLL cases."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

STATIC = Path(__file__).parent / "static"
_SESSION_ID = re.compile(r"^\d{8}-\d{6}(-\d+)?$")


def _session_dir(root: Path, session_id: str) -> Path:
    """A session folder by id, only ids of the recorder's form and only inside `root` (no path tricks)."""
    if not _SESSION_ID.match(session_id):
        raise HTTPException(404, "no such session")
    path = (root / session_id).resolve()
    if path.parent != root.resolve() or not (path / "session.json").is_file():
        raise HTTPException(404, "no such session")
    return path


def _summary(path: Path) -> dict:
    meta = json.loads((path / "session.json").read_text())
    out = {
        "id": path.name,
        "started_at": meta.get("started_at"),
        "duration_ms": meta.get("duration_ms"),
        "scramble": meta.get("scramble"),
        "decoded": (path / "moves.json").exists(),
        "read": (path / "readings.jsonl").exists(),
    }
    if out["decoded"]:
        moves = json.loads((path / "moves.json").read_text())
        analysis = moves.get("analysis") or {}
        cfop = analysis.get("cfop") or {}
        out.update(
            {
                "solve_ms": cfop.get("total_ms"),
                "moves": cfop.get("moves"),
                "solved": cfop.get("solved"),
                "oll": analysis.get("oll_case"),
                "pll": analysis.get("pll_case"),
            }
        )
    return out


def _timestamps(path: Path) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    with (path / "timestamps.csv").open() as f:
        for row in csv.DictReader(f):
            out.setdefault(row["camera"], []).append(float(row["t_ms"]))
    return out


def create_app(root: Path) -> FastAPI:
    app = FastAPI(title="DualCam Cube")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text()

    @app.get("/api/sessions")
    def sessions() -> list[dict]:
        if not root.is_dir():
            return []
        found = [
            p for p in root.iterdir() if p.is_dir() and _SESSION_ID.match(p.name) and (p / "session.json").exists()
        ]
        return [_summary(p) for p in sorted(found, reverse=True)]

    @app.get("/api/sessions/{session_id}")
    def session(session_id: str) -> dict:
        path = _session_dir(root, session_id)
        meta = json.loads((path / "session.json").read_text())
        out = {"summary": _summary(path), "meta": meta, "timestamps": _timestamps(path), "decode": None}
        if (path / "moves.json").exists():
            decoded = json.loads((path / "moves.json").read_text())
            analysis = decoded.get("analysis") or {}
            # The replay starts from the scramble as done in its hold, turned to the hold the solve starts in
            hold = decoded.get("hold", "")
            decoded["replay"] = {
                "setup": f"{hold} {meta['scramble']}".strip(),
                "inspection": analysis.get("inspection", "") if analysis else "",
            }
            out["decode"] = decoded
        return out

    @app.get("/api/sessions/{session_id}/video/{name}")
    def video(session_id: str, name: str) -> FileResponse:
        path = _session_dir(root, session_id)
        if name not in {"cam0.mp4", "cam1.mp4", "debug_cam0.mp4", "debug_cam1.mp4"}:
            raise HTTPException(404, "no such video")
        f = path / name
        if not f.is_file():
            raise HTTPException(404, "no such video")
        return FileResponse(f, media_type="video/mp4")

    return app
