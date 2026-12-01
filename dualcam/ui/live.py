"""The app's live side: camera previews, the set-up check, and the timer driving the recordings."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from dualcam.capture.rig import Rig
from dualcam.cube.scramble import random_scramble
from dualcam.ui.jobs import Jobs

PENALTIES = {None, "+2", "DNF"}


class Mark(BaseModel):
    name: str


class Finish(BaseModel):
    penalty: str | None = None
    inspection_ms: float | None = None


class Penalty(BaseModel):
    penalty: str | None = None


def add_live_routes(app: FastAPI, rig: Rig, jobs: Jobs, root: Path, session_dir, models_dir: Path) -> None:
    models: dict = {}
    check_lock = threading.Lock()

    def _models():
        if not models:
            from dualcam.vision.infer import OnnxDetector, OnnxReader

            models["detector"] = OnnxDetector(models_dir, "cpu")
            models["reader"] = OnnxReader(models_dir, "cpu")
        return models["detector"], models["reader"]

    @app.get("/api/live/status")
    def status() -> dict:
        rig.tick()
        return {**rig.status(), "jobs": jobs.all()}

    @app.get("/api/live/preview/{cam_id}")
    def preview(cam_id: int) -> StreamingResponse:
        import cv2

        if cam_id not in {c.cam_id for c in rig.cams}:
            raise HTTPException(404, "no such camera")

        def frames():
            while True:
                img = rig.latest(cam_id)
                if img is not None:
                    h, w = img.shape[:2]
                    small = cv2.resize(img, (480, max(1, h * 480 // w)), interpolation=cv2.INTER_AREA)
                    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                time.sleep(0.1)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/live/check")
    def check() -> dict:
        from dualcam.vision.check import check_rig

        if not check_lock.acquire(blocking=False):
            raise HTTPException(429, "a check is already running")
        try:
            det, rdr = _models()
            images = {c.cam_id: (c.name, rig.latest(c.cam_id), c.fps()) for c in rig.cams}
            return check_rig(images, det, rdr)
        finally:
            check_lock.release()

    @app.post("/api/live/scramble")
    def scramble() -> dict:
        s = random_scramble()
        session = rig.start(s)
        return {"scramble": s, "session": session}

    @app.post("/api/live/mark")
    def mark(m: Mark) -> dict:
        if m.name not in {"inspection", "start", "stop"}:
            raise HTTPException(400, "unknown mark")
        t = rig.mark(m.name)
        if t is None:
            raise HTTPException(409, "not recording")
        return {"t": t}

    @app.post("/api/live/finish")
    def finish(f: Finish) -> dict:
        if f.penalty not in PENALTIES:
            raise HTTPException(400, "penalty is +2, DNF or none")
        path = rig.stop({"penalty": f.penalty, "inspection_ms": f.inspection_ms})
        if path is None:
            raise HTTPException(409, "not recording")
        timer = json.loads((path / "session.json").read_text()).get("timer", {})
        if "start" in timer and "stop" in timer and path.parent == root:
            jobs.add(path)
        return {"session": path.name, "timer": timer}

    @app.post("/api/sessions/{session_id}/penalty")
    def penalty(session_id: str, p: Penalty) -> dict:
        if p.penalty not in PENALTIES:
            raise HTTPException(400, "penalty is +2, DNF or none")
        path = session_dir(root, session_id)
        meta = json.loads((path / "session.json").read_text())
        meta["penalty"] = p.penalty
        (path / "session.json").write_text(json.dumps(meta, indent=2))
        return {"session": session_id, "penalty": p.penalty}

    @app.post("/api/sessions/{session_id}/process")
    def process(session_id: str) -> dict:
        """Queue a session not decoded yet (recorded outside the app, or one that failed): read, then decode."""
        path = session_dir(root, session_id)
        state = jobs.state(session_id)
        if state in ("queued", "reading", "decoding"):
            return {"session": session_id, "job": state}
        jobs.add(path)
        return {"session": session_id, "job": "queued"}

    @app.post("/api/sessions/{session_id}/trash")
    def trash(session_id: str) -> dict:
        """Out of the list, into data/sessions/.trash (nothing is deleted)."""
        path = session_dir(root, session_id)
        bin_ = root / ".trash"
        bin_.mkdir(exist_ok=True)
        path.rename(bin_ / path.name)
        return {"session": session_id, "trashed": True}
