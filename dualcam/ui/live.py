"""The app's live side: camera previews, the set-up check, and the timer driving the recordings."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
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


def fresh_camera_names() -> list[str]:
    """The cameras macOS lists, asked from a new process: a long-running process without a Cocoa run loop keeps the
    list it saw at start (an iPhone that connects later never shows up in it)."""
    import subprocess
    import sys

    code = "from dualcam.capture.devices import system_cameras\nfor c in system_cameras(): print(c.name)"
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return []
    return [line for line in out.stdout.splitlines() if line.strip()]


def restart_app(rig: Rig) -> None:
    """Start the app again in place (same command line): the cameras are listed afresh. Cameras released first."""
    import os
    import sys

    rig.close()
    os.execv(sys.executable, [sys.executable, *sys.argv])


def add_live_routes(app: FastAPI, rig: Rig, jobs: Jobs, root: Path, session_dir, models_dir: Path) -> None:
    models: dict = {}
    check_lock = threading.Lock()
    last_fresh = {"t": 0.0}

    def busy() -> bool:
        return rig.take is not None or any(v in ("queued", "reading", "decoding") for v in jobs.all().values())

    def restart_if_listed(names: list[str]) -> bool:
        """A camera the app cannot see but macOS now lists: restart the app (not while recording or processing)."""
        listed = fresh_camera_names()
        if busy() or not any(n == m or n.lower() in m.lower() for n in names for m in listed):
            return False
        threading.Timer(0.5, restart_app, args=(rig,)).start()
        return True

    def _models():
        if not models:
            from dualcam.vision.infer import OnnxDetector, OnnxReader

            # two CPU threads each (processing in the background needs the rest); the reader on CoreML (GPU / Neural
            # Engine, faster there; the CPU if it fails), the detector on the CPU (faster there), as in processing
            models["detector"] = OnnxDetector(models_dir, "cpu", threads=2)
            models["reader"] = OnnxReader(models_dir, "auto", threads=2)
        return models["detector"], models["reader"]

    from dualcam.ui.practice_watch import add_practice_routes

    add_practice_routes(app, rig, root, _models, check_lock)

    @app.get("/api/live/status")
    def status() -> dict:
        from dualcam.capture import calibration

        rig.tick()
        # a camera still missing: every 15 s, ask macOS afresh whether it is there now
        restarting = False
        if rig.missing and time.monotonic() - last_fresh["t"] > 15:
            last_fresh["t"] = time.monotonic()
            restarting = restart_if_listed(list(rig.missing.values()))
        calibrated = sorted(calibration.load(root))
        return {
            **rig.status(),
            "jobs": jobs.all(),
            "calibrated": [c.name for c in rig.cams if c.name in calibrated],
            "restarting": restarting,
        }

    off_file = root.parent / "cameras_off.json"  # cameras turned off, by name: kept off when the app restarts

    def save_off() -> None:
        off_file.write_text(json.dumps(sorted(rig.off.values())))

    try:
        for name in json.loads(off_file.read_text()) if off_file.exists() else []:
            for cam in [c for c in rig.cams if c.name == name]:
                rig.turn_off(cam.cam_id)
            for cam_id in [i for i, n in rig.missing.items() if n == name]:
                rig.turn_off(cam_id)
    except (json.JSONDecodeError, OSError):
        pass

    @app.post("/api/live/cameras/{cam_id}/off")
    def camera_off(cam_id: int) -> dict:
        result = rig.turn_off(cam_id)
        if not result.startswith("turned off"):
            raise HTTPException(409, result)
        save_off()
        return {"camera": cam_id, "result": result}

    @app.post("/api/live/cameras/{cam_id}/on")
    def camera_on(cam_id: int) -> dict:
        result = rig.turn_on(cam_id)
        save_off()
        return {"camera": cam_id, "result": result}

    @app.post("/api/live/open-camo")
    def open_camo() -> dict:
        """Start Camo Studio on the Mac (it feeds the iPhone's picture to the Camo camera); the app picks the camera up
        once the phone is connected in it. Already running: brought to the front."""
        import subprocess

        r = subprocess.run(["open", "-a", "Camo Studio"], capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            raise HTTPException(404, "Camo Studio is not installed (brew install --cask camo-studio)")
        return {"result": "Camo Studio opened: open Camo on the iPhone too"}

    @app.post("/api/live/cameras/{cam_id}/reconnect")
    def reconnect(cam_id: int) -> dict:
        """Close the camera and open it again by name (wakes an iPhone's Continuity Camera that dropped). When this
        process cannot see it but macOS lists it now, the app restarts to pick it up."""
        result = rig.reconnect(cam_id)
        if result.startswith("reopened"):
            return {"camera": cam_id, "result": result}
        name = rig.missing.get(cam_id) or next((c.name for c in rig.cams if c.cam_id == cam_id), "")
        if name and restart_if_listed([name]):
            return {
                "camera": cam_id,
                "result": "macOS lists it now: restarting the app to pick it up…",
                "restarting": True,
            }
        return {"camera": cam_id, "result": result}

    @app.get("/api/live/frame/{cam_id}")
    def frame(cam_id: int) -> Response:
        """The camera's latest picture as one small JPEG (the page asks a few times a second: no connection is held
        open, so a preview never gets stuck behind the browser's limit of connections per site)."""
        import cv2

        img = rig.latest(cam_id)
        if img is None:
            raise HTTPException(404, "no picture")
        h, w = img.shape[:2]
        small = cv2.resize(img, (480, max(1, h * 480 // w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            raise HTTPException(500, "could not encode")
        return Response(jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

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

    @app.get("/api/live/reading-history")
    def reading_history() -> dict:
        """Per camera (by name): the share of frames whose faces could be read while solving, median over the last 10
        processed solves that camera recorded (from each solve's coverage.json): the target for placing it."""
        import statistics

        found: dict[str, list[float]] = {}
        dirs = sorted((p for p in root.iterdir() if p.is_dir() and (p / "coverage.json").exists()), reverse=True)
        for d in dirs:
            try:
                cov = json.loads((d / "coverage.json").read_text())["cameras"]
                names = {str(c["id"]): c["name"] for c in json.loads((d / "session.json").read_text())["cameras"]}
            except (OSError, ValueError, KeyError):
                continue
            for cid, v in cov.items():
                name = names.get(cid)
                if name and len(found.setdefault(name, [])) < 10 and v.get("usable_pct") is not None:
                    found[name].append(float(v["usable_pct"]))
        return {n: {"usable_pct": round(statistics.median(v), 1), "solves": len(v)} for n, v in found.items() if v}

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
        """A new scramble to do. Nothing is recorded until space is pressed (`/api/live/arm`)."""
        s = random_scramble()
        rig.set_scramble(s)
        return {"scramble": s}

    @app.post("/api/live/arm")
    def arm() -> dict:
        """Space pressed (or inspection started): start recording, opening with the last seconds kept."""
        if not rig.scramble:
            raise HTTPException(409, "no scramble yet")
        return {"session": rig.start()}

    @app.get("/api/live/verify")
    def verify_scramble() -> dict:
        """Does the cube in view look scrambled as the scramble says?"""
        from dualcam.vision.verify import verify

        if not rig.scramble:
            return {"verdict": "unknown", "faces": 0}
        if not check_lock.acquire(blocking=False):
            raise HTTPException(429, "busy")
        try:
            det, rdr = _models()
            return verify([rig.latest(c.cam_id) for c in rig.cams], det, rdr, rig.scramble)
        finally:
            check_lock.release()

    @app.post("/api/live/calibrate")
    def calibrate() -> dict:
        """Learn each camera's rotation: the cube held white on top, green in front, for a few seconds."""
        from dualcam.capture import calibration
        from dualcam.decode.orientation import ACCEPT, learn_camera, snap
        from dualcam.vision.verify import read_faces

        det, rdr = _models()
        seen: dict[int, list] = {c.cam_id: [] for c in rig.cams}
        with check_lock:
            end = time.monotonic() + 3.0
            while time.monotonic() < end:
                for c in rig.cams:
                    img = rig.latest(c.cam_id)
                    if img is None:
                        continue
                    faces, orientation = read_faces(img, det, rdr)
                    if faces and orientation is not None:
                        seen[c.cam_id].append(orientation.astype(float))
                time.sleep(0.1)
        out, keep = {}, {}
        for c in rig.cams:
            obs = seen[c.cam_id]
            k = learn_camera(obs, "")
            if k is None or len(obs) < 5:
                out[c.name] = {"ok": False, "why": "the cube was not read clearly enough: hold it still, in view"}
                continue
            consistent = sum(snap(k.T @ o)[1] < ACCEPT for o in obs) / len(obs)
            out[c.name] = {"ok": consistent >= 0.7, "frames": len(obs), "consistent": round(consistent, 2)}
            if consistent >= 0.7:
                keep[c.name] = k
            else:
                out[c.name]["why"] = "the readings disagreed: hold the cube still, white on top and green facing you"
        if keep:
            calibration.save(root, keep, "calibrate button")
        return {"cameras": out, "saved": sorted(keep)}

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

    @app.post("/api/live/cancel")
    def cancel() -> dict:
        """Esc: the solve is cancelled. Its recording is kept, marked invalid and not processed until asked for
        (Process on it). One the timer never started goes to the trash, as always."""
        path = rig.stop({"cancelled": True, "invalid": True})
        if path is None:
            raise HTTPException(409, "not recording")
        if path.parent == root:
            (path / "skipped").touch(exist_ok=True)
        return {"session": path.name, "kept": path.parent == root}

    @app.post("/api/sessions/{session_id}/next")
    def process_next(session_id: str) -> dict:
        """Process this solve next: to the front of the queue (queued there if it was not)."""
        path = session_dir(root, session_id)
        return {"session": session_id, "job": jobs.prioritise(path)}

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

    @app.post("/api/sessions/{session_id}/skip")
    def skip(session_id: str) -> dict:
        """Don't process this solve now: out of the queue, or its processing stopped. "Process" runs it later."""
        session_dir(root, session_id)
        before = jobs.skip(session_id)
        return {"session": session_id, "was": before, "job": jobs.state(session_id)}

    @app.post("/api/sessions/{session_id}/trash")
    def trash(session_id: str) -> dict:
        """Out of the list, into data/sessions/.trash (nothing is deleted)."""
        path = session_dir(root, session_id)
        bin_ = root / ".trash"
        bin_.mkdir(exist_ok=True)
        path.rename(bin_ / path.name)
        return {"session": session_id, "trashed": True}
