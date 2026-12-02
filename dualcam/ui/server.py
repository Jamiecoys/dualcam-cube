"""The local app. `/`: the timer (with `dualcam app`: cameras live, set-up check, hold-space timer driving the
recordings, statistics). `/solves`: every session, both videos in sync, the solve on a 3D cube, the moves in the
cuber's notation, CFOP splits, the OLL / PLL cases."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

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
        "penalty": meta.get("penalty"),
        "invalid": bool(meta.get("invalid")),
        "skipped": (path / "skipped").exists(),
    }
    timer = meta.get("timer") or {}
    if "start" in timer and "stop" in timer:
        out["timer_ms"] = round(timer["stop"] - timer["start"], 1)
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


def create_app(root: Path, rig=None, jobs=None, models_dir: Path | None = None) -> FastAPI:
    """`rig` and `jobs`: the cameras and the processing queue (the timer page); without them, only the solves."""
    app = FastAPI(title="DualCam Cube")

    @app.get("/", response_model=None)
    def index():
        if rig is None:
            return RedirectResponse("/solves")
        return HTMLResponse((STATIC / "timer.html").read_text())

    @app.get("/solves", response_class=HTMLResponse)
    def solves_page() -> str:
        return (STATIC / "solves.html").read_text()

    @app.get("/analyse", response_class=HTMLResponse)
    def analyse_page() -> str:
        return (STATIC / "analyse.html").read_text()

    @app.get("/cases", response_class=HTMLResponse)
    def cases_page() -> str:
        return (STATIC / "cases.html").read_text()

    @app.get("/api/cases")
    def cases() -> dict:
        from dualcam.analysis.library import case_library, read_practice, user_algs
        from dualcam.analysis.trends import solve_rows

        return case_library(solve_rows(root), read_practice(root), user_algs(root))

    @app.post("/api/algs")
    def add_case_alg(entry: dict) -> dict:
        from dualcam.analysis.library import add_alg

        kind, case = str(entry.get("kind", "")).upper(), str(entry.get("case", ""))
        try:
            data = add_alg(root, kind, case, str(entry.get("alg", "")))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"algs": data, "reanalysed": _reanalyse_case(kind, case)}

    @app.post("/api/algs/remove")
    def remove_case_alg(entry: dict) -> dict:
        from dualcam.analysis.library import remove_alg

        kind, case = str(entry.get("kind", "")).upper(), str(entry.get("case", ""))
        data = remove_alg(root, kind, case, str(entry.get("alg", "")))
        return {"algs": data, "reanalysed": _reanalyse_case(kind, case)}

    def _reanalyse_case(kind: str, case: str) -> int:
        """Redo the analysis of the solves where this case came up, so their verdicts use the algs as they are now."""
        from dualcam.analysis.trends import solve_rows
        from dualcam.decode.session import reanalyse

        n = 0
        for r in solve_rows(root):
            if r["a"].get(f"{kind.lower()}_case") != case:
                continue
            path = _session_dir(root, r["id"])
            try:
                (path / "moves.json").write_text(json.dumps(reanalyse(path, progress=lambda *a: None), indent=2))
                n += 1
            except (ValueError, OSError):
                continue
        return n

    @app.get("/api/practice/setup")
    def practice_setup(kind: str, case: str, auf: str = "") -> dict:
        from dualcam.analysis.library import setup_for

        if auf not in ("", "U", "U2", "U'"):
            raise HTTPException(400, "auf must be one of U, U2, U'")
        setup = setup_for(kind, case, auf)
        if setup is None:
            raise HTTPException(404, "no such case")
        return {"setup": setup}

    @app.post("/api/practice")
    def practice(entry: dict) -> dict:
        from dualcam.analysis.library import add_practice

        try:
            return add_practice(root, entry)
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/practice/clip/{name}")
    def practice_clip(name: str) -> FileResponse:
        from dualcam.analysis.library import clip_path

        path = clip_path(root, name)
        if path is None:
            raise HTTPException(404, "no such clip")
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/case/{kind}/{name}.svg")
    def case_picture(kind: str, name: str, size: int = 120, arrows: bool = True) -> Response:
        from dualcam.analysis.diagrams import case_svg

        svg = case_svg(kind, name, max(16, min(size, 600)), arrows)
        if svg is None:
            raise HTTPException(404, "no such case")
        return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/analysis")
    def analysis() -> dict:
        from dualcam.analysis.trends import solve_rows, summary

        return summary(solve_rows(root))

    @app.get("/api/sessions")
    def sessions() -> list[dict]:
        if not root.is_dir():
            return []
        found = [
            p for p in root.iterdir() if p.is_dir() and _SESSION_ID.match(p.name) and (p / "session.json").exists()
        ]
        out = [_summary(p) for p in sorted(found, reverse=True)]
        if jobs is not None:
            from dualcam.progress import read_progress

            for s in out:
                s["job"] = jobs.state(s["id"])
                if s["job"] in ("queued", "reading", "decoding"):
                    s["progress"] = read_progress(root / s["id"])
        return out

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
                # the cube as it really started when it was not scrambled as written
                "setup": f"{hold} {decoded.get('start_scramble') or meta['scramble']}".strip(),
                "inspection": analysis.get("inspection", "") if analysis else "",
            }
            out["decode"] = decoded
        if out["decode"] is not None:
            solve = next((p for p in out["decode"].get("parts", []) if p.get("name") == "solve"), None)
            if not (solve and solve.get("met")) or out["decode"].get("scramble_mismatch"):
                from dualcam.decode.diagnose import why_not_followed

                out["why"] = why_not_followed(path, out["decode"])
        if (path / "processing.json").exists():
            out["processing"] = json.loads((path / "processing.json").read_text())
        return out

    @app.post("/api/sessions/{session_id}/invalid")
    def set_invalid(session_id: str, body: dict) -> dict:
        """Mark a solve invalid (a misstart, a pop…): kept and viewable, left out of every statistic. Undoable."""
        path = _session_dir(root, session_id)
        meta = json.loads((path / "session.json").read_text())
        meta["invalid"] = bool(body.get("invalid", True))
        (path / "session.json").write_text(json.dumps(meta, indent=2))
        return {"session": session_id, "invalid": meta["invalid"]}

    @app.post("/api/sessions/{session_id}/front")
    def set_front(session_id: str, body: dict) -> dict:
        """The cuber's own front for one step (the cameras' guess was off): {step, colour} with colour 0-5 (white red
        green yellow orange blue), or null back to automatic. Applies to that step only; the solve is re-analysed."""
        from dualcam.decode.session import reanalyse

        path = _session_dir(root, session_id)
        step, colour = body.get("step"), body.get("colour")
        if step not in {"cross", "F2L 1", "F2L 2", "F2L 3", "F2L 4", "OLL", "PLL"}:
            raise HTTPException(400, "no such step")
        if colour is not None and (not isinstance(colour, int) or isinstance(colour, bool) or not 0 <= colour < 6):
            raise HTTPException(400, "colour must be 0-5 or null")
        if jobs is not None and jobs.state(session_id) in ("queued", "reading", "decoding"):
            raise HTTPException(409, "this solve is still being decoded")
        if not (path / "moves.json").exists():
            raise HTTPException(409, "this solve has not been decoded")
        meta = json.loads((path / "session.json").read_text())
        fronts = {k: v for k, v in (meta.get("fronts") or {}).items() if k != step}
        if colour is not None:
            fronts[step] = colour
        if fronts:
            meta["fronts"] = fronts
        else:
            meta.pop("fronts", None)
        (path / "session.json").write_text(json.dumps(meta, indent=2))
        try:
            result = reanalyse(path, progress=lambda *_: None)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        (path / "moves.json").write_text(json.dumps(result, indent=2))
        return {"session": session_id, "fronts": fronts}

    @app.get("/api/sessions/{session_id}/video/{name}")
    def video(session_id: str, name: str) -> FileResponse:
        path = _session_dir(root, session_id)
        if name not in {"cam0.mp4", "cam1.mp4", "debug_cam0.mp4", "debug_cam1.mp4"}:
            raise HTTPException(404, "no such video")
        f = path / name
        if not f.is_file():
            raise HTTPException(404, "no such video")
        return FileResponse(f, media_type="video/mp4")

    if rig is not None:
        from dualcam.ui.live import add_live_routes
        from dualcam.vision.models import DEFAULT_DIR

        add_live_routes(app, rig, jobs, root, _session_dir, models_dir or DEFAULT_DIR)
    return app
