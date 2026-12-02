"""Why a solve could not be followed, in the cuber's words, from what was recorded and decoded: each camera's frame
rate and how often it saw the cube and read its faces, a scramble not done as written, and where the moves were lost
with what the cameras saw around then."""

from __future__ import annotations

import json
from pathlib import Path

LOW_FPS = 20.0  # below this, fast turns fall between frames
LOW_READ = 50.0  # % of frames with a face read
LOW_FOUND = 80.0  # % of frames with the cube found
THIN = 1.0  # faces read per frame around where the moves were lost


def _fps(session: Path) -> dict[str, float]:
    p = session / "timestamps.csv"
    if not p.exists():
        return {}
    times: dict[str, list[float]] = {}
    for line in p.read_text().splitlines()[1:]:
        parts = line.split(",")
        if len(parts) >= 3:
            times.setdefault(parts[0], []).append(float(parts[2]))
    return {c: (len(t) - 1) / ((t[-1] - t[0]) / 1000) for c, t in times.items() if len(t) > 2 and t[-1] > t[0]}


def why_not_followed(session: Path, decoded: dict) -> list[str]:
    """Reasons, most telling first; empty when nothing stands out."""
    meta = json.loads((session / "session.json").read_text())
    names = {str(c["id"]): c["name"] for c in meta.get("cameras", [])}
    out: list[str] = []
    if decoded.get("scramble_mismatch"):
        out.append(
            "The cube at the start did not match the written scramble (a turn missed or reversed while scrambling)."
        )
    if len(names) < 2:
        out.append("Only one camera recorded this solve: faces the other camera would see were never read.")
    for c, fps in sorted(_fps(session).items()):
        if fps < LOW_FPS:
            out.append(
                f"{names.get(c, 'Camera ' + c)} recorded only {fps:.0f} frames a second (frames dropped): fast turns "
                "fall between frames."
            )
    cov_path = session / "coverage.json"
    if cov_path.exists():
        for c, v in sorted(json.loads(cov_path.read_text()).get("cameras", {}).items()):
            name = names.get(c, "Camera " + c)
            if v.get("cube_found_pct", 100) < LOW_FOUND:
                lost = 100 - v["cube_found_pct"]
                out.append(f"{name} lost the cube in {lost:.0f}% of frames (out of view or hidden).")
            elif v.get("usable_pct", 100) < LOW_READ:
                out.append(
                    f"{name} could read the cube's faces in only {v['usable_pct']:.0f}% of frames (hands covering it, "
                    "a steep angle or poor light)."
                )
    solve = next((p for p in decoded.get("parts", []) if p.get("name") == "solve"), None)
    timer = meta.get("timer") or {}
    if solve and solve.get("gaps"):
        gap = float(solve["gaps"][0])
        since = (gap - float(timer["start"])) / 1000 if "start" in timer else None
        when = f"about {since:.1f} s into the solve" if since is not None and since >= 0 else "partway through"
        thin = _faces_around(session, gap)
        detail = ""
        if thin is not None and thin < THIN:
            detail = f": around then the cameras read under one face per frame ({thin:.2f})"
        out.append(
            f"The moves could not be followed through {when}{detail}; the moves before and after it do not join up."
        )
    if solve and solve.get("agreement") is not None and solve["agreement"] < 0.6:
        out.append(
            f"The best moves found match only {solve['agreement'] * 100:.0f}% of what the cameras saw "
            "(a followed solve is usually 75% or more)."
        )
    return out


def _faces_around(session: Path, t: float, window: float = 1500.0) -> float | None:
    p = session / "readings.jsonl"
    if not p.exists():
        return None
    n = faces = 0
    with p.open() as f:
        for line in f:
            r = json.loads(line)
            if abs(r["t"] - t) <= window:
                n += 1
                faces += len(r.get("faces") or [])
    return faces / n if n else None
