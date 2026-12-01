"""What a recording measured: each camera's real frame rate and jitter, and the lag between the cameras, read back
from the session's files (so it can be run again on any session)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dualcam.capture import sync
from dualcam.capture.recorder import load_timestamps

THUMB = (64, 36)


def video_thumbnails(path: Path) -> np.ndarray:
    """Every frame of a video as a small grey thumbnail (0..1)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    thumbs = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        thumbs.append(cv2.resize(grey, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32) / 255)
    cap.release()
    return np.array(thumbs)


def session_report(session: Path) -> dict:
    meta = json.loads((session / "session.json").read_text())
    stamps = load_timestamps(session)
    report: dict = {"session": str(session), "cameras": {}}
    signals = {}
    for cam in meta["cameras"]:
        cid = cam["id"]
        t = stamps.get(cid, np.empty(0))
        thumbs = video_thumbnails(session / cam["file"])
        entry = {"name": cam["name"], **sync.frame_stats(t).as_dict(), "video_frames": len(thumbs)}
        if len(thumbs) != len(t):
            entry["warning"] = f"video has {len(thumbs)} frames, timestamps.csv {len(t)}"
        n = min(len(thumbs), len(t))
        signals[cid] = sync.motion_signal(thumbs[:n], t[:n])
        report["cameras"][cid] = entry
    ids = sorted(signals)
    if len(ids) >= 2:
        a, b = ids[0], ids[1]
        off = sync.nearest_offsets(stamps[a], stamps[b])
        lag = sync.estimate_lag(*signals[a], *signals[b])
        windows = [w.lag_ms for w in sync.windowed_lags(*signals[a], *signals[b])]
        report["pair"] = {
            "a": a,
            "b": b,
            "nearest_frame_offset_p50_ms": float(np.median(off)) if off.size else None,
            "nearest_frame_offset_max_ms": float(off.max()) if off.size else None,
            "lag_ms": None if lag is None else round(lag.lag_ms, 1),
            "lag_correlation": None if lag is None else round(lag.correlation, 3),
            # The lag in each 5 s window with enough shared motion: its spread is what is left after correcting
            "window_lags_ms": [round(w, 1) for w in windows],
        }
        if lag is not None and lag.correlation >= 0.3:
            report["pair"]["residual_skew_ms"] = round(max((abs(w - lag.lag_ms) for w in windows), default=0.0), 1)
    (session / "report.json").write_text(json.dumps(report, indent=2))
    return report


def format_report(report: dict) -> str:
    lines = [f"session {report['session']}"]
    for cid, c in report["cameras"].items():
        lines.append(
            f"  cam{cid} {c['name']}: {c['frames']} frames in {c['duration_ms'] / 1000:.1f} s = {c['fps']:.2f} fps; "
            f"interval p50 {c['interval_p50_ms']:.1f} ms, p95 {c['interval_p95_ms']:.1f}, "
            f"max {c['interval_max_ms']:.1f}; {c['long_gaps']} long gaps"
        )
        if "warning" in c:
            lines.append(f"    WARNING: {c['warning']}")
    p = report.get("pair")
    if p:
        lines.append(
            f"  sampling phase cam{p['a']}↔cam{p['b']}: nearest frame p50 {p['nearest_frame_offset_p50_ms']:.1f} ms, "
            f"max {p['nearest_frame_offset_max_ms']:.1f} ms"
        )
        if p["lag_ms"] is None:
            lines.append("  lag: not measurable (too short, or no motion seen by both cameras)")
        else:
            trust = "ok" if p["lag_correlation"] >= 0.3 else "LOW correlation: not trustworthy"
            verdict = "under 50 ms ✓" if abs(p["lag_ms"]) < 50 else "OVER 50 ms"
            lines.append(
                f"  skew: cam{p['b']} timestamps are {p['lag_ms']:+.1f} ms vs cam{p['a']} for the same motion "
                f"(correlation {p['lag_correlation']:.2f}, {trust}) → raw {verdict}"
            )
            w = p["window_lags_ms"]
            if w:
                lines.append(
                    f"  lag per 5 s window ({len(w)} usable): min {min(w):+.1f}, median {float(np.median(w)):+.1f}, "
                    f"max {max(w):+.1f} ms"
                )
            if "residual_skew_ms" in p:
                ok = "under 50 ms ✓" if p["residual_skew_ms"] < 50 else "OVER 50 ms"
                lines.append(
                    f"  after subtracting {p['lag_ms']:+.1f} ms from cam{p['b']}: worst window off by "
                    f"{p['residual_skew_ms']:.1f} ms → {ok}"
                )
    return "\n".join(lines)
