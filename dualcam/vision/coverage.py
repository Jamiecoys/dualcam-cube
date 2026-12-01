"""What each camera saw in a session's readings: how often it found the cube, how often it read something usable,
which faces it read, and coverage: the share of time windows in which each face was read by at least one camera."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from dualcam.vision.readings import FACES


def coverage(records: list[dict], window_ms: float = 250.0) -> dict:
    by_cam: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_cam[r["cam"]].append(r)
    cams = sorted(by_cam)
    report: dict = {"window_ms": window_ms, "cameras": {}}
    for c in cams:
        rs = by_cam[c]
        n = len(rs)
        found = sum(r["crop"] is not None for r in rs)
        usable = sum(bool(r["faces"]) for r in rs)
        per_face = [sum(any(f["center"] == k for f in r["faces"]) for r in rs) for k in range(6)]
        report["cameras"][c] = {
            "frames": n,
            "cube_found_pct": 100 * found / n if n else 0.0,
            "usable_pct": 100 * usable / n if n else 0.0,
            "face_frames_pct": {FACES[k]: 100 * per_face[k] / n if n else 0.0 for k in range(6)},
            "faces_per_usable_frame": (sum(len(r["faces"]) for r in rs) / usable) if usable else 0.0,
        }
    # The span where at least one camera found the cube
    found_t = [r["t"] for r in records if r["crop"] is not None]
    if not found_t:
        report["span_ms"] = [0.0, 0.0]
        report["windows"] = 0
        return report
    lo, hi = min(found_t), max(found_t)
    n_win = max(1, int(np.ceil((hi - lo + 1e-9) / window_ms)))
    seen = {c: np.zeros((n_win, 6), bool) for c in cams}
    for r in records:
        if not (lo <= r["t"] <= hi):
            continue
        w = min(n_win - 1, int((r["t"] - lo) // window_ms))
        for f in r["faces"]:
            seen[r["cam"]][w, f["center"]] = True
    either = np.zeros((n_win, 6), bool)
    for c in cams:
        either |= seen[c]
    pct = lambda a: {FACES[k]: float(100 * a[:, k].mean()) for k in range(6)}  # noqa: E731
    report["span_ms"] = [lo, hi]
    report["windows"] = n_win
    report["coverage_pct"] = {f"cam{c}": pct(seen[c]) for c in cams}
    report["coverage_pct"]["either"] = pct(either)
    if len(cams) >= 2:
        a, b = cams[0], cams[1]
        report["coverage_pct"][f"cam{b}_only"] = pct(seen[b] & ~seen[a])
    # Windows in which at least k distinct faces were read (by either camera)
    distinct = either.sum(axis=1)
    report["windows_with_faces_pct"] = {k: float(100 * (distinct >= k).mean()) for k in range(1, 7)}
    return report


def format_coverage(report: dict) -> str:
    lines = []
    for c, s in report["cameras"].items():
        faces = " ".join(f"{k} {v:4.0f}%" for k, v in s["face_frames_pct"].items())
        lines.append(
            f"  cam{c}: {s['frames']} frames, cube found {s['cube_found_pct']:.0f}%, usable {s['usable_pct']:.0f}% "
            f"({s['faces_per_usable_frame']:.1f} faces per usable frame)"
        )
        lines.append(f"    frames reading each face: {faces}")
    if report.get("windows"):
        lo, hi = report["span_ms"]
        lines.append(
            f"  coverage: {report['windows']} windows of {report['window_ms']:.0f} ms over "
            f"{lo / 1000:.1f}–{hi / 1000:.1f} s (face read at least once in the window)"
        )
        lines.append("              " + "  ".join(f"{f:>5s}" for f in FACES))
        for name, row in report["coverage_pct"].items():
            lines.append(f"    {name:>9s} " + "  ".join(f"{row[f]:4.0f}%" for f in FACES))
        w = report["windows_with_faces_pct"]
        lines.append("    windows with ≥k faces (either camera): " + ", ".join(f"≥{k}: {v:.0f}%" for k, v in w.items()))
    else:
        lines.append("  coverage: no cube found by either camera")
    return "\n".join(lines)
