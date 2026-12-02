"""`dualcam read <session>`: every frame of both videos through the detector and the reader.

Writes into the session folder:
  readings.jsonl   one line per frame per camera, sorted by time: cam, frame, t (ms, session clock), crop (the reader's
                   square, x y w h in frame pixels, or null), motion and still, out (the reader's raw outputs),
                   flipped (raw outputs of the mirrored crop, for the first frames only: the mirror test needs the
                   scrambled state, made in the decoder), faces (the faces read, cubevision's thresholds applied)
  debug_camN.mp4   each frame with the square read and the faces read drawn on it
  coverage.json    what each camera saw (see coverage.py)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dualcam.capture.recorder import load_timestamps
from dualcam.vision.coverage import coverage
from dualcam.vision.follow import CubeFollower, FrameRef
from dualcam.vision.geometry import BoxF, square_crop
from dualcam.vision.infer import BATCH, OnnxDetector, OnnxReader
from dualcam.vision.readings import (
    COLOURS,
    MOTION,
    STILL_TURNING,
    FaceReading,
    MotionMeter,
    ReaderOutput,
    readings_from_output,
)

# BGR, for the debug pictures
BGR = {
    "W": (255, 255, 255),
    "R": (40, 40, 220),
    "G": (40, 170, 40),
    "Y": (40, 230, 230),
    "O": (0, 140, 255),
    "B": (220, 90, 20),
    ".": (70, 70, 70),
}


def _draw(
    image: np.ndarray,
    crop: BoxF | None,
    faces: list[FaceReading],
    t: float,
    motion: float | None,
    turning: float | None,
) -> np.ndarray:
    import cv2

    out = image.copy()
    if crop is not None:
        p0 = (int(round(crop.x)), int(round(crop.y)))
        p1 = (int(round(crop.x + crop.w)), int(round(crop.y + crop.h)))
        cv2.rectangle(out, p0, p1, (0, 220, 255), 2)
    cell, gap = 14, 8
    for i, f in enumerate(faces):
        x0, y0 = 10 + i * (3 * cell + gap), 40
        letters = f.letters()
        for k, ch in enumerate(letters):
            r, c = divmod(k, 3)
            cv2.rectangle(
                out, (x0 + c * cell, y0 + r * cell), (x0 + (c + 1) * cell - 2, y0 + (r + 1) * cell - 2), BGR[ch], -1
            )
        cv2.putText(
            out,
            "URFDLB"[f.center],
            (x0 + cell, y0 + 3 * cell + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    text = f"t {t / 1000:6.2f}s"
    if motion is not None:
        text += f"  motion {motion:.3f}"
    if turning is not None and turning > 0.5:
        text += "  TURNING"
    if crop is None:
        text += "  no cube"
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _flush_reads(
    reader: OnnxReader,
    pending: list[tuple[int, np.ndarray, bool]],
    outs: list[ReaderOutput | None],
    flips: list[ReaderOutput | None],
) -> ReaderOutput:
    """Run `reader.read` on queued non-skipped crops (plus any mirrored copies) and store results."""
    straight_crops = [c for _, c, _ in pending]
    flip_indices = [idx for idx, _, need_flip in pending if need_flip]
    flip_crops = [np.ascontiguousarray(c[:, ::-1]) for _, c, need_flip in pending if need_flip]
    read_outs = reader.read(straight_crops + flip_crops)
    straight = read_outs[: len(pending)]
    flipped = read_outs[len(pending) :]
    for (idx, _, _), o in zip(pending, straight, strict=True):
        outs[idx] = o
    for idx, f in zip(flip_indices, flipped, strict=True):
        flips[idx] = f
    pending.clear()
    return straight[-1]


def read_camera(
    video: Path,
    cam_id: int,
    t_ms: np.ndarray,
    detector: OnnxDetector,
    reader: OnnxReader,
    mirror_frames: int = 0,
    debug: Path | None = None,
    progress: Callable[[str], None] = print,
    on_frames: Callable[[int], None] | None = None,
    keep: Callable[[int, float], bool] | None = None,
) -> list[dict]:
    """One camera's video → one record per frame read. The first `mirror_frames` frames with a cube are also read
    mirrored. `keep(k, t_ms)`: whether to read frame k (the others are stepped over, not decoded into a picture)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    follower = CubeFollower(detector, track_hint=True, detect_every=4)
    chunk_limit = BATCH * follower.detect_every
    meter = MotionMeter()
    writer = None
    records: list[dict] = []
    flips_left = mirror_frames
    last_out: ReaderOutput | None = None
    skips = 0
    k = 0
    start = time.perf_counter()
    while True:
        chunk_rgb, chunk_k = [], []
        chunk_bgr = [] if debug is not None else None
        while len(chunk_rgb) < chunk_limit and k < len(t_ms):
            if keep is not None and not keep(k, float(t_ms[k])):
                if not cap.grab():
                    k = len(t_ms)
                    break
                k += 1
                continue
            ok, image = cap.read()
            if not ok:
                k = len(t_ms)
                break
            chunk_rgb.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if chunk_bgr is not None:
                chunk_bgr.append(image)
            chunk_k.append(k)
            k += 1
        if not chunk_rgb:
            break
        refs = [FrameRef(im.shape[1], im.shape[0], im) for im in chunk_rgb]
        crops_at = follower.crop_batch(refs)
        crops = [
            None if c is None else square_crop(im, c, reader.size) for im, c in zip(chunk_rgb, crops_at, strict=True)
        ]
        motions = [meter.measure(crop, float(t_ms[chunk_k[i]])) for i, crop in enumerate(crops)]
        outs: list[ReaderOutput | None] = [None] * len(crops)
        flips: list[ReaderOutput | None] = [None] * len(crops)
        pending: list[tuple[int, np.ndarray, bool]] = []
        reuse: list[tuple[int, int | None]] = []  # (i, source index in chunk, or None for prev chunk's last_out)
        prev_idx: int | None = None
        has_prev = last_out is not None and last_out.turning <= STILL_TURNING
        for i, (crop, motion) in enumerate(zip(crops, motions, strict=True)):
            if crop is None:
                prev_idx = None
                has_prev = False
                skips = 0
                continue
            # a still frame (by the same test as the readings) reuses the reading before it, at most 6 in a row
            if flips_left == 0 and motion is not None and motion <= MOTION and has_prev and skips < 6:
                reuse.append((i, prev_idx))
                skips += 1
                continue
            need_flip = flips_left > 0
            if need_flip:
                flips_left -= 1
            pending.append((i, crop, need_flip))
            prev_idx = i
            has_prev = True
            skips = 0
        if pending:
            _flush_reads(reader, pending, outs, flips)
        for i, src in reuse:
            outs[i] = last_out if src is None else outs[src]
        last_out = outs[-1] if outs else last_out
        for i, (boxed, motion, out, flip) in enumerate(zip(crops_at, motions, outs, flips, strict=True)):
            t = float(t_ms[chunk_k[i]])
            still = None if motion is None else bool(motion <= MOTION and (out is None or out.turning <= STILL_TURNING))
            # cubevision's reader thresholds take `still` as the motion alone (read.rs: motion <= MOTION)
            faces = (
                []
                if out is None
                else readings_from_output(out, reader.ordered, motion is not None and motion <= MOTION)
            )
            rec = {
                "cam": cam_id,
                "frame": chunk_k[i],
                "t": round(t, 3),
                "crop": None if boxed is None else [round(v, 2) for v in boxed.as_list()],
                "motion": None if motion is None else round(motion, 5),
                "still": still,
                "out": None if out is None else out.to_json(),
                "faces": [f.to_json() for f in faces],
            }
            if flip is not None:
                rec["flipped"] = flip.to_json()
            records.append(rec)
            if chunk_bgr is not None:
                pic = _draw(chunk_bgr[i], boxed, faces, t, motion, None if out is None else out.turning)
                if writer is None:
                    h, w = pic.shape[:2]
                    writer = cv2.VideoWriter(str(debug), cv2.VideoWriter_fourcc(*"avc1"), 30, (w, h))
                writer.write(pic)
        if on_frames is not None:
            on_frames(k)
        if k % (BATCH * 25) == 0:
            progress(f"    cam{cam_id}: {k}/{len(t_ms)} frames, {k / (time.perf_counter() - start):.1f} fps")
    cap.release()
    if writer is not None:
        writer.release()
    elapsed = time.perf_counter() - start
    progress(f"    cam{cam_id}: {k} frames in {elapsed:.1f} s ({k / elapsed:.1f} fps)")
    return records


# During a timed solve the reader looks at every SOLVE_EVERY-th frame (2: 15 fps of a 30 fps video)
SOLVE_EVERY = 2


def read_session(
    session: Path,
    model_dir: Path,
    device: str = "auto",
    debug: bool = True,
    mirror_frames: int = 0,
    window_ms: float = 250.0,
    progress: Callable[[str], None] = print,
    parallel: bool = False,
    models: list[tuple[OnnxDetector, OnnxReader]] | None = None,
) -> dict:
    """Both cameras' videos through the models (sequentially reusing one model pair by default, or in parallel)."""
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from dualcam.progress import READ_SHARE, Progress

    meta = json.loads((session / "session.json").read_text())
    stamps = load_timestamps(session)
    cams = meta["cameras"]
    bar = Progress(session, "reading", 0.0, READ_SHARE)
    total = sum(len(stamps.get(c["id"], [])) for c in cams) or 1
    done = {c["id"]: 0 for c in cams}
    lock = threading.Lock()
    if models is None:
        bar.update(0.0, "loading the models", force=True)
    timer = meta.get("timer") or {}
    keep = None
    if "start" in timer:
        # Timed in the app: the solve (from a little before the timer starts) at half rate, 15 fps (every 2nd and
        # every 3rd frame decoded a solve exactly as every frame did, docs/analysis.md); before it, a frame in four
        # (enough to see the scrambled cube and find the hold)
        from_ms = float(timer["start"]) - 1500.0
        keep = lambda k, t: k % SOLVE_EVERY == 0 if t >= from_ms else k % 4 == 0  # noqa: E731
    if parallel:
        workers = len(cams)
        threads = max(1, (os.cpu_count() or 4) // workers)
        used: list[tuple[OnnxDetector, OnnxReader]] = list(models) if models is not None else []
        shared: tuple[OnnxDetector, OnnxReader] | None = None
    else:
        threads = max(1, os.cpu_count() or 4)
        shared = (
            models[0]
            if models
            else (
                OnnxDetector(model_dir, "cpu" if device == "auto" else device, threads),
                OnnxReader(model_dir, device, threads),
            )
        )
        used = [shared]

    def one(idx_cam: tuple[int, dict]) -> list[dict]:
        i, cam = idx_cam
        cid = cam["id"]
        if shared is not None:
            detector, reader = shared
        elif models is not None and i < len(models):
            detector, reader = models[i]
        else:
            detector = OnnxDetector(model_dir, "cpu" if device == "auto" else device, threads)
            reader = OnnxReader(model_dir, device, threads)
            used.append((detector, reader))
        progress(f"  reading cam{cid} ({cam['name']})")

        def on_frames(k: int) -> None:
            with lock:
                done[cid] = k
                bar.update(sum(done.values()) / total, " · ".join(f"camera {c}: {n} frames" for c, n in done.items()))

        return read_camera(
            session / cam["file"],
            cid,
            stamps.get(cid, np.empty(0)),
            detector,
            reader,
            mirror_frames,
            session / f"debug_cam{cid}.mp4" if debug else None,
            progress,
            on_frames,
            keep,
        )

    if parallel:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = [r for part in pool.map(one, enumerate(cams)) for r in part]
    else:
        records = [r for idx_cam in enumerate(cams) for r in one(idx_cam)]
    records.sort(key=lambda r: (r["t"], r["cam"]))
    with (session / "readings.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    report = coverage(records, window_ms)
    report["names"] = {c["id"]: c["name"] for c in cams}
    detector, reader = used[0]
    report["providers"] = {
        "detector": detector.session.get_providers()[0],
        "reader": reader.session.get_providers()[0],
        "fell_back": {
            f"{k} {i}": s.fell_back
            for i, (d, r) in enumerate(used)
            for k, s in (("detector", d.session), ("reader", r.session))
            if s.fell_back
        },
    }
    (session / "coverage.json").write_text(json.dumps(report, indent=2))
    return report


def load_readings(session: Path) -> list[dict]:
    with (session / "readings.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


__all__ = ["read_session", "read_camera", "load_readings", "COLOURS"]
