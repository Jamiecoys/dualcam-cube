import json
from pathlib import Path

import numpy as np
import pytest

from dualcam.vision import models as m
from dualcam.vision.coverage import coverage, format_coverage
from dualcam.vision.follow import FrameRef, Look

FIXTURES = Path(__file__).parent / "fixtures" / "cubevision"
real = pytest.mark.skipif(not (m.DEFAULT_DIR / "cube-reader.json").exists(), reason="models not downloaded")


def fixed_input(size: int) -> np.ndarray:
    """cubevision's fixed test input: plane c, row y, column i = ((i + y + c) % size) / (size − 1)."""
    c, y, i = np.meshgrid(np.arange(3), np.arange(size), np.arange(size), indexing="ij")
    return (((i + y + c) % size) / (size - 1)).astype(np.float32)


@real
def test_models_match_cubevision_reference():
    """Outputs of onnxruntime 1.31 in Python on a fixed input (cubevision's reference.json), fp32 on the CPU."""
    from dualcam.vision.infer import OnnxDetector, OnnxReader, _batched

    ref = json.loads((FIXTURES / "reference.json").read_text())
    det = OnnxDetector(m.DEFAULT_DIR, "cpu")
    boxed, score = _batched(det.session, det.meta.input, [fixed_input(320)], 0.5)
    assert np.abs(boxed[0] - ref["box"]).max() < 1e-4
    assert abs(score[0][0] - ref["score"][0]) < 1e-4
    out = OnnxReader(m.DEFAULT_DIR, "cpu").run([fixed_input(224)])[0]
    assert np.abs(out.present - ref["present"]).max() < 1e-4
    assert np.abs(out.stickers.ravel() - ref["stickers"]).max() < 1e-4
    assert abs(out.turning - ref["turning"][0]) < 1e-4
    assert np.abs(out.orientation.ravel() - ref["orientation"]).max() < 1e-4


@real
def test_batch_reads_as_one_by_one():
    from dualcam.vision.infer import OnnxReader

    reader = OnnxReader(m.DEFAULT_DIR, "cpu")
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(10)]
    together = reader.read(crops)
    for crop, t in zip(crops, together, strict=True):
        alone = reader.read([crop])[0]
        assert np.abs(alone.stickers - t.stickers).max() < 1e-4


@real
def test_black_frame_shows_no_cube():
    from dualcam.vision.infer import OnnxDetector

    det = OnnxDetector(m.DEFAULT_DIR, "cpu")
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert det.look([Look(FrameRef(1280, 720, frame), None)]) == [None]


def rec(cam, t, faces, crop=True):
    return {"cam": cam, "t": t, "crop": [0, 0, 1, 1] if crop else None, "faces": [{"center": f} for f in faces]}


def test_coverage_counts_windows_and_union():
    records = []
    # 1 s; cam0 sees U F every frame of the first half; cam1 sees B all along, D only in the second half
    for k in range(30):
        t = k * 1000 / 30
        records.append(rec(0, t, [0, 2] if t < 500 else []))
        records.append(rec(1, t, [5] + ([3] if t >= 500 else [])))
    r = coverage(records, window_ms=250)
    assert r["windows"] == 4
    assert r["coverage_pct"]["cam0"]["U"] == 50 and r["coverage_pct"]["cam0"]["B"] == 0
    assert r["coverage_pct"]["either"]["B"] == 100 and r["coverage_pct"]["either"]["D"] == 50
    assert r["coverage_pct"]["cam1_only"]["U"] == 0 and r["coverage_pct"]["cam1_only"]["B"] == 100
    assert r["cameras"][0]["usable_pct"] == 50
    assert r["windows_with_faces_pct"][1] == 100 and r["windows_with_faces_pct"][4] == 0
    assert "coverage" in format_coverage(r)


def test_coverage_without_cube():
    r = coverage([rec(0, 0.0, [], crop=False)])
    assert r["windows"] == 0 and "no cube" in format_coverage(r)


SESSION = Path("data/sessions/20261201-161604")


@real
@pytest.mark.skipif(not (SESSION / "cam0.mp4").exists(), reason="no recorded session here")
def test_reading_only_some_frames_keeps_their_numbers_and_times():
    from dualcam.capture.recorder import load_timestamps
    from dualcam.vision.infer import OnnxDetector, OnnxReader
    from dualcam.vision.read_session import read_camera

    ts = load_timestamps(SESSION)[0][:200]
    recs = read_camera(
        SESSION / "cam0.mp4",
        0,
        ts,
        OnnxDetector(m.DEFAULT_DIR, "cpu"),
        OnnxReader(m.DEFAULT_DIR, "cpu"),
        progress=lambda s: None,
        keep=lambda k, t: k >= 150 or k % 4 == 0,
    )
    frames = [r["frame"] for r in recs]
    assert frames == list(range(0, 150, 4)) + list(range(150, 200))
    assert all(abs(r["t"] - ts[r["frame"]]) < 1e-3 for r in recs)
