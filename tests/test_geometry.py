"""The geometry port against cubevision's fixtures (written by ChronoCube's TypeScript; Apache-2.0)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from dualcam.vision.geometry import BoxF, letterbox, reader_crop, square_crop, tensor, unletterbox

FIXTURES = Path(__file__).parent / "fixtures" / "cubevision"


def fixture(name):
    return json.loads((FIXTURES / name).read_text())


def float_hash(values: np.ndarray) -> int:
    h = 7
    for bits in np.asarray(values, np.float32).ravel().view(np.uint32).tolist():
        h = (h * 31 + bits) % 1_000_000_007
    return h


def byte_hash(data: bytes) -> int:
    h = 7
    for b in data:
        h = (h * 31 + b) % 1_000_000_007
    return h


def boxf(v):
    return None if v is None else BoxF(v["x"], v["y"], v["w"], v["h"])


def close(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1.0)


def same_box(a, b):
    return close(a.x, b.x) and close(a.y, b.y) and close(a.w, b.w) and close(a.h, b.h)


def rgba_to_rgb(hexdata, width, height):
    return np.frombuffer(bytes.fromhex(hexdata), np.uint8).reshape(height, width, 4)[..., :3].copy()


def frames():
    for f in fixture("geometry.json")["frames"]:
        yield f, rgba_to_rgb(f["data"], f["width"], f["height"])


@pytest.mark.parametrize("k", range(6))
def test_letterbox_matches_fixture(k):
    f, frame = list(frames())[k]
    for j, case in enumerate(f["letterboxes"]):
        what = f"{f['width']}x{f['height']} letterbox {j}"
        square, lb = letterbox(frame, 32, 0.5, boxf(case["region"]))
        assert close(lb.scale, case["scale"]), what
        assert (lb.ox, lb.oy) == (case["ox"], case["oy"]), what
        assert (lb.rx, lb.ry) == (case["rx"], case["ry"]), what
        flat = square.ravel()
        assert flat.size == 3 * 32 * 32
        assert flat[:8].tolist() == np.array(case["start"], np.float32).tolist(), what
        assert flat[1536:1544].tolist() == np.array(case["middle"], np.float32).tolist(), what
        assert float_hash(flat) == case["hash"], what
        for b in case["boxes"]:
            back = unletterbox(np.array(b["box"], np.float32), 32, lb)
            assert same_box(back, boxf(b["back"])), what


@pytest.mark.parametrize("k", range(6))
def test_crops_match_fixture(k):
    f, frame = list(frames())[k]
    for j, case in enumerate(f["crops"]):
        what = f"{f['width']}x{f['height']} crop {j}"
        boxed = boxf(case["box"])
        for margin, want in zip([1.5, 1.0], case["reader"], strict=True):
            assert same_box(reader_crop(boxed, margin), boxf(want)), what
        sq8 = square_crop(frame, boxed, 8)
        rgba8 = np.concatenate([sq8, np.full((8, 8, 1), 255, np.uint8)], axis=2)
        assert rgba8.tobytes().hex() == case["square8"], what
        sq24 = square_crop(frame, boxed, 24)
        rgba24 = np.concatenate([sq24, np.full((24, 24, 1), 255, np.uint8)], axis=2)
        assert byte_hash(rgba24.tobytes()) == case["square24"], what


def test_unreal_boxes_do_not_fail():
    frame = np.full((48, 64, 3), 200, np.uint8)
    for b in [BoxF(math.nan, 0, 10, 10), BoxF(0, 0, math.inf, 10), BoxF(0, 0, 1e9, 1e9)]:
        assert square_crop(frame, b, 8).max() == 0
    for b in [BoxF(math.nan, 0, 10, 10), BoxF(0, 0, 0, 0), BoxF(0, 0, -5, 10)]:
        sq, _ = letterbox(frame, 16, 0.5, b)
        assert np.all(sq == 0.5)


def test_tensor_planes():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 255, 0, 51
    t = tensor(rgb)
    assert t.shape == (3, 2, 2) and t.dtype == np.float32
    assert np.all(t[0] == 1.0) and np.all(t[1] == 0.0) and np.allclose(t[2], 0.2)


def _square_crop_whole_frame(frame, boxed, size):
    """square_crop as it was before slicing the sampled block: the whole frame widened to int64."""
    from dualcam.vision.geometry import FAR_TOO_LARGE, _jsr, js_round

    height, width = frame.shape[:2]
    out = np.zeros((size, size, 3), np.uint8)
    side = max(boxed.w, boxed.h)
    finite = all(math.isfinite(v) for v in (boxed.x, boxed.y, boxed.w, boxed.h))
    if not finite or abs(side) > FAR_TOO_LARGE * max(width, height):
        return out
    left = boxed.x + boxed.w / 2.0 - side / 2.0
    top = boxed.y + boxed.h / 2.0 - side / 2.0
    scale = side / size
    span = int(max(_jsr(scale), 1.0))
    n = float(span * span)
    pos = (np.arange(size, dtype=np.float64) + 0.5) * scale - span / 2.0
    offs = np.arange(span, dtype=np.float64)
    cols = np.clip(js_round(left + pos[:, None] + offs[None, :]), 0, width - 1).astype(np.int64)
    rows = np.clip(js_round(top + pos[:, None] + offs[None, :]), 0, height - 1).astype(np.int64)
    img = frame[..., :3].astype(np.int64)
    sums = img[rows].sum(axis=1)[:, cols].sum(axis=2)
    out[:] = np.rint(sums.astype(np.float64) / n).astype(np.uint8)
    return out


def test_square_crop_same_as_whole_frame_version():
    rng = np.random.default_rng(7)
    for height, width in [(48, 64), (90, 160), (37, 23)]:
        frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        boxes = [
            BoxF(-10, 5, 30, 20),  # past the left edge
            BoxF(width - 12, 3, 25, 25),  # past the right edge
            BoxF(4, -15, 20, 30),  # past the top
            BoxF(6, height - 8, 18, 22),  # past the bottom
            BoxF(-20, -20, width + 40, height + 40),  # past every edge
            BoxF(-200, -150, 30, 30),  # wholly outside, above and left
            BoxF(width + 100, height + 50, 12, 9),  # wholly outside, below and right
            BoxF(width / 3, height / 3, 0.4, 0.7),  # smaller than a pixel
        ]
        for _ in range(60):
            w, h = rng.uniform(0.5, 2.5 * width), rng.uniform(0.5, 2.5 * height)
            boxes.append(BoxF(rng.uniform(-width, 2 * width), rng.uniform(-height, 2 * height), w, h))
        for b in boxes:
            for size in (8, 24, 33):
                assert np.array_equal(square_crop(frame, b, size), _square_crop_whole_frame(frame, b, size)), (b, size)
