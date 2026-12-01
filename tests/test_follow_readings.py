"""The follower and the readings port against cubevision's fixtures (Apache-2.0)."""

import json
from pathlib import Path

import numpy as np
import pytest

from dualcam.vision.follow import BoxTracker, CubeFollower, Detection, FrameRef
from dualcam.vision.geometry import BoxF
from dualcam.vision.readings import (
    MotionMeter,
    ReaderOutput,
    confidence,
    readings_from_output,
    thumbnail,
)
from tests.test_geometry import boxf, float_hash, same_box

FIXTURES = Path(__file__).parent / "fixtures" / "cubevision"
FOLLOW = json.loads((FIXTURES / "follow.json").read_text())


def same(got, want):
    w = boxf(want)
    return (got is None and w is None) or (got is not None and w is not None and same_box(got, w))


@pytest.mark.parametrize("k", range(len(FOLLOW["trackers"])))
def test_tracker_matches_fixture(k):
    tracker = BoxTracker()
    for i, step in enumerate(FOLLOW["trackers"][k]):
        if step.get("reset"):
            tracker.reset()
        else:
            assert same(tracker.update(boxf(step["found"])), step["out"]), f"step {i}"
        assert same(tracker.current(), step["current"]), f"step {i} current"


class Scripted:
    """Answers from the fixture's script: per frame, what it sees whole and closer; notes every look."""

    crop_margin = 1.5

    def __init__(self, answers):
        self.answers = answers
        self.looks = []

    def look(self, looks):
        out = []
        for lk in looks:
            i = lk.frame.image
            self.looks.append((i, lk.region))
            a = self.answers[i]["zoom" if lk.region is not None else "whole"]
            out.append(None if a is None else Detection(boxf(a["box"]), a["score"]))
        return out


VIDEO = [s for s in FOLLOW["scenarios"] if s["every"] == 1 and s["mode"] == "batch"]


@pytest.mark.parametrize("s", VIDEO, ids=[s["kind"] for s in VIDEO])
def test_follower_batch_matches_fixture(s):
    frames = [FrameRef(s["width"], s["height"], i) for i in range(len(s["answers"]))]
    det = Scripted(s["answers"])
    follower = CubeFollower(det)
    boxes = []
    for i in range(0, len(frames), 8):
        boxes += follower.crop_batch(frames[i : i + 8])
    assert len(boxes) == len(s["boxes"])
    for i, (got, want) in enumerate(zip(boxes, s["boxes"], strict=True)):
        assert same(got, want), f"frame {i}: {got} want {want}"
    assert len(det.looks) == len(s["looks"])
    for (frame, region), want in zip(det.looks, s["looks"], strict=True):
        assert frame == want["frame"] and same(region, want["region"])


OUTPUTS = json.loads((FIXTURES / "outputs.json").read_text())["cases"]


@pytest.mark.parametrize("k", range(len(OUTPUTS)))
def test_readings_match_fixture(k):
    case = OUTPUTS[k]
    out = ReaderOutput(
        present=np.array(case["present"], np.float32),
        stickers=np.array(case["stickers"], np.float32),
        turning=float(np.float32(case["turning"])),
    )
    got = readings_from_output(out, case["ordered"], case["still"])
    assert [f.center for f in got] == [f["center"] for f in case["faces"]]
    for face, want in zip(got, case["faces"], strict=True):
        assert [c is None for c in face.stickers] == want["hidden"]
        cells = np.concatenate([c for c in face.stickers if c is not None])
        assert cells[:6].tolist() == np.array(want["first"], np.float32).tolist()
        assert float_hash(cells) == want["hash"]
        if want["rotation"] is None:
            assert face.rotation is None
        else:
            assert face.rotation.tolist() == np.array(want["rotation"], np.float32).tolist()


def test_fixture_covers_every_branch():
    faces = turned = together = 0
    for case in OUTPUTS:
        out = ReaderOutput(
            np.array(case["present"], np.float32),
            np.array(case["stickers"], np.float32),
            float(np.float32(case["turning"])),
        )
        got = readings_from_output(out, case["ordered"], case["still"])
        faces += len(got)
        turned += out.turning > 0.5 and not got
        together += sum(f.rotation is not None for f in got)
    assert faces > 60 and turned > 5 and together > 20


def sure() -> ReaderOutput:
    stickers = np.zeros((6, 9, 7), np.float32)
    for f in range(6):
        stickers[f, :, f] = 1.0
    return ReaderOutput(np.full(6, 0.9, np.float32), stickers, 0.1)


def test_sure_cube_reads_all_faces():
    faces = readings_from_output(sure(), True, False)
    assert [f.center for f in faces] == list(range(6))
    assert faces[2].letters() == "GGGGGGGGG"
    assert confidence(faces[0].stickers) == pytest.approx(0.02 + 0.88)


def test_turning_frame_is_read_only_when_still():
    out = sure()
    out.turning = 0.9
    assert readings_from_output(out, True, False) == []
    assert len(readings_from_output(out, True, True)) == 6


def test_reader_output_json_round_trip():
    out = sure()
    out.orientation = np.eye(3, dtype=np.float32)
    back = ReaderOutput.from_json(json.loads(json.dumps(out.to_json())))
    assert np.allclose(back.stickers, out.stickers) and np.allclose(back.orientation, np.eye(3))


def test_motion_meter():
    m = MotionMeter()
    a = np.zeros((48, 48, 3), np.uint8)
    b = np.full((48, 48, 3), 255, np.uint8)
    assert m.measure(a, 0.0) is None
    assert m.measure(a, 33.3) == pytest.approx(0.0)
    assert m.measure(b, 66.6) == pytest.approx(1.0, rel=1e-2)
    assert m.measure(None, 100.0) is None and m.measure(b, 133.0) is None
    assert thumbnail(b).shape == (24 * 24,) and thumbnail(b).max() == pytest.approx(1.0)


def test_follower_keeps_box_briefly():
    class Once:
        crop_margin = 1.5

        def __init__(self):
            self.n = 0

        def look(self, looks):
            out = []
            for _ in looks:
                out.append(Detection(BoxF(100, 100, 400, 400), 0.9) if self.n == 0 else None)
                self.n += 1
            return out

    f = CubeFollower(Once())
    boxes = f.crop_batch([FrameRef(1280, 720, None) for _ in range(12)])
    assert all(b is not None for b in boxes[:9]) and all(b is None for b in boxes[9:])


def test_follower_detect_every_reduces_looks_and_interpolates():
    class Moving:
        crop_margin = 1.5

        def __init__(self):
            self.looks = []

        def look(self, looks):
            out = []
            for lk in looks:
                i = lk.frame.image
                self.looks.append(i)
                out.append(Detection(BoxF(100.0 + i * 25.0, 100.0 + i * 10.0, 400.0, 400.0), 0.9))
            return out

    det = Moving()
    follower = CubeFollower(det, detect_every=4)
    frames = [FrameRef(1280, 720, i) for i in range(8)]
    boxes = follower.crop_batch(frames)

    assert det.looks == [0, 4]
    assert len(boxes) == 8
    assert all(b is not None for b in boxes)
    assert boxes[0].x != boxes[4].x and boxes[0].y != boxes[4].y
    for j in (1, 2, 3):
        t = j / 4.0
        assert boxes[j].x == pytest.approx(boxes[0].x + (boxes[4].x - boxes[0].x) * t)
        assert boxes[j].y == pytest.approx(boxes[0].y + (boxes[4].y - boxes[0].y) * t)
        assert boxes[j].w == pytest.approx(boxes[0].w + (boxes[4].w - boxes[0].w) * t)
        assert boxes[j].h == pytest.approx(boxes[0].h + (boxes[4].h - boxes[0].h) * t)
    for j in (5, 6, 7):
        assert boxes[j] == boxes[4]
