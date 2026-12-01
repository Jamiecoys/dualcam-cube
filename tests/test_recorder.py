import json
import time

import cv2  # noqa: F401  (load OpenCV before timing-sensitive threads start)
import numpy as np
import pytest

from dualcam.capture.camera import CameraThread
from dualcam.capture.devices import CameraInfo, resolve
from dualcam.capture.recorder import CameraMeta, Recording, load_timestamps, validate_scramble
from dualcam.capture.report import session_report


class FakeSource:
    """Synthetic frames at ~fps: a bright square that jumps every `period` frames (visible motion)."""

    def __init__(self, fps: float, delay_s: float = 0.0, size=(160, 90)):
        self.dt = 1 / fps
        self.n = 0
        self.size = size
        self.released = False
        self.start = time.monotonic()

    def read(self):
        target = self.start + self.n * self.dt
        time.sleep(max(0.0, target - time.monotonic()))
        w, h = self.size
        img = np.zeros((h, w, 3), np.uint8)
        phase = int(((time.monotonic() - self.start) * 3) % 4)  # moves 3 times a second, same for both cameras
        img[10:50, 10 + phase * 30 : 50 + phase * 30] = 255
        self.n += 1
        return True, img

    def release(self):
        self.released = True


@pytest.mark.parametrize("good", ["R U R' U'", "Rw2 r' M E S x y' z2", "F2 B2 L D' U2", "R U’ F"])
def test_validate_scramble_accepts(good):
    assert validate_scramble(good)


@pytest.mark.parametrize("bad", ["R Q", "R3", "rm -rf /", "U''"])
def test_validate_scramble_rejects(bad):
    with pytest.raises(ValueError):
        validate_scramble(bad)


def test_resolve_by_index_and_name():
    cams = [CameraInfo("FaceTime HD Camera", "a", "x"), CameraInfo("Jamie's iPhone Camera", "b", "y")]
    assert resolve("1", cams) == 1
    assert resolve("iphone", cams) == 1
    assert resolve("FACETIME", cams) == 0
    with pytest.raises(ValueError):
        resolve("camera", cams)


def test_camera_thread_keeps_latest_and_feeds_sink():
    src = FakeSource(fps=100)
    cam = CameraThread(0, src).start()
    got = []
    cam.attach(got.append)
    time.sleep(0.2)
    cam.attach(None)
    n = len(got)
    time.sleep(0.05)
    cam.stop()
    assert n > 5 and len(got) == n
    assert [f.seq for f in got] == list(range(got[0].seq, got[0].seq + n))
    assert all(b.t_ns > a.t_ns for a, b in zip(got, got[1:], strict=False))
    assert cam.latest().seq >= got[-1].seq
    assert src.released


def test_recording_writes_session(tmp_path):
    cams = [CameraThread(0, FakeSource(30), "fake A").start(), CameraThread(1, FakeSource(24), "fake B").start()]
    rec = Recording(
        dir=tmp_path,
        scramble="R U",
        cameras=[CameraMeta(0, 0, "fake A"), CameraMeta(1, 1, "fake B")],
        nominal_fps=30,
        requested_size=(160, 90),
    )
    for c in cams:
        c.attach(rec.sink(c.cam_id))
    time.sleep(3.0)
    for c in cams:
        c.attach(None)
        c.stop()
    meta = rec.finish()

    assert (tmp_path / "cam0.mp4").stat().st_size > 0 and (tmp_path / "cam1.mp4").exists()
    assert json.loads((tmp_path / "session.json").read_text())["scramble"] == "R U"
    stamps = load_timestamps(tmp_path)
    for cam in meta["cameras"]:
        assert cam["frames"] == len(stamps[cam["id"]])
        assert cam["dropped_by_camera_seq"] == 0
        assert np.all(np.diff(stamps[cam["id"]]) > 0)
    report = session_report(tmp_path)
    assert report["cameras"][0]["fps"] == pytest.approx(30, rel=0.15)
    assert report["cameras"][1]["fps"] == pytest.approx(24, rel=0.15)
    for c in report["cameras"].values():
        assert c["video_frames"] == c["frames"]
    # both fake cameras show the same motion at the same time: lag near zero
    assert report["pair"]["lag_ms"] is not None and abs(report["pair"]["lag_ms"]) < 25, report
