"""Camera-timed practice routes with simulated cameras: start / state / stop, the camera picked, busy while a solve
records, no cameras, clip names that cannot leave their folder, and the clip of an attempt."""

import time

import cv2  # noqa: F401  (load OpenCV before the camera threads start)
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dualcam.analysis.library import add_practice, clip_dir, clip_name, clip_path, read_practice
from dualcam.capture.rig import Rig
from dualcam.ui.jobs import Jobs
from dualcam.ui.practice_watch import Clip, pick_camera
from dualcam.ui.server import create_app
from tests.test_recorder import FakeSource


@pytest.fixture
def app(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    rig = Rig([("Camo Camera", 0, lambda: FakeSource(30)), ("FaceTime HD Camera", 1, lambda: FakeSource(30))], root)
    jobs = Jobs(run=lambda step, s: True)
    # no models in this folder: the watch says so and stops, the page falls back to the spacebar
    client = TestClient(create_app(root, rig, jobs, models_dir=tmp_path / "no-models"))
    time.sleep(0.3)
    yield client, rig, root
    client.post("/api/live/practice/stop")
    rig.close()


def test_the_mac_camera_is_picked_and_a_missing_reader_stops_the_watch(app):
    client, rig, _ = app
    assert client.get("/api/live/practice/state").json() == {"state": "idle", "camera": "FaceTime HD Camera"}
    r = client.post("/api/live/practice/start", json={"kind": "OLL", "case": "T 1", "auf": "U"})
    assert r.status_code == 200 and r.json()["camera"] == "FaceTime HD Camera" and r.json()["setup"]
    for _ in range(50):
        st = client.get("/api/live/practice/state").json()
        if st["state"] == "stopped":
            break
        time.sleep(0.05)
    assert st["state"] == "stopped" and "reader" in st["reason"] and st["clip"] is None
    assert client.post("/api/live/practice/stop").json() == {"state": "idle"}
    assert client.get("/api/live/practice/state").json()["state"] == "idle"


def test_bad_starts(app):
    client, rig, _ = app
    assert client.post("/api/live/practice/start", json={"kind": "PLL", "case": "nope"}).status_code == 404
    assert client.post("/api/live/practice/start", json={"kind": "PLL", "case": "T", "auf": "R"}).status_code == 400
    rig.take = object()  # a solve recording
    try:
        assert client.post("/api/live/practice/start", json={"kind": "PLL", "case": "T"}).status_code == 409
    finally:
        rig.take = None


def test_no_cameras(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    client = TestClient(create_app(root))  # the app started without cameras: no live routes, the page uses space
    assert client.post("/api/live/practice/start", json={"kind": "PLL", "case": "T"}).status_code == 404
    rig = Rig([], root)
    client = TestClient(create_app(root, rig, Jobs(run=lambda step, s: True), models_dir=tmp_path))
    r = client.post("/api/live/practice/start", json={"kind": "PLL", "case": "T"})
    assert r.status_code == 404 and r.json()["detail"] == "no camera"
    assert client.get("/api/live/practice/state").json() == {"state": "idle", "camera": None}


def test_pick_camera_falls_back_to_the_first_live_one():
    class Cam:
        def __init__(self, name, live):
            self.name, self.live = name, live

        def latest(self):
            return object() if self.live else None

    assert pick_camera([Cam("A", True), Cam("FaceTime HD", False)]).name == "A"
    assert pick_camera([Cam("A", True), Cam("FaceTime HD", True)]).name == "FaceTime HD"
    assert pick_camera([Cam("A", False)]) is None


def test_clip_names_stay_in_their_folder(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    assert clip_name("20261202-120000", "pll", "T") == "20261202-120000-PLL-T.mp4"
    assert clip_name("20261202-120000", "OLL", "Dot 1") == "20261202-120000-OLL-Dot_1.mp4"
    with pytest.raises(ValueError):
        clip_name("../../x", "OLL", "T 1")
    clip_dir(root).mkdir()
    (clip_dir(root) / "20261202-120000-PLL-T.mp4").write_bytes(b"x")
    (tmp_path / "secret.mp4").write_bytes(b"x")
    assert clip_path(root, "20261202-120000-PLL-T.mp4") is not None
    for bad in (
        "../secret.mp4",
        "..%2Fsecret.mp4",
        "20261202-120000-PLL-../T.mp4",
        "x.mp4",
        "20261202-120000-PLL-T.mov",
    ):
        assert clip_path(root, bad) is None
    client = TestClient(create_app(root))
    assert client.get("/api/practice/clip/20261202-120000-PLL-T.mp4").status_code == 200
    assert client.get("/api/practice/clip/..%2Fsecret.mp4").status_code == 404
    assert client.get("/api/practice/clip/nope.mp4").status_code == 404


def test_camera_attempts_keep_their_times_clip_and_help(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    row = add_practice(
        root,
        {
            "kind": "PLL",
            "case": "T",
            "mode": "execution",
            "ms": 1500,
            "ok": False,
            "rec_ms": 800.04,
            "exec_ms": 1500,
            "helped": True,
            "camera": True,
            "clip": "20261202-120000-PLL-T.mp4",
            "reason": "ended as Ub",
        },
    )
    assert row["rec_ms"] == 800.0 and row["helped"] and row["camera"] and row["reason"] == "ended as Ub"
    assert read_practice(root)[0]["clip"] == "20261202-120000-PLL-T.mp4"
    with pytest.raises(ValueError):
        add_practice(root, {"kind": "PLL", "case": "T", "mode": "execution", "ms": 1, "clip": "../x.mp4"})
    with pytest.raises(ValueError):
        add_practice(root, {"kind": "PLL", "case": "T", "mode": "execution", "ms": 1, "rec_ms": -3})


def test_clip_opens_before_t0_and_ends_after_t2(tmp_path):
    clip = Clip(tmp_path / "c" / "20261202-120000-PLL-T.mp4", 30)
    img = np.zeros((720, 1280, 3), np.uint8)
    for k in range(150):  # 5 s at 30 fps: T0 at 1.5 s, known at 2 s; T2 at 3 s, known at 3.3 s
        clip.add(k / 30, img)
        if k == 60:
            clip.begin(1.5)
        if k == 99:
            clip.end(3.0)
    assert clip.closed and clip.written
    cap = cv2.VideoCapture(str(clip.path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    # from 0.5 s before T0 to 0.3 s after T2 (1.0 s to 3.3 s), give or take a frame
    assert 2.3 * 30 - 2 <= n <= 2.3 * 30 + 2 and w == 720
