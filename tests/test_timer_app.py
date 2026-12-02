"""The timer app's live side, with simulated cameras: scramble → marks → finish → a session with its timer, queued."""

import json
import random
import time

import cv2  # noqa: F401  (load OpenCV before the camera threads start)
import pytest
from fastapi.testclient import TestClient

from dualcam.capture.rig import Rig
from dualcam.cube.notation import parse_alg
from dualcam.cube.scramble import random_move_scramble, random_scramble
from dualcam.ui.jobs import Jobs
from dualcam.ui.server import create_app
from tests.test_recorder import FakeSource


@pytest.fixture
def app(tmp_path):
    rig = Rig([("fake A", 0, lambda: FakeSource(30)), ("fake B", 1, lambda: FakeSource(30))], tmp_path)
    ran = []
    jobs = Jobs(run=lambda step, s: ran.append((step, s.name)) or True)
    client = TestClient(create_app(tmp_path, rig, jobs))
    yield client, rig, tmp_path, ran
    rig.close()


def test_random_move_scrambles_are_legal():
    rng = random.Random(0)
    for _ in range(50):
        s = random_move_scramble(rng=rng)
        moves = [str(m) for m in parse_alg(s)]
        assert len(moves) == 20
        assert all(a[0] != b[0] for a, b in zip(moves, moves[1:], strict=False))


def test_random_state_scrambles_reach_their_state():
    from dualcam.cube.scramble import random_state
    from dualcam.cube.state import Cube

    for seed in range(30):
        state = random_state(random.Random(seed))
        s = random_scramble(rng=random.Random(seed))
        moves = [str(m) for m in parse_alg(s)]
        assert 2 <= len(moves) <= 25 and all(a[0] != b[0] for a, b in zip(moves, moves[1:], strict=False))
        assert Cube.solved().apply(s).facelets() == state


def test_a_timed_solve_is_recorded_with_its_marks_and_queued(app):
    client, rig, root, ran = app
    assert client.get("/").status_code == 200 and "hold space" in client.get("/").text.lower()
    r = client.post("/api/live/scramble").json()
    assert client.get("/api/live/status").json()["recording"] is None  # nothing recorded until space
    time.sleep(1.0)
    r["session"] = client.post("/api/live/arm").json()["session"]
    assert client.post("/api/live/mark", json={"name": "start"}).status_code == 200
    time.sleep(0.6)
    assert client.post("/api/live/mark", json={"name": "stop"}).status_code == 200
    f = client.post("/api/live/finish", json={"penalty": None}).json()
    assert f["session"] == r["session"]
    meta = json.loads((root / r["session"] / "session.json").read_text())
    assert meta["scramble"] == r["scramble"]
    assert 500 < meta["timer"]["stop"] - meta["timer"]["start"] < 1500
    # the recording opens with the seconds before space was pressed (the scrambled cube)
    assert meta["timer"]["start"] > 800
    for _ in range(50):
        if ran:
            break
        time.sleep(0.05)
    assert ran[:2] == [("read", r["session"]), ("decode", r["session"])]
    summary = client.get("/api/sessions").json()[0]
    assert summary["timer_ms"] == pytest.approx(meta["timer"]["stop"] - meta["timer"]["start"])


def test_penalty_and_trash(app):
    client, rig, root, _ = app
    client.post("/api/live/scramble")
    sid = client.post("/api/live/arm").json()["session"]
    client.post("/api/live/mark", json={"name": "start"})
    client.post("/api/live/mark", json={"name": "stop"})
    client.post("/api/live/finish", json={})
    assert client.post(f"/api/sessions/{sid}/penalty", json={"penalty": "+2"}).json()["penalty"] == "+2"
    assert client.post(f"/api/sessions/{sid}/penalty", json={"penalty": "+3"}).status_code == 400
    assert client.post(f"/api/sessions/{sid}/trash").status_code == 200
    assert (root / ".trash" / sid / "session.json").exists()
    assert all(s["id"] != sid for s in client.get("/api/sessions").json())


def test_marks_need_a_recording_and_known_names(app):
    client, *_ = app
    assert client.post("/api/live/mark", json={"name": "start"}).status_code == 409
    assert client.post("/api/live/arm").status_code == 409  # no scramble yet
    client.post("/api/live/scramble")
    client.post("/api/live/arm")
    assert client.post("/api/live/mark", json={"name": "explode"}).status_code == 400


def test_preview_streams_jpeg(app):
    client, *_ = app
    with client.stream("GET", "/api/live/preview/0") as r:
        assert r.headers["content-type"].startswith("multipart/x-mixed-replace")
        chunk = next(r.iter_bytes())
        assert b"image/jpeg" in chunk


def test_without_cameras_the_root_goes_to_the_solves(tmp_path):
    c = TestClient(create_app(tmp_path))
    r = c.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/solves"
    assert c.get("/api/live/status").status_code == 404


def test_untimed_recordings_go_to_the_trash(app):
    client, rig, root, _ = app
    client.post("/api/live/scramble")
    first = client.post("/api/live/arm").json()["session"]  # space pressed, then let go too early
    client.post("/api/live/scramble")  # a new scramble without solving: that recording is not a solve
    assert not (root / first).exists() and (root / ".trash" / first / "session.json").exists()
    assert all(s["id"] != first for s in client.get("/api/sessions").json())


SESSION = __import__("pathlib").Path("data/sessions/20261201-161604")


@pytest.mark.skipif(not (SESSION / "cam0.mp4").exists(), reason="no recorded session here")
def test_check_on_a_real_frame():
    import cv2 as cv

    from dualcam.vision import models as m
    from dualcam.vision.check import check_rig
    from dualcam.vision.infer import OnnxDetector, OnnxReader

    cap = cv.VideoCapture(str(SESSION / "cam0.mp4"))
    cap.set(cv.CAP_PROP_POS_FRAMES, 300)  # cube in view, before the solve
    ok, frame = cap.read()
    assert ok
    out = check_rig(
        {0: ("Mac", frame, 30.0), 1: ("none", None, None)},
        OnnxDetector(m.DEFAULT_DIR, "cpu"),
        OnnxReader(m.DEFAULT_DIR, "cpu"),
    )
    mac = out["cameras"][0]
    assert mac["found"] and 0.05 < mac["size"] < 0.8
    assert out["cameras"][1]["advice"] == ["no picture from this camera"] and not out["ready"]


def test_process_button_queues_a_session(app):
    client, rig, root, ran = app
    client.post("/api/live/scramble")
    sid = client.post("/api/live/arm").json()["session"]
    client.post("/api/live/mark", json={"name": "start"})
    client.post("/api/live/mark", json={"name": "stop"})
    client.post("/api/live/finish", json={})
    for _ in range(50):
        if len(ran) >= 2:
            break
        time.sleep(0.05)
    assert client.post(f"/api/sessions/{sid}/process").json()["job"] in ("queued", "reading", "decoding")
    assert client.post("/api/sessions/20990101-000000/process").status_code == 404


def test_reconnect_reopens_a_silent_camera_and_adds_a_missing_one(tmp_path):
    opened = []

    def reopen(name):
        opened.append(name)
        return 7, FakeSource(30), name + " (found)"

    def broken():
        raise RuntimeError("not listed")

    rig = Rig([("fake A", 0, lambda: FakeSource(30)), ("iphone", -1, broken)], tmp_path, reopen=reopen)
    try:
        assert [c.cam_id for c in rig.cams] == [0] and rig.missing == {1: "iphone"}
        assert "reopened" in rig.reconnect(1)  # the missing one comes in, in its place
        assert [c.cam_id for c in rig.cams] == [0, 1] and rig.cams[1].name == "iphone (found)" and not rig.missing
        assert "reopened" in rig.reconnect(0)
        rig.set_scramble("R U")
        rig.start()
        assert rig.reconnect(0) == "not while recording"
        assert opened == ["iphone", "fake A"]
    finally:
        rig.close()


def test_skip_takes_a_solve_out_of_the_queue_or_stops_it(tmp_path):
    import threading as th

    from dualcam.ui.jobs import Jobs

    started, release = th.Event(), th.Event()
    ran = []

    def run(step, s):
        ran.append((step, s.name))
        if s.name == "a":
            started.set()
            release.wait(5)  # the first solve is "being read"
        return True

    jobs = Jobs(run=run)
    jobs.add(tmp_path / "a")
    jobs.add(tmp_path / "b")
    assert started.wait(5)
    assert jobs.skip("b") == "queued" and jobs.state("b") == "skipped"  # out of the queue
    assert jobs.skip("a") == "reading" and jobs.state("a") == "skipped"  # stopped while running
    release.set()
    time.sleep(0.3)
    assert jobs.state("a") == "skipped" and ("decode", "a") not in ran and not any(n == "b" for _, n in ran)
    assert jobs.skip("a") == "skipped"  # nothing to do


def test_frame_snapshot_is_a_jpeg(app):
    client, *_ = app
    time.sleep(0.3)
    r = client.get("/api/live/frame/0")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    assert client.get("/api/live/frame/9").status_code == 404


def test_resume_queues_unprocessed_timed_solves_but_not_skipped_ones(tmp_path):
    from dualcam.ui.jobs import Jobs

    def session(name, timed=True, done=False, skipped=False):
        d = tmp_path / name
        d.mkdir()
        (d / "session.json").write_text(json.dumps({"timer": {"start": 1, "stop": 2} if timed else {}}))
        if done:
            (d / "moves.json").write_text("{}")
        if skipped:
            (d / "skipped").touch()

    session("20261201-100000")
    session("20261201-100100", done=True)
    session("20261201-100200", skipped=True)
    session("20261201-100300", timed=False)
    ran = []
    jobs = Jobs(run=lambda step, s: ran.append(s.name) or True)
    assert jobs.resume(tmp_path) == ["20261201-100000"]
    time.sleep(0.3)
    assert ran == ["20261201-100000", "20261201-100000"]  # read, then decode


def test_a_camera_turned_off_is_not_recorded_and_stays_off(tmp_path):
    reopened = []

    def reopen(name):
        reopened.append(name)
        return 1, FakeSource(30), name

    rig = Rig([("fake A", 0, lambda: FakeSource(30)), ("fake B", 1, lambda: FakeSource(30))], tmp_path, reopen=reopen)
    client = TestClient(create_app(tmp_path, rig, Jobs(run=lambda step, s: True)))
    try:
        assert client.post("/api/live/cameras/1/off").json()["result"] == "turned off fake B"
        s = client.get("/api/live/status").json()
        assert [c["name"] for c in s["cameras"]] == ["fake A"] and s["off"] == [{"id": 1, "name": "fake B"}]
        rig.tick()  # an off camera is not reopened by the watchdog
        assert reopened == []
        assert json.loads((tmp_path.parent / "cameras_off.json").read_text()) == ["fake B"]
        assert client.post("/api/live/cameras/1/on").json()["result"].startswith("reopened")
        assert [c["name"] for c in client.get("/api/live/status").json()["cameras"]] == ["fake A", "fake B"]
        assert json.loads((tmp_path.parent / "cameras_off.json").read_text()) == []
    finally:
        rig.close()


def test_a_solve_asked_for_next_jumps_the_queue(tmp_path):
    import threading

    started, release, ran = threading.Event(), threading.Event(), []

    def run(step, s):
        ran.append(s.name)
        if s.name == "a":
            started.set()
            release.wait(5)
        return True

    for n in "abcd":
        (tmp_path / n).mkdir()
    (tmp_path / "d" / "skipped").touch()
    jobs = Jobs(run=run)
    for n in "abc":
        jobs.add(tmp_path / n)
    assert started.wait(5)
    assert jobs.prioritise(tmp_path / "c") == "queued"
    assert jobs.prioritise(tmp_path / "d") == "queued"  # a skipped one: queued first, no longer skipped
    assert not (tmp_path / "d" / "skipped").exists()
    assert jobs.prioritise(tmp_path / "a") == "reading"  # the one running carries on
    release.set()
    for _ in range(50):
        if jobs.state("b") == "done":
            break
        time.sleep(0.05)
    order = list(dict.fromkeys(ran))
    assert order == ["a", "d", "c", "b"]


def test_esc_cancels_the_solve_kept_invalid_and_not_processed(app):
    client, rig, root, ran = app
    client.post("/api/live/scramble")
    time.sleep(0.5)
    client.post("/api/live/arm")
    client.post("/api/live/mark", json={"name": "start"})
    time.sleep(0.4)
    client.post("/api/live/mark", json={"name": "stop"})
    r = client.post("/api/live/cancel").json()
    assert r["kept"]
    meta = json.loads((root / r["session"] / "session.json").read_text())
    assert meta["invalid"] and meta["cancelled"] and "stop" in meta["timer"]
    assert (root / r["session"] / "skipped").exists()
    time.sleep(0.3)
    assert not any(n == r["session"] for _, n in ran)  # not queued
    assert client.post("/api/live/cancel").status_code == 409  # nothing recording
    assert client.post(f"/api/sessions/{r['session']}/next").json()["job"] == "queued"  # asked for: processed


def test_processing_time_is_saved_with_the_solve(tmp_path):
    (tmp_path / "a").mkdir()
    jobs = Jobs(run=lambda step, s: time.sleep(0.05) or True)
    jobs.add(tmp_path / "a")
    for _ in range(100):
        if jobs.state("a") == "done":
            break
        time.sleep(0.02)
    p = json.loads((tmp_path / "a" / "processing.json").read_text())
    assert p["read_s"] >= 0 and p["decode_s"] >= 0 and p["total_s"] >= p["read_s"] and p["waited_s"] >= 0


def test_reading_history_is_the_median_per_camera_name(app):
    client, rig, root, ran = app
    for i, pct in enumerate([50.0, 70.0, 90.0]):
        d = root / f"20261202-10000{i}"
        d.mkdir()
        (d / "session.json").write_text(json.dumps({"cameras": [{"id": 0, "name": "Mac"}, {"id": 1, "name": "Camo"}]}))
        (d / "coverage.json").write_text(json.dumps({"cameras": {"0": {"usable_pct": pct}, "1": {"usable_pct": 10.0}}}))
    h = client.get("/api/live/reading-history").json()
    assert h["Mac"] == {"usable_pct": 70.0, "solves": 3} and h["Camo"]["usable_pct"] == 10.0
