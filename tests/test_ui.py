import json

import pytest
from fastapi.testclient import TestClient

from dualcam.ui.server import create_app


@pytest.fixture
def root(tmp_path):
    s = tmp_path / "20261201-161604"
    s.mkdir()
    (s / "session.json").write_text(json.dumps({"scramble": "R U", "started_at": "x", "duration_ms": 1000}))
    (s / "timestamps.csv").write_text("camera,frame,t_ms\n0,0,0.0\n0,1,33.3\n1,0,10.0\n")
    (s / "cam0.mp4").write_bytes(b"\x00" * 100)
    (s / "moves.json").write_text(
        json.dumps(
            {
                "hold": "x2 y2",
                "parts": [{"name": "solve", "met": True, "agreement": 0.8, "edit_distance": None}],
                "analysis": {
                    "cuber": "U R",
                    "events": [],
                    "hold_at_start": "x2 y2",
                    "oll_case": "Sune",
                    "pll_case": "T",
                    "cfop": {
                        "total_ms": 9000,
                        "moves": 50,
                        "solved": True,
                        "stages": [
                            {
                                "name": "cross",
                                "moves": ["R"] * 6,
                                "start_ms": 100,
                                "end_ms": 2000,
                                "recognition_ms": 100,
                                "time_ms": 2000,
                                "tps": 3,
                            }
                        ],
                    },
                },
            }
        )
    )
    (tmp_path / "not-a-session").mkdir()
    (tmp_path / "secret.txt").write_text("no")
    return tmp_path


def test_lists_sessions(root):
    c = TestClient(create_app(root))
    got = c.get("/api/sessions").json()
    assert [s["id"] for s in got] == ["20261201-161604"]
    assert got[0]["pll"] == "T" and got[0]["solve_ms"] == 9000


def test_session_detail_and_replay_setup(root):
    c = TestClient(create_app(root))
    d = c.get("/api/sessions/20261201-161604").json()
    assert d["timestamps"]["0"] == [0.0, 33.3]
    assert d["decode"]["replay"] == {"setup": "x2 y2 R U", "inspection": ""}


def test_videos_and_page(root):
    c = TestClient(create_app(root))
    r = c.get("/api/sessions/20261201-161604/video/cam0.mp4")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    assert c.get("/api/sessions/20261201-161604/video/cam1.mp4").status_code == 404
    assert "twisty-player" in c.get("/").text


@pytest.mark.parametrize("bad", ["..", "not-a-session", "..%2Fsecret.txt", "20261201-161604/../x", "%2e%2e"])
def test_no_way_out_of_the_sessions_folder(root, bad):
    c = TestClient(create_app(root))
    assert c.get(f"/api/sessions/{bad}").status_code == 404
    # (the client may normalise ".." to another legitimate page): never the secret, never a video
    r = c.get(f"/api/sessions/20261201-161604/video/{bad}")
    assert r.text != "no" and r.headers.get("content-type") != "video/mp4"


def test_analyse_page_and_api(root):
    c = TestClient(create_app(root))
    assert "Where your time goes" in c.get("/analyse").text
    got = c.get("/api/analysis").json()
    assert got["solves"] == 1 and got["mean_ms"] == 9000
