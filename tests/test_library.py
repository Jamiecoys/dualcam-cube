"""Case library and trainer: stats per case from solves and practice, setups that make the case, the routes."""

import json

import pytest
from fastapi.testclient import TestClient

from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS, name_oll, name_pll
from dualcam.analysis.library import add_practice, case_library, read_practice, setup_for
from dualcam.cube.state import Cube
from dualcam.ui.server import create_app


@pytest.mark.parametrize("kind,algs,namer", [("PLL", PLL_ALGS, name_pll), ("OLL", OLL_ALGS, name_oll)])
def test_setups_make_their_case(kind, algs, namer):
    for name in algs:
        for auf in ("", "U", "U2", "U'"):
            setup = setup_for(kind, name, auf)
            assert not any(c in setup for c in "xyzMESrludfb"), setup  # face turns only
            # held yellow top, green front (z2 from the model's white top)
            assert namer(Cube.solved().apply(f"z2 {setup}").colors(), "U") == name


def _row(sid, oll, pll, two_look=False, verdict="clean"):
    stage = lambda name, look, t: {"name": name, "moves": ["R"], "recognition_ms": look, "time_ms": t}  # noqa: E731
    looks = [{"verdict": verdict}] if not two_look else [{"verdict": "clean"}, {"verdict": "clean"}]
    return {
        "id": sid,
        "dnf": False,
        "a": {
            "cfop": {"stages": [stage("cross", 0, 2000), stage("OLL", 500, 2000), stage("PLL", 700, 2500)]},
            "oll_case": oll,
            "pll_case": pll,
            "last_layer": {
                "OLL": {"two_look": two_look, "looks": looks},
                "PLL": {"two_look": False, "looks": looks[:1]},
            },
        },
    }


def test_library_stats():
    rows = [_row("a", "T 1", "T"), _row("b", "T 1", "Ub", two_look=True), _row("c", "Dot 1", "T", verdict="slip")]
    practice = [
        {"kind": "PLL", "case": "T", "mode": "recognition", "ms": 800, "ok": True},
        {"kind": "PLL", "case": "T", "mode": "recognition", "ms": 2000, "ok": False},
        {"kind": "PLL", "case": "T", "mode": "execution", "ms": 1500, "ok": True},
    ]
    lib = case_library(rows, practice)
    assert len(lib["PLL"]) == 21 and len(lib["OLL"]) == 57
    t = next(c for c in lib["PLL"] if c["case"] == "T")
    assert t["n"] == 2 and t["look"] == 700 and t["exec"] == 1800 and t["verdicts"] == {"clean": 1, "slip": 1}
    assert t["practice"] == {"n": 3, "named": 2, "named_right": 1, "look": 800, "exec": 1500, "best_exec": 1500, "cam_look": None}
    t1 = next(c for c in lib["OLL"] if c["case"] == "T 1")
    assert t1["n"] == 2 and t1["two_look"] == 1 and t1["exec"] == 1500  # 2-look solves left out of execution


def test_practice_log(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    add_practice(root, {"kind": "pll", "case": "Aa", "mode": "execution", "ms": 1234.56})
    with pytest.raises(ValueError):
        add_practice(root, {"kind": "PLL", "case": "nope", "mode": "execution", "ms": 1})
    with pytest.raises(ValueError):
        add_practice(root, {"kind": "PLL", "case": "Aa", "mode": "execution", "ms": -5})
    rows = read_practice(root)
    assert len(rows) == 1 and rows[0]["case"] == "Aa" and rows[0]["kind"] == "PLL" and rows[0]["ms"] == 1234.6


def test_routes(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    c = TestClient(create_app(root))
    assert "Practice" in c.get("/cases").text
    assert (
        c.post(
            "/api/practice", json={"kind": "OLL", "case": "T 1", "mode": "recognition", "ms": 900, "ok": True}
        ).status_code
        == 200
    )
    assert c.post("/api/practice", json={"kind": "OLL", "case": "T 1", "mode": "bogus", "ms": 900}).status_code == 400
    lib = c.get("/api/cases").json()
    assert next(x for x in lib["OLL"] if x["case"] == "T 1")["practice"]["named_right"] == 1
    assert c.get("/api/practice/setup", params={"kind": "PLL", "case": "T", "auf": "U2"}).json()["setup"]
    assert c.get("/api/practice/setup", params={"kind": "PLL", "case": "T", "auf": "R"}).status_code == 400
    no_arrows = c.get("/api/case/pll/T.svg", params={"arrows": "false"}).text
    assert "marker" not in no_arrows and "marker" in c.get("/api/case/pll/T.svg").text
    assert json.loads((tmp_path / "practice.jsonl").read_text().splitlines()[0])["mode"] == "recognition"


JA_LEFT = "L' U' L F L' U' L U L F' L2 U L"  # a left-hand Ja (Jb mirrored)


def test_added_algs_are_checked_and_kept(tmp_path):
    from dualcam.analysis.library import add_alg, remove_alg, user_algs

    root = tmp_path / "sessions"
    root.mkdir()
    add_alg(root, "pll", "Ja", f"({JA_LEFT})")
    assert user_algs(root)["PLL"] == {"Ja": [JA_LEFT]}
    with pytest.raises(ValueError, match="does not solve"):
        add_alg(root, "PLL", "Jb", JA_LEFT)
    with pytest.raises(ValueError):
        add_alg(root, "PLL", "Ja", "R Q")
    add_alg(root, "PLL", "Ja", JA_LEFT)  # no duplicates
    assert user_algs(root)["PLL"]["Ja"] == [JA_LEFT]
    remove_alg(root, "PLL", "Ja", JA_LEFT)
    assert user_algs(root)["PLL"] == {}


def test_an_added_alg_counts_as_the_cubers(tmp_path):
    from dualcam.analysis.lastlayer import face_turns_of, judge, with_extra

    done = [f + {1: "", 2: "2", 3: "'"}[n] for f, n in face_turns_of(JA_LEFT)]
    v = judge(done, "U", "Ja", with_extra(PLL_ALGS, {"Ja": [JA_LEFT]}))
    assert v["verdict"] == "clean" and v["alg"] == JA_LEFT and "via" not in v
    root = tmp_path / "sessions"
    root.mkdir()
    c = TestClient(create_app(root))
    assert c.post("/api/algs", json={"kind": "PLL", "case": "Ja", "alg": JA_LEFT}).json()["reanalysed"] == 0
    assert c.post("/api/algs", json={"kind": "PLL", "case": "Jb", "alg": JA_LEFT}).status_code == 400
    assert next(x for x in c.get("/api/cases").json()["PLL"] if x["case"] == "Ja")["extra_algs"] == [JA_LEFT]


def test_algs_typed_without_spaces(tmp_path):
    from dualcam.analysis.library import add_alg, user_algs

    root = tmp_path / "sessions"
    root.mkdir()
    add_alg(root, "OLL", "Solved Cross 2 (Anti-Sune)", "L'U'LU'L'U2L")
    assert user_algs(root)["OLL"]["Solved Cross 2 (Anti-Sune)"] == ["L' U' L U' L' U2 L"]


def test_invalid_solves_are_kept_but_not_counted(tmp_path):
    from dualcam.analysis.trends import solve_rows

    root = tmp_path / "sessions"
    sid = "20261202-010101"
    (root / sid).mkdir(parents=True)
    (root / sid / "session.json").write_text(json.dumps({"scramble": "R", "timer": {"start": 0, "stop": 9000}}))
    stage = {"name": "cross", "moves": ["R"], "recognition_ms": 0, "time_ms": 9000, "start_ms": 0, "end_ms": 9000}
    analysis = {"cfop": {"stages": [stage], "total_ms": 9000, "moves": 1}}
    (root / sid / "moves.json").write_text(json.dumps({"parts": [], "analysis": analysis}))
    c = TestClient(create_app(root))
    assert len(solve_rows(root)) == 1
    assert c.post(f"/api/sessions/{sid}/invalid", json={"invalid": True}).json()["invalid"] is True
    assert next(s for s in c.get("/api/sessions").json() if s["id"] == sid)["invalid"] is True
    assert solve_rows(root) == []  # in no statistic
    c.post(f"/api/sessions/{sid}/invalid", json={"invalid": False})
    assert len(solve_rows(root)) == 1


def test_worth_drilling_is_time_over_your_typical_case_times_how_often():
    def row(sid, pll, ms):
        r = _row(sid, "T 1", pll)
        r["a"]["cfop"]["stages"][2]["time_ms"] = ms
        return r

    # 4 solves: T twice at 4 s, Ub and Ua at 2 s: the median PLL is 3 s
    rows = [row("a", "T", 4000), row("b", "T", 4000), row("c", "Ub", 2000), row("d", "Ua", 2000)]
    lib = {c["case"]: c for c in case_library(rows)["PLL"]}
    assert lib["T"]["drill_ms"] == pytest.approx((4000 - 3000) * 2 / 4)  # 1 s slower, in half the solves
    assert lib["Ub"]["drill_ms"] == 0.0  # faster than typical, and seen once
    assert lib["Aa"]["drill_ms"] == 0.0 and lib["Aa"]["time"] is None  # never seen


def test_camera_tries_give_the_look_time():
    practice = [
        {"kind": "OLL", "case": "T 1", "mode": "execution", "ms": 1200, "ok": True, "rec_ms": 900, "camera": True},
        {"kind": "OLL", "case": "T 1", "mode": "execution", "ms": 1000, "ok": True, "rec_ms": 700, "camera": True},
    ]
    t1 = next(c for c in case_library([], practice)["OLL"] if c["case"] == "T 1")
    assert t1["practice"]["cam_look"] == 800 and t1["practice"]["exec"] == 1100
