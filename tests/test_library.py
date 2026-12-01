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
    assert t["practice"] == {"n": 3, "named": 2, "named_right": 1, "look": 800, "exec": 1500, "best_exec": 1500}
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
