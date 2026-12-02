"""Case pictures: the drawn case is the one the cuber's alg solves, and the arrows say where each piece goes."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS, name_oll, name_pll
from dualcam.analysis.diagrams import YELLOW, _layout, _pll_arrows, case_colours, case_svg, pll_colours
from dualcam.ui.server import create_app


@pytest.mark.parametrize("name", list(PLL_ALGS))
def test_pll_picture_is_named_back_to_its_case(name):
    # The pictured state, recognised by the same code that names cases in solves
    assert name_pll(pll_colours(PLL_ALGS[name]), "U") == name


@pytest.mark.parametrize("name", list(OLL_ALGS))
def test_oll_picture_is_named_back_to_its_case(name):
    assert name_oll(case_colours(OLL_ALGS[name]), "U") == name


def test_known_arrows():
    t = set(_pll_arrows(pll_colours(PLL_ALGS["T"])))
    assert t == {(2, 8), (8, 2), (3, 5), (5, 3)}  # headlights side swap, the two side edges swap
    ub = set(_pll_arrows(pll_colours(PLL_ALGS["Ub"])))
    assert len(ub) == 3 and all(a % 2 == 1 and b % 2 == 1 for a, b in ub)  # edges only
    assert len(_pll_arrows(pll_colours(PLL_ALGS["Ua"]))) == 3  # its alg ends with a U turn: not drawn


def test_oll_top_counts():
    def yellow_on_top(name):
        return int(np.sum(np.array(_layout(case_colours(OLL_ALGS[name]))["top"]) == YELLOW))

    assert yellow_on_top("Solved Cross 1 (Sune)") == 6  # cross + centre + one corner
    assert yellow_on_top("Dot 1") == 1  # only the centre


def test_svg_and_route(tmp_path):
    assert case_svg("pll", "nope") is None
    assert case_svg("oll", "T 1").startswith("<svg")
    client = TestClient(create_app(tmp_path))
    r = client.get("/api/case/pll/Aa.svg")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml") and "marker" in r.text
    assert client.get("/api/case/pll/nope.svg").status_code == 404


def test_net_route(tmp_path):
    client = TestClient(create_app(tmp_path))
    r = client.get("/api/net.svg", params={"alg": "R U F'"})
    assert r.status_code == 200 and r.text.count("<rect") == 54
    assert client.get("/api/net.svg", params={"alg": "Q"}).status_code == 400
