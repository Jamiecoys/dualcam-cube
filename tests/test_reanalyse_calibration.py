"""Re-analysing a solve keeps the camera calibration it was analysed with, not the one saved since."""

import json

import numpy as np

from dualcam.decode import session as S


def test_reanalyse_uses_the_solves_own_calibration(tmp_path, monkeypatch):
    d = tmp_path / "sessions" / "20261201-210548"
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"cameras": [{"id": 0, "name": "Mac"}], "scramble": "R"}))
    own = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    (d / "moves.json").write_text(
        json.dumps(
            {
                "parts": [{"name": "solve", "met": True, "start_ms": 0.0}],
                "scramble": "R",
                "hold": "",
                "includes_scramble": False,
                "analysis": {"calibration_source": "saved", "camera_rotations": {"0": own}},
            }
        )
    )
    seen = {}
    monkeypatch.setattr(S, "load_readings", lambda s: [])
    monkeypatch.setattr(S, "_saved_calibration", lambda s, m: {0: np.zeros((3, 3))})  # calibrated again since
    monkeypatch.setattr(S, "scrambled", lambda *a: None)

    def analyse(records, solve, start, hold, learn, scramble, saved, *rest):
        seen["saved"] = saved
        return {"cuber": ""}

    import dualcam.analysis.solve as A

    monkeypatch.setattr(A, "analyse", analyse)
    S.reanalyse(d, progress=lambda *_: None)
    assert np.allclose(seen["saved"][0], own)
