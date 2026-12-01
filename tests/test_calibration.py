import json

import numpy as np

from dualcam.capture import calibration
from dualcam.decode.session import _keep_calibration, _saved_calibration


def test_save_load_round_trip(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    assert calibration.load(root) == {}
    k = np.array([[-1.0, 0, 0], [0, 1, 0], [0, 0, -1]])
    calibration.save(root, {"FaceTime HD Camera": k}, "test")
    got = calibration.load(root)
    assert np.allclose(got["FaceTime HD Camera"], k)
    assert json.loads((tmp_path / "calibration.json").read_text())["FaceTime HD Camera"]["from"] == "test"


def test_session_uses_and_keeps_calibration(tmp_path):
    root = tmp_path / "sessions"
    s = root / "20261201-120000"
    s.mkdir(parents=True)
    meta = {"cameras": [{"id": 0, "name": "Mac"}, {"id": 1, "name": "iPhone"}]}
    k = np.eye(3)
    # only consistent cameras are kept (JSON keys are strings once read back)
    _keep_calibration(
        s, meta, {"camera_rotations": {"0": k.tolist(), "1": k.tolist()}, "orientation_quality": {"0": 0.9, "1": 0.3}}
    )
    saved = _saved_calibration(s, meta)
    assert list(saved) == [0] and np.allclose(saved[0], k)
