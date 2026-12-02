"""Why a solve could not be followed: frame rate, faces read, where the moves were lost."""

import json

from dualcam.decode.diagnose import why_not_followed


def test_reasons_from_what_was_recorded(tmp_path):
    s = tmp_path / "20261201-213140"
    s.mkdir()
    cams = [{"id": 0, "name": "Mac"}, {"id": 1, "name": "Camo"}]
    (s / "session.json").write_text(json.dumps({"cameras": cams, "timer": {"start": 1000.0, "stop": 9000.0}}))
    # Mac at 9 fps, Camo at 30 fps
    rows = ["camera,frame,t_ms"] + [f"0,{i},{i * 111.1}" for i in range(50)] + [f"1,{i},{i * 33.3}" for i in range(150)]
    (s / "timestamps.csv").write_text("\n".join(rows))
    (s / "coverage.json").write_text(
        json.dumps(
            {
                "cameras": {
                    "0": {"cube_found_pct": 100, "usable_pct": 80},
                    "1": {"cube_found_pct": 100, "usable_pct": 30},
                }
            }
        )
    )
    (s / "readings.jsonl").write_text(
        "\n".join(json.dumps({"cam": 0, "t": t, "faces": []}) for t in range(4000, 6000, 100))
    )
    decoded = {"parts": [{"name": "solve", "met": False, "agreement": 0.46, "gaps": [5000.0]}]}
    why = " | ".join(why_not_followed(s, decoded))
    assert "Mac recorded only 9 frames a second" in why and "Camo recorded" not in why
    assert "Camo could read the cube's faces in only 30%" in why
    assert "about 4.0 s into the solve" in why and "under one face per frame" in why
    assert "match only 46%" in why
