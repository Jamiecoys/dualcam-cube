"""Triggers bracketed in the written moves."""

from dualcam.analysis.triggers import find_triggers


def ev(alg: str) -> list[dict]:
    return [
        {"t": float(i), "token": t, "kind": "rotation" if t[0] in "xyz" else "turn"} for i, t in enumerate(alg.split())
    ]


def test_sexy_twice_sledge_and_left():
    events = ev("U R U R' U' R U R' U' y R' F R F' L' U' L U")
    groups = find_triggers(events, [{"end_ms": 100.0}])
    assert [(g["name"], g["times"], g["start"], g["end"]) for g in groups] == [
        ("sexy", 2, 1, 8),
        ("sledgehammer", 1, 10, 13),
        ("left sexy", 1, 14, 17),
    ]


def test_never_across_steps():
    events = ev("R U R' U'")
    assert find_triggers(events, [{"end_ms": 1.0}, {"end_ms": 5.0}]) == []
