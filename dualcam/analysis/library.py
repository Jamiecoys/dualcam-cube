"""The case library: every OLL and PLL case of the cuber's algs, with how each went in real solves (how often it came
up, recognition and execution times, 2-look, whether the alg was done cleanly) and in practice (the trainer)."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from dualcam.analysis.cases import OLL_ALGS, PLL_ALGS


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def case_library(rows: list[dict], practice: list[dict] | None = None, extra: dict | None = None) -> dict:
    """`rows`: solve rows (trends.solve_rows); `practice`: trainer results ({kind, case, mode, ms, ok}: mode
    "recognition" (naming the case from its picture) or "execution" (doing the alg, timed))."""
    seen: dict[str, dict[str, list[dict]]] = {"OLL": defaultdict(list), "PLL": defaultdict(list)}
    for r in rows:
        if r.get("dnf"):
            continue
        a = r["a"]
        ll = a.get("last_layer") or {}
        for st in a["cfop"]["stages"]:
            step = st["name"]
            if step not in seen or not st["moves"]:
                continue
            case = a.get(f"{step.lower()}_case")
            if not case or case == "skip":
                continue
            info = ll.get(step) or {}
            looks = info.get("looks") or []
            seen[step][case].append(
                {
                    "id": r["id"],
                    "look": st["recognition_ms"],
                    "exec": st["time_ms"] - st["recognition_ms"],
                    "two_look": bool(info.get("two_look")),
                    "verdict": looks[0]["verdict"] if len(looks) == 1 else None,
                }
            )
    solves = max(1, sum(not r.get("dnf") for r in rows))
    drills: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in practice or []:
        drills[(p["kind"].upper(), p["case"])].append(p)
    out = {}
    for step, algs in (("OLL", OLL_ALGS), ("PLL", PLL_ALGS)):
        cases = []
        for name, alg in algs.items():
            v = seen[step].get(name, [])
            d = drills.get((step, name), [])
            rec = [x["ms"] for x in d if x.get("mode") == "recognition" and x.get("ok")]
            exe = [x["ms"] for x in d if x.get("mode") == "execution" and x.get("ok", True)]
            tries = [x for x in d if x.get("mode") == "recognition"]
            verdicts = defaultdict(int)
            for x in v:
                if x["verdict"]:
                    verdicts[x["verdict"]] += 1
            cases.append(
                {
                    "case": name,
                    "alg": alg,
                    "extra_algs": ((extra or {}).get(step) or {}).get(name, []),
                    "n": len(v),
                    "look": _mean([x["look"] for x in v]),
                    "exec": _mean([x["exec"] for x in v if not x["two_look"]]),
                    "best": min((x["look"] + x["exec"] for x in v), default=None),
                    "two_look": sum(x["two_look"] for x in v),
                    "verdicts": dict(verdicts),
                    "solves": [x["id"] for x in v],
                    "practice": {
                        "n": len(d),
                        "named": len(tries),
                        "named_right": len(rec),
                        "look": _mean(rec),
                        "exec": _mean(exe),
                        "best_exec": min(exe, default=None),
                        # camera-timed tries: the look from seeing the case set up to the first turn
                        "cam_look": _mean(
                            [x["rec_ms"] for x in d if x.get("mode") == "execution" and x.get("rec_ms") is not None]
                        ),
                    },
                }
            )
        # worth drilling: the time a case costs per solve over your typical case of the step (how much slower it is
        # than the step's median, times how often it comes up); one seen once says little, so twice at least
        times = [x["look"] + x["exec"] for occ in seen[step].values() for x in occ]
        typical = float(np.median(times)) if times else None
        for c in cases:
            occ = seen[step].get(c["case"], [])
            c["time"] = _mean([x["look"] + x["exec"] for x in occ])
            c["drill_ms"] = (
                max(0.0, c["time"] - typical) * len(occ) / solves if typical is not None and len(occ) >= 2 else 0.0
            )
        out[step] = cases
    return out


def algs_file(root: Path) -> Path:
    """The algs the cuber added per case, next to the sessions: {"OLL": {case: [alg…]}, "PLL": {…}}."""
    return root.parent / "algs.json"


def user_algs(root: Path) -> dict[str, dict[str, list[str]]]:
    path = algs_file(root)
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
    except (json.JSONDecodeError, OSError):
        data = {}
    return {k: {c: list(v) for c, v in (data.get(k) or {}).items()} for k in ("OLL", "PLL")}


def solves_case(kind: str, case: str, alg: str) -> bool:
    """Whether `alg` solves the case (PLL) or orients it (OLL), in any hold with yellow on top and with any U turn
    before and after: checked on the cube model."""
    from dualcam.analysis.cases import _held_perms, _solves
    from dualcam.analysis.diagrams import case_colours

    algs = OLL_ALGS if kind == "OLL" else PLL_ALGS
    colours = case_colours(algs[case])
    perms = _held_perms(alg, "U")
    if kind == "PLL":
        return _solves(colours, perms)
    return any(bool((colours[p][:9] == colours[p][4]).all()) for p in perms)


_MOVE = re.compile(r"(?:[RLUDFB]w|[RLUDFBMESxyzrludfb])\d*'?")


def _spaced(alg: str) -> str:
    """An alg typed with or without spaces (L'U'LU'L'U2L), brackets and curly apostrophes, as spaced moves. Text
    that is not all moves is left as it is, for the parser to name the bad part."""
    text = alg.replace("’", "'").replace("‘", "'").replace("(", " ").replace(")", " ")
    words = []
    for w in text.split():
        moves = _MOVE.findall(w)
        words.extend(moves if "".join(moves) == w else [w])
    return " ".join(words)


def add_alg(root: Path, kind: str, case: str, alg: str) -> dict[str, dict[str, list[str]]]:
    """Add one of the cuber's own algs for a case, after checking it parses and solves that case."""
    from dualcam.cube.notation import NotationError, format_alg, parse_alg

    kind = kind.upper()
    algs = OLL_ALGS if kind == "OLL" else PLL_ALGS if kind == "PLL" else None
    if algs is None or case not in algs:
        raise ValueError("unknown case")
    text = _spaced(alg)
    if not text or len(text) > 200:
        raise ValueError("write the alg in moves, e.g. R U R' U'")
    try:
        text = format_alg(parse_alg(text))
    except NotationError as e:
        raise ValueError(f"not an alg: {e}") from e
    if not solves_case(kind, case, text):
        raise ValueError(f"that alg does not {'solve' if kind == 'PLL' else 'orient'} {case}")
    data = user_algs(root)
    have = data[kind].setdefault(case, [])
    if text not in have and text != format_alg(parse_alg(algs[case].replace("’", "'"))):
        have.append(text)
    algs_file(root).write_text(json.dumps(data, indent=2))
    return data


def remove_alg(root: Path, kind: str, case: str, alg: str) -> dict[str, dict[str, list[str]]]:
    data = user_algs(root)
    have = data.get(kind.upper(), {}).get(case, [])
    if alg in have:
        have.remove(alg)
        if not have:
            del data[kind.upper()][case]
        algs_file(root).write_text(json.dumps(data, indent=2))
    return data


def practice_log(root: Path) -> Path:
    """Where the trainer's results are kept (one JSON line per attempt), next to the sessions."""
    return root.parent / "practice.jsonl"


def setup_for(kind: str, case: str, auf: str = "") -> str | None:
    """Face turns that make the case from solved, held yellow top / green front (rotations worked out of the alg),
    then a U turn so the case does not always show the same way."""
    from dualcam.analysis.lastlayer import face_turns_of
    from dualcam.cube.notation import format_alg, invert, simplify

    algs = OLL_ALGS if kind.upper() == "OLL" else PLL_ALGS if kind.upper() == "PLL" else {}
    if case not in algs:
        return None
    inverse = format_alg(invert(algs[case].replace("’", "'")))
    turns = " ".join(f + {1: "", 2: "2", 3: "'"}[n] for f, n in face_turns_of(inverse))
    return format_alg(simplify(f"{turns} {auf}"))


# A practice clip's file name: when, which step, the case's name made safe (no path can be named)
CLIP_NAME = re.compile(r"^\d{8}-\d{6}-(OLL|PLL)-[A-Za-z0-9_]{1,24}\.mp4$")


def clip_dir(root: Path) -> Path:
    """Where the camera-timed practice keeps its clips, next to the sessions."""
    return root.parent / "practice_clips"


def clip_name(stamp: str, kind: str, case: str) -> str:
    name = f"{stamp}-{kind.upper()}-{re.sub(r'[^A-Za-z0-9]', '_', case)[:24]}.mp4"
    if not CLIP_NAME.match(name):
        raise ValueError("not a clip name")
    return name


def clip_path(root: Path, name: str) -> Path | None:
    """A clip by name, only names of clip_name's form and only inside the clips folder."""
    if not CLIP_NAME.match(name):
        return None
    folder = clip_dir(root).resolve()
    path = (folder / name).resolve()
    return path if path.parent == folder and path.is_file() else None


def _opt_ms(entry: dict, key: str) -> float | None:
    v = entry.get(key)
    if v is None:
        return None
    v = float(v)
    if not 0 <= v < 120_000:
        raise ValueError(f"{key} out of range")
    return round(v, 1)


def add_practice(root: Path, entry: dict) -> dict:
    """Validate and append one trainer result. Execution with the camera also keeps recognition and execution
    apart (rec_ms, exec_ms), its clip, whether the alg was shown (helped) and why a miss missed."""
    kind = str(entry.get("kind", "")).upper()
    case = str(entry.get("case", ""))
    mode = entry.get("mode")
    algs = OLL_ALGS if kind == "OLL" else PLL_ALGS if kind == "PLL" else None
    if algs is None or case not in algs or mode not in ("recognition", "execution"):
        raise ValueError("unknown case or mode")
    ms = float(entry.get("ms", -1))
    if not 0 < ms < 120_000:
        raise ValueError("time out of range")
    row = {"kind": kind, "case": case, "mode": mode, "ms": round(ms, 1), "ok": bool(entry.get("ok", True))}
    if mode == "recognition":
        row["answer"] = str(entry.get("answer", ""))[:80]
    else:
        for key in ("rec_ms", "exec_ms"):
            v = _opt_ms(entry, key)
            if v is not None:
                row[key] = v
        for key in ("helped", "camera", "manual"):
            if entry.get(key):
                row[key] = True
        clip = entry.get("clip")
        if clip:
            if not isinstance(clip, str) or not CLIP_NAME.match(clip):
                raise ValueError("bad clip name")
            row["clip"] = clip
        if entry.get("reason"):
            row["reason"] = str(entry["reason"])[:80]
    import time

    row["at"] = round(time.time(), 3)
    path = practice_log(root)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def read_practice(root: Path) -> list[dict]:
    path = practice_log(root)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
