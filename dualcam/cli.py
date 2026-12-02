"""dualcam command line."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from dualcam.vision import models as m


def _cmd_fetch_models(args: argparse.Namespace) -> int:
    folder = m.fetch_models(args.dir.parent)
    print(f"models in {folder}")
    return 0


def _show(label: str, inputs: list[m.TensorInfo], outputs: list[m.TensorInfo]) -> None:
    print(f"  {label}")
    for i in inputs:
        print(f"    in  {i.name:12s} {i.shape} {i.type}")
    for o in outputs:
        print(f"    out {o.name:12s} {o.shape} {o.type}")


def _cmd_models(args: argparse.Namespace) -> int:
    """Load every model variant, print its I/O, check it against the metadata, time one dummy run."""
    det = m.load_detector_meta(args.dir)
    rdr = m.load_reader_meta(args.dir)
    print(f"onnxruntime providers for --device {args.device}: {m.providers(args.device)}")
    print(
        f"detector: size {det.size}, letterbox {det.letterbox}, threshold {det.threshold}, "
        f"crop margin {det.crop_margin}"
    )
    print(f"reader: ordered cells {rdr.ordered}")
    failed = False
    jobs = [("detector", v, det.input, det.size, det.outputs) for v in (det.lite, det.full)] + [
        ("reader", v, rdr.input, v.size, rdr.outputs) for v in (rdr.lite, rdr.full)
    ]
    for kind, variant, input_name, size, expected in jobs:
        path = m.verify(args.dir, variant)
        session = m.open_session(path, args.device)
        inputs, outputs = m.describe(session)
        _show(f"{kind} {variant.file} (sha256 ok, providers {session.get_providers()})", inputs, outputs)
        problems = m.check_against_meta(inputs, outputs, input_name, size, expected)
        batch = 2
        x = np.random.default_rng(0).random((batch, 3, size, size), dtype=np.float32)
        session.run(None, {input_name: x})  # warm-up
        t0 = time.perf_counter()
        runs = 5
        for _ in range(runs):
            got = session.run(None, {input_name: x})
        ms = (time.perf_counter() - t0) / (runs * batch) * 1000
        shapes = {o.name: a.shape for o, a in zip(outputs, got, strict=True)}
        problems += m.check_run_shapes(shapes, batch, expected)
        print(f"    run (batch {batch}): { {k: list(v) for k, v in shapes.items()} }, {ms:.1f} ms/image")
        if problems:
            failed = True
            for p in problems:
                print(f"    MISMATCH: {p}")
        else:
            print("    matches metadata")
    return 1 if failed else 0


def _cmd_cameras(args: argparse.Namespace) -> int:
    """List the cameras; with --check, open each index, measure it, and show a labelled snapshot."""
    from dualcam.capture.camera import CameraThread, open_opencv
    from dualcam.capture.devices import system_cameras

    cams = system_cameras()
    for i, c in enumerate(cams):
        print(f"  {i}: {c.name}  ({c.kind}, {c.unique_id})")
    if not cams:
        print("  no cameras found")
    if not args.check:
        return 0
    import cv2

    tiles = []
    for i, c in enumerate(cams):
        try:
            thread = CameraThread(i, open_opencv(i, args.width, args.height, args.fps), c.name).start()
        except RuntimeError as e:
            print(f"  index {i}: {e}")
            continue
        time.sleep(3)
        frame, fps = thread.latest(), thread.fps()
        thread.stop()
        if frame is None:
            print(f"  index {i}: opened but no frame")
            continue
        h, w = frame.image.shape[:2]
        print(f"  index {i}: {w}x{h} at {fps:.1f} fps (expected: {c.name})")
        tile = cv2.resize(frame.image, (w * 300 // h, 300))
        cv2.putText(tile, f"index {i}: {c.name}?", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(tile)
    if tiles:
        cv2.imshow("dualcam cameras: is each label right? any key closes", np.hstack(tiles))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    from dualcam.capture import preview
    from dualcam.capture.camera import CameraThread, open_opencv
    from dualcam.capture.devices import resolve, system_cameras
    from dualcam.capture.recorder import validate_scramble
    from dualcam.capture.report import format_report, session_report

    try:
        scramble = validate_scramble(args.scramble)
        cams = system_cameras()
        indices = [resolve(args.cam0, cams), resolve(args.cam1, cams)]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if indices[0] == indices[1]:
        print("error: --cam0 and --cam1 are the same camera", file=sys.stderr)
        return 2
    threads = []
    try:
        for cam_id, index in enumerate(indices):
            name = cams[index].name if index < len(cams) else f"camera {index}"
            source = open_opencv(index, args.width, args.height, args.fps)
            threads.append(CameraThread(cam_id, source, name).start())
        session = preview.run(threads, indices, args.out, scramble, args.fps, (args.width, args.height))
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        for t in threads:
            t.stop()
    if session is None:
        print("nothing recorded")
        return 0
    print(f"recorded {session}")
    print(format_report(session_report(session)))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from dualcam.capture.report import format_report, session_report

    if not (args.session / "session.json").exists():
        print(f"error: {args.session} is not a session (no session.json)", file=sys.stderr)
        return 2
    print(format_report(session_report(args.session)))
    return 0


def _session_arg(path: Path) -> Path | None:
    if not (path / "session.json").exists():
        print(f"error: {path} is not a session (no session.json)", file=sys.stderr)
        return None
    return path


def _cmd_read(args: argparse.Namespace) -> int:
    from dualcam.vision.coverage import format_coverage
    from dualcam.vision.read_session import read_session

    if _session_arg(args.session) is None:
        return 2
    print(f"reading {args.session}")
    report = read_session(
        args.session,
        args.models,
        args.device,
        debug=not args.no_debug,
        mirror_frames=args.mirror_frames,
        window_ms=args.window,
    )
    print(format_coverage(report))
    return 0


def _cmd_coverage(args: argparse.Namespace) -> int:
    from dualcam.vision.coverage import coverage, format_coverage
    from dualcam.vision.read_session import load_readings

    if _session_arg(args.session) is None:
        return 2
    if not (args.session / "readings.jsonl").exists():
        print(f"error: no readings in {args.session}: run `dualcam read` first", file=sys.stderr)
        return 2
    print(format_coverage(coverage(load_readings(args.session), args.window)))
    return 0


def _cams(spec: str) -> set[int] | None:
    return None if spec == "both" else {int(c) for c in spec.split(",")}


def _options(args: argparse.Namespace):
    from dualcam.decode.beam import Options

    return Options(beam=args.beam, move_cost=args.move_cost)


def _cmd_decode(args: argparse.Namespace) -> int:
    import json

    from dualcam.decode.session import decode_session

    if _session_arg(args.session) is None:
        return 2
    print(f"decoding {args.session} (cameras: {args.cams})")
    result = decode_session(
        args.session, _cams(args.cams), _options(args), hold=args.hold, scramble_part=not args.solve_only
    )
    out = args.session / ("moves.json" if args.cams == "both" else f"moves_cam{args.cams.replace(',', '')}.json")
    out.write_text(json.dumps(result, indent=2))
    for part in result["parts"]:
        print(f"  {part['name']}: {part['simplified']}")
    print(f"wrote {out}")
    return 0


def _cmd_analyse(args: argparse.Namespace) -> int:
    import json

    from dualcam.decode.session import reanalyse

    if _session_arg(args.session) is None:
        return 2
    result = reanalyse(args.session)
    (args.session / "moves.json").write_text(json.dumps(result, indent=2))
    a = result["analysis"]
    c = a["cfop"]
    print(
        f"  cross {c['cross_colour']}, {c['moves']} moves in {c['total_ms'] / 1000:.2f} s; "
        f"OLL {a.get('oll_case')}, PLL {a.get('pll_case')}"
    )
    for st in c["stages"]:
        print(
            f"    {st['name']:6s} {st['time_ms'] / 1000:5.2f} s  recognition {st['recognition_ms'] / 1000:4.2f} s  "
            f"{len(st['moves']):2d} moves  {st['tps']:.2f} tps"
        )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    """Decode the scramble part three ways (both cameras, each alone) and compare with the scramble."""
    import json

    from dualcam.decode.session import decode_session

    if _session_arg(args.session) is None:
        return 2
    rows = []
    hold = args.hold
    for spec in ("both", "0", "1"):
        print(f"cameras {spec}:")
        result = decode_session(args.session, _cams(spec), _options(args), hold=hold)
        hold = result["hold"]  # found once, with both cameras
        if spec == "both":  # the app shows this one
            (args.session / "moves.json").write_text(json.dumps(result, indent=2))
        for part in result["parts"]:
            rows.append(
                {
                    "cams": spec,
                    **{k: part[k] for k in ("name", "met", "agreement", "edit_distance")},
                    "moves": len(part["simplified"].split()),
                }
            )
    (args.session / "eval.json").write_text(json.dumps(rows, indent=2))
    print("\n  cameras  part       met    agreement  moves  edit distance to scramble")
    for r in rows:
        ed = "" if r["edit_distance"] is None else str(r["edit_distance"])
        print(f"  {r['cams']:7s}  {r['name']:9s}  {r['met']!s:5s}  {r['agreement']:9.2f}  {r['moves']:5d}  {ed}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    import threading
    import webbrowser

    import uvicorn

    from dualcam.ui.server import create_app

    url = f"http://127.0.0.1:{args.port}/"
    print(f"DualCam Cube at {url} (ctrl-C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(args.root), host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    """The timer app: both cameras live, set-up check, hold-space timer recording each solve, background decoding."""
    import subprocess
    import threading
    import webbrowser

    import uvicorn

    from dualcam.capture.camera import open_checked
    from dualcam.capture.devices import resolve, system_cameras
    from dualcam.capture.rig import Rig
    from dualcam.ui.jobs import Jobs
    from dualcam.ui.server import create_app

    cams = system_cameras()
    sources = []
    pictures: list = []  # the first picture of each camera opened at start: the next must not be the same one
    actual: list[int] = []

    def checked(index: int):
        got, source, picture = open_checked(index, pictures, args.width, args.height, args.fps)
        pictures.append(picture)
        actual.append(got)
        return source

    def first(spec: str, found) -> int:
        """A camera given as alternatives in order ("camo,iphone": Camo over USB, else the iPhone over Continuity)."""
        errors = []
        for part in spec.split(","):
            try:
                return resolve(part.strip(), found)
            except ValueError as e:
                errors.append(str(e))
        raise ValueError("; ".join(errors))

    for spec in (args.cam0, args.cam1):
        try:
            index = first(spec, cams)
            name = cams[index].name if index < len(cams) else f"camera {index}"
            sources.append((name, index, lambda i=index: checked(i)))
        except ValueError as e:  # not listed now (an iPhone asleep): kept in its place, the app retries it
            print(f"warning: {e}", file=sys.stderr)

            def missing(e=e):
                raise RuntimeError(str(e))

            sources.append((spec, -1, missing))
    args.root.mkdir(parents=True, exist_ok=True)

    def reopen(name: str):
        """Find a camera again by its exact name (macOS renumbers cameras as they come and go) and open it."""
        found = system_cameras()
        index = next((i for i, c in enumerate(found) if c.name == name), None)
        if index is None:  # asked for by part of its name ("camo,iphone") when it was missing at start
            try:
                index = first(name, found)
            except ValueError:
                index = None
        if index is None:
            raise RuntimeError("macOS does not list it: keep the phone near the Mac, Wi-Fi and Bluetooth on")
        # the other cameras' pictures: the number may point at one of them, or at a listed camera sending nothing
        others = [f for c in rig.cams if c.name != name and (f := rig.latest(c.cam_id)) is not None]
        got, source, _ = open_checked(index, others, args.width, args.height, args.fps)
        return got, source, found[index].name

    rig = Rig(sources, args.root, args.fps, (args.width, args.height), reopen=reopen)
    if len(actual) == len(rig.indices):
        rig.indices = actual  # the numbers the cameras really opened at
    for e in rig.errors:
        print(f"warning: {e}", file=sys.stderr)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"DualCam timer at {url} (ctrl-C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    jobs = Jobs()
    # Processing left running by an earlier run of the app (it restarted): stopped, then everything not processed
    # queued again, so nothing is lost or processed twice
    subprocess.run(
        ["pkill", "-f", r"-m dualcam(\.ui\.worker| (read .*--no-debug|decode .*--solve-only))"],
        capture_output=True,
    )
    resumed = jobs.resume(args.root)
    if resumed:
        print(f"processing again: {', '.join(resumed)}")
    try:
        # the camera previews are endless streams: don't wait for them to finish when stopping
        uvicorn.run(
            create_app(args.root, rig, jobs),
            host="127.0.0.1",
            port=args.port,
            log_level="warning",
            timeout_graceful_shutdown=2,
        )
    finally:
        jobs.close()
        rig.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dualcam")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cameras", help="list the cameras (--check: open each and show a snapshot)")
    c.add_argument("--check", action="store_true")
    c.add_argument("--width", type=int, default=1280)
    c.add_argument("--height", type=int, default=720)
    c.add_argument("--fps", type=int, default=30)
    c.set_defaults(func=_cmd_cameras)
    r = sub.add_parser("record", help="record both cameras (space starts/stops, q quits)")
    r.add_argument("--scramble", required=True)
    r.add_argument("--cam0", default="facetime", help="index or part of the name (default: facetime)")
    r.add_argument("--cam1", default="iphone", help="index or part of the name (default: iphone)")
    r.add_argument("--width", type=int, default=1280)
    r.add_argument("--height", type=int, default=720)
    r.add_argument("--fps", type=int, default=30)
    r.add_argument("--out", type=Path, default=Path("data/sessions"))
    r.set_defaults(func=_cmd_record)
    rp = sub.add_parser("report", help="frame rates and camera skew of a recorded session")
    rp.add_argument("session", type=Path)
    rp.set_defaults(func=_cmd_report)
    rd = sub.add_parser("read", help="run the detector and reader over a session's videos")
    rd.add_argument("session", type=Path)
    rd.add_argument("--models", type=Path, default=m.DEFAULT_DIR)
    rd.add_argument("--device", choices=["auto", "cpu", "coreml"], default="auto")
    rd.add_argument("--no-debug", action="store_true", help="skip the annotated videos")
    rd.add_argument("--mirror-frames", type=int, default=0, help="frames with a cube also read mirrored (0: none)")
    rd.add_argument("--window", type=float, default=250.0, help="coverage window, ms")
    rd.set_defaults(func=_cmd_read)
    cv = sub.add_parser("coverage", help="coverage report from a session's readings")
    cv.add_argument("session", type=Path)
    cv.add_argument("--window", type=float, default=250.0)
    cv.set_defaults(func=_cmd_coverage)
    for name, func, text in (
        ("decode", _cmd_decode, "find the moves of a session (scramble part too when it starts solved)"),
        ("eval", _cmd_eval, "decode with both cameras and each alone; compare the scramble part with the scramble"),
    ):
        d = sub.add_parser(name, help=text)
        d.add_argument("session", type=Path)
        if name == "decode":
            d.add_argument("--cams", default="both", help="both, 0, 1 (default both)")
            d.add_argument("--solve-only", action="store_true", help="skip decoding the scramble part (faster)")
        d.add_argument("--hold", default=None, help="how the cube was held to scramble, e.g. 'x2 y2' (default: found)")
        d.add_argument("--beam", type=int, default=1024)
        d.add_argument("--move-cost", type=float, default=1.8)
        d.set_defaults(func=func)
    f = sub.add_parser("fetch-models", help="download and checksum cubevision's v7 models")
    f.add_argument("--dir", type=Path, default=m.DEFAULT_DIR)
    f.set_defaults(func=_cmd_fetch_models)
    s = sub.add_parser("models", help="load the models and check their I/O against the metadata")
    s.add_argument("--dir", type=Path, default=m.DEFAULT_DIR)
    s.add_argument("--device", choices=["auto", "cpu", "coreml"], default="auto")
    s.set_defaults(func=_cmd_models)
    an = sub.add_parser("analyse", help="redo a decoded solve's notation, CFOP split and cases (no decoding)")
    an.add_argument("session", type=Path)
    an.set_defaults(func=_cmd_analyse)
    ap = sub.add_parser("app", help="the timer: cameras live, set-up check, hold space to time, solves decoded")
    ap.add_argument("--root", type=Path, default=Path("data/sessions"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--cam0", default="facetime")
    ap.add_argument("--cam1", default="camo,iphone", help="name parts, in order of preference")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-browser", action="store_true")
    ap.set_defaults(func=_cmd_app)
    u = sub.add_parser("ui", help="open the replay app in the browser (local only)")
    u.add_argument("--root", type=Path, default=Path("data/sessions"))
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--no-browser", action="store_true")
    u.set_defaults(func=_cmd_ui)
    args = p.parse_args(argv)
    try:
        return args.func(args)
    except m.ModelError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
