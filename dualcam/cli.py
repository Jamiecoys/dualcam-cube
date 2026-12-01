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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dualcam")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-models", help="download and checksum cubevision's v7 models")
    f.add_argument("--dir", type=Path, default=m.DEFAULT_DIR)
    f.set_defaults(func=_cmd_fetch_models)
    s = sub.add_parser("models", help="load the models and check their I/O against the metadata")
    s.add_argument("--dir", type=Path, default=m.DEFAULT_DIR)
    s.add_argument("--device", choices=["auto", "cpu", "coreml"], default="auto")
    s.set_defaults(func=_cmd_models)
    args = p.parse_args(argv)
    try:
        return args.func(args)
    except m.ModelError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
