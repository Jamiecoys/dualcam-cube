"""The detector and the reader on ONNX Runtime (cubevision's v7 models, fp32: the right choice on this Mac, see
docs/notes-from-refs.md). Batches are padded to a fixed size so the session never changes input shape mid-video."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dualcam.vision import models as m
from dualcam.vision.follow import Detection, Look
from dualcam.vision.geometry import letterbox, tensor, unletterbox
from dualcam.vision.readings import ReaderOutput

BATCH = 8
READER_BATCH = 16


class Session:
    """An onnxruntime session that falls back to the CPU, for good, when the CoreML provider fails a run (seen on
    this Mac: CoreML intermittently refuses a batch the CPU runs fine)."""

    def __init__(self, path: Path, device: m.Device, what: str, threads: int | None = None):
        self.path, self.what, self.threads = path, what, threads
        self.session = m.open_session(path, device, threads)
        self.fell_back: str | None = None

    def get_outputs(self):
        return self.session.get_outputs()

    def get_providers(self) -> list[str]:
        return self.session.get_providers()

    def run(self, names, feed):
        try:
            return self.session.run(names, feed)
        except Exception as e:
            if self.session.get_providers()[0] == "CPUExecutionProvider":
                raise
            self.fell_back = f"{type(e).__name__}: {str(e)[-160:]}"
            print(f"    warning: {self.what} failed on {self.session.get_providers()[0]}, continuing on the CPU")
            self.session = m.open_session(self.path, "cpu", self.threads)
            return self.session.run(names, feed)


def _batched(
    session, input_name: str, tensors: list[np.ndarray], pad: float, batch: int = BATCH
) -> list[list[np.ndarray]]:
    """Run `tensors` (each 3×S×S) in padded batches; per output, one array per tensor."""
    if len(tensors) == 1:
        return [[o[0]] for o in session.run(None, {input_name: tensors[0][None]})]
    outs: list[list[np.ndarray]] | None = None
    for i in range(0, len(tensors), batch):
        chunk = tensors[i : i + batch]
        x = np.full((batch, *chunk[0].shape), pad, np.float32)
        x[: len(chunk)] = np.stack(chunk)
        res = session.run(None, {input_name: x})
        if outs is None:
            outs = [[] for _ in res]
        for k, r in enumerate(res):
            outs[k].extend(r[: len(chunk)])
    return outs or []


class OnnxDetector:
    """On the CPU unless told otherwise: there it is faster than on CoreML on this Mac (20 vs 26 ms an image)."""

    def __init__(self, model_dir: Path, device: m.Device = "cpu", threads: int | None = None):
        self.meta = m.load_detector_meta(model_dir)
        self.session = Session(m.verify(model_dir, self.meta.lite), device, "detector", threads)
        self.crop_margin = self.meta.crop_margin
        names = [o.name for o in self.session.get_outputs()]
        self._box, self._score = names.index("box"), names.index("score")

    def look(self, looks: list[Look]) -> list[Detection | None]:
        if not looks:
            return []
        size, pad = self.meta.size, self.meta.letterbox
        squares = [letterbox(lk.frame.image, size, pad, lk.region) for lk in looks]
        outs = _batched(self.session, self.meta.input, [sq for sq, _ in squares], pad)
        found = []
        for (_, lb), boxed, score in zip(squares, outs[self._box], outs[self._score], strict=True):
            d = Detection(unletterbox(boxed, size, lb), float(score[0]))
            found.append(d if d.score >= self.meta.threshold and d.boxed.is_real() else None)
        return found


class OnnxReader:
    def __init__(self, model_dir: Path, device: m.Device = "auto", threads: int | None = None):
        self.meta = m.load_reader_meta(model_dir)
        self.size = self.meta.lite.size
        self.ordered = self.meta.ordered
        self.session = Session(m.verify(model_dir, self.meta.lite), device, "reader", threads)
        self._names = [o.name for o in self.session.get_outputs()]

    def run(self, tensors: list[np.ndarray]) -> list[ReaderOutput]:
        if not tensors:
            return []
        outs = dict(zip(self._names, _batched(self.session, self.meta.input, tensors, 0.0, READER_BATCH), strict=True))
        return [
            ReaderOutput(
                present=outs["present"][i].astype(np.float32),
                stickers=outs["stickers"][i].astype(np.float32).reshape(6, 9, 7),
                turning=float(outs["turning"][i].reshape(-1)[0]),
                orientation=outs["orientation"][i].astype(np.float32).reshape(3, 3) if "orientation" in outs else None,
            )
            for i in range(len(tensors))
        ]

    def read(self, crops: list[np.ndarray]) -> list[ReaderOutput]:
        """Crops: RGB uint8 squares of `size`."""
        for c in crops:
            if c.shape[:2] != (self.size, self.size):
                raise ValueError(f"a {c.shape} crop where the reader takes {self.size}x{self.size}")
        return self.run([tensor(c) for c in crops])
