import json
from pathlib import Path

import numpy as np
import pytest

from dualcam.vision import models as m


def _write_meta(d: Path, reader_size: int = 224) -> None:
    (d / "cube-detector.json").write_text(
        json.dumps(
            {
                "input": {"name": "image", "size": 320, "letterbox": 0.5},
                "outputs": {"box": [4], "score": [1]},
                "threshold": 0.5,
                "cropMargin": 1.5,
                "variants": {
                    "full": {"file": "d16.onnx", "sha256": "a"},
                    "lite": {"file": "d32.onnx", "sha256": "b"},
                },
            }
        )
    )
    (d / "cube-reader.json").write_text(
        json.dumps(
            {
                "input": {"name": "image"},
                "outputs": {"present": [6], "stickers": [6, 9, 7], "turning": [1], "orientation": [3, 3]},
                "cells": "cube",
                "variants": {
                    "full": {"file": "r16.onnx", "sha256": "c", "size": reader_size},
                    "lite": {"file": "r32.onnx", "sha256": "d", "size": reader_size},
                },
            }
        )
    )


def test_metadata_parses(tmp_path):
    _write_meta(tmp_path)
    det = m.load_detector_meta(tmp_path)
    rdr = m.load_reader_meta(tmp_path)
    assert det.size == 320 and det.crop_margin == 1.5 and det.full.file == "d16.onnx"
    assert rdr.ordered and rdr.full.size == 224 and rdr.outputs["stickers"] == [6, 9, 7]


def test_metadata_rejects_bad_size(tmp_path):
    _write_meta(tmp_path, reader_size=0)
    with pytest.raises(m.ModelError):
        m.load_reader_meta(tmp_path)


def test_missing_metadata(tmp_path):
    with pytest.raises(m.ModelError, match="fetch-models"):
        m.load_detector_meta(tmp_path)


def test_verify_checks_sha256(tmp_path):
    f = tmp_path / "x.onnx"
    f.write_bytes(b"hello")
    good = m.Variant("x.onnx", m.sha256_of(f), 1)
    assert m.verify(tmp_path, good) == f.resolve()
    with pytest.raises(m.ModelError, match="does not match"):
        m.verify(tmp_path, m.Variant("x.onnx", "0" * 64, 1))


def test_verify_rejects_path_traversal(tmp_path):
    with pytest.raises(m.ModelError, match="outside"):
        m.verify(tmp_path, m.Variant("../evil.onnx", "0", 1))


def test_check_against_meta_reports_mismatch():
    ins = [m.TensorInfo("image", ["batch", 3, 192, 192], "tensor(float)")]
    outs = [m.TensorInfo("present", ["batch", 6], "tensor(float)")]
    problems = m.check_against_meta(ins, outs, "image", 224, {"present": [6], "turning": [1]})
    assert any("input shape" in p for p in problems)
    assert any("'turning' missing" in p for p in problems)


def test_symbolic_dims_are_not_mismatches():
    outs = [m.TensorInfo("present", ["batch", "Sigmoid_dim_1"], "tensor(float)")]
    ins = [m.TensorInfo("image", ["batch", 3, 224, 224], "tensor(float)")]
    assert m.check_against_meta(ins, outs, "image", 224, {"present": [6]}) == []
    assert m.check_run_shapes({"present": (2, 6)}, 2, {"present": [6]}) == []
    assert m.check_run_shapes({"present": (2, 5)}, 2, {"present": [6]}) != []


# --- the real v7 models, when downloaded ---

real = pytest.mark.skipif(not (m.DEFAULT_DIR / "cube-reader.json").exists(), reason="models not downloaded")


@real
@pytest.mark.parametrize(
    "kind,variant", [("detector", "lite"), ("detector", "full"), ("reader", "lite"), ("reader", "full")]
)
def test_real_models_match_metadata(kind, variant):
    meta = m.load_detector_meta(m.DEFAULT_DIR) if kind == "detector" else m.load_reader_meta(m.DEFAULT_DIR)
    v = getattr(meta, variant)
    session = m.open_session(m.verify(m.DEFAULT_DIR, v), "cpu")
    ins, outs = m.describe(session)
    assert m.check_against_meta(ins, outs, meta.input, v.size, meta.outputs) == []
    x = np.zeros((2, 3, v.size, v.size), dtype=np.float32) + 0.5
    got = dict(zip([o.name for o in outs], session.run(None, {meta.input: x}), strict=True))
    assert m.check_run_shapes({k: v.shape for k, v in got.items()}, 2, meta.outputs) == []
    if kind == "reader":
        # probabilities: present, turning in [0, 1]; each sticker's 7 classes sum to 1
        assert np.all((got["present"] >= 0) & (got["present"] <= 1))
        np.testing.assert_allclose(got["stickers"].sum(-1), 1.0, atol=1e-2)
