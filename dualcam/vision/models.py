"""Loading cubevision's v7 ONNX models (Apache-2.0, see NOTICE) and checking them against their metadata.

The models' folder holds ``cube-detector.json`` and ``cube-reader.json`` next to the weights, as the
release zip ships them. Each variant's file is verified against the sha256 in its JSON before loading.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import onnxruntime as ort

Precision = Literal["fp32", "fp16"]
Device = Literal["auto", "cpu", "coreml"]

DEFAULT_DIR = Path("data/models/cubevision-models-v7")
MODELS_URL = "https://github.com/10FX/cubevision/releases/download/v0.5.0/cubevision-models-v7.zip"
# sha256 of the release zip as first downloaded on 2026-12-01 (same asset in releases v0.2.0 to v0.5.0)
MODELS_ZIP_SHA256 = "e8097c6c8c4250a71c9165e27b928305df52062f2779b4396e7b319afe5c32b3"

DETECTOR_OUTPUTS = ("box", "score")
READER_OUTPUTS = ("present", "stickers", "turning", "orientation")


class ModelError(RuntimeError):
    """The models are missing, corrupt, or do not match their metadata."""


@dataclass(frozen=True)
class Variant:
    file: str
    sha256: str
    size: int  # side of the square input, pixels


@dataclass(frozen=True)
class DetectorMeta:
    input: str
    size: int
    letterbox: float
    threshold: float
    crop_margin: float
    outputs: dict[str, list[int]]
    full: Variant  # fp16
    lite: Variant  # fp32


@dataclass(frozen=True)
class ReaderMeta:
    input: str
    ordered: bool  # stickers come in cube order (cells == "cube")
    outputs: dict[str, list[int]]
    full: Variant  # fp16
    lite: Variant  # fp32


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise ModelError(f"{path} is missing: run `dualcam fetch-models`")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ModelError(f"{path} is not valid JSON: {e}") from e


def _size(value: object, what: str) -> int:
    if not isinstance(value, int) or not 1 <= value <= 4096:
        raise ModelError(f"{what}: expected an image side in pixels, got {value!r}")
    return value


def load_detector_meta(model_dir: Path) -> DetectorMeta:
    d = _read_json(model_dir / "cube-detector.json")
    try:
        size = _size(d["input"]["size"], "detector input.size")

        def variant(kind: str) -> Variant:
            v = d["variants"][kind]
            return Variant(file=str(v["file"]), sha256=str(v["sha256"]), size=size)

        return DetectorMeta(
            input=str(d["input"]["name"]),
            size=size,
            letterbox=float(d["input"]["letterbox"]),
            threshold=float(d["threshold"]),
            crop_margin=float(d["cropMargin"]),
            outputs={k: list(v) for k, v in d["outputs"].items()},
            full=variant("full"),
            lite=variant("lite"),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ModelError(f"cube-detector.json does not describe a detector: {e!r}") from e


def load_reader_meta(model_dir: Path) -> ReaderMeta:
    r = _read_json(model_dir / "cube-reader.json")
    try:

        def variant(kind: str) -> Variant:
            v = r["variants"][kind]
            return Variant(file=str(v["file"]), sha256=str(v["sha256"]), size=_size(v["size"], f"reader {kind}.size"))

        return ReaderMeta(
            input=str(r["input"]["name"]),
            ordered=r.get("cells") == "cube",
            outputs={k: list(v) for k, v in r["outputs"].items()},
            full=variant("full"),
            lite=variant("lite"),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ModelError(f"cube-reader.json does not describe a reader: {e!r}") from e


def _safe_file(model_dir: Path, name: str) -> Path:
    """A file named by the metadata, kept inside the models' folder."""
    path = (model_dir / name).resolve()
    if model_dir.resolve() not in path.parents:
        raise ModelError(f"model file {name!r} points outside {model_dir}")
    return path


def verify(model_dir: Path, variant: Variant) -> Path:
    path = _safe_file(model_dir, variant.file)
    if not path.exists():
        raise ModelError(f"{path} is missing: run `dualcam fetch-models`")
    actual = sha256_of(path)
    if actual != variant.sha256:
        raise ModelError(f"{path.name}: sha256 {actual} does not match metadata {variant.sha256}")
    return path


def providers(device: Device) -> list[str]:
    available = ort.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "coreml":
        if "CoreMLExecutionProvider" not in available:
            raise ModelError("CoreML execution provider is not available in this onnxruntime build")
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider") if p in available]


# Where CoreML runs a model: ALL (it picks among CPU, GPU and Neural Engine), CPUAndNeuralEngine, CPUAndGPU
COREML_UNITS = "ALL"


def open_session(path: Path, device: Device = "auto", threads: int | None = None) -> ort.InferenceSession:
    """`threads`: CPU threads for this session (None: ONNX Runtime's default, all cores)."""
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if threads:
        opts.intra_op_num_threads = threads
    provs = providers(device)
    prov_list: list[str | tuple[str, dict[str, str]]] = []
    for p in provs:
        if p == "CoreMLExecutionProvider":
            cache = path.parent / ".coreml_cache"
            cache.mkdir(parents=True, exist_ok=True)
            prov_list.append(
                (p, {"ModelFormat": "NeuralNetwork", "MLComputeUnits": COREML_UNITS, "ModelCacheDirectory": str(cache)})
            )
        else:
            prov_list.append(p)
    return ort.InferenceSession(str(path), sess_options=opts, providers=prov_list)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: list[int | str | None]
    type: str


def describe(session: ort.InferenceSession) -> tuple[list[TensorInfo], list[TensorInfo]]:
    def info(xs) -> list[TensorInfo]:
        return [TensorInfo(x.name, list(x.shape), x.type) for x in xs]

    return info(session.get_inputs()), info(session.get_outputs())


def check_against_meta(
    inputs: list[TensorInfo], outputs: list[TensorInfo], input_name: str, size: int, expected: dict[str, list[int]]
) -> list[str]:
    """Mismatches between a session's I/O and the metadata (empty: all match). The batch axis is dynamic."""
    problems = []
    if len(inputs) != 1:
        problems.append(f"expected 1 input, found {len(inputs)}")
    else:
        i = inputs[0]
        if i.name != input_name:
            problems.append(f"input name {i.name!r}, metadata says {input_name!r}")
        if list(i.shape[1:]) != [3, size, size]:
            problems.append(f"input shape {i.shape}, metadata says [N, 3, {size}, {size}]")
        if i.type != "tensor(float)":
            problems.append(f"input type {i.type}, expected tensor(float)")
    found = {o.name: o for o in outputs}
    for name, shape in expected.items():
        if name not in found:
            problems.append(f"output {name!r} missing")
            continue
        declared = found[name].shape[1:]
        # A symbolic (str/None) dim is only known at run time: check_run_shapes covers it
        fixed = len(declared) == len(shape) and all(
            not isinstance(d, int) or d == e for d, e in zip(declared, shape, strict=True)
        )
        if not fixed:
            problems.append(f"output {name!r} declared {found[name].shape}, metadata says [N, {_dims(shape)}]")
    return problems


def _dims(shape: list[int]) -> str:
    return ", ".join(map(str, shape))


def check_run_shapes(got: dict[str, tuple[int, ...]], batch: int, expected: dict[str, list[int]]) -> list[str]:
    """Mismatches between the shapes a real run produced and the metadata."""
    problems = []
    for name, shape in expected.items():
        if name not in got:
            problems.append(f"run produced no {name!r}")
        elif list(got[name]) != [batch, *shape]:
            problems.append(f"run {name!r} shape {list(got[name])}, metadata says [{batch}, {_dims(shape)}]")
    return problems


def fetch_models(dest: Path = DEFAULT_DIR.parent) -> Path:
    """Download the release zip, check its sha256, unpack it. Returns the models' folder."""
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "cubevision-models-v7.zip"
    if not zip_path.exists() or sha256_of(zip_path) != MODELS_ZIP_SHA256:
        tmp = zip_path.with_suffix(".part")
        with urllib.request.urlopen(MODELS_URL) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        actual = sha256_of(tmp)
        if actual != MODELS_ZIP_SHA256:
            tmp.unlink()
            raise ModelError(f"downloaded zip sha256 {actual} != pinned {MODELS_ZIP_SHA256}")
        tmp.replace(zip_path)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            if root not in (root / member).resolve().parents:
                raise ModelError(f"zip member {member!r} would extract outside {dest}")
        z.extractall(dest)
    return dest / "cubevision-models-v7"
