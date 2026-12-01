"""Is the cube in front of the cameras scrambled as the scramble says? Read the latest frames, score the faces seen
against the scrambled state in every hold, and say so before the cuber starts."""

from __future__ import annotations

import numpy as np

from dualcam.decode.readings import Face, Reading, prepare
from dualcam.decode.session import holds, scrambled
from dualcam.vision.follow import CubeFollower, FrameRef
from dualcam.vision.geometry import square_crop
from dualcam.vision.readings import readings_from_output

# Per face read, against its best possible: a face right scores about 0, one that is not this cube about −10
MATCH_PER_FACE = -2.0
MISMATCH_PER_FACE = -6.0


def read_faces(image: np.ndarray, detector, reader) -> tuple[list[Face], np.ndarray | None]:
    """The faces one frame shows (and the reader's orientation output), or none."""
    import cv2

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    follower = CubeFollower(detector)
    box = follower.crop_batch([FrameRef(w, h, rgb)])[0]
    if box is None:
        return [], None
    out = reader.read([square_crop(rgb, box, reader.size)])[0]
    faces = [Face(f.center, f.stickers, f.rotation) for f in readings_from_output(out, reader.ordered, still=True)]
    return faces, out.orientation


def verify(images: list[np.ndarray | None], detector, reader, scramble: str, misread: float = 0.5) -> dict:
    faces = []
    for img in images:
        if img is not None:
            faces += read_faces(img, detector, reader)[0]
    if not faces:
        return {"verdict": "unknown", "faces": 0, "why": "no face can be read: hold the cube in view"}
    keep = float(np.log(1 - misread))
    # each camera's faces scored on their own (a face seen by both counts twice: two pieces of evidence)
    prepared = [p for p in (prepare(Reading(0, 0, 0, [f], None), misread) for f in faces) if p is not None]
    bound = sum(p.bound(keep) for p in prepared)
    best_h, best = "", -np.inf
    for h in holds():
        state = scrambled(scramble, h)[None]
        fit = sum(float(p.score(state, keep)[0]) for p in prepared) - bound
        if fit > best:
            best_h, best = h, fit
    per_face = best / len(prepared)
    verdict = (
        "ok"
        if per_face > MATCH_PER_FACE
        else "mismatch"
        if per_face < MISMATCH_PER_FACE and len(prepared) >= 2
        else "unknown"
    )
    return {"verdict": verdict, "faces": len(prepared), "fit_per_face": round(per_face, 2), "hold": best_h}
