"""Which cameras the system has, by name, and which OpenCV index opens each (macOS, AVFoundation)."""

from __future__ import annotations

import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraInfo:
    name: str
    unique_id: str
    kind: str


def system_cameras() -> list[CameraInfo]:
    """Video devices AVFoundation reports, sorted by unique ID: the order OpenCV's AVFoundation backend indexes them
    (checked against real devices with `dualcam cameras --check`). Empty off macOS."""
    if sys.platform != "darwin":
        return []
    import AVFoundation as AV

    types = [AV.AVCaptureDeviceTypeBuiltInWideAngleCamera]
    for name in (
        "AVCaptureDeviceTypeExternal",
        "AVCaptureDeviceTypeExternalUnknown",
        "AVCaptureDeviceTypeContinuityCamera",
    ):
        if hasattr(AV, name) and getattr(AV, name) not in types:
            types.append(getattr(AV, name))
    session = AV.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
        types, AV.AVMediaTypeVideo, 0
    )
    cams = [CameraInfo(str(d.localizedName()), str(d.uniqueID()), str(d.deviceType())) for d in session.devices()]
    return sorted(cams, key=lambda c: c.unique_id)


def resolve(spec: str, cameras: list[CameraInfo]) -> int:
    """A camera given as an index ("1") or a case-insensitive part of its name ("iphone") → OpenCV index."""
    if spec.isdigit():
        return int(spec)
    hits = [i for i, c in enumerate(cameras) if spec.lower() in c.name.lower()]
    if len(hits) != 1:
        names = ", ".join(f"{i}: {c.name}" for i, c in enumerate(cameras)) or "none found"
        raise ValueError(f"camera {spec!r} matches {len(hits)} cameras ({names})")
    return hits[0]
