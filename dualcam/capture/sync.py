"""Pure timing maths for two-camera recordings: frame rates, arrival jitter, and the lag between cameras.

All times are milliseconds on one monotonic clock (the capture process's). "Lag" is how much later camera B's
timestamp is than camera A's for the same physical event: the difference in capture-to-delivery latency. It is
measured by cross-correlating how much each picture changes over time (both cameras see the same hands).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class FrameStats:
    frames: int
    duration_ms: float
    fps: float
    interval_p50_ms: float
    interval_p95_ms: float
    interval_max_ms: float
    # Intervals over 1.5× the median: frames the camera or the pipeline dropped
    long_gaps: int

    def as_dict(self) -> dict:
        return asdict(self)


def frame_stats(t_ms: np.ndarray) -> FrameStats:
    t = np.asarray(t_ms, dtype=float)
    if t.size < 2:
        return FrameStats(int(t.size), 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    dt = np.diff(t)
    duration = float(t[-1] - t[0])
    p50 = float(np.median(dt))
    return FrameStats(
        frames=int(t.size),
        duration_ms=duration,
        fps=(t.size - 1) / duration * 1000 if duration > 0 else 0.0,
        interval_p50_ms=p50,
        interval_p95_ms=float(np.percentile(dt, 95)),
        interval_max_ms=float(dt.max()),
        long_gaps=int((dt > 1.5 * p50).sum()) if p50 > 0 else 0,
    )


def nearest_offsets(t_a: np.ndarray, t_b: np.ndarray) -> np.ndarray:
    """For each frame of A inside B's span, |t_a − nearest t_b| (ms): the sampling phase between the streams."""
    a, b = np.asarray(t_a, float), np.asarray(t_b, float)
    if a.size == 0 or b.size == 0:
        return np.empty(0)
    a = a[(a >= b[0]) & (a <= b[-1])]
    i = np.clip(np.searchsorted(b, a), 1, b.size - 1)
    return np.minimum(np.abs(a - b[i - 1]), np.abs(b[i] - a))


def motion_signal(thumbs: np.ndarray, t_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean absolute change between consecutive grey thumbnails, per 1/30 s; timed at the later frame."""
    thumbs = np.asarray(thumbs, dtype=np.float32)
    t = np.asarray(t_ms, dtype=float)
    if len(thumbs) < 2:
        return np.empty(0), np.empty(0)
    diff = np.abs(np.diff(thumbs, axis=0)).reshape(len(thumbs) - 1, -1).mean(axis=1)
    dt = np.maximum(np.diff(t), 1.0)
    return t[1:], diff * (1000 / 30) / dt


@dataclass(frozen=True)
class Lag:
    lag_ms: float  # B's timestamps minus A's for the same event; correct B by subtracting it
    correlation: float  # peak normalized correlation, 0..1: below ~0.3 the estimate is not to be trusted
    overlap_ms: float


def estimate_lag(
    t_a: np.ndarray, s_a: np.ndarray, t_b: np.ndarray, s_b: np.ndarray, max_lag_ms: float = 500.0, step_ms: float = 1.0
) -> Lag | None:
    """The lag of B behind A that best lines up their motion signals (None: too little overlap or no motion)."""
    t_a, s_a, t_b, s_b = (np.asarray(x, float) for x in (t_a, s_a, t_b, s_b))
    if t_a.size < 4 or t_b.size < 4:
        return None
    lo, hi = max(t_a[0], t_b[0]), min(t_a[-1], t_b[-1])
    if hi - lo < 4 * max_lag_ms:
        return None
    grid = np.arange(lo, hi, step_ms)
    a = np.interp(grid, t_a, s_a)
    b = np.interp(grid, t_b, s_b)
    a, b = a - a.mean(), b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return None
    a, b = a / na, b / nb
    k = int(max_lag_ms / step_ms)
    n = grid.size
    # c[j] for shift s = j − k: correlation of a(t) with b(t + s)
    shifts = np.arange(-k, k + 1)
    c = np.array([np.dot(a[max(0, -s) : n - max(0, s)], b[max(0, s) : n - max(0, -s)]) for s in shifts])
    j = int(np.argmax(c))
    if j == 0 or j == c.size - 1:
        return None  # best at the edge of the search: the true lag is outside it, or there is none to find
    shift = float(shifts[j])
    if 0 < j < c.size - 1:  # parabolic interpolation around the peak
        den = c[j - 1] - 2 * c[j] + c[j + 1]
        if den != 0:
            shift += 0.5 * (c[j - 1] - c[j + 1]) / den
    return Lag(lag_ms=shift * step_ms, correlation=float(c[j]), overlap_ms=float(hi - lo))


def windowed_lags(
    t_a: np.ndarray,
    s_a: np.ndarray,
    t_b: np.ndarray,
    s_b: np.ndarray,
    window_ms: float = 5000.0,
    max_lag_ms: float = 250.0,
    min_correlation: float = 0.3,
) -> list[Lag]:
    """The lag measured in consecutive windows, keeping the trustworthy ones: how stable the lag is."""
    t_a, s_a, t_b, s_b = (np.asarray(x, float) for x in (t_a, s_a, t_b, s_b))
    if t_a.size < 2 or t_b.size < 2:
        return []
    lo, hi = max(t_a[0], t_b[0]), min(t_a[-1], t_b[-1])
    out = []
    for start in np.arange(lo, hi - window_ms + 1, window_ms):
        # each signal widened by the largest lag, so shifted samples stay inside
        ma = (t_a >= start - max_lag_ms) & (t_a <= start + window_ms + max_lag_ms)
        mb = (t_b >= start - max_lag_ms) & (t_b <= start + window_ms + max_lag_ms)
        lag = estimate_lag(t_a[ma], s_a[ma], t_b[mb], s_b[mb], max_lag_ms=max_lag_ms)
        if lag is not None and lag.correlation >= min_correlation:
            out.append(lag)
    return out
