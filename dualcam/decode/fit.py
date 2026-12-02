"""How well a recording fits a cube state over time: per 250 ms bin, and over the best second."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dualcam.decode.readings import Prepared

# Score bins for finding when the cube shows a state, ms
BIN_MS = 250.0
# Readings a second of the recording needs to judge a state's fit by (see `smooth_fit`)
MIN_WINDOW_READINGS = 3


def fit_bins(prepared: list[Prepared], state: np.ndarray, misread: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean of (reading's score for `state` − its best possible) per time bin: near 0 where the cube shows `state`."""
    keep = float(np.log(1 - misread))
    t = np.array([p.start for p in prepared])
    v = np.array([float(p.score(state[None], keep)[0]) - p.bound(keep) for p in prepared])
    bins = np.floor(t / BIN_MS).astype(int)
    n = bins.max() + 1 if len(bins) else 0
    sums = np.bincount(bins, weights=v, minlength=n)
    counts = np.bincount(bins, minlength=n)
    with np.errstate(invalid="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan), counts


def smooth_fit(
    f: np.ndarray, counts: np.ndarray, width: int = 4, min_readings: int = MIN_WINDOW_READINGS
) -> np.ndarray:
    """Mean fit over each `width` bins around a bin, empty bins left out (before the timer starts only 1 frame in 4 is
    read, and an empty bin counted as a bad fit made the scramble look not done as written); −inf where the bins hold
    fewer than `min_readings` readings in all, so a few lucky readings cannot win."""
    ok = np.isfinite(f)
    k = np.ones(width)
    sums = np.convolve(np.where(ok, f, 0.0), k, mode="same")
    bins = np.convolve(ok.astype(np.float64), k, mode="same")
    n = np.convolve(counts.astype(np.float64), k, mode="same")
    return np.where((bins > 0) & (n >= min_readings), sums / np.maximum(bins, 1.0), -np.inf)


def best_fit(f: np.ndarray, counts: np.ndarray) -> float:
    """How well the best second of the recording fits a state (see `smooth_fit`); −30 with no readings at all."""
    if not np.isfinite(f).any():
        return -30.0
    smooth = smooth_fit(f, counts)
    return float(smooth.max()) if np.isfinite(smooth).any() else float(np.nanmax(f))


@dataclass
class Window:
    start: float
    end: float
    fit: float  # mean fit over it (0 = perfect)


def state_window(prepared: list[Prepared], state: np.ndarray, misread: float, slack: float = 4.0) -> Window | None:
    """The stretch of time when the cube shows `state`: the best second, widened while the fit stays near it."""
    f, _ = fit_bins(prepared, state, misread)
    if not np.isfinite(f).any():
        return None
    smooth = np.convolve(np.nan_to_num(f, nan=-30.0), np.ones(4) / 4, mode="same")
    k = int(np.argmax(smooth))
    lo = hi = k
    while lo > 0 and smooth[lo - 1] >= smooth[k] - slack:
        lo -= 1
    while hi + 1 < len(smooth) and smooth[hi + 1] >= smooth[k] - slack:
        hi += 1
    return Window(lo * BIN_MS, (hi + 1) * BIN_MS, float(smooth[k]))
