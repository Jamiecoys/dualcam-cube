import numpy as np
import pytest

from dualcam.capture import sync


def test_frame_stats_steady_30fps():
    t = np.arange(301) * (1000 / 30)
    s = sync.frame_stats(t)
    assert s.frames == 301
    assert s.fps == pytest.approx(30.0)
    assert s.interval_p50_ms == pytest.approx(33.333, abs=1e-2)
    assert s.long_gaps == 0


def test_frame_stats_counts_drops():
    t = np.arange(100) * 33.3
    t = np.delete(t, [10, 50, 51])  # three frames dropped: two gaps
    assert sync.frame_stats(t).long_gaps == 2


def test_frame_stats_short():
    assert sync.frame_stats(np.array([5.0])).fps == 0.0


def test_nearest_offsets():
    a = np.arange(0, 1000, 33.3)
    b = a + 10
    off = sync.nearest_offsets(a, b)
    assert np.allclose(off, 10)


def _bursts(t, centres, width=60.0):
    return sum(np.exp(-0.5 * ((t - c) / width) ** 2) for c in centres)


@pytest.mark.parametrize("true_lag", [0.0, 37.0, -82.0, 140.0])
def test_estimate_lag_recovers_shift(true_lag):
    rng = np.random.default_rng(1)
    centres = np.sort(rng.uniform(500, 19500, 40))
    # A at 30 fps, B at an uneven ~29 fps with its own phase; B sees each event true_lag ms later
    t_a = np.arange(0, 20000, 1000 / 30)
    t_b = np.cumsum(rng.uniform(30, 39, 600)) + 7
    t_b = t_b[t_b < 20000]
    s_a = _bursts(t_a, centres) + rng.normal(0, 0.02, t_a.size)
    s_b = 0.6 * _bursts(t_b, centres + true_lag) + rng.normal(0, 0.02, t_b.size)
    lag = sync.estimate_lag(t_a, s_a, t_b, s_b)
    assert lag is not None
    assert lag.lag_ms == pytest.approx(true_lag, abs=4.0)
    assert lag.correlation > 0.8


def test_estimate_lag_needs_overlap_and_motion():
    t = np.arange(0, 1000, 33.3)
    assert sync.estimate_lag(t, np.ones_like(t), t, np.ones_like(t)) is None
    t = np.arange(0, 10000, 33.3)
    assert sync.estimate_lag(t, np.ones_like(t), t, np.ones_like(t)) is None


def test_motion_signal():
    thumbs = np.zeros((3, 4, 4), np.float32)
    thumbs[2] = 1.0
    t, s = sync.motion_signal(thumbs, np.array([0.0, 33.333, 66.667]))
    assert t.tolist() == pytest.approx([33.333, 66.667])
    assert s[0] == 0 and s[1] == pytest.approx(1.0, rel=1e-3)


def test_windowed_lags_track_a_constant_lag():
    rng = np.random.default_rng(2)
    centres = np.sort(rng.uniform(0, 30000, 120))
    t_a = np.arange(0, 30000, 1000 / 30)
    t_b = t_a + 11.0
    s_a = _bursts(t_a, centres, 40)
    s_b = _bursts(t_b, centres + 65.0, 40)
    lags = sync.windowed_lags(t_a, s_a, t_b, s_b)
    assert len(lags) >= 4
    assert all(abs(lag.lag_ms - 65.0) < 4 for lag in lags)


def test_estimate_lag_rejects_peak_at_search_edge():
    # one wide burst, B's 900 ms later: inside a ±500 ms search the correlation keeps rising towards +500
    t = np.arange(0, 20000, 1000 / 30)
    a = _bursts(t, [8000.0], width=400)
    b = _bursts(t, [8900.0], width=400)
    assert sync.estimate_lag(t, a, t, b, max_lag_ms=500) is None
    assert sync.estimate_lag(t, a, t, b, max_lag_ms=1500).lag_ms == pytest.approx(900, abs=3)
