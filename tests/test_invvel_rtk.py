"""invvel_rtk: RTK speeds gated by their own noise, on synthetic hourly data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gps_plot import invvel_rtk

AZ = 305.0


def _hourly(speed_of_day, days: float = 30.0, sigma: float = 4.0, seed: int = 1):
    """Hourly N/E/U medians [mm]: a motion along AZ with speed ``speed_of_day(t)``
    [mm/d] (t in days), white noise ``sigma``."""
    idx = pd.date_range("2026-11-01", periods=int(days * 24), freq="1h")
    t = np.arange(len(idx)) / 24.0
    disp = np.cumsum(speed_of_day(t)) / 24.0
    rng = np.random.default_rng(seed)
    a = np.radians(AZ)
    h = pd.DataFrame(
        {"N": disp * np.cos(a), "E": disp * np.sin(a), "U": np.zeros_like(t)},
        index=idx,
    )
    return h + rng.normal(0.0, sigma, h.shape)


def test_quiet_noise_shows_nothing() -> None:
    h = _hourly(lambda t: np.zeros_like(t))
    quiet = invvel_rtk.calibrate(h, AZ)
    assert quiet[0] > quiet[1] > quiet[2] > quiet[3] > 0  # shorter = noisier
    ends = h.index[8 * 24 :]
    g = invvel_rtk.gated_speeds(h, AZ, ends, quiet_sigma=quiet)
    assert g.significant.mean() < 0.02
    assert not g.shown.any()
    assert [r["significant"] for r in g.latest()] == [False] * 4


def test_a_fast_run_up_is_shown_and_tracks_the_speed() -> None:
    quiet = invvel_rtk.calibrate(_hourly(lambda t: np.zeros_like(t), seed=2), AZ)
    # 2 mm/d, then from day 20 a 1/v-linear run-up to failure on day 30.2
    h = _hourly(lambda t: np.where(t < 20, 2.0, 20.0 / np.maximum(30.2 - t, 0.2)))
    ends = h.index[20 * 24 :]
    g = invvel_rtk.gated_speeds(h, AZ, ends, quiet_sigma=quiet)
    shown = g.shown
    assert shown[-24:, -1].all()  # the 48 h window in the last day
    assert shown[-6:, :-1].any()  # and a shorter one near the end
    # speeds are the window mean: below the instantaneous truth, same order
    truth = 20.0 / (30.2 - (np.arange(len(h)) / 24.0)[-1])
    best = np.nanmax(np.where(shown[-1], g.speed[-1], np.nan))
    assert 0.3 * truth < best < 1.2 * truth


def test_a_lone_spike_is_not_shown() -> None:
    h = _hourly(lambda t: np.zeros_like(t), seed=3)
    quiet = invvel_rtk.calibrate(h, AZ)
    a = np.radians(AZ)
    h.iloc[-3:, 0] += 60 * np.cos(a)  # a 60 mm jump in the newest 3 h
    h.iloc[-3:, 1] += 60 * np.sin(a)
    g = invvel_rtk.gated_speeds(h, AZ, h.index[-48:], quiet_sigma=quiet)
    assert g.significant[-1, 0]  # the 6 h window sees it ...
    assert not g.shown[-1, 0]  # ... but neither held nor confirmed by 48 h


def test_along_projects_on_the_azimuth() -> None:
    rates = np.array([[np.cos(np.radians(AZ)), np.sin(np.radians(AZ)), 5.0]])
    assert np.allclose(invvel_rtk.along(rates, AZ), [1.0])
    assert np.allclose(invvel_rtk.along(rates, AZ + 180.0), [-1.0])


def test_a_speed_the_other_pairs_share_is_not_shown() -> None:
    times = pd.date_range("2026-12-14", periods=3, freq="1h")
    speed = np.array([[40.0], [40.0], [40.0]])
    sigma = np.full((3, 1), 5.0)
    sp = invvel_rtk.RtkSpeeds(times, (12.0,), speed, sigma, 3.0)
    same = (np.array([[38.0], [1.0], [np.nan]]), np.full((3, 1), 5.0))
    mask = invvel_rtk.shared_mask(sp, [same])
    assert mask[:, 0].tolist() == [True, False, False]
    import dataclasses

    gated = dataclasses.replace(sp, shared=mask)
    assert gated.significant[:, 0].tolist() == [False, True, True]
    assert not invvel_rtk.shared_mask(sp, []).any()
