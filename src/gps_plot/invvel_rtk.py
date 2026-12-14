"""RTK speeds for the inverse-velocity figure, gated by their own noise
(BGÓ 2026-12-13: "if movements are large enough for a given time window it
is perfectly good to use").

The daily lane finds the onset and makes the forecast; between two daily
solutions the RTK says whether the slope still speeds up. An RTK speed is
shown only where it stands ``k`` σ above zero along the motion, σ the
window's own: what an hourly series of a few mm noise can resolve depends
on the window, so a 6 h speed is kept only when it is large, a 48 h one
already at a few mm/d.

The chain is the RTK rate rule's (:mod:`gps_plot.rtk_rate`): 10-min medians
of the fixed one-minute solutions, coarse despike, minus the sidereal
multipath model, 1-h medians; per window W and end time a least-squares
rate over (end − W, end] with the window's hours spanning it
(:data:`rtk_rate.EDGE_FRAC`), its σ the larger of the line's white σ and
the repeatability of the W-rates over the days before (1.4826·MAD about a
line, :func:`rtk_rate.repeat_sigma`). Here the rate is projected on the
pair's motion azimuth (``directions: motion``), and the σ with it.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from gps_plot import rtk_rate

#: the windows [h]: short enough to add something between daily solutions
WINDOWS_H: tuple[float, ...] = (6.0, 12.0, 24.0, 48.0)
#: a speed is shown when it stands this many σ above zero
SIGMA_K = 3.0
#: the repeatability's look-back [d]
HISTORY_DAYS = 7.0
#: a speed is shown only when it held in PERSIST[0] of the last PERSIST[1]
#: hours (a lone hour is a glitch: a data gap, a re-fix) ...
PERSIST = (3, 4)
#: ... and, for the shorter windows, the longest window moves the same way
#: CONFIRM_K σ or more (rtk_rate's confirm_sigma, BGÓ 2026-11-23)
CONFIRM_K = 2.0
#: a speed is the reference station's, not the pair's, when every other
#: pair to the same reference has a speed along the same azimuth within
#: SHARED_K σ of it and their mean stands SHARED_K σ above zero
#: (polar_rtk.shared_rate; BGÓ 2026-12-14: all SKFC pairs 10–17 mm off
#: 04–08 UTC 14 Dec, the short local pairs still)
SHARED_K = 2.0
#: a sibling pair needs this many hours to calibrate its σ on
MIN_CAL_HOURS = 48


@dataclass(frozen=True)
class RtkSpeeds:
    """Hourly gated speeds along the motion, one column per window."""

    times: pd.DatetimeIndex
    windows_h: tuple[float, ...]
    #: (n, W) speed along the azimuth [mm/d]
    speed: np.ndarray
    #: (n, W) its σ [mm/d]
    sigma: np.ndarray
    k: float
    #: (n, W) the speed is the reference's (:func:`shared_mask`); None: not
    #: checked
    shared: np.ndarray | None = None

    @property
    def significant(self) -> np.ndarray:
        """(n, W) the speed stands ``k`` σ above zero (moving downslope),
        and is not the reference's motion (:attr:`shared`)."""
        with np.errstate(invalid="ignore"):
            out = np.isfinite(self.speed) & (self.speed > self.k * self.sigma)
        if self.shared is not None:
            out &= ~self.shared
        return out

    @property
    def shown(self) -> np.ndarray:
        """(n, W) :attr:`significant`, held in :data:`PERSIST` hours, and
        (shorter windows) confirmed by the longest window at
        :data:`CONFIRM_K` σ."""
        sig = self.significant
        need, of = PERSIST
        out = np.zeros_like(sig)
        for j in range(sig.shape[1]):
            run = np.convolve(sig[:, j].astype(int), np.ones(of, int), "full")
            out[:, j] = sig[:, j] & (run[: len(sig)] >= need)
        with np.errstate(invalid="ignore"):
            longest = np.nan_to_num(self.speed[:, -1] > CONFIRM_K * self.sigma[:, -1])
        out[:, :-1] &= longest[:, None].astype(bool)
        return out

    def latest(self) -> list[dict[str, float | bool | None]]:
        """The newest row per window (JSON-ready)."""
        out: list[dict[str, float | bool | None]] = []
        if not len(self.times):
            return out
        sig = self.shown[-1]
        for j, w in enumerate(self.windows_h):
            v, s = float(self.speed[-1, j]), float(self.sigma[-1, j])
            out.append({
                "window_h": w,
                "speed": round(v, 2) if np.isfinite(v) else None,
                "sigma": round(s, 2) if np.isfinite(s) else None,
                "significant": bool(sig[j]),
            })  # fmt: skip
        return out


def along(rates: np.ndarray, azimuth: float) -> np.ndarray:
    """(…, 3) N/E/U rates → (…) the component along ``azimuth`` [deg]."""
    a = np.radians(azimuth)
    out: np.ndarray = rates[..., 0] * np.cos(a) + rates[..., 1] * np.sin(a)
    return out


def gated_speeds(
    h: pd.DataFrame,
    azimuth: float,
    ends: pd.DatetimeIndex,
    windows_h: Sequence[float] = WINDOWS_H,
    k: float = SIGMA_K,
    history_days: float = HISTORY_DAYS,
    quiet_sigma: Sequence[float] | None = None,
) -> RtkSpeeds:
    """Speeds along ``azimuth`` at each of ``ends`` per window, with their σ.

    Args:
        h: 1-h medians, columns N, E, U [mm] (:func:`rtk_rate.hourly`).
        azimuth: the motion direction, clockwise from north [deg].
        ends: the end times (hourly).
        windows_h: the regression windows [h].
        k: the σ factor of :attr:`RtkSpeeds.significant`.
        history_days: the repeatability's look-back [d].
        quiet_sigma: per window, the σ calibrated on a quiet period
            (:func:`calibrate`); then σ = max(white, quiet) and the live
            repeatability is not used (during a run-up the window rates
            curve, and their scatter about a line counts the acceleration
            as noise).

    Returns:
        :class:`RtkSpeeds`; NaN where a window does not span its data or
        the look-back holds fewer than six rates.
    """
    n = len(ends)
    speed = np.full((n, len(windows_h)), np.nan)
    sigma = np.full((n, len(windows_h)), np.nan)
    if not n or h.empty:
        return RtkSpeeds(ends, tuple(windows_h), speed, sigma, k)
    for j, w in enumerate(windows_h):
        back = max(history_days, 4.0 * w / 24.0)
        # every hour from the look-back's start to the last end, once
        grid = pd.date_range(ends[0] - pd.Timedelta(days=back), ends[-1], freq="1h")
        got = rtk_rate.window_rates(h, w, grid)
        v = along(got[0], azimuth)
        a_rad = np.radians(azimuth)
        white = np.hypot(np.cos(a_rad) * got[1][:, 0], np.sin(a_rad) * got[1][:, 1])
        t_days = np.asarray((grid - grid[0]) / pd.Timedelta(days=1), float)
        pos = grid.get_indexer(ends)
        lag = int(round(back * 24))
        for i, p in enumerate(pos):
            if p < 0 or not np.isfinite(v[p]):
                continue
            if quiet_sigma is not None:
                speed[i, j] = v[p]
                sigma[i, j] = max(float(white[p]), float(quiet_sigma[j]))
                continue
            a = max(p - lag, 0)
            ok = np.isfinite(v[a:p])
            if ok.sum() < 6:
                continue
            past = v[a:p][ok]
            tt = t_days[a:p][ok]
            line = np.polyfit(tt, past, 1)
            r = past - np.polyval(line, tt)
            rep = 1.4826 * float(np.median(np.abs(r - np.median(r))))
            speed[i, j] = v[p]
            sigma[i, j] = max(float(white[p]), rep)
    return RtkSpeeds(ends, tuple(windows_h), speed, sigma, k)


def calibrate(
    h: pd.DataFrame,
    azimuth: float,
    windows_h: Sequence[float] = WINDOWS_H,
    motion: pd.Series | None = None,
) -> list[float]:
    """Per window, the robust σ (1.4826·MAD) of the hourly window speeds
    along ``azimuth`` over ``h`` [mm/d], less ``motion`` (the daily
    solutions' displacement along the azimuth at the hours of ``h``, mm)
    when given, so a real pulse in the calibration span is not noise."""
    hh = h.copy()
    if motion is not None:
        a = np.radians(azimuth)
        m = motion.reindex(hh.index).to_numpy(float)
        hh["N"] = hh["N"] - m * np.cos(a)
        hh["E"] = hh["E"] - m * np.sin(a)
    out = []
    for w in windows_h:
        got = rtk_rate.window_rates(hh, w, hh.index)
        v = along(got[0], azimuth)
        v = v[np.isfinite(v)]
        out.append(
            float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else np.nan
        )
    return out


def shared_mask(
    speeds: RtkSpeeds, others: Sequence[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """(n, W) where the pair's speed is the reference's motion: there is
    another pair to the same reference, each has a speed there (``others``:
    ``(speed, sigma)``, (n, W) each, along the same azimuth) within
    :data:`SHARED_K` σ of the pair's, and their mean stands
    :data:`SHARED_K` σ above zero."""
    shape = speeds.speed.shape
    if not others:
        return np.zeros(shape, dtype=bool)
    out = np.ones(shape, dtype=bool)
    total = np.zeros(shape)
    var = np.zeros(shape)
    with np.errstate(invalid="ignore"):
        for v, sg in others:
            out &= np.isfinite(v) & np.isfinite(sg)
            out &= np.abs(speeds.speed - v) <= SHARED_K * np.hypot(speeds.sigma, sg)
            total = total + np.nan_to_num(v)
            var = var + np.nan_to_num(sg) ** 2
        n = len(others)
        out &= np.abs(total / n) > SHARED_K * np.sqrt(var) / n
    return np.asarray(out & np.isfinite(speeds.speed), dtype=bool)


#: RTK history read for the overlay [d]: the shown span, the look-back of
#: the calibration and the sidereal filter's warm-up
SHOW_DAYS = 30.0
WARMUP_DAYS = 8.0


def pair_speeds(
    pair: str,
    azimuth: float,
    end: dt.datetime,
    config: Any,
    motion: tuple[np.ndarray, np.ndarray] | None = None,
    days: float = SHOW_DAYS,
) -> tuple[RtkSpeeds, list[float]]:
    """The gated RTK speeds of ``pair`` over the ``days`` before ``end``
    and the window σ they were judged by.

    The σ is calibrated on the same span less ``motion`` (``(t_days,
    displacement)``: the daily solutions along the azimuth, days since
    1970 and mm), so a real pulse does not count as noise.
    """
    from geo_dataread.rtk_read import list_baselines, rtk_dir

    from gps_plot.cli import common
    from gps_plot.rtk_status import rtk_reader

    read = rtk_reader(list_baselines(rtk_dir(common.config_dir(config, "rtk_dir"))))
    start = end - dt.timedelta(days=days + WARMUP_DAYS)
    t, y = read(pair, start, end)
    if not np.size(t):
        raise ValueError(f"{pair}: no fixed RTK solutions since {start:%Y-%m-%d}")
    h = rtk_rate.hourly(t, y)
    steady = h[h.index >= h.index[0] + pd.Timedelta(days=WARMUP_DAYS)]
    m = None
    if motion is not None:
        x = (
            np.asarray(steady.index.values.astype("datetime64[s]").astype(float))
            / 86400
        )
        m = pd.Series(np.interp(x, motion[0], motion[1]), index=steady.index)
    quiet = calibrate(steady, azimuth, motion=m)
    ends = pd.date_range(
        pd.Timestamp(end).floor("1h") - pd.Timedelta(days=days),
        pd.Timestamp(end).floor("1h"), freq="1h",
    )  # fmt: skip
    speeds = gated_speeds(h, azimuth, ends, quiet_sigma=quiet)
    from gps_plot.polar_rtk import sibling_pairs

    others = []
    names = list_baselines(rtk_dir(common.config_dir(config, "rtk_dir")))
    for other in sibling_pairs(pair, names):
        try:
            to, yo = read(other, start, end)
        except (OSError, ValueError):
            continue
        if not np.size(to):
            continue
        ho = rtk_rate.hourly(to, yo)
        steady_o = ho[ho.index >= ho.index[0] + pd.Timedelta(days=WARMUP_DAYS)]
        if len(steady_o) < MIN_CAL_HOURS:  # a new pair: calibrate on what it has
            steady_o = ho
        if len(steady_o) < MIN_CAL_HOURS:
            continue
        got = gated_speeds(ho, azimuth, ends, quiet_sigma=calibrate(steady_o, azimuth))
        others.append((got.speed, got.sigma))
    shared = shared_mask(speeds, others) if others else None
    return dataclasses.replace(speeds, shared=shared), quiet
