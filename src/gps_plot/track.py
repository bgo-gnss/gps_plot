"""Station tracks since an event: daily positions as dots on a map.

``gpsplot map station ... --track EVENT`` (BGÓ 2026-10-28, the Svínafellsheiði
landslide; after the time-coloured GNSS dots of Sigmundsson et al. 2015).
Per station the horizontal series has the line + seasonal of a window
before the event removed, so before the onset the dots sit on the station
and after it they walk away. The dots are coloured by days since the onset
(newest red), joined by a fine dotted path in time order. A station that
clearly moved gets two arrows with 1-σ ellipses (the rate since the onset,
blue; the last ``recent`` days, red) and its numbers in the legend; one with
too few days for a rate gets its displacement there instead.

The numbers (this module, numpy only) are kept apart from the drawing
(:func:`draw_tracks`, PyGMT), so they are tested without GMT.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

#: days of the pre-onset trend window, ending ``PRE_GAP_DAYS`` before the onset
PRE_DAYS = 3 * 365
PRE_GAP_DAYS = 7
#: fewest days in the pre-onset window for a trend
MIN_PRE_DAYS = 100
#: dots drawn from this many days before the onset
BEFORE_DAYS = 30
#: the recent rate's window [days]
RECENT_DAYS = 14
#: the dots' zero: the median of this many days before the onset
ZERO_DAYS = 14
#: fewest days for a line rate
MIN_RATE_DAYS = 5
#: the newest position: the mean of the days at most this many days before
#: the newest (two at most), not of two days a week apart
END_SPAN_DAYS = 3
#: moved = the newest position off the station by more than this × its scatter
MOVED_SIGMA = 3.0
#: largest horizontal formal σ kept [mm]
TRACK_UNCERT = 10.0
#: largest Up formal σ kept [mm] (the vertical, a day of its own)
UP_UNCERT = 25.0
#: the vertical: an arrow at each station, up drawn north and down south,
#: in the colour and at the scale of the station's horizontal arrow (blue
#: rate, or red displacement with too few days for a rate), its 1-σ in
#: black (BGÓ 2026-10-29)
UP_PEN = "1.2p"
UP_ERROR_PEN = "0.8p,black"
#: the farthest track drawn this long on the map [cm] (automatic dot scale)
TRACK_CM = 1.2
#: the longest arrow [cm] (automatic arrow scale)
ARROW_CM = 2.0
DOT_STYLE = "c0.13c"
DOT_PEN = "0.2p,black"
PATH_PEN = "0.5p,40/40/40,1_1.5:0"
#: the dotted path follows the running median of this many days (odd; 1 or
#: 0 = the daily positions themselves): the direction without the scatter
PATH_MEDIAN_DAYS = 5
#: a reference station whose motion since the onset, against the mean of
#: the others, is above this many σ (either component) is left out
REF_REJECT_SIGMA = 5.0
ARROW_HEAD = "0.25c"
ARROW_PEN = "0.9p"
ELLIPSE_PEN = "0.6p,black"
SINCE_COLOR = "blue"
#: one colour per station that moved, in the map's station order (BGÓ
#: 2026-10-29: SVIE blue, SVIN red): its arrows, legend lines and series
STATION_COLORS = ("blue", "red", "darkgreen", "darkorange", "purple", "brown")
BEFORE_COLOR = "80/80/80"
RECENT_COLOR = "black"
#: ``colour_recent`` (BGÓ 2026-11-08): the rate since the onset grey dashed,
#: the recent rate in the station's colour
SINCE_GREY = "90/90/90"
#: the same grey for matplotlib (the series figures)
SINCE_GREY_MPL = "#5a5a5a"
SINCE_GREY_STYLE = ""
#: ... drawn as the displacement since the onset (at the dots' scale), a
#: solid line ending in a T bar as the SEY map's totals, its 1-σ ellipse at
#: the end (BGÓ 2026-11-08)
SINCE_GREY_END = "+et"
SINCE_GREY_PEN = "1.4p"
#: recent mode: the mean velocity since the onset, an arrow under the T line
SINCE_MEAN_COLOR = "black"
#: ``--track-legend short``: the movement's number past the T line's end
TOTAL_LABEL_FONT = "7p,Helvetica-Bold"
TOTAL_LABEL_GAP_CM = 0.12
TOTAL_LABEL_FILL = "white@35"
TOTAL_LABEL_CLEARANCE = "0.04c/0.02c"
#: recent mode: a recent rate's arrow only above this many σ (its numbers
#: are in the legend either way)
RECENT_SIGMA = 2.0
#: the newest day in the legend: through yesterday green, else red (as the
#: time series' "Last datapoint"; a darker green, readable on white)
FRESH_COLOR = "0/160/0"
STALE_COLOR = "red"
#: the dots' scale: two dots joined by a line
DOT_PAIR_PEN = "0.8p,black"
DOT_PAIR_FILL = "gray70"
#: the track legend's box: a little less see-through than the vector maps'
TRACK_LEGEND_FILL = "white@3"
LEGEND_FONT = "7p,Helvetica-Bold"
#: the legend's line spacing [cm] (0.04 of the first 8.25 cm high map):
#: the same on a tall map as on a wide one
LEGEND_LINE_CM = 0.33
DEFAULT_CMAP = "turbo"
#: the colour bar: a fifth of the map wide, inside its upper right
CBAR_WIDTH = 0.2
CBAR_FONT = "7p,Helvetica"
CBAR_BOX = "+gwhite@15+p0.4p,gray40+c0.1c/0.1c"
#: the colour bar's box with its label, from the map's top [cm]
CBAR_BOX_HEIGHT_CM = 1.4
#: the monitoring look's newest day, top centre: its top below the map's [cm]
NEWEST_TOP_CM = 0.35
#: the fill of the dots older than ``--track-colour-days`` (white: an
#: unfilled one vanished on the --steep tint)
OLD_DOT_FILL = "white"
#: with open (older) dots: the box's extra room at the bottom for their key
#: (an open circle, "older than N days"), and that key's height below the
#: map's top [cm]
CBAR_OPEN_ROOM_CM = 0.4
CBAR_BOX_OPEN = "+gwhite@15+p0.4p,gray40+c0.1c/0.1c/0.4c/0.1c"
CBAR_OPEN_Y_CM = 0.95
#: that key's font: the colour bar's own text is drawn at about half the
#: map's point size, the key matches it
CBAR_NOTE_FONT = "2.8p,Helvetica,black"
#: a zoom inset's longest arrow [cm] and the font of its scales
ZOOM_ARROW_CM = 1.5
#: arrows and their ellipses stay this far inside the map frame [cm]
#: (BGÓ 2026-11-17: SVIE's 14-day arrow ran off the top) ...
FRAME_MARGIN_CM = 0.3
#: ... but the longest is never shorter than this [cm]
MIN_ARROW_CM = 0.6
INSET_FONT = "6p,Helvetica-Bold"
#: days before the onset a station's series (track_series) shows
SERIES_BEFORE_DAYS = 90
YEAR = 365.25


@dataclasses.dataclass(frozen=True)
class Rate:
    """A horizontal line rate [mm/yr] and its 1-σ (white noise, floored at the
    pre-onset daily scatter), with ``rho`` the N–E correlation of its errors
    (the pre-onset residuals', :func:`ne_corr`; 0 = none known)."""

    north: float
    east: float
    sigma_north: float
    sigma_east: float
    rho: float = 0.0

    @property
    def speed(self) -> float:
        return math.hypot(self.north, self.east)

    @property
    def azimuth(self) -> float:
        """Direction of motion [degrees clockwise from north]."""
        return math.degrees(math.atan2(self.east, self.north)) % 360

    @property
    def sigma_speed(self) -> float:
        """σ of :attr:`speed`, along the rate's direction."""
        return self.sigma_along(self.azimuth if self.speed > 0 else 0.0)

    def sigma_along(self, azimuth: float) -> float:
        """σ of the rate's component toward ``azimuth`` [degrees], with the
        N–E correlation (``rho``): positive ``rho`` widens it toward NE/SW
        and narrows it toward NW/SE (BGÓ 2026-11-28, Fable's review: SVIN's
        pre-onset residuals correlate +0.46, so ρ = 0 made its 308° motion
        σ too large and its across σ too small)."""
        return float(rotated_sigma(self.sigma_north, self.sigma_east, self.rho,
                                   azimuth))  # fmt: skip


def rotated_sigma(sn: float, se: float, rho: float, azimuth: float) -> float:
    """σ of the component toward ``azimuth`` [degrees clockwise from north]
    of an N/E pair with σ ``sn``, ``se`` and correlation ``rho``."""
    a = math.radians(azimuth)
    c, s = math.cos(a), math.sin(a)
    var = (c * sn) ** 2 + (s * se) ** 2 + 2.0 * rho * c * s * sn * se
    return math.sqrt(max(var, 0.0))


def ne_corr(resid: npt.NDArray[np.float64], pre: npt.NDArray[np.bool_]) -> float:
    """The correlation of the N and E residuals ``resid`` (rows N, E) on the
    days ``pre`` (before the onset); 0 with fewer than 10 days or no spread."""
    if int(pre.sum()) < 10:
        return 0.0
    n, e = resid[0, pre], resid[1, pre]
    if not (np.std(n) > 0 and np.std(e) > 0):
        return 0.0
    rho = float(np.corrcoef(n, e)[0, 1])
    return rho if math.isfinite(rho) else 0.0


@dataclasses.dataclass(frozen=True)
class Vertical:
    """A station's Up since ``BEFORE_DAYS`` before the onset [mm, trend
    removed, zero at the onset, relative to the same reference as the
    horizontal]: the rates are ``(mm/yr, σ)``."""

    t: FloatArray
    up: FloatArray
    days: FloatArray  # since the onset
    scatter: float  # Up daily scatter before the onset [mm]
    zero_sigma: float
    zero_extrapolated: bool
    since: tuple[float, float] | None
    recent: tuple[float, float] | None
    n_after: int
    #: the window of :attr:`recent` [days] (:func:`recent_span`)
    recent_window: float = RECENT_DAYS
    #: the trend kept (``keep_trend``): the Up rate before the onset
    before: tuple[float, float] | None = None
    #: the status file's window rate (``status_days``, :mod:`gps_plot.track_status`)
    status: tuple[float, float] | None = None
    status_window: float = 0.0
    #: :attr:`recent` with its newest day left out (:func:`holds`)
    recent_loo: tuple[float, float] | None = None

    @property
    def end_count(self) -> int:
        """Days averaged for :attr:`end` (as :attr:`Track.end_count`)."""
        if self.n_after == 0:
            return 0
        if self.n_after >= 2 and self.days[-1] - self.days[-2] <= END_SPAN_DAYS:
            return 2
        return 1

    @property
    def end(self) -> float:
        """The newest Up [mm]: the mean of the newest days."""
        m = self.end_count
        return float(np.mean(self.up[-m:])) if m else 0.0

    @property
    def end_sigma(self) -> float:
        """σ of :attr:`end`: the daily scatter over the days averaged and
        the zero's σ, in quadrature."""
        return math.hypot(self.scatter / math.sqrt(max(1, self.end_count)),
                          self.zero_sigma)  # fmt: skip

    @property
    def moved(self) -> bool:
        """Its newest Up more than ``MOVED_SIGMA`` σ off zero."""
        return self.n_after > 0 and abs(self.end) > MOVED_SIGMA * self.end_sigma


@dataclasses.dataclass(frozen=True)
class Track:
    """One station's horizontal positions since ``BEFORE_DAYS`` before the
    onset [mm, trend removed, zero at the onset]."""

    marker: str
    lon: float
    lat: float
    t: FloatArray
    north: FloatArray
    east: FloatArray
    days: FloatArray  # since the onset
    scatter: float  # horizontal daily scatter before the onset [mm]
    since: Rate | None
    recent: Rate | None
    n_after: int  # days of data since the onset
    #: the trend kept (``keep_trend``): the rate in the window before the
    #: onset, relative to the reference (creep before the event)
    before: Rate | None = None
    #: the daily scatter before the onset per component (N, E) [mm]
    scatter_ne: tuple[float, float] = (0.0, 0.0)
    #: σ of the zero (N, E) [mm]: of the median of the days before the onset,
    #: or, with too few of them, of the trend extrapolated to the onset
    zero_sigma: tuple[float, float] = (0.0, 0.0)
    #: no days just before the onset: the zero is the extrapolated trend
    zero_extrapolated: bool = False
    #: the vertical, when its series has enough days
    vertical: Vertical | None = None
    #: its arrows', legend lines' and series' colour (:func:`with_colours`)
    colour: str = SINCE_COLOR
    #: the window of :attr:`recent` [days] (:func:`recent_span`)
    recent_window: float = RECENT_DAYS
    #: the status file's window rate (``status_days``, :mod:`gps_plot.track_status`)
    status: Rate | None = None
    status_window: float = 0.0
    #: its arrows and legend lines drawn (``--track-stations``); its dots
    #: always are, and it stays a reference station
    shown: bool = True
    #: the recent rate's arrow in :attr:`colour`, the one since the onset
    #: grey dashed (``--track-colours recent``)
    colour_recent: bool = False
    #: the dots coloured over the newest this many days only, older ones
    #: white with a black edge (``--track-colour-days``; 0: all coloured)
    colour_days: float = 0.0
    #: :attr:`recent` with its newest day left out (:func:`holds`)
    recent_loo: Rate | None = None
    #: recent mode: the T line of the movement since the onset, its legend
    #: line and its series line (``--track-total-colour``; ISFS purple as
    #: the SEY velocity map's totals, BGÓ 2026-12-01)
    total_colour: str = SINCE_GREY
    #: recent mode: the mean velocity arrow since the onset and its legend
    #: line (``--track-mean-colour``)
    mean_colour: str = SINCE_MEAN_COLOR
    #: recent mode: why its recent arrow is withheld although above the
    #: noise (:func:`with_recent_rules`: off downslope, too few stations)
    recent_veto: str = ""

    @property
    def recent_shown(self) -> bool:
        """Its recent arrow drawn: always, or in recent mode only above
        ``RECENT_SIGMA`` σ, with its newest day and without it
        (:func:`holds`), and not vetoed (:func:`with_recent_rules`)."""
        r = self.recent
        if r is None:
            return False
        if not self.colour_recent:
            return True
        if self.recent_veto:
            return False
        lo = self.recent_loo
        return holds(
            (r.speed, r.sigma_speed),
            None if lo is None else (_along(lo, r), lo.sigma_along(r.azimuth)),
        )

    @property
    def since_shown(self) -> bool:
        """Recent mode: its mean velocity since the onset drawn, a black
        arrow under the grey T line, above ``RECENT_SIGMA`` σ (BGÓ
        2026-11-17, as the polar map's black arrow)."""
        s = self.since
        return (self.colour_recent and self.moved and s is not None
                and s.speed > RECENT_SIGMA * s.sigma_speed)  # fmt: skip

    @property
    def up_recent_shown(self) -> bool:
        """Its recent Up arrow drawn (as :attr:`recent_shown`)."""
        vt = self.vertical
        if vt is None or vt.recent is None:
            return False
        return not self.colour_recent or holds(vt.recent, vt.recent_loo)

    @property
    def end_count(self) -> int:
        """Days averaged for :attr:`end`: the newest one, and the one before
        it if within ``END_SPAN_DAYS``."""
        if self.n_after == 0:
            return 0
        if self.n_after >= 2 and self.days[-1] - self.days[-2] <= END_SPAN_DAYS:
            return 2
        return 1

    @property
    def end(self) -> tuple[float, float]:
        """The newest position (N, E): the mean of the newest days after
        the onset (:attr:`end_count`)."""
        m = self.end_count
        if m == 0:
            return (0.0, 0.0)
        return (float(np.mean(self.north[-m:])), float(np.mean(self.east[-m:])))

    @property
    def moved(self) -> bool:
        """Its rate since the onset above ``MOVED_SIGMA`` σ; with too few days
        for a rate, its newest position as far off the station."""
        if self.n_after == 0:
            return False
        if self.since is not None:
            return self.since.speed > MOVED_SIGMA * self.since.sigma_speed
        return math.hypot(*self.end) > MOVED_SIGMA * self.end_sigma

    @property
    def end_sigmas(self) -> tuple[float, float]:
        """σ of :attr:`end` (N, E): the daily scatter over the days averaged
        and the zero's σ, in quadrature."""
        m = math.sqrt(max(1, self.end_count))
        daily = (
            self.scatter_ne
            if any(self.scatter_ne)
            else (self.scatter / math.sqrt(2),) * 2
        )
        n, e = (
            math.hypot(d / m, z) for d, z in zip(daily, self.zero_sigma, strict=True)
        )
        return (n, e)

    @property
    def end_sigma(self) -> float:
        """Horizontal σ of :attr:`end`."""
        return math.hypot(*self.end_sigmas)


def yearf(day: dt.date) -> float:
    """Noon of ``day`` as a fractional year (the .pos epochs' convention)."""
    start = dt.date(day.year, 1, 1)
    length = (dt.date(day.year + 1, 1, 1) - start).days
    return day.year + ((day - start).days + 0.5) / length


def day_key(t: FloatArray) -> npt.NDArray[np.int64]:
    """The calendar day (proleptic ordinal) of each fractional-year epoch,
    :func:`yearf`'s inverse to the day. ``round(t·365.25)`` is not one: in
    a leap year a day is 365.25/366 of a unit, and two days can share it."""
    year = np.floor(t).astype(np.int64)
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    length = np.where(leap, 366, 365)
    doy = np.floor((t - year) * length).astype(np.int64)
    first = np.array([dt.date(int(y), 1, 1).toordinal() for y in year], dtype=np.int64)
    return first + doy


def from_day_key(key: npt.NDArray[np.int64]) -> FloatArray:
    """Noon of each :func:`day_key` day as a fractional year."""
    return np.array([yearf(dt.date.fromordinal(int(k))) for k in key])


def pre_window(onset: dt.date) -> tuple[dt.date, dt.date]:
    """The default trend window: ``PRE_DAYS`` up to ``PRE_GAP_DAYS`` before
    the onset."""
    end = onset - dt.timedelta(days=PRE_GAP_DAYS)
    return end - dt.timedelta(days=PRE_DAYS), end


def _design(t: FloatArray, t_ref: float) -> FloatArray:
    w = 2.0 * np.pi * t
    return np.column_stack(
        [np.ones_like(t), t - t_ref, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)]
    )


def detrend(
    t: FloatArray,
    y: FloatArray,
    pre: npt.NDArray[np.bool_],
    *,
    keep_line: bool = False,
    keep_seasonal: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """``y`` (2, N) minus the line + annual + semiannual fitted on ``pre``;
    and the per-component scatter of the fit [same unit]. ``keep_line``:
    the line is fitted with the seasonal (a seasonal fitted without it
    would be biased) but only the seasonal and the offset are removed, so
    the motion before the onset stays in. ``keep_seasonal``: the annual and
    semiannual are fitted (the scatter is the same) but stay in the
    series; with ``keep_line`` too only the offset is removed, the raw
    series as a baseline shows it (BGÓ 2026-12-01, ISFS: one year of data
    cannot tell a slow creep from its annual term)."""
    if int(pre.sum()) < MIN_PRE_DAYS:
        raise ValueError(
            f"{int(pre.sum())} days in the trend window (< {MIN_PRE_DAYS})"
        )
    g = _design(t, float(t[pre].mean()))
    r = np.empty_like(y)
    rms = np.empty(y.shape[0])
    for c in range(y.shape[0]):
        m, *_ = np.linalg.lstsq(g[pre], y[c, pre], rcond=None)
        rms[c] = float(np.std(y[c, pre] - g[pre] @ m))
        if keep_line or keep_seasonal:
            m = m.copy()
        if keep_line:
            m[1] = 0.0
        if keep_seasonal:
            m[2:] = 0.0
        r[c] = y[c] - g @ m
    return r, rms


def zero_window(t: FloatArray, t_on: float) -> npt.NDArray[np.bool_]:
    """The days whose median is the dots' zero: the ``ZERO_DAYS`` before the
    onset; for a station installed within them or after the onset (fewer
    than 3 days before it, none earlier: ISFS since its installation, BGÓ
    2026-12-01) its first ``ZERO_DAYS``."""
    out: npt.NDArray[np.bool_] = (t >= t_on - ZERO_DAYS / YEAR) & (t < t_on)
    if t.size and int(out.sum()) < 3 and t[0] >= t_on - ZERO_DAYS / YEAR:
        out = t < t[0] + ZERO_DAYS / YEAR
    return out


def pre_rates(
    t: FloatArray, y: FloatArray, pre: npt.NDArray[np.bool_]
) -> list[tuple[float, float]]:
    """Per row of ``y``, the rate of the line + seasonal fit on ``pre`` and
    its σ [mm/yr] (:func:`pre_rate`)."""
    from gps_analysis.shared_tau import block_mean_scale

    tp = t[pre]
    g = _design(tp, float(tp.mean()))
    out = []
    for c in range(y.shape[0]):
        m, *_ = np.linalg.lstsq(g, y[c, pre], rcond=None)
        res = y[c, pre] - g @ m
        cov = np.linalg.inv(g.T @ g) * float(np.var(res, ddof=g.shape[1]))
        k = block_mean_scale(tp, res, step=1.0 / YEAR).k
        out.append((float(m[1]), k * math.sqrt(float(cov[1, 1]))))
    return out


def pre_rate(t: FloatArray, y: FloatArray, pre: npt.NDArray[np.bool_]) -> Rate:
    """The N/E rate of the line + seasonal fit on ``pre`` [mm/yr]: a
    station's motion before the onset. Its σ is the fit's white-noise σ
    times the block-mean scale of the residuals
    (:func:`gps_analysis.shared_tau.block_mean_scale`), as the transient
    product's: daily noise wanders, and three years of it are not
    independent days."""
    out = pre_rates(t, y[:2], pre)
    return Rate(out[0][0], out[1][0], out[0][1], out[1][1])


def extrapolation_sigma(
    t: FloatArray, y: FloatArray, pre: npt.NDArray[np.bool_], t_at: float
) -> FloatArray:
    """σ per component (N, E; or Up) of the line + seasonal fitted on ``pre`` as the position at
    ``t_at``, the zero of a station with no days just before the onset: the
    fit's prediction σ there and how far a ``ZERO_DAYS`` mean of the days
    strays from the fit (the residuals' block means before the onset), in
    quadrature. The second is what the median of the days before would
    have carried; across a long gap the first grows."""
    tp = t[pre]
    t_ref = float(tp.mean())
    g = _design(tp, t_ref)
    g0 = _design(np.array([t_at]), t_ref)[0]
    block = np.floor((tp - tp[0]) * YEAR / ZERO_DAYS)
    out = np.empty(y.shape[0])
    for c in range(y.shape[0]):
        m, *_ = np.linalg.lstsq(g, y[c, pre], rcond=None)
        res = y[c, pre] - g @ m
        cov = np.linalg.inv(g.T @ g) * float(np.var(res, ddof=g.shape[1]))
        means = [res[block == b].mean() for b in np.unique(block)
                 if int((block == b).sum()) >= 5]  # fmt: skip
        wander = float(np.std(means, ddof=1)) if len(means) >= 3 else 0.0
        out[c] = math.hypot(math.sqrt(float(g0 @ cov @ g0)), wander)
    return out


def line_fit(
    t: FloatArray, r: FloatArray, a: float, b: float, floor: FloatArray
) -> list[tuple[float, float]] | None:
    """Per component of ``r``, the line rate over ``[a, b]`` and its σ
    [mm/yr]; None with fewer than ``MIN_RATE_DAYS`` days. The σ uses the
    larger of the fit's scatter and ``floor`` (the pre-onset scatter): a
    few days can fit a line too well."""
    k = (t >= a) & (t <= b)
    if int(k.sum()) < MIN_RATE_DAYS:
        return None
    tm = t[k] - t[k].mean()
    sxx = float(np.sum(tm**2))
    out = []
    for c in range(r.shape[0]):
        p = np.polyfit(tm, r[c, k], 1)
        res = r[c, k] - np.polyval(p, tm)
        noise = max(float(np.std(res, ddof=2)), float(floor[c]))
        out.append((float(p[0]), noise / math.sqrt(sxx)))
    return out


def line_rate(
    t: FloatArray, r: FloatArray, a: float, b: float, floor: FloatArray
) -> Rate | None:
    """The N/E line rate over ``[a, b]`` [mm/yr] (:func:`line_fit`)."""
    out = line_fit(t, r[:2], a, b, floor)
    if out is None:
        return None
    return Rate(out[0][0], out[1][0], out[0][1], out[1][1])


def holds(rate: tuple[float, float], loo: tuple[float, float] | None) -> bool:
    """Whether a rate ``(value, σ)`` stands above ``RECENT_SIGMA`` σ, and
    with its newest day left out (``loo``, the same window less that day)
    still does, the same way (BGÓ 2026-11-27: one day that SVIN and SVIE
    shared, 23 Nov, +7 mm across, made SVIE's 14-day across rate 2.6 σ,
    0.2 σ without it; the newest day has the most leverage on a line).
    ``loo`` None (too few days without it): the rate's own test only."""
    v, s = rate
    if not abs(v) > RECENT_SIGMA * s:
        return False
    if loo is None:
        return True
    lv, ls = loo
    return lv * v > 0 and abs(lv) > RECENT_SIGMA * ls


def _along(rate: Rate, ref: Rate) -> float:
    """``rate``'s speed along ``ref``'s direction [mm/yr] (negative when it
    points back): the leave-one-out rate tested as the arrow drawn."""
    s = ref.speed
    if s <= 0:
        return rate.speed
    return (rate.north * ref.north + rate.east * ref.east) / s


def without_newest(
    t: FloatArray, r: FloatArray, a: float, floor: FloatArray
) -> list[tuple[float, float]] | None:
    """:func:`line_fit` over ``[a, newest]`` with the newest day left out
    (to the one before it); None with too few days."""
    if t.size < 2:
        return None
    return line_fit(t[:-1], r[:, :-1], a, float(t[-2]), floor)


def recent_span(t: FloatArray, t_on: float, recent_days: float) -> float:
    """The recent rate's window [days]: ``recent_days``, or, when that holds
    fewer than ``MIN_RATE_DAYS`` days, back to the ``MIN_RATE_DAYS``-th
    newest day since the onset (a station with weekly days, SVIN; BGÓ
    2026-10-30); never before the onset."""
    after = t[t >= t_on]
    inside = after >= t[-1] - recent_days / YEAR
    if int(inside.sum()) >= MIN_RATE_DAYS or after.size < MIN_RATE_DAYS:
        return float(recent_days)
    return max(float(recent_days),
               math.ceil((float(t[-1]) - float(after[-MIN_RATE_DAYS])) * YEAR))  # fmt: skip


def wander_scale(
    t: FloatArray, r: FloatArray, pre: npt.NDArray[np.bool_], days: float
) -> FloatArray:
    """How much more a rate over ``days`` days scatters than white daily
    noise allows, per component (N, E), at least 1: the block-mean scale
    (:func:`gps_analysis.shared_tau.block_mean_scale`) of the residuals
    ``r`` before the onset, blocks of ``days``/8 days (eight blocks to a
    window, the transient product's rule). Noise that wanders over days
    makes a short window's line steeper than white noise would."""
    from gps_analysis.shared_tau import BLOCK_MIN_BLOCKS, block_mean_scale

    n = max(2, round(days / BLOCK_MIN_BLOCKS))
    return np.array([block_mean_scale(t[pre], r[c, pre], step=1.0 / YEAR, n=n).k
                     for c in range(r.shape[0])])  # fmt: skip


def scaled(rate: Rate | None, k: FloatArray, rho: float = 0.0) -> Rate | None:
    """``rate`` with its σ times ``k`` (N, E) and N–E correlation ``rho``."""
    if rate is None:
        return None
    return dataclasses.replace(rate, sigma_north=rate.sigma_north * float(k[0]),
                               sigma_east=rate.sigma_east * float(k[1]),
                               rho=rho)  # fmt: skip


def running_median(y: FloatArray, n: int) -> FloatArray:
    """The centred running median of ``n`` points (odd; shorter at the
    ends); ``n`` <= 1: ``y`` itself."""
    if n <= 1 or y.size == 0:
        return y
    half = n // 2
    return np.array(
        [np.median(y[max(0, i - half) : i + half + 1]) for i in range(y.size)]
    )


def relative_to(
    t: FloatArray, y: FloatArray, t_ref: FloatArray, y_ref: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``y`` minus the reference station's ``y_ref`` on the days both have
    (matched to the day): the station's motion relative to the reference,
    a baseline, so motion they share (the network's, the plate's) drops
    out."""
    common, i, j = np.intersect1d(day_key(t), day_key(t_ref), return_indices=True)
    return t[i], y[:, i] - y_ref[:, j]


def reference_mean(
    series: Sequence[tuple[FloatArray, FloatArray]],
    pre: tuple[dt.date, dt.date],
    *,
    keep_trend: bool = False,
    keep_seasonal: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """One reference from several stations: each one's trend and seasonal
    (fitted on ``pre``) removed, then their weighted mean per day (weights
    1/scatter², the fit's per component), on the days at least half of
    them have. Like GLOBK's frame realisation by many reference stations,
    translation only: one station's own wander (a bad day, a local
    motion) moves the reference by its share, not wholly. ``keep_trend``:
    only the seasonal removed (:func:`detrend` ``keep_line``), so the
    mean carries the stations' common motion, the local frame.
    ``keep_seasonal``: their seasonal stays in (:func:`detrend`)."""
    if not series:
        raise ValueError("no reference stations")
    a, b = yearf(pre[0]), yearf(pre[1])
    days, values, weights = [], [], []
    for t, y in series:
        r, rms = detrend(t, y, (t >= a) & (t < b), keep_line=keep_trend,
                         keep_seasonal=keep_seasonal)  # fmt: skip
        days.append(day_key(t))
        values.append(r)
        weights.append(1.0 / np.maximum(rms, 1e-3) ** 2)
    grid = np.unique(np.concatenate(days))
    rows = series[0][1].shape[0]  # N, E; or Up alone
    total = np.zeros((rows, grid.size))
    wsum = np.zeros((rows, grid.size))
    count = np.zeros(grid.size)
    for d, r, w in zip(days, values, weights, strict=True):
        i = np.searchsorted(grid, d)
        total[:, i] += w[:, None] * r
        wsum[:, i] += w[:, None]
        count[i] += 1
    keep = count >= math.ceil(len(series) / 2)
    return from_day_key(grid[keep]), total[:, keep] / wsum[:, keep]


@dataclasses.dataclass(frozen=True)
class FrameReference:
    """The mean of several reference stations (:func:`frame_reference`):
    the horizontal and Up references for :func:`load_track`, the stations
    used and those left out (name, speed [mm/yr] against the others)."""

    horizontal: tuple[FloatArray, FloatArray]
    up: tuple[FloatArray, FloatArray] | None
    used: list[str]
    dropped: list[tuple[str, float]]

    @property
    def name(self) -> str:
        """``the mean of A, B, C`` (or the one station)."""
        return (
            self.used[0]
            if len(self.used) == 1
            else "the mean of " + ", ".join(self.used)
        )


def frame_reference(
    refs: Sequence[str],
    pre: tuple[dt.date, dt.date],
    onset: dt.date,
    *,
    frame: str = "itrf14",
    pos_dir: str | None = None,
    uncert: float = TRACK_UNCERT,
    common_mode: bool = True,
    end: dt.date | None = None,
) -> FrameReference:
    """The track map's reference (``gpsplot map --track-ref A,B,C``, BGÓ
    2026-11-13: the polar figure in the same frame): each station read as
    :func:`load_series`, those moving against the others since the onset
    left out (:func:`screen_references`, with three or more), the rest's
    weighted mean (:func:`reference_mean`), horizontal and Up.

    Raises:
        ValueError: no reference station with data.
    """
    loaded: dict[str, tuple[FloatArray, FloatArray]] = {}
    for r in refs:
        try:
            loaded[r] = load_series(r, pre, frame=frame, pos_dir=pos_dir, uncert=uncert,
                                    common_mode=common_mode, end=end, up=True)  # fmt: skip
        except (ValueError, OSError):
            if len(refs) == 1:
                raise
    if not loaded:
        raise ValueError(f"no reference station with data among {list(refs)}")
    dropped: list[tuple[str, float]] = []
    used = list(loaded)
    if len(used) >= 3:
        used, dropped = screen_references(
            {k: (t, y[:2]) for k, (t, y) in loaded.items()}, pre, onset
        )
    horizontal = [(loaded[k][0], loaded[k][1][:2]) for k in used]
    ups = [up_series(*loaded[k]) for k in used]
    hor = horizontal[0] if len(horizontal) == 1 else reference_mean(horizontal, pre)
    try:
        up = ups[0] if len(ups) == 1 else reference_mean(ups, pre)
    except ValueError:
        up = None
    return FrameReference(hor, up, list(used), dropped)


def screen_references(
    series: Mapping[str, tuple[FloatArray, FloatArray]],
    pre: tuple[dt.date, dt.date],
    onset: dt.date,
    *,
    n_sigma: float = REF_REJECT_SIGMA,
) -> tuple[list[str], list[tuple[str, float]]]:
    """Leave out reference stations that move: GLOBK's n-σ deletion of
    reference sites, one at a time. Each station's own rate since the onset
    (its trend and seasonal before removed) is compared with the median
    rate of the stations kept, in units of √(σ² + median σ²); the worst one
    above ``n_sigma`` (either component) goes and the rest are checked
    again, while three or more are left (with two, which one moved cannot
    be told). A median, not a mean, so the mover cannot pull the yardstick.
    Returns the kept names and ``(name, its speed against the median
    [mm/yr])`` of those left out."""
    t_on = yearf(onset)
    a, b = yearf(pre[0]), yearf(pre[1])
    rates: dict[str, Rate] = {}
    for name, (t, y) in series.items():
        r, rms = detrend(t, y, (t >= a) & (t < b))
        rate = line_rate(t, r, t_on, float(t[-1]), rms) if t.size else None
        if rate is not None:
            rates[name] = rate
    kept = list(series)
    out: list[tuple[str, float]] = []
    while len(kept) >= 3:
        have = [rates[k] for k in kept if k in rates]
        if len(have) < 3:
            break
        mid = np.median([[q.north, q.east] for q in have], axis=0)
        sig = np.median([[q.sigma_north, q.sigma_east] for q in have], axis=0)
        worst, worst_z, worst_v = None, n_sigma, 0.0
        for name in kept:
            q = rates.get(name)
            if q is None:
                continue
            d = np.array([q.north, q.east]) - mid
            s = np.hypot([q.sigma_north, q.sigma_east], sig)
            z = float(np.max(np.abs(d) / s))
            if z > worst_z:
                worst, worst_z, worst_v = name, z, float(np.hypot(*d))
        if worst is None:
            break
        kept.remove(worst)
        out.append((worst, worst_v))
    return kept, out


def station_track(
    marker: str,
    lon: float,
    lat: float,
    t: FloatArray,
    y: FloatArray,
    onset: dt.date,
    pre: tuple[dt.date, dt.date],
    *,
    before_days: int = BEFORE_DAYS,
    recent_days: int = RECENT_DAYS,
    keep_trend: bool = False,
    status_days: int | None = None,
    keep_seasonal: bool = False,
) -> Track:
    """A station's :class:`Track` from its horizontal series ``y`` (N, E)
    [mm] at epochs ``t`` [fractional years, finite]. ``keep_trend``: only
    the seasonal before the onset removed, its trend kept and measured
    (:attr:`Track.before`). ``status_days``: also the rate over that
    window (:attr:`Track.status`, as :attr:`Track.recent`).
    ``keep_seasonal``: the seasonal stays in the dots (:func:`detrend`);
    the noise and the rates' σ still come from the full fit."""
    t_on = yearf(onset)
    in_pre = (t >= yearf(pre[0])) & (t < yearf(pre[1]))
    r, rms = detrend(t, y, in_pre, keep_line=keep_trend, keep_seasonal=keep_seasonal)
    # the rate before the onset only when the window is before it: a window
    # reaching past the onset (a station younger than it, ISFS) would draw
    # the rate since the onset again, grey (BGÓ 2026-12-01)
    before = pre_rate(t, y, in_pre) if keep_trend and pre[1] <= onset else None
    near = zero_window(t, t_on)
    n_near = int(near.sum())
    if n_near >= 3:
        zero = np.median(r[:, near], axis=1)
        zero_sigma = 1.25 * rms / math.sqrt(n_near)  # σ of a median
    else:
        zero = np.zeros(2)
        zero_sigma = extrapolation_sigma(t, y, in_pre, t_on)
    r = r - zero[:, None]
    shown = t >= t_on - before_days / YEAR
    if not shown.any() or t[-1] < t_on:
        raise ValueError(f"no data since {onset:%Y-%m-%d}")
    resid = detrend(t, y, in_pre)[0] if keep_trend or keep_seasonal else r
    rho = ne_corr(resid, in_pre)
    since = scaled(
        line_rate(t, r, t_on, float(t[-1]), rms),
        wander_scale(t, resid, in_pre, (float(t[-1]) - t_on) * YEAR),
        rho,
    )
    span = recent_span(t, t_on, recent_days)
    k_recent = wander_scale(t, resid, in_pre, span)
    recent = scaled(
        line_rate(t, r, float(t[-1]) - span / YEAR, float(t[-1]), rms), k_recent, rho
    )
    loo = without_newest(t, r[:2], float(t[-1]) - span / YEAR, rms)
    recent_loo = scaled(
        None if loo is None else Rate(loo[0][0], loo[1][0], loo[0][1], loo[1][1]),
        k_recent,
        rho,
    )
    status, status_span = None, 0.0
    if status_days is not None:
        status_span = recent_span(t, t_on, status_days)
        status = scaled(
            line_rate(t, r, float(t[-1]) - status_span / YEAR, float(t[-1]), rms),
            wander_scale(t, resid, in_pre, status_span),
            rho,
        )  # fmt: skip
    return Track(
        marker, lon, lat, t[shown], r[0, shown], r[1, shown],
        (t[shown] - t_on) * YEAR, float(math.hypot(*rms)), since, recent,
        int((t >= t_on).sum()), before, (float(rms[0]), float(rms[1])),
        (float(zero_sigma[0]), float(zero_sigma[1])), n_near < 3,
        recent_window=span, status=status, status_window=status_span,
        recent_loo=recent_loo,
    )  # fmt: skip


def vertical_track(
    t: FloatArray,
    u: FloatArray,
    onset: dt.date,
    pre: tuple[dt.date, dt.date],
    *,
    before_days: int = BEFORE_DAYS,
    recent_days: int = RECENT_DAYS,
    keep_trend: bool = False,
    status_days: int | None = None,
    keep_seasonal: bool = False,
) -> Vertical:
    """A station's :class:`Vertical` from its Up ``u`` (1, N) [mm] at epochs
    ``t``: as :func:`station_track` does the horizontal (trend and seasonal
    before the onset removed, zero the median of the days just before or
    the trend carried across a gap, rates with the noise wander)."""
    t_on = yearf(onset)
    in_pre = (t >= yearf(pre[0])) & (t < yearf(pre[1]))
    r, rms = detrend(t, u, in_pre, keep_line=keep_trend, keep_seasonal=keep_seasonal)
    before = (pre_rates(t, u, in_pre)[0]
              if keep_trend and pre[1] <= onset else None)  # fmt: skip
    near = zero_window(t, t_on)
    n_near = int(near.sum())
    if n_near >= 3:
        zero = float(np.median(r[0, near]))
        zero_sigma = 1.25 * float(rms[0]) / math.sqrt(n_near)
    else:
        zero = 0.0
        zero_sigma = float(extrapolation_sigma(t, u, in_pre, t_on)[0])
    r = r - zero
    shown = t >= t_on - before_days / YEAR
    if not shown.any() or t[-1] < t_on:
        raise ValueError(f"no Up since {onset:%Y-%m-%d}")
    resid = detrend(t, u, in_pre)[0] if keep_trend or keep_seasonal else r

    span = recent_span(t, t_on, recent_days)

    def rate(a: float, days: float) -> tuple[float, float] | None:
        got = line_fit(t, r, a, float(t[-1]), rms)
        if got is None:
            return None
        k = float(wander_scale(t, resid, in_pre, days)[0])
        return got[0][0], got[0][1] * k

    status_span = (recent_span(t, t_on, status_days)
                   if status_days is not None else 0.0)  # fmt: skip
    loo = without_newest(t, r, float(t[-1]) - span / YEAR, rms)
    k_recent = float(wander_scale(t, resid, in_pre, span)[0])
    return Vertical(
        t[shown], r[0, shown], (t[shown] - t_on) * YEAR, float(rms[0]),
        zero_sigma, n_near < 3,
        rate(t_on, (float(t[-1]) - t_on) * YEAR),
        rate(float(t[-1]) - span / YEAR, span),
        int((t >= t_on).sum()),
        span,
        before,
        (rate(float(t[-1]) - status_span / YEAR, status_span)
         if status_days is not None else None),
        status_span,
        None if loo is None else (loo[0][0], loo[0][1] * k_recent),
    )  # fmt: skip


def up_series(t: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The Up row of a :func:`load_series` ``up=True`` series, its days
    with an Up only: ``(t, u)``, ``u`` (1, N)."""
    k = np.isfinite(y[2])
    return t[k], y[2:3, k]


def load_series(
    marker: str,
    pre: tuple[dt.date, dt.date],
    *,
    frame: str = "itrf14",
    pos_dir: str | None = None,
    uncert: float = TRACK_UNCERT,
    common_mode: bool = True,
    end: dt.date | None = None,
    up: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """A station's daily horizontal series (cleaned view, plate removed)
    from the trend window on: ``(t, y)``, ``y`` (N, E) [mm]; with ``up``
    (N, E, U), the Up NaN on days its σ is above ``UP_UNCERT``.

    Screened on the horizontal formal σ (a day whose Up σ is large keeps
    its horizontal); the daily network common mode is subtracted where it
    was estimated."""
    from geo_dataread.gps_views import resolve_common_mode, subtract_common_mode
    from geo_dataread.products.loader import Source, load
    from geo_dataread.products.velocity_core import window_bounds

    t0, t1 = window_bounds(pre[0], end or dt.date.today())
    v = load(marker, t0, t1, Source(frame=frame, view="cleaned", ref="plate",
                                    uncert=1e9, pos_dir=pos_dir))  # fmt: skip
    ok = np.all(np.isfinite(v.y[:2]), axis=0) & (np.max(v.sigma[:2], axis=0) <= uncert)
    rows = 3 if up else 2
    t, y = v.t[ok], v.y[:rows, ok].astype(np.float64)
    if up:
        y[2, ~(v.sigma[2, ok] <= UP_UNCERT)] = np.nan
    if common_mode:
        epochs, values, _src = resolve_common_mode(pos_dir if pos_dir else None)
        if epochs.size:
            y, _n = subtract_common_mode(t, y, epochs, values[:rows])
    return t, y


def load_track(
    marker: str,
    lon: float,
    lat: float,
    onset: dt.date,
    pre: tuple[dt.date, dt.date],
    *,
    frame: str = "itrf14",
    pos_dir: str | None = None,
    uncert: float = TRACK_UNCERT,
    common_mode: bool = True,
    before_days: int = BEFORE_DAYS,
    recent_days: int = RECENT_DAYS,
    end: dt.date | None = None,
    reference: tuple[FloatArray, FloatArray] | None = None,
    keep_trend: bool = False,
    up_reference: tuple[FloatArray, FloatArray] | None = None,
    vertical: bool = True,
    status_days: int | None = None,
    keep_seasonal: bool = False,
) -> Track:
    """Read a station (:func:`load_series`) and make its track; with
    ``reference`` (another station's ``load_series``) relative to it. With
    ``vertical`` its Up too (:attr:`Track.vertical`; relative to
    ``up_reference`` when there is a ``reference``, none without one: a
    vertical not in the horizontal's frame would mislead; None also when
    the Up has too few days)."""
    t, y = load_series(marker, pre, frame=frame, pos_dir=pos_dir, uncert=uncert,
                       common_mode=common_mode, end=end, up=vertical)  # fmt: skip
    th, yh = (relative_to(t, y[:2], *reference) if reference is not None
              else (t, y[:2]))  # fmt: skip
    tr = station_track(marker, lon, lat, th, yh, onset, pre,
                       before_days=before_days, recent_days=recent_days,
                       keep_trend=keep_trend, status_days=status_days,
                       keep_seasonal=keep_seasonal)  # fmt: skip
    if not vertical or (reference is not None and up_reference is None):
        return tr
    tu, u = up_series(t, y)
    if up_reference is not None:
        tu, u = relative_to(tu, u, *up_reference)
    try:
        vt = vertical_track(tu, u, onset, pre, before_days=before_days,
                            recent_days=recent_days, keep_trend=keep_trend,
                            status_days=status_days,
                            keep_seasonal=keep_seasonal)  # fmt: skip
    except ValueError:
        return tr
    return dataclasses.replace(tr, vertical=vt)


def listed(tr: Track) -> bool:
    """A station the legend lists: it moved (horizontally, or up or down),
    or has too few days since the onset for a rate."""
    if tr.n_after == 0 or not tr.shown:
        return False
    vt = tr.vertical
    return tr.since is None or tr.moved or (vt is not None and vt.moved)


def with_colours(
    tracks: Sequence[Track], colours: Mapping[str, str] | None = None
) -> list[Track]:
    """``tracks`` with a colour each from ``STATION_COLORS``, in order, for
    the stations the legend lists (:func:`listed`); the others keep the
    default. ``colours`` (station: colour, ``--track-station-colours``)
    overrides a listed station's colour; the others keep their place in
    the cycle."""
    chosen = {k.upper(): v for k, v in (colours or {}).items()}
    out, i = [], 0
    for tr in tracks:
        if listed(tr):
            colour = STATION_COLORS[i % len(STATION_COLORS)]
            tr = dataclasses.replace(tr, colour=chosen.get(tr.marker, colour))
            i += 1
        out.append(tr)
    return out


def with_since_colours(
    tracks: Sequence[Track], total: str | None = None, mean: str | None = None
) -> list[Track]:
    """``tracks`` with the T line since the onset in ``total`` and the mean
    velocity arrow in ``mean`` (None: the defaults, grey and black)."""
    return [dataclasses.replace(tr, total_colour=total or tr.total_colour,
                                mean_colour=mean or tr.mean_colour)
            for tr in tracks]  # fmt: skip


def clear_alone(tr: Track, k: float) -> bool:
    """Its recent rate above ``k`` σ with its newest day and without it
    (as :func:`holds` at ``k`` σ)."""
    r, lo = tr.recent, tr.recent_loo
    if r is None or not r.speed > k * r.sigma_speed:
        return False
    if lo is None:
        return True
    along = _along(lo, r)
    return along > 0 and along > k * lo.sigma_along(r.azimuth)


def with_recent_rules(
    tracks: Sequence[Track],
    downslope: dict[str, float],
    tolerance: float | None,
    min_count: int,
    alone_sigma: float | None = None,
) -> tuple[list[Track], list[str]]:
    """Recent mode: ``tracks`` with a recent arrow above the noise withheld
    (:attr:`Track.recent_veto`) when, with a ``tolerance`` [°], it points
    more than that off its station's ``downslope`` azimuth (a station
    without one is not tested), or when fewer than ``min_count`` listed
    stations' arrows pass — the SEY velocity map's 7-day rule on the track
    map's 14-day arrow (BGÓ 2026-12-02: one map for Seyðisfjörður). With
    ``alone_sigma`` an arrow above that many σ, with its newest day and
    without it, is clear enough alone (BGÓ 2026-12-02: one station's clear
    motion is shown). Returns the tracks and a note per arrow withheld."""
    notes: list[str] = []
    vetoes: dict[int, str] = {}
    passed = []
    for tr in tracks:
        if not (tr.shown and tr.colour_recent and tr.recent_shown):
            continue
        r = tr.recent
        assert r is not None
        if tolerance is not None and tr.marker in downslope:
            off = abs((r.azimuth - downslope[tr.marker] + 180.0) % 360.0 - 180.0)
            if off > tolerance:
                vetoes[id(tr)] = (f"{r.azimuth:.0f}° is {off:.0f}° off downslope "
                                  f"({downslope[tr.marker]:.0f}°)")  # fmt: skip
                continue
        passed.append(tr)
    if 0 < len(passed) < min_count:
        for tr in passed:
            if alone_sigma is not None and clear_alone(tr, alone_sigma):
                continue
            vetoes[id(tr)] = (f"{len(passed)} station(s) moved, fewer than "
                              f"{min_count}")  # fmt: skip
    out = []
    for tr in tracks:
        why = vetoes.get(id(tr))
        if why:
            notes.append(
                f"{tr.marker} last {tr.recent_window:.0f} days: {why}: no arrow"
            )
            tr = dataclasses.replace(tr, recent_veto=why)
        out.append(tr)
    return out, notes


#: GMT's (X11) colour names that matplotlib's (CSS) names draw otherwise
GMT_NAMES = {"purple": "#a020f0", "green": "#00ff00", "maroon": "#b03060",
             "gray": "#bebebe", "grey": "#bebebe"}  # fmt: skip


def ref_arrow_colour(recent_mode: Sequence[Track]) -> str:
    """The legend's reference arrow (the recent rate's scale): in the
    stations' colour when they share one (ISFS red, BGÓ 2026-12-01: a black
    key for a red arrow did not match), else black."""
    colours = {tr.colour for tr in recent_mode}
    return colours.pop() if len(colours) == 1 else "black"


def mpl_colour(colour: str) -> str:
    """A GMT colour for matplotlib: ``R/G/B`` → ``#rrggbb``, ``grayNN`` /
    ``greyNN`` → the grey level, a GMT name that matplotlib draws otherwise
    (purple) → GMT's; a name as it is."""
    if colour.lower() in GMT_NAMES:
        return GMT_NAMES[colour.lower()]
    if "/" in colour:
        r, g, b = (int(c) for c in colour.split("/"))
        return f"#{r:02x}{g:02x}{b:02x}"
    m = re.fullmatch(r"gr[ae]y(\d{1,3})", colour)
    return str(int(m.group(1)) / 100.0) if m else colour


def recent_key(
    recent_days: int, tracks: Sequence[Track] = (), onset: dt.date | None = None
) -> str:
    """The legend's line saying what the black arrows are (their numbers
    are on the stations' series), with the stations whose window had to be
    longer (:func:`recent_span`); with ``colour_recent`` tracks, the
    coloured arrows and the grey dashed ones since ``onset``."""
    longer = [f"{tr.marker} {tr.recent_window:.0f}" for tr in tracks
              if tr.shown and tr.moved and tr.since is not None
              and tr.recent is not None
              and tr.recent_window > recent_days + 0.5]  # fmt: skip
    more = (
        f" ({', '.join(longer)} days: too few days in {recent_days})" if longer else ""
    )
    if any(tr.colour_recent for tr in tracks):
        # the grey T line has its own key (_draw_legend t_key)
        return (f"arrows: velocity of the last {recent_days} days{more}, "
                f"drawn above {RECENT_SIGMA:g} σ")  # fmt: skip
    return f"black arrows: mean velocity of the last {recent_days} days{more}"


def up_text(
    marker: str, vt: Vertical, onset: dt.date, recent_days: float | None = None
) -> str:
    """The legend's line for a station's vertical: its Up since the onset
    and, with days enough, its rate; with ``recent_days``
    (``colour_recent``): its Up since the onset and its recent rate."""
    pm = "±"
    n = vt.n_after
    if recent_days is not None:
        line = f"{marker} up {vt.end:+.0f} {pm} {vt.end_sigma:.0f} mm"
        if vt.recent is not None:
            line += f"; {recent_days:.0f} d: " + rate_text(
                *vt.recent, daily=True, sign=True
            )
        return line
    if vt.since is None:
        gap = ", none just before" if vt.zero_extrapolated else ""
        return (f"{marker} vertical {vt.end:+.0f} {pm} {vt.end_sigma:.0f} mm since "
                f"{onset:%d.%m} ({n} day{'s' if n != 1 else ''}{gap})")  # fmt: skip
    v, sv = vt.since
    return (f"{marker} vertical {v:+.0f} {pm} {sv:.0f} mm/yr since {onset:%d.%m}, "
            f"moved {vt.end:+.0f} {pm} {vt.end_sigma:.0f} mm")  # fmt: skip


def legend_entries(
    tracks: Sequence[Track], onset: dt.date, recent_days: int, *, up: bool = True
) -> list[tuple[str, str]]:
    """``(text, colour)`` per legend line, top down: per moved station its
    rate since the onset (blue; the recent rate is its arrow only), or its displacement
    (red) when it has too few days for a rate; with the trend kept, its
    rate before the onset (grey); with ``up``, its vertical (its colour), also
    for a station that moved only up or down."""
    pm, deg = "±", "°"
    out: list[tuple[str, str]] = []
    greys: list[tuple[str, str]] = []  # recent mode: the displacements, last
    means: list[tuple[str, str]] = []  # ... the mean velocities (one line), before them
    for tr in tracks:
        if not tr.shown:  # --track-stations: its dots only
            continue
        recent = tr.recent_window if tr.colour_recent else None
        vt = tr.vertical if up else None
        if tr.n_after == 0 or (tr.since is not None and not tr.moved):
            if vt is not None and vt.moved:
                out.append((up_text(tr.marker, vt, onset, recent), tr.colour))
            continue
        if tr.since is not None and tr.colour_recent:
            # recent mode: the recent rate (the arrow, its colour), then the
            # displacement since the onset (the T line, grey), Up beside
            # (BGÓ 2026-11-08) the rate only when its arrow is drawn (above
            # RECENT_SIGMA), all the rates first, the grey lines after them
            parts = []
            if tr.recent_shown and tr.recent is not None:
                r = tr.recent
                parts.append(f"{rate_text(r.speed, r.sigma_speed, daily=True)} "
                             f"toward {r.azimuth:.0f}{deg}")  # fmt: skip
            if vt is not None and vt.recent is not None and tr.up_recent_shown:
                parts.append("up " + rate_text(*vt.recent, daily=True, sign=True))
            if parts:
                out.append((f"{tr.marker} last {tr.recent_window:.0f} days "
                            + ", ".join(parts), tr.colour))  # fmt: skip
            n, e = tr.end
            az = math.degrees(math.atan2(e, n)) % 360
            line = (f"{tr.marker} moved {math.hypot(n, e):.0f} {pm} "
                    f"{tr.end_sigma:.0f} mm toward {az:.0f}{deg}")  # fmt: skip
            if vt is not None and vt.n_after:
                line += f", up {vt.end:+.0f} {pm} {vt.end_sigma:.0f} mm"
            greys.append((line, tr.total_colour))
            if tr.since_shown and tr.since is not None:
                s = tr.since
                means.append((f"{tr.marker} {rate_text(s.speed, s.sigma_speed, daily=True)} "
                              f"to {s.azimuth:.0f}{deg}", tr.mean_colour))  # fmt: skip
            continue
        elif tr.since is not None:
            s = tr.since
            moved_mm = math.hypot(*tr.end)
            out.append((f"{tr.marker} {s.speed:.0f} {pm} {s.sigma_speed:.0f} mm/yr "
                        f"toward {s.azimuth:.0f}{deg} since {onset:%d.%m.%Y}, "
                        f"moved {moved_mm:.0f} {pm} {tr.end_sigma:.0f} mm",
                        tr.colour))  # fmt: skip
            # the recent rate: its arrow only, no legend line (BGÓ
            # 2026-10-29); its numbers are on the station's series
            if tr.before is not None:
                out.append((before_text(tr.marker, tr.before,
                                        vt.before if vt is not None else None),
                            BEFORE_COLOR))  # fmt: skip
        else:
            n, e = tr.end
            az = math.degrees(math.atan2(e, n)) % 360
            gap = ", none just before" if tr.zero_extrapolated else ""
            out.append((f"{tr.marker} moved {math.hypot(n, e):.0f} {pm} "
                        f"{tr.end_sigma:.0f} mm toward {az:.0f}{deg} since "
                        f"{onset:%d.%m} ({tr.n_after} day{'s' if tr.n_after != 1 else ''}"
                        f"{gap})",
                        tr.colour))  # fmt: skip
        if vt is not None and vt.n_after:
            out.append((up_text(tr.marker, vt, onset, recent), tr.colour))
    if means:  # one black line (BGÓ 2026-11-17)
        # short (BGÓ 2026-11-17: clear of the km scale): day.month., "to"
        out.append((f"since {onset:%d.%m.}: " + ", ".join(m[0] for m in means),
                    means[0][1]))  # fmt: skip
    return [*out, *greys]


def newest_day(tracks: Sequence[Track]) -> dt.date | None:
    """The day of the newest position of the shown ``tracks``
    (``--track-stations``: the watched ones, BGÓ 2026-11-08), else of any."""
    pool = [tr for tr in tracks if tr.shown] or list(tracks)
    ends = [float(tr.t[-1]) for tr in pool if tr.t.size]
    if not ends:
        return None
    return dt.date.fromordinal(int(day_key(np.array([max(ends)]))[0]))


def missing_entries(
    tracks: Sequence["Track"], newest: dt.date | None
) -> list[tuple[str, str]]:
    """Legend lines for the stations whose own newest day is behind the map's.

    A station that has stopped delivering (SVIN: weekly days, then nothing from
    2026-11-13) used to be a silently shorter trail; the legend now says it in
    red, under the rates it can still show. A station counts as missing once it
    is at least a day behind the newest day of the shown tracks.
    """
    if newest is None:
        return []
    pool = [tr for tr in tracks if tr.shown] or list(tracks)
    out: list[tuple[str, str]] = []
    for tr in pool:
        if not tr.t.size:
            out.append((f"no data: {tr.marker}", STALE_COLOR))
            continue
        last = dt.date.fromordinal(int(day_key(np.array([tr.t[-1]]))[0]))
        if (newest - last).days >= 1:
            out.append((f"no data: {tr.marker} since {last:%d.%m}", STALE_COLOR))
    return out


def newest_text(day: dt.date, today: dt.date | None = None) -> tuple[str, str]:
    """The legend's newest-day text and its colour: green when the newest
    day is yesterday or today (the time series' "Last datapoint" rule),
    else red (stale)."""
    today = today or dt.date.today()
    fresh = day >= today - dt.timedelta(days=1)
    return f"last datapoint: {day:%d.%m.%Y}", (FRESH_COLOR if fresh else STALE_COLOR)


def draw_dot_pair(fig: Any, x: float, y: float, length_deg: float, *,
                  style: str = DOT_STYLE) -> None:  # fmt: skip
    """The dots' scale: two dots ``length_deg`` apart (a reference length
    in mm at the dots' scale), joined by a line."""
    fig.plot(x=[x, x + length_deg], y=[y, y], pen=DOT_PAIR_PEN)
    fig.plot(x=[x, x + length_deg], y=[y, y], style=style, fill=DOT_PAIR_FILL,
             pen=DOT_PEN)  # fmt: skip


def before_text(marker: str, rate: Rate, up: tuple[float, float] | None = None) -> str:
    """The legend's line for a rate before the onset: north and east (not a
    speed: a small speed is biased by its noise), and Up when known."""
    pm = "±"
    u = f", U {up[0]:.1f} {pm} {up[1]:.1f}" if up is not None else ""
    return (f"{marker} before: N {rate.north:.1f} {pm} {rate.sigma_north:.1f}, "
            f"E {rate.east:.1f} {pm} {rate.sigma_east:.1f}{u} mm/yr")  # fmt: skip


def nice(x: float) -> float:
    """The 1-2-5 number at or below ``x`` (> 0)."""
    x *= 1 + 1e-9  # 0.2 from 73.05 / 365.25 is 0.19999…
    k = math.floor(math.log10(x))
    for m in (5, 2, 1):
        if m * 10**k <= x:
            return float(m * 10**k)
    return float(10**k)


def dot_scale(tracks: Sequence[Track], km_per_cm: float) -> tuple[float, float]:
    """``(m_per_mm, ref_mm)``: the farthest position of a moved station (else
    of any) drawn ``TRACK_CM`` from its station, and a round reference."""
    moved = [tr for tr in tracks if tr.moved] or list(tracks)
    far = max((float(np.max(np.hypot(tr.north, tr.east))) for tr in moved
               if tr.north.size), default=10.0)  # fmt: skip
    far = max(far, 1.0)
    return TRACK_CM * km_per_cm * 1000.0 / far, nice(far / 2)


def offset_lonlat(lon: float, lat: float, north_mm: Any, east_mm: Any,
                  m_per_mm: float) -> tuple[FloatArray, FloatArray]:  # fmt: skip
    """Map positions of displacements drawn ``m_per_mm`` metres per mm."""
    k = m_per_mm / 1000.0 / 111.195
    n = np.asarray(north_mm, dtype=float)
    e = np.asarray(east_mm, dtype=float)
    return lon + e * k / max(math.cos(math.radians(lat)), 0.01), lat + n * k


@dataclasses.dataclass(frozen=True)
class Drawn:
    """What :func:`draw_tracks` put on the map, for the insets to keep off:
    the legend's top [cm above the bottom edge], the legend and colour bar
    boxes (x0, x1, y0, y1) [cm] and the dots' and arrow tips' positions."""

    legend_top: float
    boxes: tuple[tuple[float, float, float, float], ...]
    lons: FloatArray
    lats: FloatArray
    cpt: str | None = None  # the dots' colour scale, for a zoom inset
    #: the T lines' numbers (lon, lat, text, font), for the station names
    #: to keep off (``--track-legend short``)
    labels: tuple[tuple[float, float, str, str], ...] = ()


def km_per_cm(region: Sequence[float], width_cm: float) -> float:
    """The map's horizontal scale [km per cm] at its middle latitude."""
    w, e, s, n = region[:4]
    return (e - w) * 111.32 * math.cos(math.radians((s + n) / 2)) / width_cm


def per_day(tracks: Sequence[Track]) -> bool:
    """The monitoring look (``--track-colours recent``) states its rates in
    mm/d, not mm/yr (BGÓ 2026-11-17: a landslide's days, not years)."""
    return any(tr.colour_recent for tr in tracks)


def rate_text(v: float, sigma: float, *, daily: bool, sign: bool = False) -> str:
    """``742 ± 95 mm/yr`` or, ``daily``, ``2.03 ± 0.26 mm/d`` (from mm/yr)."""
    f = "+" if sign else ""
    if daily:
        return f"{v / YEAR:{f}.2f} ± {sigma / YEAR:.2f} mm/d"
    return f"{v:{f}.0f} ± {sigma:.0f} mm/yr"


def ref_label(ref_mm_yr: float, daily: bool) -> str:
    """The reference arrow's text: ``100 mm/yr`` or ``1 mm/d``."""
    if daily:
        return f"{round(ref_mm_yr / YEAR, 6):g} mm/d"
    return f"{ref_mm_yr:g} mm/yr"


def drawn_rates(
    tracks: Sequence[Track], mean_only: bool = False
) -> list[tuple[float, float, float, float, float]]:
    """``(lon, lat, east, north, σ)`` [mm/yr] of every rate arrow
    :func:`draw_track_marks` draws, the vertical drawn north (up) or south:
    in recent mode the recent rates above :data:`RECENT_SIGMA`, else the
    rates since the onset, the recent ones and those before it.
    ``mean_only``: in recent mode the mean velocities since the onset only
    (none: as without it)."""
    if mean_only:
        means = [(tr.lon, tr.lat, tr.since.east, tr.since.north,
                  max(tr.since.sigma_east, tr.since.sigma_north))
                 for tr in tracks
                 if tr.shown and tr.moved and tr.colour_recent and tr.since_shown
                 and tr.since is not None]  # fmt: skip
        if means:
            return means
    out = []
    for tr in tracks:
        if not (tr.shown and tr.moved and tr.since is not None):
            continue
        if tr.colour_recent:
            rates = [tr.recent] if tr.recent_shown else []
            rates += [tr.since] if tr.since_shown else []
        else:
            rates = [tr.since, tr.recent, tr.before]
        for r in rates:
            if r is not None:
                out.append((tr.lon, tr.lat, r.east, r.north,
                            max(r.sigma_east, r.sigma_north)))  # fmt: skip
    for tr in tracks:  # the vertical (draw_up_arrows), rates only
        vt = tr.vertical
        got = up_vector(tr)
        if got is None or vt is None:
            continue
        ups = []
        if got[2] and not tr.colour_recent:
            ups.append((got[0], got[1]))
        if vt.recent is not None and tr.recent is not None and tr.up_recent_shown:
            ups.append(vt.recent)
        out += [(tr.lon, tr.lat, 0.0, u, s) for u, s in ups]
    return out


def _mercator_y(lat: float) -> float:
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def frame_room_cm(
    lon: float, lat: float, east: float, north: float,
    region: Sequence[float], width_cm: float,
) -> float:  # fmt: skip
    """How far [cm] a line from (lon, lat) toward (east, north) runs inside
    a Mercator map of ``region`` ``width_cm`` wide before it leaves it."""
    w, e, s, n = (float(v) for v in region[:4])
    k = width_cm / math.radians(e - w)  # cm per radian of Mercator
    x, y = math.radians(lon - w) * k, (_mercator_y(lat) - _mercator_y(s)) * k
    height = (_mercator_y(n) - _mercator_y(s)) * k
    d = math.hypot(east, north)
    if d == 0:
        return math.inf
    ux, uy = east / d, north / d
    room = math.inf
    for u, p, hi in ((ux, x, width_cm), (uy, y, height)):
        if u > 0:
            room = min(room, (hi - p) / u)
        elif u < 0:
            room = min(room, -p / u)
    return max(room, 0.0)


def arrow_scale_of(
    tracks: Sequence[Track],
    length_cm: float = ARROW_CM,
    *,
    region: Sequence[float] | None = None,
    width_cm: float | None = None,
    mean_only: bool = False,
) -> tuple[float, float]:
    """``(cm per mm/yr, round reference [mm/yr])``: the longest drawn arrow
    (:func:`drawn_rates`) ``length_cm`` long; with the map's ``region`` and
    ``width_cm``, shorter when an arrow and its 1-σ ellipse would leave the
    frame (:data:`FRAME_MARGIN_CM` inside it; never under
    :data:`MIN_ARROW_CM` for the longest). The reference is a 1-2-5
    number, in mm/d in the monitoring look (:func:`per_day`), here
    returned in mm/yr."""
    rates = drawn_rates(tracks, mean_only)
    if not rates:
        return 0.01, 100.0
    fastest = max(math.hypot(e, n) for _, _, e, n, _ in rates)
    if fastest <= 0:
        return 0.01, 100.0
    scale = length_cm / fastest
    if region is not None and width_cm and not hasattr(region, "at"):
        for lon, lat, e, n, sig in rates:
            reach = math.hypot(e, n) + sig  # the tip and its ellipse beyond
            room = frame_room_cm(lon, lat, e, n, region, width_cm) - FRAME_MARGIN_CM
            if reach > 0:
                scale = min(scale, max(room, 0.0) / reach)
        scale = max(scale, MIN_ARROW_CM / fastest)
    if per_day(tracks):
        return scale, nice(fastest / YEAR / 2) * YEAR
    return scale, nice(fastest / 2)


def up_vector(tr: Track) -> tuple[float, float, bool] | None:
    """A station's vertical arrow: ``(north, σ, is_rate)``, in the units and
    so at the scale of its horizontal arrow: the Up rate since the onset
    [mm/yr] beside a rate arrow, its Up since the onset [mm] beside a
    displacement arrow (too few days); None when no arrow is drawn (no Up,
    or a station that moved neither way)."""
    vt = tr.vertical
    if vt is None or vt.n_after == 0 or not tr.shown:
        return None
    if tr.since is not None:
        if not (tr.moved or vt.moved) or vt.since is None:
            return None
        if not tr.colour_recent:  # recent mode: the displacement, below
            return vt.since[0], vt.since[1], True
    return vt.end, vt.end_sigma, False


def place_total_labels(
    items: Sequence[tuple[float, float, float, float, float, float]],
    obstacles: Sequence[tuple[float, float]] = (),
    gap: float = TOTAL_LABEL_GAP_CM,
) -> list[tuple[float, float]]:
    """Centres [cm] for labels ``(tip x, tip y, direction x, direction y,
    width, height)`` [cm, unit direction]: past the tip along the direction,
    else moved sideways (either side, up to three heights) or further out,
    the first spot clear of the labels placed before it and of the
    ``obstacles`` (points, a station's marker; BGÓ 2026-12-01: SEY5's and
    SEY6's numbers ran into each other)."""
    placed: list[tuple[float, float, float, float]] = []  # x0, x1, y0, y1

    def clear(cx: float, cy: float, w: float, h: float) -> bool:
        box = (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)
        if any(box[0] < b[1] and b[0] < box[1] and box[2] < b[3] and b[2] < box[3]
               for b in placed):  # fmt: skip
            return False
        return not any(box[0] - 0.05 < x < box[1] + 0.05 and box[2] - 0.05 < y < box[3] + 0.05
                       for x, y in obstacles)  # fmt: skip

    out = []
    for tx, ty, dx, dy, w, h in items:
        # the distance from the tip to the box's edge along the direction
        reach = gap + 0.5 * (abs(dx) * w + abs(dy) * h)
        px, py = -dy, dx  # sideways
        tries = [(reach + a * h, k * 1.1 * h) for a in (0.0, 1.0, 2.0)
                 for k in (0, 1, -1, 2, -2, 3, -3)]  # fmt: skip
        spot = None
        for along, side in tries:
            cx = tx + dx * along + px * side
            cy = ty + dy * along + py * side
            if clear(cx, cy, w, h):
                spot = (cx, cy)
                break
        if spot is None:  # nowhere clear: the first spot
            spot = (tx + dx * reach, ty + dy * reach)
        placed.append(
            (spot[0] - w / 2, spot[0] + w / 2, spot[1] - h / 2, spot[1] + h / 2)
        )
        out.append(spot)
    return out


def draw_total_labels(
    fig: Any,
    tracks: Sequence[Track],
    *,
    region: Sequence[float],
    width_cm: float,
    cm_per_mm: float,
) -> list[tuple[float, float, str, str]]:
    """Each track's movement since the onset [mm] written past its T line's
    end in the T line's colour (``--track-legend short``: the numbers on the
    map, not a legend line per station; BGÓ 2026-12-01, the SEY map), clear
    of each other and of the stations (:func:`place_total_labels`); returns
    them as ``(lon, lat, text, font)``."""
    from gps_plot import maps

    deg_per_cm = (region[1] - region[0]) / width_cm

    def cm(lon: float, lat: float) -> tuple[float, float]:
        return ((lon - region[0]) / deg_per_cm,
                (lat - region[2]) / (deg_per_cm * math.cos(math.radians(lat))))  # fmt: skip

    h = maps.font_size_pt(TOTAL_LABEL_FONT) / 72 * 2.54
    items, texts = [], []
    for tr in tracks:
        n, e = tr.end
        moved = math.hypot(n, e)
        az = math.atan2(e, n)
        sx, sy = cm(tr.lon, tr.lat)
        tip = moved * cm_per_mm
        text = f"{moved:.0f}"
        items.append((sx + tip * math.sin(az), sy + tip * math.cos(az), math.sin(az),
                      math.cos(az), maps.text_width_cm(text, TOTAL_LABEL_FONT), h))  # fmt: skip
        texts.append(text)
    spots = place_total_labels(items, [cm(tr.lon, tr.lat) for tr in tracks])
    out = []
    for tr, text, (cx, cy) in zip(tracks, texts, spots, strict=True):
        lon = region[0] + cx * deg_per_cm
        lat = region[2] + cy * deg_per_cm * math.cos(math.radians(tr.lat))
        font = f"{TOTAL_LABEL_FONT},{tr.total_colour}"
        # on a half-transparent white box, readable over dots and hillshade
        # (BGÓ 2026-12-01)
        fig.text(x=lon, y=lat, text=text, justify="CM", font=font,
                 fill=TOTAL_LABEL_FILL, clearance=TOTAL_LABEL_CLEARANCE)  # fmt: skip
        out.append((lon, lat, text, font))
    return out


def draw_up_arrows(
    fig: Any,
    tracks: Sequence[Track],
    *,
    arrow_scale: float,
    cm_per_mm: float,
    deg_per_cm: float,
) -> tuple[list[float], list[float]]:
    """Each station's vertical (:func:`up_vector`) as an arrow from the
    station, up drawn north and down south, at its horizontal arrow's scale
    (``arrow_scale`` cm per mm/yr, ``cm_per_mm`` cm per mm) and colour
    (:attr:`Track.colour`), its 1-σ as a black bar at the tip; returns the
    tips (lon, lat)."""
    from gps_plot import maps

    xs: list[float] = []
    ys: list[float] = []
    # the vertical before the onset (trend kept), grey, under the others
    grey = [maps.VelocityVector(
        tr.marker, tr.lon, tr.lat, east=0.0, north=tr.vertical.before[0],
        sigma_east=0.0, sigma_north=tr.vertical.before[1], method="before")
        for tr in tracks if up_vector(tr) is not None and tr.vertical is not None
        and tr.vertical.before is not None and tr.since is not None]  # fmt: skip
    if grey:
        maps.draw_velocity_vectors(
            fig, grey, colors={"before": BEFORE_COLOR}, scale=arrow_scale,
            confidence=0.39, vector_head="0.2c", pen_width=UP_PEN,
            ellipse_pen=f"0.6p,{BEFORE_COLOR}", markers=False, labels=False,
        )  # fmt: skip
    # the vertical of the last days (black), from the station as the rest
    # (BGÓ 2026-10-30): drawn first, so the station's own on the same line
    # stays on top
    recent = []
    for tr in tracks:
        vt = tr.vertical
        if (up_vector(tr) is None or tr.recent is None or vt is None
                or vt.recent is None or not tr.up_recent_shown):  # fmt: skip
            continue
        recent.append(maps.VelocityVector(
            tr.marker, tr.lon, tr.lat, east=0.0, north=vt.recent[0],
            sigma_east=0.0, sigma_north=vt.recent[1],
            method=tr.colour if tr.colour_recent else "recent"))  # fmt: skip
    if recent:
        maps.draw_velocity_vectors(
            fig, recent, colors={"recent": RECENT_COLOR,
                                 **{tr.colour: tr.colour for tr in tracks}},
            scale=arrow_scale,
            confidence=0.39, vector_head="0.2c", pen_width=UP_PEN,
            ellipse_pen=UP_ERROR_PEN, markers=False, labels=False,
        )  # fmt: skip
        xs += [v.lon for v in recent]
        ys += [v.lat + v.north * arrow_scale * deg_per_cm for v in recent]
    for rate in (True, False):
        vecs = []
        for tr in tracks:
            got = up_vector(tr)
            if got is None or got[2] is not rate:
                continue
            dash = tr.colour_recent  # since the onset: the T line
            vecs.append(maps.VelocityVector(
                tr.marker, tr.lon, tr.lat, east=0.0, north=got[0], sigma_east=0.0,
                sigma_north=got[1],
                method=f"since-{tr.total_colour}" if dash else tr.colour))  # fmt: skip
        if not vecs:
            continue
        scale = arrow_scale if rate else cm_per_mm
        totals = {f"since-{tr.total_colour}": tr.total_colour for tr in tracks}
        colors = {**totals, **{tr.colour: tr.colour for tr in tracks}}
        # the T line's 1-σ bar in its colour (BGÓ 2026-12-01: a black bar
        # on a purple T did not match), a rate arrow's black
        for method in dict.fromkeys(v.method for v in vecs):
            maps.draw_velocity_vectors(
                fig, [v for v in vecs if v.method == method], colors=colors,
                styles=dict.fromkeys(totals, SINCE_GREY_STYLE),
                ends=dict.fromkeys(totals, SINCE_GREY_END),
                scale=scale, confidence=0.39, vector_head="0.2c", pen_width=UP_PEN,
                ellipse_pen=(f"0.8p,{totals[method]}" if method in totals
                             else UP_ERROR_PEN),
                markers=False, labels=False,
            )  # fmt: skip
        xs += [v.lon for v in vecs]
        ys += [v.lat + v.north * scale * deg_per_cm for v in vecs]
    return xs, ys


def draw_track_marks(
    fig: Any,
    tracks: Sequence[Track],
    *,
    m_per_mm: float,
    arrow_scale: float,
    arrows: bool = True,
    path_days: int = PATH_MEDIAN_DAYS,
    region: Sequence[float] | None = None,
    width_cm: float | None = None,
    cpt: str | None = None,
    cm_per_mm: float | None = None,
    up: bool = False,
    deg_per_cm: float | None = None,
    colour_lo: float | None = None,
    colour_top: float = 0.0,
    total_labels: bool = False,
    label_sink: list[tuple[float, float, str, str]] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """The dotted paths, the dots (coloured by ``cpt``, else the current
    CPT; with ``colour_lo`` [days] the older ones white; the colour
    of a dot is its day less ``colour_top``: days before the newest) and the
    arrows of ``tracks``; on the map or in a zoom inset at its own scale.
    A station with too few days for a rate gets a displacement arrow to
    its newest position, at the dots' scale (``cm_per_mm``), with a dashed
    1-σ ellipse. With ``up`` (and the map's ``deg_per_cm``) the vertical as
    arrows from the stations at the same scales (:func:`draw_up_arrows`).
    Returns the dots' and (with ``region`` and ``width_cm``) the arrow
    tips' positions (lon, lat)."""
    from gps_plot import maps

    lons, lats, days = [], [], []
    for tr in tracks:
        x, y = offset_lonlat(tr.lon, tr.lat, tr.north, tr.east, m_per_mm)
        lons.append(x)
        lats.append(y)
        days.append(tr.days)
        pn, pe = running_median(tr.north, path_days), running_median(tr.east, path_days)
        px, py = offset_lonlat(tr.lon, tr.lat, pn, pe, m_per_mm)
        fig.plot(x=px, y=py, pen=PATH_PEN)
    x = np.concatenate(lons) if lons else np.zeros(0)
    y = np.concatenate(lats) if lats else np.zeros(0)
    z = np.concatenate(days) if days else np.zeros(0)
    if z.size:
        order = np.argsort(z, kind="stable")  # newest on top
        old = z[order] < colour_lo if colour_lo is not None else np.zeros(z.size, bool)
        if old.any():  # older than the colours: white, black edge (BGÓ
            # 2026-12-01: an open dot vanished on the steep-slope tint)
            fig.plot(x=x[order][old], y=y[order][old], style=DOT_STYLE, pen=DOT_PEN,
                     fill=OLD_DOT_FILL)  # fmt: skip
        if (~old).any():
            # a day past the top (a reference newer than the watched
            # stations) takes the top colour
            fill = z[order][~old] - colour_top
            if colour_top:
                fill = np.minimum(fill, 0.0)
            fig.plot(x=x[order][~old], y=y[order][~old], fill=fill, cmap=cpt or True,
                     style=DOT_STYLE, pen=DOT_PEN)  # fmt: skip
    moved = [tr for tr in tracks if tr.shown and tr.moved and tr.since is not None]
    tips_x, tips_y = [], []
    # the rates before the onset (trend kept), grey, under the others
    before = [maps.VelocityVector(
        tr.marker, tr.lon, tr.lat, east=tr.before.east, north=tr.before.north,
        sigma_east=tr.before.sigma_east, sigma_north=tr.before.sigma_north,
        method="before") for tr in moved if tr.before is not None]  # fmt: skip
    if arrows and before:
        maps.draw_velocity_vectors(
            fig, before, colors={"before": BEFORE_COLOR}, scale=arrow_scale,
            confidence=0.39, vector_head=ARROW_HEAD, pen_width=ARROW_PEN,
            ellipse_pen=f"0.6p,{BEFORE_COLOR}", markers=False, labels=False,
        )  # fmt: skip
    # recent mode: the mean velocity since the onset, black, on the grey
    # T line (BGÓ 2026-11-17)
    mean = [maps.VelocityVector(
        tr.marker, tr.lon, tr.lat, east=tr.since.east, north=tr.since.north,
        sigma_east=tr.since.sigma_east, sigma_north=tr.since.sigma_north,
        method=tr.mean_colour) for tr in moved
        if tr.since_shown and tr.since is not None]  # fmt: skip
    if arrows and mean:
        maps.draw_velocity_vectors(
            fig, mean, colors={tr.mean_colour: tr.mean_colour for tr in moved},
            scale=arrow_scale,
            confidence=0.39, vector_head=ARROW_HEAD, pen_width=ARROW_PEN,
            ellipse_pen=None, markers=False, labels=False,
        )  # fmt: skip
        if region is not None and width_cm:
            deg_per_cm = (region[1] - region[0]) / width_cm
            for v in mean:
                tips_x.append(v.lon + v.east * arrow_scale * deg_per_cm)
                tips_y.append(v.lat + v.north * arrow_scale * deg_per_cm
                              * math.cos(math.radians(v.lat)))  # fmt: skip
    # the rates on top (BGÓ 2026-11-17): the 14-day arrow over the black
    # mean, which shows through when the motion slows below the mean
    if arrows and moved:
        vecs = []
        for tr in moved:
            pairs = (
                # the displacement since: below; the recent arrow above 2 σ
                ((tr.colour, tr.recent if tr.recent_shown else None),)
                if tr.colour_recent
                else ((tr.colour, tr.since), ("recent", tr.recent))
            )
            for tag, rt in pairs:
                if rt is not None:
                    vecs.append(maps.VelocityVector(
                        tr.marker, tr.lon, tr.lat, east=rt.east, north=rt.north,
                        sigma_east=rt.sigma_east, sigma_north=rt.sigma_north,
                        method=tag))  # fmt: skip
        maps.draw_velocity_vectors(
            fig, vecs,
            colors={"recent": RECENT_COLOR, "since-grey": SINCE_GREY,
                    **{tr.colour: tr.colour for tr in moved}},
            scale=arrow_scale, confidence=0.39, vector_head=ARROW_HEAD,
            pen_width=ARROW_PEN,
            # recent mode: each ellipse in its arrow's colour (None: the arrow pen)
            ellipse_pen=None if any(tr.colour_recent for tr in moved) else ELLIPSE_PEN,
            markers=False,
            labels=False,
        )  # fmt: skip
        if region is not None and width_cm:
            deg_per_cm = (region[1] - region[0]) / width_cm
            for v in vecs:
                for f in (0.5, 1.0):
                    tips_x.append(v.lon + f * v.east * arrow_scale * deg_per_cm)
                    tips_y.append(v.lat + f * v.north * arrow_scale * deg_per_cm
                                  * math.cos(math.radians(v.lat)))  # fmt: skip
    # recent mode: the displacement since the onset, grey dashed, a T bar
    shifted = [tr for tr in moved if tr.colour_recent]
    if arrows and shifted and cm_per_mm:
        disp = []
        for tr in shifted:
            (n, e), (sn, se) = tr.end, tr.end_sigmas
            disp.append(maps.VelocityVector(
                tr.marker, tr.lon, tr.lat, east=e, north=n, sigma_east=se,
                sigma_north=sn, method=tr.total_colour))  # fmt: skip
        for colour in dict.fromkeys(tr.total_colour for tr in shifted):
            maps.draw_velocity_vectors(
                fig, [v for v in disp if v.method == colour], colors={colour: colour},
                styles={colour: SINCE_GREY_STYLE}, ends={colour: SINCE_GREY_END},
                scale=cm_per_mm, confidence=0.39, vector_head=ARROW_HEAD,
                pen_width=SINCE_GREY_PEN, ellipse_pen=f"0.6p,{colour}", markers=False,
                labels=False,
            )  # fmt: skip
        if region is not None and width_cm:
            deg_per_cm = (region[1] - region[0]) / width_cm
            for v in disp:
                tips_x.append(v.lon + v.east * cm_per_mm * deg_per_cm)
                tips_y.append(v.lat + v.north * cm_per_mm * deg_per_cm
                              * math.cos(math.radians(v.lat)))  # fmt: skip
        if total_labels and region is not None and width_cm:
            got = draw_total_labels(fig, shifted, region=region, width_cm=width_cm,
                                    cm_per_mm=cm_per_mm)  # fmt: skip
            if label_sink is not None:
                label_sink.extend(got)
    few = [tr for tr in tracks if tr.shown and tr.since is None and tr.n_after > 0]
    if arrows and few and cm_per_mm:
        disp = []
        for tr in few:
            (n, e), (sn, se) = tr.end, tr.end_sigmas
            disp.append(maps.VelocityVector(
                tr.marker, tr.lon, tr.lat, east=e, north=n, sigma_east=se,
                sigma_north=sn, method=tr.colour))  # fmt: skip
        for v in disp:  # each its own colour, its dashed ellipse alike
            maps.draw_velocity_vectors(
                fig, [v], colors={str(v.method): str(v.method)}, scale=cm_per_mm,
                confidence=0.39, vector_head=ARROW_HEAD, pen_width=ARROW_PEN,
                ellipse_pen=f"0.6p,{v.method},4_2:0", markers=False, labels=False,
            )  # fmt: skip
    if arrows and up and deg_per_cm and cm_per_mm:
        ux, uy = draw_up_arrows(fig, tracks, arrow_scale=arrow_scale,
                                cm_per_mm=cm_per_mm, deg_per_cm=deg_per_cm)  # fmt: skip
        tips_x += ux
        tips_y += uy
    return np.concatenate([x, tips_x]), np.concatenate([y, tips_y])


def colour_range(tracks: Sequence[Track]) -> tuple[float, float]:
    """The dots' colour scale [days since the onset]: from the first dot
    (at least a day before), at least a day long."""
    z = np.concatenate([tr.days for tr in tracks]) if tracks else np.zeros(1)
    lo = float(min(z.min(), -1.0)) if z.size else -1.0
    days = max((tr.colour_days for tr in tracks), default=0.0)
    if days > 0 and z.size:  # the newest days only (older: open black)
        # counted back from the shown stations' newest day, as the bar's
        # label (newest_day): a reference's later day takes the top colour
        pool = [tr for tr in tracks if tr.shown] or list(tracks)
        shown = np.concatenate([tr.days for tr in pool])
        top = float(shown.max()) if shown.size else float(z.max())
        lo = max(lo, top - days)
        return lo, max(top, lo + 1.0)
    return lo, max(float(z.max()) if z.size else 0.0, lo + 1.0)


def draw_tracks(
    fig: Any,
    tracks: Sequence[Track],
    *,
    onset: dt.date,
    region: Sequence[float],
    projection: str,
    recent_days: int = RECENT_DAYS,
    m_per_mm: float | None = None,
    arrows: bool = True,
    arrow_scale: float | None = None,
    cmap: str = DEFAULT_CMAP,
    legend_floor_cm: float = 1.0,
    path_days: int = PATH_MEDIAN_DAYS,
    note: str | None = None,
    up: bool = True,
    keys: Sequence[tuple[str, str]] = (),
    arrow_fit: str = "drawn",
    short_legend: bool = False,
    recent_rule: str = "",
) -> Drawn:
    """Draw the tracks, arrows, legend and colour bar on ``fig``.

    ``recent_rule``: the extra tests of the recent arrow
    (:func:`with_recent_rules`) for its legend line, e.g. "downslope
    (±45°), 2 stations together".

    ``arrow_fit`` (``--track-arrow-fit``): ``mean`` fits the arrows' scale
    to the mean velocity arrows since the onset, the recent arrow above 2 σ
    on the same scale (BGÓ 2026-12-01: the scale shows the whole motion;
    a fast recent arrow may reach past the frame); ``drawn`` (default) to
    every arrow drawn.
    """
    from gps_plot import maps

    pygmt = maps._import_pygmt()
    width, height = maps._map_size_cm(region, projection)
    auto_m, dot_ref = dot_scale(tracks, km_per_cm(region, width))
    m_per_mm = m_per_mm or auto_m
    if m_per_mm != auto_m:
        far = TRACK_CM * km_per_cm(region, width) * 1000.0 / m_per_mm
        dot_ref = nice(max(far / 2, 0.5))
    auto_scale, ref = arrow_scale_of(tracks, region=region, width_cm=width,
                                     mean_only=arrow_fit == "mean")  # fmt: skip
    scale = arrow_scale or auto_scale

    boxes: list[tuple[float, float, float, float]] = []
    label_sink: list[tuple[float, float, str, str]] = []
    cpt = None
    open_days = max((tr.colour_days for tr in tracks), default=0.0)
    lo, top = colour_range(tracks) if tracks else (0.0, 0.0)
    # with open dots: the colours over the last days, as days before the
    # newest (-14 … 0, BGÓ 2026-11-08); else days since the onset
    shift = top if open_days > 0 else 0.0
    if tracks:
        cpt = _cpt_file()
        pygmt.makecpt(cmap=cmap, series=[lo - shift, top - shift], output=cpt)
    lons, lats = draw_track_marks(
        fig, tracks, m_per_mm=m_per_mm, arrow_scale=scale, arrows=arrows,
        path_days=path_days, region=region, width_cm=width, cpt=cpt,
        cm_per_mm=m_per_mm / (km_per_cm(region, width) * 1000.0),
        up=up, deg_per_cm=(region[1] - region[0]) / width,
        colour_lo=lo if open_days > 0 and tracks else None, colour_top=shift,
        total_labels=short_legend, label_sink=label_sink,
    )  # fmt: skip
    if tracks:
        # small, inside the upper right, on a white box (BGÓ 2026-10-28)
        with pygmt.config(FONT_ANNOT_PRIMARY=CBAR_FONT, FONT_LABEL=CBAR_FONT,
                          MAP_ANNOT_OFFSET_PRIMARY="1p", MAP_LABEL_OFFSET="2p",
                          MAP_TICK_LENGTH_PRIMARY="2p"):  # fmt: skip
            fig.colorbar(
                cmap=cpt,
                frame=[
                    f"xaf+llast {open_days:g} days (days before "
                    f"{newest_day(tracks):%d.%m.%Y})"
                    if open_days > 0
                    else f"xaf+ldays since {onset:%d.%m.%Y}"
                ],
                position=f"JTR+jTR+o0.45c/0.35c+w{CBAR_WIDTH * width:.1f}c/0.2c+h",
                # room under the label for the open dots' key
                box=CBAR_BOX if open_days <= 0 else CBAR_BOX_OPEN,
            )
        extra = CBAR_OPEN_ROOM_CM if open_days > 0 else 0.0
        if open_days > 0:  # as gpsplot polar: an open circle, "older than …"
            left = width - 0.45 - CBAR_WIDTH * width
            y = (height - CBAR_OPEN_Y_CM) / height
            cx, cy = maps.region_point(region, (left + 0.15) / width, y)
            fig.plot(x=[cx], y=[cy], style="c0.09c", pen=DOT_PEN, fill=OLD_DOT_FILL)
            tx, ty = maps.region_point(region, (left + 0.28) / width, y)
            fig.text(x=tx, y=ty, justify="LM", font=CBAR_NOTE_FONT,
                     text=f"since {onset:%d.%m.%Y} until {open_days:g} days ago")  # fmt: skip
        boxes.append((width - 0.45 - CBAR_WIDTH * width - 0.4, width,
                      height - CBAR_BOX_HEIGHT_CM - extra, height))  # fmt: skip

    moved = any(tr.shown and tr.moved and tr.since is not None for tr in tracks)
    # each line's numbers belong to an arrow: no arrows, no lines (BGÓ
    # 2026-11-01: SEY9's lone "34 mm/yr" line on the SEY dot map)
    entries = legend_entries(tracks, onset, recent_days, up=up) if arrows else []
    recent_mode = [tr for tr in tracks if tr.shown and tr.moved and tr.colour_recent
                   and tr.since is not None]  # fmt: skip
    if (
        arrows
        and not recent_mode
        and any(
            tr.shown and tr.moved and tr.since is not None and tr.recent is not None
            for tr in tracks
        )
    ):
        entries = [(recent_key(recent_days, tracks, onset), RECENT_COLOR), *entries]
    t_key = arrow_note = None
    short = short_legend and arrows and bool(recent_mode)
    if short:  # the keys only, the numbers on the map (BGÓ 2026-12-01, SEY)
        keyed = {id(tr) for tr in recent_mode}
        others = [tr for tr in tracks if id(tr) not in keyed]
        entries = legend_entries(others, onset, recent_days, up=up) if others else []
        t_key = f"movement since {onset:%d.%m.%Y}, mm at its end"
        arrow_note = (f"mean velocity since {onset:%d.%m.%Y}" if arrow_fit == "mean"
                      else f"last {recent_days} days")  # fmt: skip
        none = not any(tr.recent_shown for tr in recent_mode)
        colour = ref_arrow_colour(recent_mode)
        entries = [*entries, (
            f"{colour if colour != 'black' else 'coloured'} arrows: last "
            f"{recent_days} days, only above the noise ({RECENT_SIGMA:g} σ)"
            + ("" if recent_rule else "; none now" if none else ""), colour)]  # fmt: skip
        if recent_rule:  # its own line: one line ran under the km scale
            entries = [*entries, (f"   and only {recent_rule}"
                                  + ("; none now" if none else ""), colour)]  # fmt: skip
    elif arrows and recent_mode:  # icons, not a line of text (BGÓ 2026-11-08)
        t_key = f"movement since {onset:%d.%m.%Y}"
        arrow_note = None if arrow_fit == "mean" else f"last {recent_days} days"
        if any(not tr.recent_shown or (tr.vertical is not None and up
                                       and not tr.up_recent_shown)
               for tr in recent_mode):  # fmt: skip
            entries = [*entries, (f"no arrow: no motion above the noise "
                                  f"({RECENT_SIGMA:g} σ) in the last {recent_days} days"
                                  + (f"; only {recent_rule}" if recent_rule else ""),
                                  # the 14-day arrow's colour (ISFS red, BGÓ
                                  # 2026-12-01), black for several colours
                                  ref_arrow_colour(recent_mode))]  # fmt: skip
    if note:  # e.g. the reference station: what the motion is relative to
        entries = [(note, "black"), *entries]
    # a station that has gone quiet is stated, not left as a short trail
    entries = [*entries, *missing_entries(tracks, newest_day(tracks))]
    entries = [*entries, *keys]  # (text, colour) of the map's own, e.g. --steep
    top, right = _draw_legend(
        fig, entries, region=region,
        projection=projection, arrow_ref=ref if arrows and moved else None,
        arrow_scale=scale, dot_ref=dot_ref, m_per_mm=m_per_mm,
        floor_cm=legend_floor_cm, t_key=t_key, arrow_note=arrow_note,
        t_colour=recent_mode[0].total_colour if recent_mode else SINCE_GREY,
        arrow_colour=SINCE_MEAN_COLOR if arrow_fit == "mean"
        else ref_arrow_colour(recent_mode),
        newest=None if recent_mode else newest_day(tracks), daily=per_day(tracks),
    )  # fmt: skip
    boxes.append((0.0, right, 0.0, top))
    newest = newest_day(tracks)
    if recent_mode and newest is not None:
        # the monitoring look: the newest day top centre, between the logo
        # and the colour bar, on a box as the colour bar's (BGÓ 2026-11-08)
        text, colour = newest_text(newest)
        fig.text(position="TC", justify="TC", offset=f"0c/-{NEWEST_TOP_CM}c",
                 text=text, font=f"{LEGEND_FONT},{colour}", fill="white@15",
                 pen="0.4p,gray40", clearance="0.15c/0.1c")  # fmt: skip
        half = maps.text_width_cm(text, LEGEND_FONT) / 2 + 0.3
        boxes.append((width / 2 - half, width / 2 + half,
                      height - NEWEST_TOP_CM - 0.8, height))  # fmt: skip
    return Drawn(top, tuple(boxes), lons, lats, cpt, tuple(label_sink))


def _cpt_file() -> str:
    """A temporary .cpt file, removed when the program ends."""
    import atexit
    import os
    import tempfile

    fd, path = tempfile.mkstemp(prefix="gpsplot-track-", suffix=".cpt")
    os.close(fd)

    def remove() -> None:
        if os.path.exists(path):
            os.remove(path)

    atexit.register(remove)
    return path


def draw_inset_scales(
    fig: Any,
    box: Sequence[float],
    *,
    dot_ref: float,
    m_per_mm: float,
    arrow_ref: float | None,
    arrow_scale: float,
    daily: bool = False,
) -> None:
    """A zoom inset's own scales, lower left: the dot bar and, when arrows
    are drawn, the reference arrow (the vertical arrows share them;
    ``arrow_ref`` [mm/yr], written in mm/d when ``daily``)."""
    from gps_plot import maps

    font = f"{INSET_FONT},black"
    x, y = maps.region_point(box, 0.04, 0.07)
    bar = dot_ref * m_per_mm / 1000.0 / (111.195 * math.cos(math.radians(y)))
    draw_dot_pair(fig, x, y, bar, style="c0.1c")
    xl, yl = maps.region_point(box, 0.04, 0.13)
    fig.text(x=xl, y=yl, text=f"{dot_ref:g} mm (dots)", font=font, justify="LM",
             fill="white")  # fmt: skip
    if arrow_ref is None:
        return
    x, y = maps.region_point(box, 0.04, 0.22)
    maps._draw_vector_layer(
        fig, np.array([x]), np.array([y]), np.array([float(arrow_ref)]),
        np.array([0.0]), color="black", scale=arrow_scale, confidence=0.39,
        head=ARROW_HEAD, pen_width=ARROW_PEN,
    )  # fmt: skip
    xl, yl = maps.region_point(box, 0.04, 0.28)
    fig.text(x=xl, y=yl, text=ref_label(arrow_ref, daily), font=font, justify="LM",
             fill="white")  # fmt: skip


def draw_zoom_tracks(
    fig: Any,
    tracks: Sequence[Track],
    box: Sequence[float],
    width_cm: float,
    *,
    arrows: bool = True,
    path_days: int = PATH_MEDIAN_DAYS,
    cpt: str | None = None,
    up: bool = True,
    colour_lo: float | None = None,
    colour_top: float = 0.0,
) -> None:
    """The tracks inside a zoom inset's ``box`` (``width_cm`` wide), at
    the inset's own dot and arrow scales, with those scales drawn; the
    dots coloured by the map's ``cpt`` (from ``colour_lo``, as the map's)."""
    w, e, s, n = box[:4]
    inside = [tr for tr in tracks if w <= tr.lon <= e and s <= tr.lat <= n]
    if not inside:
        return
    m_per_mm, dot_ref = dot_scale(inside, km_per_cm(box, width_cm))
    scale, ref = arrow_scale_of(inside, ZOOM_ARROW_CM, region=box, width_cm=width_cm)
    draw_track_marks(fig, inside, m_per_mm=m_per_mm, arrow_scale=scale,
                     arrows=arrows, path_days=path_days, cpt=cpt,
                     cm_per_mm=m_per_mm / (km_per_cm(box, width_cm) * 1000.0),
                     up=up, deg_per_cm=(box[1] - box[0]) / width_cm,
                     colour_lo=colour_lo, colour_top=colour_top)  # fmt: skip
    moved = any(tr.shown and tr.moved and tr.since is not None for tr in inside)
    draw_inset_scales(fig, box, dot_ref=dot_ref, m_per_mm=m_per_mm,
                      arrow_ref=ref if arrows and moved else None,
                      arrow_scale=scale, daily=per_day(inside))  # fmt: skip


def _draw_legend(
    fig: Any,
    entries: Sequence[tuple[str, str]],
    *,
    region: Sequence[float],
    projection: str,
    arrow_ref: float | None,
    arrow_scale: float,
    dot_ref: float,
    m_per_mm: float,
    floor_cm: float,
    newest: dt.date | None = None,
    t_key: str | None = None,
    t_colour: str = SINCE_GREY,
    arrow_colour: str = "black",
    arrow_note: str | None = None,
    daily: bool = False,
) -> tuple[float, float]:
    """The lower-left legend box: on top the arrow reference (when arrows are
    drawn), the dot scale and the ``newest`` day side by side, under them
    with ``t_key`` a grey T line the dot scale's length and its text
    (``moved since …``), then ``entries`` (top down); ``arrow_note`` follows
    the arrow reference (``last 7 days``). Returns its top and right edge
    [cm from the map's lower left]."""
    from gps_plot import maps

    width, height = maps._map_size_cm(region, projection)
    pad, sp = maps.LEGEND_BOX_PAD_CM, LEGEND_LINE_CM / height
    anchor = (0.02, 0.5 * sp + (pad + floor_cm) / height)
    n = len(entries) + (1 if t_key else 0)

    def at(fx: float, line: float) -> tuple[float, float]:
        return maps.region_point(region, anchor[0] + fx / width, anchor[1] + line * sp)

    ref_text = ref_label(arrow_ref, daily) if arrow_ref is not None else ""
    if ref_text and arrow_note:
        ref_text += f", {arrow_note}"
    dot_text = f"{dot_ref:g} mm (dots)"
    arrow_cm = arrow_ref * arrow_scale if arrow_ref is not None else 0.0
    dot_x = (max(arrow_cm, maps.text_width_cm(ref_text, LEGEND_FONT)) + 1.0
             if arrow_ref is not None else 0.0)  # fmt: skip
    bar_cm = dot_ref * m_per_mm / (km_per_cm(region, width) * 1000.0)
    new_x = dot_x + max(bar_cm, maps.text_width_cm(dot_text, LEGEND_FONT)) + 1.0
    new = newest_text(newest) if newest is not None else None
    top_wide = (new_x + maps.text_width_cm(new[0], LEGEND_FONT) if new
                else dot_x + maps.text_width_cm(dot_text, LEGEND_FONT))  # fmt: skip
    t_text = f"{dot_ref:g} mm {t_key}" if t_key else ""
    if t_key:  # the T line before its text
        top_wide = max(top_wide, bar_cm + 0.3 + maps.text_width_cm(t_text, LEGEND_FONT))
    lines = n + 1.8
    box = maps.vector_legend_box(
        region, projection, anchor, sp, lines,
        [label for label, _ in entries] + [" " * 2], LEGEND_FONT, top_wide,
    )  # fmt: skip
    fig.plot(x=box[0], y=box[1], fill=TRACK_LEGEND_FILL, pen=maps.LEGEND_BOX_PEN,
             close=True)  # fmt: skip
    for i, (label, color) in enumerate(reversed(entries)):  # bottom up
        x, y = at(0.0, i)
        fig.text(x=x, y=y, text=label, font=f"{LEGEND_FONT},{color}", justify="LM")
    if t_key:  # as the SEY map's "100 mm moved since installed"
        x, y = at(0.0, n - 1)
        fig.plot(data=np.array([[x, y, 0.0, bar_cm]]), style=f"v{ARROW_HEAD}+et",
                 pen=f"{SINCE_GREY_PEN},{t_colour}")  # fmt: skip
        x, y = at(bar_cm + 0.3, n - 1)
        fig.text(x=x, y=y, text=t_text, font=f"{LEGEND_FONT},{t_colour}",
                 justify="LM")  # fmt: skip
    if arrow_ref is not None:
        x, y = at(0.0, n)
        maps._draw_vector_layer(
            fig, np.array([x]), np.array([y]), np.array([float(arrow_ref)]),
            np.array([0.0]), color=arrow_colour, scale=arrow_scale, confidence=0.39,
            head=ARROW_HEAD, pen_width=ARROW_PEN,
        )  # fmt: skip
        x, y = at(0.0, n + 0.8)
        fig.text(x=x, y=y, text=ref_text, font=f"{LEGEND_FONT},{arrow_colour}",
                 justify="LM")  # fmt: skip
    x0, y0 = at(dot_x, n)
    bar_deg = dot_ref * m_per_mm / 1000.0 / (111.195 * math.cos(math.radians(y0)))
    draw_dot_pair(fig, x0, y0, bar_deg)
    x, y = at(dot_x, n + 0.8)
    fig.text(x=x, y=y, text=dot_text, font=f"{LEGEND_FONT},black", justify="LM")
    if new is not None:
        x, y = at(new_x, n + 0.4)
        fig.text(x=x, y=y, text=new[0], font=f"{LEGEND_FONT},{new[1]}", justify="LM")
    w = region[0]
    right = (max(box[0]) - w) / (region[1] - w) * width
    return (anchor[1] + (lines - 0.5) * sp) * height + pad, right


def trimmed(tr: Track, before_days: int) -> Track:
    """``tr`` with only the days from ``before_days`` before the onset (the
    rates and the zero are the whole track's: they do not depend on it)."""
    keep = tr.days >= -before_days
    vt = tr.vertical
    if vt is not None:
        k = vt.days >= -before_days
        vt = dataclasses.replace(vt, t=vt.t[k], up=vt.up[k], days=vt.days[k])
    return dataclasses.replace(
        tr, t=tr.t[keep], north=tr.north[keep], east=tr.east[keep],
        days=tr.days[keep], vertical=vt,
    )  # fmt: skip


def moved_rate(mm: float, sigma: float, days: FloatArray, count: int
               ) -> tuple[float, float, float, float]:  # fmt: skip
    """The rate the displacement since the onset amounts to: ``mm`` (the
    mean of the newest ``count`` days, σ ``sigma``) over the time from the
    onset, or from a station's first day when it was installed after it
    (BGÓ 2026-12-01, SEY1/SEY9 against SEY's 28.03.2021), to those days →
    ``(first day, mean day, rate, σ)`` [days, mm/yr]."""
    day = float(np.mean(days[-max(count, 1) :]))
    start = max(float(days[0]), 0.0) if days.size else 0.0
    years = max(day - start, 1.0) / YEAR
    return start, day, mm / years, sigma / years


def _series_dots(ax: Any, when: list[dt.datetime], y: FloatArray,
                 days: FloatArray, on_map: Any, lo: float, hi: float, cmap: str,
                 open_days: float) -> Any:  # fmt: skip
    """A panel's dots: before the map's days grey; with ``open_days`` the
    days before ``lo`` open black (as on the map); the rest coloured."""
    pick = [w for w, m in zip(when, on_map, strict=True) if not m]
    ax.scatter(pick, y[~on_map], s=12, color="0.6", zorder=2)
    open_ = on_map & (days < lo) if open_days > 0 else np.zeros(days.size, bool)
    coloured = on_map & ~open_
    if open_.any():
        ax.scatter([w for w, m in zip(when, open_, strict=True) if m], y[open_],
                   s=18, facecolors="none", edgecolors="black", linewidths=0.6,
                   zorder=3)  # fmt: skip
    return ax.scatter([w for w, m in zip(when, coloured, strict=True) if m],
                      y[coloured], c=days[coloured], cmap=cmap, vmin=lo, vmax=hi,
                      s=18, edgecolors="black", linewidths=0.3, zorder=3)  # fmt: skip


def rate_line(
    tr: Track, comp: int, rate: Rate, first_day: float
) -> tuple[FloatArray, FloatArray]:
    """(days, mm) of ``rate`` drawn over the days since ``first_day``: the
    line through the window's mean, as :func:`line_rate` fitted it."""
    y = (tr.north, tr.east)[comp]
    k = tr.days >= first_day
    slope = (rate.north, rate.east)[comp] / YEAR  # mm/day
    d = tr.days[k]
    mid = float(d.mean())
    ends = np.array([float(d[0]), float(d[-1])])
    return ends, float(y[k].mean()) + slope * (ends - mid)


def _up_panel(ax: Any, vt: Vertical, onset: dt.date, t0: dt.datetime, lo: float,
              hi: float, before_days: int, recent_days: int, cmap: str,
              colour: str = SINCE_COLOR, recent_mode: bool = False,
              open_days: float = 0.0, total: str = SINCE_GREY_MPL) -> None:  # fmt: skip
    """The Up panel of :func:`series_figure`: the days as there, the rates
    since the onset and of the last days drawn on them (the numbers of the
    map's legend line)."""
    when = [t0 + dt.timedelta(days=float(d)) for d in vt.days]
    on_map = vt.days >= -before_days
    ax.plot(when, vt.up, color="0.6", lw=0.5, ls=":", zorder=1)
    _series_dots(ax, when, vt.up, vt.days, on_map, lo, hi, cmap, open_days)
    ax.axvline(t0, color="0.3", lw=0.8, ls="--", zorder=0)
    text = []
    if recent_mode and vt.n_after:  # the displacement's rate: grey dashed
        first, day, v, sv = moved_rate(vt.end, vt.end_sigma, vt.days, vt.end_count)
        since = onset + dt.timedelta(days=round(first))
        ax.plot([t0 + dt.timedelta(days=first), t0 + dt.timedelta(days=day)],
                [0.0, vt.end], color=total, lw=2, ls="--", zorder=4)  # fmt: skip
        text.append((f"since {since:%d.%m.%Y}: moved {vt.end:+.0f} ± "
                     f"{vt.end_sigma:.0f} mm = {v:.0f} ± {sv:.0f} mm/yr",
                     total))  # fmt: skip
    lines = (
        ((vt.recent, colour, float(vt.days[-1]) - vt.recent_window,
          f"last {vt.recent_window:.0f} days"),)
        if recent_mode
        else ((vt.since, colour, 0.0, f"since {onset:%d.%m}"),
              (vt.recent, RECENT_COLOR, float(vt.days[-1]) - vt.recent_window,
               f"last {vt.recent_window:.0f} days"))
    )  # fmt: skip
    for rate, color, first, label in lines:
        if rate is None:
            continue
        k = vt.days >= first
        d = vt.days[k]
        ends = np.array([float(d[0]), float(d[-1])])
        mm = float(vt.up[k].mean()) + rate[0] / YEAR * (ends - float(d.mean()))
        ax.plot([t0 + dt.timedelta(days=float(e)) for e in ends], mm, color=color,
                lw=2, zorder=4)  # fmt: skip
        text.append((f"{label}: v = {rate[0]:.0f} ± {rate[1]:.0f} mm/yr", color))
    if not recent_mode:
        text.append((f"vertical {vt.end:+.0f} ± {vt.end_sigma:.0f} mm since "
                     f"{onset:%d.%m}", "black"))  # fmt: skip
    for i, (line, color) in enumerate(text):
        ax.text(0.01, 0.95 - 0.09 * i, line, transform=ax.transAxes, color=color,
                va="top", fontsize=10)  # fmt: skip
    ax.set_ylabel("Up [mm]")
    ax.grid(True, color="0.85", lw=0.5)


def series_figure(
    tr: Track,
    onset: dt.date,
    *,
    recent_days: int = RECENT_DAYS,
    before_days: int = BEFORE_DAYS,
    days_range: tuple[float, float] | None = None,
    cmap: str = DEFAULT_CMAP,
    common_mode: bool = True,
    reference: str | None = None,
    keep_trend: bool = False,
    keep_seasonal: bool = False,
) -> Any:
    """A station's track as a time series: North and East (the trend and
    seasonal before the onset removed, zero at the onset, as on the map),
    with the rate since the onset (blue) and of the last ``recent_days``
    (black) drawn on the data; and Up when the track has its vertical: the numbers of the map's legend. Days the map
    shows as dots are coloured as there (``days_range`` = the map's colour
    scale), earlier ones grey."""
    import matplotlib.figure

    vt = tr.vertical
    fig = matplotlib.figure.Figure(figsize=(9, 9.5 if vt else 6.5),
                                   layout="constrained")  # fmt: skip
    axes = fig.subplots(3 if vt else 2, 1, sharex=True)
    t0 = dt.datetime.combine(onset, dt.time(12))
    when = [t0 + dt.timedelta(days=float(d)) for d in tr.days]
    lo, hi = days_range or (-float(before_days), float(max(tr.days.max(), 1.0)))
    on_map = tr.days >= -before_days
    recent_mode = tr.colour_recent
    open_days = tr.colour_days
    total = (SINCE_GREY_MPL if tr.total_colour == SINCE_GREY
             else mpl_colour(tr.total_colour))  # fmt: skip
    # recent mode (BGÓ 2026-11-08): the displacement's rate a grey dashed
    # line from the onset to the newest days, the recent rate in the
    # station's colour; else the rate since the onset and the recent black
    rates = (
        ((tr.recent, tr.colour, float(tr.days[-1]) - tr.recent_window,
          f"last {tr.recent_window:.0f} days"),)
        if recent_mode
        else ((tr.since, tr.colour, 0.0, f"since {onset:%d.%m}"),
              (tr.recent, RECENT_COLOR, float(tr.days[-1]) - tr.recent_window,
               f"last {tr.recent_window:.0f} days"))
    )  # fmt: skip
    for comp, (ax, name) in enumerate(zip(axes[:2], ("North", "East"), strict=True)):
        y = (tr.north, tr.east)[comp]
        ax.plot(when, y, color="0.6", lw=0.5, ls=":", zorder=1)
        _series_dots(ax, when, y, tr.days, on_map, lo, hi, cmap, open_days)
        ax.axvline(t0, color="0.3", lw=0.8, ls="--", zorder=0)
        text = []
        if recent_mode and tr.n_after:
            end = tr.end[comp]
            sigma = tr.end_sigmas[comp]
            first, day, v, sv = moved_rate(end, sigma, tr.days, tr.end_count)
            since = onset + dt.timedelta(days=round(first))
            ax.plot([t0 + dt.timedelta(days=first), t0 + dt.timedelta(days=day)],
                    [0.0, end], color=total, lw=2, ls="--", zorder=4)  # fmt: skip
            text.append((f"since {since:%d.%m.%Y}: moved {end:+.0f} ± {sigma:.0f} mm "
                         f"= {v:.0f} ± {sv:.0f} mm/yr", total))  # fmt: skip
        for rate, color, first, label in rates:
            if rate is None:
                continue
            days, mm = rate_line(tr, comp, rate, first)
            ax.plot([t0 + dt.timedelta(days=float(d)) for d in days], mm,
                    color=color, lw=2, zorder=4)  # fmt: skip
            v = (rate.north, rate.east)[comp]
            sv = (rate.sigma_north, rate.sigma_east)[comp]
            text.append((f"{label}: v = {v:.0f} ± {sv:.0f} mm/yr", color))
        if tr.since is None:
            text.append((f"{tr.n_after} days since {onset:%d.%m}: too few for a "
                         "rate", "black"))  # fmt: skip
        if tr.before is not None:
            v = (tr.before.north, tr.before.east)[comp]
            sv = (tr.before.sigma_north, tr.before.sigma_east)[comp]
            text.append((f"before the onset: v = {v:.1f} ± {sv:.1f} mm/yr", "0.3"))
        for i, (line, color) in enumerate(text):
            ax.text(0.01, 0.95 - 0.09 * i, line, transform=ax.transAxes,
                    color=color, va="top", fontsize=10)  # fmt: skip
        ax.set_ylabel(f"{name} [mm]")
        ax.grid(True, color="0.85", lw=0.5)
    if vt is not None:
        _up_panel(axes[2], vt, onset, t0, lo, hi, before_days, recent_days, cmap,
                  tr.colour, recent_mode, open_days, total)  # fmt: skip
    # no colour bar (BGÓ 2026-12-01): the series' dots are coloured as the
    # map's, whose colour bar says what they mean; the time axis says it here
    rel = f" relative to {reference}" if reference else ""
    removed = (
        "nothing removed but the zero (trend and seasonal kept)"
        if keep_trend and keep_seasonal
        else "trend before the onset removed, seasonal kept" if keep_seasonal
        else "seasonal before the onset removed, its trend kept" if keep_trend
        else "trend and seasonal before the onset removed"
    )  # fmt: skip
    # two lines: a long reference name must not run off the figure
    what = "motion" if vt is not None else "horizontal motion"
    fig.suptitle(f"{tr.marker}: {what}{rel}\n{removed}", fontsize=12)
    if common_mode:
        axes[-1].text(0.99, 0.02, "network common mode removed",
                     transform=axes[-1].transAxes, ha="right", va="bottom",
                     fontsize=8, color="0.3")  # fmt: skip
    fig.autofmt_xdate()
    return fig
