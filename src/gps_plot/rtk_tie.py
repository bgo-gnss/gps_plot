"""gpsplot rtk-tie: a landslide station in a stable frame, within the day.

RTK gives only the pairs rtk.vedur.is computes; the daily (24 h) GAMIT
solutions give the frame (BGÓ 2026-11-12). The station's daily positions
are taken against the reference stations' weighted mean (the track map's
``--track-ref``, :func:`gps_plot.track.reference_mean`), and an RTK
baseline from it to a neighbour adds the motion WITHIN the days:

    station(t) = daily(t) + [b(t) − b_day(t)]

``daily(t)``, ``b_day(t)`` = the daily positions and the RTK baseline's own
daily medians, at noon, linear between noons. After the newest daily
solution (≈ the last 24–32 h) the station is that day's position plus the
RTK change since that day's tie: provisional, shaded on the figure.

Route 1 (the default, ``--via SVIN-SVIE``): the RTK pair to a neighbour on
the slide, the quietest RTK (fixed, 1-h medians, 7-day sidereal filter as
:mod:`gps_plot.rtk_accel`); it assumes the neighbour moves evenly within
the day (its motion comes from its own daily positions only). ``--compare``
draws route 2, the pair to the stable end (SKFC), ~10x noisier.

Experiment and hold-out check: ``~/gps-data/curation/rtk-daily-tie``.

    gpsplot rtk-tie SVIN --via SVIN-SVIE --compare SVIN-SKFC \\
        --refs SKFC,SLEC,FAGC,KVSK --event svinafellsheidi-2026-09-landslide \\
        --area svinafellsheidi --days 2,7 --out DIR
"""

# Pyright's pandas-stubs strictness is not this repo's gate: pyproject's typing
# policy is `mypy --strict src` (docs/mypy-status.md), which passes on this file.
# The 40 report* findings below it are pandas-stub limitations (NaTType on
# Timestamp arithmetic, Index vs DatetimeIndex, Series vs DataFrame returns)
# in code that runs correctly; scoped here so a real error in this file is the
# one thing that still stands out.
# pyright: reportArgumentType=false, reportReturnType=false, reportOperatorIssue=false, reportAttributeAccessIssue=false

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

COMP = ("N", "E", "U")
NOON = pd.Timedelta(hours=12)
#: data before the plotted span: the sidereal filter's 7 days + its 24 h median
RTK_WARMUP = pd.Timedelta(days=9)
#: RTK figures: the y range from the line's RTK_PCT – (100 − RTK_PCT)
#: percentiles, so the extreme hours run off the axis (BGÓ 2026-11-13)
RTK_PCT = 1.0
#: margins below / above that range, of it, per panel: the top panel's
#: logo, the middle (across, the quietest) panel's rates legend
RTK_PAD = ((0.1, 0.15), (0.1, 0.35), (0.1, 0.1))
#: an RTK station counts as silent once its newest hour is this old (the
#: title's red "Last epoch" rule)
RTK_STALE = pd.Timedelta(hours=1)


def silent_stations(
    newest: dict[str, pd.Timestamp],
    now: dt.datetime,
    rtk: bool,
    via: dict[str, str] | None = None,
) -> list[tuple[str, pd.Timestamp]]:
    """``[(label, newest epoch)]`` of the stations that have gone silent,
    oldest first: a day behind the newest of them, or stale against the
    clock (RTK: :data:`RTK_STALE`; daily: the title's ``data_is_current``).

    Comparing the stations only with each other missed the one that
    stopped last: on 2026-11-16 SVIE went quiet at 13:03, was still the
    newest, and the note blamed SVIN alone, whose RTK pair (SVIN-SVIE)
    needs SVIE. An RTK label names its pair, so that dependence shows.
    """
    from gps_plot import timesmatplt as tplt

    if not newest:
        return []
    ref = max(newest.values())

    def stale(t: pd.Timestamp) -> bool:
        if ref - t >= pd.Timedelta(days=1):
            return True
        if rtk:
            return bool(pd.Timestamp(now) - t >= RTK_STALE)
        return not tplt.data_is_current(t.to_pydatetime())

    def label(s: str) -> str:
        return f"{s} (via {via[s]})" if rtk and via and s in via else s

    return [(label(s), t) for s, t in sorted(newest.items(), key=lambda p: p[1])
            if stale(t)]  # fmt: skip


def silence_text(
    missing: Sequence[tuple[str, pd.Timestamp]], now: dt.datetime, rtk: bool
) -> str:
    """The red note: ``no data: SVIN (via SVIN-SVIE) since 14 Nov, SVIE
    (via SVIE-SKFC) since 16 Nov 13:00`` (RTK silences under a day with the
    hour)."""

    def when(t: pd.Timestamp) -> str:
        recent = rtk and pd.Timestamp(now) - t < pd.Timedelta(days=1)
        return f"{t:%d %b %H:%M}" if recent else f"{t:%d %b}"

    return "no data: " + ", ".join(f"{s} since {when(t)}" for s, t in missing)


# --- the series -------------------------------------------------------------


def daily_in_frame(
    stations: Sequence[str], refs: Sequence[str], onset: dt.date
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Each station's daily N/E/U [mm] minus the reference stations'
    weighted mean (trend + seasonal of each fitted before ``onset``), one
    row per day at noon; and its empirical σ [mm] (:func:`empirical_sigma`:
    the scatter of this series, so the references' noise is in it)."""
    from gps_plot import track

    pre = track.pre_window(onset)
    hor, ups = [], []
    for r in refs:
        t, y = track.load_series(r, pre, up=True)
        hor.append((t, y[:2]))
        ups.append(track.up_series(t, y))
    th, yh = track.reference_mean(hor, pre)
    tu, yu = track.reference_mean(ups, pre)
    ref = pd.DataFrame(
        {
            "N": pd.Series(yh[0], track.day_key(th)),
            "E": pd.Series(yh[1], track.day_key(th)),
            "U": pd.Series(yu[0], track.day_key(tu)),
        }
    )
    values, sigmas = {}, {}
    for s in stations:
        t, y = track.load_series(s, pre, up=True)
        d = pd.DataFrame(y.T, index=track.day_key(t), columns=list(COMP))
        d = (d.groupby(level=0).mean() - ref).dropna(how="all").sort_index()
        sig = empirical_sigma(d, _sigma(s, pre).reindex(d.index))
        for frame in (d, sig):
            frame.index = pd.DatetimeIndex(
                [pd.Timestamp(dt.date.fromordinal(int(o))) + NOON for o in frame.index]
            ).as_unit("ns")
        values[s], sigmas[s] = d, sig
    return values, sigmas


def empirical_sigma(values: pd.DataFrame, formal: pd.DataFrame) -> pd.DataFrame:
    """Daily σ from the scatter of the series itself (BGÓ 2026-11-12, as the
    baseline stacks' ``--baseline-sigma empirical``): per component the
    day-to-day noise 1.4826·MAD(Δ)/√2 over consecutive days (slow motion
    cancels in Δ), and each day's formal σ scaled so their median is that
    noise (a day's relative quality kept). ``values``/``formal`` indexed by
    proleptic day ordinal. Formal σ where too few consecutive days (< 10)."""
    out = formal.copy()
    days = np.asarray(values.index, dtype=float)
    consecutive = np.diff(days) == 1.0
    for c in COMP:
        dv = np.diff(values[c].to_numpy(float))[consecutive]
        dv = dv[np.isfinite(dv)]
        med_formal = float(np.nanmedian(formal[c].to_numpy(float)))
        if dv.size < 10 or not np.isfinite(med_formal) or med_formal <= 0:
            continue
        noise = 1.4826 * float(np.median(np.abs(dv - np.median(dv)))) / np.sqrt(2.0)
        out[c] = formal[c] * (noise / med_formal)
    return out


def _sigma(marker: str, pre: tuple[dt.date, dt.date]) -> pd.DataFrame:
    """The station's daily formal σ N/E/U [mm] by day (proleptic ordinal),
    read as :func:`gps_plot.track.load_series` reads its values."""
    from geo_dataread.products.loader import Source, load
    from geo_dataread.products.velocity_core import window_bounds

    from gps_plot import track

    t0, t1 = window_bounds(pre[0], dt.date.today())
    v = load(marker, t0, t1, Source(frame="itrf14", view="cleaned", ref="plate",
                                    uncert=1e9, pos_dir=None))  # fmt: skip
    df = pd.DataFrame(np.asarray(v.sigma[:3], float).T, index=track.day_key(v.t),
                      columns=list(COMP))  # fmt: skip
    return df.groupby(level=0).mean()


def rtk_binned(
    read: Any, pair: str, start: dt.datetime, end: dt.datetime, every: str = "1h"
) -> pd.DataFrame:
    """Medians over ``every`` (end-labelled; 10 min or 1 h) [mm] of the
    fixed RTK solutions of ``pair`` (A − B), despiked and sidereal-filtered
    as the acceleration warning, from ``start`` on (the filter warms up on
    the days before)."""
    from gps_plot import rtk_accel

    t, y = read(pair, (pd.Timestamp(start) - RTK_WARMUP).to_pydatetime(), end)
    if not np.size(t):
        return pd.DataFrame(columns=list(COMP), dtype=float)
    out = rtk_accel.sidereal(rtk_accel.despike_coarse(rtk_accel.ten_min(t, y)))
    if pd.Timedelta(every) != pd.Timedelta("10min"):
        out = out.resample(every, label="right", closed="right").median()
    out.columns = list(COMP)
    out.index = out.index.as_unit("ns")
    return out[out.index >= pd.Timestamp(start)]


def rtk_series(
    read: Any, pair: str, start: dt.datetime, end: dt.datetime
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(one-minute, 1-h medians)`` [mm] of ``pair`` from ``start`` on, one
    read: the 1-h series as :func:`rtk_binned`; the one-minute values
    despiked and minus the 10-min chain's multipath model, linear between
    its epochs (BGÓ 2026-11-12: the 6 h / 12 h figures at the RTK plots'
    own resolution)."""
    from gps_plot import rtk_accel

    empty = pd.DataFrame(columns=list(COMP), dtype=float)
    t, y = read(pair, (pd.Timestamp(start) - RTK_WARMUP).to_pydatetime(), end)
    if not np.size(t):
        return empty, empty
    ten = rtk_accel.despike_coarse(rtk_accel.ten_min(t, y))
    filtered = rtk_accel.sidereal(ten)
    hour = filtered.resample("1h", label="right", closed="right").median()
    model = (ten - filtered).astype(float)
    one = pd.DataFrame(np.asarray(y, float).T, index=pd.DatetimeIndex(t),
                       columns=["n", "e", "u"])  # fmt: skip
    one = rtk_accel.despike_coarse(one)
    both = model.reindex(model.index.union(one.index)).interpolate(
        method="time", limit_area="inside"
    )  # fmt: skip
    minute = one - both.reindex(one.index)
    out = []
    for df in (minute, hour):
        df = df.copy()
        df.columns = list(COMP)
        df.index = pd.DatetimeIndex(df.index).as_unit("ns")
        out.append(df[df.index >= pd.Timestamp(start)])
    return out[0], out[1]


def rtk_hourly(
    read: Any, pair: str, start: dt.datetime, end: dt.datetime
) -> pd.DataFrame:
    """:func:`rtk_binned` over 1 h."""
    return rtk_binned(read, pair, start, end, "1h")


def day_medians(b: pd.DataFrame, min_frac: float = 0.5) -> pd.DataFrame:
    """The baseline's median per UTC day (bins over at least ``min_frac``
    of the day), at noon."""
    step = pd.Series(b.index).diff().median() if len(b) > 1 else pd.Timedelta("1h")
    per_day = pd.Timedelta("1D") / (step if pd.notna(step) and step > pd.Timedelta(0)
                                    else pd.Timedelta("1h"))  # fmt: skip
    day = (b.index - pd.Timedelta("1ns")).floor("1D")  # bins are end-labelled
    g = b.groupby(day)
    m = g.median()[g.count().min(axis=1) >= min_frac * per_day]
    m.index = (m.index + NOON).as_unit("ns")
    return m


def _interp(daily: pd.DataFrame, t: pd.DatetimeIndex) -> pd.DataFrame:
    x = pd.DatetimeIndex(daily.index).as_unit("ns").asi8.astype(float)
    xt = pd.DatetimeIndex(t).as_unit("ns").asi8.astype(float)
    return pd.DataFrame(
        {
            c: np.interp(xt, x, daily[c].to_numpy(float), left=np.nan, right=np.nan)
            for c in COMP
        },
        index=t,
    )


def tie(
    daily: pd.DataFrame, b: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Timestamp] | None:
    """The station within the day: ``(series, newest daily noon)``; None
    without a common day."""
    bd = day_medians(b)
    common = daily.dropna().index.intersection(bd.index)
    if not len(common) or b.empty:
        return None
    d, bd = daily.loc[common], bd.loc[common]
    t = b.index
    base = _interp(d, t)
    anom = b - _interp(bd, t)
    tail = t > d.index[-1]
    base.loc[tail] = d.iloc[-1].to_numpy()
    anom.loc[tail] = (b.loc[tail] - bd.iloc[-1]).to_numpy()
    return base + anom, d.index[-1]


def rotate(df: pd.DataFrame, azimuth: float) -> pd.DataFrame:
    """N/E/U → along ``azimuth``, across (90° clockwise of it), Up."""
    a = np.radians(azimuth)
    along = df["N"] * np.cos(a) + df["E"] * np.sin(a)
    across = -df["N"] * np.sin(a) + df["E"] * np.cos(a)
    return pd.DataFrame({"along": along, "across": across, "U": df["U"]})


# --- the figure -------------------------------------------------------------


def _series(
    label: str,
    df: pd.DataFrame,
    sig: pd.DataFrame | None,
    azimuth: float | None,
    source: str,
) -> Any:
    """A :class:`gps_plot.series.Series` (t datetime64, y/sigma (3, N) mm)
    on N/E/U or, with ``azimuth``, along/across/Up."""
    from gps_plot.series import Series

    v = rotate(df, azimuth) if azimuth is not None else df
    y = v.to_numpy(float).T
    if sig is None:
        sigma = np.full_like(y, np.nan)
    else:
        s = sig.reindex(df.index).to_numpy(float).T
        if azimuth is not None:  # σ of a rotated pair: the larger horizontal one
            h = np.nanmax(s[:2], axis=0)
            s = np.stack([h, h, s[2]])
        sigma = s
    t = pd.DatetimeIndex(df.index).as_unit("ns").to_numpy()
    return Series(label=label, t=t, y=y, sigma=sigma, meta={"source": source})


def _zeroed(df: pd.DataFrame, start: pd.Timestamp, days: int = 7) -> pd.DataFrame:
    """Minus the median of the first ``days`` days from ``start``, at least
    its first three solutions (each station on its own zero, as the
    baseline stacks)."""
    inside = df[df.index >= start].dropna(how="all")
    first = inside[inside.index < start + pd.Timedelta(days=days)]
    if len(first) < 3:  # a station solved on few days (SVIN): its first three
        first = inside.iloc[:3]
    return df - (first if len(first) else df).median()


def _clip_to(main: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """``other`` with values outside ``main``'s range (+ a margin) as NaN:
    the noisy comparison must not set the scale."""
    lo, hi = main.min(), main.max()
    pad = np.maximum(3.0, 0.5 * (hi - lo))
    return other.where((other >= lo - pad) & (other <= hi + pad))


#: days averaged at either end of the movement since the onset (the
#: polar figure's: 7 after the onset, the newest 2)
ONSET_DAYS, END_DAYS = 7.0, 2.0
#: the movement must stand this many σ above its noise for a direction
MOTION_SIGMA = 2.0


def onset_direction(
    values: pd.DataFrame, sigma: pd.DataFrame, onset: dt.date
) -> float | None:
    """The azimuth [°] of the horizontal movement since ``onset``: the
    median of the newest ``END_DAYS`` minus that of the first
    ``ONSET_DAYS`` after it (at least three solutions each end), when it
    stands ``MOTION_SIGMA`` σ out of the noise; None otherwise."""
    on = pd.Timestamp(onset)
    after = values[values.index >= on][["N", "E"]].dropna()
    if len(after) < 6:
        return None
    first = after[after.index < on + pd.Timedelta(days=ONSET_DAYS)]
    first = first if len(first) >= 3 else after.iloc[:3]
    last = after[after.index > after.index[-1] - pd.Timedelta(days=END_DAYS)]
    last = last if len(last) >= 3 else after.iloc[-3:]
    d = (last.median() - first.median()).to_numpy(float)
    size = float(np.hypot(*d))
    noise = sigma[["N", "E"]].median().to_numpy(float)
    sig = float(np.hypot(*noise)) * np.sqrt(1.0 / len(first) + 1.0 / len(last))
    if not np.isfinite(size) or size <= MOTION_SIGMA * sig:
        return None
    return float(np.degrees(np.arctan2(d[1], d[0])) % 360.0)


def line_sigma(df: pd.DataFrame, azimuth: float | None, sub_day: bool) -> np.ndarray:
    """The RTK line's own noise per plotted component [mm] (BGÓ 2026-11-12,
    the ±1σ bar): 1.4826·MAD of its departure from a centred running median
    (1 h for the one-minute values, 12 h for the 1-h medians), so slow
    motion stays out of it and the time-correlated noise within that span
    is in it."""
    v = rotate(df, azimuth) if azimuth is not None else df
    win = pd.Timedelta(hours=1 if sub_day else 12)
    resid = v - v.rolling(win, center=True, min_periods=3).median()
    out = []
    for c in v.columns:
        r = resid[c].to_numpy(float)
        r = r[np.isfinite(r)]
        out.append(
            1.4826 * float(np.median(np.abs(r - np.median(r)))) if r.size else np.nan
        )
    return np.asarray(out)


#: the σ bars' region [axes fraction from the left]: the bars and labels
SIGMA_X0 = 0.55


def crowding(ax: Any, y0: float, y1: float, x0: float = SIGMA_X0) -> int:
    """How many plotted points (every line's vertices, the error bars'
    too) lie in the box x0..1 × y0..y1 of ``ax`` (data y)."""
    n = 0
    lo, hi = sorted((y0, y1))
    for line in ax.get_lines():
        xy = np.column_stack(line.get_data(orig=False)).astype(float, copy=False)
        if not xy.size:
            continue
        try:
            fx = ax.transAxes.inverted().transform(ax.transData.transform(xy))[:, 0]
        except (TypeError, ValueError):
            continue
        y = xy[:, 1]
        n += int(np.count_nonzero((fx >= x0) & (fx <= 1.0) & (y >= lo) & (y <= hi)))
    return n


def legend_room(ax: Any, x0: float = SIGMA_X0) -> tuple[float, float]:
    """(floor, ceiling) [data y] left free by a legend of ``ax`` reaching
    right of ``x0``: a legend in the lower half raises the floor to its
    top, one in the upper half lowers the ceiling to its bottom."""
    lo, hi = ax.get_ylim()
    legend = ax.get_legend()
    if legend is None:
        return lo, hi
    box = legend.get_window_extent(ax.figure.canvas.get_renderer())
    (lx0, ly0), (lx1, ly1) = ax.transAxes.inverted().transform(box)
    if lx1 < x0:
        return lo, hi
    to_data = ax.transData.inverted()
    y_bottom = float(to_data.transform(ax.transAxes.transform((0.0, ly0)))[1])
    y_top = float(to_data.transform(ax.transAxes.transform((0.0, ly1)))[1])
    if (ly0 + ly1) / 2.0 < 0.5:
        return y_top, hi
    return lo, y_bottom


def sigma_bars(fig: Any, bars: Sequence[tuple[str, np.ndarray]]) -> None:
    """A ±2σ bar per series in a right-hand corner of each data panel, in
    the series' colour, "2σ = ±X mm" beside it; all centred on one line
    (BGÓ 2026-11-12: 2σ, the significance the warning asks for). The top
    or the bottom corner, whichever holds fewer plotted points (BGÓ
    2026-11-17: at the top they drowned in the newest data), clear of a
    legend there (:func:`legend_room`), the labels on a light box."""
    for k, ax in enumerate(fig.axes[:3]):
        lo, hi = ax.get_ylim()
        sizes = [2.0 * float(sig[k]) for _, sig in bars]
        ok = [s for s in sizes if np.isfinite(s) and s > 0]
        if not ok:
            continue
        # one centre line for every bar, so the labels share a line (BGÓ
        # 2026-11-12); the longest bar's end 5 % inside the frame
        pad = 0.05 * (hi - lo)
        floor, ceiling = legend_room(ax)  # beside a legend, not on it
        top = ceiling - pad - max(ok)
        bottom = floor + pad + max(ok)
        y = top
        if crowding(ax, bottom - max(ok), bottom + max(ok)) < crowding(
            ax, top - max(ok), top + max(ok)
        ):
            y = bottom
        for i, ((colour, _), s) in enumerate(zip(bars, sizes, strict=True)):
            if not np.isfinite(s) or s <= 0:
                continue
            x = 0.965 - 0.16 * i  # axes fraction, one bar per series leftwards
            tr = ax.get_yaxis_transform()
            ax.errorbar([x], [y], yerr=[[s], [s]], fmt="none", ecolor=colour,
                        elinewidth=2.0, capsize=4, capthick=1.5, transform=tr,
                        zorder=7, clip_on=False)  # fmt: skip
            ax.text(x - 0.012, y, rf"$2\sigma = \pm${_num_mm(s)}", transform=tr,
                    ha="right", va="center", fontsize="small", color=colour,
                    zorder=7, bbox={"facecolor": "white", "alpha": 0.8,
                                    "edgecolor": "none", "pad": 1.5})  # fmt: skip
        ax.set_ylim(lo, hi)


def _num_mm(x: float) -> str:
    return f"{x:.0f} mm" if x >= 10 else f"{x:.1f} mm"


def _ylabels(azimuths: Sequence[float | None]) -> list[str] | None:
    """Motion / Across / Up labels (gps_plot.labels, as the baseline
    figures' ``--axes motion``), the motion azimuth(s) in the first."""
    from gps_plot.labels import component

    if all(a is None for a in azimuths):
        return None  # the frame's own North/East/Up
    which = ", ".join(f"{a:.0f}°" for a in azimuths if a is not None)
    return [
        f"{component('motion', 'en')} {which} [mm]",
        f"{component('across', 'en')} [mm]",
        f"{component('up', 'en')} [mm]",
    ]


def figure(
    series: Sequence[Any],
    styles: Sequence[str],
    colors: Sequence[str],
    *,
    main: str,
    sub: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    last: dt.datetime,
    now: dt.datetime,
    rtk: bool,
    ylabels: Sequence[str] | None = None,
    ylim: Sequence[Any] = (),
    note: str | None = None,
    missing: Sequence[tuple[str, pd.Timestamp]] = (),
) -> Any:
    """The figure in the RTK / baseline-stack template (compose.stack_figure:
    the stack frame, logo, last-epoch title; with ``rtk`` the plot-time line)."""
    from gps_plot import compose, rtk_classic
    from gps_plot import timesmatplt as tplt

    # a series with nothing in the span drops out (a 6 h span after noon
    # holds no daily point: its keep window starts a day before the span)
    kept = [
        i for i, s in enumerate(series) if np.isfinite(np.asarray(s.y, float)).any()
    ]
    if not kept:
        raise ValueError(f"{main}: no data in the span")
    series = [series[i] for i in kept]
    styles = [styles[i] for i in kept]
    colors = [colors[i] for i in kept]
    # RTK: current within the hour; daily: the standard rule (green only
    # through yesterday, tplt.data_is_current; BGÓ 2026-11-13: as the polar)
    current = (now - last < dt.timedelta(hours=1) if rtk
               else tplt.data_is_current(last))  # fmt: skip
    title = tplt.StationTitle(
        main=r"\Huge %s \ \Large %s" % (main, sub),
        status=(r"\LARGE Last epoch: %s UTC" % last.strftime("%d %b %Y %H:%M"))
        if rtk else (r"\LARGE Last datapoint: %s" % last.strftime("%d %b %Y")),
        created=r"\large (Plot created on %s UTC)" % now.strftime("%b %d %Y %H:%M"),
        status_color=tplt.STATUS_CURRENT_COLOR if current else tplt.STATUS_STALE_COLOR,
    )  # fmt: skip
    # RTK: the y range from the line's RTK_PCT percentiles (and every daily
    # point) plus the RTK_PAD margins, so the noisiest hours run off the axis
    # (BGÓ 2026-11-13: motion −15..30, not −20..40 for one spike)
    robust = rtk and not ylim
    fig = compose.stack_figure(
        list(series), title=title, labels=[s.label for s in series],
        start=start.to_pydatetime(), end=end.to_pydatetime(),
        ylim=[0.0] if robust else ylim,
        styles=list(styles), colors=list(colors), fig=tplt._reusable_figure(),
        robust_lines=rtk, robust_pct=RTK_PCT, ylabels=ylabels,
    )  # fmt: skip
    if robust:
        for ax, (below, above) in zip(fig.axes[:3], RTK_PAD, strict=True):
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - below * (hi - lo), hi + above * (hi - lo))
    if note:
        fig.axes[2].text(0.01, 0.98, note, transform=fig.axes[2].transAxes,
                         fontsize="x-small", color="0.3", va="top", wrap=True)  # fmt: skip
    if missing:
        # a station that has stopped delivering is NOT silently absent: the
        # figure keeps updating for the others and says so, in red, top right
        text = silence_text(missing, now, rtk)
        fig.axes[0].text(
            0.995, 0.985, text, transform=fig.axes[0].transAxes,
            fontsize="small", color="red", va="top", ha="right", zorder=20,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "red",
                  "alpha": 0.9},
        )  # fmt: skip
    if rtk:
        rtk_classic.now_line(fig.axes[:3], now=min(now, end.to_pydatetime()), last=last,
                             fontsize=12)  # fmt: skip
    tplt.inpLogo(fig)  # type: ignore[no-untyped-call]
    return fig


# --- the rate lines (BGÓ 2026-11-12) --------------------------------------


@dataclasses.dataclass(frozen=True)
class RateWindow:
    """One polar arrow's window (``gpsplot polar --rtk``'s ``-rtk-rates.json``):
    ``days`` long, ending ``end``; ``shown`` whether the polar figure draws
    the arrow."""

    days: float
    end: pd.Timestamp
    shown: bool
    #: the legend's name of the window (default: its length)
    label: str = ""
    #: the polar arrow's velocity N/E/U [mm/d] (BGÓ 2026-11-13): drawn as
    #: given through the data (only its level fitted); None: fitted here
    neu: tuple[float, float, float] | None = None
    #: its 1 σ N/E/U [mm/d]; None (an RTK window, an old rates file): every
    #: panel's line takes :attr:`shown` (:func:`component_shown`)
    sigma: tuple[float, float, float] | None = None
    #: the same window less its newest day, N/E/U and σ [mm/d] (None: no test)
    loo: tuple[float, float, float] | None = None
    loo_sigma: tuple[float, float, float] | None = None
    #: the N–E correlation of the σ (``ne_corr``; 0: not in the file)
    rho: float = 0.0


def read_rates(path: str | None) -> dict[str, dict[str, RateWindow]]:
    """``{station: {"daily"|"rtk"|"since"|"rtk_since": RateWindow}}`` from
    the polar figure's rates file (``since``: the daily average since the
    onset; ``rtk_since``: the RTK average since the newest episode's
    onset); empty without one (no lines drawn)."""
    if not path:
        return {}
    import json

    doc = json.loads(Path(path).expanduser().read_text())
    out: dict[str, dict[str, RateWindow]] = {}
    for sta, got in doc.get("rovers", {}).items():
        out[sta.upper()] = {}
        for k, v in got.items():
            if k not in ("daily", "rtk", "since", "rtk_since"):
                continue
            end, days = pd.Timestamp(v["end"]), float(v["window_days"])
            # the window's start to the hour: 11:59 less 49.4993 d is the onset day
            start = (end - pd.Timedelta(days=days)).round("h")
            label = {"since": f"since {start:%d %b}",
                     "rtk_since": f"since {start:%d %b %H:%M}"}.get(k, "")  # fmt: skip
            out[sta.upper()][k] = RateWindow(
                days, end, bool(v["shown"]), label, _neu(v.get("neu_mm_per_day")),
                _neu(v.get("neu_sigma_mm_per_day")), _neu(v.get("neu_loo_mm_per_day")),
                _neu(v.get("neu_loo_sigma_mm_per_day")),
                float(v.get("ne_corr") or 0.0),
            )  # fmt: skip
    return out


def _neu(given: Sequence[float | None] | None) -> tuple[float, float, float] | None:
    """A rates file's N/E/U triple (None → nan); None without one."""
    if not given:
        return None
    n, e, u = (float("nan") if x is None else float(x) for x in given)
    return (n, e, u)


def fit_line(
    df: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp
) -> tuple[np.ndarray, np.ndarray, pd.Timestamp] | None:
    """Least-squares line per column of ``df`` over ``[t0, t1]``: (slope
    [mm/d], value at the window's mean time, that time); None with fewer
    than three values."""
    w = df[(df.index >= t0) & (df.index <= t1)]
    if len(w.dropna(how="all")) < 3:
        return None
    x = (w.index - t0) / pd.Timedelta(days=1)
    xc = float(np.mean(x))
    slope, mid = [], []
    for c in w.columns:
        y = w[c].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() < 3:
            slope.append(np.nan)
            mid.append(np.nan)
            continue
        xx = np.asarray(x, float)[ok]
        b = np.polyfit(xx - xc, y[ok], 1)
        slope.append(b[0])
        mid.append(b[1])
    return np.asarray(slope), np.asarray(mid), t0 + pd.Timedelta(days=xc)


def given_line(
    df: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, slope: np.ndarray
) -> tuple[np.ndarray, np.ndarray, pd.Timestamp] | None:
    """:func:`fit_line`'s triple for a GIVEN ``slope`` per column [mm/d]: only
    the level is fitted, the line through each column's mean value at its
    mean time in the window (a least-squares fit of the level alone); None
    with fewer than three values."""
    w = df[(df.index >= t0) & (df.index <= t1)]
    rows = w.dropna(how="all")
    if len(rows) < 3:
        return None
    days = np.asarray((w.index - t0) / pd.Timedelta(days=1), float)
    tc_days = float(
        np.mean(np.asarray((rows.index - t0) / pd.Timedelta(days=1), float))
    )
    mid = []
    for i, c in enumerate(w.columns):
        y = w[c].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() < 3 or not np.isfinite(slope[i]):
            mid.append(np.nan)
            continue
        # the level at tc: the mean at the column's own mean time, moved
        mid.append(
            float(np.mean(y[ok]))
            + float(slope[i]) * (tc_days - float(np.mean(days[ok])))
        )
    return np.asarray(slope, float), np.asarray(mid), t0 + pd.Timedelta(days=tc_days)


def rotated_velocity(neu: Sequence[float], azimuth: float | None) -> np.ndarray:
    """A velocity N/E/U on the figure's axes (along/across/Up with an
    azimuth, as :func:`rotate`)."""
    n, e, u = (float(x) for x in neu)
    if azimuth is None:
        return np.array([n, e, u])
    a = np.radians(azimuth)
    return np.array([n * np.cos(a) + e * np.sin(a), -n * np.sin(a) + e * np.cos(a), u])


def rotated_sigma(
    sigma: Sequence[float], azimuth: float | None, rho: float = 0.0
) -> np.ndarray:
    """N/E/U σ on the panels' axes (:func:`rotated_velocity`'s rotation),
    with ``rho`` the N–E correlation (BGÓ 2026-11-28, Fable's review: taken
    as zero it made SVIN's motion σ too large and its across σ too small;
    :func:`gps_plot.track.rotated_sigma`)."""
    from gps_plot.track import rotated_sigma as along

    n, e, u = (float(x) for x in sigma)
    if azimuth is None:
        return np.array([n, e, u])
    return np.array([along(n, e, rho, azimuth), along(n, e, rho, azimuth + 90.0), u])


def component_shown(win: RateWindow, azimuth: float | None) -> list[bool]:
    """Per panel (motion/N, across/E, Up) whether its line is drawn solid:
    that component above ``track.RECENT_SIGMA`` σ, and with the window's
    newest day left out still so, the same way (:func:`gps_plot.track.holds`;
    BGÓ 2026-11-27: the arrow's horizontal test made a one-day across jump
    look like motion). Without per-component σ (RTK windows, an old rates
    file) every panel takes the arrow's :attr:`RateWindow.shown`."""
    from gps_plot.track import holds

    if win.neu is None or win.sigma is None:
        return [win.shown] * 3
    v = rotated_velocity(win.neu, azimuth)
    s = rotated_sigma(win.sigma, azimuth, win.rho)
    if win.loo is not None and win.loo_sigma is not None:
        lv = rotated_velocity(win.loo, azimuth)
        ls = rotated_sigma(win.loo_sigma, azimuth, win.rho)
    else:
        lv = ls = np.full(3, np.nan)
    out = []
    for c in range(3):
        if not (np.isfinite(v[c]) and np.isfinite(s[c])):
            out.append(win.shown)
            continue
        loo = ((float(lv[c]), float(ls[c]))
               if np.isfinite(lv[c]) and np.isfinite(ls[c]) else None)  # fmt: skip
        out.append(holds((float(v[c]), float(s[c])), loo))
    return out


#: rate line width, its edge's, and the dash pattern (in line widths) of a
#: line below its test; the edge gets the same dashes in points
LINE_W, EDGE_W = 2.4, 4.0
DASH = (5.0, 3.0)


def rate_lines(
    fig: Any,
    lines: Sequence[tuple[pd.DataFrame, RateWindow, str, str]],
    start: pd.Timestamp,
    azimuths: Sequence[float | None] | None = None,
) -> None:
    """Each ``(values as plotted, window, colour, name)``: its line fitted
    over the window, drawn over it (from ``start`` at the earliest) on the
    three data panels, solid on a panel whose component passes its own
    test (:func:`component_shown`), dashed when not; their slopes in a
    legend of their own at the top left of the middle panel (BGÓ 2026-11-12: labels on the lines hid the data;
    2026-11-13: across the motion is the quietest panel)."""
    from matplotlib.lines import Line2D

    handles, texts = [], []
    for i, (values, win, colour, name) in enumerate(lines):
        t0, t1 = win.end - pd.Timedelta(days=win.days), win.end
        az = azimuths[i] if azimuths is not None else None
        if win.neu is not None:  # the polar arrow's own velocity
            got = given_line(values, t0, t1, rotated_velocity(win.neu, az))
        else:
            got = fit_line(values, t0, t1)
        if got is None:
            continue
        slope, mid, tc = got
        a = max(t0, start)
        edge = "w" if colour in ("k", "black") else "k"  # a black line: white edge
        solid = component_shown(win, az)
        for k, ax in enumerate(fig.axes[:3]):
            style = "-" if solid[k] else "--"
            if not np.isfinite(slope[k]):
                continue
            lo, hi = ax.get_ylim()
            ends = [
                mid[k] + slope[k] * ((x - tc) / pd.Timedelta(days=1)) for x in (a, t1)
            ]
            xs = [a.to_pydatetime(), t1.to_pydatetime()]
            # the edge dashed with the line: a solid edge fills the gaps and a
            # dashed line reads as solid (BGÓ 2026-11-28, the 14 d across lines)
            kw: dict[str, Any] = (
                {} if solid[k] else {"dashes": [d * LINE_W / EDGE_W for d in DASH]}
            )
            ax.plot(xs, ends, color=edge, lw=EDGE_W, solid_capstyle="butt",
                    dash_capstyle="butt", zorder=7, **kw)  # fmt: skip
            ax.plot(xs, ends, color=colour, lw=LINE_W, ls=style, solid_capstyle="butt",
                    dash_capstyle="butt", zorder=8,
                    **({} if solid[k] else {"dashes": list(DASH)}))  # fmt: skip
            ax.set_ylim(lo, hi)
        if not np.isfinite(slope[0]):
            continue
        span = win.label or (f"{win.days * 1440:.0f} min" if win.days < 1 / 24
                             else f"{win.days * 24:g} h" if win.days <= 3
                             else f"{win.days:g} d")  # fmt: skip
        handles.append(
            Line2D(
                [], [], color=colour, lw=LINE_W, ls="-" if solid[0] else (0.0, DASH)
            )  # fmt: skip
        )
        texts.append(f"{name} {span}: {slope[0]:+.2f} mm/d"
                     + ("" if solid[0] else " (below its test)"))  # fmt: skip
    if handles:
        # top left of the middle panel (the 2σ bars hold the top right)
        fig.axes[1].legend(handles, texts, loc="upper left",
                           bbox_to_anchor=(0.005, 0.99), fontsize="small",
                           framealpha=0.85, title="rates (top panel)",
                           title_fontsize="x-small")  # fmt: skip


# --- the command ------------------------------------------------------------


def build_parser(prog: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("stations", nargs="+", help="landslide stations, e.g. SVIN SVIE")
    p.add_argument("--via", action="append", default=[],
                   help="RTK pair tying one of the stations, repeatable, e.g. "
                   "--via SVIN-SVIE --via SVIE-SKFC: the station is the end "
                   "listed in the stations (A first), the other end its anchor. "
                   "One RTK figure per station, and one of them all together")  # fmt: skip
    p.add_argument("--compare", action="append", default=[],
                   help="a second RTK pair of a station to draw in its own "
                   "figure, repeatable, e.g. SVIN-SKFC")  # fmt: skip
    p.add_argument("--refs", required=True, help="reference stations, e.g. SKFC,SLEC")
    p.add_argument("--event", default=None,
                   help="events.yaml id whose onset ends the references' trend window")  # fmt: skip
    p.add_argument("--onset", default=None, help="that onset instead, YYYY-MM-DD")
    p.add_argument("--area", default=None,
                   help="station_areas.yaml area: directions: motion of "
                   "<station>-<first ref> for --axes motion")  # fmt: skip
    p.add_argument("--axes", choices=("neu", "motion"), default="neu",
                   help="N/E/U (default) or along the station's directions: "
                   "motion, across it (90° clockwise), Up; files get -motion")  # fmt: skip
    p.add_argument("--days", default="2,7",
                   help="spans of the RTK figures, days (comma separated; under "
                   "a day, e.g. 0.25 = 6 h, with the one-minute values, named -6h)")  # fmt: skip
    p.add_argument("--daily-days", default="",
                   help="spans of the daily-only figures of all the stations, "
                   "days, e.g. 90,365 (none by default)")  # fmt: skip
    p.add_argument("--colors", default="",
                   help="station colours, e.g. SVIN=red,SVIE=#2ca02c")  # fmt: skip
    p.add_argument("--ylim", type=float, default=None,
                   help="daily figures: ± this many mm around the data at least")  # fmt: skip
    p.add_argument("--rtk-since", default=None,
                   help="the RTK figures' --since instead (BGÓ 2026-11-12: from "
                   "1 Aug the RTK figure was too long), e.g. 2026-11-01; or a "
                   "rolling span, e.g. 13d (BGÓ 2026-11-17: named -13d); "
                   "several comma separated, e.g. 2026-11-01,13d")  # fmt: skip
    p.add_argument("--since", default=None,
                   help="also RTK and daily figures from this date, YYYY-MM-DD "
                   "(named -since<YYYYMMDD>), e.g. 2026-08-01")  # fmt: skip
    p.add_argument("--rates", default=None,
                   help="gpsplot polar --rtk's -rtk-rates.json: draw each "
                   "station's rate as a line over the polar arrow's window, the "
                   "daily one on the daily figures, the RTK one on the RTK figures")  # fmt: skip
    p.add_argument("--out", required=True, help="directory of the figures")
    p.add_argument("--end", default=None, help="UTC 'YYYY-MM-DD HH:MM' (default now)")
    return p


def rolling_days(text: str) -> float | None:
    """``13d`` -> 13.0: a rolling span [days] for --rtk-since; None for a
    date."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*d\s*", text)
    return float(m.group(1)) if m else None


def _onset(args: argparse.Namespace, config: Any) -> dt.date:
    """The onset DATE (the trend window ends a week before it)."""
    from gps_plot import products

    if args.onset:
        return dt.date.fromisoformat(args.onset)
    if not args.event:
        raise ValueError("--event or --onset")
    events = products.load_yaml(Path(config.config_path).expanduser() / "events.yaml")
    for ev in events.get("events") or []:
        if ev.get("id") == args.event and ev.get("onset"):
            return dt.date.fromisoformat(str(ev["onset"]))
    raise ValueError(f"events.yaml: no onset for {args.event}")


def _azimuth(config: Any, area: str | None, pair: str) -> float | None:
    from gps_plot import products

    if not area:
        return None
    table = products.area_table(
        products.load_yaml(Path(config.config_path).expanduser() / "station_areas.yaml")
    )
    got: Mapping[str, Any] = (table.get(area) or {}).get("directions") or {}
    motion = (got.get(pair.upper()) or {}).get("motion")
    return None if motion is None else float(motion)


def _event_lines(config: Any, area: str | None) -> dict[str, list[str]]:
    """The area's events.yaml onsets as ``{"YYYYMMDD": [colour]}`` for
    ``timesmatplt.addEvent``, coloured as the baseline figures (plots.yaml
    ``event_colours``; BGÓ 2026-11-12: the 23.9. onset on the daily
    figures); empty without an area or file."""
    from gps_plot import products

    if not area:
        return {}
    base = Path(config.config_path).expanduser()
    try:
        events = products.load_yaml(base / "events.yaml").get("events") or []
        plots = products.load_yaml(base / "plots.yaml")
    except OSError:
        return {}
    colours = {**products.DEFAULT_EVENT_COLOURS, **(plots.get("event_colours") or {})}
    out: dict[str, list[str]] = {}
    for spec in products.event_specs(events, [area], colours):
        day, colour = spec.split(",", 1)
        out[day] = [colour]
    return out


#: every figure's saved width [in, figure coordinates] (BGÓ 2026-11-12: the
#: daily and the RTK figures side by side on the Vöktun page at one size; the
#: trimmed width differed by the RTK's now-line label): from left of the
#: y labels to past that label
SAVE_X = (0.9, 12.5)


def trim_tick_labels(fig: Any) -> None:
    """Hide the data panels' x tick labels that reach past the panel's
    left or right edge (BGÓ 2026-11-12: "13 Nov 26" at the end of the
    axis stuck out of the figure)."""
    fig.canvas.draw()
    for ax in fig.axes[:3]:
        box = ax.get_window_extent()
        for lab in ax.get_xticklabels(which="both"):
            if not lab.get_visible() or not lab.get_text():
                continue
            ext = lab.get_window_extent()
            if ext.x1 > box.x1 + 1.0 or ext.x0 < box.x0 - 1.0:
                lab.set_visible(False)


def save_bbox(fig: Any) -> Any:
    """The saved area [in]: :data:`SAVE_X` wide, the tight box's height."""
    import matplotlib as mpl
    from matplotlib.transforms import Bbox

    pad = float(mpl.rcParams["savefig.pad_inches"])
    tight = fig.get_tightbbox()
    return Bbox([[SAVE_X[0], tight.y0 - pad], [SAVE_X[1], tight.y1 + pad]])


def _save(fig: Any, path: Path, prog: str) -> None:
    import matplotlib.pyplot as plt

    from gps_plot import timesmatplt as tplt

    trim_tick_labels(fig)
    tmp = path.with_name(f".{path.stem}.png")
    fig.savefig(str(tmp), bbox_inches=save_bbox(fig), dpi=tplt.PNG_DPI)
    os.replace(tmp, path)
    plt.close(fig)
    print(f"{prog}: {path}")


def _route(pair: str, stations: Sequence[str]) -> tuple[str, str, float]:
    """``(station, anchor, sign)`` of an RTK pair A-B: the station is the end
    among ``stations`` (A first), the anchor the other end; sign −1 when the
    station is B (station − anchor = −(A − B))."""
    a, _, b = pair.upper().partition("-")
    if a in stations:
        return a, b, 1.0
    if b in stations:
        return b, a, -1.0
    raise ValueError(f"--via/--compare {pair}: neither end is one of {list(stations)}")


def _span_name(days: float) -> str:
    return f"{days * 24:g}h" if days < 1 else f"{days:g}d"


def run(prog: str, argv: list[str]) -> int:
    import matplotlib

    matplotlib.use("Agg")
    from geo_dataread.rtk_read import list_baselines, rtk_dir

    from gps_plot import compose, rtk_status
    from gps_plot.cli import common
    from gps_plot.plot_gps_timeseries import _load_config

    args = build_parser(prog).parse_args(argv)
    config = _load_config()
    stations = [s.upper() for s in args.stations]
    refs = [r.strip().upper() for r in args.refs.split(",") if r.strip()]
    rtk_spans = sorted(float(x) for x in args.days.split(",") if x.strip())
    daily_spans = sorted(float(x) for x in args.daily_days.split(",") if x.strip())
    now = dt.datetime.now(dt.UTC).replace(tzinfo=None, second=0, microsecond=0)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp(now)
    #: span [days] -> its file name part, for --since
    names_of: dict[float, str] = {}
    rtk_whens = [
        w.strip() for w in (args.rtk_since or args.since or "").split(",") if w.strip()
    ]
    for when, rtk in ((args.since, False), *((w, True) for w in rtk_whens)):
        if not when:
            continue
        rolling = rolling_days(when) if rtk else None
        if rolling is not None:  # a span back from the end, not a date
            rtk_spans = sorted({*rtk_spans, rolling})
            continue
        since = pd.Timestamp(when)
        sd = (end - since) / pd.Timedelta(days=1)
        names_of[sd] = f"since{since:%Y%m%d}"
        if rtk:
            rtk_spans = sorted({*rtk_spans, sd})
        else:
            daily_spans = sorted({*daily_spans, sd})

    def span_name(days: float) -> str:
        return names_of.get(days, _span_name(days))

    try:
        rates = read_rates(args.rates)
    except (OSError, ValueError, KeyError) as exc:
        print(f"{prog}: --rates: {exc}", file=sys.stderr)
        rates = {}
    out = Path(args.out).expanduser()
    if str(out.resolve()).startswith("/mnt_data"):
        print(f"{prog}: never write under /mnt_data", file=sys.stderr)
        return 2
    given = dict(kv.split("=", 1) for kv in args.colors.split(",") if "=" in kv)
    palette = compose.series_colors(stations)
    colors = {s: given.get(s, c) for s, c in zip(stations, palette, strict=True)}
    along = args.axes == "motion"
    tail = "-motion" if along else ""
    frame_name = "mean of " + ", ".join(refs)
    #: station -> {"1h"|"1min": (series, newest daily noon)}, its pair
    tied: dict[str, dict[str, Any]] = {}
    via_of: dict[str, str] = {}
    compare: dict[str, tuple[str, dict[str, Any]]] = {}
    try:
        onset = _onset(args, config)
        routes = [_route(p, stations) for p in args.via]
        anchors = [a for _, a, _ in routes if a not in stations]
        daily, sigma = daily_in_frame(stations + sorted(set(anchors)), refs, onset)
        # the motion axis: the movement since the onset in this frame (as the
        # polar figure's, BGÓ 2026-11-12: the long-term direction, not the
        # 14-day rate's); station_areas.yaml directions: motion when there
        # is no movement above its noise yet
        azim: dict[str, float | None] = {s: None for s in stations}
        how: dict[str, str] = {}
        if along:
            for s in stations:
                got_az = onset_direction(daily[s], sigma[s], onset)
                if got_az is not None:
                    azim[s], how[s] = got_az, "since onset"
                else:
                    azim[s] = _azimuth(config, args.area, f"{s}-{refs[0]}")
                    how[s] = "directions: motion"
            if any(a is None for a in azim.values()):
                raise ValueError("--axes motion: a station has neither movement "
                                 "since the onset nor a directions: motion "
                                 f"<station>-{refs[0]} in --area")  # fmt: skip
        if routes and rtk_spans:
            read = rtk_status.rtk_reader(
                list_baselines(rtk_dir(common.config_dir(config, "rtk_dir")))
            )
            span0 = (end - pd.Timedelta(days=max(rtk_spans) + 1)).to_pydatetime()
            for pair, (sta, anchor, sign) in zip(args.via, routes, strict=True):
                b1, b = (
                    sign * x for x in rtk_series(read, pair, span0, end.to_pydatetime())
                )
                # the station's own days; on days without one (SVIN is solved
                # on fewer days than SVIE) the anchor's + the pair's daily
                # median: station = anchor + (station − anchor)
                plus = daily[anchor] + day_medians(b).reindex(daily[anchor].index)
                base = daily[sta].combine_first(plus)
                # 1-h medians for the days-long figures, the one-minute
                # values for those under a day (BGÓ 2026-11-12)
                got = {"1h": tie(base, b), "1min": tie(base, b1)}
                if got["1h"] is None:
                    print(f"{prog}: {pair}: no day in common with the daily solutions",
                          file=sys.stderr)  # fmt: skip
                    continue
                tied[sta], via_of[sta] = got, pair.upper()
            for pair in args.compare:
                sta, _, sign = _route(pair, stations)
                c1, c1h = (
                    sign * x for x in rtk_series(read, pair, span0, end.to_pydatetime())
                )
                compare[sta] = (pair.upper(), {
                    k: (g[0] if (g := tie(daily[sta], c)) else None)
                    for k, c in (("1h", c1h), ("1min", c1))
                })  # fmt: skip
    except (OSError, ValueError, KeyError) as exc:
        print(f"{prog}: {exc}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)

    def last_finite(df: pd.DataFrame) -> pd.Timestamp | None:
        """The newest row carrying any finite value (None: the window is empty).

        A rover that has gone quiet (SVIN stops delivering for days at a time)
        leaves a span with no usable values at all; asking for ``index[-1]``
        then raised IndexError and killed the WHOLE run, so every other
        station's frame figures stopped being produced too. The figure for that
        station and span is skipped with a line on stderr instead.
        """
        got = df.dropna(how="all")
        return None if got.empty else pd.Timestamp(got.index[-1])

    def missing_since(
        frame_of: Callable[[str], pd.DataFrame | None],
        names: Sequence[str],
        rtk: bool,
    ) -> list[tuple[str, pd.Timestamp]]:
        """:func:`silent_stations` over each station's newest finite epoch.

        A rover that has gone quiet (SVIN stops delivering for days) still gets
        its figure — the others keep updating — but the gap is stated in red
        rather than left to be inferred from a shorter series.
        """
        newest = {s: f for s in names
                  if (frame := frame_of(s)) is not None
                  and (f := last_finite(frame)) is not None}  # fmt: skip
        return silent_stations(newest, now, rtk, via_of)

    def tied_frame(sta: str) -> pd.DataFrame | None:
        got = tied.get(sta, {}).get("1h")
        return None if got is None else got[0]

    def motion_note(names: Sequence[str]) -> str:
        """The motion axis of ``names``, on its own line of the note."""
        if not along:
            return ""
        parts = [f"{n} {azim[n]:.0f}°" + ("" if how.get(n) == "since onset"
                                         else " (directions: motion)")
                 for n in names]  # fmt: skip
        return "\nmotion axis = the movement since the onset: " + ", ".join(parts)

    def figure_or_none(*a: Any, **k: Any) -> Any:
        """:func:`figure`, or None (a line on stderr) when the span holds
        nothing to draw: one empty figure must not stop the others (BGÓ
        2026-11-17: SVIN's 12 h figure stopped the 2 d, 7 d and since
        figures for a morning)."""
        try:
            return figure(*a, **k)
        except ValueError as err:
            print(f"{prog}: {err}, figure skipped", file=sys.stderr)
            return None

    def piece(
        sta: str, days: float
    ) -> tuple[pd.DataFrame, pd.Series, pd.Timestamp] | None:
        """The station's tied series over the span's keep window, its zero
        (its first hour, or six for days-long spans) and newest daily noon."""
        got = tied[sta]["1min" if days < 1 else "1h"]
        if got is None:
            return None
        series, newest = got
        start = end - pd.Timedelta(days=days)
        main = series.loc[start - pd.Timedelta(days=1) : end]
        head = main[(main.index >= start)
                    & (main.index < start + pd.Timedelta(hours=1 if days < 1 else 6))]  # fmt: skip
        if days not in names_of and len(head.dropna(how="all")):
            return main, head.median(), newest
        # a since-figure (weeks: a few wild RTK hours at its start must not
        # set it; or no RTK there, older than the archive) or no RTK at the
        # span's start: the daily figure's zero, so the two agree
        d0 = daily[sta].loc[start - pd.Timedelta(days=1) : end]
        zero = (d0 - _zeroed(d0, start)).median()
        if zero.notna().any():
            return main, zero, newest
        # no daily day in the span either (just after midnight, the newest
        # daily two days old, SVIN quiet at the span's start: 2026-11-17 a
        # NaN zero emptied the figure and the ValueError stopped the run):
        # the first RTK hour(s) the span has
        inside = main.loc[start:].dropna(how="all")
        if inside.empty:
            return None
        t0 = inside.index[0]
        first = inside[inside.index < t0 + pd.Timedelta(hours=1 if days < 1 else 6)]
        return main, first.median(), newest

    def plotted(df: pd.DataFrame, azimuth: float | None) -> pd.DataFrame:
        """``df`` on the figure's axes (rotated with ``--axes motion``)."""
        return rotate(df, azimuth) if azimuth is not None else df

    def tied_values(sta: str, win: RateWindow, zero: pd.Series) -> pd.DataFrame:
        """The station's tied RTK over the window (one-minute values for a
        window under a day, as the polar figure's) minus the figure's
        ``zero``, on the figure's axes."""
        got = tied[sta]["1min" if win.days < 1 else "1h"]
        if got is None:
            return pd.DataFrame(columns=["N", "E", "U"], dtype=float)
        lo = win.end - pd.Timedelta(days=win.days)
        return plotted(got[0].loc[lo : win.end] - zero, azim[sta])

    def resolution(days: float) -> str:
        return "1-min values" if days < 1 else "1-h medians"

    for days in rtk_spans:
        start = end - pd.Timedelta(days=days)
        keep = slice(start - pd.Timedelta(days=1), end)
        made: list[tuple[str, pd.DataFrame, pd.Series, pd.Timestamp]] = []
        for sta in stations:
            if sta not in tied or (span_got := piece(sta, days)) is None:
                continue
            main, zero, newest = span_got
            span_last = last_finite(main.loc[start:])  # the figure's own span
            if span_last is None:
                print(f"{prog}: {sta} {span_name(days)}: no data in the window, "
                      "figure skipped", file=sys.stderr)  # fmt: skip
                continue
            made.append((sta, main, zero, newest))
            ser, sty, col = [], [], []
            cmp = compare.get(sta)
            if cmp is not None and cmp[1].get("1min" if days < 1 else "1h") is not None:
                other = cmp[1]["1min" if days < 1 else "1h"].loc[keep] - zero
                ser.append(_series(f"{sta} via {cmp[0]} (comparison)",
                                   _clip_to(main - zero, other), None, azim[sta], "rtk"))  # fmt: skip
                sty.append("line")
                col.append("0.7")
            ser += [
                _series(f"{sta} (RTK {via_of[sta]})", main - zero, None, azim[sta], "rtk"),
                _series(f"{sta} daily", daily[sta].loc[keep] - zero,
                        sigma[sta].loc[keep], azim[sta], "daily"),
            ]  # fmt: skip
            sty += ["line", "marked"]
            col += [colors[sta], colors[sta]]
            note = (
                f"RTK {via_of[sta]} ({resolution(days)}) tied to the daily "
                f"solutions (daily medians, linear between noons); after "
                f"{newest:%d %b}: provisional{motion_note([sta])}"
            )
            last = min(span_last.to_pydatetime(), now)
            fig = figure_or_none(ser, sty, col, main=f"{sta}: RTK + daily",
                         sub=f"frame: {frame_name}", start=start, end=end, last=last,
                         now=now, rtk=True,
                         ylabels=_ylabels([azim[sta]]) if along else None,
                         note=note)  # fmt: skip
            if fig is None:
                continue
            kinds = [k for k in ("rtk_since", "rtk") if k in rates.get(sta, {})]
            rate_lines(fig, [(tied_values(sta, rates[sta][k], zero), rates[sta][k],
                              colors[sta] if k == "rtk" else "k", sta) for k in kinds],
                       start, [azim[sta]] * len(kinds))  # fmt: skip
            # after the rate lines and their legend: the bars take the emptier
            # corner (sigma_bars)
            sigma_bars(fig, [(colors[sta], line_sigma(main[main.index >= start],
                                                      azim[sta], days < 1))])  # fmt: skip
            _save(fig, out / f"{sta}-tied-{span_name(days)}{tail}.png", prog)
        if len(made) < 2:
            continue
        # all the stations together, each on its own zero and motion azimuth
        ser, sty, col = [], [], []
        for sta, main, zero, _newest in made:
            what = f"{sta} (RTK {via_of[sta]}" + (
                f", {azim[sta]:.0f}°)" if azim[sta] is not None else ")"
            )
            ser.append(_series(what, main - zero, None, azim[sta], "rtk"))
            sty.append("line")
            col.append(colors[sta])
        for sta, _main, zero, _newest in made:
            ser.append(_series(f"{sta} daily", daily[sta].loc[keep] - zero,
                               sigma[sta].loc[keep], azim[sta], "daily"))  # fmt: skip
            sty.append("marked")
            col.append(colors[sta])
        names = [m[0] for m in made]
        newest_all = min(m[3] for m in made)
        note = (
            f"RTK ({resolution(days)}) "
            + ", ".join(f"{s} via {via_of[s]}" for s in names)
            + f", tied to the daily solutions; after {newest_all:%d %b}: provisional"
            + motion_note([m[0] for m in made])
        )
        lasts = [f for m in made if (f := last_finite(m[1].loc[start:])) is not None]
        if not lasts:  # nothing finite anywhere in this span
            continue
        last = min(max(lasts).to_pydatetime(), now)
        fig = figure_or_none(ser, sty, col, main=f"{', '.join(names)}: RTK + daily",
                     sub=f"frame: {frame_name}", start=start, end=end, last=last,
                     now=now, rtk=True,
                     ylabels=_ylabels([azim[s] for s in names]) if along else None,
                     note=note,
                     missing=missing_since(tied_frame, names, True))  # fmt: skip
        if fig is None:
            continue
        # the RTK arrow's window in the station's colour, the average since
        # the newest episode's onset black (BGÓ 2026-11-12)
        got_lines = [(m, k) for k in ("rtk_since", "rtk") for m in made
                     if k in rates.get(m[0], {})]  # fmt: skip
        rate_lines(fig, [(tied_values(m[0], rates[m[0]][k], m[2]), rates[m[0]][k],
                          colors[m[0]] if k == "rtk" else "k", m[0])
                         for m, k in got_lines], start,
                   [azim[m[0]] for m, _ in got_lines])  # fmt: skip
        sigma_bars(fig, [(colors[m[0]], line_sigma(m[1][m[1].index >= start],
                                                   azim[m[0]], days < 1))
                         for m in made])  # fmt: skip
        _save(fig, out / f"{'_'.join(names)}-tied-{span_name(days)}{tail}.png", prog)

    ylabels = _ylabels([azim[s] for s in stations]) if along else None
    event_lines = _event_lines(config, args.area) if daily_spans else {}
    for days in daily_spans:
        start = end - pd.Timedelta(days=days)
        keep = slice(start - pd.Timedelta(days=1), end)
        # each station on its own motion azimuth: said in the legend
        ser = [_series(s if azim[s] is None else f"{s} ({azim[s]:.0f}°)",
                       _zeroed(daily[s].loc[keep], start), sigma[s].loc[keep],
                       azim[s], "daily")
               for s in stations]  # fmt: skip
        last_days = [
            f for s in stations if (f := last_finite(daily[s].loc[start:])) is not None
        ]
        if not last_days:
            print(f"{prog}: daily {days:g} d: no daily data in the window, "
                  "figure skipped", file=sys.stderr)  # fmt: skip
            continue
        last_day = max(last_days)
        fig = figure_or_none(ser, ["points"] * len(ser), [colors[s] for s in stations],
                     main=f"{', '.join(stations)}",
                     sub=f"frame: {frame_name}, plate removed",
                     start=start, end=end, last=last_day.to_pydatetime(), now=now,
                     rtk=False, ylabels=ylabels,
                     ylim=[args.ylim] if args.ylim else [],
                     missing=missing_since(daily.get, stations, False),
                     note=f"daily (24 h), cleaned, minus the weighted daily mean of "
                     f"{', '.join(refs)} (trend + seasonal removed); empirical "
                     f"$\\sigma$"
                     f"{motion_note(stations)}")  # fmt: skip
        if fig is None:
            continue
        # on the three data panels only (addEvent would draw on the logo's
        # axes too)
        for day, (colour, *_rest) in event_lines.items():
            when = dt.datetime.strptime(day, "%Y%m%d")
            for ax in fig.axes[:3]:
                ax.axvline(x=when, color=colour, zorder=2)
        # the 14-day rate in the station's colour, the average since the
        # onset black (BGÓ 2026-11-12), as the polar figure's arrows
        got_daily = [(s, k) for k in ("since", "daily") for s in stations
                     if k in rates.get(s, {})]  # fmt: skip
        rate_lines(fig, [
            (plotted(_zeroed(daily[s].loc[keep], start), azim[s]), rates[s][k],
             colors[s] if k == "daily" else "k", s)
            for s, k in got_daily
        ], start, [azim[s] for s, _ in got_daily])  # fmt: skip
        name = names_of.get(days, f"{days:g}d")
        _save(fig, out / f"{'_'.join(stations)}-frame-{name}{tail}.png", prog)
    return 0
