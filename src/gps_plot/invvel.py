"""``gpsplot invvel``: inverse-velocity failure forecast of a baseline (trial).

For a baseline rover − reference (the rover on the slide, the reference on
stable ground) this reads the series, takes the displacement along the
motion direction of ``station_areas.yaml`` ``directions:``, and runs the
prospective inverse-velocity forecast of :mod:`gps_analysis.inverse_velocity`
(Leinauer et al. 2023). It writes, per pair:

    <out>/<A>_<B>-invvel-<kind>.json   the newest row's record + its history
    <out>/<A>_<B>-invvel-<kind>.pdf    displacement, velocity, 1/v with the
                                       fitted lines, time to failure

The three data kinds and their adapters:

    daily   24 h GLOBK .pos, cleaned plate view            :func:`load_daily`
    8h      8 h sessions (itrf2020 only), same view        :func:`load_daily`
    rtk     RTKLIB baseline, fixed solutions, hourly
            medians                                        :func:`load_rtk`

``<out>`` defaults to ``~/gps-data/curation/inverse-velocity/out``; a
directory inside the plot tree (``fig_dir``) needs ``--publish`` (yang, the
Vöktun page). A forecast is only to be read when the record says ``valid``;
``state`` says what the row is (``no_onset``, ``no_fit``, ``far``,
``not_usable``, ``reached``, ``provisional``, ``forecast``).

Review 2026-12-13 (``~/gps-data/curation/inverse-velocity/review-fable``):

- The analysis start is a parameter of the method (the quantiles of the
  onset rule run over everything since it), so it is pinned per pair in
  station_areas.yaml, the paper's "trend update" when moved::

      svinafellsheidi:
        invvel:
          start: {SVIN-SKFC: 2026-06-01, SVIE-SKFC: 2026-06-01}

  ``-s`` wins; without either it rolls (end − 180 d) and the record says so.
- No lag correction unless ``--lag-correction`` (the paper's numbers).
- ``--no-forecast`` (the page): no failure time in the status line, the
  JSON ``latest`` or the figure, only the state and the onset with its age.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gps_plot.cli import common

#: where the trial writes; the plot tree only with --publish
DEFAULT_OUT = "~/gps-data/curation/inverse-velocity/out"

#: data kind -> (default preset of gps_analysis.inverse_velocity, days read)
KINDS: dict[str, tuple[str, float]] = {
    "daily": ("daily", 180.0),
    "8h": ("8h", 180.0),
    "rtk": ("rtk", 45.0),
}

#: the monitoring levels of the Vöktun page, drawn on the velocity panel [mm/d]
LEVELS = (1.0, 3.0, 5.0)

EXAMPLES = """examples:
  gpsplot invvel SVIN-SKFC SVIE-SKFC --area svinafellsheidi
  gpsplot invvel SVIN-SKFC --kind rtk --area svinafellsheidi --save pdf,png
  gpsplot invvel SVIN-SKFC --direction 292 --preset daily-long -s 20260901
  gpsplot invvel SVIN-SKFC SVIE-SKFC --area svinafellsheidi --no-forecast \
      --publish --out PLOTS/locations/skridurogflod/svinafellsheidi/graphs/invvel
"""


def build_parser(
    parser: argparse.ArgumentParser | None = None, config: Any = None
) -> argparse.ArgumentParser:
    from gps_analysis.inverse_velocity import PRESETS

    from gps_plot.rtk import _when

    if parser is None:
        parser = argparse.ArgumentParser(prog="gpsplot invvel")
    parser.description = textwrap.fill(
        "Inverse-velocity failure forecast (Leinauer et al. 2023) of a "
        "baseline rover-reference along its motion direction: a JSON record "
        "and one diagnostic figure per pair. A trial: nothing is written to "
        "the plot tree. No forecast is given until an onset of acceleration "
        "is found; flagged rows are not forecasts.",
        width=78,
    )
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = EXAMPLES
    parser.add_argument(
        "Series", nargs="+", help="AAAA-BBBB baselines, rover first (A − B)"
    )
    parser.add_argument(
        "--kind", choices=sorted(KINDS), default="daily",
        help="the data: daily (24 h), 8h sessions or rtk (hourly medians of "
        "the fixed solutions); default daily",
    )  # fmt: skip
    parser.add_argument(
        "--preset", choices=sorted(PRESETS), default=None,
        help="window set (default: the kind's own; rtk-fast only above "
        "~10 mm/day, daily-long for a second opinion)",
    )  # fmt: skip
    parser.add_argument(
        "--area", default=None,
        help="station_areas.yaml area (cdn slug) whose directions: to use, "
        "e.g. svinafellsheidi (default: any area that lists the pair)",
    )  # fmt: skip
    parser.add_argument(
        "--direction", type=float, default=None, metavar="AZIMUTH",
        help="motion azimuth [deg], instead of the config's directions: motion",
    )  # fmt: skip
    parser.add_argument(
        "--along", choices=("motion", "slope"), default="motion",
        help="project on directions: motion (horizontal; default) or on the "
        "slope: its downslope azimuth and dip from directions: slope, in 3-D "
        "(BGÓ 2026-11-12); files get -slope",
    )  # fmt: skip
    parser.add_argument(
        "--plunge", type=float, default=None, metavar="DEG",
        help="plunge below horizontal [deg]: project in 3-D (default "
        "horizontal only, Up not used)",
    )  # fmt: skip
    parser.add_argument(
        "-s", "--start", type=_when, default=None,
        help="YYYYMMDD[-HH:MM] analysis start (default: station_areas.yaml "
        "<area> invvel: start: <PAIR>, else 180 days back, rtk 45, rolling)",
    )  # fmt: skip
    parser.add_argument(
        "-e", "--end", type=_when, default=None, help="YYYYMMDD[-HH:MM] (default: now)"
    )
    parser.add_argument(
        "--onset", type=_when, default=None,
        help="set the onset of acceleration by hand (after a change of "
        "regime); the record then says so",
    )  # fmt: skip
    parser.add_argument(
        "--lag-correction", action="store_true",
        help="take the filter lag out of the failure times (off: as the "
        "paper; on real run-ups the corrected times were 3-8 d early)",
    )  # fmt: skip
    parser.add_argument(
        "--no-forecast", action="store_true",
        help="state and onset only: no failure time in the status, the JSON "
        "latest row or the figure (the Vöktun page, review 2026-12-13)",
    )  # fmt: skip
    parser.add_argument(
        "--rtk-speeds", action="store_true",
        help="daily kinds: add the hourly RTK speeds along the motion that "
        "stand 3 sigma above their own noise (6-48 h windows, last 30 d; "
        "gps_plot.invvel_rtk) to the velocity and 1/v panels",
    )  # fmt: skip
    parser.add_argument(
        "--publish", action="store_true",
        help="allow --out inside the plot tree (yang)",
    )  # fmt: skip
    parser.add_argument(
        "--frame", default=None,
        help=f"daily .pos frame (default {common.DEFAULT_PLOT_FRAME}; 8h: itrf2020)",
    )  # fmt: skip
    parser.add_argument(
        "--save", default="pdf",
        help="figure format(s), comma-separated: pdf (default), png",
    )  # fmt: skip
    parser.add_argument(
        "--out", default=DEFAULT_OUT,
        help=f"output directory (default {DEFAULT_OUT}); the plot tree is refused",
    )  # fmt: skip
    return parser


# --- directions ----------------------------------------------------------------


def area_directions(config: Any, area: str | None) -> dict[str, dict[str, Any]]:
    """``{PAIR: {motion, slope}}`` of one area, or of all (``area`` None)."""
    from gps_plot import products
    from gps_plot.direction import config_directions

    if area is None:
        return config_directions(config)
    path_dir = getattr(config, "config_path", None)
    if path_dir is None:
        raise ValueError("no deployed config: give --direction")
    table = products.area_table(
        products.load_yaml(Path(path_dir) / "station_areas.yaml")
    )
    if area not in table:
        raise ValueError(f"area {area!r} is not in station_areas.yaml")
    return dict(table[area]["directions"])


def slope_direction(
    pair: str, table: Mapping[str, Mapping[str, Any]]
) -> tuple[float, float, str]:
    """The pair's downslope azimuth and dip [deg] (directions: slope)."""
    got = table.get(pair.upper(), {}).get("slope")
    if not got or len(got) != 2:
        raise ValueError(
            f"{pair}: no directions: slope [azimuth, dip] in station_areas.yaml"
        )
    return float(got[0]) % 360.0, float(got[1]), "station_areas.yaml directions: slope"


def pair_direction(
    pair: str, table: Mapping[str, Mapping[str, Any]], azimuth: float | None
) -> tuple[float, str]:
    """The pair's motion azimuth and where it came from."""
    if azimuth is not None:
        return float(azimuth) % 360.0, "command line"
    got = table.get(pair.upper(), {}).get("motion")
    if got is None:
        raise ValueError(
            f"{pair}: no directions: motion in station_areas.yaml; give --direction"
        )
    return float(got) % 360.0, "station_areas.yaml directions: motion"


# --- adapters: our data -> (times, N/E/U mm, sigma mm) ---------------------------


def load_daily(
    pair: str,
    start: dt.datetime,
    end: dt.datetime,
    config: Any,
    *,
    frame: str | None = None,
    session: str = "24h",
) -> tuple[Any, Any, Any]:
    """The cleaned daily (or 8 h) baseline A − B.

    Returns ``(times datetime64[s], neu (N, 3) mm, sigma (N, 3) mm)``: the
    plate-referenced cleaned view (outliers, icing, snow and network days
    removed), unsigned, as ``gpsplot direction`` reads it.
    """
    from geo_dataread.gps_read import toDateTime
    from geo_dataread.pos import pos_product
    from gtimes.timefunc import TimetoYearf

    from gps_plot.sources import gps as source

    if frame is None:
        frame = common.DEFAULT_PLOT_FRAME if session == "24h" else "itrf2020"
    req = source.SeriesRequest(
        fstart=TimetoYearf(*start.timetuple()[:6]),
        fend=TimetoYearf(*end.timetuple()[:6]),
        ref="plate",
        Dir=common.config_dir(config, "pos_dir"),
        tType="POS",
        uncert=10,
        view="cleaned",
        pos_id=pos_product(frame, session),
    )
    s = source.fetch(pair, req, source.BaselineOptions(sign="raw"))
    times = np.array(list(toDateTime(s.t)), dtype="datetime64[s]")
    return times, np.asarray(s.y, dtype=float).T, np.asarray(s.sigma, dtype=float).T


def load_rtk(
    pair: str, start: dt.datetime, end: dt.datetime, config: Any
) -> tuple[Any, Any, Any]:
    """The RTK baseline A − B as hourly medians of the fixed solutions.

    Returns ``(times datetime64[s], neu (N, 3) mm, sigma (N, 3) mm)``.
    Float (Q=2) and single (Q=5) solutions are left out. No sidereal filter
    is applied: the ``rtk`` window set smooths over one day, which averages
    out what repeats daily.
    """
    from geo_dataread.rtk_read import list_baselines, rtk_dir

    from gps_plot.sources import rtk as rtk_source

    root = rtk_dir(common.config_dir(config, "rtk_dir"))
    directory, flipped = rtk_source.rtk_direction(pair, list_baselines(root))
    s = rtk_source.fetch_rtk(
        pair, start, end, root=str(root), interval="60min", drop_q=(2, 5),
        directory=directory, flipped=flipped,
    )  # fmt: skip
    times = np.asarray(s.t, dtype="datetime64[s]")
    return times, np.asarray(s.y, dtype=float).T, np.asarray(s.sigma, dtype=float).T


def load(
    pair: str,
    kind: str,
    start: dt.datetime,
    end: dt.datetime,
    config: Any,
    frame: str | None = None,
) -> tuple[Any, Any, Any]:
    """``(times, neu mm, sigma mm)`` of ``pair`` for a data kind of :data:`KINDS`."""
    if kind == "rtk":
        return load_rtk(pair, start, end, config)
    return load_daily(
        pair, start, end, config, frame=frame, session="8h" if kind == "8h" else "24h"
    )


# --- the record -------------------------------------------------------------------


def onset_age(record: Mapping[str, Any]) -> float | None:
    """Days from the onset to the newest row, or None."""
    on, now = record.get("onset_t"), record.get("t")
    if on is None or now is None:
        return None
    return float(now) - float(on)


def status_line(record: Mapping[str, Any], *, forecast: bool = True) -> str:
    """One line saying what the newest row means.

    Always names the onset and its age once there is one (review
    2026-12-13, finding 2: a stale onset gives agreeing far forecasts).
    With ``forecast`` False only the onset, its age and whether the
    velocity is still accelerating (second look, condition 1: with the
    number hidden, "forecast reached" alone would carry the alarm, and a
    pulse produces it).
    """
    state = record["state"]
    if state == "no_onset":
        return "no onset of acceleration"
    age = onset_age(record)
    on = f"onset {str(record['onset'])[:10]} ({age:.0f} d ago)"
    if not forecast:
        still = record.get("accelerating")
        return f"{on}; " + ("still accelerating" if still else "not accelerating now")
    flags = [f for f in record["flags"] if f not in ("past", "unconfirmed")]
    if state == "no_fit":
        return f"{on}; 1/v not falling: no forecast"
    if state == "far":
        return f"{on}; forecasts beyond {record['horizon']:.0f} d: none shown"
    if state in ("not_usable", "stalled", "expired"):
        return f"{on}; forecast not usable ({', '.join(flags)})"
    when = str(record["tof_mean"])[:16].replace("T", " ")
    if state == "reached":
        return f"{on}; forecast time passed ({when})"
    label = "provisional forecast" if state == "provisional" else "forecast"
    return (
        f"{on}; {label} {when} (window {str(record['window_low'])[:10]} … "
        f"{str(record['window_high'])[:10]})"
    )


#: keys of a record row that carry a failure time (left out with --no-forecast)
FORECAST_KEYS = (
    "tof_mean",
    "window_low",
    "window_high",
    "ttf_mean",
    "ttf_low",
    "ttf_high",
)


def strip_forecast(record: dict[str, Any]) -> dict[str, Any]:
    """``record`` without failure times (``--no-forecast``)."""
    out = {k: v for k, v in record.items() if k not in FORECAST_KEYS}
    if "windows" in out:
        out["windows"] = [
            {k: v for k, v in w.items() if k not in ("tof", "ttf", "tof_time")}
            for w in out["windows"]
        ]
    return out


#: alarm level names, lowest first (the Vöktun page's colours)
ALARM_LEVELS = ("grey", "green", "yellow", "orange", "red")


def alarm_level(
    record: Mapping[str, Any], edges: Mapping[str, float], *, by_hand: bool = False
) -> tuple[str, str]:
    """The 1/v light of one pair: ``(level, reason)`` (Icelandic reason).

    Leinauer et al. 2023, "Converging forecasts": alarm lines on the life
    expectancy; they come from the lead time (BGÓ 2026-12-13, provisional:
    ``yellow_days`` 14, ``orange_days`` 7, ``red_days`` 3, daily lane).

    - no onset, or the acceleration stopped (``stalled``/``expired``, not
      accelerating now): green;
    - an onset set by hand: grey (never an alarm; review 2026-12-13);
    - an automatic onset, still accelerating: yellow, also with no usable
      forecast;
    - a usable forecast (no blocking flag): red when the failure window's
      early edge is within ``red_days`` (BGÓ 2026-12-13: on the mean, red
      came on the failure day in the demo; the early edge held the truth),
      orange when it is within ``orange_days``, yellow when the mean is
      within ``yellow_days``, else yellow.
    """
    state = record.get("state")
    if state == "no_onset":
        return "green", "Engin hröðun greind"
    if by_hand:
        return "grey", "Upphaf sett handvirkt: ekki viðvörun"
    if state in ("stalled", "expired") or not record.get("accelerating"):
        return "green", "Hröðun stöðvuð"
    if not record.get("valid"):
        return "yellow", "Hröðun hafin; engin nothæf spá"
    mean, low = record.get("ttf_mean"), record.get("ttf_low")
    if low is not None and low <= edges["red_days"]:
        return "red", f"Hrunbil hefst innan {max(low, 0.0):.1f} d"
    if low is not None and low <= edges["orange_days"]:
        return "orange", f"Hrunbil hefst innan {max(low, 0.0):.1f} d"
    if mean is not None and mean <= edges["yellow_days"]:
        return "yellow", f"Spáð hrun innan {mean:.0f} d"
    return "yellow", "Hröðun hafin"


def rtk_finding(rows: Sequence[Mapping[str, Any]]) -> tuple[bool, str | None]:
    """``(rising, text)`` from the newest gated RTK speeds (the record's
    ``rtk_speeds: latest``): ``rising`` when two windows or more are shown
    and the shortest of them is faster than the longest (the speed rises
    within the last two days); ``text`` names the fastest shown speed, None
    when none is shown."""
    shown = [r for r in rows if r.get("significant") and r.get("speed") is not None]
    if not shown:
        return False, None
    shown.sort(key=lambda r: float(r["window_h"]))
    rising = len(shown) >= 2 and float(shown[0]["speed"]) > float(shown[-1]["speed"])
    top = max(shown, key=lambda r: float(r["speed"]))
    what = f"{float(top['speed']):.0f} mm/d ({float(top['window_h']):g} klst)"
    return rising, ("RTK: hraði eykst, " if rising else "RTK: ") + what


def apply_rtk(light: dict[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    """The RTK speeds into a pair's light (BGÓ 2026-12-13): their finding
    on the reason, and a rising speed lifts the light to yellow at least
    (never higher: orange and red need a forecast from the daily data)."""
    rising, text = rtk_finding(rows)
    if text is None:
        return
    light["rtk"] = text
    light["reason"] = f"{light['reason']}; {text}"
    if rising and ALARM_LEVELS.index(light["level"]) < ALARM_LEVELS.index("yellow"):
        light["level"] = "yellow"


def build_record(
    pair: str,
    kind: str,
    result: Any,
    *,
    azimuth: float,
    plunge: float | None,
    direction_source: str,
    area: str | None,
    onset_by_hand: bool,
    history: int = 60,
    start: str | None = None,
    start_source: str = "",
    forecast: bool = True,
    alarm: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The JSON document of one pair: the newest row, and the last rows short.

    ``start``/``start_source``: the analysis start and where it came from
    (station_areas.yaml, command line, or rolling). ``forecast`` False:
    no failure times anywhere in the document (``--no-forecast``).
    """
    from gps_analysis.inverse_velocity import iso_time, series_record

    latest = series_record(result)
    rows = []
    n = result.t.size
    for i in range(max(n - history, 0), n):
        row = {
            "time": iso_time(float(result.t[i])),
            "displacement": _num(result.displacement[i]),
            "ttf_mean": _num(result.ttf_mean[i]),
            "ttf_low": _num(result.ttf_low[i]),
            "ttf_high": _num(result.ttf_high[i]),
            "flags": list(result.flags(i)),
            "state": result.state(i),
        }
        rows.append(row if forecast else strip_forecast(row))
    age = onset_age(latest)
    status = status_line(latest, forecast=forecast)
    light = None
    if alarm:
        lvl, why = alarm_level(latest, alarm, by_hand=onset_by_hand)
        light = {"level": lvl, "reason": why, "edges": dict(alarm)}
    if not forecast:
        latest = strip_forecast(latest)
    return {
        "pair": pair.upper(),
        "kind": kind,
        "area": area,
        "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": "inverse velocity, Leinauer et al. 2023, "
        "doi:10.1038/s43247-023-00909-z (gps_analysis.inverse_velocity)",
        "units": {"length": "mm", "time": "days", "velocity": "mm/day"},
        "direction": {
            "azimuth": azimuth,
            "plunge": plunge,
            "source": direction_source,
        },
        "onset_by_hand": onset_by_hand,
        "analysis_start": start,
        "start_source": start_source,
        "forecast_shown": forecast,
        "samples": int(np.isfinite(result.displacement).sum()),
        "first": iso_time(float(result.t[0])) if n else None,
        "state": latest["state"],
        "onset_age_days": None if age is None else round(age, 2),
        "status": status,
        "alarm": light,
        "latest": latest,
        "history": rows,
    }


def _num(value: Any) -> float | None:
    x = float(value)
    return round(x, 4) if np.isfinite(x) else None


# --- the figure --------------------------------------------------------------------


def _dates(days: Any) -> Any:
    """Days since 1970 as ``datetime`` objects (a list, or one for a scalar)."""
    secs = np.round(np.asarray(days, dtype=float) * 86400.0).astype("int64")
    return secs.astype("datetime64[s]").tolist()


#: the RTK speed markers per window (6, 12, 24, 48 h): short = light
RTK_COLOURS = ("#fdae61", "#f46d43", "#d73027", "#a50026")


def _rtk_overlay(ax_v: Any, ax_u: Any, rtk: Any) -> float:
    """The gated RTK speeds (:class:`invvel_rtk.RtkSpeeds`) on the velocity
    and 1/v panels; returns their largest value (0 without any)."""
    when = rtk.times.to_pydatetime()
    ok = rtk.shown
    top = 0.0
    for j, w in enumerate(rtk.windows_h):
        if not ok[:, j].any():
            continue
        v = np.where(ok[:, j], rtk.speed[:, j], np.nan)
        colour = RTK_COLOURS[min(j, len(RTK_COLOURS) - 1)]
        ax_v.plot(when, v, "x", color=colour, ms=3, mew=0.8, label=f"{w:g} h")
        ax_u.plot(when, 1.0 / v, "x", color=colour, ms=3, mew=0.8)
        top = max(top, float(np.nanmax(v)))
    if top > 0:
        handles, names = ax_v.get_legend_handles_labels()
        keep = [
            (h, n) for h, n in zip(handles, names, strict=False) if n.endswith(" h")
        ]
        ax_v.add_artist(ax_v.legend(
            [h for h, _ in keep], [n for _, n in keep], loc="upper right",
            fontsize=7, title=f"RTK ≥ {rtk.k:g}σ", title_fontsize=7,
        ))  # fmt: skip
    return top


def figure(
    result: Any, record: Mapping[str, Any], *, forecast: bool = True,
    rtk: Any = None,
    now: dt.datetime | None = None,
) -> Any:  # fmt: skip
    """The diagnostic figure: displacement, velocity, 1/v + fits, time to failure.

    Drawn on an Agg canvas (never a window). Returns the ``Figure``. With
    ``forecast`` False (``--no-forecast``) the time-to-failure panel and the
    fitted 1/v lines are left out: displacement, velocity, 1/v only.
    """
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.3, 10.5 if forecast else 8.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(4 if forecast else 3, 1, sharex=True)
    ax_d, ax_v, ax_u = axes[:3]
    t = _dates(result.t)
    ws = result.windows
    colours = colormaps["viridis"](np.linspace(0.05, 0.9, len(ws.velocity)))
    labels = [f"{n * ws.step:g} d" for n in ws.velocity]
    direction = record["direction"]
    where = f"{direction['azimuth']:.0f}°"
    if direction["plunge"] is not None:
        where += f", plunge {direction['plunge']:.0f}°"
    since = str(record.get("analysis_start") or "")[:10]
    fig.suptitle(
        f"{record['pair']}  {record['kind']}  along {where}"
        + (f"  (analysis from {since})" if since else "")
        + f"\n{record['status']}",
        fontsize=11,
    )

    ax_d.plot(t, result.displacement, ".", color="0.55", ms=3, label="data")
    ax_d.plot(
        t, result.smooth, "-", color="k", lw=1.2,
        label=f"mean of {ws.smooth * ws.step:g} d",
    )  # fmt: skip
    ax_d.set_ylabel("displacement [mm]")
    ax_d.legend(loc="upper left", fontsize=8)

    for k, colour in enumerate(colours):
        ax_v.plot(t, result.velocity[:, k], "-", color=colour, lw=1, label=labels[k])
    for level in LEVELS:
        ax_v.axhline(level, color="0.6", lw=0.6, ls=":")
    noise = 3.0 * float(result.velocity_sigma[-1])
    if np.isfinite(noise):
        ax_v.axhspan(-noise, noise, color="0.9", zorder=0)
        ax_v.text(
            0.005, 0.02, f"grey: ±3σ noise of the {labels[-1]} velocity",
            transform=ax_v.transAxes, ha="left", va="bottom", fontsize=7,
            color="0.35",
        )  # fmt: skip
    finite = result.velocity[np.isfinite(result.velocity)]
    if finite.size:
        top = max(float(np.nanpercentile(finite, 99)) * 1.3, LEVELS[-1] * 1.2)
        ax_v.set_ylim(min(-noise, -1.0) if np.isfinite(noise) else -1.0, top)
    ax_v.set_ylabel("velocity [mm/day]")
    ax_v.add_artist(ax_v.legend(
        loc="upper left", fontsize=8, ncols=len(labels), title="regression over"
    ))  # fmt: skip

    positive = np.where(result.inverse > 0, result.inverse, np.nan)
    for k, colour in enumerate(colours):
        ax_u.plot(t, positive[:, k], ".", color=colour, ms=3)
    if rtk is not None:
        biggest = _rtk_overlay(ax_v, ax_u, rtk)
        low, high = ax_v.get_ylim()
        if biggest * 1.1 > high:
            ax_v.set_ylim(low, biggest * 1.1)
    newest = result.t.size - 1
    if forecast and result.onset is not None and newest >= 0:
        t_on = float(result.t[result.onset])
        for k, colour in enumerate(colours):
            a, b = result.fit_intercept[newest, k], result.fit_slope[newest, k]
            if not (np.isfinite(a) and np.isfinite(b) and b < 0):
                continue
            t_zero = t_on - a / b
            span = np.array([t_on, t_zero])
            ax_u.plot(_dates(span), a + b * (span - t_on), "-", color=colour, lw=1)
    # 1/v of the slowest level drawn, so the panel shows the monitoring range
    ax_u.set_ylim(0.0, 2.0 / LEVELS[0])
    for level in LEVELS:
        ax_u.axhline(1.0 / level, color="0.6", lw=0.6, ls=":")
    ax_u.set_ylabel("1 / velocity [day/mm]")

    for ax in axes:
        if result.onset is not None:
            ax.axvline(_dates(result.t[result.onset]), color="C2", lw=1, ls="--")
        if result.declared is not None:
            ax.axvline(_dates(result.t[result.declared]), color="C2", lw=0.6, ls=":")
    if result.t.size:
        # the axis ends at the newest data; the plot-time line adds a little
        # room (the fitted 1/v lines are cut there, not drawn on to zero)
        axes[0].set_xlim(t[0], t[-1])
    if not forecast:
        _now_line(axes, result, now, rtk)
        time_axis(axes)
        return fig
    ax_t = axes[3]
    from gps_analysis.inverse_velocity import BLOCKING_FLAGS

    usable = np.array(
        [
            not BLOCKING_FLAGS.intersection(result.flags(i))
            for i in range(result.t.size)
        ],
        dtype=bool,
    )
    ax_t.fill_between(
        t, result.ttf_low, result.ttf_high, color="0.85", label="failure window"
    )
    ttf = result.tof - result.t[:, None]
    for k, colour in enumerate(colours):
        ax_t.plot(t, ttf[:, k], ".", color=colour, ms=3)
    ax_t.plot(t, result.ttf_mean, "-", color="0.5", lw=1, label="mean (flagged)")
    ax_t.plot(
        t, np.where(usable, result.ttf_mean, np.nan), "-", color="k", lw=2,
        label="mean (usable)",
    )  # fmt: skip
    ax_t.axhline(0.0, color="C3", lw=0.8)
    light = record.get("alarm") or {}
    for key, colour in (("yellow_days", "#d4b000"), ("orange_days", "#e07000"),
                        ("red_days", "#c00000")):  # fmt: skip
        days = (light.get("edges") or {}).get(key)
        if days is not None:
            ax_t.axhline(float(days), color=colour, lw=1, ls="--")
            # just left of the plot-time line (the time stands right of it)
            at, coords = (now, "data") if now is not None else (1.0, "axes fraction")
            ax_t.annotate(
                f"{days:g} d", (at, float(days)), xycoords=(coords, "data"),
                xytext=(-4, 2), textcoords="offset points", ha="right",
                fontsize=7, color=colour,
            )  # fmt: skip
    horizon = float(result.horizon)
    ax_t.set_ylim(-0.25 * horizon, 1.1 * horizon)
    ax_t.set_ylabel("time to failure [days]")
    ax_t.legend(loc="upper left", fontsize=8)

    _now_line(axes, result, now, rtk)
    time_axis(axes)
    return fig


#: daily solutions count as current this long (aflogun's 1/v light: 36 h)
DAILY_CURRENT_FOR = dt.timedelta(hours=36)


def _now_line(axes: Any, result: Any, now: dt.datetime | None, rtk: Any) -> None:
    """The plot-time line of the RTK figures (rtk_classic.now_line) on every
    panel: green while the newest daily solution is under
    :data:`DAILY_CURRENT_FOR` old, red with its time once it is older. The
    time is written right of the line, outside the frame."""
    from gps_plot import rtk_classic

    if now is None or not result.t.size:
        return
    last = _dates(float(result.t[-1]))
    if rtk is not None and len(rtk.times):
        # the newest RTK hour is newer than any daily solution
        last = max(last, rtk.times[-1].to_pydatetime())
    rtk_classic.now_line(
        list(axes), now=now, last=last, stale="síðast", fontsize=9,
        current_for=DAILY_CURRENT_FOR,
    )  # fmt: skip


def time_axis(axes: Any) -> None:
    """The time axis of the standard ``gpsplot ts`` frames
    (``timesmatplt.tsTickLabels``): day-of-month minor ticks, month/year
    major labels under every panel, left aligned, dotted minor grid lines."""
    from datetime import timedelta

    from gps_plot.timesmatplt import tslabels

    low, high = axes[-1].get_xlim()
    period = timedelta(days=float(high - low))
    for ax in axes:
        xax = ax.get_xaxis()
        tslabels(xax, period=period, locator="minor", formater="minor")  # type: ignore[no-untyped-call]
        tslabels(xax, period=period, locator="major", formater="major")  # type: ignore[no-untyped-call]
        xax.set_tick_params(
            which="major", direction="inout", length=14, pad=10, labelbottom=True
        )
        xax.set_tick_params(which="minor", direction="in", length=4, labelbottom=True)
        for tick in xax.get_major_ticks():
            tick.label1.set_horizontalalignment("left")
        ax.grid(True, which="minor", axis="x", color="0.3", ls=":", lw=0.6)
        ax.grid(True, which="major", axis="x", color="0.75", ls="-", lw=0.8)
        ax.grid(True, which="major", axis="y", lw=0.3, color="0.85")


# --- run ---------------------------------------------------------------------------


def out_dir(value: str, config: Any, publish: bool = False) -> Path:
    """The output directory, made if missing; a path in the plot tree raises
    unless ``publish``."""
    out = Path(value).expanduser().resolve()
    fig_dir = common.config_dir(config, "fig_dir", None)
    if fig_dir and not publish:
        tree = Path(str(fig_dir)).expanduser().resolve()
        if out == tree or tree in out.parents:
            raise ValueError(f"{out} is inside the plot tree ({tree}): refused")
    if str(out).startswith("/mnt_data"):
        raise ValueError(f"{out}: never write under /mnt_data")
    out.mkdir(parents=True, exist_ok=True)
    return out


def invvel_block(config: Any, area: str | None) -> Mapping[str, Any]:
    """station_areas.yaml ``<area>: invvel:``; empty without an area/block."""
    from gps_plot import products

    if area is None:
        return {}
    path_dir = getattr(config, "config_path", None)
    if path_dir is None:
        return {}
    doc = products.load_yaml(Path(path_dir) / "station_areas.yaml")
    for section, areas in doc.items():
        if not str(section).endswith("_areas") or not isinstance(areas, Mapping):
            continue
        for key, spec in areas.items():
            if not isinstance(spec, Mapping) or area not in (spec.get("cdn"), key):
                continue
            block = spec.get("invvel")
            if isinstance(block, Mapping):
                return block
    return {}


def pinned_starts(config: Any, area: str | None) -> dict[str, dt.datetime]:
    """``{PAIR: start}`` from station_areas.yaml ``<area>: invvel: start:``.

    ``start`` is one date for every pair of the area or a ``{PAIR: date}``
    mapping. Empty without an area or the block.
    """
    block = invvel_block(config, area).get("start")
    if block is None:
        return {}
    if isinstance(block, Mapping):
        return {str(k).upper(): _as_datetime(v) for k, v in block.items()}
    return {"*": _as_datetime(block)}


ALARM_KEYS = ("yellow_days", "orange_days", "red_days")


def alarm_edges(config: Any, area: str | None) -> dict[str, float] | None:
    """station_areas.yaml ``<area>: invvel: alarm: {yellow_days, orange_days,
    red_days}`` (decreasing life expectancies); None without it."""
    block = invvel_block(config, area).get("alarm")
    if block is None:
        return None
    if not isinstance(block, Mapping) or any(k not in block for k in ALARM_KEYS):
        raise ValueError(f"invvel: alarm: needs {', '.join(ALARM_KEYS)}")
    edges = {k: float(block[k]) for k in ALARM_KEYS}
    if not edges["yellow_days"] > edges["orange_days"] > edges["red_days"] >= 0:
        raise ValueError("invvel: alarm: yellow_days > orange_days > red_days")
    return edges


def area_status(
    area: str, kind: str, docs: Sequence[Mapping[str, Any]],
    failed: Mapping[str, str], edges: Mapping[str, float],
) -> dict[str, Any]:  # fmt: skip
    """The area's 1/v light (the Vöktun page): the highest pair level."""
    pairs = []
    for doc in docs:
        light = doc.get("alarm") or {}
        latest = doc["latest"]
        pairs.append({
            "pair": doc["pair"], "level": light.get("level", "grey"),
            "reason": light.get("reason", ""), "status": doc["status"],
            "time": latest.get("time"), "onset": latest.get("onset"),
            "ttf_mean": latest.get("ttf_mean"), "ttf_low": latest.get("ttf_low"),
            "figure": f"{Path(doc['files'][0]).stem}.png",
        })  # fmt: skip
    for pair, error in failed.items():
        pairs.append({"pair": pair.upper(), "level": "grey", "reason": error})
    level = max((p["level"] for p in pairs), key=ALARM_LEVELS.index, default="grey")
    return {
        "schema": 1,
        "area": area,
        "kind": kind,
        "made": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "edges": dict(edges),
        "level": level,
        "pairs": pairs,
    }


def _as_datetime(value: Any) -> dt.datetime:
    if isinstance(value, dt.datetime):
        return value
    if isinstance(value, dt.date):
        return dt.datetime(value.year, value.month, value.day)
    return dt.datetime.fromisoformat(str(value))


def analysis_start(
    pair: str,
    args: argparse.Namespace,
    pinned: Mapping[str, dt.datetime],
    end: dt.datetime,
    back: float,
) -> tuple[dt.datetime, str]:
    """The analysis start of ``pair`` and where it came from."""
    if args.start is not None:
        return args.start, "command line"
    got = pinned.get(pair.upper(), pinned.get("*"))
    if got is not None:
        return got, "station_areas.yaml invvel: start"
    return end - dt.timedelta(days=back), f"rolling (end − {back:g} d)"


def run_pair(
    pair: str,
    args: argparse.Namespace,
    config: Any,
    table: Mapping[str, Mapping[str, Any]],
    out: Path,
    pinned: Mapping[str, dt.datetime] | None = None,
    alarm: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Forecast one pair, write its JSON and figure(s); returns the document."""
    from gps_analysis.inverse_velocity import PRESETS, forecast_series

    preset, back = KINDS[args.kind]
    windows = PRESETS[args.preset or preset]
    end = args.end or dt.datetime.now(dt.UTC).replace(tzinfo=None)
    start, start_source = analysis_start(pair, args, pinned or {}, end, back)
    plunge = args.plunge
    if getattr(args, "along", "motion") == "slope":
        azimuth, plunge, source = slope_direction(pair, table)
    else:
        azimuth, source = pair_direction(pair, table, args.direction)
    times, neu, sigma = load(pair, args.kind, start, end, config, args.frame)
    result = forecast_series(
        times, neu, azimuth,
        plunge=plunge, sigma=sigma, kind=windows,
        onset=None if args.onset is None else np.datetime64(args.onset, "s"),
        lag_correct=args.lag_correction,
    )  # fmt: skip
    forecast = not args.no_forecast
    doc = build_record(
        pair, args.kind, result,
        azimuth=azimuth, plunge=plunge, direction_source=source,
        area=args.area, onset_by_hand=args.onset is not None,
        start=start.strftime("%Y-%m-%dT%H:%M:%S"), start_source=start_source,
        forecast=forecast, alarm=alarm,
    )  # fmt: skip
    doc["preset"] = windows.name
    stem = f"{pair.upper().replace('-', '_')}-invvel-{args.kind}"
    if windows.name != preset:
        stem += f"-{windows.name}"
    if getattr(args, "along", "motion") == "slope":
        stem += "-slope"
    path = out / f"{stem}.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    rtk = None
    if getattr(args, "rtk_speeds", False) and args.kind != "rtk":
        from gps_plot import invvel_rtk

        try:
            rtk, quiet = invvel_rtk.pair_speeds(
                pair, azimuth, end, config,
                motion=(np.asarray(result.t, float),
                        np.asarray(result.displacement, float)),
            )  # fmt: skip
            day = rtk.shown[-24:]
            doc["rtk_speeds"] = {
                "windows_h": list(rtk.windows_h),
                "sigma_k": rtk.k,
                "quiet_sigma": [round(q, 2) for q in quiet],
                "latest": rtk.latest(),
                "significant_hours_24h": int(day.any(axis=1).sum()),
                "reference_hours_24h": (
                    int(rtk.shared[-24:].any(axis=1).sum())
                    if rtk.shared is not None
                    else None
                ),
            }
            if doc.get("alarm"):
                apply_rtk(doc["alarm"], doc["rtk_speeds"]["latest"])
        except (OSError, ValueError) as exc:
            doc["rtk_speeds"] = {"error": str(exc)}
            rtk = None
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    fig = figure(result, doc, forecast=forecast, rtk=rtk, now=end)
    written = [str(path)]
    for fmt in (f.strip() for f in args.save.split(",") if f.strip()):
        name = out / f"{stem}.{fmt}"
        fig.savefig(name, dpi=150)
        written.append(str(name))
    doc["files"] = written
    return doc


def run(args: argparse.Namespace, parser: argparse.ArgumentParser, config: Any) -> int:
    try:
        out = out_dir(args.out, config, publish=args.publish)
        table: Mapping[str, Mapping[str, Any]] = (
            {}
            if args.direction is not None and args.along == "motion"
            else area_directions(config, args.area)
        )
        pinned = pinned_starts(config, args.area)
        alarm = alarm_edges(config, args.area)
    except ValueError as exc:
        parser.error(str(exc))
    status = 0
    docs: list[dict[str, Any]] = []
    failed: dict[str, str] = {}
    for pair in args.Series:
        try:
            doc = run_pair(pair, args, config, table, out, pinned, alarm)
        except Exception as exc:  # one pair failing must not stop the others
            print(f"{pair}: {exc}", file=sys.stderr)
            failed[pair] = str(exc)
            status = 1
            continue
        docs.append(doc)
        latest = doc["latest"]
        speeds = ", ".join(
            f"{w['days']:g} d: {w['velocity']:.2f}"
            for w in latest["windows"]
            if w["velocity"] is not None
        )
        print(f"{doc['pair']} [{doc['kind']}/{doc['preset']}] {latest['time']}: "
              f"{doc['status']}")  # fmt: skip
        print(
            f"  velocity [mm/day] {speeds}; noise {latest['noise'] or float('nan'):.1f} mm"
        )
        for name in doc["files"]:
            print(f"  {name}")
        if doc.get("alarm"):
            print(f"  light: {doc['alarm']['level']} ({doc['alarm']['reason']})")
    if alarm and args.area and getattr(args, "along", "motion") == "motion":
        summary = area_status(args.area, args.kind, docs, failed, alarm)
        path = out / f"invvel-{args.kind}.status.json"
        path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"{args.area}: light {summary['level']}  {path}")
    return status


def main(argv: Sequence[str] | None = None) -> int:
    from gps_plot.plot_gps_timeseries import _load_config

    config = _load_config()
    parser = build_parser(config=config)
    return run(parser.parse_args(argv), parser, config)
