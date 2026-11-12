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

This is a trial on the laptop: ``<out>`` defaults to
``~/gps-data/curation/inverse-velocity/out`` and a directory inside the
plot tree (``fig_dir``) is refused. A forecast is only to be read when the
record says ``valid``; the flags say why it is not.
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

#: where the trial writes; never the plot tree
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
        help="YYYYMMDD[-HH:MM] (default: 180 days back, rtk 45)",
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
        "--no-lag-correction", action="store_true",
        help="leave the filter lag in the failure times (as the paper does)",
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


def status_line(record: Mapping[str, Any]) -> str:
    """One line saying what the newest row means."""
    flags = record["flags"]
    if "no_onset" in flags:
        return "no onset of acceleration: no forecast"
    if "no_fit" in flags:
        return f"onset {record['onset']}, but 1/v is not falling: no forecast"
    if flags:
        return f"onset {record['onset']}; forecast NOT usable ({', '.join(flags)})"
    return (
        f"onset {record['onset']}; failure forecast {record['tof_mean']} "
        f"(window {record['window_low']} … {record['window_high']})"
    )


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
) -> dict[str, Any]:
    """The JSON document of one pair: the newest row, and the last rows short."""
    from gps_analysis.inverse_velocity import iso_time, series_record

    latest = series_record(result)
    rows = []
    n = result.t.size
    for i in range(max(n - history, 0), n):
        rows.append(
            {
                "time": iso_time(float(result.t[i])),
                "displacement": _num(result.displacement[i]),
                "ttf_mean": _num(result.ttf_mean[i]),
                "ttf_low": _num(result.ttf_low[i]),
                "ttf_high": _num(result.ttf_high[i]),
                "flags": list(result.flags(i)),
            }
        )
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
        "samples": int(np.isfinite(result.displacement).sum()),
        "first": iso_time(float(result.t[0])) if n else None,
        "status": status_line(latest),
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


def figure(result: Any, record: Mapping[str, Any]) -> Any:
    """The diagnostic figure: displacement, velocity, 1/v + fits, time to failure.

    Drawn on an Agg canvas (never a window). Returns the ``Figure``.
    """
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.3, 10.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax_d, ax_v, ax_u, ax_t = fig.subplots(4, 1, sharex=True)
    t = _dates(result.t)
    ws = result.windows
    colours = colormaps["viridis"](np.linspace(0.05, 0.9, len(ws.velocity)))
    labels = [f"{n * ws.step:g} d" for n in ws.velocity]
    direction = record["direction"]
    where = f"{direction['azimuth']:.0f}°"
    if direction["plunge"] is not None:
        where += f", plunge {direction['plunge']:.0f}°"
    fig.suptitle(
        f"{record['pair']}  {record['kind']}  along {where}\n{record['status']}",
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
    finite = result.velocity[np.isfinite(result.velocity)]
    if finite.size:
        top = max(float(np.nanpercentile(finite, 99)) * 1.3, LEVELS[-1] * 1.2)
        ax_v.set_ylim(min(-noise, -1.0) if np.isfinite(noise) else -1.0, top)
    ax_v.set_ylabel("velocity [mm/day]")
    ax_v.legend(
        loc="upper left", fontsize=8, ncols=len(labels), title="regression over"
    )

    positive = np.where(result.inverse > 0, result.inverse, np.nan)
    for k, colour in enumerate(colours):
        ax_u.plot(t, positive[:, k], ".", color=colour, ms=3)
    newest = result.t.size - 1
    if result.onset is not None and newest >= 0:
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

    usable = np.array([not result.flags(i) for i in range(result.t.size)], dtype=bool)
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
    horizon = (ws.smooth + max(ws.velocity)) * ws.step * 4.0
    ax_t.set_ylim(-0.25 * horizon, horizon)
    ax_t.set_ylabel("time to failure [days]")
    ax_t.legend(loc="upper left", fontsize=8)

    for ax in (ax_d, ax_v, ax_u, ax_t):
        ax.grid(True, lw=0.3, color="0.85")
        if result.onset is not None:
            ax.axvline(_dates(result.t[result.onset]), color="C2", lw=1, ls="--")
        if result.declared is not None:
            ax.axvline(_dates(result.t[result.declared]), color="C2", lw=0.6, ls=":")
    if result.t.size:
        # room to the right for the fitted lines to reach zero
        ax_t.set_xlim(t[0], _dates(result.t[-1] + 0.15 * (result.t[-1] - result.t[0])))
    fig.autofmt_xdate()
    return fig


# --- run ---------------------------------------------------------------------------


def out_dir(value: str, config: Any) -> Path:
    """The output directory, made if missing; a path in the plot tree raises."""
    out = Path(value).expanduser().resolve()
    fig_dir = common.config_dir(config, "fig_dir", None)
    if fig_dir:
        tree = Path(str(fig_dir)).expanduser().resolve()
        if out == tree or tree in out.parents:
            raise ValueError(f"{out} is inside the plot tree ({tree}): refused")
    if str(out).startswith("/mnt_data"):
        raise ValueError(f"{out}: never write under /mnt_data")
    out.mkdir(parents=True, exist_ok=True)
    return out


def run_pair(
    pair: str,
    args: argparse.Namespace,
    config: Any,
    table: Mapping[str, Mapping[str, Any]],
    out: Path,
) -> dict[str, Any]:
    """Forecast one pair, write its JSON and figure(s); returns the document."""
    from gps_analysis.inverse_velocity import PRESETS, forecast_series

    preset, back = KINDS[args.kind]
    windows = PRESETS[args.preset or preset]
    end = args.end or dt.datetime.now(dt.UTC).replace(tzinfo=None)
    start = args.start or end - dt.timedelta(days=back)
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
        lag_correct=not args.no_lag_correction,
    )  # fmt: skip
    doc = build_record(
        pair, args.kind, result,
        azimuth=azimuth, plunge=plunge, direction_source=source,
        area=args.area, onset_by_hand=args.onset is not None,
    )  # fmt: skip
    doc["preset"] = windows.name
    stem = f"{pair.upper().replace('-', '_')}-invvel-{args.kind}"
    if windows.name != preset:
        stem += f"-{windows.name}"
    if getattr(args, "along", "motion") == "slope":
        stem += "-slope"
    path = out / f"{stem}.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    fig = figure(result, doc)
    written = [str(path)]
    for fmt in (f.strip() for f in args.save.split(",") if f.strip()):
        name = out / f"{stem}.{fmt}"
        fig.savefig(name, dpi=150)
        written.append(str(name))
    doc["files"] = written
    return doc


def run(args: argparse.Namespace, parser: argparse.ArgumentParser, config: Any) -> int:
    try:
        out = out_dir(args.out, config)
        table: Mapping[str, Mapping[str, Any]] = (
            {}
            if args.direction is not None and args.along == "motion"
            else area_directions(config, args.area)
        )
    except ValueError as exc:
        parser.error(str(exc))
    status = 0
    for pair in args.Series:
        try:
            doc = run_pair(pair, args, config, table, out)
        except Exception as exc:  # one pair failing must not stop the others
            print(f"{pair}: {exc}", file=sys.stderr)
            status = 1
            continue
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
    return status


def main(argv: Sequence[str] | None = None) -> int:
    from gps_plot.plot_gps_timeseries import _load_config

    config = _load_config()
    parser = build_parser(config=config)
    return run(parser.parse_args(argv), parser, config)
