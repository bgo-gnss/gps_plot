"""Quality of an area's RTK network: now (state) and the next days (forecast).

``gpsplot quality`` writes one status file (``schema: 1``, ``kind:
"quality"``) for the Vöktun page (aflogun): a quality strip there and its
own sub-page. Draft, BGÓ 2026-12-14. It tells the watch when a measurement
is uncertain and should be checked against another pair. **It never lowers
a light** (rain is also what can set a slope moving).

The calibration behind every threshold is in ``docs/quality.md``. In brief:

* **Fix share** decides the hourly error only on the long pairs to the
  reference. On SVIN-SKFC/SVIE-SKFC under 0.5 fixed, 79–96 % of hours had a
  triangle closure over 10 mm. Over 0.7 fixed, 3 % or fewer did. On the
  short SVIN-SVIE a low fix share was harmless (1 % bad), so a pair's class
  (``long``/``short``) chooses its rules.
* **Space weather** (Kp/Hp30) drives the long pairs' fix share (ionosphere).
  It leaves the short pair alone. With 2018–2025 SVIN-SKFC, the bad-hour
  share was 32 % at Kp < 2 and 58 % at Kp ≥ 4; in the autumn 2026 closure it
  was 25 % and 89–100 %. The NOAA 3-day Kp forecast is therefore the
  forecast.
* **Weather** did not explain RTK quality (an autumn-2026 hint did not hold
  in 2018–2025). It is context only: temperature, rain and the forecast.

The parts read from databases (receiver health in ``gps_health``, weather
in ``weather``) are optional. Each part's failure is written into the file
(``"error"``), and the rest is still made.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import sys
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

SCHEMA = 1
KIND = "quality"

# Levels (retuned 2026-12-14 on an hourly replay of 2 Nov – 14 Dec, docs/
# quality.md "How often"): yellow at the edge where hours turn bad, red at
# about twice that, so that yellow is not the normal state of a long pair.
#: fix-share levels of a long pair (fraction fixed in the hour): red below
#: the first, yellow below the second (closure table: < 0.5 → 79–96 % bad)
FIX_LONG = (0.3, 0.5)
#: triangle closure [mm] (horizontal, Up): yellow over the first, red over
#: the second (autumn 2026: median 5 mm; "bad" = 10 mm horizontal / 20 mm Up)
CLOSURE_H = (10.0, 20.0)
CLOSURE_U = (20.0, 40.0)
#: the reference's common motion [mm], off its own 72 h median (90th
#: percentile ~41 mm horizontal: the long pairs' float noise)
COMMON_H = (30.0, 60.0)
COMMON_U = (60.0, 120.0)
#: Kp/Hp30: yellow from the first, red from the second (the archive steps
#: up at Kp 4; 2025–26 had max Kp ≥ 3 on 64 % of days, ≥ 4 on 36 %)
KP_LEVELS = (4.0, 5.0)
#: the oldest differential correction in an hour [s]: yellow, red (the
#: short pair's 95th percentile is ~780 s: the base stream dropping)
AGE_MAX = (600.0, 1800.0)
#: the share of an hour's epochs received (1 Hz): yellow, red below
EPOCHS = (0.9, 0.5)
#: the share of a long pair's hours that were unreliable, by Kp: the 2018–
#: 2025 SVIN-SKFC archive (lower) and the autumn-2026 closure (upper)
UNRELIABLE_BY_KP: tuple[tuple[float, float, float], ...] = (
    # (Kp from, archive, autumn 2026)
    (0.0, 0.32, 0.25),
    (2.0, 0.39, 0.51),
    (3.0, 0.53, 0.72),
    (4.0, 0.58, 0.89),
)
LEVELS = ("grey", "green", "yellow", "red")

NOAA_KP = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json"
GFZ_JSON = (
    "https://kp.gfz.de/app/json/?start={start}&end={end}&index={index}&status=all"
)


def worst(levels: Sequence[str]) -> str:
    """The worst of ``levels`` (grey only when all are grey)."""
    known = [lv for lv in levels if lv != "grey"]
    return max(known, key=LEVELS.index) if known else "grey"


def above(value: float | None, edges: tuple[float, float]) -> str:
    """green / yellow over ``edges[0]`` / red over ``edges[1]``; grey = no value."""
    if value is None or not math.isfinite(value):
        return "grey"
    return "red" if value > edges[1] else "yellow" if value > edges[0] else "green"


def below(value: float | None, edges: tuple[float, float]) -> str:
    """red under ``edges[0]`` / yellow under ``edges[1]`` / green."""
    if value is None or not math.isfinite(value):
        return "grey"
    return "red" if value < edges[0] else "yellow" if value < edges[1] else "green"


def kp_level(kp: float | None) -> str:
    if kp is None or not math.isfinite(kp):
        return "grey"
    return "red" if kp >= KP_LEVELS[1] else "yellow" if kp >= KP_LEVELS[0] else "green"


def unreliable_share(kp: float) -> tuple[float, float]:
    """(archive, autumn 2026) share of a long pair's hours unreliable at ``kp``."""
    row = UNRELIABLE_BY_KP[0]
    for r in UNRELIABLE_BY_KP:
        if kp >= r[0]:
            row = r
    return row[1], row[2]


# --------------------------------------------------------------------- RTK


def hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Hourly quality of one pair's 1 Hz solutions (an ``rtk_read.read_file``
    frame): N/E/U medians of fix+float [m], fixed and single shares, epochs,
    median satellites, the oldest correction age [s] and the median ratio."""
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index)
    hour = df.index.floor("h")
    ok = df[df.q <= 2]
    out = ok.groupby(ok.index.floor("h"))[["n", "e", "u"]].median()
    g = df.groupby(hour)
    out = out.reindex(g.size().index)
    out["epochs"] = g.size()
    out["fix"] = g["q"].apply(lambda q: float((q == 1).mean()))
    out["single"] = g["q"].apply(lambda q: float((q == 5).mean()))
    out["ns"] = g["ns"].median()
    out["age_max"] = g["age"].max()
    out["ratio"] = g["ratio"].median()
    return out


def read_hours(
    pair: str, start: dt.datetime, end: dt.datetime, cache: Path | None
) -> pd.DataFrame:
    """Hourly quality of ``pair`` over ``[start, end)``, UTC. Complete past
    days come from ``cache`` (one parquet per day) when there; today is read
    afresh."""
    from geo_dataread.rtk_read import find_day_file, read_file, rtk_archive_dir, rtk_dir

    roots = [rtk_dir(), rtk_archive_dir()]
    today = dt.datetime.now(dt.UTC).date()
    parts = []
    day = start.date()
    while day <= (end - dt.timedelta(seconds=1)).date():
        cached = cache / pair / f"{day:%Y%m%d}.parquet" if cache else None
        if cached is not None and cached.is_file():
            h = pd.read_parquet(cached)
        else:
            df = read_file(find_day_file(roots, pair, day))
            if not df.empty:
                df.index = pd.DatetimeIndex(df.index)
                lo = pd.Timestamp(day)
                df = df[(df.index >= lo) & (df.index < lo + pd.Timedelta(days=1))]
            h = hourly(df)
            if cached is not None and day < today and not h.empty:
                cached.parent.mkdir(parents=True, exist_ok=True)
                h.to_parquet(cached)
        if not h.empty:
            parts.append(h)
        day += dt.timedelta(days=1)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts)
    return out[(out.index >= pd.Timestamp(start)) & (out.index < pd.Timestamp(end))]


def closure(a: pd.DataFrame, b: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """Triangle closure ``a − b − c`` [mm] (e.g. SVIN-SKFC − SVIE-SKFC −
    SVIN-SVIE): zero for any real motion, so all of it is error. The median
    is removed (the pairs' base coordinates need not agree). Columns n, e,
    u, h."""
    idx = a.index.intersection(b.index).intersection(c.index)
    if not len(idx):
        return pd.DataFrame(columns=["n", "e", "u", "h"])
    cols = ["n", "e", "u"]
    d = (a.loc[idx, cols] - b.loc[idx, cols] - c.loc[idx, cols]) * 1000.0
    d = d - d.median()
    d["h"] = np.hypot(d["n"], d["e"])
    return d


def common_motion(
    pairs: Sequence[pd.DataFrame],
    hours: float = 72,
    least: int = 2,
    min_fix: float = FIX_LONG[0],
) -> pd.DataFrame:
    """The reference's apparent motion: per hour the MEDIAN of the pairs'
    offsets [mm] from their own trailing ``hours`` median, over the pairs
    at least ``min_fix`` fixed that hour, on the hours at least ``least``
    such pairs have. One pair in float must not pass for the reference
    moving (it is flagged on its own row), and a pair new to the network
    must not blank the others' history. A shift at the reference moves every
    pair alike and mostly cancels in the closure, so it needs its own
    series. Columns n, e, u, h."""
    res = []
    for p in pairs:
        x = p[["n", "e", "u"]] * 1000.0
        r = x - x.rolling(f"{hours:g}h", min_periods=12).median()
        if "fix" in p:
            r = r[p["fix"] >= min_fix]
        res.append(r)
    if not res:
        return pd.DataFrame(columns=["n", "e", "u", "h"])
    stacked = pd.concat(res, keys=range(len(res)))
    g = stacked.groupby(level=1)
    m = g.median()[g.count()["n"] >= min(least, len(res))]
    m["h"] = np.hypot(m["n"], m["e"])
    return m


# ------------------------------------------------------------ space weather


def _get_json(url: str, timeout: float = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "gps_plot-quality"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 — fixed https URLs
        return json.loads(r.read().decode())


def parse_noaa_kp(doc: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """NOAA's ``noaa-planetary-k-index-forecast.json`` (a list of objects,
    3-hourly): columns kp and kind (observed / estimated / predicted)."""
    rows = [
        (pd.Timestamp(r["time_tag"]), float(r["kp"]), str(r.get("observed", "")))
        for r in doc
        if r.get("kp") is not None
    ]
    df = pd.DataFrame(rows, columns=["time", "kp", "kind"]).set_index("time")
    return df[~df.index.duplicated(keep="last")].sort_index()


def parse_gfz(doc: Mapping[str, Any], index: str = "Hp30") -> pd.Series:
    """GFZ ``kp.gfz.de/app/json`` → the index by its start time (UTC, naive)."""
    t = pd.to_datetime(doc["datetime"]).tz_localize(None)
    return pd.Series(doc[index], index=t, dtype=float, name=index)


def space_weather(now: dt.datetime, days: float) -> dict[str, Any]:
    """Hp30 of the last ``days`` (GFZ) and NOAA's Kp, observed and forecast."""
    out: dict[str, Any] = {}
    try:
        start = (now - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        end = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        hp = parse_gfz(_get_json(GFZ_JSON.format(start=start, end=end, index="Hp30")))
        out["hp30"] = hp
    except Exception as exc:  # the rest of the file still goes out
        out["hp30_error"] = f"{type(exc).__name__}: {exc}"
    try:
        out["kp"] = parse_noaa_kp(_get_json(NOAA_KP))
    except Exception as exc:
        out["kp_error"] = f"{type(exc).__name__}: {exc}"
    return out


# ------------------------------------------------------------- databases


def _query(host: str, db: str, sql: str, params: Sequence[Any]) -> pd.DataFrame:
    """A read-only query (``~/.pgpass`` authenticates; nothing inline)."""
    import psycopg2  # type: ignore[import-untyped]  # optional: only these parts

    with psycopg2.connect(host=host, dbname=db, connect_timeout=10) as con:
        con.set_session(readonly=True)
        with con.cursor() as cur:
            cur.execute("SET statement_timeout = '120s'")
            cur.execute(sql, params)
            cols = [c.name for c in cur.description or ()]
            return pd.DataFrame(cur.fetchall(), columns=cols)


HEALTH_SQL = {
    "voltage": (
        "SELECT date_trunc('hour', ts AT TIME ZONE 'UTC') AS time, min(voltage) AS v "
        "FROM block_power_status WHERE sid = %s AND ts >= %s GROUP BY 1 ORDER BY 1"
    ),
    "sats": (
        "SELECT date_trunc('hour', ts AT TIME ZONE 'UTC') AS time, avg(total) AS v "
        "FROM block_satellite_tracking WHERE sid = %s AND ts >= %s GROUP BY 1 ORDER BY 1"
    ),
    "temperature": (
        "SELECT date_trunc('hour', ts AT TIME ZONE 'UTC') AS time, avg(temperature) AS v "
        "FROM block_receiver_status WHERE sid = %s AND ts >= %s GROUP BY 1 ORDER BY 1"
    ),
}


def receiver_health(
    host: str, stations: Sequence[str], since: dt.datetime
) -> dict[str, pd.DataFrame]:
    """Hourly minimum voltage, mean tracked satellites and receiver
    temperature per station from ``gps_health`` (one short window per
    station: the (sid, ts) index keeps it cheap)."""
    out: dict[str, pd.DataFrame] = {}
    for sid in stations:
        cols = {}
        for name, sql in HEALTH_SQL.items():
            q = _query(host, "gps_health", sql, (sid, since))
            if not q.empty:
                cols[name] = q.set_index("time")["v"].astype(float)
        out[sid] = pd.DataFrame(cols)
    return out


def weather_obs(host: str, station: int, since: dt.datetime) -> pd.DataFrame:
    """Hourly observations (t, r, f, fg) of an IMO weather station."""
    q = _query(
        host,
        "weather",
        "SELECT time, t, r, f, fg FROM obs.aws_hour WHERE station = %s AND time >= %s "
        "ORDER BY time",
        (station, since),
    )
    return q.set_index("time").astype(float) if not q.empty else q


def weather_forecast(host: str, station: int, model: int) -> pd.DataFrame:
    """The newest run of ``model`` (saga.fcs; ``ftime`` = run, ``otime`` =
    valid time) for ``station``: hourly t [°C] and r [mm]."""
    q = _query(
        host,
        "weather",
        "SELECT f.otime AS time, p.dbname AS par, f.fval FROM saga.fcs f "
        "JOIN saga.par p ON p.id = f.par WHERE f.stnr = %s AND f.model = %s "
        "AND p.dbname IN ('t', 'r') AND f.ftime = (SELECT max(ftime) FROM saga.fcs "
        "WHERE stnr = %s AND model = %s AND ftime > now() - interval '2 days') "
        "ORDER BY 1",
        (station, model, station, model),
    )
    if q.empty:
        return q
    return q.pivot_table(index="time", columns="par", values="fval")


# ---------------------------------------------------------- daily solutions

#: the antenna's daily evidence (GAMIT autcln): the network-normalised
#: azimuth mean over the station's own low level, shown on the page; the
#: icing rule starts an episode above 2.0 and stays above 1.5
#: (geo_dataread.autcln_stats.IcingParams)
AZ_RATIO = (1.5, 2.0)
#: a station's newest daily statistics older than this many days: yellow
DAILY_STALE_DAYS = 3


def _epoch_dates(epochs: Sequence[float]) -> set[dt.date]:
    """Noon fractional-year epochs → their calendar days."""
    out = set()
    for e in epochs:
        year = int(e)
        n = 366 if pd.Timestamp(year=year, month=1, day=1).is_leap_year else 365
        out.add(dt.date(year, 1, 1) + dt.timedelta(days=int((e - year) * n)))
    return out


def daily_antenna(
    stations: Sequence[str], pos_dir: str | Path, days: int = 30
) -> dict[str, dict[str, Any]]:
    """Per station: the last ``days`` of GAMIT's autcln statistics (rms,
    num, the az ratio) and the days the icing and snow-burial rules flag
    (geo_dataread; the same days the plots mark). A station without a
    harvest is left out."""
    from geo_dataread import autcln_stats as ac
    from geo_dataread.gps_views import resolve_icing_epochs, resolve_snow_epochs

    network = ac.read_network_median(pos_dir)
    out: dict[str, dict[str, Any]] = {}
    for sta in stations:
        try:
            stats = ac.read_autcln_stats(sta, pos_dir)
        except FileNotFoundError:
            continue
        az = stats["az_absmean"].astype(float)
        if network is not None:
            az = az / network.reindex(az.index)
        p = ac.IcingParams()
        base = az.rolling(p.window_days, center=True, min_periods=p.min_days).quantile(
            p.quantile
        )
        ratio = az / base.fillna(az.quantile(p.quantile))
        icing, _ = resolve_icing_epochs(sta, pos_dir)
        snow, _ = resolve_snow_epochs(sta, pos_dir)
        tail = stats.index[-days:] if len(stats) else stats.index
        out[sta] = {
            "stats": stats.loc[tail],
            "ratio": ratio.loc[tail],
            "icing": _epoch_dates(icing),
            "snow": _epoch_dates(snow),
        }
    return out


# ------------------------------------------------------------- the status


@dataclasses.dataclass(frozen=True)
class Setup:
    """What one area's quality file covers."""

    area: str
    long_pairs: tuple[str, ...]
    short_pairs: tuple[str, ...] = ()
    #: (a, b, c) with a − b − c = 0, e.g. (SVIN-SKFC, SVIE-SKFC, SVIN-SVIE)
    triangles: tuple[tuple[str, str, str], ...] = ()
    #: the reference station whose apparent motion the long pairs share
    reference: str | None = None
    stations: tuple[str, ...] = ()
    weather_station: int | None = None
    weather_name: str = ""
    forecast_model: int = 9
    health_host: str = "pgdev.vedur.is"
    weather_host: str = "pgread.vedur.is"
    #: per-station [red, yellow] minimum voltage; a station without one is
    #: shown uncalibrated (grey)
    voltage_floor: Mapping[str, tuple[float, float]] = dataclasses.field(
        default_factory=dict
    )


def _f(x: Any, nd: int = 2) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _iso(t: Any) -> str:
    return str(pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ"))


def _series(s: pd.Series, hours: pd.DatetimeIndex, nd: int = 2) -> list[float | None]:
    return [_f(v, nd) for v in s.reindex(hours).to_numpy()]


def pair_state(
    name: str, h: pd.DataFrame, cls: str, now_hour: pd.Timestamp
) -> dict[str, Any]:
    """One pair's state in the last complete hour, with its 24 h fix share."""
    last = h.loc[h.index < now_hour].tail(1)
    day = h.loc[(h.index >= now_hour - pd.Timedelta(hours=24)) & (h.index < now_hour)]
    if last.empty:
        return {"pair": name, "class": cls, "level": "red", "note": "engin gögn"}
    r = last.iloc[0]
    hour = last.index[0]
    fix = _f(r["fix"])
    epochs = _f(r["epochs"] / 3600.0)
    age = _f(r["age_max"], 0)
    parts = {
        "epochs": below(epochs, (EPOCHS[1], EPOCHS[0])),
        "age": above(age, AGE_MAX),
    }
    if cls == "long":
        parts["fix"] = below(fix, FIX_LONG)
    stale = hour < now_hour - pd.Timedelta(hours=1)
    return {
        "pair": name,
        "class": cls,
        "time": _iso(hour),
        "fix": fix,
        "fix_24h": _f(day["fix"].mean()) if not day.empty else None,
        "epochs": epochs,
        "age_max_s": age,
        "ns": _f(r["ns"], 0),
        "levels": parts,
        "level": "red" if stale else worst(list(parts.values())),
        "note": "gögn vantar síðustu klst" if stale else None,
    }


def _daily_state(
    daily: Mapping[str, Mapping[str, Any]], now_hour: pd.Timestamp
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The daily solutions' antenna state per station + their series."""
    rows: list[dict[str, Any]] = []
    dates: set[pd.Timestamp] = set()
    for d in daily.values():
        dates |= set(d["stats"].index)
    axis = sorted(dates)
    ser: dict[str, Any] = {"dates": [f"{t:%Y-%m-%d}" for t in axis],
                           "az_ratio": {}, "rms": {}, "icing": {}, "snow": {}}  # fmt: skip
    for sta, d in daily.items():
        stats, ratio = d["stats"], d["ratio"]
        if stats.empty:
            rows.append({"station": sta, "level": "grey", "note": "engar daglausnir"})
            continue
        last = stats.index[-1]
        day = last.date()
        age = (now_hour.normalize() - last).days
        icing, snow = day in d["icing"], day in d["snow"]
        r = _f(ratio.iloc[-1])
        # the ratio is shown, not levelled: alone it is over 1.5 on 13-17 %
        # of SVIN/SVIE days; the validated icing rule decides (with its
        # hysteresis and gap bridging), snow burial is the worse case
        parts = {"day": "green"}
        if icing:
            parts["icing"] = "yellow"
        if snow:
            parts["snow"] = "red"
        if age > DAILY_STALE_DAYS:
            parts["age"] = "yellow"
        note = ", ".join(
            w for w, on in (("snjór á loftneti", snow), ("ísing grunuð", icing),
                            (f"{age} daga gömul", age > DAILY_STALE_DAYS)) if on
        )  # fmt: skip
        rows.append({
            "station": sta, "date": f"{day:%Y-%m-%d}", "age_days": int(age),
            "rms_mm": _f(stats["rms"].iloc[-1], 1), "num": int(stats["num"].iloc[-1]),
            "az_ratio": r, "icing": icing, "snow": snow,
            "icing_days_30": sum(t.date() in d["icing"] for t in stats.index),
            "snow_days_30": sum(t.date() in d["snow"] for t in stats.index),
            "levels": parts, "level": worst(list(parts.values())), "note": note or None,
        })  # fmt: skip
        idx = pd.DatetimeIndex(axis)
        ser["az_ratio"][sta] = [_f(v) for v in ratio.reindex(idx).to_numpy()]
        ser["rms"][sta] = [_f(v, 1) for v in stats["rms"].reindex(idx).to_numpy()]
        ser["icing"][sta] = [t.date() in d["icing"] for t in idx]
        ser["snow"][sta] = [t.date() in d["snow"] for t in idx]
    return rows, ser


def build(
    setup: Setup,
    hours_by_pair: Mapping[str, pd.DataFrame],
    space: Mapping[str, Any],
    health: Mapping[str, pd.DataFrame] | None,
    obs: pd.DataFrame | None,
    fcs: pd.DataFrame | None,
    now: dt.datetime,
    errors: Mapping[str, str],
    days: float = 7.0,
    antenna: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The status document (pure: the readers have already run)."""
    now_hour = pd.Timestamp(now).tz_localize(None).floor("h")
    span = pd.date_range(now_hour - pd.Timedelta(days=days), now_hour, freq="h",
                         inclusive="left")  # fmt: skip
    state: dict[str, Any] = {"time": _iso(now_hour)}
    series: dict[str, Any] = {"hours": [_iso(t) for t in span], "fix": {}}

    pairs = []
    for name in (*setup.long_pairs, *setup.short_pairs):
        cls = "long" if name in setup.long_pairs else "short"
        h = hours_by_pair.get(name, pd.DataFrame())
        pairs.append(pair_state(name, h, cls, now_hour))
        if not h.empty:
            series["fix"][name] = _series(h["fix"], span)
    state["pairs"] = pairs

    tri = []
    for a, b, c in setup.triangles:
        frames = [hours_by_pair.get(p, pd.DataFrame()) for p in (a, b, c)]
        if any(f.empty for f in frames):
            continue
        cl = closure(*frames)
        last = cl.loc[cl.index < now_hour].tail(1)
        if last.empty:
            continue
        r = last.iloc[0]
        tri.append({
            "pairs": [a, b, c],
            "time": _iso(last.index[0]),
            "h_mm": _f(r["h"], 1),
            "u_mm": _f(abs(r["u"]), 1),
            "level": worst([above(r["h"], CLOSURE_H), above(abs(r["u"]), CLOSURE_U)]),
        })  # fmt: skip
        series.setdefault("closure_h", {})["-".join((a, b, c))] = _series(
            cl["h"], span, 1
        )
    state["triangles"] = tri

    if setup.reference and setup.long_pairs:
        frames = [hours_by_pair[p] for p in setup.long_pairs
                  if not hours_by_pair.get(p, pd.DataFrame()).empty]  # fmt: skip
        cm = common_motion(frames) if frames else pd.DataFrame()
        last = cm.loc[cm.index < now_hour].tail(1) if not cm.empty else cm
        if not last.empty:
            r = last.iloc[0]
            state["reference"] = {
                "station": setup.reference,
                "pairs": list(setup.long_pairs),
                "time": _iso(last.index[0]),
                "h_mm": _f(r["h"], 1),
                "u_mm": _f(abs(r["u"]), 1),
                "level": worst([above(r["h"], COMMON_H), above(abs(r["u"]), COMMON_U)]),
            }
            series["common_h"] = _series(cm["h"], span, 1)

    sw: dict[str, Any] = {}
    hp = space.get("hp30")
    if isinstance(hp, pd.Series) and not hp.dropna().empty:
        hp = hp.dropna()
        sw["hp30"] = _f(hp.iloc[-1])
        sw["hp30_time"] = _iso(hp.index[-1])
        sw["hp30_max_24h"] = _f(hp[hp.index >= now_hour - pd.Timedelta(hours=24)].max())
        series["hp30"] = _series(hp.resample("h").max(), span)
    kp = space.get("kp")
    forecast: dict[str, Any] = {}
    if isinstance(kp, pd.DataFrame) and not kp.empty:
        seen = kp[kp["kind"] == "observed"]
        if not seen.empty:
            sw["kp"] = _f(seen["kp"].iloc[-1])
            sw["kp_time"] = _iso(seen.index[-1])
        ahead = kp[kp.index >= now_hour - pd.Timedelta(hours=3)]
        rows = []
        for t, r in ahead.iterrows():
            lo, hi = unreliable_share(float(r["kp"]))
            rows.append({"time": _iso(t), "kp": _f(r["kp"]), "kind": r["kind"],
                         "unreliable": [lo, hi], "level": kp_level(float(r["kp"]))})  # fmt: skip
        forecast["kp"] = rows
        for hours in (24, 72):
            win = ahead[ahead.index < now_hour + pd.Timedelta(hours=hours)]
            if not win.empty:
                mx = float(win["kp"].max())
                forecast[f"kp_max_{hours}h"] = _f(mx)
                forecast[f"level_{hours}h"] = kp_level(mx)
                forecast[f"unreliable_{hours}h"] = list(unreliable_share(mx))
    now_kp = sw.get("hp30", sw.get("kp"))
    sw["level"] = kp_level(now_kp)
    sw["applies_to"] = list(setup.long_pairs)
    state["space"] = sw

    if health is not None:
        st = []
        for sid in setup.stations:
            d = health.get(sid, pd.DataFrame())
            last = d.loc[d.index < now_hour].tail(1) if not d.empty else d
            row: dict[str, Any] = {"station": sid}
            if not last.empty:
                r = last.iloc[0]
                row |= {"time": _iso(last.index[0]),
                        "voltage_min": _f(r.get("voltage")),
                        "sats": _f(r.get("sats"), 1),
                        "temperature": _f(r.get("temperature"), 1)}  # fmt: skip
            floor = setup.voltage_floor.get(sid)
            row["voltage_level"] = (
                below(row.get("voltage_min"), floor) if floor else "grey"
            )
            row["calibrated"] = floor is not None
            if not d.empty and "voltage" in d:
                v = d["voltage"].dropna()
                # the minima of the last 4 COMPLETE days (a partial day's
                # minimum misses the night; a battery swap must not read
                # as a trend)
                today = now_hour.normalize()
                v = v[(v.index >= today - pd.Timedelta(days=4)) & (v.index < today)]
                daily = v.resample("D").agg(["min", "count"])
                daily = daily.loc[daily["count"] >= 20, "min"]
                if len(daily) >= 3:
                    x = (daily.index - daily.index[0]).days.to_numpy(float)
                    row["voltage_trend_v_per_day"] = _f(
                        np.polyfit(x, daily.to_numpy(), 1)[0], 3
                    )
                series.setdefault("voltage", {})[sid] = _series(d["voltage"], span)
            st.append(row)
        state["stations"] = st

    if obs is not None and not obs.empty and setup.weather_station is not None:
        last = obs.loc[obs.index < now_hour + pd.Timedelta(hours=1)].tail(1)
        day = obs.loc[obs.index > now_hour - pd.Timedelta(hours=24)]
        r = last.iloc[0]
        state["weather"] = {
            "station": setup.weather_station,
            "name": setup.weather_name,
            "time": _iso(last.index[0]),
            "t": _f(r.get("t"), 1),
            "r_1h": _f(r.get("r"), 1),
            "r_24h": _f(day["r"].sum(), 1) if "r" in day else None,
            "f": _f(r.get("f"), 1),
            "fg": _f(r.get("fg"), 1),
        }
        series["weather_t"] = _series(obs["t"], span, 1)
        series["weather_r"] = _series(obs["r"], span, 1)
    if fcs is not None and not fcs.empty:
        ahead = fcs[fcs.index >= now_hour]
        forecast["weather"] = {
            "station": setup.weather_station,
            "model": setup.forecast_model,
            "hours": [_iso(t) for t in ahead.index],
            "t": [_f(v, 1) for v in ahead.get("t", pd.Series(dtype=float)).to_numpy()],
            "r": [_f(v, 1) for v in ahead.get("r", pd.Series(dtype=float)).to_numpy()],
        }
        for hours in (24, 48):
            win = ahead[ahead.index < now_hour + pd.Timedelta(hours=hours)]
            if "r" in win and not win.empty:
                forecast["weather"][f"r_{hours}h"] = _f(win["r"].sum(), 1)
        if "t" in ahead and not ahead.empty:
            near0 = ahead[(ahead["t"].between(-2, 2)) & (ahead.get("r", 0) > 0.2)]
            forecast["weather"]["wet_near_zero_hours"] = int(len(near0))

    # two headlines: the short local pairs (what the RTK light reads) and
    # the long pairs to the reference (polar arrows, 1/v, the frame)
    state["level_short"] = worst([p["level"] for p in pairs if p["class"] == "short"])
    long_ = [p["level"] for p in pairs if p["class"] == "long"]
    long_ += [t["level"] for t in tri]
    if "reference" in state:
        long_.append(state["reference"]["level"])
    long_.append(sw["level"])
    state["level_long"] = worst(long_)
    state["level"] = worst([state["level_short"], state["level_long"]])
    if antenna:
        state["daily"], series["daily"] = _daily_state(antenna, now_hour)
        state["level_daily"] = worst([d["level"] for d in state["daily"]])
    forecast["level"] = forecast.get("level_24h", "grey")
    return {
        "schema": SCHEMA,
        "kind": KIND,
        "area": setup.area,
        "made": _iso(dt.datetime.now(dt.UTC).replace(tzinfo=None)),
        "state": state,
        "forecast": forecast,
        "series": series,
        "errors": dict(errors),
        "thresholds": {
            "fix_long": FIX_LONG,
            "closure_h_mm": CLOSURE_H,
            "closure_u_mm": CLOSURE_U,
            "common_h_mm": COMMON_H,
            "common_u_mm": COMMON_U,
            "kp": KP_LEVELS,
            "age_max_s": AGE_MAX,
            "epochs": EPOCHS,
            "az_ratio": AZ_RATIO,
        },  # fmt: skip
        "doc": "gps_plot docs/quality.md",
    }


# ------------------------------------------------------------------- CLI


def build_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.description = (
        "Quality of an area's RTK network, now and forecast, as one status "
        "file for the Vöktun page (draft). It never changes a light."
    )
    parser.add_argument(
        "--area", required=True, help="the area key, e.g. svinafellsheidi"
    )
    parser.add_argument(
        "--long", required=True, help="long pairs to the reference, comma-separated"
    )
    parser.add_argument(
        "--short", default="", help="short local pairs, comma-separated"
    )
    parser.add_argument("--triangle", action="append", default=[],
                        help="A,B,C with A − B − C = 0 (repeatable)")  # fmt: skip
    parser.add_argument("--reference", help="the reference station of the long pairs")
    parser.add_argument("--stations", default="",
                        help="receivers for gps_health and the daily solutions "
                             "(default: every end of the pairs)")  # fmt: skip
    parser.add_argument("--pos-dir", help="the .pos directory with the autcln harvest "
                        "(default: postprocess.cfg pos_dir)")  # fmt: skip
    parser.add_argument("--no-daily", action="store_true",
                        help="skip the daily solutions' antenna state")  # fmt: skip
    parser.add_argument("--weather-station", type=int, help="IMO station number")
    parser.add_argument("--weather-name", default="")
    parser.add_argument(
        "--forecast-model", type=int, default=9, help="saga.model id (9 dini)"
    )
    parser.add_argument(
        "--no-db", action="store_true", help="skip gps_health and weather"
    )
    parser.add_argument("--voltage-floor", action="append", default=[],
                        help="STA:RED:YELLOW minimum voltage (repeatable); "
                             "a station without one is uncalibrated (grey)")  # fmt: skip
    parser.add_argument("--days", type=float, default=7.0, help="series length")
    parser.add_argument("--cache", default="~/.cache/gps_plot/quality",
                        help="hourly cache of past days ('' = none)")  # fmt: skip
    parser.add_argument("--out", required=True, help="the status file to write")
    return parser


def _floors(values: Sequence[str]) -> dict[str, tuple[float, float]]:
    out = {}
    for v in values:
        sid, red, yellow = v.split(":")
        out[sid] = (float(red), float(yellow))
    return out


def split(text: str) -> tuple[str, ...]:
    """``"A,B,,C"`` → ``("A", "B", "C")``."""
    return tuple(x for x in text.split(",") if x)


def _triangle(text: str) -> tuple[str, str, str]:
    a, b, c = split(text)
    return a, b, c


def _config_pos_dir() -> str:
    from gps_parser import ConfigParser

    return str(ConfigParser().getPostProcessDir("pos_dir"))


def run(args: argparse.Namespace) -> int:
    setup = Setup(
        area=args.area,
        long_pairs=split(args.long),
        short_pairs=split(args.short),
        triangles=tuple(_triangle(t) for t in args.triangle),
        reference=args.reference,
        stations=split(args.stations)
        or tuple(
            dict.fromkeys(
                x for p in (*split(args.long), *split(args.short)) for x in p.split("-")
            )
        ),  # fmt: skip
        weather_station=args.weather_station,
        weather_name=args.weather_name,
        forecast_model=args.forecast_model,
        voltage_floor=_floors(args.voltage_floor),
    )
    now = dt.datetime.now(dt.UTC).replace(tzinfo=None)
    start = now - dt.timedelta(days=args.days + 3)  # + the 72 h median
    cache = Path(args.cache).expanduser() if args.cache else None
    errors: dict[str, str] = {}
    hours: dict[str, pd.DataFrame] = {}
    for p in (*setup.long_pairs, *setup.short_pairs):
        try:
            hours[p] = read_hours(p, start, now, cache)
        except Exception as exc:
            errors[p] = f"{type(exc).__name__}: {exc}"
    space = space_weather(now, args.days)
    errors |= {k: v for k, v in space.items() if k.endswith("_error")}
    health = obs = fcs = None
    if not args.no_db:
        since = now - dt.timedelta(days=args.days)
        try:
            health = receiver_health(setup.health_host, setup.stations, since)
        except Exception as exc:
            errors["gps_health"] = f"{type(exc).__name__}: {exc}"
        if setup.weather_station is not None:
            try:
                obs = weather_obs(setup.weather_host, setup.weather_station, since)
                fcs = weather_forecast(setup.weather_host, setup.weather_station,
                                       setup.forecast_model)  # fmt: skip
            except Exception as exc:
                errors["weather"] = f"{type(exc).__name__}: {exc}"
    daily = None
    if not args.no_daily:
        try:
            pos_dir = args.pos_dir or _config_pos_dir()
            daily = daily_antenna(setup.stations, pos_dir)
        except Exception as exc:
            errors["daily"] = f"{type(exc).__name__}: {exc}"
    doc = build(setup, hours, space, health, obs, fcs, now, errors, args.days, daily)
    out = Path(args.out).expanduser()
    if str(out.resolve()).startswith("/mnt_data"):
        print(f"{out}: never write under /mnt_data", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
    tmp.replace(out)
    st = doc["state"]
    print(f"{setup.area} {st['time']}: state {st['level']}, forecast "
          f"{doc['forecast'].get('level', 'grey')}"
          + (f"; errors: {', '.join(errors)}" if errors else ""))  # fmt: skip
    return 0
