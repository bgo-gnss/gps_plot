"""gpsplot invvel: the inverse-velocity trial (record + figure), on synthetic data."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gps_plot import invvel
from gps_plot.cli import find_command

AZ = 292.0
T0 = np.datetime64("2026-06-01T12:00:00")


def _series(kind: str, *, step_only: bool = False, t_end: float = 178.0):
    """Creep along AZ: 0.5 mm/d, then 1/v falling to zero on day 180 (or a
    jump to 2.5 mm/d on day 150 with ``step_only``). mm, with 0.5 mm noise."""
    step = {"daily": 1.0, "8h": 1 / 3, "rtk": 1 / 24}[kind]
    t = np.arange(0.0, t_end + step / 2, step)
    if step_only:
        d = np.where(t < 150, 0.05 * t, 7.5 + 2.5 * (t - 150))
    else:
        d = np.where(
            t < 120, 0.5 * t, 60.0 - 30.0 * np.log(np.maximum(180 - t, 1e-9) / 60.0)
        )
    rng = np.random.default_rng(3)
    a = np.radians(AZ)
    neu = np.outer(d, [np.cos(a), np.sin(a), 0.0]) + rng.normal(0, 0.5, (t.size, 3))
    times = T0 + np.round(t * 86400).astype("timedelta64[s]")
    return times, neu, np.full_like(neu, 0.5)


class _Config:
    """Stands in for gps_parser.ConfigParser: no deployed config."""

    config_path = None

    def getPostProcessDir(self, option: str) -> Any:  # noqa: N802
        raise KeyError(option)


def _args(tmp_path: Path, *extra: str):
    parser = invvel.build_parser()
    return parser, parser.parse_args(
        ["SVIN-SKFC", "--direction", str(AZ), "--out", str(tmp_path), *extra]
    )


def test_registered() -> None:
    cmd = find_command("invvel")
    assert cmd is not None and cmd.target == "gps_plot.cli.invvel:run"


def test_pair_direction_from_table_and_command_line() -> None:
    table = {"SVIN-SKFC": {"motion": 292, "slope": (307, 23)}}
    assert invvel.pair_direction("svin-skfc", table, None) == (
        292.0,
        "station_areas.yaml directions: motion",
    )
    assert invvel.pair_direction("SVIN-SKFC", table, 10.0) == (10.0, "command line")
    with pytest.raises(ValueError, match="give --direction"):
        invvel.pair_direction("SVIE-SKFC", table, None)


def test_slope_direction_azimuth_and_dip() -> None:
    table = {"SVIN-SKFC": {"motion": 292, "slope": [307, 23]}}
    assert invvel.slope_direction("svin-skfc", table) == (
        307.0, 23.0, "station_areas.yaml directions: slope",
    )  # fmt: skip
    with pytest.raises(ValueError, match="directions: slope"):
        invvel.slope_direction("SVIE-SKFC", table)


@pytest.mark.parametrize("kind", ["daily", "8h", "rtk"])
def test_accelerating_creep_gives_a_usable_forecast(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    seen: dict[str, Any] = {}

    def fake(pair, k, start, end, config, frame=None):
        seen.update(pair=pair, kind=k, start=start, end=end)
        return _series(k)

    monkeypatch.setattr(invvel, "load", fake)
    # an ideal hyperbola: the lag correction is right here (off by default)
    parser, args = _args(
        tmp_path, "--kind", kind, "--save", "pdf,png", "--lag-correction"
    )
    assert invvel.run(args, parser, _Config()) == 0
    assert seen["kind"] == kind
    assert seen["end"] - seen["start"] == dt.timedelta(days=invvel.KINDS[kind][1])

    stem = tmp_path / f"SVIN_SKFC-invvel-{kind}"
    doc = json.loads(stem.with_suffix(".json").read_text())
    assert doc["pair"] == "SVIN-SKFC" and doc["kind"] == kind
    assert doc["direction"] == {
        "azimuth": AZ, "plunge": None, "source": "command line"
    }  # fmt: skip
    assert doc["start_source"].startswith("rolling")
    latest = doc["latest"]
    assert latest["valid"] is True
    assert doc["state"] in ("forecast", "provisional", "reached")
    # failure on day 180 after T0 = 2026-11-28 12:00
    tof = np.datetime64(latest["tof_mean"])
    truth = T0 + np.timedelta64(180, "D")
    assert abs((tof - truth) / np.timedelta64(1, "D")) < 2.5
    # the failure window holds the true time, give or take a day (the lag
    # correction leaves the forecast slightly early, the safe side)
    day = np.timedelta64(1, "D")
    low, high = (np.datetime64(latest[k]) for k in ("window_low", "window_high"))
    assert low - day < truth < high + day
    assert doc["history"][-1]["time"] == latest["time"]
    for suffix in (".pdf", ".png"):
        assert stem.with_suffix(suffix).stat().st_size > 5000
    out = capsys.readouterr().out
    assert "d ago)" in out and "forecast" in out and "velocity [mm/day]" in out


def test_velocity_step_is_not_a_forecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(
        invvel, "load", lambda *a, **k: _series("daily", step_only=True)
    )
    parser, args = _args(tmp_path)
    assert invvel.run(args, parser, _Config()) == 0
    doc = json.loads((tmp_path / "SVIN_SKFC-invvel-daily.json").read_text())
    assert doc["latest"]["valid"] is False and doc["latest"]["flags"]
    assert all(row["flags"] for row in doc["history"])
    assert "forecast 20" not in capsys.readouterr().out


def test_steady_creep_says_no_onset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    times, neu, sig = _series("daily")
    monkeypatch.setattr(
        invvel, "load", lambda *a, **k: (times[:100], neu[:100], sig[:100])
    )
    parser, args = _args(tmp_path, "--preset", "daily-long")
    assert invvel.run(args, parser, _Config()) == 0
    # a non-default window set is in the file name
    doc = json.loads((tmp_path / "SVIN_SKFC-invvel-daily-daily-long.json").read_text())
    assert doc["latest"]["flags"] == ["no_onset"] and doc["latest"]["onset"] is None
    assert "no onset of acceleration" in capsys.readouterr().out


def test_onset_by_hand_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(invvel, "load", lambda *a, **k: _series("daily"))
    parser, args = _args(tmp_path, "--onset", "20261108-12:00")
    assert invvel.run(args, parser, _Config()) == 0
    doc = json.loads((tmp_path / "SVIN_SKFC-invvel-daily.json").read_text())
    assert doc["onset_by_hand"] is True
    assert doc["latest"]["onset"] == "2026-11-08T12:00:00"
    assert doc["latest"]["declared"] is None


def test_a_failing_pair_does_not_stop_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    def fake(pair, *a, **k):
        if pair == "AAAA-BBBB":
            raise ValueError("no data for station")
        return _series("daily")

    monkeypatch.setattr(invvel, "load", fake)
    parser = invvel.build_parser()
    args = parser.parse_args(
        ["AAAA-BBBB", "SVIN-SKFC", "--direction", "292", "--out", str(tmp_path)]
    )
    assert invvel.run(args, parser, _Config()) == 1
    assert "AAAA-BBBB: no data" in capsys.readouterr().err
    assert (tmp_path / "SVIN_SKFC-invvel-daily.json").is_file()


def test_the_plot_tree_and_mnt_data_are_refused(tmp_path: Path) -> None:
    class WithTree(_Config):
        def getPostProcessDir(self, option: str) -> Any:  # noqa: N802
            return str(tmp_path / "plots")

    with pytest.raises(ValueError, match="inside the plot tree"):
        invvel.out_dir(str(tmp_path / "plots" / "locations" / "x"), WithTree())
    with pytest.raises(ValueError, match="/mnt_data"):
        invvel.out_dir("/mnt_data/somewhere", _Config())
    assert invvel.out_dir(str(tmp_path / "trial"), WithTree()).is_dir()
    assert not (tmp_path / "plots").exists()


def test_no_forecast_leaves_out_every_failure_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(invvel, "load", lambda *a, **k: _series("daily"))
    parser, args = _args(tmp_path, "--no-forecast", "--save", "png")
    assert invvel.run(args, parser, _Config()) == 0
    text = (tmp_path / "SVIN_SKFC-invvel-daily.json").read_text()
    doc = json.loads(text)
    assert doc["forecast_shown"] is False and doc["onset_age_days"] > 0
    for key in ("tof_mean", "window_low", "ttf_mean", '"tof"', "tof_time"):
        assert key not in text
    assert "accelerating" in doc["status"] and "not shown" not in doc["status"]
    assert "forecast 20" not in capsys.readouterr().out


def test_the_start_is_pinned_in_station_areas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "station_areas.yaml").write_text(
        "skridur_areas:\n"
        "  svinafellsheidi:\n"
        "    cdn: svinafellsheidi\n"
        "    stations: [SVIN, SKFC]\n"
        "    invvel:\n"
        "      start: {SVIN-SKFC: 2026-06-01}\n"
    )

    class WithConfig(_Config):
        config_path = str(tmp_path)

    pinned = invvel.pinned_starts(WithConfig(), "svinafellsheidi")
    assert pinned == {"SVIN-SKFC": dt.datetime(2026, 6, 1)}
    seen: dict[str, Any] = {}

    def fake(pair, k, start, end, config, frame=None):
        seen["start"] = start
        return _series(k)

    monkeypatch.setattr(invvel, "load", fake)
    parser, args = _args(tmp_path / "out")
    out = invvel.out_dir(args.out, WithConfig())
    doc = invvel.run_pair("SVIN-SKFC", args, WithConfig(), {}, out, pinned)
    assert seen["start"] == dt.datetime(2026, 6, 1)
    assert doc["analysis_start"] == "2026-06-01T00:00:00"
    assert doc["start_source"] == "station_areas.yaml invvel: start"


def test_publish_allows_the_plot_tree(tmp_path: Path) -> None:
    class WithTree(_Config):
        def getPostProcessDir(self, option: str) -> Any:  # noqa: N802
            return str(tmp_path / "plots")

    where = tmp_path / "plots" / "locations" / "x"
    assert invvel.out_dir(str(where), WithTree(), publish=True).is_dir()


EDGES = {"yellow_days": 14.0, "orange_days": 7.0, "red_days": 3.0}


@pytest.mark.parametrize(
    ("row", "by_hand", "level"),
    [
        ({"state": "no_onset"}, False, "green"),
        ({"state": "forecast", "accelerating": True, "valid": True,
          "ttf_mean": 2.0, "ttf_low": 0.5}, True, "grey"),
        ({"state": "stalled", "accelerating": False}, False, "green"),
        ({"state": "far", "accelerating": True, "valid": False}, False, "yellow"),
        ({"state": "forecast", "accelerating": True, "valid": True,
          "ttf_mean": 20.0, "ttf_low": 12.0}, False, "yellow"),
        ({"state": "forecast", "accelerating": True, "valid": True,
          "ttf_mean": 9.0, "ttf_low": 6.0}, False, "orange"),
        ({"state": "reached", "accelerating": True, "valid": True,
          "ttf_mean": -0.5, "ttf_low": -2.0}, False, "red"),
        ({"state": "forecast", "accelerating": True, "valid": True,
          "ttf_mean": 4.0, "ttf_low": 2.5}, False, "red"),
    ],
)  # fmt: skip
def test_alarm_level(row: dict[str, Any], by_hand: bool, level: str) -> None:
    assert invvel.alarm_level(row, EDGES, by_hand=by_hand)[0] == level


def test_alarm_edges_and_area_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "station_areas.yaml").write_text(
        "skridur_areas:\n"
        "  svinafellsheidi:\n"
        "    cdn: svinafellsheidi\n"
        "    stations: [SVIN, SKFC]\n"
        "    invvel:\n"
        "      alarm: {yellow_days: 14, orange_days: 7, red_days: 3}\n"
    )

    class WithConfig(_Config):
        config_path = str(tmp_path)

    assert invvel.alarm_edges(WithConfig(), "svinafellsheidi") == EDGES
    assert invvel.alarm_edges(WithConfig(), "elsewhere") is None

    def fake(pair, *a, **k):
        if pair == "AAAA-BBBB":
            raise ValueError("no data")
        return _series("daily")

    monkeypatch.setattr(invvel, "load", fake)
    parser = invvel.build_parser()
    args = parser.parse_args(
        ["SVIN-SKFC", "AAAA-BBBB", "--direction", "292", "--area",
         "svinafellsheidi", "--out", str(tmp_path / "out"), "--lag-correction"]
    )  # fmt: skip
    assert invvel.run(args, parser, WithConfig()) == 1
    doc = json.loads((tmp_path / "out" / "SVIN_SKFC-invvel-daily.json").read_text())
    assert doc["alarm"]["edges"] == EDGES
    area = json.loads((tmp_path / "out" / "invvel-daily.status.json").read_text())
    levels = {p["pair"]: p["level"] for p in area["pairs"]}
    assert levels["AAAA-BBBB"] == "grey"
    assert levels["SVIN-SKFC"] == doc["alarm"]["level"] != "grey"
    assert area["level"] == doc["alarm"]["level"] and area["schema"] == 1
    assert area["pairs"][0]["figure"] == "SVIN_SKFC-invvel-daily.png"


def test_rtk_speeds_feed_the_light() -> None:
    rows = [
        {"window_h": 6.0, "speed": 120.0, "significant": True},
        {"window_h": 12.0, "speed": 60.0, "significant": True},
        {"window_h": 24.0, "speed": 3.0, "significant": False},
        {"window_h": 48.0, "speed": 20.0, "significant": True},
    ]
    assert invvel.rtk_finding(rows) == (True, "RTK: hraði eykst, 120 mm/d (6 klst)")
    light = {"level": "green", "reason": "Engin hröðun greind"}
    invvel.apply_rtk(light, rows)
    assert light["level"] == "yellow" and light["reason"].endswith("(6 klst)")
    steady = [{"window_h": 48.0, "speed": 7.0, "significant": True}]
    light = {"level": "green", "reason": "Engin hröðun greind"}
    invvel.apply_rtk(light, steady)
    assert light["level"] == "green" and light["rtk"] == "RTK: 7 mm/d (48 klst)"
    light = {"level": "orange", "reason": "x"}
    invvel.apply_rtk(light, rows)
    assert light["level"] == "orange"
    quiet = [{"window_h": 48.0, "speed": 1.0, "significant": False}]
    light = {"level": "green", "reason": "Engin hröðun greind"}
    invvel.apply_rtk(light, quiet)
    assert light == {"level": "green", "reason": "Engin hröðun greind"}


def test_the_plot_time_line_turns_red_on_old_data() -> None:
    from gps_analysis.inverse_velocity import PRESETS, forecast_series

    times, neu, sig = _series("daily", t_end=100.0)
    result = forecast_series(times, neu, AZ, sigma=sig, kind=PRESETS["daily"])
    doc = {"pair": "SVIN-SKFC", "kind": "daily", "status": "x",
           "direction": {"azimuth": AZ, "plunge": None}}  # fmt: skip
    newest = (times[-1].astype("datetime64[s]")).astype(dt.datetime)

    def colours(now: dt.datetime) -> set[str]:
        fig = invvel.figure(result, doc, forecast=False, now=now)
        return {
            str(line.get_color())
            for ax in fig.axes
            for line in ax.get_lines()
            if line.get_linewidth() == 2
        }

    assert colours(newest + dt.timedelta(hours=20)) == {"green"}
    assert colours(newest + dt.timedelta(days=3)) == {"#d62728"}


def test_the_time_stands_before_the_line_and_the_axis_ends_there() -> None:
    from matplotlib import dates as mdates

    from gps_analysis.inverse_velocity import PRESETS, forecast_series

    times, neu, sig = _series("daily", t_end=100.0)
    result = forecast_series(times, neu, AZ, sigma=sig, kind=PRESETS["daily"])
    doc = {"pair": "SVIN-SKFC", "kind": "daily", "status": "x",
           "direction": {"azimuth": AZ, "plunge": None}}  # fmt: skip
    newest = (times[-1].astype("datetime64[s]")).astype(dt.datetime)
    now = newest + dt.timedelta(hours=10)
    fig = invvel.figure(result, doc, forecast=True, now=now)
    fig.canvas.draw()
    t_now = float(mdates.date2num(now))
    for ax in fig.axes:
        left, right = ax.get_xlim()
        assert t_now < right <= t_now + 0.02 * (t_now - left)
        stamp = [a for a in ax.texts if a.get_text().startswith(f"{now:%Y-%m-%d}")]
        assert stamp, "the time is written on every panel"
        box = stamp[0].get_window_extent().transformed(ax.transData.inverted())
        assert box.x1 <= t_now  # left of the line
