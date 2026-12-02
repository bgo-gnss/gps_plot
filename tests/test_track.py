"""map station --track: the numbers of a station's track (no GMT needed)."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import math
import re

import numpy as np
import pytest

from gps_plot import map as gmap
from gps_plot import track

ONSET = dt.date(2026, 9, 23)
PRE = (dt.date(2024, 1, 1), dt.date(2026, 9, 16))


def _series(
    move: tuple[float, float] = (0.0, 0.0),
    noise: float = 1.0,
    days_after: int = 35,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Daily N/E: a trend, a seasonal and noise; after the onset a steady
    motion of ``move`` [mm/yr] on top."""
    rng = np.random.default_rng(seed)
    first = track.yearf(PRE[0])
    n = int((track.yearf(ONSET) - first) * 365.25) + days_after
    t = first + np.arange(n) / 365.25
    y = np.vstack([
        -8.0 * (t - 2025) + 1.5 * np.sin(2 * np.pi * t),
        3.0 * (t - 2025) + 1.0 * np.cos(2 * np.pi * t),
    ])  # fmt: skip
    after = np.clip(t - track.yearf(ONSET), 0, None)
    y += np.array(move)[:, None] * after
    y += rng.normal(0.0, noise, y.shape)
    return t, y


def test_trend_is_removed_and_rate_recovered() -> None:
    t, y = _series(move=(200.0, -120.0))
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    assert tr.days[0] == pytest.approx(-track.BEFORE_DAYS, abs=1)
    before = tr.days < 0
    assert abs(np.mean(tr.north[before])) < 1.0  # dots on the station
    assert tr.since is not None and tr.moved
    assert tr.since.north == pytest.approx(200, abs=4 * tr.since.sigma_north)
    assert tr.since.east == pytest.approx(-120, abs=4 * tr.since.sigma_east)
    assert tr.recent is not None


def test_a_still_station_has_not_moved() -> None:
    t, y = _series(seed=3)
    tr = track.station_track("SKFC", -17.0, 64.0, t, y, ONSET, PRE)
    assert not tr.moved
    assert track.legend_entries([tr], ONSET, 14) == []


def test_recent_sigma_is_floored_by_the_daily_scatter() -> None:
    """Six days can fit a line too well: the σ never drops below what the
    pre-onset scatter allows."""
    t, y = _series(seed=5)
    tr = track.station_track("SKFC", -17.0, 64.0, t, y, ONSET, PRE, recent_days=6)
    assert tr.recent is not None
    k = t >= t[-1] - 6 / 365.25
    tm = t[k] - t[k].mean()
    floor = 0.8 / math.sqrt(float(np.sum(tm**2)))  # noise 1 mm, a bit less
    assert tr.recent.sigma_north > floor


def test_too_few_days_gives_a_displacement() -> None:
    t, y = _series(days_after=40)
    keep = t < track.yearf(ONSET)
    keep[[-12, -5]] = True  # two days after the onset
    y = y.copy()
    y[:, -12:] += np.array([[7.0], [-17.0]])
    tr = track.station_track("SVIN", -16.8, 64.0, t[keep], y[:, keep], ONSET, PRE)
    assert tr.n_after == 2 and tr.since is None and tr.moved
    ((text, colour),) = track.legend_entries([tr], ONSET, 14)
    assert colour == track.SINCE_COLOR and "(2 days)" in text
    assert re.search(r"SVIN moved 1[789] ± \d mm toward 29\d°", text)


def test_legend_lines_per_station() -> None:
    t, y = _series(move=(200.0, -120.0))
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    lines = track.legend_entries([tr], ONSET, 14)
    assert [c for _, c in lines] == [track.SINCE_COLOR]
    assert "since 23.09.2026" in lines[0][0]
    # 200 N, -120 E mm/yr: toward 329° (north-west)
    assert re.search(r"toward 3[23]\d° since", lines[0][0])
    assert re.search(r", moved \d+ ± \d mm$", lines[0][0])  # the total so far


def test_no_data_after_the_onset_is_refused() -> None:
    t, y = _series()
    keep = t < track.yearf(ONSET)
    with pytest.raises(ValueError, match="no data since"):
        track.station_track("ROTH", -16.6, 64.0, t[keep], y[:, keep], ONSET, PRE)


def test_short_trend_window_is_refused() -> None:
    t, y = _series()
    with pytest.raises(ValueError, match="trend window"):
        track.station_track("X", 0, 64, t, y, ONSET, (dt.date(2026, 8, 1), PRE[1]))


def test_dot_scale_and_offsets() -> None:
    t, y = _series(move=(200.0, -120.0))
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    m_per_mm, ref = track.dot_scale([tr], km_per_cm=1.5)
    far = float(np.max(np.hypot(tr.north, tr.east)))
    assert far * m_per_mm == pytest.approx(track.TRACK_CM * 1500.0)
    assert ref <= far
    lon, lat = track.offset_lonlat(-16.8, 64.0, [10.0], [0.0], 100.0)
    assert lat[0] - 64.0 == pytest.approx(1.0 / 111.195)  # 10 mm -> 1 km north
    assert lon[0] == pytest.approx(-16.8)


def test_pre_window_default() -> None:
    a, b = track.pre_window(ONSET)
    assert (ONSET - b).days == track.PRE_GAP_DAYS
    assert (b - a).days == track.PRE_DAYS


def test_cli_track_options_and_onset(tmp_path) -> None:
    p = gmap.build_parser(config=None)
    args = p.parse_args(["station", "SVIE", "--track", "20260923",
                         "--track-pre", "20240101:20260916", "--no-track-arrows"])  # fmt: skip
    assert args.track == "20260923" and args.track_arrows is False
    assert args.track_seasonal == "remove"
    assert args.track_station_colours is None
    got = p.parse_args(["station", "ISFS", "--track", "20260923",
                        "--track-station-colours", "isfs=red, SVIN=#2ca02c"])  # fmt: skip
    assert got.track_station_colours == {"ISFS": "red", "SVIN": "#2ca02c"}
    assert args.track_total_colour is None and args.track_mean_colour is None
    got = p.parse_args(["station", "ISFS", "--track", "20251029",
                        "--track-total-colour", "purple",
                        "--track-mean-colour", "gray40"])  # fmt: skip
    assert (got.track_total_colour, got.track_mean_colour) == ("purple", "gray40")
    assert args.track_arrow_fit == "drawn"
    got = p.parse_args(
        ["station", "ISFS", "--track", "20251029", "--track-arrow-fit", "mean"]
    )
    assert got.track_arrow_fit == "mean"
    assert args.track_legend == "full"
    got = p.parse_args(
        ["station", "SEY4", "--track", "20210328", "--track-legend", "short"]
    )
    assert got.track_legend == "short"
    with pytest.raises(SystemExit):
        p.parse_args(["station", "ISFS", "--track", "20260923",
                      "--track-station-colours", "ISFS"])  # fmt: skip
    assert p.parse_args(["station", "SVIE", "--track", "20260923",
                         "--track-seasonal", "keep"]).track_seasonal == "keep"  # fmt: skip
    assert args.track_recent == track.RECENT_DAYS
    assert gmap.track_onset("20260923") == (ONSET, "2026-09-23")
    f = tmp_path / "events.yaml"
    f.write_text("events:\n- {id: svinafellsheidi-2026-09-landslide, kind: landslide,"
                 " onset: 2026-09-23}\n")  # fmt: skip
    assert gmap.track_onset("svinafellsheidi", str(f)) == (
        ONSET,
        "svinafellsheidi-2026-09-landslide",
    )
    with pytest.raises(ValueError, match="no event"):
        gmap.track_onset("askja", str(f))


def test_locator_sits_on_a_floor() -> None:
    from gps_plot import insets

    spot = insets.corner_spot((4.0, 3.0), (15.5, 10.0), "BL", floor=3.2)
    assert spot.y > 3.2
    top = insets.corner_spot((4.0, 3.0), (15.5, 10.0), "TL", floor=3.2)
    assert top.y == pytest.approx(10.0 - 3.0 - 0.15)


def test_trimmed_keeps_the_rates_and_the_series_lines_match_them() -> None:
    t, y = _series(move=(200.0, -120.0))
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE, before_days=90)
    short = track.trimmed(tr, 30)
    assert (
        short.days[0] >= -30 and short.since == tr.since and short.n_after == tr.n_after
    )
    assert tr.since is not None
    days, mm = track.rate_line(tr, 0, tr.since, 0.0)
    slope = (mm[1] - mm[0]) / (days[1] - days[0]) * track.YEAR
    assert slope == pytest.approx(tr.since.north)
    fig = track.series_figure(tr, ONSET, before_days=30)
    texts = [t.get_text() for ax in fig.axes[:2] for t in ax.texts]
    assert any(f"v = {tr.since.north:.0f} ±" in x for x in texts)
    # no colour bar (BGÓ 2026-12-01): only the component panels
    assert len(fig.axes) == (3 if tr.vertical else 2)


def test_running_median_smooths_a_spike_and_keeps_the_ends() -> None:
    y = np.array([0.0, 1.0, 2.0, 30.0, 4.0, 5.0, 6.0])
    m = track.running_median(y, 5)
    assert m[3] == 4.0 and m.size == y.size
    assert track.running_median(y, 1) is y


def test_relative_to_takes_the_shared_motion_out_on_common_days() -> None:
    t, y = _series(move=(200.0, -120.0), seed=7)
    shared = np.vstack([5.0 * np.sin(40 * t), 3.0 * np.cos(30 * t)])
    t_ref, y_ref = t[::2], shared[:, ::2]  # the reference has every 2nd day
    t2, d = track.relative_to(t, y + shared, t_ref, y_ref)
    assert t2.size == t_ref.size
    assert np.allclose(d, y[:, ::2])  # the shared signal gone
    a = track.station_track("SVIE", -16.8, 64.0, t2, d, ONSET, PRE)
    assert a.since is not None
    assert a.since.north == pytest.approx(200, abs=4 * a.since.sigma_north)


def test_reference_mean_shares_out_one_stations_wander() -> None:
    pre = (dt.date(2024, 1, 1), dt.date(2025, 1, 1))
    days = np.arange(0, 600)
    t = 2024.0 + (days + 0.5) / track.YEAR
    rng = np.random.default_rng(0)
    after = t >= 2025.0
    quiet = [(t, rng.normal(0, 1.0, (2, t.size)) + 5.0 * (t - 2024)) for _ in range(3)]
    moving = (t, quiet[0][1] + np.where(after, 30.0 * (t - 2025.0), 0.0))
    tm, ym = track.reference_mean([*quiet[1:], moving], pre)
    assert tm.size == t.size
    # the trend before is gone; a third of the mover's 30 mm/yr is left
    late = tm >= 2025.0
    slope = np.polyfit(tm[late], ym[0, late], 1)[0]
    assert slope == pytest.approx(10.0, abs=1.5)
    # a day only one of three has is left out (fewer than half)
    lone = (np.array([2030.0]), np.zeros((2, 1)))
    tm2, _ = track.reference_mean([*quiet[1:], (np.concatenate([t, lone[0]]),
                                                np.hstack([moving[1], lone[1]]))], pre)  # fmt: skip
    assert tm2.size == t.size
    with pytest.raises(ValueError):
        track.reference_mean([], pre)


def test_day_key_is_one_per_calendar_day_in_leap_years() -> None:
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(800)]
    t = np.array([track.yearf(d) for d in days])
    key = track.day_key(t)
    assert np.array_equal(key, [d.toordinal() for d in days])
    np.testing.assert_allclose(track.from_day_key(key), t)


def test_screen_references_leaves_out_the_one_that_moves() -> None:
    pre = (dt.date(2024, 1, 1), dt.date(2025, 1, 1))
    onset = dt.date(2025, 1, 10)
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(560)]
    t = np.array([track.yearf(d) for d in days])
    rng = np.random.default_rng(2)
    after = t >= track.yearf(onset)
    series = {
        f"Q{i}": (t, rng.normal(0, 1.0, (2, t.size)) + 4.0 * (t - 2024))
        for i in range(3)
    }
    mover = rng.normal(0, 1.0, (2, t.size))
    mover[1] += np.where(after, 200.0 * (t - track.yearf(onset)), 0.0)
    series["MOVE"] = (t, mover)
    kept, out = track.screen_references(series, pre, onset)
    assert kept == ["Q0", "Q1", "Q2"]
    assert [name for name, _ in out] == ["MOVE"]
    assert out[0][1] == pytest.approx(200.0, rel=0.15)
    # quiet ones all stay; two cannot be screened
    assert (
        track.screen_references({k: series[k] for k in ("Q0", "Q1", "Q2")}, pre, onset)[
            1
        ]
        == []
    )
    two = {k: series[k] for k in ("Q0", "MOVE")}
    assert track.screen_references(two, pre, onset) == (["Q0", "MOVE"], [])


def test_keep_trend_keeps_and_measures_the_motion_before() -> None:
    # creep of (-8, 3) mm/yr before the onset: removed by default, kept and
    # measured with keep_trend (the seasonal removed either way)
    t, y = _series(move=(200.0, -120.0), seed=4)
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE, keep_trend=True)
    assert tr.before is not None
    assert tr.before.north == pytest.approx(-8.0, abs=4 * tr.before.sigma_north)
    assert tr.before.east == pytest.approx(3.0, abs=4 * tr.before.sigma_east)
    old = tr.days < -2
    slope = np.polyfit(tr.days[old] / 365.25, tr.north[old], 1)[0]
    assert slope == pytest.approx(-8.0, abs=8.0)  # walks, not flat
    assert any(text.startswith("SVIE before: N -8")
               for text, _ in track.legend_entries([tr], ONSET, 14))  # fmt: skip
    assert track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE).before is None


def test_no_before_rate_when_the_window_reaches_past_the_onset() -> None:
    # ISFS: a station younger than the onset, its window over the dots too;
    # a "before" rate would be the rate since the onset again
    t, y = _series(move=(200.0, -120.0), seed=4)
    late = (PRE[0], ONSET + dt.timedelta(days=30))
    tr = track.station_track("ISFS", -23.1, 66.1, t, y, ONSET, late, keep_trend=True)
    assert tr.before is None
    assert not any(
        "before" in text for text, _ in track.legend_entries([tr], ONSET, 14)
    )


def test_with_colours_takes_a_stations_colour_the_others_keep_the_cycle() -> None:
    t, y = _series(move=(200.0, -120.0), seed=4)
    a = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    b = dataclasses.replace(a, marker="SVIN")
    assert [tr.colour for tr in track.with_colours([a, b])] == ["blue", "red"]
    got = track.with_colours([a, b], {"svie": "darkgreen"})
    assert [tr.colour for tr in got] == ["darkgreen", "red"]


def test_with_since_colours_sets_the_t_line_and_mean_arrow() -> None:
    t, y = _series(move=(200.0, -120.0), seed=4)
    a = track.station_track("ISFS", -23.1, 66.1, t, y, ONSET, PRE)
    assert (a.total_colour, a.mean_colour) == (track.SINCE_GREY, track.SINCE_MEAN_COLOR)
    (got,) = track.with_since_colours([a], "purple", "gray40")
    assert (got.total_colour, got.mean_colour) == ("purple", "gray40")
    (same,) = track.with_since_colours([a])
    assert (same.total_colour, same.mean_colour) == (a.total_colour, a.mean_colour)
    recent = dataclasses.replace(got, colour_recent=True)
    entries = dict(track.legend_entries([recent], ONSET, 14))
    assert any(c == "purple" and "moved" in k for k, c in entries.items())


def test_mpl_colour_converts_gmt_colours() -> None:
    assert track.mpl_colour("90/90/90") == "#5a5a5a"
    assert track.mpl_colour("purple") == "#a020f0"  # GMT's, not CSS's #800080
    assert track.mpl_colour("gray40") == "0.4"
    assert track.mpl_colour("red") == "red"


def test_station_installed_at_the_onset_zeroes_on_its_first_days() -> None:
    # ISFS since its installation (BGÓ 2026-12-01): no day before the onset,
    # the zero is the median of its first days, not the fit's offset
    t, y = _series(move=(200.0, -120.0), days_after=400, seed=4)
    keep = t >= track.yearf(ONSET) - 1.0 / 365.25  # its first day just before
    t, y = t[keep], y[:, keep] + 50.0  # an offset the zero must take out
    window = (ONSET, ONSET + dt.timedelta(days=400))
    tr = track.station_track("ISFS", -23.1, 66.1, t, y, ONSET, window,
                             keep_trend=True, keep_seasonal=True)  # fmt: skip
    assert not tr.zero_extrapolated
    assert abs(tr.north[0]) < 5.0 and abs(tr.east[0]) < 5.0


def test_ref_arrow_takes_the_stations_shared_colour() -> None:
    t, y = _series(move=(200.0, -120.0), seed=4)
    a = track.station_track("ISFS", -23.1, 66.1, t, y, ONSET, PRE)
    red = dataclasses.replace(a, colour="red")
    assert track.ref_arrow_colour([red]) == "red"
    assert (
        track.ref_arrow_colour([red, dataclasses.replace(a, colour="blue")]) == "black"
    )
    assert track.ref_arrow_colour([]) == "black"


def test_arrow_scale_fitted_to_the_mean_keeps_the_recent_on_it() -> None:
    t, y = _series(move=(200.0, -120.0), seed=4)
    tr = track.station_track("ISFS", -23.1, 66.1, t, y, ONSET, PRE)
    tr = dataclasses.replace(tr, colour_recent=True)
    assert tr.since_shown and tr.since is not None
    fast = dataclasses.replace(
        tr, recent=dataclasses.replace(tr.since, east=10 * tr.since.east,
                                       north=10 * tr.since.north),
        recent_loo=None)  # fmt: skip
    mean_scale, _ = track.arrow_scale_of([fast], mean_only=True)
    assert mean_scale == pytest.approx(track.ARROW_CM / tr.since.speed)
    if fast.recent_shown:  # the default fits the faster recent arrow
        assert track.arrow_scale_of([fast])[0] < mean_scale


def test_moved_rate_starts_at_a_late_stations_first_day() -> None:
    # SEY1 installed two years after SEY's onset: its rate over its own days
    days = np.arange(730.0, 730.0 + 365.25 + 1)
    first, day, v, _ = track.moved_rate(10.0, 1.0, days, 1)
    assert first == 730.0 and day == days[-1]
    assert v == pytest.approx(10.0, rel=0.01)
    # a station with days before the onset: from the onset
    first, _, v, _ = track.moved_rate(10.0, 1.0, np.arange(-30.0, 366.0), 1)
    assert first == 0.0 and v == pytest.approx(10.0, rel=0.01)


def test_place_total_labels_keeps_numbers_apart() -> None:
    # two T lines ending side by side, both pointing west: SEY5 and SEY6
    items = [(5.0, 5.0, -1.0, 0.0, 0.4, 0.25), (5.05, 5.1, -1.0, 0.0, 0.4, 0.25)]
    (ax, ay), (bx, by) = track.place_total_labels(items)
    assert ax < 5.0 and bx < 5.05  # past the tips, westward
    assert abs(ax - bx) >= 0.4 or abs(ay - by) >= 0.25  # not on top of each other
    # a lone label sits straight past its tip
    ((cx, cy),) = track.place_total_labels([(0.0, 0.0, 0.0, 1.0, 0.4, 0.25)])
    assert cx == pytest.approx(0.0) and cy > 0.0
    # off a station's point
    ((dx, dy),) = track.place_total_labels([(0.0, 0.0, 0.0, 1.0, 0.4, 0.25)],
                                           obstacles=[(0.0, 0.25)])  # fmt: skip
    assert not (abs(dx) < 0.25 and abs(dy - 0.25) < 0.18)


def test_detrend_keep_line_removes_only_the_seasonal() -> None:
    t, y = _series(noise=0.0)
    pre = t < track.yearf(PRE[1])
    r, rms = track.detrend(t, y, pre, keep_line=True)
    assert np.allclose(np.diff(r[0]) * 365.25, -8.0, atol=1e-6)
    assert np.allclose(rms, 0.0, atol=1e-9)


def test_detrend_keep_seasonal_keeps_the_annual_and_with_keep_line_the_raw() -> None:
    t, y = _series(noise=0.0)
    pre = t < track.yearf(PRE[1])
    # keep_line + keep_seasonal: only the offset removed, the raw series
    raw, rms = track.detrend(t, y, pre, keep_line=True, keep_seasonal=True)
    assert np.allclose(raw - y, (raw - y)[:, :1], atol=1e-6)
    assert np.allclose(rms, 0.0, atol=1e-9)  # the scatter of the full fit
    # keep_seasonal alone: the line removed, the annual (1.5 sin in N) stays
    seas, _ = track.detrend(t, y, pre, keep_seasonal=True)
    left = seas[0] - 1.5 * np.sin(2 * np.pi * t)
    assert np.allclose(left, left[0], atol=1e-6)


def test_station_track_keep_seasonal_dots_follow_the_baseline() -> None:
    t, y = _series(move=(200.0, -120.0), seed=4)
    kw = dict(keep_trend=True)
    both = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE,
                               keep_seasonal=True, **kw)  # fmt: skip
    seas = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE, **kw)
    # the dots differ by the (fitted) annual term only, the noise is the same
    diff = both.north - seas.north
    annual = 1.5 * np.sin(2 * np.pi * both.t)
    assert np.allclose(diff - annual, (diff - annual).mean(), atol=0.1)
    assert np.ptp(annual) > 0.2  # the window shows some of the annual
    assert both.scatter_ne == pytest.approx(seas.scatter_ne)
    assert both.since is not None and math.isfinite(both.since.sigma_north)


def test_reference_mean_keep_seasonal() -> None:
    a, b = _series(seed=5), _series(seed=6)
    t, mean = track.reference_mean([a, b], PRE, keep_trend=True, keep_seasonal=True)
    g = np.column_stack([np.ones_like(t), t, np.sin(2 * np.pi * t)])
    m, *_ = np.linalg.lstsq(g, mean[0], rcond=None)
    assert m[1] == pytest.approx(-8.0, abs=0.5)
    assert m[2] == pytest.approx(1.5, abs=0.3)


def test_reference_mean_keep_trend_carries_the_common_motion() -> None:
    a, b = _series(seed=5), _series(seed=6)
    t, mean = track.reference_mean([a, b], PRE, keep_trend=True)
    assert np.polyfit(t, mean[0], 1)[0] == pytest.approx(-8.0, abs=0.5)
    t, mean = track.reference_mean([a, b], PRE)
    assert abs(np.polyfit(t, mean[0], 1)[0]) < 0.5


def test_wander_scale_white_noise_near_one_random_walk_above() -> None:
    rng = np.random.default_rng(7)
    t = 2024 + np.arange(900) / 365.25
    pre = np.ones(t.size, dtype=bool)
    white = rng.normal(0, 1, (2, t.size))
    walk = np.cumsum(rng.normal(0, 0.3, (2, t.size)), axis=1)
    walk -= np.polyval(np.polyfit(t, walk[0], 1), t)
    assert np.all(track.wander_scale(t, white, pre, 35) < 1.5)
    assert track.wander_scale(t, walk + white, pre, 35)[0] > 1.5


def test_scaled_rate_and_none() -> None:
    r = track.Rate(10.0, -5.0, 1.0, 2.0)
    s = track.scaled(r, np.array([2.0, 3.0]))
    assert s is not None and (s.sigma_north, s.sigma_east) == (2.0, 6.0)
    assert (s.north, s.east) == (10.0, -5.0)
    assert track.scaled(None, np.ones(2)) is None


def test_inset_helpers() -> None:
    assert gmap._projection_width_cm("-R-16.8/-16.7/64/64.1 -JM6c") == 6.0
    assert gmap._projection_width_cm("-R0/1/0/1 -JM5.5c") == 5.5
    t, y = _series(move=(200.0, -120.0))
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    lo, hi = track.colour_range([tr])
    assert lo == pytest.approx(-track.BEFORE_DAYS, abs=1) and hi > 30
    scale, ref = track.arrow_scale_of([tr], 1.5)
    assert tr.since is not None
    # the longest drawn arrow (here: since, recent, before or the vertical) 1.5 cm
    fastest = max(math.hypot(e, n) for *_, e, n, _s in track.drawn_rates([tr]))
    assert fastest >= tr.since.speed
    assert scale * fastest == pytest.approx(1.5)
    assert ref == track.nice(fastest / 2)
    still = track.station_track("SKFC", -17.0, 64.0, *_series(seed=3), ONSET, PRE)
    assert track.arrow_scale_of([still]) == (0.01, 100.0)


def test_few_days_zero_extrapolated_gets_a_wider_sigma() -> None:
    """No days just before the onset: the zero is the trend carried across
    the gap, and its σ (fit prediction + 14-day wander) widens the
    displacement's; the newest position is not a mean of days a week apart."""
    t, y = _series(days_after=40)
    keep = t < track.yearf(ONSET) - 120 / 365.25  # a 4-month gap before
    keep[[-12, -5]] = True
    y = y.copy()
    y[:, -12:] += np.array([[7.0], [-17.0]])
    tr = track.station_track("SVIN", -16.8, 64.0, t[keep], y[:, keep], ONSET, PRE)
    assert tr.zero_extrapolated and tr.end_count == 1
    assert all(z > 0 for z in tr.zero_sigma)
    assert tr.end_sigmas[0] > tr.scatter_ne[0]
    ((text, _),) = track.legend_entries([tr], ONSET, 14)
    assert ", none just before)" in text


def test_extrapolation_sigma_grows_with_the_gap() -> None:
    t, y = _series()
    pre = (t >= track.yearf(PRE[0])) & (t < track.yearf(PRE[1]))
    near = track.extrapolation_sigma(t, y, pre, track.yearf(PRE[1]))
    far = track.extrapolation_sigma(t, y, pre, track.yearf(PRE[1]) + 1.0)
    assert np.all(far > near) and np.all(near > 0)


def test_a_few_days_station_is_listed_even_if_not_beyond_three_sigma() -> None:
    t, y = _series(days_after=40)
    keep = t < track.yearf(ONSET)
    keep[[-5]] = True  # one day after, on the station
    tr = track.station_track("SVIN", -16.8, 64.0, t[keep], y[:, keep], ONSET, PRE)
    assert not tr.moved
    ((text, colour),) = track.legend_entries([tr], ONSET, 14)
    assert colour == track.SINCE_COLOR and "(1 day)" in text


def test_newest_day_text_green_through_yesterday_else_red() -> None:
    today = dt.date(2026, 10, 29)
    assert track.newest_text(dt.date(2026, 10, 28), today) == (
        "last datapoint: 28.10.2026",
        track.FRESH_COLOR,
    )
    assert track.newest_text(dt.date(2026, 10, 27), today)[1] == track.STALE_COLOR
    t, y = _series()
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    assert track.newest_day([tr]) == dt.date.fromordinal(
        int(track.day_key(np.array([t[-1]]))[0])
    )
    assert track.newest_day([]) is None


def test_the_recent_rate_has_no_legend_line() -> None:
    t, y = _series(move=(200.0, -120.0))
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    assert tr.recent is not None
    assert not any(
        "last 14 days" in t for t, _ in track.legend_entries([tr], ONSET, 14)
    )


def test_zoom_dem_resamples_finer_and_smooths() -> None:
    from gps_plot import insets

    kw = insets.zoom_dem((-16.84, -16.785, 63.998, 64.022), "M6c", 0.0)
    assert 0 < kw["dem_resample"] < 1 / 3600
    assert kw["dem_smooth"] == insets.ZOOM_DEM_SMOOTH_KM


def test_vertical_track_measures_a_drop_since_the_onset() -> None:
    t, y = _series(days_after=40)
    rng = np.random.default_rng(7)
    u = (2.0 * np.sin(2 * np.pi * t) + rng.normal(0.0, 3.0, t.size))[None, :]
    u = u + np.where(t >= track.yearf(ONSET), -20.0, 0.0)  # a 20 mm drop
    vt = track.vertical_track(t, u, ONSET, PRE)
    assert vt.n_after > 30 and vt.since is not None and vt.moved
    assert vt.end == pytest.approx(-20.0, abs=4 * vt.end_sigma)
    assert track.up_text("SVIN", vt, ONSET).startswith("SVIN vertical -")


def test_legend_lists_a_station_that_moved_only_vertically() -> None:
    t, y = _series(seed=3)
    tr = track.station_track("SKFC", -17.0, 64.0, t, y, ONSET, PRE)
    rng = np.random.default_rng(2)
    u = rng.normal(0.0, 2.0, t.size)[None, :] + np.where(
        t >= track.yearf(ONSET), -30.0, 0.0
    )
    tr = dataclasses.replace(tr, vertical=track.vertical_track(t, u, ONSET, PRE))
    assert not tr.moved
    ((text, colour),) = track.legend_entries([tr], ONSET, 14)
    assert colour == track.SINCE_COLOR and "vertical" in text
    assert track.legend_entries([tr], ONSET, 14, up=False) == []


def test_up_series_keeps_the_days_with_an_up() -> None:
    t = np.arange(5.0)
    y = np.array([[1.0] * 5, [2.0] * 5, [3.0, np.nan, 4.0, np.nan, 5.0]])
    tu, u = track.up_series(t, y)
    assert tu.tolist() == [0.0, 2.0, 4.0] and u.shape == (1, 3)


def test_with_colours_one_per_listed_station_in_order() -> None:
    t, y = _series(move=(200.0, -120.0))
    a = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    t2, y2 = _series(seed=3)
    still = track.station_track("SKFC", -17.0, 64.0, t2, y2, ONSET, PRE)
    b = dataclasses.replace(a, marker="SVIN")
    got = track.with_colours([a, still, b])
    assert [tr.colour for tr in got] == ["blue", track.SINCE_COLOR, "red"]
    lines = track.legend_entries(got, ONSET, 14)
    assert [c for _, c in lines] == ["blue", "red"]


def test_recent_window_widens_for_weekly_days() -> None:
    """A station with a day a week has too few in 14 days: its recent rate
    reaches back to the 5th newest day since the onset (SVIN)."""
    on = track.yearf(ONSET)
    weekly = on + np.arange(0, 42, 7) / 365.25  # 6 days, a week apart
    t = np.concatenate([on - np.arange(400, 0, -1) / 365.25, weekly])
    assert track.recent_span(t, on, 14) == 28
    daily = on + np.arange(30) / 365.25
    assert track.recent_span(np.concatenate([t[:400], daily]), on, 14) == 14
    assert track.recent_span(t[:403], on, 14) == 14  # too few since the onset


def test_recent_mode_legend_order_and_gate() -> None:
    """--track-colours recent (BGÓ 2026-11-08): a rate line only when its
    arrow is drawn (above RECENT_SIGMA), every rate line before the grey
    displacement lines; a station not in --track-stations has none."""
    import dataclasses

    t, y = _series(move=(200.0, -120.0))
    fast = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    t2, y2 = _series(move=(200.0, -120.0), seed=3)
    other = track.station_track("SVIN", -16.79, 64.0, t2, y2, ONSET, PRE)
    still = track.station_track("SKFC", -17.0, 64.0, *_series(seed=4), ONSET, PRE)
    assert fast.recent is not None
    tracks = [dataclasses.replace(tr, colour_recent=True, colour=c, shown=s)
              for tr, c, s in ((fast, "blue", True), (other, "red", True),
                               (still, "green", False))]  # fmt: skip
    # SVIN's recent rate made noise-level: no arrow, no rate line
    r = tracks[1].recent
    assert r is not None
    tracks[1] = dataclasses.replace(tracks[1], recent=dataclasses.replace(
        r, sigma_north=1e4, sigma_east=1e4))  # fmt: skip
    lines = track.legend_entries(tracks, ONSET, 14)
    colours = [c for _, c in lines]
    assert colours[0] == "blue" and "SVIE last" in lines[0][0]
    assert not any("SVIN last" in t for t, _ in lines)
    # then the mean velocities since the onset (black arrows, BGÓ
    # 2026-11-17), then the grey displacement lines
    means = [t for t, c in lines if c == track.SINCE_MEAN_COLOR]
    assert len(means) == 1  # one line for every station (BGÓ 2026-11-17)
    assert means[0].startswith("since ") and "SVIE" in means[0] and "mm/d" in means[0]
    rest = lines[1 + len(means) :]
    assert [c for _, c in rest] == [track.SINCE_GREY, track.SINCE_GREY]
    assert [t.split()[0] for t, _ in rest] == ["SVIE", "SVIN"]
    assert not any(t.startswith("SKFC") for t, _ in lines)


def test_arrow_scale_fits_the_frame() -> None:
    """An arrow (and its 1-σ ellipse) that would leave the map is shortened
    (BGÓ 2026-11-17: SVIE's 14-day arrow ran off the top), the monitoring
    look's reference is a round number of mm/d."""
    t, y = _series(move=(200.0, -120.0))
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    tr = dataclasses.replace(tr, colour_recent=True)
    rates = track.drawn_rates([tr])
    assert rates
    free, _ = track.arrow_scale_of([tr], 2.0)
    # the station 0.5 cm under the top edge of a 10 cm wide map
    w, e, s = -16.9, -16.7, 63.95
    width = 10.0
    k = width / math.radians(e - w)
    top = math.degrees(
        2 * math.atan(math.exp(track._mercator_y(64.0) + 0.5 / k)) - math.pi / 2
    )
    region = (w, e, s, top)
    fit, ref = track.arrow_scale_of([tr], 2.0, region=region, width_cm=width)
    assert fit < free
    for lon, lat, de, dn, sig in rates:
        room = track.frame_room_cm(lon, lat, de, dn, region, width)
        reach = (math.hypot(de, dn) + sig) * fit
        assert reach <= room - track.FRAME_MARGIN_CM + 1e-9 or (
            fit * max(math.hypot(r[2], r[3]) for r in rates)
            == pytest.approx(track.MIN_ARROW_CM)
        )
    assert track.per_day([tr])
    daily = ref / track.YEAR
    assert daily == pytest.approx(track.nice(daily))
    assert track.ref_label(ref, True).endswith(" mm/d")


def test_rate_text_units() -> None:
    assert track.rate_text(742.0, 95.0, daily=False) == "742 ± 95 mm/yr"
    assert track.rate_text(742.0, 95.0, daily=True) == "2.03 ± 0.26 mm/d"
    assert track.rate_text(-876.0, 212.0, daily=True, sign=True) == "-2.40 ± 0.58 mm/d"
    assert track.ref_label(365.25, True) == "1 mm/d"
    assert track.ref_label(100.0, False) == "100 mm/yr"


# --- the newest day's leverage (BGÓ 2026-11-27) -----------------------------


def test_holds_needs_the_rate_without_its_newest_day() -> None:
    assert track.holds((3.0, 1.0), (2.5, 1.0))
    assert not track.holds((3.0, 1.0), (0.5, 1.0))  # one day made it
    assert not track.holds((3.0, 1.0), (-2.5, 1.0))  # the other way without it
    assert track.holds((-3.0, 1.0), None)  # no leave-one-out: its own test
    assert not track.holds((1.5, 1.0), (5.0, 1.0))


def test_one_jump_on_the_newest_day_draws_no_recent_arrow() -> None:
    """A still station whose newest day jumps (23 Nov at SVIN/SVIE): the
    14-day rate may pass 2 σ, without that day it does not, so no arrow."""
    t, y = _series(seed=7, noise=0.5)
    y[:, -1] += 8.0
    tr = track.station_track("SVIE", -16.8, 64.0, t, y, ONSET, PRE)
    tr = dataclasses.replace(tr, colour_recent=True)
    assert tr.recent is not None and tr.recent_loo is not None
    assert tr.recent.speed > tr.recent_loo.speed
    assert not tr.recent_shown


def test_steady_recent_motion_still_draws_its_arrow() -> None:
    t, y = _series(move=(400.0, -300.0), seed=7, noise=0.5)
    tr = dataclasses.replace(
        track.station_track("SVIN", -16.8, 64.0, t, y, ONSET, PRE),
        colour_recent=True,
    )
    assert tr.recent_loo is not None and tr.recent_shown


def test_ne_corr_of_the_pre_onset_residuals() -> None:
    rng = np.random.default_rng(1)
    n = rng.normal(size=400)
    e = 0.5 * n + np.sqrt(1 - 0.25) * rng.normal(size=400)
    pre = np.ones(400, dtype=bool)
    assert track.ne_corr(np.vstack([n, e]), pre) == pytest.approx(0.5, abs=0.06)
    assert track.ne_corr(np.vstack([n, e]), pre & (np.arange(400) < 5)) == 0.0


def test_sigma_speed_takes_rho() -> None:
    """A NE rate's speed σ grows with positive ρ, a NW rate's shrinks."""
    ne = track.Rate(1.0, 1.0, 1.0, 1.0)
    assert ne.sigma_speed == pytest.approx(1.0)
    assert track.Rate(1.0, 1.0, 1.0, 1.0, 0.5).sigma_speed == pytest.approx(1.5**0.5)
    assert track.Rate(1.0, -1.0, 1.0, 1.0, 0.5).sigma_speed == pytest.approx(0.5**0.5)
    assert track.Rate(1.0, -1.0, 1.0, 1.0, 0.5).sigma_along(45.0) == pytest.approx(
        1.5**0.5
    )


def _moving(marker: str, move: tuple[float, float]) -> track.Track:
    t, y = _series(move=move, seed=7, noise=0.5)
    return dataclasses.replace(
        track.station_track(marker, -14.0, 65.26, t, y, ONSET, PRE),
        colour_recent=True,
    )


def test_recent_rules_withhold_an_arrow_off_downslope() -> None:
    """The SEY velocity map's 7-day tests on the 14-day arrow (BGÓ
    2026-12-02): an arrow more than the tolerance off downslope goes."""
    a, b = _moving("SEY1", (400.0, -300.0)), _moving("SEY2", (400.0, -300.0))
    assert a.recent_shown and b.recent is not None
    az = b.recent.azimuth
    out, notes = track.with_recent_rules(
        [a, b], {"SEY1": az, "SEY2": (az + 90.0) % 360.0}, 45.0, 1
    )  # fmt: skip
    assert out[0].recent_shown and not out[1].recent_shown
    assert "off downslope" in out[1].recent_veto and len(notes) == 1


def test_recent_rules_need_enough_stations_together() -> None:
    a, b = _moving("SEY1", (400.0, -300.0)), _moving("SEY2", (0.0, 0.0))
    assert a.recent_shown and not b.recent_shown
    out, notes = track.with_recent_rules([a, b], {}, None, 2)
    assert not any(tr.recent_shown for tr in out)
    assert "fewer than 2" in out[0].recent_veto and len(notes) == 1
    same, none = track.with_recent_rules([a, b], {}, None, 1)
    assert same[0].recent_shown and not none
    # a clear motion is shown alone (BGÓ 2026-12-02)
    assert a.recent is not None
    k = a.recent.speed / a.recent.sigma_speed
    alone, _ = track.with_recent_rules([a, b], {}, None, 2, alone_sigma=k * 0.5)
    assert alone[0].recent_shown
    weak, _ = track.with_recent_rules([a, b], {}, None, 2, alone_sigma=k * 2)
    assert not weak[0].recent_shown


def test_recent_rule_text_for_the_legend() -> None:
    from gps_plot import map as gmap

    args = argparse.Namespace(track_colours="recent", track_recent_downslope=45.0,
                              track_recent_coherent=2, track_recent_alone=None)  # fmt: skip
    assert gmap.recent_rule_text(args) == "downslope (±45°), 2+ stations together"
    args.track_recent_alone = 3.0
    assert gmap.recent_rule_text(args).endswith("together or one above 3 σ")
    args.track_colours = "since"
    assert gmap.recent_rule_text(args) == ""
