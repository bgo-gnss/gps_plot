"""rtk_tie: RTK within the day, tied to the daily positions."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gps_plot import rtk_tie as rt


def _daily(days: pd.DatetimeIndex, v: float) -> pd.DataFrame:
    x = np.arange(len(days), dtype=float) * v
    return pd.DataFrame({"N": x, "E": -x, "U": 0.0 * x}, index=days + rt.NOON)


def _hourly(
    start: str, hours: int, v_day: float, offset: float = 100.0
) -> pd.DataFrame:
    t = pd.date_range(start, periods=hours, freq="1h") + pd.Timedelta("1h")
    x = offset + v_day * ((t - pd.Timestamp(start)) / pd.Timedelta("1D")).to_numpy()
    return pd.DataFrame({"N": x, "E": -x, "U": 0.0 * x}, index=t.as_unit("ns"))


def test_day_medians_at_noon_and_need_hours() -> None:
    b = _hourly("2026-11-01", 24 * 3 + 5, 0.0)
    m = rt.day_medians(b)
    assert list(m.index) == [pd.Timestamp(f"2026-11-0{d} 12:00") for d in (1, 2, 3)]


def test_tie_follows_daily_and_adds_motion_after_the_last_day() -> None:
    days = pd.date_range("2026-11-01", periods=4, freq="1D")
    daily = _daily(days, 2.0)  # 2 mm/d in the frame
    b = _hourly("2026-11-01", 24 * 6, 2.0)  # the pair: same motion, other zero
    got = rt.tie(daily, b)
    assert got is not None
    s, newest = got
    assert newest == days[-1] + rt.NOON
    # between noons the tied series is the daily line (the RTK offset gone)
    np.testing.assert_allclose(s.loc["2026-11-02 12:00":"2026-11-04 12:00", "N"],
                               2.0 * ((s.loc["2026-11-02 12:00":"2026-11-04 12:00"].index
                                       - (days[0] + rt.NOON)) / pd.Timedelta("1D")), atol=0.2)  # fmt: skip
    # after the newest daily day: that day + the RTK change since (2 mm/d on)
    # (± the half hour by which end-labelled 1-h bins centre after noon)
    assert abs(s.loc["2026-11-06 12:00", "N"] - (6.0 + 2.0 * 2)) < 0.1


def test_rotate_along_motion() -> None:
    df = pd.DataFrame({"N": [0.0], "E": [1.0], "U": [2.0]})
    r = rt.rotate(df, 90.0)
    assert r["along"].iloc[0] == 1.0 and abs(r["across"].iloc[0]) < 1e-12
    assert r["U"].iloc[0] == 2.0


def test_zeroed_needs_three_solutions() -> None:
    days = pd.DatetimeIndex(["2026-09-01", "2026-09-20", "2026-09-21", "2026-09-22"])
    df = pd.DataFrame({"N": [10.0, 0.0, 1.0, 2.0], "E": 0.0, "U": 0.0}, index=days)
    z = rt._zeroed(df, pd.Timestamp("2026-09-01"))
    assert z["N"].iloc[0] == 9.0  # zero = median(10, 0, 1), not the lone 10


def test_clip_to_main_range() -> None:
    main = pd.DataFrame({"N": [0.0, 10.0], "E": 0.0, "U": 0.0})
    other = pd.DataFrame({"N": [5.0, 100.0], "E": 0.0, "U": 0.0})
    got = rt._clip_to(main, other)
    assert got["N"].iloc[0] == 5.0 and np.isnan(got["N"].iloc[1])


def test_rtk_series_one_minute_and_hourly() -> None:
    t = pd.date_range("2026-11-01", "2026-11-12", freq="1min")
    rng = np.random.default_rng(0)
    y = rng.normal(0.0, 1.0, (3, t.size)) / 1000.0  # m, as the reader gives mm below
    y_mm = y * 1000.0

    def read(pair: str, a: object, b: object) -> object:
        keep = (t >= pd.Timestamp(a)) & (t <= pd.Timestamp(b))
        return t[keep].to_numpy(), y_mm[:, keep]

    start = pd.Timestamp("2026-11-11").to_pydatetime()
    end = pd.Timestamp("2026-11-12").to_pydatetime()
    one, hour = rt.rtk_series(read, "A-B", start, end)
    assert len(one) > 1000 and pd.Series(one.index).diff().median() == pd.Timedelta(
        "1min"
    )
    assert pd.Series(hour.index).diff().median() == pd.Timedelta("1h")
    assert one.index[0] >= pd.Timestamp(start) and list(one.columns) == list(rt.COMP)


def test_route_station_anchor_and_sign() -> None:
    assert rt._route("SVIN-SVIE", ["SVIN", "SVIE"]) == ("SVIN", "SVIE", 1.0)
    assert rt._route("svie-skfc", ["SVIN", "SVIE"]) == ("SVIE", "SKFC", 1.0)
    assert rt._route("SKFC-SVIE", ["SVIE"]) == ("SVIE", "SKFC", -1.0)
    with pytest.raises(ValueError, match="neither end"):
        rt._route("AAAA-BBBB", ["SVIN"])


def test_empirical_sigma_from_day_to_day_scatter() -> None:
    rng = np.random.default_rng(3)
    n = 400
    days = np.arange(738000, 738000 + n)
    v = pd.DataFrame({c: 0.05 * np.arange(n) + rng.normal(0, 2.0, n) for c in rt.COMP},
                     index=days)  # fmt: skip
    formal = pd.DataFrame({c: np.full(n, 0.5) for c in rt.COMP}, index=days)
    got = rt.empirical_sigma(v, formal)
    # 2 mm white noise behind a slow trend; the formal 0.5 mm scaled up to it
    assert all(abs(float(got[c].median()) - 2.0) < 0.3 for c in rt.COMP)
    few = rt.empirical_sigma(v.iloc[:5], formal.iloc[:5])
    assert (few == 0.5).all().all()  # too few days: formal kept


def test_onset_direction_of_the_movement_since() -> None:
    days = pd.date_range("2026-09-23", periods=40, freq="1D") + rt.NOON
    a = np.radians(305.0)
    x = np.linspace(0.0, 30.0, 40)
    v = pd.DataFrame({"N": x * np.cos(a), "E": x * np.sin(a), "U": 0.0}, index=days)
    sig = pd.DataFrame({"N": 1.0, "E": 1.0, "U": 3.0}, index=days)
    got = rt.onset_direction(v, sig, dt.date(2026, 9, 23))
    assert got is not None and abs(got - 305.0) < 0.5
    still = v * 0.0
    assert rt.onset_direction(still, sig, dt.date(2026, 9, 23)) is None


def test_line_sigma_ignores_slow_motion() -> None:
    t = pd.date_range("2026-11-01", periods=24 * 60 * 2, freq="1min")
    rng = np.random.default_rng(5)
    slow = np.linspace(0.0, 50.0, t.size)  # 25 mm/d
    df = pd.DataFrame({c: slow + rng.normal(0, 3.0, t.size) for c in rt.COMP}, index=t)
    got = rt.line_sigma(df, None, sub_day=True)
    assert np.all(np.abs(got - 3.0) < 0.4)


def test_figure_drops_an_empty_series() -> None:
    """A 6 h span after noon has no daily point: that series drops out
    instead of failing the figure."""
    import datetime as dt

    import matplotlib

    matplotlib.use("Agg")
    idx = pd.date_range("2026-11-12 12:00", periods=60, freq="1min")
    full = pd.DataFrame(np.ones((60, 3)), index=idx, columns=["n", "e", "u"])
    empty = full.iloc[:0]
    ser = [rt._series("RTK", full, None, None, "rtk"),
           rt._series("daily", empty, None, None, "daily")]  # fmt: skip
    fig = rt.figure(ser, ["line", "marked"], ["red", "red"], main="SVIN",
                         sub="test", start=pd.Timestamp(idx[0]), end=pd.Timestamp(idx[-1]),
                         last=idx[-1].to_pydatetime(), now=dt.datetime(2026, 11, 12, 13, 0),
                         rtk=True)  # fmt: skip
    assert fig is not None


def test_fit_line_recovers_the_slope_and_level() -> None:
    t = pd.date_range("2026-11-01", periods=48, freq="1h")
    x = np.arange(48) / 24.0
    df = pd.DataFrame({"N": 2.0 * x + 5.0, "E": -x, "U": np.nan}, index=t)
    got = rt.fit_line(df, t[0], t[-1])
    assert got is not None
    slope, mid, tc = got
    assert slope[:2] == pytest.approx([2.0, -1.0])
    assert np.isnan(slope[2])  # no Up values: no Up line
    at = (tc - t[0]) / pd.Timedelta(days=1)
    assert mid[0] == pytest.approx(2.0 * at + 5.0)
    assert rt.fit_line(df, t[-1], t[-1]) is None  # under three values


def test_read_rates(tmp_path) -> None:
    import json

    path = tmp_path / "r.json"
    path.write_text(json.dumps({"rovers": {"SVIN": {
        "pair": "SVIN-SKFC",
        "daily": {"window_days": 14, "end": "2026-11-11T11:59", "shown": True,
                  "speed": 1.0},
        "rtk": {"window_days": 0.25, "end": "2026-11-12T22:30", "shown": False,
                "speed": 2.0},
    }}}))  # fmt: skip
    got = rt.read_rates(str(path))
    assert got["SVIN"]["daily"] == rt.RateWindow(
        14.0, pd.Timestamp("2026-11-11 11:59"), True
    )
    assert got["SVIN"]["rtk"].days == 0.25 and not got["SVIN"]["rtk"].shown
    assert rt.read_rates(None) == {}


@pytest.mark.parametrize("shown", [True, False])
def test_rate_lines_draw_over_the_window(shown: bool) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1)
    for ax in axes:
        ax.set_ylim(-10, 10)
    t = pd.date_range("2026-11-10", periods=72, freq="1h")
    df = pd.DataFrame({"N": np.arange(72) / 24.0, "E": 0.0, "U": 0.0}, index=t)
    win = rt.RateWindow(1.0, t[-1], shown)
    rt.rate_lines(fig, [(df, win, "red", "SVIN")], t[0])
    lines = [ln for ln in axes[0].get_lines() if ln.get_color() == "red"]
    # below its test: no line (BGÓ 2026-12-02), the legend keeps the number
    assert len(lines) == (1 if shown else 0)
    assert all(ln.get_linestyle() == "-" for ln in lines)
    texts = [x.get_text() for x in axes[1].get_legend().get_texts()]  # middle panel
    assert any("SVIN 24 h: +1.00 mm/d" in x for x in texts)
    assert ("below its test" in texts[0]) is (not shown)
    assert axes[0].get_ylim() == (-10, 10)
    plt.close(fig)


def test_tick_labels_past_the_panel_edge_are_hidden() -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 6))
    axes = [fig.add_subplot(3, 1, i + 1) for i in range(3)]
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_xticks(
            [0.2, 5, 10], ["a long left label", "middle", "a long right label"]
        )
    rt.trim_tick_labels(fig)
    shown = [lab.get_text() for lab in axes[0].get_xticklabels() if lab.get_visible()]
    assert shown == ["middle"]


def test_every_figure_saves_at_one_width() -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 20))
    fig.add_subplot(1, 1, 1).text(
        1.2, 0.5, "far right", transform=fig.axes[0].transAxes
    )
    bb = rt.save_bbox(fig)
    assert (bb.x0, bb.x1) == rt.SAVE_X


def test_given_line_keeps_the_slope_and_fits_the_level() -> None:
    t = pd.date_range("2026-11-01", periods=48, freq="1h")
    x = np.arange(48) / 24.0
    df = pd.DataFrame({"N": 2.0 * x + 5.0, "E": -x + 1.0, "U": np.nan}, index=t)
    got = rt.given_line(df, t[0], t[-1], np.array([1.0, -1.0, 0.5]))
    assert got is not None
    slope, mid, tc = got
    assert list(slope) == [1.0, -1.0, 0.5]  # as given, not refitted
    at = (tc - t[0]) / pd.Timedelta(days=1)
    assert mid[1] == pytest.approx(-at + 1.0)  # the right slope: on the data
    assert mid[0] == pytest.approx(2.0 * at + 5.0)  # the level at the mean time
    assert np.isnan(mid[2])


def test_rotated_velocity_as_rotate() -> None:
    v = rt.rotated_velocity((1.0, 0.0, 2.0), 90.0)
    assert v == pytest.approx([0.0, -1.0, 2.0], abs=1e-12)
    df = pd.DataFrame({"N": [1.0], "E": [0.0], "U": [2.0]})
    assert rt.rotate(df, 90.0).iloc[0].to_numpy() == pytest.approx(v, abs=1e-12)
    assert list(rt.rotated_velocity((1.0, 2.0, 3.0), None)) == [1.0, 2.0, 3.0]


def test_read_rates_takes_the_polar_velocity(tmp_path) -> None:
    import json

    path = tmp_path / "r.json"
    path.write_text(json.dumps({"rovers": {"SVIN": {"rtk": {
        "window_days": 3, "end": "2026-11-13T00:30", "shown": True, "speed": 2.8,
        "neu_mm_per_day": [1.5, -2.3, None]}}}}))  # fmt: skip
    w = rt.read_rates(str(path))["SVIN"]["rtk"]
    assert w.neu is not None and w.neu[:2] == (1.5, -2.3) and np.isnan(w.neu[2])


# --- the red "no data" note (2026-11-16) -----------------------------------

NOW = dt.datetime(2026, 11, 16, 21, 32)


def test_silent_rtk_station_flagged_against_the_clock() -> None:
    # SVIE stopped at 13:00 and is the newest: comparing the stations with
    # each other alone never flagged it
    newest = {"SVIN": pd.Timestamp("2026-11-14 02:00"),
              "SVIE": pd.Timestamp("2026-11-16 13:00")}  # fmt: skip
    via = {"SVIN": "SVIN-SVIE", "SVIE": "SVIE-SKFC"}
    got = rt.silent_stations(newest, NOW, rtk=True, via=via)
    assert got == [("SVIN (via SVIN-SVIE)", newest["SVIN"]),
                   ("SVIE (via SVIE-SKFC)", newest["SVIE"])]  # fmt: skip
    assert rt.silence_text(got, NOW, rtk=True) == (
        "no data: SVIN (via SVIN-SVIE) since 14 Nov, "
        "SVIE (via SVIE-SKFC) since 16 Nov 13:00"
    )


def test_current_rtk_stations_not_flagged() -> None:
    newest = {"SVIN": pd.Timestamp("2026-11-16 22:00"),
              "SVIE": pd.Timestamp("2026-11-16 21:00")}  # fmt: skip
    assert rt.silent_stations(newest, NOW, rtk=True) == []


def test_rtk_station_a_day_behind_still_flagged() -> None:
    newest = {"A": pd.Timestamp("2026-11-16 22:00"),
              "B": pd.Timestamp("2026-11-15 21:00")}  # fmt: skip
    assert [s for s, _ in rt.silent_stations(newest, NOW, rtk=True)] == ["B"]


def test_daily_uses_the_title_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    from gps_plot import timesmatplt as tplt

    # current = through yesterday (15 Nov), as the title's green
    monkeypatch.setattr(
        tplt, "data_is_current", lambda last: last.date() >= dt.date(2026, 11, 15)
    )
    newest = {"SVIN": pd.Timestamp("2026-11-15 12:00"),
              "SVIE": pd.Timestamp("2026-11-14 12:00")}  # fmt: skip
    got = rt.silent_stations(newest, NOW, rtk=False, via={"SVIE": "SVIE-SKFC"})
    assert got == [("SVIE", newest["SVIE"])]  # daily labels carry no pair
    assert rt.silence_text(got, NOW, rtk=False) == "no data: SVIE since 14 Nov"


def test_no_stations_no_note() -> None:
    assert rt.silent_stations({}, NOW, rtk=True) == []


def test_rtk_since_takes_a_rolling_span() -> None:
    from gps_plot import rtk_tie

    assert rtk_tie.rolling_days("13d") == 13.0
    assert rtk_tie.rolling_days("2.5d") == 2.5
    assert rtk_tie.rolling_days("2026-11-01") is None


# --- each panel's own test (BGÓ 2026-11-27) ---------------------------------


def _win(**kw) -> rt.RateWindow:
    end = pd.Timestamp("2026-11-23 12:00")
    return rt.RateWindow(14.0, end, True, "", **kw)


def test_component_shown_tests_each_panel_alone() -> None:
    # SVIE 23 Nov: motion axis 335°, arrow toward 29°; across passes with
    # the newest day (0.37 > 2·0.13) but not without it
    win = _win(neu=(0.40, 0.22, -0.44), sigma=(0.10, 0.10, 0.30),
               loo=(0.32, 0.05, -0.25), loo_sigma=(0.10, 0.10, 0.28))  # fmt: skip
    along, across, up = rt.component_shown(win, 335.0)
    assert along and not across and not up


def test_component_shown_falls_back_to_the_arrow_test() -> None:
    assert rt.component_shown(_win(neu=(1.0, 0.0, 0.0)), 0.0) == [True] * 3
    assert rt.component_shown(_win(), None) == [True] * 3


def test_rotated_sigma() -> None:
    s = rt.rotated_sigma((1.0, 2.0, 3.0), 90.0)
    assert s == pytest.approx([2.0, 1.0, 3.0])
    assert list(rt.rotated_sigma((1.0, 2.0, 3.0), None)) == [1.0, 2.0, 3.0]


def test_rate_lines_skip_a_panel_below_its_own_test() -> None:
    """BGÓ 2026-12-02: a dashed line below its test still read as a
    velocity (the 14 d across lines at 0.8-1.4 sigma): none is drawn."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1)
    t = pd.date_range("2026-11-09 12:00", periods=15, freq="1D")
    df = pd.DataFrame({"N": np.arange(15.0), "E": 0.0, "U": 0.0}, index=t)
    win = rt.RateWindow(14.0, t[-1], True, "", (1.0, 0.1, 0.0),
                        (0.1, 0.1, 0.1), (1.0, 0.0, 0.0), (0.1, 0.1, 0.1))  # fmt: skip
    rt.rate_lines(fig, [(df, win, "red", "SVIN")], t[0])
    styles = [[ln.get_linestyle() for ln in ax.get_lines() if ln.get_color() == "red"]
              for ax in axes]  # fmt: skip
    assert styles == [["-"], [], []]
    plt.close(fig)


def test_read_rates_takes_the_sigmas(tmp_path) -> None:
    import json

    path = tmp_path / "r.json"
    path.write_text(json.dumps({"rovers": {"SVIE": {"daily": {
        "window_days": 14, "end": "2026-11-23T12:00", "shown": True, "speed": 0.46,
        "neu_mm_per_day": [0.4, 0.22, -0.43],
        "neu_sigma_mm_per_day": [0.1, 0.1, None],
        "neu_loo_mm_per_day": [0.3, 0.05, -0.2],
        "neu_loo_sigma_mm_per_day": [0.1, 0.1, 0.3]}}}}))  # fmt: skip
    w = rt.read_rates(str(path))["SVIE"]["daily"]
    assert w.sigma is not None and w.sigma[:2] == (0.1, 0.1) and np.isnan(w.sigma[2])
    assert w.loo == (0.3, 0.05, -0.2) and w.loo_sigma == (0.1, 0.1, 0.3)


def test_a_drawn_rate_line_has_a_solid_edge() -> None:
    """Only a passing panel gets a line: a black edge under the colour."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1)
    t = pd.date_range("2026-11-09 12:00", periods=15, freq="1D")
    df = pd.DataFrame({"N": np.arange(15.0), "E": 0.0, "U": 0.0}, index=t)
    win = rt.RateWindow(14.0, t[-1], True, "", (1.0, 0.1, 0.0),
                        (0.1, 0.1, 0.1), (1.0, 0.0, 0.0), (0.1, 0.1, 0.1))  # fmt: skip
    rt.rate_lines(fig, [(df, win, "red", "SVIN")], t[0])
    edge, line = axes[0].get_lines()
    assert edge.get_color() == "k" and line.get_color() == "red"
    assert edge.get_linestyle() == "-" and line.get_linestyle() == "-"
    assert axes[1].get_lines() == [] and axes[2].get_lines() == []
    plt.close(fig)


def test_rotated_sigma_takes_the_ne_correlation() -> None:
    """Positive ρ widens σ toward NE/SW and narrows it toward NW/SE: on
    SVIN's 308° axis the motion σ shrinks and the across σ grows."""
    flat = rt.rotated_sigma((1.0, 1.0, 1.0), 308.0)
    corr = rt.rotated_sigma((1.0, 1.0, 1.0), 308.0, 0.46)
    assert corr[0] < flat[0] and corr[1] > flat[1] and corr[2] == flat[2]
    # unit σ on both: var = 1 ± ρ·sin(2a)
    s2a = np.sin(np.radians(2 * 308.0))
    assert corr[0] ** 2 == pytest.approx(1 + 0.46 * s2a)
    assert corr[1] ** 2 == pytest.approx(1 - 0.46 * s2a)


def test_component_shown_uses_the_files_correlation() -> None:
    """SVIN on 2026-11-27: motion 2.1 σ with ρ = 0 (dashed), 2.8 σ with the
    pre-onset ρ = 0.46 (solid); across falls further below its test."""
    t = pd.Timestamp("2026-11-27 12:00")
    neu, sig = (0.6045, -0.1283, -0.7909), (0.1974, 0.2324, 0.5806)
    loo, lsig = (0.6582, -0.0635, -1.1517), (0.2207, 0.2599, 0.6492)
    flat = rt.RateWindow(14.0, t, True, "", neu, sig, loo, lsig)
    corr = rt.RateWindow(14.0, t, True, "", neu, sig, loo, lsig, 0.46)
    assert rt.component_shown(flat, 308.0)[:2] == [False, False]
    assert rt.component_shown(corr, 308.0)[:2] == [True, False]


def test_read_rates_takes_the_correlation(tmp_path) -> None:
    import json

    path = tmp_path / "r.json"
    win = {"window_days": 14, "end": "2026-11-27T12:00", "shown": True,
           "speed": 0.6, "neu_mm_per_day": [0.6, -0.1, -0.8],
           "neu_sigma_mm_per_day": [0.2, 0.2, 0.6]}  # fmt: skip
    path.write_text(json.dumps({"rovers": {
        "SVIN": {"daily": {**win, "ne_corr": 0.46}},
        "SVIE": {"daily": win}}}))  # fmt: skip
    got = rt.read_rates(str(path))
    assert got["SVIN"]["daily"].rho == 0.46
    assert got["SVIE"]["daily"].rho == 0.0  # an old file: no correlation
