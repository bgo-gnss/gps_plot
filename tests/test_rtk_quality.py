"""gps_plot.rtk_quality: levels, the closure, the reference's common motion
and the status document (no files, network or databases)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from gps_plot import rtk_quality as q


def _hours(
    start: str, n: int, *, fix: float = 0.95, neu=(0.0, 0.0, 0.0)
) -> pd.DataFrame:
    t = pd.date_range(start, periods=n, freq="h")
    return pd.DataFrame(
        {"n": neu[0], "e": neu[1], "u": neu[2], "epochs": 3600, "fix": fix,
         "single": 0.0, "ns": 10, "age_max": 5.0, "ratio": 10.0},
        index=t,
    )  # fmt: skip


def test_levels() -> None:
    assert q.below(0.2, q.FIX_LONG) == "red"
    assert q.below(0.4, q.FIX_LONG) == "yellow"
    assert q.below(0.6, q.FIX_LONG) == "green"
    assert q.above(25.0, q.CLOSURE_H) == "red"
    assert q.above(None, q.CLOSURE_H) == "grey"
    assert q.kp_level(5.0) == "red" and q.kp_level(4.33) == "yellow"
    assert q.worst(["grey", "green", "yellow"]) == "yellow"
    assert q.worst(["grey"]) == "grey"


def test_unreliable_share_rises_with_kp() -> None:
    assert q.unreliable_share(1.0) == (0.32, 0.25)
    assert q.unreliable_share(4.33) == (0.58, 0.89)


def test_hourly_counts_fix_single_and_age() -> None:
    t = pd.date_range("2026-12-14", periods=7200, freq="s")
    df = pd.DataFrame(
        {"n": 1.0, "e": 2.0, "u": 3.0, "q": np.r_[np.ones(1800), np.full(1800, 2),
         np.ones(3600)], "ns": 9, "age": np.r_[np.full(7199, 5.0), 400.0], "ratio": 3.0},
        index=t,
    )  # fmt: skip
    h = q.hourly(df)
    assert list(h["fix"]) == [0.5, 1.0]
    assert list(h["age_max"]) == [5.0, 400.0]
    assert list(h["epochs"]) == [3600, 3600]


def test_closure_is_zero_for_real_motion() -> None:
    # SVIN moves 5 mm/h north: SVIN-SKFC and SVIN-SVIE both carry it
    a = _hours("2026-12-14", 24)
    a["n"] = np.arange(24) * 0.005
    b = _hours("2026-12-14", 24)
    c = a.copy()
    assert q.closure(a, b, c)["h"].abs().max() < 1e-9


def test_closure_shows_an_error_on_one_pair() -> None:
    a, b, c = (_hours("2026-12-14", 24) for _ in range(3))
    b.loc[b.index[10], "e"] = 0.02  # 20 mm off on SVIE-SKFC only
    cl = q.closure(a, b, c)
    assert cl["h"].iloc[10] > 19 and cl["h"].drop(cl.index[10]).max() < 1e-9


def test_common_motion_sees_a_shift_at_the_reference() -> None:
    a, b = _hours("2026-12-10", 96), _hours("2026-12-10", 96)
    for p in (a, b):
        p.loc[p.index[-1], "n"] = 0.025  # the reference moved: both pairs alike
    cm = q.common_motion([a, b])
    assert abs(cm["h"].iloc[-1] - 25.0) < 1e-6


def test_build_flags_the_long_pairs_not_the_short_one() -> None:
    now = dt.datetime(2026, 12, 14, 5, 30)
    hours = {
        "A-REF": _hours("2026-12-12", 53, fix=0.05),
        "B-REF": _hours("2026-12-12", 53, fix=0.1),
        "A-B": _hours("2026-12-12", 53, fix=0.05),  # short: low fix is harmless
    }
    setup = q.Setup(area="x", long_pairs=("A-REF", "B-REF"), short_pairs=("A-B",),
                    triangles=(("A-REF", "B-REF", "A-B"),), reference="REF")  # fmt: skip
    kp = pd.DataFrame(
        {"kp": [2.0, 5.33], "kind": ["observed", "predicted"]},
        index=pd.to_datetime(["2026-12-14 03:00", "2026-12-14 09:00"]),
    )
    doc = q.build(setup, hours, {"kp": kp}, None, None, None, now, {}, days=1)
    by = {p["pair"]: p for p in doc["state"]["pairs"]}
    assert by["A-REF"]["level"] == "red" and by["A-B"]["level"] == "green"
    assert doc["state"]["level"] == "red"
    assert doc["state"]["level_long"] == "red"
    assert doc["state"]["level_short"] == "green"
    assert doc["forecast"]["level_24h"] == "red"
    assert doc["forecast"]["unreliable_24h"] == [0.58, 0.89]
    assert doc["kind"] == "quality" and doc["schema"] == 1
    assert len(doc["series"]["hours"]) == 24


def test_a_pair_without_the_last_hour_is_red() -> None:
    now = dt.datetime(2026, 12, 14, 12, 30)
    setup = q.Setup(area="x", long_pairs=("A-REF",))
    doc = q.build(setup, {"A-REF": _hours("2026-12-14", 6)}, {}, None, None, None,
                  now, {}, days=1)  # fmt: skip
    assert doc["state"]["pairs"][0]["level"] == "red"


def test_voltage_is_grey_until_calibrated() -> None:
    now = dt.datetime(2026, 12, 14, 12, 30)
    t = pd.date_range("2026-12-10", "2026-12-14 11:00", freq="h")
    health = {"S": pd.DataFrame({"voltage": 11.2}, index=t)}
    for floors, want in (({}, "grey"), ({"S": (11.5, 12.0)}, "red")):
        setup = q.Setup(area="x", long_pairs=(), stations=("S",), voltage_floor=floors)
        doc = q.build(setup, {}, {}, health, None, None, now, {}, days=1)
        assert doc["state"]["stations"][0]["voltage_level"] == want


def test_parse_noaa_kp() -> None:
    doc = [
        {"time_tag": "2026-12-14T00:00:00", "kp": 2.67, "observed": "observed"},
        {"time_tag": "2026-12-14T03:00:00", "kp": 4.0, "observed": "predicted"},
    ]
    kp = q.parse_noaa_kp(doc)
    assert list(kp["kp"]) == [2.67, 4.0] and kp["kind"].iloc[1] == "predicted"


def test_common_motion_keeps_hours_a_new_pair_lacks() -> None:
    a, b = _hours("2026-12-10", 96), _hours("2026-12-10", 96)
    new = _hours("2026-12-13", 24)  # joined the network a day ago
    cm = q.common_motion([a, b, new])
    assert cm.index[0] < pd.Timestamp("2026-12-13")


def test_one_pair_in_float_is_not_the_reference_moving() -> None:
    a, b = _hours("2026-12-10", 96), _hours("2026-12-10", 96)
    c = _hours("2026-12-10", 96)
    c.loc[c.index[-1], ["n", "fix"]] = [0.14, 0.0]  # 140 mm off, unfixed
    cm = q.common_motion([a, b, c])
    assert cm["h"].iloc[-1] < 1e-6


def test_daily_state_flags_icing_yellow_and_snow_red() -> None:
    idx = pd.date_range("2026-12-10", periods=4, freq="D")
    stats = pd.DataFrame({"rms": 10.0, "num": 25000}, index=idx)
    ratio = pd.Series([1.2, 1.3, 2.4, 2.6], index=idx)
    now = pd.Timestamp("2026-12-15 10:00")
    base = {"stats": stats, "ratio": ratio, "icing": set(), "snow": set()}
    last = idx[-1].date()
    rows, ser = q._daily_state(
        {"A": base, "B": base | {"icing": {last}}, "C": base | {"snow": {last}}}, now
    )
    by = {r["station"]: r for r in rows}
    assert by["A"]["level"] == "green"  # a high ratio alone is shown, not levelled
    assert by["B"]["level"] == "yellow" and by["B"]["note"] == "ísing grunuð"
    assert by["C"]["level"] == "red" and by["C"]["note"] == "snjór á loftneti"
    assert ser["dates"][-1] == "2026-12-13" and ser["icing"]["B"][-1] is True


def test_old_daily_solutions_are_yellow() -> None:
    idx = pd.date_range("2026-12-01", periods=3, freq="D")
    d = {"stats": pd.DataFrame({"rms": 10.0, "num": 1}, index=idx),
         "ratio": pd.Series(1.0, index=idx), "icing": set(), "snow": set()}  # fmt: skip
    rows, _ = q._daily_state({"A": d}, pd.Timestamp("2026-12-15 10:00"))
    assert rows[0]["level"] == "yellow" and rows[0]["age_days"] == 12
