"""plots.yaml expansion: areas, events, runs, overrides, publish gate."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from gps_plot import plot_gps_timeseries as driver
from gps_plot import products

AREAS_DOC: dict[str, Any] = {
    "category_labels": {"volcanic": "x"},
    "volcanic_areas": {
        "reykjanesskagi": {"cdn": "reykjanes", "stations": ["SENG", "ELDC  # x"]},
        "hengill": {"cdn": "hengill", "stations": ["OLKE"]},
        "nocdn": {"stations": ["AAAA"]},
    },
    "regional_areas": {"reykjanes": {"cdn": "reykjanes", "stations": ["SENG", "KRIV"]}},
}
EVENTS: list[dict[str, Any]] = [
    {"region": "reykjanes", "kind": "eruption", "onset": dt.date(2021, 3, 19)},
    {"region": "reykjanes", "kind": "dike", "onset": "2021-02-24"},
    {"region": "reykjanes", "kind": "unknown", "onset": "2021-01-01"},
    {"region": "hekla", "kind": "eruption", "onset": "2000-02-26"},
]
CFG: dict[str, Any] = {
    "defaults": {"frame": "itrf14", "save": "png", "legacy_names": True},
    "products": {
        "standard": {
            "stations": "active",
            "dir": "timeseries/graphs/standard_24h",
            "runs": [{"ref": "plate", "special": ["90d", "year"], "publish": True}],
        },
        "areas": {
            "stations": "area",
            "dir": "locations/volcanos/{cdn}/graphs/24h",
            "events": "catalog",
            "runs": [
                {"ref": "plate", "special": ["90d"], "ylim": 20, "publish": True},
                {"session": "8h", "special": ["90d"], "fixedstart": False},
            ],
            "overrides": {"reykjanes": {"ylim": 15, "fixedstart": ["2023-11-12"]}},
        },
    },
}


def test_area_table_merges_members_by_cdn_slug() -> None:
    table = products.area_table(AREAS_DOC)
    assert sorted(table) == ["hengill", "reykjanes"]
    assert table["reykjanes"]["stations"] == ["SENG", "ELDC", "KRIV"]


def test_event_specs_by_region_and_kind() -> None:
    assert products.event_specs(EVENTS, ["reykjanes"]) == ["20210224,b", "20210319,r"]


def test_expand_jobs_dirs_publish_and_overrides() -> None:
    jobs = products.expand(CFG, areas=products.area_table(AREAS_DOC), events=EVENTS)
    std = [j for j in jobs if j.product == "standard"]
    assert len(std) == 1 and std[0].stations == ("active",) and std[0].publish
    assert "90d,year" in std[0].argv
    rey = [j for j in jobs if j.area == "reykjanes"]
    # plate 90d + plate fixedstart (override) + 8h (opted out of fixedstart)
    assert len(rey) == 3
    assert rey[0].out_dir == "locations/volcanos/reykjanes/graphs/24h"
    assert rey[0].argv[rey[0].argv.index("--ylim") + 1] == "15"
    assert "-s" in rey[1].argv and "20231112" in rey[1].argv
    assert rey[2].publish is False and "-s" not in rey[2].argv
    assert "20210319,r" in rey[0].argv
    hen = [j for j in jobs if j.area == "hengill"]
    assert "--events" not in hen[0].argv
    assert hen[0].argv[hen[0].argv.index("--ylim") + 1] == "20"


def test_expand_filters_product_and_area() -> None:
    areas = products.area_table(AREAS_DOC)
    only = products.expand(CFG, areas=areas, area="hengill")
    assert {j.area for j in only} == {"hengill"}
    assert all(
        j.product == "standard"
        for j in products.expand(CFG, areas=areas, product="standard")
    )


def test_expand_takes_several_products_and_refuses_unknown_ones() -> None:
    areas = products.area_table(AREAS_DOC)
    both = products.expand(CFG, areas=areas, product=["standard", "areas"])
    assert {j.product for j in both} == {"standard", "areas"}
    with pytest.raises(ValueError, match="no product stacks"):
        products.expand(CFG, areas=areas, product=["standard", "stacks"])


def test_product_option_splits_a_comma_list() -> None:
    from gps_plot.cli import run as run_cli

    assert run_cli._names(None) is None
    assert run_cli._names("baselines, stacks,") == ["baselines", "stacks"]


def test_expand_takes_several_areas_and_refuses_unknown_ones() -> None:
    areas = products.area_table(AREAS_DOC)
    both = products.expand(CFG, areas=areas, area=["hengill", "reykjanes"])
    assert {j.area for j in both} == {"hengill", "reykjanes"}
    with pytest.raises(ValueError, match="no area askja"):
        products.expand(CFG, areas=areas, area=["hengill", "askja"])


def test_run_argv_refuses_unknown_keys_and_empty_runs() -> None:
    with pytest.raises(ValueError, match="unknown"):
        products.run_argv({"special": ["90d"], "colour": "red"}, {})
    with pytest.raises(ValueError, match="special"):
        products.run_argv({"ref": "plate"}, {})


def test_run_refuses_an_unknown_prepare_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaml

    from gps_plot.cli import run as run_cli

    plots = tmp_path / "plots.yaml"
    plots.write_text(yaml.safe_dump({**CFG, "prepare": ["network_days", "bogus"]}))
    for name in ("station_areas.yaml", "events.yaml"):
        (tmp_path / name).write_text(
            yaml.safe_dump(AREAS_DOC if "areas" in name else {"events": []})
        )
    monkeypatch.setattr(
        driver,
        "_load_config",
        lambda: type("C", (), {"config_path": str(tmp_path)})(),
    )
    assert run_cli.run("gpsplot run", [str(plots), "--dry-run"]) == 2
    assert "bogus" in capsys.readouterr().out


def test_dry_run_lists_the_prepare_steps_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaml

    from gps_plot.cli import run as run_cli

    plots = tmp_path / "plots.yaml"
    plots.write_text(yaml.safe_dump({**CFG, "prepare": ["network_days"]}))
    for name in ("station_areas.yaml", "events.yaml"):
        (tmp_path / name).write_text(
            yaml.safe_dump(AREAS_DOC if "areas" in name else {"events": []})
        )
    monkeypatch.setattr(
        driver,
        "_load_config",
        lambda: type("C", (), {"config_path": str(tmp_path)})(),
    )
    called: list[object] = []

    def prepare(w: object) -> int:
        called.append(w)
        return 0

    monkeypatch.setitem(run_cli.PREPARE_STEPS, "network_days", prepare)
    assert run_cli.run("gpsplot run", [str(plots), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert (
        out.startswith("prepare: network_days") and not called
    )  # dry run: listed, not run
    assert run_cli.run("gpsplot run", [str(plots), "--dry-run", "--no-prepare"]) == 0
    assert "prepare:" not in capsys.readouterr().out


def test_args_are_appended_general_to_specific() -> None:
    cfg: dict[str, Any] = {
        "defaults": {"args": ["--traceback"]},
        "products": {
            "areas": {
                "stations": "area",
                "dir": "a/{cdn}",
                "args": "--show-icing --outlier-sigma 4",
                "runs": [
                    {
                        "ref": "detrend",
                        "special": ["90d"],
                        "args": ["--outlier-sigma 3", "--show-outliers"],
                    }
                ],
                "overrides": {"reykjanes": {"args": ["--outlier-sigma", "2.5"]}},
            }
        },
    }
    jobs = products.expand(cfg, areas=products.area_table(AREAS_DOC))
    rey = next(j for j in jobs if j.area == "reykjanes").argv
    tail = rey[rey.index("--traceback") : rey.index("--special")]
    assert tail == (
        "--traceback",
        "--show-icing",
        "--outlier-sigma",
        "4",
        "--outlier-sigma",
        "3",
        "--show-outliers",
        "--outlier-sigma",
        "2.5",
    )
    hen = next(j for j in jobs if j.area == "hengill").argv
    assert hen[hen.index("--show-outliers") - 1] == "3"  # no override there


@pytest.mark.parametrize("bad", [["-d", "/tmp"], "--figDir=/tmp", ["--special 90d"]])
def test_args_refuse_runner_owned_options(bad: object) -> None:
    with pytest.raises(ValueError, match="not allowed"):
        products.run_argv({"special": ["90d"], "args": bad}, {})


def test_args_must_be_a_string_or_list() -> None:
    with pytest.raises(ValueError, match="string or a list"):
        products.extra_args({"outlier_sigma": 3.5})


def _run_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any]
) -> int:
    import yaml

    from gps_plot.cli import run as run_cli

    plots = tmp_path / "plots.yaml"
    plots.write_text(yaml.safe_dump(cfg))
    for name in ("station_areas.yaml", "events.yaml"):
        (tmp_path / name).write_text(
            yaml.safe_dump(AREAS_DOC if "areas" in name else {"events": []})
        )
    monkeypatch.setattr(
        driver,
        "_load_config",
        lambda: type("C", (), {"config_path": str(tmp_path)})(),
    )
    return run_cli.run("gpsplot run", [str(plots), "--dry-run"])


def test_run_refuses_an_unknown_ts_option_before_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg: dict[str, Any] = {
        **CFG,
        "defaults": {**CFG["defaults"], "args": ["--no-such-flag"]},
    }
    assert _run_cli(tmp_path, monkeypatch, cfg) == 2
    out = capsys.readouterr().out
    assert "nothing run" in out and "--no-such-flag" in out


def test_run_reports_a_refused_args_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg: dict[str, Any] = {**CFG, "defaults": {**CFG["defaults"], "args": ["-j", "4"]}}
    assert _run_cli(tmp_path, monkeypatch, cfg) == 2
    assert "gpsplot run -j" in capsys.readouterr().out


def test_select_stations_narrows_each_job_and_reports_the_unused() -> None:
    jobs = products.expand(CFG, areas=products.area_table(AREAS_DOC))
    kept, unused = products.select_stations(
        jobs, ["kriv", "OLKE", "ZZZZ"], {"active": ["OLKE"], "all": None}
    )
    by = {(j.product, j.area): j.stations for j in kept}
    assert by[("standard", None)] == ("OLKE",)  # active matched via keywords
    assert by[("areas", "reykjanes")] == ("KRIV",)
    assert by[("areas", "hengill")] == ("OLKE",)
    assert unused == ["ZZZZ"]
    # every run of an area keeps its jobs (fixedstart included)
    assert sum(j.area == "reykjanes" for j in kept) == sum(
        j.area == "reykjanes" for j in jobs
    )


def test_select_stations_drops_jobs_without_a_wanted_station() -> None:
    jobs = products.expand(CFG, areas=products.area_table(AREAS_DOC))
    kept, unused = products.select_stations(jobs, ["SENG"], {"active": []})
    assert {j.area for j in kept} == {"reykjanes"} and not unused


def test_run_takes_stations_and_a_plots_file_in_any_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaml

    from gps_plot.cli import run as run_cli

    plots = tmp_path / "plots.yaml"
    plots.write_text(yaml.safe_dump(CFG))
    for name in ("station_areas.yaml", "events.yaml"):
        (tmp_path / name).write_text(
            yaml.safe_dump(AREAS_DOC if "areas" in name else {"events": []})
        )
    monkeypatch.setattr(
        driver,
        "_load_config",
        lambda: type("C", (), {"config_path": str(tmp_path)})(),
    )
    monkeypatch.setattr(run_cli, "_active", lambda config: ["SENG"])
    argv = ["seng,kriv", str(plots), "--area", "reykjanes", "--dry-run"]
    assert run_cli.run("gpsplot run", argv) == 0
    out = capsys.readouterr().out
    assert "2 stations: SENG KRIV" in out and "ELDC" not in out
    assert run_cli.run("gpsplot run", [str(plots), "QQQQ", "--dry-run"]) == 1
    out = capsys.readouterr().out
    assert "left out: QQQQ" in out and "no jobs" in out


BL_AREAS_DOC: dict[str, Any] = {
    "category_roots": {"infrastructure": "voktun/landsvirkjun"},
    "volcanic_areas": {
        "reykjanesskagi": {
            "cdn": "reykjanes",
            "stations": ["SENG", "ELDC"],
            "baselines": ["SENG-ELDC", "skSH-ELDC  # x", "AUSV-ELDC", "SENG-AUSV"],
            "stacks": {
                "eldc": ["SENG-ELDC", "skSH-ELDC  # x", "AUSV-ELDC"],
                "ausv": ["ELDC-AUSV", "SENG-AUSV"],
            },
        },
    },
    "regional_areas": {"reykjanes": {"cdn": "reykjanes", "stations": ["KRIV"]}},
    "infrastructure_areas": {
        "vatnsfell": {
            "cdn": "vatnsfell",
            "stations": ["VFLN", "VFLS"],
            "baselines": ["VFLN-VFLS", "VFLS-BUDH", "VFLN-BUDH"],
            "stacks": {"budh": ["VFLS-BUDH", "VFLN-BUDH"]},
        },
    },
}
BL_CFG: dict[str, Any] = {
    "defaults": {"frame": "itrf14", "save": "png", "legacy_names": True},
    "products": {
        "baselines": {
            "stations": "area_baselines",
            "dir": "locations/{root}/{cdn}/graphs/baselines",
            "events": "catalog",
            "runs": [{"ref": "plate", "special": ["90d", "year"], "publish": True}],
            "overrides": {"reykjanes": {"fixedstart": ["2023-11-12"]}},
        },
        "stacks": {
            "stations": "area_stacks",
            "dir": "locations/{root}/{cdn}/graphs/baselines",
            "events": "catalog",
            "runs": [{"ref": "plate", "special": ["90d", "year"], "publish": True}],
        },
    },
}


def test_area_table_reads_baselines_stacks_and_the_category() -> None:
    table = products.area_table(BL_AREAS_DOC)
    rey = table["reykjanes"]
    assert rey["category"] == "volcanic"  # the first area of the slug
    assert rey["stations"] == ["SENG", "ELDC", "KRIV"]
    assert rey["baselines"] == ["SENG-ELDC", "SKSH-ELDC", "AUSV-ELDC", "SENG-AUSV"]
    assert rey["stacks"]["eldc"] == ["SENG-ELDC", "SKSH-ELDC", "AUSV-ELDC"]
    assert rey["stacks"]["ausv"] == ["ELDC-AUSV", "SENG-AUSV"]  # reversed: own fan
    assert rey["root"] == "volcanos"  # no category_roots entry
    assert table["vatnsfell"]["category"] == "infrastructure"
    assert table["vatnsfell"]["root"] == "voktun/landsvirkjun"


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (["SENG-ELD"], "not AAAA-BBBB"),
        (["SENG-SENG"], "itself"),
        (["SENG-ELDC", "ELDC-SENG"], "twice"),
        ("SENG-ELDC", "a list"),
        ({"g": ["SENG-ELDC"]}, "go under stacks"),
    ],
)
def test_area_baselines_refuse_malformed_lists(value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        products.area_baselines(value)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ({"g": ["SENG-ELDC"]}, "two or more"),
        ({"g": "SENG-ELDC"}, "a list"),
        (["SENG-ELDC", "AUSV-ELDC"], "mapping of groups"),
        ({"g": ["SENG-ELDC", "ELDC-SENG"]}, "twice"),
    ],
)
def test_area_stacks_refuse_malformed_groups(value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        products.area_stacks(value)


def test_same_slug_areas_merge_baselines_once_and_refuse_differing_stacks() -> None:
    doc: dict[str, Any] = {
        "volcanic_areas": {
            "a": {"cdn": "x", "baselines": ["AAAA-BBBB"], "stacks": {"g": ["AAAA-BBBB", "CCCC-BBBB"]}}
        },
        "regional_areas": {"b": {"cdn": "x", "baselines": ["BBBB-AAAA", "CCCC-BBBB"]}},
    }  # fmt: skip
    assert products.area_table(doc)["x"]["baselines"] == ["AAAA-BBBB", "CCCC-BBBB"]
    doc["regional_areas"]["b"]["stacks"] = {"g": ["CCCC-BBBB", "DDDD-BBBB"]}
    with pytest.raises(ValueError, match="differs"):
        products.area_table(doc)


def test_baseline_products_expand_to_ts_and_stack_jobs() -> None:
    jobs = products.expand(BL_CFG, areas=products.area_table(BL_AREAS_DOC))
    single = [j for j in jobs if j.product == "baselines"]
    assert {j.tool for j in single} == {"ts"}
    vfl = next(j for j in single if j.area == "vatnsfell")
    assert vfl.stations == ("VFLN-VFLS", "VFLS-BUDH", "VFLN-BUDH")
    assert vfl.out_dir == "locations/voktun/landsvirkjun/vatnsfell/graphs/baselines"
    assert "--skip-missing" in vfl.argv and "--special" in vfl.argv
    rey = [j for j in single if j.area == "reykjanes"]
    assert rey[0].out_dir == "locations/volcanos/reykjanes/graphs/baselines"
    assert len(rey) == 2  # the 90d,year job + the fixedstart override

    stacks = [j for j in jobs if j.product == "stacks"]
    assert {j.tool for j in stacks} == {"stack"}
    # one figure per group of 2+ pairs and period; vatnsfell's 1-pair group none
    assert sorted({(j.area, j.group) for j in stacks}) == [
        ("reykjanes", "ausv"),
        ("reykjanes", "eldc"),
        ("vatnsfell", "budh"),
    ]
    budh = [j for j in stacks if j.group == "budh"]
    assert [j.argv[j.argv.index("--special") + 1] for j in budh] == ["90d", "year"]
    argv = budh[0].argv
    assert argv[-2:] == ("--label", "budh")
    assert "--skip-missing" not in argv and "--legacy-names" not in argv
    # BL_AREAS_DOC has no events: the catalog lines are tested below
    assert not any("--events" in j.argv for j in stacks)
    assert budh[0].name == "stacks/vatnsfell/budh"


def test_stack_runs_refuse_the_ts_operational_preset() -> None:
    with pytest.raises(ValueError, match="operational"):
        products.run_argv({"special": ["90d"], "operational": True}, {}, tool="stack")


def test_select_stations_matches_baselines_by_an_end_and_keeps_stacks_whole() -> None:
    jobs = products.expand(BL_CFG, areas=products.area_table(BL_AREAS_DOC))
    kept, unused = products.select_stations(jobs, ["BUDH"])
    assert not unused
    single = next(j for j in kept if j.product == "baselines")
    assert single.stations == ("VFLS-BUDH", "VFLN-BUDH")
    stack = next(j for j in kept if j.product == "stacks")
    assert stack.group == "budh" and len(stack.stations) == 2
    kept, _ = products.select_stations(jobs, ["vfln-vfls"])
    assert [j.stations for j in kept] == [("VFLN-VFLS",)]  # in no stack


def test_dry_run_checks_stack_options_with_the_stack_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaml

    from gps_plot.cli import run as run_cli

    cfg: dict[str, Any] = {
        **BL_CFG,
        "products": {"stacks": BL_CFG["products"]["stacks"]},
    }
    plots = tmp_path / "plots.yaml"
    plots.write_text(yaml.safe_dump(cfg))
    (tmp_path / "station_areas.yaml").write_text(yaml.safe_dump(BL_AREAS_DOC))
    (tmp_path / "events.yaml").write_text(yaml.safe_dump({"events": []}))
    monkeypatch.setattr(
        driver,
        "_load_config",
        lambda: type("C", (), {"config_path": str(tmp_path)})(),
    )
    monkeypatch.setattr(run_cli, "_tool", _fake_tool(run_cli))
    assert run_cli.run("gpsplot run", [str(plots), "--dry-run"]) == 0
    assert "    stack --save png" in capsys.readouterr().out
    cfg["products"]["stacks"]["args"] = ["--skip-missing"]  # a ts-only flag
    plots.write_text(yaml.safe_dump(cfg))
    assert run_cli.run("gpsplot run", [str(plots), "--dry-run"]) == 2
    assert "--skip-missing" in capsys.readouterr().out


def _fake_tool(
    run_cli: ModuleType,
) -> Callable[..., tuple[Callable[..., int], argparse.ArgumentParser]]:
    """The real stack parser without the station-config lookup."""
    import argparse

    from gps_plot import stack

    def tool(
        name: str, config: Any, **kw: Any
    ) -> tuple[Callable[..., int], argparse.ArgumentParser]:
        assert name == "stack"
        parser = stack.build_parser(
            argparse.ArgumentParser(prog="gpsplot stack", **kw),
            config=type("C", (), {"getStationInfo": lambda self: []})(),
        )
        return stack.run, parser

    return tool


def test_stack_file_stem_uses_the_label() -> None:
    from gps_plot import stack

    assert stack.file_stem(["SEY1-SEYD", "SEY2-SEYD"]) == "stack_SEY1_SEYD_2"
    assert stack.file_stem(["SEY1-SEYD"], "seyd") == "stack_seyd"


def test_stack_groups_take_their_own_overrides_after_the_area() -> None:
    cfg: dict[str, Any] = {
        **BL_CFG,
        "products": {
            "stacks": {
                **BL_CFG["products"]["stacks"],
                "args": ["--offset 20"],
                "overrides": {
                    "reykjanes": {"args": ["--offset 30"]},
                    "reykjanes/eldc": {"args": ["--offset 10"], "special": ["90d"]},
                },
            }
        },
    }
    jobs = products.expand(cfg, areas=products.area_table(BL_AREAS_DOC))

    def offsets(group: str) -> list[list[str]]:
        return [
            [j.argv[i + 1] for i, a in enumerate(j.argv) if a == "--offset"]
            for j in jobs
            if j.group == group
        ]

    assert offsets("eldc") == [["20", "30", "10"]]  # 90d only, the group's last
    assert offsets("ausv") == [["20", "30"]] * 2
    assert offsets("budh") == [["20"]] * 2


@pytest.mark.parametrize(
    ("series", "label", "offset", "pos_id", "stem"),
    [
        # baselines only: the frame cancels -> no frame tag
        (
            ["SEY1-SEYD", "SEY2-SEYD"],
            "seyd",
            20,
            "imo.24hr_itrf14",
            "stack_seyd-plate-90d",
        ),
        # ... but an 8 h series is still another product
        (["SEY1-SEYD"], "seyd", 0, "imo.08hr_itrf20", "stack_seyd-plate-8h-90d"),
        # a station in the stack keeps the frame
        (
            ["SEY1-SEYD", "SEYD"],
            None,
            0,
            "imo.24hr_itrf14",
            "stack_SEY1_SEYD_2-plate-itrf2014-90d",
        ),
        # unlabelled stacks still name their offset
        (
            ["HOFN", "RHOF"],
            None,
            20,
            "imo.24hr_itrf14",
            "stack_HOFN_2-plate-offset20-itrf2014-90d",
        ),
    ],
)
def test_stack_output_stem(
    series: list[str], label: str | None, offset: float, pos_id: str, stem: str
) -> None:
    import datetime as _dt

    from gps_plot import stack

    day = _dt.datetime(2026, 1, 1)
    got = stack.output_stem(
        series,
        label=label,
        ref="plate",
        detrend_terms=None,
        view="raw",
        offset=offset,
        tType="POS",
        pos_id=pos_id,
        special="90d",
        first=day,
        last=day,
    )
    assert got == stem


def test_a_stacked_group_need_not_be_plotted_pair_by_pair() -> None:
    doc: dict[str, Any] = {
        "infrastructure_areas": {
            "vatnsfell": {
                "cdn": "vatnsfell",
                "baselines": ["VFLN-VFLS"],
                "stacks": {"budh": ["VFLS-BUDH", "VFLN-BUDH"]},
            }
        }
    }
    jobs = products.expand(BL_CFG, areas=products.area_table(doc))
    single = [j for j in jobs if j.product == "baselines"]
    assert [j.stations for j in single] == [("VFLN-VFLS",)]
    stacks = [j for j in jobs if j.product == "stacks"]
    assert {j.stations for j in stacks} == {("VFLS-BUDH", "VFLN-BUDH")}


def test_stale_baseline_plots_are_the_pairs_and_groups_no_longer_configured(
    tmp_path: Path,
) -> None:
    jobs = products.expand(BL_CFG, areas=products.area_table(BL_AREAS_DOC))
    folder = tmp_path / "locations/voktun/landsvirkjun/vatnsfell/graphs/baselines"
    folder.mkdir(parents=True)
    names = [
        "VFLN_VFLS-baseline-plate-90d.png",  # configured
        "VFLN_BUDH-baseline-plate-cleaned-empsig-year.png",  # configured
        "VFLN_XXXX-baseline-plate-90d.png",  # dropped pair
        "stack_budh-plate-full.png",  # configured group
        "stack_old-plate-90d.png",  # dropped group
        "notes.txt",  # not a plot of ours
    ]
    for n in names:
        (folder / n).touch()
    stale = products.stale_baseline_plots(jobs, jobs, tmp_path)
    assert sorted(f.name for f in stale) == [
        "VFLN_XXXX-baseline-plate-90d.png",
        "stack_old-plate-90d.png",
    ]


def test_a_filtered_run_judges_staleness_by_the_whole_config(tmp_path: Path) -> None:
    areas = products.area_table(BL_AREAS_DOC)
    configured = products.expand(BL_CFG, areas=areas)
    stacks_only = products.expand(
        BL_CFG, areas=areas, product="stacks", area="vatnsfell"
    )
    folder = tmp_path / "locations/voktun/landsvirkjun/vatnsfell/graphs/baselines"
    folder.mkdir(parents=True)
    (folder / "VFLN_VFLS-baseline-plate-90d.png").touch()  # the baselines product's
    assert products.stale_baseline_plots(stacks_only, configured, tmp_path) == []


MAP_CFG: dict[str, Any] = {
    "defaults": {"save": "pdf,png"},
    "products": {
        "svartsengi_velocity": {
            "tool": "map",
            "map": "velocity",
            "dir": "maps/svartsengi",
            "args": ["--region -22.72/-22.17/63.76/63.945", "--scale-ref 100"],
            "runs": [
                {"name": "ar-larett", "args": ["--last 365 --no-short-tier"]},
                {"name": "3man-lodrett", "args": "--last 91 --vertical",
                 "publish": True},
            ],
        },
    },
}  # fmt: skip


def test_map_products_expand_one_job_per_named_run() -> None:
    jobs = products.expand(MAP_CFG, areas={})
    assert [j.name for j in jobs] == [
        "svartsengi_velocity/ar-larett",
        "svartsengi_velocity/3man-lodrett",
    ]
    ar, three = jobs
    assert ar.tool == "map" and ar.kind == "velocity" and ar.stations == ()
    assert ar.argv == (
        "--save", "pdf,png", "--region", "-22.72/-22.17/63.76/63.945",
        "--scale-ref", "100", "--last", "365", "--no-short-tier",
        "--name", "ar-larett",
    )  # fmt: skip
    assert not ar.publish and three.publish
    assert ar.tool_argv("/out")[:2] == ["velocity", "--save"]
    assert ar.tool_argv("/out")[-2:] == ["-d", "/out"]
    # an area filter leaves the map products out
    assert products.expand(MAP_CFG, areas=products.area_table(AREAS_DOC),
                           area="reykjanes") == []  # fmt: skip


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"map": "slip"}, "map: one of"),
        ({"colour": "red"}, "unknown map key"),
        ({"runs": [{"args": "--last 7"}]}, "its own name"),
        ({"runs": [{"name": "a"}, {"name": "a"}]}, "its own name"),
        ({"runs": [{"name": "a", "special": ["90d"]}]}, "unknown key"),
        ({"runs": [{"name": "a", "args": "--name b"}]}, "--name is not allowed"),
        ({"args": ["-d /tmp"]}, "-d is not allowed"),
        ({"runs": []}, "needs runs"),
    ],
)
def test_map_products_refuse_bad_specs(change: dict[str, Any], match: str) -> None:
    spec = {**MAP_CFG["products"]["svartsengi_velocity"], **change}
    with pytest.raises(ValueError, match=match):
        products.expand({"products": {"m": spec}}, areas={})


def test_select_stations_keeps_a_listed_map_whole_and_drops_a_region_map() -> None:
    region_map = products.expand(MAP_CFG, areas={})[0]
    listed = products.Job("m", None, "d", ("SENG", "THOB"), (), False,
                          tool="map", kind="velocity")  # fmt: skip
    kept, unused = products.select_stations([region_map, listed], ["SENG"])
    assert kept == [listed] and unused == []


def test_dry_run_checks_map_options_with_the_map_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaml

    from gps_plot.cli import run as run_cli

    plots = tmp_path / "plots.yaml"
    plots.write_text(yaml.safe_dump(MAP_CFG))
    (tmp_path / "station_areas.yaml").write_text(yaml.safe_dump(AREAS_DOC))
    (tmp_path / "events.yaml").write_text(yaml.safe_dump({"events": []}))
    monkeypatch.setattr(
        driver,
        "_load_config",
        lambda: type("C", (), {"config_path": str(tmp_path)})(),
    )
    assert run_cli.run("gpsplot run", [str(plots), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "map velocity --save pdf,png --region -22.72" in out
    assert "those in the map's --region" in out
    MAP_CFG_BAD = yaml.safe_load(yaml.safe_dump(MAP_CFG))
    MAP_CFG_BAD["products"]["svartsengi_velocity"]["args"].append("--bogus 1")
    plots.write_text(yaml.safe_dump(MAP_CFG_BAD))
    assert run_cli.run("gpsplot run", [str(plots), "--dry-run"]) == 2
    assert "--bogus" in capsys.readouterr().out


def _check_spec(**change: object) -> dict[str, Any]:
    spec = {
        "tool": "map", "map": "velocity", "dir": "maps/svartsengi",
        "ts_stations": ["seng", "THOB"],
        "runs": [
            {"name": "sv-6man-3man-larett", "args": "--last 160 --last 91"},
            {"name": "sv-6man-3man-lodrett", "args": "--last 160 --last 91 --vertical"},
            {"name": "sv-3man-3man-larett", "args": "--last 182:91 --last 91",
             "publish": True},
        ],
    }  # fmt: skip
    return {**spec, **change}


def test_ts_stations_draw_the_map_windows_once_per_window_set() -> None:
    today = dt.date(2026, 10, 28)
    spec = _check_spec()
    maps = products.map_jobs("sv", {**spec, "ts_stations": []}, {"save": "png"})
    checks = products.map_ts_jobs("sv", spec, maps, {"save": "png"}, today=today)
    assert [j.group for j in checks] == [
        "sv-6man-3man-SENG", "sv-6man-3man-THOB",
        "sv-3man-3man-larett-SENG", "sv-3man-3man-larett-THOB",
    ]  # fmt: skip
    six = checks[0]
    assert six.tool == "ts" and six.stations == ("SENG",) and not six.publish
    assert six.out_dir == "maps/svartsengi/ts"
    assert six.argv == (
        "--save", "png", "--skip-missing", "-s", "20251212",  # twice the 160 days back
        "--ref", "detrend", "--detrend-terms", "periodic",  # the map's plate-periodic
        "--rate-last", "160", "--rate-last", "91", "--name", "sv-6man-3man-SENG",
    )  # fmt: skip
    assert checks[2].publish
    assert "--rate-last" in checks[2].argv and "182:91" in checks[2].argv
    # expand adds them after the maps
    assert len(products.expand({"products": {"sv": spec}}, areas={})) == 3 + 4


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"map": "deformation"}, "needs map: velocity"),
        ({"map": "station"}, "needs --track"),
        ({"runs": [{"name": "a", "args": "--ref pre-onset --last 9"}]}, "pre-onset"),
        ({"runs": [{"name": "a", "args": "--vertical"}]}, "--last/--window"),
    ],
)
def test_ts_stations_refuse_what_a_series_cannot_repeat(
    change: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        products.expand({"products": {"m": _check_spec(**change)}}, areas={})


def test_area_map_and_check_series_share_members_and_window_colors() -> None:
    spec = _check_spec(
        area="reykjanes",
        stations="area",
        ts_stations="area",
        ts_args=["--open-points"],
        runs=[
            {
                "name": "bb",
                "args": "--window 20180301:20230228 --last 365 "
                "--last 91 --window-colors black,blue,red --no-short-tier",
            }
        ],
    )
    jobs = products.map_jobs("bb", spec, {}, products.area_table(AREAS_DOC))
    assert jobs[0].stations == ("SENG", "ELDC", "KRIV")
    assert [j.stations for j in jobs[1:]] == [("SENG",), ("ELDC",), ("KRIV",)]
    for j in jobs[1:]:
        assert "--skip-missing" in j.argv
        assert "--rate-no-short-tier" in j.argv
        assert "--open-points" in j.argv
        assert j.argv[j.argv.index("--rate-colors") + 1] == "black,blue,red"
        assert "20180301:20230228" in j.argv
        assert [j.argv[i + 1] for i, v in enumerate(j.argv) if v == "--rate-last"] == [
            "365",
            "91",
        ]


def test_catalog_events_do_not_replace_display_markers() -> None:
    import copy
    from gps_plot.cli.common import resolve_events

    cfg = copy.deepcopy(CFG)
    cfg["products"]["areas"]["overrides"]["reykjanes"]["args"] = [
        "--events '20180301,gray,KISA approx. March 2018'"
    ]
    jobs = products.expand(
        cfg,
        areas=products.area_table(AREAS_DOC),
        events=EVENTS,
        product="areas",
        area="reykjanes",
    )
    for j in jobs:
        assert j.argv.count("--events") == 1
        args = driver.build_parser().parse_args([*j.stations, *j.argv])
        found = resolve_events(args)
        assert found["20180301"] == ["gray", "KISA approx. March 2018"]
        assert found["20210224"] == ["b"]


def test_ts_check_argv_closes_an_open_window_and_keeps_the_end() -> None:
    argv, days = products._ts_check_argv(
        "m", ("--window", "20260101:", "--ref", "plate", "-e", "20260131"),
        dt.date(2026, 10, 28),
    )  # fmt: skip
    assert argv == ["--ref", "plate", "-e", "20260131",
                    "--rate-window", "20260101:20260131"]  # fmt: skip
    assert days == 31


def test_stale_map_plots_are_files_no_run_writes(tmp_path: Path) -> None:
    jobs = products.expand({"products": {"sv": _check_spec()}}, areas={})
    folder = tmp_path / "maps/svartsengi"
    folder.mkdir(parents=True)
    (folder / "ts").mkdir()
    for stem in ("sv-6man-3man-larett", "sv-ar-3man-larett", "sv-6man-3man-SENG"):
        (folder / f"{stem}.png").write_text("x")
    for stem in ("sv-6man-3man-SENG", "sv-6man-3man-HS02"):
        (folder / "ts" / f"{stem}.png").write_text("x")
    (folder / "notes.txt").write_text("x")
    stale = products.stale_map_plots(jobs, jobs, tmp_path, min_age_days=0)
    assert [f.relative_to(folder).as_posix() for f in stale] == [
        "sv-6man-3man-SENG.png",  # a check series moved to ts/
        "sv-ar-3man-larett.png",
        "ts/sv-6man-3man-HS02.png",
    ]
    # a dir a time-series product also writes to is left alone
    ts = products.Job("graphs", None, "maps/svartsengi", ("SENG",), (), False)
    left = products.stale_map_plots(jobs, [*jobs, ts], tmp_path, min_age_days=0)
    assert [f.relative_to(folder).as_posix() for f in left] == [
        "ts/sv-6man-3man-HS02.png"
    ]


def test_stale_map_plots_spare_a_file_another_writer_keeps_fresh(
    tmp_path: Path,
) -> None:
    m = products.Job("m", None, "maps/rn", (), (), False, tool="map",
                     group="rn-map")  # fmt: skip
    folder = tmp_path / "maps/rn"
    folder.mkdir(parents=True)
    for stem in ("rn-map", "rn-rtk-12klst", "old-run"):
        (folder / f"{stem}.png").write_text("x")
    now = time.time()
    day = 86400.0
    os.utime(folder / "old-run.png", (now - 3 * day, now - 3 * day))
    os.utime(folder / "rn-rtk-12klst.png", (now - 600, now - 600))
    stale = products.stale_map_plots([m], [m], tmp_path, now=now)
    assert [f.name for f in stale] == ["old-run.png"]
    # the leftover of a dropped writer goes once it is old enough
    later = products.stale_map_plots([m], [m], tmp_path, now=now + 3 * day)
    assert [f.name for f in later] == ["old-run.png", "rn-rtk-12klst.png"]


def test_a_track_map_draws_its_own_series_and_keeps_them(tmp_path: Path) -> None:
    spec = {"tool": "map", "map": "station", "dir": "maps/sv",
            "stations": ["SVIE", "SKFC"], "ts_stations": ["svie", "SKFC"],
            "args": "--track some-event", "runs": [{"name": "sv-track"}]}  # fmt: skip
    (job,) = products.expand({"products": {"sv": spec}}, areas={})
    assert job.argv[-2:] == ("--track-series", "SVIE,SKFC")
    (tmp_path / "maps/sv/ts").mkdir(parents=True)
    for stem in ("sv-track-SVIE", "sv-track-SVIN"):
        (tmp_path / "maps/sv/ts" / f"{stem}.png").write_text("x")
    stale = products.stale_map_plots([job], [job], tmp_path, min_age_days=0)
    assert [f.name for f in stale] == ["sv-track-SVIN.png"]


def test_map_layers_and_gmt_from_plots_yaml() -> None:
    spec = {"tool": "map", "map": "station", "dir": "maps/x",
            "layers": ["volcanic", "rural"],
            "gmt": {"calderas": {"pen": "2p,red"}, "coast": {"A": "500/0/1"}},
            "gmt_config": {"MAP_FRAME_TYPE": "plain"},
            "runs": [{"name": "a", "layers": "roads",
                      "gmt": ["calderas:pen=3p,blue"]}]}  # fmt: skip
    cfg: dict[str, Any] = {
        "defaults": {"save": "png", "map_layers": ["towns"]},
        "products": {"x": spec},
    }
    (job,) = products.expand(cfg, areas={})
    argv = list(job.argv)
    assert next(t for t in argv if t.startswith("--layers=")) == "--layers=towns"
    layers = [t.removeprefix("--layers=") for t in argv if t.startswith("--layers=")]
    assert layers == ["towns", "volcanic,rural", "roads"]
    gmt = [argv[i + 1] for i, t in enumerate(argv) if t == "--gmt"]
    assert gmt == ["calderas:pen=2p,red", "coast:A=500/0/1", "calderas:pen=3p,blue"]
    assert "MAP_FRAME_TYPE=plain" in argv
    with pytest.raises(ValueError, match="gmt_config: a mapping"):
        products.expand({"products": {"x": {**spec, "gmt_config": ["X=1"]}}}, areas={})


def test_map_area_gives_dir_and_defaults_in_order() -> None:
    areas = products.area_table(
        {"category_roots": {"monitoring": "skridurogflod"},
         "monitoring_areas": {"svf": {"cdn": "svinafellsheidi", "stations": ["SVIE"]}},
         "volcanic_areas": {"rn": {"cdn": "reykjanes", "stations": ["SENG"]}}}
    )  # fmt: skip
    cfg: dict[str, Any] = {
        "defaults": {"save": "png", "map_layers": ["roads"]},
        "map_categories": {"monitoring": {"layers": ["volcanic", "rural"],
                                          "gmt_config": {"MAP_FRAME_TYPE": "plain"}}},
        "map_areas": {"svinafellsheidi": {"gmt": {"calderas": {"pen": "2p,red"}},
                                          "args": "--dem iceland"}},
        "products": {"svf": {"tool": "map", "map": "station", "area": "svinafellsheidi",
                             "layers": ["places"], "runs": [{"name": "a"}]}},
    }  # fmt: skip
    (job,) = products.expand(cfg, areas=areas)
    assert job.out_dir == "locations/skridurogflod/svinafellsheidi/maps"
    argv = list(job.argv)
    layers = [t.removeprefix("--layers=") for t in argv if t.startswith("--layers=")]
    assert layers == ["roads", "volcanic,rural", "places"]  # defaults→category→product
    assert "MAP_FRAME_TYPE=plain" in argv and "calderas:pen=2p,red" in argv
    assert argv[argv.index("--dem") + 1] == "iceland"
    # --area picks the area's maps
    assert products.expand(cfg, areas=areas, area="svinafellsheidi") == [job]
    assert products.expand(cfg, areas=areas, area="reykjanes") == []
    with pytest.raises(ValueError, match="no cdn slug"):
        products.expand({**cfg, "products": {"x": {**cfg["products"]["svf"],
                                                  "area": "nowhere"}}}, areas=areas)  # fmt: skip
    with pytest.raises(ValueError, match="unknown key"):
        products.expand({**cfg, "map_areas": {"svinafellsheidi": {"dir": "x"}}},
                        areas=areas)  # fmt: skip
    with pytest.raises(ValueError, match="needs dir: or area:"):
        products.expand({"products": {"x": {"tool": "map", "map": "station",
                                            "runs": [{"name": "a"}]}}}, areas=areas)  # fmt: skip


def test_map_captions_in_icelandic_from_the_options() -> None:
    today = dt.date(2026, 10, 28)
    assert products._windows_text(["--last", "160", "--last", "91"], today) == (
        "22.05.–28.10.2026 og 30.07.–28.10.2026"
    )
    assert products._windows_text(["--last", "182:91"], today) == "30.04.–29.07.2026"
    v = products.map_caption("velocity", ["--vertical", "--last", "7"], "Svartsengi")
    assert v.startswith("Svartsengi: lóðréttur hraði (mm/ár), ")
    events: list[dict[str, Any]] = [
        {"id": "svinafellsheidi-2026-09-landslide", "onset": dt.date(2026, 9, 23)}
    ]
    assert products.onset_text("svinafellsheidi", events) == "23.09.2026"
    assert products.onset_text("20260923") == "23.09.2026"
    t = products.map_caption("station", ["--track", "svinafellsheidi"], "Svf", events)
    assert t.startswith("Svf: daglegar stöður frá 23.09.2026")
    # the runner's view: every configured job's caption of the dirs it writes
    spec = {"tool": "map", "map": "station", "dir": "maps/x", "label": "X",
            "ts_stations": ["SVIE"], "args": "--track 20260923",
            "runs": [{"name": "a"}, {"name": "b", "caption": "Mín lýsing"}]}  # fmt: skip
    jobs = products.expand({"products": {"x": spec}}, areas={})
    caps = products.map_captions(jobs[:1], jobs)
    assert caps["maps/x"]["b"] == "Mín lýsing" and caps["maps/x"]["a"].startswith("X:")
    assert caps["maps/x/ts"]["a-SVIE"].startswith("SVIE: norður, austur og upp")


def test_track_captions_name_the_reference() -> None:
    argv = ["--track", "x", "--track-ref", "SKFC,SLEC,FAGC"]
    text = products.map_caption("station", argv, "Svf")
    assert " miðað við meðaltal SKFC, SLEC og FAGC," in text
    one = products.track_series_caption("SVIE", ["--track", "x", "--track-ref", "skfc"])
    assert one.startswith("SVIE: norður, austur og upp miðað við SKFC, leitni")
    assert "miðað" not in products.track_series_caption("SVIE", ["--track", "x"])
    keep = [*argv, "--track-trend", "keep"]
    assert "leitni fyrir atburðinn haldið" in products.map_caption(
        "station", keep, "Svf"
    )
    ts = products.track_series_caption("SVIE", keep)
    assert "árstíðasveifla fyrir x fjarlægð, leitni haldið" in ts
    raw = [*keep, "--track-seasonal", "keep"]
    assert "árstíðasveifla ekki fjarlægð" in products.map_caption("station", raw, "Svf")
    assert "ekkert fjarlægt nema núllpunktur" in products.track_series_caption(
        "SVIE", raw
    )


def test_run_product_and_area_take_lists_and_repeats() -> None:
    from gps_plot.cli import run as runcli

    p = runcli.build_parser("gpsplot run")
    a = p.parse_args(["--product", "a,b", "--product", "c", "--area", "x"])
    assert runcli._names(a.product) == ["a", "b", "c"]
    assert runcli._names(a.area) == ["x"]
    assert runcli._names(p.parse_args([]).product) is None


def test_update_pos_script_from_flag_or_plots_yaml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from gps_plot.cli import run as run_cli

    cfg: dict[str, Any] = {"update_pos": "~/x/update_pos.sh"}
    assert run_cli.update_script(None, cfg) is None
    assert run_cli.update_script("", cfg) == Path("~/x/update_pos.sh").expanduser()
    assert run_cli.update_script("/a/b.sh", cfg) == Path("/a/b.sh")
    # missing or failing: a warning, the run goes on
    assert not run_cli.update_pos(tmp_path / "none.sh", "gpsplot run")
    assert "not found" in capsys.readouterr().out
    bad = tmp_path / "bad.sh"
    bad.write_text("#!/bin/sh\nexit 3\n")
    bad.chmod(0o755)
    assert not run_cli.update_pos(bad, "gpsplot run")
    assert "exit 3" in capsys.readouterr().out
    good = tmp_path / "good.sh"
    good.write_text("#!/bin/sh\nexit 0\n")
    good.chmod(0o755)
    assert run_cli.update_pos(good, "gpsplot run")
    assert not run_cli.update_pos(Path(), "gpsplot run")


def test_stacks_get_the_catalog_event_lines_too() -> None:
    # BGÓ 2026-10-30: the landslide onset on the stack figures as well
    jobs = products.expand(
        BL_CFG, areas=products.area_table(BL_AREAS_DOC), events=EVENTS
    )
    eldc = [j for j in jobs if j.product == "stacks" and j.group == "eldc"]
    assert eldc and all("--events" in j.argv for j in eldc)
    argv = eldc[0].argv
    assert argv[argv.index("--events") + 1 :][:2] == ("20210224,b", "20210319,r")
    assert argv[-2:] == ("--label", "eldc")


def test_area_directions_parse_and_merge() -> None:
    doc: dict[str, Any] = {
        "landslide_areas": {
            "a": {
                "cdn": "a",
                "directions": {
                    "svie-skfc": {"motion": 334},
                    "SVIN-SKFC": {"motion": 292, "slope": [210, 28]},
                },
            },  # fmt: skip
            "b": {"cdn": "b", "directions": {"SVIE-SKFC": {"motion": 334}}},
        }
    }
    table = products.directions_table(doc)
    assert table["SVIE-SKFC"] == {"motion": 334.0}
    assert table["SVIN-SKFC"] == {"motion": 292.0, "slope": (210.0, 28.0)}
    assert products.area_table(doc)["a"]["directions"]["SVIE-SKFC"]["motion"] == 334
    doc["landslide_areas"]["b"]["directions"]["SVIE-SKFC"]["motion"] = 300
    with pytest.raises(ValueError, match="differ"):
        products.directions_table(doc)


@pytest.mark.parametrize(
    "value, msg",
    [
        ([], "mapping"),
        ({"SVIE": {"motion": 1}}, "no AAAA-BBBB"),
        ({"SVIE-SKFC": {}}, "motion: AZ"),
        ({"SVIE-SKFC": {"azimuth": 3}}, "unknown"),
        ({"SVIE-SKFC": {"motion": 400}}, "0..360"),
        ({"SVIE-SKFC": {"slope": [210]}}, "dip"),
        ({"SVIE-SKFC": {"slope": [210, 95]}}, "dip"),
    ],
)
def test_area_directions_refuses(value: object, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        products.area_directions(value)


BASELINE_AREAS: dict[str, Any] = {
    "svinafellsheidi": {"key": "s", "root": "skridurogflod", "stations": [],
                        "baselines": ["SVIN-SKFC", "SVIE-SKFC"], "stacks": {}},
    "seydisfjordur": {"key": "y", "root": "skridurogflod", "stations": [],
                      "baselines": ["SEY1-SEYD"], "stacks": {}},
    "hekla": {"key": "h", "root": "volcanos", "stations": [],
              "baselines": ["HEKR-ISAK"], "stacks": {}},
}  # fmt: skip


def test_product_and_run_areas_keep_to_those_areas() -> None:
    cfg: dict[str, Any] = {"products": {"baselines": {
        "stations": "area_baselines",
        "dir": "locations/{root}/{cdn}/graphs/baselines",
        "areas": ["svinafellsheidi", "seydisfjordur"],
        "runs": [
            {"ref": "plate", "special": ["year"]},
            {"ref": "plate", "special": ["year"], "args": ["--axes along"],
             "areas": ["svinafellsheidi"]},
        ],
    }}}  # fmt: skip
    jobs = products.expand(cfg, areas=BASELINE_AREAS)
    assert {j.area for j in jobs} == {"svinafellsheidi", "seydisfjordur"}
    along = [j for j in jobs if "--axes" in j.argv]
    assert [j.area for j in along] == ["svinafellsheidi"]
    cfg["products"]["baselines"]["runs"][1]["areas"] = ["nowhere"]
    with pytest.raises(ValueError, match="nowhere"):
        products.expand(cfg, areas=BASELINE_AREAS)


def test_polar_product_one_job_per_area_and_period() -> None:
    cfg: dict[str, Any] = {"defaults": {"frame": "itrf14", "save": "png", "legacy_names": True},
           "products": {"polar": {
               "tool": "polar", "stations": "area_baselines",
               "dir": "locations/{root}/{cdn}/graphs/baselines",
               "areas": ["svinafellsheidi"], "events": "catalog",
               "runs": [{"special": ["90d", "year"], "publish": True,
                         "args": ["--onset 20260920"]}],
           }}}  # fmt: skip
    jobs = products.expand(cfg, areas=BASELINE_AREAS)
    assert [j.tool for j in jobs] == ["polar", "polar"]
    assert jobs[0].stations == ("SVIN-SKFC", "SVIE-SKFC")
    assert jobs[0].argv == ("--save", "png", "--frame", "itrf14", "--onset",
                            "20260920", "--special", "90d")  # fmt: skip
    assert "--events" not in jobs[1].argv  # polar draws no event lines
    cfg["products"]["polar"]["runs"][0]["ref"] = "plate"
    with pytest.raises(ValueError, match="time-series keys"):
        products.expand(cfg, areas=BASELINE_AREAS)
    cfg["products"]["polar"]["stations"] = "area"
    with pytest.raises(ValueError, match="area_baselines"):
        products.expand(cfg, areas=BASELINE_AREAS)


def test_polar_over_stacks_is_one_together_figure_per_group() -> None:
    areas = {"svinafellsheidi": {**BASELINE_AREAS["svinafellsheidi"],
                                 "stacks": {"skfc": ["SVIN-SKFC", "SVIE-SKFC"]}}}  # fmt: skip
    cfg: dict[str, Any] = {"products": {"polar": {
        "tool": "polar", "stations": "area_stacks",
        "dir": "locations/{root}/{cdn}/graphs/baselines",
        "runs": [{"special": ["90d", "year"]}],
    }}}  # fmt: skip
    jobs = products.expand(cfg, areas=areas)
    assert [j.stations for j in jobs] == [("SVIN-SKFC", "SVIE-SKFC")] * 2
    assert all("--together" in j.argv and "--label" not in j.argv for j in jobs)


def test_runner_knows_the_polar_tool() -> None:
    from gps_plot.cli import run

    run_fn, parser = run._tool("polar", None)
    args = parser.parse_args(["SVIE-SKFC", "--special", "year", "--save", "png",
                              "-d", "/tmp/x", "--manifest", "/tmp/m"])  # fmt: skip
    assert args.manifest == "/tmp/m" and run_fn.__module__ == "gps_plot.polar"


def test_motion_runs_keep_the_pairs_with_a_direction() -> None:
    areas = {"svinafellsheidi": {
        **BASELINE_AREAS["svinafellsheidi"],
        "baselines": ["SVIN-SVIE", "SVIN-SKFC", "SVIE-SKFC"],
        "directions": {"SVIN-SKFC": {"motion": 292.0},
                       "SVIE-SKFC": {"motion": 334.0, "slope": (260.0, 21.0)}},
    }}  # fmt: skip
    cfg: dict[str, Any] = {"products": {"baselines": {
        "stations": "area_baselines",
        "dir": "x/{cdn}",
        "runs": [
            {"special": ["year"], "args": ["--axes motion"]},
            {"special": ["year"], "args": ["--axes slope"]},
            {"special": ["year"], "args": ["--axes along"]},
        ],
    }}}  # fmt: skip
    jobs = products.expand(cfg, areas=areas)
    assert [j.stations for j in jobs] == [
        ("SVIN-SKFC", "SVIE-SKFC"),
        ("SVIE-SKFC",),
        ("SVIN-SVIE", "SVIN-SKFC", "SVIE-SKFC"),
    ]


def test_station_args_give_a_station_its_own_job_after_each_ts_job() -> None:
    """SAFH 2026-10-31: its σ is above the shared --uncert most days, so
    plots.yaml station_args: plots it alone with looser screens."""
    jobs = [
        products.Job("standard", None, "std", ("active",), ("--ref", "plate"), True),
        products.Job("areas", "reykjanes", "rn", ("SENG", "SAFH"), ("-u", "10"), True),
        products.Job("stacks", "rn", "st", ("SAFH-SENG",), (), False, tool="stack"),
    ]
    got = products.with_station_args(jobs, {"safh": "--uncert 25 --show-outliers"})
    assert [(j.product, j.stations, j.argv) for j in got] == [
        ("standard", ("active",), ("--ref", "plate")),
        (
            "standard",
            ("SAFH",),
            ("--ref", "plate", "--uncert", "25", "--show-outliers"),
        ),
        ("areas", ("SENG",), ("-u", "10")),
        ("areas", ("SAFH",), ("-u", "10", "--uncert", "25", "--show-outliers")),
        ("stacks", ("SAFH-SENG",), ()),
    ]
    assert products.with_station_args(jobs, None) == jobs
    with pytest.raises(ValueError):
        products.with_station_args(jobs, ["SAFH"])


def test_watched_areas_from_plots_yaml_and_open_recent_events() -> None:
    areas = products.area_table(AREAS_DOC)
    today = dt.date(2026, 11, 2)
    events: list[dict[str, Any]] = [
        {"id": "new", "region": "hengill", "onset": dt.date(2026, 9, 23), "end": None},
        {"id": "old", "region": "reykjanes", "onset": "2020-05-30", "end": None},
        {
            "id": "shut",
            "region": "reykjanes",
            "onset": "2026-10-01",
            "end": dt.date(2026, 10, 5),
        },  # fmt: skip
        {"id": "far", "region": "hekla", "onset": "2026-10-30", "end": None},
    ]
    assert products.watched_areas({}, events, areas, today) == {
        "hengill": "open event new"
    }
    # watch: first; a longer watch_days takes the 2020 event too
    got = products.watched_areas({"watch": ["reykjanes"]}, events, areas, today)
    assert list(got) == ["reykjanes", "hengill"]
    assert got["reykjanes"] == "plots.yaml watch:"
    assert "reykjanes" in products.watched_areas(
        {"watch_days": 3000}, events, areas, today
    )
    with pytest.raises(ValueError, match="watch: nowhere"):
        products.watched_areas({"watch": "nowhere"}, events, areas, today)


def test_watch_first_moves_the_watched_jobs_ahead_in_order() -> None:
    areas = products.area_table(AREAS_DOC)
    jobs = products.expand(CFG, areas=areas, events=EVENTS)
    out = products.watch_first(jobs, CFG, {"hengill"})
    assert sorted(out, key=id) == sorted(jobs, key=id)
    assert [j.area for j in out[:1]] == ["hengill"]
    assert [j for j in out if j.area != "hengill"] == [
        j for j in jobs if j.area != "hengill"
    ]
    # a map product counts by its area:
    cfg: dict[str, Any] = {"products": {"m": {"tool": "map", "area": "hengill"}}}
    job = products.Job("m", None, "d", (), (), False, tool="map")
    assert products.job_area(job, cfg) == "hengill"


NAMED_TS = {
    "tool": "ts",
    "area": "hengill",
    "stations": ["olke"],
    "args": ["--along opt", "--quakes"],
    "runs": [
        {"name": "hengill-olke-skjalftar", "fixedstart": ["2018-01-01"],
         "args": "--one-panel", "caption": "OLKE og skjálftar"},
    ],
}  # fmt: skip


def test_named_ts_product_is_a_kort_figure(tmp_path) -> None:
    cfg = {"defaults": CFG["defaults"], "products": {"k": NAMED_TS}}
    areas = products.area_table(AREAS_DOC)
    (job,) = products.expand(cfg, areas=areas)
    assert job.tool == "ts" and job.stations == ("OLKE",)
    assert job.out_dir == "locations/volcanos/hengill/maps"
    assert job.group == "hengill-olke-skjalftar"
    assert job.argv[-2:] == ("--name", "hengill-olke-skjalftar")
    for opt in ("--along", "--quakes", "--one-panel", "fixedstart", "20180101"):
        assert opt in job.argv
    assert job.captions == ((job.out_dir, job.group, "OLKE og skjálftar"),)
    assert products.map_captions([job], [job]) == {
        job.out_dir: {"hengill-olke-skjalftar": "OLKE og skjálftar"}
    }
    # the area filter keeps it; another area drops it
    assert products.expand(cfg, areas=areas, area="hengill") == [job]
    assert products.expand(cfg, areas=areas, area="reykjanes") == []
    # its fixed name keeps a map product's pruning on in the shared maps/ dir
    folder = tmp_path / job.out_dir
    folder.mkdir(parents=True)
    for stem in ("hengill-olke-skjalftar", "hengill-map", "old"):
        (folder / f"{stem}.png").write_text("x")
    m = products.Job("m", None, job.out_dir, (), (), False, tool="map",
                     group="hengill-map")  # fmt: skip
    stale = products.stale_map_plots([m], [m, job], tmp_path, min_age_days=0)
    assert [f.name for f in stale] == ["old.png"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"stations": ["OLKE", "SENG"]}, "one station"),
        ({"stations": "active"}, "one station"),
        ({"runs": [{"fixedstart": ["2018-01-01"]}]}, "own name"),
        ({"runs": [{"name": "a", "fixedstart": ["2018-01-01", "2020-01-01"]}]},
         "one special: or one fixedstart:"),
        ({"runs": [{"name": "a", "special": ["90d", "year"]}]},
         "one special: or one fixedstart:"),
        ({"area": None}, "needs dir: or area:"),
        ({"ts_stations": ["X"]}, "unknown key"),
    ],
)  # fmt: skip
def test_named_ts_product_errors(change: dict, match: str) -> None:
    spec = {**NAMED_TS, **change}
    if spec.get("area") is None and "runs" not in change:
        spec.pop("area")
        spec["runs"] = [{"name": "a", "fixedstart": ["2018-01-01"]}]
    with pytest.raises(ValueError, match=match):
        products.expand({"products": {"k": spec}}, areas=products.area_table(AREAS_DOC))
