"""``gpsplot invvel``: the runner; options in :mod:`gps_plot.invvel`."""

from __future__ import annotations

import argparse


def run(prog: str, argv: list[str]) -> int:
    from gps_plot import invvel
    from gps_plot.plot_gps_timeseries import _load_config

    config = _load_config()
    parser = invvel.build_parser(argparse.ArgumentParser(prog=prog), config=config)
    return invvel.run(parser.parse_args(argv), parser, config)
