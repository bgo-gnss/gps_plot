"""``gpsplot quality``: the runner; options in :mod:`gps_plot.rtk_quality`."""

from __future__ import annotations

import argparse


def run(prog: str, argv: list[str]) -> int:
    from gps_plot import rtk_quality

    parser = rtk_quality.build_parser(argparse.ArgumentParser(prog=prog))
    return rtk_quality.run(parser.parse_args(argv))
