"""`istari bench report`: rank the models this machine can actually run.

Weights that are not downloaded are simply absent from the ranking: a model the
manifest does not have is not a candidate, however good its card claims to be.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .. import fetch as fetch_mod
from .. import hardware as hardware_mod
from .. import report as report_mod
from ..models import MODELS, results_dir, weights_dir


def cmd_report(args: argparse.Namespace) -> int:
    hw = hardware_mod.probe(weights_dir())
    paths: dict[str, Path] = {}
    for key in MODELS:
        try:
            paths[key] = fetch_mod.resolve(key)
        except SystemExit:
            continue
    rows = report_mod.rank(results_dir(), hw, paths)
    print(report_mod.format_table(rows))
    print()
    for line in report_mod.recommend(rows):
        print(f"  {line}")
    return 0
