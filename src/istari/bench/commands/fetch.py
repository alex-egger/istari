"""`istari bench fetch`: download weights, and record exactly what we got."""

from __future__ import annotations

import argparse

from .. import fetch as fetch_mod
from ..models import MODELS, SETS, weights_dir


def cmd_fetch(args: argparse.Namespace) -> int:
    keys = list(args.model) or list(SETS[args.set])
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model key(s): {unknown}; known: {sorted(MODELS)}")
    print(f"weights dir: {weights_dir()}")
    fetch_mod.fetch_keys(keys)
    return 0
