"""`istari bench fit`: probe this machine and plan a serving config per model.

A model that is not downloaded yet is reported rather than skipped silently: the
registry is a claim, and the manifest is the fact.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

from istari.results import results_path, write_json

from .. import fetch as fetch_mod
from .. import fit as fit_mod
from .. import hardware as hardware_mod
from ..models import MODELS, weights_dir


def cmd_fit(args: argparse.Namespace) -> int:
    hw = hardware_mod.probe(weights_dir())
    print(f"{hw.cpu_brand}")
    print(f"  {hw.physical_cores} physical / {hw.logical_cores} logical cores | "
          f"{hw.ram_total_gb} GB RAM ({hw.ram_available_gb} GB available) | "
          f"{hw.disk_free_gb} GB free disk")
    print(f"  gpu={hw.gpu} | {hw.thermal_sensors} thermal sensors | "
          f"clocks={hw.clock_source}", flush=True)

    keys = list(args.model) or sorted(MODELS)
    plans: list[dict] = []
    for key in keys:
        try:
            path = fetch_mod.resolve(key)
        except SystemExit as exc:
            print(f"  {key:<18} not downloaded ({exc})")
            continue
        plan = fit_mod.plan_for(key, path, hw, ctx_per_slot=args.ctx)
        mark = "fits" if plan.fits else "NO FIT"
        print(f"  {key:<18} {mark:<7} slots={plan.slots} threads={plan.threads} "
              f"ctx={plan.ctx_per_slot} kv={plan.kv_quant} "
              f"~{plan.rss_estimate_gb} GB (weights {plan.weights_gb} + kv {plan.kv_gb})")
        for line in plan.rationale:
            print(f"      - {line}")
        for line in plan.warnings:
            print(f"      ! {line}")
        plans.append(asdict(plan))

    if args.json:
        out = results_path("fit.json")
        write_json(out, {"hardware": asdict(hw), "plans": plans})
        print(f"-> {out}")
    return 0
