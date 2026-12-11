"""`istari bench raw`: stage A, the compute ceiling, with telemetry per thread count."""

from __future__ import annotations

import argparse

from istari.results import results_path, write_json

from .. import fetch as fetch_mod
from .. import raw as raw_mod
from ..telemetry import ThermalMonitor


def cmd_raw(args: argparse.Namespace) -> int:
    path = fetch_mod.resolve(args.model)
    threads = [int(x) for x in args.threads.split(",")]
    rows: list[dict] = []
    for t in threads:
        # One monitor per thread count, so throttling is attributed to the cell
        # that caused it rather than smeared across the whole sweep.
        thermal = ThermalMonitor()
        thermal.sample()
        batch = raw_mod.llama_bench(
            path, prompt=args.prompt, gen=args.gen, threads=(t,), reps=args.reps,
            kv_quant=args.kv_quant, flash_attn=args.flash_attn,
        )
        thermal.sample()
        report = thermal.report()
        for row in batch:
            row["telemetry"] = report
        rows += batch

    tag = f"{args.kv_quant}{'-' + args.flash_attn if args.flash_attn else ''}"
    out = results_path(f"raw-{args.model}-{tag}.json")
    write_json(out, rows)
    for row in rows:
        tel = row["telemetry"]
        # This build omits a 'test' key; derive a label from the prompt/gen split.
        label = row.get("test") or (f"pp{row['n_prompt']}" if row.get("n_prompt") else f"tg{row.get('n_gen')}")
        print(f"  t={row['threads_requested']:>2}  {label:<8} "
              f"avg={row.get('avg_ts'):>8.2f} tok/s  std={row.get('stddev_ts'):>5.2f}  "
              f"peak={tel['temp_c_peak']:.0f}C  {tel['clock_mhz_end_max']:.0f}MHz")
        if tel["throttled"]:
            print(f"       THROTTLED: {'; '.join(tel['throttle_reasons'])}")
    print(f"-> {out}")
    return 0
