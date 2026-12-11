"""`istari bench bench`: the serving sweep - slots x concurrency, one model.

Each cell appends as it finishes rather than at the end of the sweep: a sweep
that is interrupted after an hour still has the cells it did measure.
"""

from __future__ import annotations

import argparse
import asyncio
import time

from istari.results import append_cell, results_path

from .. import cell as cell_mod
from .. import corpus as corpus_mod
from .. import fetch as fetch_mod
from .. import server as server_mod


def cmd_bench(args: argparse.Namespace) -> int:
    path = fetch_mod.resolve(args.model)
    slots = [int(x) for x in args.slots.split(",")]
    concurrencies = [int(x) for x in args.concurrency.split(",")]
    corpus = corpus_mod.build_corpus(n=args.requests, shared_prefix=not args.no_shared_prefix)
    out = results_path(f"{args.model}.jsonl")
    header = (f"{'slots':>5} {'conc':>5} {'out tok/s':>10} {'p50 ttft':>9} {'p95 ttft':>9} "
              f"{'req/min':>8} {'rss GB':>7} {'peak C':>7} {'MHz':>7}")
    print(header, flush=True)
    print("-" * len(header), flush=True)
    throttled: list[tuple[int, int, list[str]]] = []
    for n_slots in slots:
        log = results_path(f"{args.model}-np{n_slots}.server.log")
        server = server_mod.server_for(path, slots=n_slots, threads=args.threads,
                                       ctx_per_slot=args.ctx_per_slot,
                                       kv_quant=args.kv_quant, flash_attn=args.flash_attn,
                                       log_path=log)
        with server:
            for conc in concurrencies:
                cell = asyncio.run(cell_mod.run_cell(server, args.model, corpus, conc,
                                                     repeats=args.repeats, warmup=args.warmup))
                cell["shared_prefix"] = not args.no_shared_prefix
                cell["at"] = time.time()
                append_cell(out, cell)
                tel = cell["telemetry"]
                print(f"{cell['slots']:>5} {cell['concurrency']:>5} {cell['output_tok_s']:>10.1f} "
                      f"{cell['ttft_p50_s']:>9.2f} {cell['ttft_p95_s']:>9.2f} "
                      f"{cell['completed_per_min']:>8.1f} {cell['server_rss_gb']:>7.1f} "
                      f"{tel['temp_c_peak']:>7.1f} {tel['clock_mhz_end_max']:>7.0f}",
                      flush=True)
                if tel["throttled"]:
                    throttled.append((cell["slots"], cell["concurrency"], tel["throttle_reasons"]))
    if throttled:
        print("\nTHROTTLED CELLS - treat these numbers as suspect:")
        for slots, conc, reasons in throttled:
            print(f"  np={slots} conc={conc}: {'; '.join(reasons)}")
    print(f"\nappended to {out}")
    return 0
