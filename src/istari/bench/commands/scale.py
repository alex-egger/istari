"""`istari bench scale`: one wide server against several narrow ones, at equal load.

Threads are split with the instances: N instances at the full core count
oversubscribe the box and each one starves the others, which would measure the
scheduler rather than the topology.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from contextlib import ExitStack

import psutil

from istari.results import append_cell, results_path

from .. import corpus as corpus_mod
from .. import fetch as fetch_mod
from .. import server as server_mod
from .. import topology as topology_mod


def cmd_scale(args: argparse.Namespace) -> int:
    """Compare one wide server against several narrow ones at equal load."""
    path = fetch_mod.resolve(args.model)
    corpus = corpus_mod.build_corpus(n=args.requests, shared_prefix=not args.no_shared_prefix)
    cores = psutil.cpu_count(logical=False) or 12
    out = results_path(f"{args.model}-scale.jsonl")

    header = (f"{'topology':<10} {'inst':>4} {'slots':>5} {'thr':>4} {'conc':>5} "
              f"{'out tok/s':>10} {'req/min':>8} {'ttft p50':>9} {'rss GB':>7}")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for spec in [s.strip() for s in args.topology.split(",") if s.strip()]:
        instances, slots, pinned = topology_mod.parse_topology(spec)
        # Splitting threads is the point: N instances at the full core count
        # oversubscribe the box and each one starves the others.
        threads = pinned or max(1, cores // instances)
        conc = max(1, args.concurrency // instances)
        warmup = slots if args.warmup is None else args.warmup

        with ExitStack() as stack:
            servers = [
                stack.enter_context(server_mod.server_for(
                    path, slots=slots, threads=threads, ctx_per_slot=args.ctx_per_slot,
                    kv_quant=args.kv_quant, flash_attn=args.flash_attn,
                    log_path=results_path(f"{args.model}-scale-{spec}.server.log"),
                ))
                for _ in range(instances)
            ]
            row = asyncio.run(topology_mod.run_topology(
                servers, args.model, corpus, conc,
                repeats=args.repeats, warmup=warmup,
            ))
        row["topology"] = spec
        row["at"] = time.time()
        append_cell(out, row)
        print(f"{spec:<10} {row['instances']:>4} {row['slots_per_instance']:>5} "
              f"{row['threads_per_instance']:>4} {row['total_concurrency']:>5} "
              f"{row['output_tok_s']:>10.1f} {row['completed_per_min']:>8.1f} "
              f"{row['ttft_p50_s']:>9.2f} {row['rss_total_gb']:>7.1f}", flush=True)

    print(f"\nappended to {out}")
    return 0
