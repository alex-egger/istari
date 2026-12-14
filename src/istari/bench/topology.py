"""Several servers measured as one: a cell per instance, aggregated.

Whether a second instance adds throughput or merely splits the same cores is the
question, and it is only answerable at equal *total* concurrency - which is what
run_topology holds fixed while the partitioning changes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from . import provenance
from .cell import run_cell
from .server import ServerLike


def parse_topology(spec: str) -> tuple[int, int, int | None]:
    """'2x2' -> 2 instances of 2 slots; '2x2@12' also pins threads per instance."""
    threads: int | None = None
    if "@" in spec:
        spec, _, raw = spec.partition("@")
        threads = int(raw)
    instances, _, slots = spec.lower().partition("x")
    return int(instances), int(slots), threads


async def run_topology(servers: Sequence[ServerLike], model: str, corpus: list[dict],
                       concurrency: int, repeats: int = 1, warmup: int = 1,
                       temperature: float = 0.0) -> dict:
    """Run one cell per server, concurrently, and aggregate.

    The question this answers is whether a second instance adds throughput or
    merely splits the same cores. Comparing instances at equal *total*
    concurrency is what isolates the partitioning from the load level.
    """
    cells = await asyncio.gather(*(
        run_cell(server, model, corpus, concurrency, repeats=repeats,
                 warmup=warmup, temperature=temperature)
        for server in servers
    ))
    wall = max((c["wall_s"] for c in cells), default=0.0)
    out_tokens = sum(c["output_tokens"] for c in cells)
    requests = sum(c["requests"] for c in cells)
    return {
        "model": model,
        "instances": len(servers),
        "slots_per_instance": cells[0]["slots"] if cells else 0,
        "threads_per_instance": cells[0]["threads"] if cells else 0,
        "concurrency_per_instance": concurrency,
        "total_concurrency": concurrency * len(servers),
        "wall_s": round(wall, 2),
        "output_tokens": out_tokens,
        "output_tok_s": round(out_tokens / wall, 2) if wall else 0.0,
        "completed_per_min": round(requests / wall * 60, 2) if wall else 0.0,
        # Worst instance, because that is what an agent waiting on the swarm
        # actually experiences.
        "ttft_p50_s": round(max((c["ttft_p50_s"] for c in cells), default=0.0), 3),
        "ttft_p95_s": round(max((c["ttft_p95_s"] for c in cells), default=0.0), 3),
        "rss_total_gb": round(sum(c["server_rss_gb"] for c in cells), 2),
        "content_requests": sum(c["content_requests"] for c in cells),
        "reasoning_only_requests": sum(c["reasoning_only_requests"] for c in cells),
        "truncated_requests": sum(c["truncated_requests"] for c in cells),
        "cells": cells,
        # The scored requests across every instance, so a note about a missing
        # usage block has a denominator.
        "requests": requests,
        # Summed, not averaged: one instance whose server omitted usage makes
        # the aggregate rate partly unmeasured, and the row must say so.
        "usage_missing": sum(c.get("usage_missing", 0) for c in cells),
        "retries": sum(c.get("retries", 0) for c in cells),
        # The aggregate is only as traceable as its instances, so it carries the
        # same provenance keys the cells do. Instances of one topology share
        # them; the first one speaks for the row.
        **(provenance.carry(cells[0]) if cells else {}),
    }
