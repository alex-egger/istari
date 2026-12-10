"""One llama-server for a whole run.

Every measurement in this repository says the same thing: a swarm on this
machine is one server with four slots and twelve threads, not several smaller
instances. One 4-slot server beat 2x2 and 4x1 by two to three times at equal
load, and 24 threads was about thirteen times slower than 12.

So the server is started once, handed to every agent as a base URL, and stopped
once. Nothing here is llama.cpp-specific beyond the flags the benchmark already
owns; a second backend would be another adapter beside this one.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from istari.bench import bench as bench_mod
from istari.bench import fetch as fetch_mod


@asynccontextmanager
async def shared_server(model: str, *, slots: int = 4, threads: int = 12,
                        ctx_per_slot: int = 8192,
                        log_path: Path | None = None) -> AsyncGenerator[str]:
    """Run one server for the duration of the block; yield its OpenAI base URL.

    Weights are resolved before anything starts, so a missing manifest costs a
    message rather than a half-started run. The server is stopped on the way out
    even when the block raises: a leaked llama-server holds the model in memory
    and the next run pays for it.
    """
    path = fetch_mod.resolve(model)
    server = bench_mod.server_for(path, slots=slots, threads=threads,
                                  ctx_per_slot=ctx_per_slot, log_path=log_path)
    await asyncio.to_thread(server.start)
    try:
        yield f"{server.cfg.base_url}/v1"
    finally:
        await asyncio.to_thread(server.stop)
