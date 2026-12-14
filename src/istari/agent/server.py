"""One llama-server for the length of a run.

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

from istari.bench import server as server_mod
from istari.bench.server import default_threads


@asynccontextmanager
async def serve(weights: Path, *, slots: int = 4, threads: int = default_threads(),
                ctx_per_slot: int = 8192,
                log_path: Path | None = None) -> AsyncGenerator[str]:
    """Run one server on these weights for the duration of the block.

    Yields its OpenAI base URL. The caller resolves the weights first, so a
    missing manifest costs a message rather than a half-started run - and the
    builder resolves them before it creates a worktree, so a missing manifest
    does not cost a stray branch either.

    The server is stopped on the way out even when the block raises, and even
    when starting it did: a process that came up and never became healthy is
    still holding the model in memory, and the next run pays for it.
    """
    server = server_mod.server_for(weights, slots=slots, threads=threads,
                                   ctx_per_slot=ctx_per_slot, log_path=log_path)
    try:
        await asyncio.to_thread(server.start)
        yield f"{server.cfg.base_url}/v1"
    finally:
        await asyncio.to_thread(server.stop)
