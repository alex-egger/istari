"""One measured cell: a server, a corpus, a concurrency, and what came back.

Every throughput number this project has acted on came out of run_cell, so a
cell records raw totals beside the rates - several cells can then be aggregated
without dividing back out of a rounded rate - and records what would make the
number untrustworthy instead of hiding it. A cell that produced no content was
not measuring the workload at all, and a cell the telemetry flags as throttled
is wrong rather than slow. A server that omits its usage block reports no tokens
and is recorded as such rather than as a model that generated nothing.

Warm-up requests absorb page faults and the prompt cache, and are never scored.

The samplers that produce a cell's CPU, RSS and thermal record are owned by the
body that measures, and are stopped and reaped in a `finally`: one failed
request used to leave the RSS sampler and the thermal watcher sampling for the
rest of the process, and abort every concurrency level after it.
"""

from __future__ import annotations

import asyncio
import time

import httpx
import psutil

from . import provenance
from .client import Sample, one_request
from .server import ServerLike
from .stats import pct
from .telemetry import ThermalMonitor

# A hung server must not hang the sweep. toolcall.chat already holds 600 s for
# one request; the cell used httpx.Timeout(None), so a server that stopped
# answering held the sweep until someone killed the process and left the cell
# that never came back unexplained.
REQUEST_TIMEOUT_S = 600.0


async def _sample_resources(server: ServerLike, stop: asyncio.Event,
                            out: list[tuple[float, int]]) -> None:
    while not stop.is_set():
        out.append((psutil.cpu_percent(interval=None), server.rss_bytes()))
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.5)
        except TimeoutError:
            continue


async def run_cell(server: ServerLike, model: str, corpus: list[dict], concurrency: int,
                   repeats: int = 3, warmup: int = 2, temperature: float = 0.0,
                   seed: int = 0) -> dict:
    url = f"{server.cfg.base_url}/v1/chat/completions"
    max_tokens = int(corpus[0].get("max_tokens") or 0) if corpus else 0
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    resources: list[tuple[float, int]] = []
    stop = asyncio.Event()
    thermal = ThermalMonitor()
    psutil.cpu_percent(interval=None)  # prime, otherwise the first reading is 0.0

    async with httpx.AsyncClient(timeout=httpx.Timeout(REQUEST_TIMEOUT_S),
                                 limits=limits) as client:
        sampler = asyncio.create_task(_sample_resources(server, stop, resources))
        watcher = asyncio.create_task(thermal.watch(stop))
        try:
            # Warm-up absorbs page faults and the prompt cache; it is never scored.
            await asyncio.gather(
                *(one_request(client, url, model, corpus[i % len(corpus)], sem, temperature,
                              seed=seed)
                  for i in range(warmup))
            )
            samples: list[Sample] = []
            start = time.perf_counter()
            for _ in range(repeats):
                samples += await asyncio.gather(
                    *(one_request(client, url, model, req, sem, temperature, seed=seed)
                      for req in corpus)
                )
            wall = time.perf_counter() - start
        finally:
            # Always stop and reap both tasks, on the failure path too. Setting
            # the event only on success leaked two tasks per failed cell and
            # left the summary reading a half-finished sample list.
            stop.set()
            for task in (sampler, watcher):
                task.cancel()
            # gather(return_exceptions=True) so a cancelled task cannot replace
            # the real exception the caller needs to see.
            await asyncio.gather(sampler, watcher, return_exceptions=True)

    cfg = server.cfg
    out_tokens = sum(s.output_tokens for s in samples)
    prompt_tokens = sum(s.prompt_tokens for s in samples)
    cached_tokens = sum(s.cached_tokens for s in samples)
    decode = [s.decode_tok_s for s in samples if s.decode_tok_s]
    cpu = [c for c, _ in resources] or [0.0]
    rss = [r for _, r in resources] or [0]
    content_requests = sum(1 for s in samples if s.saw_content)
    return {
        "model": model,
        "slots": cfg.slots,
        "threads": cfg.threads,
        "ctx_total": cfg.ctx_total,
        "concurrency": concurrency,
        "temperature": temperature,
        "requests": len(samples),
        # Raw totals, so several cells can be aggregated without dividing back
        # out of a rounded rate.
        "output_tokens": out_tokens,
        "prompt_tokens": prompt_tokens,
        # A cell that produced no content was not measuring the workload at all.
        "content_requests": content_requests,
        "reasoning_only_requests": sum(
            1 for s in samples if s.saw_reasoning and not s.saw_content),
        "truncated_requests": sum(
            1 for s in samples if max_tokens and s.output_tokens >= max_tokens),
        "cached_fraction": round(cached_tokens / prompt_tokens, 3) if prompt_tokens else 0.0,
        "ttft_content_p50_s": round(pct(
            [s.ttft_content_s for s in samples if s.ttft_content_s is not None], 0.50), 3),
        "wall_s": round(wall, 2),
        "output_tok_s": round(out_tokens / wall, 2) if wall else 0.0,
        "prompt_tok_s": round(prompt_tokens / wall, 2) if wall else 0.0,
        "ttft_p50_s": round(pct([s.ttft_s for s in samples], 0.50), 3),
        "ttft_p95_s": round(pct([s.ttft_s for s in samples], 0.95), 3),
        "latency_p95_s": round(pct([s.latency_s for s in samples], 0.95), 3),
        "decode_tok_s_p50": round(pct(decode, 0.50), 2),
        "completed_per_min": round(len(samples) / wall * 60, 2) if wall else 0.0,
        "cpu_pct_mean": round(sum(cpu) / len(cpu), 1),
        "server_rss_gb": round(max(rss) / 2**30, 2),
        "telemetry": thermal.report(),
        # A rate is only comparable to one from the same server flags, weight
        # file and machine, so every cell carries that provenance.
        "usage_missing": sum(1 for s in samples if not s.saw_usage),
        "retries": sum(s.retries for s in samples),
        **provenance.for_cell(cfg, warmup=warmup, repeats=repeats, seed=seed, model=model),
    }
