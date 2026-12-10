"""Throughput and latency measurement against a running llama-server.

The workload is deliberately agent-shaped rather than a "hello world" prompt:
long shared charter prefix, a few thousand tokens of prior-step history, and a
schema-constrained JSON artifact as the output. Short prompts measure a
workload we will never run, and would make every model look better than it is.

Two corpus variants isolate the effect of prefix caching. The delta between
them is the measured argument for keeping the charter anchor byte-identical in
the real context assembler.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import orjson
import psutil

from .server import LlamaServer, ServerConfig, ServerLike, free_port
from .telemetry import ThermalMonitor
from .toolcall import DEFAULT_EXTRA

CHARTER = """\
You are an implementation agent working inside an isolated git worktree.

Charter (immutable):
  Build a deterministic validation harness for a small Python library. The
  harness loads a task contract, runs each declared check inside the worktree,
  and emits a verdict record containing the contract hash, the artifact hash,
  the list of check results, and an overall pass or fail.

Non-goals:
  No network access during validation. No new third-party dependencies.
  No changes outside src/ and tests/.

Rules:
  1. Read before you write. Prefer extending an existing helper to adding one.
  2. Every file you touch must still import cleanly and pass the existing suite.
  3. Never weaken a test to make it pass. If a test is wrong, say so explicitly.
  4. Keep diffs small and reviewable. No speculative refactors.
  5. When you are unsure whether a change satisfies the contract, stop and
     report the uncertainty instead of guessing.

Output contract:
  Respond with a single JSON object matching the provided schema, and nothing
  else. files_touched lists repository-relative paths. confidence is your
  honest estimate that the change satisfies the contract.
"""

ARTIFACT_SCHEMA: dict = {
    "type": "json_schema",
    "json_schema": {
        "name": "task_artifact",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "files_touched": {"type": "array", "items": {"type": "string"}},
                "risks": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["summary", "files_touched", "risks", "confidence"],
        },
    },
}

TASKS: list[str] = [
    "Add a --json flag to the CLI that emits machine-readable output.",
    "Fix the off-by-one in the pagination helper and cover it with a test.",
    "Extract the retry logic into a context manager without changing behaviour.",
    "Add type hints to the storage layer and make mypy pass.",
    "Make the config loader tolerate a missing optional section.",
    "Replace the hand-rolled arg parser with argparse, preserving all flags.",
    "Add a timeout to every outbound HTTP call in the client module.",
    "Write a regression test for the worktree cleanup path.",
    "Normalise path handling so the code runs on Windows and Linux.",
    "Remove the dead code in the scheduler and update the callers.",
    "Add structured logging to the merge queue.",
    "Make the cache evict on size as well as age.",
    "Fix the flaky timestamp comparison in the event journal.",
    "Split the monolithic handler into one function per route.",
    "Add a --dry-run flag that prints planned writes without performing them.",
    "Handle the empty-result case in the search tool.",
    "Deduplicate the fixture setup across the test modules.",
    "Make the exporter deterministic by sorting keys before writing.",
    "Add a bounds check to the ring buffer.",
    "Document the environment variables in the README.",
]


def _history(steps: int, seed: int) -> str:
    """Deterministic filler that looks like a real agent transcript."""
    lines = []
    for i in range(steps):
        lines.append(
            f"[step {i}] read src/module_{(i + seed) % 7}.py ({120 + (i * 37) % 400} lines)\n"
            f"[step {i}] observation: no existing helper covers case {seed}-{i}; "
            f"call sites at lines {10 + i * 3} and {44 + i * 5}\n"
            f"[step {i}] decision: extend the existing parser rather than adding a new one"
        )
    return "\n".join(lines)


def build_corpus(n: int = 20, shared_prefix: bool = True, max_tokens: int = 600) -> list[dict]:
    """Agent-shaped requests. shared_prefix=False defeats prefix caching."""
    corpus = []
    for i, task in enumerate(TASKS[:n]):
        system = CHARTER if shared_prefix else CHARTER + f"\n\nCharter variant {i}:\n" + _history(8, i)
        corpus.append(
            {
                "messages": [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": f"Task: {task}\n\nPrior steps:\n{_history(40, i)}"
                        "\n\nReturn the artifact JSON.",
                    },
                ],
                "response_format": ARTIFACT_SCHEMA,
                "max_tokens": max_tokens,
            }
        )
    return corpus


@dataclass(slots=True)
class Sample:
    ttft_s: float
    latency_s: float
    prompt_tokens: int
    output_tokens: int
    # A prefix-cache hit is reported by the server, so cache state is measured
    # rather than inferred from a suspiciously small TTFT.
    cached_tokens: int = 0
    # A model that thinks streams reasoning_content and never emits content.
    # Counting that as throughput measures the wrong thing entirely.
    saw_content: bool = False
    saw_reasoning: bool = False
    ttft_content_s: float | None = None

    @property
    def decode_tok_s(self) -> float:
        gen = self.latency_s - self.ttft_s
        return self.output_tokens / gen if gen > 0 and self.output_tokens else 0.0


async def one_request(client: httpx.AsyncClient, url: str, model: str, req: dict,
                      sem: asyncio.Semaphore, temperature: float = 0.0) -> Sample:
    # temperature is pinned because the server default is 0.8: identical prompts
    # then produce different output lengths, and a cell's throughput stops being
    # comparable to the next one.
    payload = {"model": model, "stream": True, "stream_options": {"include_usage": True},
               "temperature": temperature, **DEFAULT_EXTRA, **req}
    async with sem:
        start = time.perf_counter()
        ttft: float | None = None
        ttft_content: float | None = None
        saw_content = False
        saw_reasoning = False
        usage: dict = {}
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                chunk = orjson.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if not delta:
                        continue
                    now = time.perf_counter() - start
                    # reasoning_content is output too. Ignoring it made LFM2.5
                    # report TTFT == latency and a decode rate of zero, because
                    # no content delta ever arrived.
                    if delta.get("reasoning_content"):
                        saw_reasoning = True
                        if ttft is None:
                            ttft = now
                    if delta.get("content") or delta.get("tool_calls"):
                        saw_content = True
                        if ttft is None:
                            ttft = now
                        if ttft_content is None:
                            ttft_content = now
        latency = time.perf_counter() - start
    details = usage.get("prompt_tokens_details") or {}
    return Sample(
        ttft_s=ttft if ttft is not None else latency,
        latency_s=latency,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        cached_tokens=int(details.get("cached_tokens") or 0),
        saw_content=saw_content,
        saw_reasoning=saw_reasoning,
        ttft_content_s=ttft_content,
    )


async def _sample_resources(server: ServerLike, stop: asyncio.Event,
                            out: list[tuple[float, int]]) -> None:
    while not stop.is_set():
        out.append((psutil.cpu_percent(interval=None), server.rss_bytes()))
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.5)
        except TimeoutError:
            continue


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


async def run_cell(server: ServerLike, model: str, corpus: list[dict], concurrency: int,
                   repeats: int = 3, warmup: int = 2, temperature: float = 0.0) -> dict:
    url = f"{server.cfg.base_url}/v1/chat/completions"
    max_tokens = int(corpus[0].get("max_tokens") or 0) if corpus else 0
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    resources: list[tuple[float, int]] = []
    stop = asyncio.Event()
    thermal = ThermalMonitor()
    psutil.cpu_percent(interval=None)  # prime, otherwise the first reading is 0.0

    async with httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits) as client:
        sampler = asyncio.create_task(_sample_resources(server, stop, resources))
        watcher = asyncio.create_task(thermal.watch(stop))
        # Warm-up absorbs page faults and the prompt cache; it is never scored.
        await asyncio.gather(
            *(one_request(client, url, model, corpus[i % len(corpus)], sem, temperature)
              for i in range(warmup))
        )
        samples: list[Sample] = []
        start = time.perf_counter()
        for _ in range(repeats):
            samples += await asyncio.gather(
                *(one_request(client, url, model, req, sem, temperature) for req in corpus)
            )
        wall = time.perf_counter() - start
        stop.set()
        await asyncio.gather(sampler, watcher)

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
    }


def llama_bench(model: Path, prompt: int = 2048, gen: int = 512,
                threads: tuple[int, ...] = (12,), reps: int = 3,
                kv_quant: str = "f16", flash_attn: str | None = None) -> list[dict]:
    """Stage A: raw compute ceiling, no HTTP, no client noise.

    Threads default to 12 because this box has 12 physical cores. Using all 24
    logical CPUs collapses generation throughput roughly 13x - see
    bench-results/raw-*.json for the measured comparison.
    """
    rows: list[dict] = []
    for t in threads:
        argv = ["llama-bench", "-m", str(model), "-p", str(prompt), "-n", str(gen),
                "-t", str(t), "-r", str(reps), "-ctk", kv_quant, "-ctv", kv_quant,
                "-o", "json"]
        if flash_attn:
            argv += ["-fa", flash_attn]
        proc = subprocess.run(argv, capture_output=True, text=True, check=True)
        for row in orjson.loads(proc.stdout):
            row["threads_requested"] = t
            rows.append(row)
    return rows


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
    }


def server_for(model_path: Path, slots: int, threads: int, ctx_per_slot: int,
               kv_quant: str = "f16", flash_attn: str | None = None,
               log_path: Path | None = None) -> LlamaServer:
    return LlamaServer(
        ServerConfig(
            model=model_path,
            port=free_port(),
            slots=slots,
            threads=threads,
            ctx_per_slot=ctx_per_slot,
            kv_quant=kv_quant,
            flash_attn=flash_attn,
        ),
        log_path=log_path,
    )
