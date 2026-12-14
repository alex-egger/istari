"""One streaming chat completion, and what it reports.

The clock starts inside the semaphore: waiting for a client-side slot is not the
server's latency, and folding it into TTFT would make a queued request look like
a slow one. Usage comes from the server's own stream rather than from counting
chunks, so a cell's token totals are the server's arithmetic and not the
client's guess.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

import httpx

from .toolcall import DEFAULT_EXTRA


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
    # A retried request is part of the cell's wall time, so the cell must record
    # that it happened; otherwise a cell that stumbled reads as a slow model.
    retries: int = 0
    # A server that never sends a usage block reports no tokens at all, which
    # reads as zero throughput. Counting the samples that lacked it is what lets
    # the cell say "no measurement" instead of "0.0 tok/s".
    saw_usage: bool = True

    @property
    def decode_tok_s(self) -> float:
        gen = self.latency_s - self.ttft_s
        return self.output_tokens / gen if gen > 0 and self.output_tokens else 0.0


async def one_request(client: httpx.AsyncClient, url: str, model: str, req: dict,
                      sem: asyncio.Semaphore, temperature: float = 0.0,
                      attempts: int = 2, seed: int = 0) -> Sample:
    # temperature is pinned because the server default is 0.8: identical prompts
    # then produce different output lengths, and a cell's throughput stops being
    # comparable to the next one. seed documents that determinism rather than
    # creating it - at temperature 0 the sampler is greedy.
    payload = {"model": model, "stream": True, "stream_options": {"include_usage": True},
               "temperature": temperature, "seed": seed, **DEFAULT_EXTRA, **req}
    async with sem:
        # The clock starts once, outside the attempt loop: a retried request is
        # part of the measured wall time, and hiding the first attempt would
        # make a flaky server look faster than a reliable one.
        start = time.perf_counter()
        last: Exception | None = None
        for attempt in range(max(1, attempts)):
            ttft: float | None = None
            ttft_content: float | None = None
            saw_content = False
            saw_reasoning = False
            saw_usage = False
            usage: dict = {}
            try:
                async with client.stream("POST", url, json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:].strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                            saw_usage = True
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            if not delta:
                                continue
                            now = time.perf_counter() - start
                            # reasoning_content is output too. Ignoring it made
                            # LFM2.5 report TTFT == latency and a decode rate of
                            # zero, because no content delta ever arrived.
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
            except httpx.HTTPError as exc:
                # One dropped connection is not a model that cannot serve. There
                # is no sleep between attempts: a backoff inside the cell would
                # be recorded as model latency, and the retry is already counted
                # against the wall time.
                last = exc
                continue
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
                retries=attempt,
                saw_usage=saw_usage,
            )
    raise last if last is not None else RuntimeError("request failed without an exception")
