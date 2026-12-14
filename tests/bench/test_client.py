"""One streaming chat completion, and the sample it reports.

The rates come from the usage block the stream carries and the time to its
first content delta. A request that produced no output has no decode rate, and
neither does one with no window to generate in.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from istari.bench import client as client_mod

# ---------- Sample ----------

def test_decode_rate_excludes_prefill():
    s = client_mod.Sample(ttft_s=1.0, latency_s=3.0, prompt_tokens=100, output_tokens=200)
    assert s.decode_tok_s == pytest.approx(100.0)


def test_decode_rate_is_zero_without_output():
    assert client_mod.Sample(1.0, 3.0, 100, 0).decode_tok_s == 0.0


def test_decode_rate_is_zero_without_generation_window():
    assert client_mod.Sample(2.0, 2.0, 100, 50).decode_tok_s == 0.0


# ---------- streaming parse ----------

def test_one_request_parses_stream_and_measures_ttft():
    async def body():
        yield b'data: {"choices":[{"delta":{}}]}\n\n'
        await asyncio.sleep(0.05)
        yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{"content":"there"}}]}\n\n'
        yield b'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":2}}\n\n'
        yield b"data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(None)) as client:
            return await client_mod.one_request(
                client, "http://x/v1/chat/completions", "m",
                {"messages": [], "max_tokens": 10}, asyncio.Semaphore(1),
            )

    sample = asyncio.run(run())
    assert sample.prompt_tokens == 11
    assert sample.output_tokens == 2
    assert sample.ttft_s >= 0.04, "TTFT must come from the first content delta"
    assert sample.latency_s >= sample.ttft_s
