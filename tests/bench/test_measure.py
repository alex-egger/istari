"""Throughput measurement: statistics, corpus, streaming parse, result pairing."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx
import pytest

from istari.bench import client as client_mod
from istari.bench import corpus as corpus_mod
from istari.bench import raw as raw_mod
from istari.bench import server as server_mod
from istari.bench import stats
from istari.bench.commands import raw as raw_cmd

# ---------- pct ----------

def test_pct_of_empty_is_zero():
    assert stats.pct([], 0.5) == 0.0


def test_pct_single_value():
    assert stats.pct([7.0], 0.95) == 7.0


def test_pct_median_and_tail():
    values = [1.0, 2.0, 3.0, 4.0, 100.0]
    assert stats.pct(values, 0.5) == 3.0
    assert stats.pct(values, 0.95) > 4.0


def test_pct_interpolates_between_points():
    assert stats.pct([0.0, 10.0], 0.5) == pytest.approx(5.0)


# ---------- corpus ----------

def test_corpus_shape_and_shared_prefix():
    corpus = corpus_mod.build_corpus(n=3)
    assert len(corpus) == 3
    systems = {r["messages"][0]["content"] for r in corpus}
    assert len(systems) == 1, "shared_prefix should reuse one system prompt"
    for r in corpus:
        assert r["messages"][0]["role"] == "system"
        assert r["messages"][1]["role"] == "user"
        assert r["response_format"]["type"] == "json_schema"
        assert r["max_tokens"] > 0


def test_corpus_without_shared_prefix_differs():
    corpus = corpus_mod.build_corpus(n=3, shared_prefix=False)
    assert len({r["messages"][0]["content"] for r in corpus}) == 3


def test_corpus_prompts_are_substantial():
    # Agent traffic is long-prompt; a short corpus measures the wrong workload.
    corpus = corpus_mod.build_corpus(n=1)
    assert len(corpus[0]["messages"][1]["content"]) > 2000


# ---------- Sample ----------

def test_decode_rate_excludes_prefill():
    s = client_mod.Sample(ttft_s=1.0, latency_s=3.0, prompt_tokens=100, output_tokens=200)
    assert s.decode_tok_s == pytest.approx(100.0)


def test_decode_rate_is_zero_without_output():
    assert client_mod.Sample(1.0, 3.0, 100, 0).decode_tok_s == 0.0


def test_decode_rate_is_zero_without_generation_window():
    assert client_mod.Sample(2.0, 2.0, 100, 50).decode_tok_s == 0.0


# ---------- server_for ----------

def test_server_for_threads_config_through():
    # Regression: server_for once called free_port() without importing it,
    # which only surfaced at call time, not at import time.
    server = server_mod.server_for(Path("/tmp/m.gguf"), slots=2, threads=8,
                                  ctx_per_slot=2048, kv_quant="q8_0", flash_attn="off")
    argv = server.cfg.argv()
    assert argv[argv.index("-np") + 1] == "2"
    assert argv[argv.index("-c") + 1] == "4096"
    assert argv[argv.index("-t") + 1] == "8"
    assert argv[argv.index("-ctk") + 1] == "q8_0"
    assert argv[argv.index("-fa") + 1] == "off"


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


# ---------- cmd_raw telemetry pairing ----------

def test_cmd_raw_keeps_every_row_with_telemetry(monkeypatch, tmp_path, capsys):
    # Regression: zip(rows, reports) paired 2 rows per thread against 1 report,
    # silently dropping the generation row from the printed output.
    # llama_bench() stamps threads_requested onto every row it returns.
    rows = [
        {"n_prompt": 512, "n_gen": 0, "avg_ts": 100.0, "stddev_ts": 1.0, "threads_requested": 12},
        {"n_prompt": 0, "n_gen": 128, "avg_ts": 20.0, "stddev_ts": 0.5, "threads_requested": 12},
    ]
    monkeypatch.setattr(raw_cmd.fetch_mod, "resolve", lambda key, root=None: Path("/tmp/m.gguf"))
    monkeypatch.setattr(raw_mod, "llama_bench", lambda *a, **kw: rows)
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))

    args = argparse.Namespace(model="qwen3.5-4b", prompt=512, gen=128, threads="12",
                              reps=3, kv_quant="f16", flash_attn=None)
    assert raw_cmd.cmd_raw(args) == 0

    written = json.loads((tmp_path / "raw-qwen3.5-4b-f16.json").read_text())
    assert len(written) == 2
    for row in written:
        assert "telemetry" in row
    out = capsys.readouterr().out
    assert "pp512" in out and "tg128" in out
