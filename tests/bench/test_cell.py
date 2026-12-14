"""run_cell end to end, against a server whose timings are known.

Every throughput number this project has acted on came out of run_cell, and
until now nothing exercised it. These tests assert the harness reports what the
server did rather than what the client hoped for.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from istari.bench import cell
from istari.bench import client as client_mod
from tests.support.cell import MODEL, TOK_S, TOKENS, corpus, measure
from tests.support.fake_llama import FakeLlama, sse

PREFILL_S = 0.05
# One request costs prefill plus decode; the fake holds both exactly.
REQUEST_S = PREFILL_S + TOKENS / TOK_S


# ---------- throughput is ground truth ----------

def test_single_stream_throughput_matches_the_fake():
    out = measure(FakeLlama(slots=1, tok_s=TOK_S, prefill_s=PREFILL_S))
    expected = TOKENS / REQUEST_S
    assert out["requests"] == 4
    assert out["output_tok_s"] == pytest.approx(expected, rel=0.25)
    # Aggregate throughput spans prefill as well as decode. A number that
    # looked like the decode rate would be flattering every model equally.
    assert out["output_tok_s"] < TOK_S


def test_decode_rate_is_per_stream_and_output_rate_is_aggregate():
    parallel = measure(FakeLlama(slots=4, tok_s=TOK_S, prefill_s=PREFILL_S), concurrency=4)
    serial = measure(FakeLlama(slots=4, tok_s=TOK_S, prefill_s=PREFILL_S), concurrency=1)

    # decode_tok_s_p50 is one stream's rate. The fake holds it at tok_s however
    # many streams are in flight; a real server's per-stream rate falls under
    # contention, which is exactly why it must never be read as the machine's
    # throughput.
    assert parallel["decode_tok_s_p50"] == pytest.approx(TOK_S, rel=0.3)
    assert serial["decode_tok_s_p50"] == pytest.approx(TOK_S, rel=0.3)

    # output_tok_s is the aggregate and spans prefill, so it sits below a single
    # stream's decode rate when serial and above it when parallel.
    assert serial["output_tok_s"] < serial["decode_tok_s_p50"]
    assert parallel["output_tok_s"] > parallel["decode_tok_s_p50"]


# ---------- where queueing lands ----------

def test_ttft_excludes_client_side_queue_wait():
    # Four requests, one at a time. one_request starts its clock inside the
    # semaphore, so the wait for a slot must not appear in TTFT; if it did, the
    # last request would report roughly four prefills of latency.
    #
    # The prefill is 0.25s here, not the module's 0.05s. The claim is about
    # ordering, and at 0.05s one scheduling hiccup on a busy runner pushed p95
    # past the threshold - this test failed once on 3.13 and passed on a re-run.
    # Leaked queue wait would put p50 near 2.5 prefills and p95 near 4, so
    # bounds of 2 and 2.5 still separate the cases with room for jitter.
    prefill = 0.25
    request_s = prefill + TOKENS / TOK_S
    out = measure(FakeLlama(slots=1, prefill_s=prefill), concurrency=1, n=4)
    assert out["wall_s"] > 3 * request_s * 0.8, "the cell really did serialise"
    assert out["ttft_p50_s"] < 2 * prefill
    assert out["ttft_p95_s"] < 2.5 * prefill


def test_ttft_includes_server_side_queueing():
    # The complement of the test above: four in flight against one slot, the
    # queue is the server's and the clock is already running. This is what makes
    # TTFT meaningful for sizing a swarm.
    out = measure(FakeLlama(slots=1, prefill_s=PREFILL_S), concurrency=4, n=4)
    assert out["ttft_p50_s"] > 2 * PREFILL_S


def test_client_concurrency_cannot_inflate_a_single_slot_server():
    serial = measure(FakeLlama(slots=1, tok_s=TOK_S), concurrency=1)
    queued = measure(FakeLlama(slots=1, tok_s=TOK_S), concurrency=4)
    parallel = measure(FakeLlama(slots=4, tok_s=TOK_S), concurrency=4)

    assert queued["output_tok_s"] == pytest.approx(serial["output_tok_s"], rel=0.35)
    assert parallel["output_tok_s"] > 2.5 * serial["output_tok_s"]


# ---------- what gets scored ----------

def test_warmup_requests_are_not_scored():
    server = FakeLlama(slots=4, tok_s=TOK_S)
    out = measure(server, concurrency=2, n=2, warmup=3)
    assert len(server.requests) == 3 + 2
    assert out["requests"] == 2
    implied_tokens = out["output_tok_s"] * out["wall_s"]
    assert implied_tokens == pytest.approx(2 * TOKENS, rel=0.15)


def test_repeats_score_the_whole_corpus_each_pass():
    server = FakeLlama(slots=4, tok_s=TOK_S)
    out = measure(server, concurrency=2, n=2, repeats=3)
    assert len(server.requests) == 6
    assert out["requests"] == 6


def test_missing_usage_block_silently_zeroes_every_rate():
    # Characterisation, not endorsement: a server that omits the usage block is
    # indistinguishable from a model that generated nothing. run_cell returns
    # 0.0 rather than failing, so a broken server reads as a slow model.
    out = measure(FakeLlama(slots=1, emit_usage=False))
    assert out["requests"] == 4
    assert out["output_tok_s"] == 0.0
    assert out["decode_tok_s_p50"] == 0.0
    # ...and the cell says why the rate is zero, so the report can too.
    assert out["usage_missing"] == 4


# ---------- a measurement is never lost ----------

def test_a_failed_request_stops_the_samplers_and_still_raises():
    # Regression: the stop event was set only on the success path, so one
    # failed request left the RSS sampler and the thermal watcher sampling for
    # the rest of the process and aborted every cell after it.
    server = FakeLlama(slots=1, fail_status=500)
    leaked: list[asyncio.Task] = []

    async def body():
        with pytest.raises(httpx.HTTPError):
            await cell.run_cell(server, MODEL, corpus(1), 1, repeats=1, warmup=0)
        # Checked before asyncio.run cancels whatever the cell left behind.
        leaked.extend(t for t in asyncio.all_tasks() if t is not asyncio.current_task())

    with server:
        asyncio.run(body())
    assert leaked == [], "the cell must reap what it started"


def test_a_request_that_fails_once_is_retried_and_counted():
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if len(calls) == 1:
            return httpx.Response(500, content=b"busy")
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=stream_body())

    calls: list[str] = []

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await client_mod.one_request(
                client, "http://x/v1/chat/completions", MODEL, {"max_tokens": 2},
                asyncio.Semaphore(1))

    sample = asyncio.run(run())
    assert len(calls) == 2, "one transport or HTTP error is retried once"
    assert sample.retries == 1
    assert sample.output_tokens == 2


def test_a_retried_request_is_counted_in_the_cell():
    # The retry happens inside the measured window, so the cell records that it
    # did: a cell that stumbled must not read as a slow model.
    server = FakeLlama(slots=1)
    server.fail_status = 500
    record = server.record
    seen: list[dict] = []

    def record_and_heal(payload: dict) -> None:
        record(payload)
        seen.append(payload)
        if len(seen) > 1:
            server.fail_status = 0

    server.record = record_and_heal  # type: ignore[method-assign]
    out = measure(server, concurrency=1, n=1)
    assert out["requests"] == 1
    assert out["retries"] == 1
    assert out["output_tok_s"] > 0


def stream_body() -> bytes:
    """A minimal scored stream: two content deltas, usage, then [DONE]."""
    return b"".join([
        sse({"choices": [{"delta": {"content": "x"}}]}),
        sse({"choices": [{"delta": {"content": "y"}}]}),
        sse({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 2}}),
        b"data: [DONE]\n\n",
    ])


# ---------- what gets sent ----------

def test_request_payload_carries_the_agent_contract():
    server = FakeLlama(slots=1)
    with server:
        asyncio.run(cell.run_cell(server, MODEL, corpus(1), 1, repeats=1, warmup=0))
    sent = server.requests[0]
    assert sent["model"] == MODEL
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["max_tokens"] == TOKENS
    # Greedy sampling is already deterministic; the seed documents it.
    assert sent["seed"] == 0


def test_cell_records_the_config_it_measured():
    out = measure(FakeLlama(slots=2, threads=8, ctx_per_slot=2048, rss_gb=6.0))
    assert (out["slots"], out["threads"], out["ctx_total"]) == (2, 8, 4096)
    assert out["ctx_per_slot"] == 2048
    assert out["server_rss_gb"] == 6.0
    assert "throttled" in out["telemetry"]


def test_tail_latency_is_never_below_the_median():
    out = measure(FakeLlama(slots=4, prefill_s=PREFILL_S), concurrency=4)
    assert out["ttft_p95_s"] >= out["ttft_p50_s"]
    assert out["latency_p95_s"] >= out["ttft_p95_s"]


# ---------- what the cell actually measured ----------

def test_reasoning_only_stream_is_flagged_and_still_measures_ttft():
    # Regression: a model that thinks streams reasoning_content and never emits
    # content. Ignoring that field made TTFT fall back to latency, the decode
    # rate come out as 0.0, and the cell look like a fast model.
    out = measure(FakeLlama(slots=1, stream_mode="reasoning"))
    assert out["content_requests"] == 0
    assert out["reasoning_only_requests"] == 4
    assert out["ttft_p50_s"] < out["wall_s"], "TTFT must not fall back to latency"
    assert out["decode_tok_s_p50"] > 0


def test_cached_tokens_are_recorded():
    out = measure(FakeLlama(slots=1, cached_tokens=1368))
    assert out["cached_fraction"] == pytest.approx(1368 / 2700, rel=0.01)


def test_truncated_requests_are_counted():
    # The corpus asks for max_tokens=TOKENS and the fake emits exactly that.
    out = measure(FakeLlama(slots=1), n=2)
    assert out["truncated_requests"] == 2


def test_payload_pins_temperature():
    # The server default is 0.8, which made identical prompts produce different
    # output lengths and cells stop being comparable.
    server = FakeLlama(slots=1)
    with server:
        asyncio.run(cell.run_cell(server, MODEL, corpus(1), 1, repeats=1, warmup=0))
    assert server.requests[0]["temperature"] == 0.0
