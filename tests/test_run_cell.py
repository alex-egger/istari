"""run_cell end to end, against a server whose timings are known.

Every throughput number this project has acted on came out of run_cell, and
until now nothing exercised it. These tests assert the harness reports what the
server did rather than what the client hoped for.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fake_llama import FakeLlama, sse

from istari.bench import cell, provenance, toolcall, topology
from istari.bench import cli as cli_mod
from istari.bench import client as client_mod
from istari.bench import corpus as corpus_mod
from istari.bench import fetch as fetch_mod
from istari.bench import server as server_mod
from istari.bench.commands import bench as bench_cmd
from istari.bench.commands import scale as scale_cmd
from istari.bench.commands import verify as verify_cmd

MODEL = "qwen3.5-4b"
PREFILL_S = 0.05
TOK_S = 500.0
TOKENS = 40
# One request costs prefill plus decode; the fake holds both exactly.
REQUEST_S = PREFILL_S + TOKENS / TOK_S


def corpus(n: int = 4, max_tokens: int = TOKENS) -> list[dict]:
    return corpus_mod.build_corpus(n=n, max_tokens=max_tokens)


def measure(server: FakeLlama, *, concurrency: int = 1, n: int = 4,
            repeats: int = 1, warmup: int = 0) -> dict:
    with server:
        return asyncio.run(cell.run_cell(server, MODEL, corpus(n), concurrency,
                                              repeats=repeats, warmup=warmup))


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


# ---------- provenance ----------

def test_every_cell_records_its_provenance():
    out = measure(FakeLlama(slots=1))
    # Appended after the keys the existing rows already carry, so old and new
    # cells stay comparable.
    assert list(out)[-len(provenance.PROVENANCE_KEYS):] == list(provenance.PROVENANCE_KEYS)
    assert out["kv_quant"] == "f16"
    assert out["flash_attn"] is None
    assert (out["warmup"], out["repeats"], out["seed"]) == (0, 1, 0)
    assert out["weight_sha256"] is None or len(out["weight_sha256"]) == 64
    assert isinstance(out["hardware"], str) and out["hardware"]


def test_weight_sha256_comes_from_the_manifest_not_from_hashing(monkeypatch):
    monkeypatch.setattr(provenance.fetch, "load_manifest",
                        lambda root=None: {"m": {"sha256": "a" * 64}})
    assert provenance.weight_sha256("m") == "a" * 64
    assert provenance.weight_sha256("not-fetched") is None


def test_a_topology_row_carries_the_provenance_of_its_instances(monkeypatch):
    # A sentinel separates the value carried from the cells from a fresh probe.
    monkeypatch.setattr(provenance, "hardware_fingerprint", lambda: "test-box")
    servers = [FakeLlama(slots=2, ctx_per_slot=8192) for _ in range(2)]
    with ExitStack() as stack:
        for server in servers:
            stack.enter_context(server)
        row = asyncio.run(topology.run_topology(servers, MODEL, corpus(1), 2,
                                                 repeats=1, warmup=0))
    for key in provenance.PROVENANCE_KEYS:
        assert key in row
        assert all(cell[key] == row[key] for cell in row["cells"])
    assert (row["kv_quant"], row["seed"], row["usage_missing"]) == ("f16", 0, 0)
    assert row["ctx_per_slot"] == 8192
    assert row["hardware"] == "test-box"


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


# ---------- cmd_bench ----------

def test_cmd_bench_writes_one_row_per_cell(monkeypatch, tmp_path, capsys):
    fake = FakeLlama(slots=1, tok_s=TOK_S)
    monkeypatch.setattr(fetch_mod, "resolve", lambda *a, **kw: Path("/tmp/m.gguf"))
    monkeypatch.setattr(server_mod, "server_for", lambda *a, **kw: fake)
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))

    args = argparse.Namespace(model=MODEL, slots="1", concurrency="1,2", threads=12,
                              kv_quant="f16", flash_attn=None, ctx_per_slot=4096,
                              requests=2, repeats=1, warmup=0, no_shared_prefix=False)
    assert bench_cmd.cmd_bench(args) == 0

    rows = [json.loads(line) for line in (tmp_path / f"{MODEL}.jsonl").read_text().splitlines()]
    assert [r["concurrency"] for r in rows] == [1, 2]
    for row in rows:
        assert row["shared_prefix"] is True
        assert row["slots"] == 1
        assert "telemetry" in row and "at" in row
    assert "out tok/s" in capsys.readouterr().out


# ---------- cmd_verify ----------

def _verify_args(**kw) -> argparse.Namespace:
    base = {"model": MODEL, "slots": 1, "threads": 12, "ctx": 4096, "kv_quant": "f16",
            "flash_attn": None, "repeats": 2, "threshold": 0.8}
    base.update(kw)
    return argparse.Namespace(**base)


def _wire_verify(monkeypatch, tmp_path, fake: FakeLlama) -> None:
    monkeypatch.setattr(fetch_mod, "resolve", lambda *a, **kw: Path("/tmp/m.gguf"))
    monkeypatch.setattr(server_mod, "server_for", lambda *a, **kw: fake)
    monkeypatch.setattr(provenance, "weight_sha256", lambda _model: "a" * 64)
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))


def test_cmd_verify_passes_and_records_its_config(monkeypatch, tmp_path):
    _wire_verify(monkeypatch, tmp_path, FakeLlama(slots=1, tool_mode="sane"))
    assert verify_cmd.cmd_verify(_verify_args()) == 0

    written = json.loads((tmp_path / f"verify-{MODEL}-np1.json").read_text())
    assert written["verdict"] == "pass"
    # A verdict without its config is not a verdict: the 35B MoE passed under
    # one server config and scored 0/3 under another.
    assert (written["slots"], written["threads"], written["kv_quant"]) == (1, 12, "f16")
    assert written["flash_attn"] is None
    assert written["weight_sha256"] == "a" * 64
    assert {c["name"] for c in written["checks"]} == {
        "template", "single", "multi_turn", "irrelevance"}


def test_cmd_verify_fails_a_model_that_calls_tools_unprompted(monkeypatch, tmp_path):
    _wire_verify(monkeypatch, tmp_path, FakeLlama(slots=1, tool_mode="always_call"))
    assert verify_cmd.cmd_verify(_verify_args()) == 1
    written = json.loads((tmp_path / f"verify-{MODEL}-np1.json").read_text())
    assert written["verdict"] == "fail"


def test_cmd_verify_is_inconclusive_when_the_server_errors(monkeypatch, tmp_path):
    _wire_verify(monkeypatch, tmp_path, FakeLlama(slots=1, fail_status=500))
    # Skip the retry backoff; the transport failure is the thing under test.
    monkeypatch.setattr(toolcall, "time", SimpleNamespace(sleep=lambda _s: None))
    assert verify_cmd.cmd_verify(_verify_args()) == 2
    written = json.loads((tmp_path / f"verify-{MODEL}-np1.json").read_text())
    assert written["verdict"] == "inconclusive"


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


# ---------- multi-instance ----------

def test_parse_topology():
    assert topology.parse_topology("1x4") == (1, 4, None)
    assert topology.parse_topology("2x2@12") == (2, 2, 12)


def test_run_topology_aggregates_across_instances():
    servers = [FakeLlama(slots=2, tok_s=TOK_S) for _ in range(2)]
    with ExitStack() as stack:
        for server in servers:
            stack.enter_context(server)
        row = asyncio.run(topology.run_topology(servers, MODEL, corpus(2), 2,
                                                 repeats=1, warmup=0))
    assert row["instances"] == 2
    assert row["total_concurrency"] == 4
    # 2 instances x 2 requests x TOKENS each.
    assert row["output_tokens"] == 4 * TOKENS
    assert row["output_tok_s"] == pytest.approx(row["output_tokens"] / row["wall_s"], rel=0.01)
    assert row["rss_total_gb"] == 8.0, "RSS must sum, not average"
    assert row["content_requests"] == 4


def test_run_topology_reports_the_worst_instance_ttft():
    fast = FakeLlama(slots=1, prefill_s=0.01)
    slow = FakeLlama(slots=1, prefill_s=0.20)
    with ExitStack() as stack:
        for server in (fast, slow):
            stack.enter_context(server)
        row = asyncio.run(topology.run_topology([fast, slow], MODEL, corpus(1), 1,
                                                 repeats=1, warmup=0))
    assert row["ttft_p50_s"] > 0.15, "an agent waits on the slowest instance"


def test_cmd_scale_writes_one_row_per_topology(monkeypatch, tmp_path, capsys):
    def factory(path, **kw):
        return FakeLlama(slots=kw["slots"], threads=kw["threads"], tok_s=TOK_S)

    monkeypatch.setattr(fetch_mod, "resolve", lambda *a, **kw: Path("/tmp/m.gguf"))
    monkeypatch.setattr(server_mod, "server_for", factory)
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(server_mod, "default_threads", lambda: 12)

    args = argparse.Namespace(model=MODEL, topology="1x2,2x1", concurrency=2,
                              ctx_per_slot=4096, kv_quant="f16", flash_attn=None,
                              requests=2, repeats=1, warmup=0, no_shared_prefix=False)
    assert scale_cmd.cmd_scale(args) == 0

    rows = [json.loads(line)
            for line in (tmp_path / f"{MODEL}-scale.jsonl").read_text().splitlines()]
    assert [r["topology"] for r in rows] == ["1x2", "2x1"]
    assert [r["instances"] for r in rows] == [1, 2]
    # Threads split with the instances: 12 cores over 1 and 2 instances.
    assert [r["threads_per_instance"] for r in rows] == [12, 6]
    assert [r["ctx_per_slot"] for r in rows] == [4096, 4096]
    assert "out tok/s" in capsys.readouterr().out


def test_payload_pins_temperature():
    # The server default is 0.8, which made identical prompts produce different
    # output lengths and cells stop being comparable.
    server = FakeLlama(slots=1)
    with server:
        asyncio.run(cell.run_cell(server, MODEL, corpus(1), 1, repeats=1, warmup=0))
    assert server.requests[0]["temperature"] == 0.0


def test_scale_runs_with_the_default_topology(monkeypatch, tmp_path):
    """Regression: the default topology was a list, and cmd_scale calls .split().

    The other scale test passes a topology string, so the parser default was
    never exercised - and `istari bench scale --model X` crashed before its
    first cell with AttributeError.
    """
    def factory(path, **kw):
        return FakeLlama(slots=kw["slots"], threads=kw["threads"], tok_s=TOK_S)

    monkeypatch.setattr(fetch_mod, "resolve", lambda *a, **kw: Path("/tmp/m.gguf"))
    monkeypatch.setattr(server_mod, "server_for", factory)
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(server_mod, "default_threads", lambda: 12)

    assert cli_mod.main(["scale", "--model", MODEL, "--requests", "2", "--warmup", "0"]) == 0

    rows = [json.loads(line)
            for line in (tmp_path / f"{MODEL}-scale.jsonl").read_text().splitlines()]
    assert [r["topology"] for r in rows] == ["1x4", "2x2", "4x1"]
