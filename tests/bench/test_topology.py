"""Several servers measured as one.

A topology string names the instances and their slots. The row it produces
aggregates across them, sums their memory rather than averaging it, and reports
the slowest instance's time to first token, because that is the one a request
waits on.
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack

import pytest

from istari.bench import topology
from tests.support.cell import MODEL, TOK_S, TOKENS, corpus
from tests.support.fake_llama import FakeLlama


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
