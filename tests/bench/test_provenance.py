"""What a row records about where its numbers came from.

Every cell carries the provenance keys after the ones its row already had, the
weight hash is read from the manifest rather than computed from the file, and a
topology row carries the provenance of the instances behind it.
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack

from istari.bench import provenance, topology
from tests.support.cell import MODEL, corpus, measure
from tests.support.fake_llama import FakeLlama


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
