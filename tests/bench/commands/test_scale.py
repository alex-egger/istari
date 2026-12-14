"""`istari bench scale`: one wide server against several narrow ones.

Each topology gets a row, with the threads split between the instances. The
command is driven through the parser as well as directly, because the default
topology is only reached when no --topology is given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from istari.bench import cli as cli_mod
from istari.bench import fetch as fetch_mod
from istari.bench import server as server_mod
from istari.bench.commands import scale as scale_cmd
from tests.support.cell import MODEL, TOK_S
from tests.support.fake_llama import FakeLlama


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
