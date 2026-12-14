"""`istari bench bench`: a row per cell, written and printed.

The weights are resolved away and the server is a fake, so what is checked is
what the command writes - one row per concurrency, each carrying the telemetry
it measured - and the summary it prints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from istari.bench import fetch as fetch_mod
from istari.bench import server as server_mod
from istari.bench.commands import bench as bench_cmd
from tests.support.cell import MODEL, TOK_S
from tests.support.fake_llama import FakeLlama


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
