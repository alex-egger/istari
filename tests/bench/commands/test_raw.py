"""`istari bench raw`: stage A, the compute ceiling, with telemetry per thread count.

Every row llama-bench returns is kept and paired with the telemetry for its
thread count. Pairing two rows per thread against one report once dropped the
generation row from the printed output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from istari.bench import raw as raw_mod
from istari.bench.commands import raw as raw_cmd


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
