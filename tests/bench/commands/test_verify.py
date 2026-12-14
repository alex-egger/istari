"""`istari bench verify`: whether a model can be an agent.

A verdict without its configuration is not a verdict, so the record names the
slots, threads and quantisation it was reached under. A model that calls tools
unprompted fails, and a server that errors is inconclusive rather than a
failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from istari.bench import fetch as fetch_mod
from istari.bench import provenance, toolcall
from istari.bench import server as server_mod
from istari.bench.commands import verify as verify_cmd
from tests.support.cell import MODEL
from tests.support.fake_llama import FakeLlama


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
