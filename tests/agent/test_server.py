"""One server for a whole run: started once, stopped once, even on failure."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest

from istari.agent.server import serve
from istari.bench import server as server_mod
from tests.support import stub_server


class _FakeServer:
    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0
        self.fail_with: Exception | None = None
        self.cfg = SimpleNamespace(base_url="http://127.0.0.1:9999")

    def start(self) -> None:
        self.started += 1
        if self.fail_with is not None:
            raise self.fail_with

    def stop(self) -> None:
        self.stopped += 1


def _patch(monkeypatch: pytest.MonkeyPatch) -> tuple[_FakeServer, dict]:
    fake = _FakeServer()
    seen: dict = {}

    def server_for(path: Path, **kwargs: object) -> _FakeServer:
        seen["path"] = path
        seen.update(kwargs)
        return fake

    monkeypatch.setattr(server_mod, "server_for", server_for)
    return fake, seen


async def test_the_server_starts_once_and_yields_its_base_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake, seen = _patch(monkeypatch)
    weights = tmp_path / "model.gguf"

    async with serve(weights, slots=4, threads=12, ctx_per_slot=8192) as base_url:
        assert base_url == "http://127.0.0.1:9999/v1"
        assert fake.started == 1
        assert fake.stopped == 0

    assert fake.stopped == 1
    assert seen["slots"] == 4
    assert seen["threads"] == 12
    assert seen["ctx_per_slot"] == 8192
    assert seen["path"] == weights


async def test_the_server_is_stopped_even_when_the_block_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake, _ = _patch(monkeypatch)

    with pytest.raises(RuntimeError, match="fell over"):
        async with serve(tmp_path / "model.gguf"):
            raise RuntimeError("the swarm fell over")

    assert fake.stopped == 1, "a leaked server holds the model in memory"


async def test_a_server_that_fails_to_start_is_still_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake, _ = _patch(monkeypatch)
    fake.fail_with = TimeoutError("llama-server was not ready after 600s")

    with pytest.raises(TimeoutError, match="not ready"):
        async with serve(tmp_path / "model.gguf"):
            pytest.fail("a server that never started must not be handed out")

    assert fake.stopped == 1, (
        "a process that came up and never became healthy still holds the model")


# ---------- the same, with a process ----------


async def test_a_real_process_is_started_and_stopped_by_the_block(
    llama_stub, tmp_path: Path
) -> None:
    llama_stub()
    log = tmp_path / "server.log"

    async with serve(tmp_path / "model.gguf", slots=2, threads=4, ctx_per_slot=2048,
                     log_path=log) as base_url:
        host = urlsplit(base_url).netloc
        async with httpx.AsyncClient(timeout=10.0) as client:
            assert (await client.get(f"http://{host}/health")).status_code == 200

    with pytest.raises(httpx.ConnectError):
        httpx.get(f"http://{host}/health", timeout=10.0)
    command = log.read_text()
    assert "-np 2 -t 4 -tb 4" in command
    assert "-c 4096" in command, "the total context is slots times per slot"


async def test_a_real_process_that_fails_to_start_leaves_its_reason_behind(
    llama_stub, tmp_path: Path
) -> None:
    llama_stub(stub_server.EXITS)
    log = tmp_path / "server.log"

    with pytest.raises(RuntimeError, match="exited early"):
        async with serve(tmp_path / "model.gguf", log_path=log):
            pytest.fail("a server that never started must not be handed out")

    assert "cannot load the model" in log.read_text()
