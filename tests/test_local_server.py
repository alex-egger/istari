"""One server for a whole run: started once, stopped once, even on failure."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from istari.agent.server import serve
from istari.bench import server as server_mod


class _FakeServer:
    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0
        self.cfg = SimpleNamespace(base_url="http://127.0.0.1:9999")

    def start(self) -> None:
        self.started += 1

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
