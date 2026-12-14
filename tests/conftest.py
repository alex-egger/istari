"""Suite-wide defaults.

The env-file loader is switched off for every test, so a developer's real
credentials in <repo>/.env.toml never reach a test process and no test's
outcome depends on whether that file happens to exist.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest
import stub_server


@pytest.fixture(autouse=True)
def _no_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISTARI_ENV_FILE", "")


@pytest.fixture
def llama_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    """Put a llama-server on PATH whose behaviour is the Python it is given.

    The real binary needs weights, and minutes to load them; what the lifecycle
    code has to get right - spawn, wait for health, stop, clean up after a
    failure - needs neither, only a process that answers /health.
    """
    def install(body: str = stub_server.HEALTHY) -> Path:
        directory = stub_server.install(tmp_path / "bin", body)
        monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
        return directory
    return install
