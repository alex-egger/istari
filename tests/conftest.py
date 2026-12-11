"""Suite-wide defaults.

The env-file loader is switched off for every test, so a developer's real
credentials in <repo>/.env.toml never reach a test process and no test's
outcome depends on whether that file happens to exist.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISTARI_ENV_FILE", "")
