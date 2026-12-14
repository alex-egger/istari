"""The optional .env.toml: credentials in a file, mapped onto istari's variables."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from istari import envfile


@pytest.fixture(autouse=True)
def _restore_environ() -> Iterator[None]:
    """load() writes to os.environ directly, so the module restores it itself."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def write(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_the_documented_keys_are_mapped(tmp_path: Path) -> None:
    path = write(tmp_path / ".env.toml",
                 'or_url = "https://openrouter.ai/api/v1"\npersonal = "sk-not-a-real-key"\n')

    applied = envfile.load(path)

    assert os.environ["OPENAI_BASE_URL"] == "https://openrouter.ai/api/v1"
    assert os.environ["OPENAI_API_KEY"] == "sk-not-a-real-key"
    # Names only: a caller can log the result without leaking a key.
    assert applied == {"OPENAI_BASE_URL": "or_url", "OPENAI_API_KEY": "personal"}
    assert "sk-not-a-real-key" not in repr(applied)


def test_the_environment_wins_over_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "from-the-environment")
    path = write(tmp_path / ".env.toml", 'personal = "from-the-file"\n')

    assert envfile.load(path) == {}
    assert os.environ["OPENAI_API_KEY"] == "from-the-environment"


def test_a_missing_file_is_a_no_op(tmp_path: Path) -> None:
    assert envfile.load(tmp_path / "absent.toml") == {}


def test_keys_this_project_does_not_own_are_left_alone(tmp_path: Path) -> None:
    path = write(tmp_path / ".env.toml",
                 'ollama_pw = "hunter2"\nz-ai-key = "sk-other"\npersonal = "sk-not-a-real-key"\n')

    envfile.load(path)

    assert os.environ["OPENAI_API_KEY"] == "sk-not-a-real-key"
    assert "ollama_pw" not in os.environ
    assert "z-ai-key" not in os.environ


def test_an_empty_or_non_string_value_is_skipped(tmp_path: Path) -> None:
    path = write(tmp_path / ".env.toml", 'or_url = ""\npersonal = 42\n')

    assert envfile.load(path) == {}
    assert "OPENAI_BASE_URL" not in os.environ
    assert "OPENAI_API_KEY" not in os.environ


def test_malformed_toml_is_a_clear_error(tmp_path: Path) -> None:
    path = write(tmp_path / ".env.toml", "or_url = \n")

    with pytest.raises(SystemExit) as exc:
        envfile.load(path)
    assert "not valid TOML" in str(exc.value)


def test_the_override_names_another_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write(tmp_path / "elsewhere.toml", 'personal = "sk-not-a-real-key"\n')
    monkeypatch.setenv("ISTARI_ENV_FILE", str(path))

    assert envfile.load() == {"OPENAI_API_KEY": "personal"}


def test_an_empty_override_switches_loading_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path / ".env.toml", 'personal = "sk-not-a-real-key"\n')
    monkeypatch.setenv("ISTARI_ENV_FILE", "")

    assert envfile.env_file_path() is None
    assert envfile.load() == {}
    assert "OPENAI_API_KEY" not in os.environ


def test_the_default_env_file_sits_at_the_anchor_root(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ISTARI_ENV_FILE", raising=False)
    monkeypatch.setattr(envfile, "REPO_ROOT", tmp_path)

    assert envfile.env_file_path() == tmp_path / ".env.toml"
