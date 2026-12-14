"""The environment a child process is given.

git and the builder's test command both run through child_env, and what it
passes on is a fixed list of variables. A credential in the environment is not
on that list, whatever the variable is called.
"""

from __future__ import annotations

import pytest

from istari.childenv import INHERITED, child_env


def test_a_child_sees_the_inherited_list_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-reach-a-child")
    monkeypatch.setenv("DB_PASS", "hunter2")
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("HOME", "/home/operator")

    env = child_env(extra={"GIT_TERMINAL_PROMPT": "0"})

    assert env["PATH"] == "/usr/bin" and env["HOME"] == "/home/operator"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert "OPENAI_API_KEY" not in env and "DB_PASS" not in env
    assert set(env) <= INHERITED | {"GIT_TERMINAL_PROMPT"}
